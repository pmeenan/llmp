// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Retained entries and branch conversations on the entry spill store
// (M6 R5b2c, R5b2e, R5b2f3; D-055 as amended; D-105 as amended;
// docs/retention-policy.md): one durable spill format (`entries/`), one
// unified `EntryMeta::stages` schema, and one shared read-ring helper for
// every restore path (per-position, packed snapshot, multi-stage drafter,
// partial prefix, and full branch conversation).
//
// Both spill and restore run on the driver thread, between jobs, moving
// bytes on the node's storage lane (engine::FileTransfers): pinned staging
// slots, each block's device copy and XXH3-128 on the driver, its write or
// read on the lane, several in flight. The claim (source blocks) stays held
// until the last write retires; a write that failed, was cancelled or moved
// short never publishes its slot (SpillStore::FinishWrite), and one never
// started gives its charge back. None runs under the catalog's or
// scheduler's lock. A restore checks every slot's XXH3-128 in host memory
// before any device copy (SpillStore::Verify); a mismatch ends every entry
// using the block (Corrupt) and recomputes. No token or state content is
// logged (D-014).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/xxh3.h"
#include "catalog/catalog.h"
#include "engine/checkpoint_file.h"
#include "engine/decoding.h"
#include "engine/file_transfers.h"
#include "engine/live_state.h"
#include "engine/slot_lifecycle.h"
#include "runtime/entry_meta.h"
#include "runtime/serving.h"
#include "runtime/serving_support.h"
#include "runtime/spill_store.h"

namespace llmp::runtime {
namespace {
namespace en = llmp::engine;
using serving_support::Error;
using serving_support::Seconds;

MissReason ReasonOf(spill::Refusal refusal) {
  switch (refusal) {
    case spill::Refusal::kWriteBudget:
      return MissReason::kWriteBudget;
    case spill::Refusal::kSpillFull:
    case spill::Refusal::kIo:
      return MissReason::kSpillFull;
    case spill::Refusal::kUnknownEntry:
    case spill::Refusal::kNotSpilled:
      break;
  }
  return MissReason::kEvicted;
}

// Zeroes the staged bytes of `page` (offsets in the stage) outside the
// rows `keeps` names: what a fork at the entry's length keeps of a block
// it does not map whole (SlotLifecycle::EntryRestorePlan).
void KeepOnly(std::byte* bytes, const en::LiveState::Range& page,
              std::span<const en::LiveState::Range> keeps, std::vector<std::byte>& scratch) {
  scratch.assign(page.bytes, std::byte{0});
  for (const en::LiveState::Range& k : keeps) {
    std::memcpy(scratch.data() + (k.offset - page.offset), bytes + (k.offset - page.offset),
                k.bytes);
  }
  std::memcpy(bytes, scratch.data(), page.bytes);
}

void DropTempClaim(engine::PagedNode* node, StateHandle& claim) {
  if (claim == 0 || node == nullptr) {
    claim = 0;
    return;
  }
  const catalog::ClaimId id = catalog::ClaimFromHandle(std::exchange(claim, 0));
  std::ignore = node->Call(
      [&]() -> Status {
        (void)node->catalog().DropClaim(id);
        return {};
      },
      "dropping a temporary spill claim");
}

}  // namespace

Llm::BranchSpillPlan::BranchSpillPlan(BranchSpillPlan&& other) noexcept
    : owner(std::exchange(other.owner, nullptr)),
      claim(std::exchange(other.claim, 0)),
      entry(std::move(other.entry)),
      already_clean(std::exchange(other.already_clean, false)) {}

Llm::BranchSpillPlan& Llm::BranchSpillPlan::operator=(BranchSpillPlan&& other) noexcept {
  if (this != &other) {
    entry.reset();
    if (owner != nullptr) DropTempClaim(owner->node_, claim);
    owner = std::exchange(other.owner, nullptr);
    claim = std::exchange(other.claim, 0);
    entry = std::move(other.entry);
    already_clean = std::exchange(other.already_clean, false);
  }
  return *this;
}

Llm::BranchSpillPlan::~BranchSpillPlan() {
  entry.reset();
  if (owner != nullptr) DropTempClaim(owner->node_, claim);
}

std::expected<Llm::EntrySpillPlan, std::string> Llm::PrepareEntrySpill(
    StateHandle claim, std::span<const std::int32_t> tokens, std::int64_t used_unix_ms,
    EntryMeta meta) {
  if (!has_entry_store() || node_ == nullptr || entry_writes_ == nullptr || claim == 0 ||
      tokens.empty()) {
    return std::unexpected("no entry store");
  }
  spill::SpillStore& store = *entry_store_;
  en::SlotLifecycle& slots = runner_->slots();
  const auto count = meta.count() != 0 ? meta.count() : static_cast<std::uint32_t>(tokens.size());
  if (count == 0 || count > tokens.size()) {
    return std::unexpected("an entry's count is past its tokens");
  }
  const std::size_t stage_count = slots.stages();
  std::vector<std::uint32_t> stage_counts;
  if (meta.stages.empty()) {
    if (stage_count != 1) {
      return std::unexpected("a multi-stage entry must name every stage's sealed count");
    }
    meta.stages.push_back({.count = count});
  } else if (meta.stages.size() != stage_count) {
    return std::unexpected("an entry must name every stage's sealed count");
  } else {
    if (meta.stages[0].count == 0) meta.stages[0].count = count;
    if (meta.stages[0].count != count) {
      return std::unexpected("an entry must name every stage's sealed count");
    }
  }
  if (stage_count > 1) {
    stage_counts.reserve(stage_count);
    for (const auto& st : meta.stages) stage_counts.push_back(st.count);
  }
  auto extents = slots.EntryExtents(catalog::ClaimFromHandle(claim), count, stage_counts);
  if (!extents) return std::unexpected(extents.error());
  EntrySpillPlan plan;
  plan.stage_keeps.resize(stage_count);
  for (std::size_t s = 0; s < stage_count; ++s) {
    const std::uint32_t s_count = stage_count == 1 ? count : stage_counts[s];
    if (s_count == 0 || slots.layout(s).bytes == 0 || slots.layout(s).extent != en::kPagedExtent) {
      continue;
    }
    const bool s_packed =
        std::ranges::any_of(*extents, [&](const auto& x) { return x.stage == s && x.packed; });
    auto keep = slots.EntryRestorePlan(static_cast<std::uint32_t>(s), s_count, s_packed);
    if (!keep) return std::unexpected(keep.error());
    plan.stage_keeps[s] = std::move(*keep);
  }
  plan.keep = plan.stage_keeps[0];
  // The store's block order: the whole blocks (its shared lineage) in
  // (stage, offset) order, then the rest (its private blocks).
  for (const auto& x : *extents) (x.whole ? plan.shared : plan.privates).push_back(x);
  const std::uint64_t incarnation = node_->catalog().incarnation();
  plan.spec.artifact = meta.domain.artifact_id;
  plan.spec.layout = KeptLayout();
  plan.spec.tokens.assign(tokens.begin(), tokens.end());
  plan.spec.used_unix_ms = used_unix_ms;
  for (std::size_t s = 0; s < stage_count; ++s) {
    meta.stages[s].packed = plan.stage_keeps[s].is_packed;
    meta.stages[s].shared_blocks = 0;
    meta.stages[s].private_blocks = 0;
    meta.stages[s].blocks.clear();
  }
  std::optional<en::CheckpointStaging> staging;
  for (const auto& x : plan.shared) {
    const spill::BlockKey key{
        .incarnation = incarnation, .lineage = x.lineage, .generation = x.generation};
    plan.spec.shared.push_back(key);
    ++meta.stages[x.stage].shared_blocks;
    meta.stages[x.stage].blocks.push_back(x.index);
    // Restored from the store and unchanged since: verify its bytes against
    // the slot's digest (a generation alone does not rule out in-place append
    // on an unclaimed block) and bind the key so re-eviction writes nothing.
    const auto it = restored_blocks_.find(x.id);
    if (it == restored_blocks_.end()) continue;
    bool bound = false;
    if (!plan.stopped && !staging) {
      staging.emplace(*node_);
      if (Status opened = staging->Open(); !opened) {
        plan.why = opened.error();
        plan.stopped = true;
      }
    }
    if (!plan.stopped && it->second.generation == x.generation &&
        store.slot_bytes() <= staging->bytes() && x.bytes <= store.slot_bytes()) {
      en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
      std::byte* bytes = staging->memory();
      if (auto copied = slots.CopyEntryExtent(x, bytes, &retirement); copied) {
        std::memset(bytes + x.bytes, 0, store.slot_bytes() - x.bytes);
        bound = store.Bind(
            it->second.slot, key,
            base::Xxh3_128(std::as_bytes(std::span<const std::byte>(bytes, store.slot_bytes()))));
      } else if (retirement == en::LiveState::CopyRetirement::kUnproven) {
        staging->Unknown();
        plan.why = copied.error();
        plan.stopped = true;
      }
    }
    if (!bound && !plan.stopped) restored_blocks_.erase(it);
  }
  std::vector<std::size_t> pack_p(stage_count, 0);
  for (const auto& x : plan.privates) {
    const bool s_packed = plan.stage_keeps[x.stage].is_packed;
    ++meta.stages[x.stage].private_blocks;
    meta.stages[x.stage].blocks.push_back(s_packed ? pack_p[x.stage]++ : x.index);
  }
  plan.spec.private_blocks = static_cast<std::uint32_t>(plan.privates.size());
  plan.spec.meta = EncodeEntryMeta(meta);
  plan.held = spill::Holding(store, store.Hold(plan.spec.shared, plan.spec.private_blocks));
  plan.read_bytes =
      (std::uint64_t{plan.spec.shared.size()} + plan.spec.private_blocks) * store.slot_bytes();
  return plan;
}

Llm::EntrySpillResult Llm::WriteEntrySpill(EntrySpillPlan plan) {
  EntrySpillResult out{.store = 0, .refused = MissReason::kEvicted, .written = 0};
  if (!has_entry_store() || node_ == nullptr || entry_writes_ == nullptr) {
    return out;
  }
  spill::SpillStore& store = *entry_store_;
  en::SlotLifecycle& slots = runner_->slots();
  const std::size_t tokens = plan.spec.tokens.size();
  const std::size_t keep_stages = plan.stage_keeps.empty() ? 1 : plan.stage_keeps.size();
  std::vector<std::map<std::uint64_t, std::size_t>> keep_of(keep_stages);
  for (std::size_t s = 0; s < keep_stages; ++s) {
    const auto& rk = plan.stage_keeps.empty() ? plan.keep : plan.stage_keeps[s];
    for (std::size_t f = 0; f < rk.extents.size(); ++f) keep_of[s].emplace(rk.extents[f], f);
  }
  std::vector<std::byte> scratch;
  bool stopped = plan.stopped;
  std::string why = std::move(plan.why);
  const auto now = memory::SpillWriteBudget::Clock::now();
  auto begun =
      store.BeginSpill(std::move(plan.spec), *entry_writes_, now, serving_support::NowUnixMs());
  plan.held.Release();
  if (!begun) {
    out.refused = ReasonOf(begun.error());
    return out;
  }
  en::FileTransfers* io = entry_io_;
  if (!stopped && !begun->writes.empty() && (io == nullptr || io->usable_slots() == 0)) {
    why = "no staging for its writes";
    stopped = true;
  }
  struct Writing {
    spill::SlotRef slot;
    base::Xxh3Digest digest{};
    std::uint64_t bytes = 0;
  };
  std::vector<std::optional<Writing>> writing(io != nullptr ? io->slots() : 0);
  std::vector<spill::EntryId> failed;
  const auto settle = [&](spill::SlotRef slot, spill::WriteOutcome outcome,
                          const base::Xxh3Digest& digest = {}) {
    const auto settled = store.FinishWrite(slot, outcome, *entry_writes_, digest);
    failed.insert(failed.end(), settled.failed.begin(), settled.failed.end());
  };
  const auto retire = [&](std::uint32_t i) {
    const en::FileTransfers::Result r = io->Wait(i);
    const Writing w = *writing[i];
    writing[i].reset();
    spill::WriteOutcome outcome = spill::WriteOutcome::kDone;
    if (r.outcome == en::FileTransfers::Outcome::kNotStarted) {
      outcome = spill::WriteOutcome::kNotStarted;
    } else if (r.outcome == en::FileTransfers::Outcome::kFailed) {
      outcome = spill::WriteOutcome::kFailed;
    }
    if (outcome != spill::WriteOutcome::kDone) {
      if (why.empty()) why = std::format("writing a slot: {}", r.why);
      stopped = true;
    } else {
      out.written += w.bytes;
    }
    settle(w.slot, outcome, w.digest);
  };
  std::uint32_t next = 0;
  for (const spill::Transfer& t : begun->writes) {
    std::optional<std::uint32_t> at;
    if (!stopped) {
      for (std::uint32_t n = 0; n < io->slots() && !at; ++n) {
        const std::uint32_t i = (next + n) % io->slots();
        if (io->usable(i) && (writing[i] || !io->busy(i))) at = i;
      }
      if (!at) {
        why = "no staging for its writes";
        stopped = true;
      } else {
        next = (*at + 1) % io->slots();
        if (writing[*at]) retire(*at);
      }
    }
    const auto& list = t.shared ? plan.shared : plan.privates;
    if (!stopped &&
        (t.index >= list.size() || t.bytes > io->slot_bytes() || list[t.index].bytes > t.bytes)) {
      if (why.empty()) why = "a block is not one slot";
      stopped = true;
    }
    if (stopped) {
      settle(t.slot, spill::WriteOutcome::kNotStarted);
      continue;
    }
    const std::uint32_t i = *at;
    const auto& x = list[t.index];
    en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
    std::byte* bytes = io->memory(i);
    if (auto copied = slots.CopyEntryExtent(x, bytes, &retirement); !copied) {
      if (retirement == en::LiveState::CopyRetirement::kUnproven) io->Lose(i);
      why = copied.error();
      stopped = true;
      settle(t.slot, spill::WriteOutcome::kNotStarted);
      continue;
    }
    if (!t.shared) {
      const std::size_t s = plan.stage_keeps.empty() ? 0 : x.stage;
      const auto& rk = plan.stage_keeps.empty() ? plan.keep : plan.stage_keeps[s];
      if (!rk.is_packed) {
        const auto k = keep_of[s].find(x.index);
        if (k == keep_of[s].end()) {
          why = "a private block is not in the entry's footprint";
          stopped = true;
          settle(t.slot, spill::WriteOutcome::kNotStarted);
          continue;
        }
        if (!rk.whole[k->second]) {
          KeepOnly(bytes, rk.footprint[k->second], rk.keeps[k->second], scratch);
        }
      }
    }
    if (x.bytes < t.bytes) std::memset(bytes + x.bytes, 0, t.bytes - x.bytes);
    const base::Xxh3Digest digest =
        base::Xxh3_128(std::as_bytes(std::span<const std::byte>(bytes, t.bytes)));
    if (auto started = io->Start(i, EntryFd(t.fd, /*write=*/true), t.offset, t.bytes,
                                 /*write=*/true);
        !started) {
      why = started.error();
      stopped = true;
      settle(t.slot, spill::WriteOutcome::kNotStarted);
      continue;
    }
    writing[i] = Writing{.slot = t.slot, .digest = digest, .bytes = t.bytes};
  }
  for (std::uint32_t i = 0; i < writing.size(); ++i) {
    if (writing[i]) retire(i);
  }
  for (const spill::EntryId id : failed) {
    if (id != begun->entry && store_ended_) store_ended_(id, MissReason::kSpillFull);
  }
  const spill::SpilledEntry* spilled = store.Find(begun->entry);
  // Pair writes return their local ID to the coordinator. The store refuses
  // reads until both writes and both host verification votes have passed.
  if (spilled == nullptr || spilled->state == spill::EntryState::kWriting) {
    std::ignore = store.Drop(begun->entry);
    Say(std::format("{}: a retained entry of {} tokens was not spilled ({}): it is dropped", name_,
                    tokens, why.empty() ? "a slot's write did not complete" : why));
    out.refused = MissReason::kSpillFull;
    return out;
  }
  out.store = begun->entry;
  out.refused = MissReason::kNone;
  return out;
}

std::expected<bool, std::string> Llm::ReadStoreEntryInto(
    Branch& branch, std::uint64_t store_id, std::uint32_t position, const PromptSession* prompt,
    Conversation conversation, bool expect_conversation, EntryMeta* out_meta) {
  if (!has_entry_store() || node_ == nullptr || store_id == 0) {
    return false;
  }
  spill::SpillStore& store = *entry_store_;
  en::SlotLifecycle& slots = runner_->slots();
  const std::uint32_t slot = Slot(branch);
  const auto miss = [&](std::string_view why) {
    Say(
        std::format("{}: a spilled entry's state of {} tokens was not restored ({}): the prompt "
                    "is prefilled from its start",
                    name_, position, why));
    return false;
  };
  const spill::SpilledEntry* entry = store.Find(store_id);
  if (entry == nullptr || entry->state != spill::EntryState::kSpilled) {
    return miss("it is no longer on the store");
  }
  if (entry->layout != KeptLayout()) {
    if (store_ended_) store_ended_(store_id, MissReason::kIncompatibleIdentity);
    std::ignore = store.Drop(store_id);
    return miss("its layout is not this model's");
  }
  auto meta = ParseEntryMeta(entry->meta);
  if (!meta) {
    if (store_ended_) store_ended_(store_id, MissReason::kIntegrityFailure);
    std::ignore = store.Drop(store_id);
    return miss(meta.error());
  }
  if (meta->conversation != expect_conversation) {
    return miss("its entry kind does not match this restore");
  }
  const std::size_t stage_count = slots.stages();
  const std::uint32_t sealed = meta->count();
  en::SlotTapRows taps;
  if (expect_conversation) {
    if (stage_count > taps.held.size()) return miss("too many tap stages");
    taps.stages = static_cast<std::uint32_t>(stage_count);
    taps.positions = sealed;
  }
  std::size_t sum_shared = 0;
  std::size_t sum_private = 0;
  bool meta_ok = meta->stages.size() == stage_count && sealed != 0 &&
                 sealed <= entry->tokens.size() &&
                 (expect_conversation || meta->stages[0].packed || sealed == entry->tokens.size());
  for (std::size_t s = 0; meta_ok && s < stage_count; ++s) {
    const EntryStageMeta& st = meta->stages[s];
    const auto& layout = slots.layout(s);
    const auto* tap = model::FeatureTap(layout);
    if (st.lag != 0 && !tap) {
      meta_ok = false;
      break;
    }
    if (expect_conversation && s != 0 && st.count > sealed) {
      meta_ok = false;
      break;
    }
    if (st.held != en::TapRows{} || st.previous != en::TapRows{}) {
      const auto valid = [&](const en::TapRows& span) {
        return span.first <= sealed && span.preceding <= span.first &&
               span.preceding <= tap->contract.row_carry &&
               std::uint64_t{span.first} + span.count <= layout.context &&
               std::uint64_t{span.count} + tap->contract.row_carry <= tap->cells;
      };
      if (!expect_conversation || s == 0 || st.count == 0 || !tap ||
          tap->contract.cells != model::CellRule::kPerRow || !valid(st.held) ||
          !valid(st.previous)) {
        meta_ok = false;
        break;
      }
      taps.held[s] = st.held;
      taps.previous[s] = st.previous;
    }
    sum_shared += st.shared_blocks;
    sum_private += st.private_blocks;
    meta_ok = st.blocks.size() == std::size_t{st.shared_blocks} + st.private_blocks &&
              st.count <= layout.context;
  }
  if (!meta_ok || sum_shared != entry->shared_blocks || sum_private != entry->private_blocks) {
    if (store_ended_) store_ended_(store_id, MissReason::kIntegrityFailure);
    std::ignore = store.Drop(store_id);
    return miss("its description does not match its blocks");
  }
  if (position == 0) position = sealed;
  if (position > sealed) {
    return miss("the requested prefix passes the entry's count");
  }
  if ((expect_conversation || meta->stages[0].packed) && position != sealed) {
    return miss("a packed snapshot entry restores only at its own count");
  }
  for (std::size_t s = 0; s < stage_count; ++s) {
    if (meta->stages[s].count != 0 && !meta->stages[s].packed &&
        !en::SlotLifecycle::PerPositionOnly(slots.layout(s))) {
      if (store_ended_) store_ended_(store_id, MissReason::kIncompatibleIdentity);
      std::ignore = store.Drop(store_id);
      return miss("a stage's packing does not match its layout");
    }
  }
  struct ReadOp {
    std::uint32_t block = 0;
    std::uint32_t stage = 0;
    bool whole = false;
    bool packed = false;
    en::LiveState::Range page{};
    std::uint64_t extent_index = 0;
    std::vector<en::LiveState::Range> keeps{};
    std::vector<std::pair<en::LiveState::Range, std::uint64_t>> slices{};
  };
  std::vector<en::LiveState::Range> footprint;
  std::vector<en::LiveState::Range> needed;
  std::vector<ReadOp> ops;
  std::vector<std::uint32_t> restored_stage_pos(stage_count, 0);
  bool any_packed_restored = false;
  std::size_t shared_base = 0;
  std::size_t private_base = entry->shared_blocks;
  for (std::size_t s = 0; s < stage_count; ++s) {
    const EntryStageMeta& st = meta->stages[s];
    const model::StateLayoutDerived& layout = slots.layout(s);
    const std::uint32_t s_fp_pos = std::min(position, layout.context);
    if (layout.bytes != 0 && layout.extent == en::kPagedExtent && s_fp_pos != 0) {
      auto used = model::UsedThrough(layout, s_fp_pos);
      if (!used) return miss(used.error());
      std::vector<std::uint64_t> fp_extents;
      for (const model::StateRange& r : *used) {
        for (std::uint64_t e = r.offset / en::kPagedExtent;
             e * en::kPagedExtent < r.offset + r.bytes; ++e) {
          fp_extents.push_back(e);
        }
      }
      std::ranges::sort(fp_extents);
      fp_extents.erase(std::ranges::unique(fp_extents).begin(), fp_extents.end());
      for (const std::uint64_t e : fp_extents) {
        footprint.push_back(
            {.region = static_cast<std::uint32_t>(s),
             .offset = e * en::kPagedExtent,
             .bytes = std::min(en::kPagedExtent, layout.bytes - (e * en::kPagedExtent))});
      }
    }
    const std::uint32_t s_pos = s == 0 ? position : std::min({position, st.count, layout.context});
    const std::size_t s_shared_base = shared_base;
    const std::size_t s_private_base = private_base;
    shared_base += st.shared_blocks;
    private_base += st.private_blocks;
    const bool skip_stage =
        s != 0 && (st.count == 0 || s_pos == 0 || layout.bytes == 0 ||
                   layout.extent != en::kPagedExtent || (st.packed && s_pos != st.count));
    if (skip_stage) {
      taps.held[s] = {};
      taps.previous[s] = {};
      continue;
    }
    auto s_plan = slots.EntryRestorePlan(static_cast<std::uint32_t>(s), s_pos, st.packed);
    if (!s_plan) return miss(s_plan.error());
    restored_stage_pos[s] = std::min(s_pos, st.count - st.lag);
    if (s_plan->is_packed) {
      any_packed_restored = true;
      std::vector<std::size_t> shared_pages;
      for (std::size_t f = 0; f < s_plan->footprint.size(); ++f) {
        if (s_plan->whole[f]) shared_pages.push_back(f);
      }
      if (st.shared_blocks != shared_pages.size() || st.private_blocks != s_plan->pack_extents) {
        if (store_ended_) store_ended_(store_id, MissReason::kIntegrityFailure);
        std::ignore = store.Drop(store_id);
        return miss("the snapshot entry's blocks do not match its count");
      }
      for (std::size_t i = 0; i < shared_pages.size(); ++i) {
        if (st.blocks[i] != s_plan->extents[shared_pages[i]]) {
          if (store_ended_) store_ended_(store_id, MissReason::kIntegrityFailure);
          std::ignore = store.Drop(store_id);
          return miss("the snapshot entry's shared blocks do not match its layout");
        }
        const auto& page = s_plan->footprint[shared_pages[i]];
        needed.push_back(page);
        ops.push_back({.block = static_cast<std::uint32_t>(s_shared_base + i),
                       .stage = static_cast<std::uint32_t>(s),
                       .whole = true,
                       .packed = false,
                       .page = page,
                       .extent_index = s_plan->extents[shared_pages[i]]});
      }
      std::vector<std::vector<std::pair<en::LiveState::Range, std::uint64_t>>> slices_of_pack(
          s_plan->pack_extents);
      for (const auto& c : s_plan->packed) {
        const en::LiveState::Range dest{
            .region = static_cast<std::uint32_t>(s), .offset = c.offset, .bytes = c.bytes};
        needed.push_back(dest);
        slices_of_pack[c.pack / en::kPagedExtent].emplace_back(dest, c.pack % en::kPagedExtent);
      }
      for (std::size_t p = 0; p < s_plan->pack_extents; ++p) {
        if (st.blocks[shared_pages.size() + p] != p) {
          if (store_ended_) store_ended_(store_id, MissReason::kIntegrityFailure);
          std::ignore = store.Drop(store_id);
          return miss("the snapshot entry's packed blocks are out of order");
        }
        ops.push_back({.block = static_cast<std::uint32_t>(s_private_base + p),
                       .stage = static_cast<std::uint32_t>(s),
                       .whole = false,
                       .packed = true,
                       .slices = std::move(slices_of_pack[p])});
      }
    } else {
      for (std::size_t f = 0; f < s_plan->extents.size(); ++f) {
        const auto found = std::ranges::find(st.blocks, s_plan->extents[f]);
        if (found == st.blocks.end()) {
          return miss("the entry's blocks do not cover the prefix");
        }
        const std::size_t local = static_cast<std::size_t>(found - st.blocks.begin());
        const std::uint32_t b_idx = static_cast<std::uint32_t>(
            local < st.shared_blocks ? s_shared_base + local
                                     : s_private_base + (local - st.shared_blocks));
        needed.push_back(s_plan->footprint[f]);
        ops.push_back({.block = b_idx,
                       .stage = static_cast<std::uint32_t>(s),
                       .whole = s_plan->whole[f],
                       .packed = false,
                       .page = s_plan->footprint[f],
                       .extent_index = s_plan->extents[f],
                       .keeps = s_plan->keeps[f]});
      }
    }
  }
  std::ranges::sort(ops, {}, &ReadOp::block);
  std::vector<std::uint32_t> blocks;
  blocks.reserve(ops.size());
  for (const ReadOp& op : ops) blocks.push_back(op.block);
  auto reads =
      store.BeginRestore(store_id, {.shared_blocks = 0, .with_private = false, .blocks = blocks});
  if (!reads) return miss(std::string(spill::ToString(reads.error())));
  const auto end_reads = [&](std::size_t from) {
    for (std::size_t i = from; i < reads->size(); ++i) store.EndRead((*reads)[i].slot);
  };
  if (expect_conversation && UsedStateBytesFor(branch) != 0) {
    if (auto released = ReleaseIdleStateFor(branch, /*may_write_orphaned=*/false); !released) {
      end_reads(0);
      return miss(released.error());
    }
  }
  if (any_packed_restored && UsedStateBytesFor(branch) != 0) {
    end_reads(0);
    std::ignore = Clear(branch, prompt, conversation);
    return miss("its branch still holds state");
  }
  const bool full_footprint = !any_packed_restored && stage_count == 1;
  if (auto prepared = PreparePositionRestoreFor(
          branch, position, position, footprint, KeptLayout(), full_footprint,
          /*mutable_ranges=*/false,
          full_footprint ? std::span<const en::LiveState::Range>{} : needed);
      !prepared) {
    end_reads(0);
    if (StateRefusedFor(branch) && StateUsableFor(branch)) return Error(prepared.error());
    return miss(prepared.error());
  }
  // Single shared read-ring loop (read ahead into FileTransfers slots, wait,
  // verify XXH3, corrupt/drop on mismatch, unpack or copy, drain, provenance).
  en::FileTransfers* io = entry_io_;
  std::vector<std::uint32_t> ring;
  for (std::uint32_t i = 0; io != nullptr && i < io->slots(); ++i) {
    if (io->usable(i) && !io->busy(i)) ring.push_back(i);
  }
  const auto abort_prepared_restore = [&] {
    if (!expect_conversation) {
      std::ignore = Clear(branch, prompt, conversation);
    } else if (!ReleaseIdleStateFor(branch, /*may_write_orphaned=*/false)) {
      branch.needs_clear_ = true;
    }
  };
  if (ring.empty() || reads->size() != ops.size()) {
    end_reads(0);
    abort_prepared_restore();
    if (ring.empty() && expect_conversation) {
      return Error("no staging for its reads");
    }
    return miss(ring.empty() ? "no staging for its reads" : "its reads are not its blocks");
  }
  std::vector<spill::EntryId> corrupt;
  std::vector<std::byte> scratch;
  std::string why;
  std::vector<bool> ended(ops.size(), false);
  const auto slot_of = [&](std::size_t r) { return ring[r % ring.size()]; };
  const auto start = [&](std::size_t r) {
    const spill::Transfer& t = (*reads)[r];
    if (t.bytes > io->slot_bytes()) {
      if (why.empty()) why = "a slot is not one block";
      return false;
    }
    if (auto started = io->Start(slot_of(r), EntryFd(t.fd, /*write=*/false), t.offset, t.bytes,
                                 /*write=*/false);
        !started) {
      if (why.empty()) why = started.error();
      return false;
    }
    return true;
  };
  std::size_t issued = 0;
  while (issued < ops.size() && issued < ring.size() && start(issued)) ++issued;
  std::vector<std::vector<std::pair<std::uint64_t, spill::SlotRef>>> whole_by_stage(stage_count);
  for (std::size_t r = 0; r < ops.size() && why.empty(); ++r) {
    if (r >= issued) break;
    const spill::Transfer& t = (*reads)[r];
    const ReadOp& op = ops[r];
    const std::uint32_t at = slot_of(r);
    const en::FileTransfers::Result read = io->Wait(at);
    std::byte* bytes = io->memory(at);
    const std::span<const std::byte> slot_bytes(bytes, t.bytes);
    if (read.outcome == en::FileTransfers::Outcome::kNotStarted) {
      why = std::format("reading a slot: {}", read.why);
    } else if (read.outcome != en::FileTransfers::Outcome::kDone) {
      why = std::format("reading a slot: {}", read.why);
      const auto gone = store.Corrupt(t.slot);
      corrupt.insert(corrupt.end(), gone.begin(), gone.end());
    } else if (!store.Verify(t, slot_bytes)) {
      why = "a slot's digest differs from what was written";
      const auto gone = store.Corrupt(t.slot);
      corrupt.insert(corrupt.end(), gone.begin(), gone.end());
    }
    store.EndRead(t.slot);
    ended[r] = true;
    if (!why.empty()) break;
    if (op.packed) {
      for (const auto& [dest, off] : op.slices) {
        if (off + dest.bytes > t.bytes) {
          why = "a packed slice passes its slot";
          break;
        }
        en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
        const en::LiveState::Range in[] = {dest};
        if (auto copied =
                CopyCheckpointStateFor(branch, bytes + off, in, /*to_host=*/false, &retirement, {});
            !copied) {
          if (retirement == en::LiveState::CopyRetirement::kUnproven) io->Lose(at);
          why = copied.error();
          break;
        }
      }
      if (!why.empty()) break;
    } else {
      if (op.page.bytes > t.bytes) {
        why = "a slot is not one block";
        break;
      }
      if (!op.whole) KeepOnly(bytes, op.page, op.keeps, scratch);
      en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
      const en::LiveState::Range in[] = {op.page};
      if (auto copied =
              CopyCheckpointStateFor(branch, bytes, in, /*to_host=*/false, &retirement, {});
          !copied) {
        if (retirement == en::LiveState::CopyRetirement::kUnproven) io->Lose(at);
        why = copied.error();
        break;
      }
      if (op.whole) whole_by_stage[op.stage].emplace_back(op.extent_index, t.slot);
    }
    if (issued < ops.size() && start(issued)) ++issued;
  }
  for (std::size_t r = 0; r < ops.size(); ++r) {
    if (ended[r]) continue;
    if (r < issued) std::ignore = io->Wait(slot_of(r));
    store.EndRead((*reads)[r].slot);
    ended[r] = true;
  }
  for (const spill::EntryId id : corrupt) {
    if (store_ended_) store_ended_(id, MissReason::kIntegrityFailure);
  }
  if (!why.empty()) {
    abort_prepared_restore();
    return miss(why);
  }
  if (auto completed = CompletePositionRestoreFor(branch, position); !completed) {
    abort_prepared_restore();
    return miss(completed.error());
  }
  // CompleteRestore invalidates the old feature spans. The conversation
  // restores the exact tap cells, including the previous verify's carry.
  if (expect_conversation) {
    if (auto restored = runner_->RestoreTapRows(slot, taps); !restored)
      return miss(restored.error());
  }
  // Per-stage drafter cursor catch-up (R5b2f2 follow-up): any skipped or
  // partial paged drafter stage gets its cursor set to min(positions, st.count)
  // (0 when skipped) so CatchUpPrompt rebuilds only the missing rows.
  if (speculative_ && stage_count > 1) {
    bool partial_drafter = false;
    for (std::size_t s = 1; s < stage_count; ++s) {
      const auto& layout = slots.layout(s);
      if (layout.bytes == 0 || layout.extent != en::kPagedExtent) continue;
      if (restored_stage_pos[s] < position) partial_drafter = true;
    }
    if (partial_drafter) {
      speculative_->Reset(slot);
      for (std::size_t s = 1; s < stage_count; ++s) {
        const auto& layout = slots.layout(s);
        if (layout.bytes == 0 || layout.extent != en::kPagedExtent) continue;
        speculative_->SetStageCursor(slot, s, restored_stage_pos[s]);
      }
      if (slot < reset_.size()) reset_[slot] = false;
    }
  }
  if (!restored_blocks_.empty()) {
    std::vector<catalog::ExtentId> known;
    for (const auto& [id, block] : restored_blocks_) known.push_back(id);
    const std::vector<bool> live = slots.Cataloged(known);
    for (std::size_t i = 0; i < known.size(); ++i) {
      if (!live[i]) restored_blocks_.erase(known[i]);
    }
  }
  for (std::size_t s = 0; s < stage_count; ++s) {
    if (whole_by_stage[s].empty()) continue;
    std::vector<std::uint64_t> indices;
    indices.reserve(whole_by_stage[s].size());
    for (const auto& [index, ref] : whole_by_stage[s]) indices.push_back(index);
    if (auto generations = slots.BlockGenerations(slot, indices, static_cast<std::uint32_t>(s));
        generations) {
      for (std::size_t i = 0; i < whole_by_stage[s].size(); ++i) {
        restored_blocks_[(*generations)[i].first] = RestoredBlock{
            .generation = (*generations)[i].second, .slot = whole_by_stage[s][i].second};
      }
    }
  }
  if (out_meta != nullptr) *out_meta = std::move(*meta);
  ++entry_restores_;
  if (position < sealed) ++partial_entry_restores_;
  return true;
}

std::expected<bool, std::string> Llm::RestoreEntryFor(Branch& branch,
                                                      const Branch::EntryOffer& offer,
                                                      const PromptSession* prompt,
                                                      Conversation conversation) {
  if (offer.reuse == 0 || offer.spilled == 0) return false;
  return ReadStoreEntryInto(branch, offer.spilled, static_cast<std::uint32_t>(offer.reuse), prompt,
                            conversation, /*expect_conversation=*/false);
}

Status Llm::RecordFollowerTokens(std::uint32_t slot, std::uint32_t past,
                                 std::span<const std::int32_t> tokens) {
  auto owner = branch(slot);
  if (!owner) return Error(owner.error());
  auto& b = **owner;
  if (past > b.history_.size() ||
      !ReserveTokens(b, b.history_, b.history_charge_, past + tokens.size()))
    return Error("cannot retain paired history");
  b.history_.resize(past);
  b.history_.insert(b.history_.end(), tokens.begin(), tokens.end());
  b.needs_clear_ = false;
  b.store_entry_clean_ = false;
  b.store_entry_evicted_ = false;
  return {};
}

std::expected<Llm::BranchSpillPlan, std::string> Llm::PrepareBranchSpill(
    Branch& branch, std::int64_t used_unix_ms) {
  CheckBranch(branch);
  BranchSpillPlan out;
  out.owner = this;
  if (!has_entry_store() || node_ == nullptr || entry_writes_ == nullptr ||
      branch.history_.empty() || branch.needs_clear_ || !StateUsableFor(branch)) {
    return Error("no usable state to spill");
  }
  if (branch.store_entry_evicted_) {
    out.already_clean = true;
    return out;
  }
  if (branch.store_entry_ != 0 && branch.store_entry_clean_) {
    if (const spill::SpilledEntry* existing = entry_store_->Find(branch.store_entry_);
        existing != nullptr && existing->state == spill::EntryState::kSpilled) {
      out.already_clean = true;
      return out;
    }
    branch.store_entry_ = 0;
    branch.store_entry_clean_ = false;
  }
  // Ensure any verify's owed restore has completed so the spill holds the
  // settled state whole.
  if (BranchIdle(branch)) (void)SettleIdle(branch);
  en::SlotLifecycle& slots = runner_->slots();
  const std::uint32_t slot = Slot(branch);
  const std::uint32_t positions = slots.positions(slot);
  if (!slots.usable(slot) || positions == 0 || positions > branch.history_.size()) {
    return Error("no settled state to spill");
  }
  bool all_per_position = slots.stages() > 0 && slots.layout(0).extent == en::kPagedExtent;
  for (std::size_t s = 0; all_per_position && s < slots.stages(); ++s) {
    if (slots.layout(s).bytes == 0) continue;
    all_per_position = slots.layout(s).extent == en::kPagedExtent &&
                       en::SlotLifecycle::PerPositionOnly(slots.layout(s));
  }
  std::vector<std::uint32_t> cursors;
  std::expected<PublishedBlocks, std::string> claimed =
      (all_per_position && !slots.owed(slot) && !slots.verify_pending(slot) &&
       positions == branch.history_.size())
          ? PublishBlocks(branch)
          : SnapshotEntryBlocks(branch, std::numeric_limits<std::uint64_t>::max(),
                                /*describe=*/false, /*count_input_end=*/true, &cursors);
  if (!claimed) return std::unexpected(claimed.error());
  if (claimed->claim == 0) return Error("no state blocks to spill");
  out.claim = claimed->claim;
  const std::uint32_t count =
      claimed->count != 0 ? static_cast<std::uint32_t>(claimed->count) : positions;
  EntryMeta meta;
  meta.entry_class = EntryClass::kContinuation;
  meta.domain = {.artifact_id = ArtifactId(), .plan_id = KeptLayout(), .conditioning = {}};
  meta.restore.rule =
      all_per_position ? RestorePoints::Rule::kAnyPosition : RestorePoints::Rule::kSnapshots;
  if (!all_per_position) meta.restore.snapshots = {count};
  meta.conversation = true;
  meta.slot = BranchIndex(branch);
  const auto words = TurnDecodingStateFor(branch).Save();
  meta.decoding.assign(words.begin(), words.end());
  if (slots.stages() > 1 && claimed->stage_counts.size() == slots.stages()) {
    for (const std::uint32_t sc : claimed->stage_counts) {
      meta.stages.push_back({.count = sc});
    }
  } else {
    meta.stages.resize(slots.stages());
    for (std::size_t s = 0; s < slots.stages(); ++s) {
      meta.stages[s].count =
          (s == 0 || (slots.layout(s).bytes != 0 && slots.layout(s).extent == en::kPagedExtent))
              ? count
              : 0U;
    }
  }
  const auto taps = runner_->SaveTapRows(slot);
  for (std::size_t s = 1; s < taps.stages; ++s) {
    if (meta.stages[s].count == 0) continue;
    if (!cursors.empty()) meta.stages[s].lag = meta.stages[s].count - cursors[s];
    meta.stages[s].held = taps.held[s];
    meta.stages[s].previous = taps.previous[s];
  }
  const std::span<const std::int32_t> tokens(branch.history_.data(), positions);
  if (!pair_domain_.empty()) {
    auto digest = base::Sha256()
                      .Update(pair_domain_)
                      .Update(std::format("/{}:{}/", slot, positions))
                      .Update(std::as_bytes(tokens))
                      .Finish();
    std::uint64_t id = 0;
    for (unsigned i = 0; i < 8; ++i) id = (id << 8) | digest[i];
    meta.pair =
        PairEntry{id, base::ToHex(digest), pair_rank_, (std::uint64_t{slot} << 32) | positions};
  }
  auto entry_plan = PrepareEntrySpill(out.claim, tokens, used_unix_ms, std::move(meta));
  if (!entry_plan) return std::unexpected(entry_plan.error());
  out.entry = std::move(*entry_plan);
  return out;
}

Status Llm::SpillForPairSwap(Branch& branch, std::uint64_t& written) {
  if (!pair_action_) return Error("missing pair coordinator");
  if (has_entry_store()) {
    auto plan = PrepareBranchSpill(branch, serving_support::UnixMs(LastUsed(branch)));
    if (!plan) return Error(plan.error());
    auto result = WriteBranchSpill(branch, std::move(*plan));
    if (result.store && branch.store_entry_evicted_) {
      written += result.written;
      return {};
    }
  }
  // A refused write on either rank leaves the live state in place. Retire
  // any previous backing before Go so DropUnwritten cannot nest a phase.
  DropStoreEntry(branch);
  if (!pair_action_(pair::Verb::kClear,
                    {0, "drop unwritten branch", 0, std::uint64_t{Slot(branch)} << 32}))
    return Error("paired state drop failed");
  return {};
}

bool Llm::CommitPairedSpill(Branch& branch, std::uint64_t id) {
  branch.store_entry_ = id;
  SourceChanged(branch, SourceChange::kLost);
  branch.store_entry_clean_ = true;
  if (!ReleaseIdleStateFor(branch, false)) {
    branch.needs_clear_ = true;
    return false;
  }
  branch.store_entry_evicted_ = true;
  return true;
}

Llm::EntrySpillResult Llm::WriteBranchSpill(Branch& branch, BranchSpillPlan plan, bool drop_state) {
  EntrySpillResult out{.store = 0, .refused = MissReason::kEvicted, .written = 0};
  const auto started = Clock::now();
  if (plan.already_clean && branch.store_entry_ != 0) {
    if (pair_action_ && drop_state && !branch.store_entry_evicted_) {
      auto identity = entry_store_->PairVote(branch.store_entry_);
      if (!identity || !pair_action_(pair::Verb::kSpill, *identity)) return out;
    }
    out.store = branch.store_entry_;
    out.refused = MissReason::kNone;
    branch.store_entry_clean_ = true;
    if (drop_state && !branch.store_entry_evicted_) {
      // Detach own resting entries before ReleaseIdleStateFor sends kEnded so
      // they survive the branch's eviction onto the store (deduping shared
      // blocks when spilled); restore store_entry_clean_ since the store
      // entry just written still holds this exact state.
      SourceChanged(branch, SourceChange::kLost);
      branch.store_entry_clean_ = true;
      if (auto released = ReleaseIdleStateFor(branch, /*may_write_orphaned=*/false); !released) {
        Say(std::format("{}: releasing unchanged state left backing behind ({})", name_,
                        released.error()));
      } else {
        branch.store_entry_evicted_ = true;
      }
    }
    return out;
  }
  if (!plan.entry) return out;
  const std::uint64_t old_store = branch.store_entry_;
  out = WriteEntrySpill(std::move(*plan.entry));
  plan.entry.reset();
  DropTempClaim(node_, plan.claim);
  if (runner_) runner_->slots().CollectRetiredState();
  if (out.store == 0) return out;
  if (pair_action_) {
    auto identity = entry_store_->PairVote(out.store);
    if (!identity || !pair_action_(pair::Verb::kSpill, *identity)) {
      (void)entry_store_->Drop(out.store);
      out.store = 0;
      out.refused = MissReason::kEvicted;
      return out;
    }
  }
  branch.store_entry_ = out.store;
  branch.store_entry_clean_ = true;
  if (old_store != 0 && old_store != out.store && entry_store_ != nullptr) {
    if (pair_action_) {
      if (auto old = entry_store_->PairVote(old_store)) (void)pair_action_(pair::Verb::kDrop, *old);
    } else
      std::ignore = entry_store_->Drop(old_store);
  }
  const double spill_seconds = Seconds(Clock::now() - started);
  ++spill_stats_.spills;
  spill_stats_.spilled_bytes += out.written;
  spill_stats_.spill_seconds += spill_seconds;
  branch.paged_.spilled_bytes += out.written;
  branch.paged_.spill_seconds += spill_seconds;
  if (drop_state && !pair_action_) {
    SourceChanged(branch, SourceChange::kLost);
    branch.store_entry_clean_ = true;
    if (auto released = ReleaseIdleStateFor(branch, /*may_write_orphaned=*/false); !released) {
      Say(std::format("{}: dropping spilled conversation left backing behind ({})", name_,
                      released.error()));
    } else {
      branch.store_entry_evicted_ = true;
    }
  }
  return out;
}

std::expected<bool, std::string> Llm::RestoreBranchFromStore(Branch& branch) {
  CheckBranch(branch);
  if (branch.store_entry_ == 0 || !has_entry_store()) return false;
  const std::uint64_t store_id = branch.store_entry_;
  if (pair_action_) {
    auto identity = entry_store_->PairVote(store_id);
    if (!identity || !pair_action_(pair::Verb::kRestore, *identity))
      return Error("paired restore verification failed");
    return true;
  }
  return RestoreLocalBranch(branch);
}

std::expected<bool, std::string> Llm::RestoreLocalBranch(Branch& branch) {
  const auto store_id = branch.store_entry_;
  const auto started = Clock::now();
  EntryMeta meta;
  auto restored = ReadStoreEntryInto(branch, store_id, /*position=*/0, /*prompt=*/nullptr,
                                     Conversation::kContinues, /*expect_conversation=*/true, &meta);
  if (!restored) return restored;
  if (!*restored) {
    // Store entry missing, corrupt, or incompatible: forget it, drop any
    // orphaned store record, mark the branch for clear, and drop non-held
    // history so the next turn recomputes cleanly.
    branch.needs_clear_ = true;
    if (branch.store_entry_ == store_id) {
      branch.store_entry_ = 0;
      branch.store_entry_clean_ = false;
      branch.store_entry_evicted_ = false;
    }
    if (entry_store_ != nullptr && entry_store_->Find(store_id) != nullptr) {
      if (store_ended_) store_ended_(store_id, MissReason::kIntegrityFailure);
      std::ignore = entry_store_->Drop(store_id);
    }
    if (!branch.HeldByContinuation()) {
      branch.turn_checkpoints_.clear();
      branch.score_rows_ = {};
      ReleaseHistory(branch);
      if (UsedStateBytesFor(branch) == 0) branch.needs_clear_ = false;
    }
    return false;
  }
  if (!meta.decoding.empty()) {
    const double cost = BranchDecoding(branch).relative_cost();
    if (const auto loaded = execution::DraftSchedule::Load(meta.decoding);
        loaded.has_value() && loaded->maximum() == BranchDecoding(branch).maximum()) {
      RestoreTurnDecodingStateFor(branch, loaded->WithCost(cost));
    }
  }
  branch.store_entry_clean_ = true;
  branch.store_entry_evicted_ = false;
  if (entry_store_ != nullptr) entry_store_->Touch(store_id, serving_support::NowUnixMs());
  const double restore_seconds = Seconds(Clock::now() - started);
  const std::uint64_t bytes = entry_store_ != nullptr && entry_store_->Find(store_id) != nullptr
                                  ? std::uint64_t{entry_store_->Find(store_id)->shared_blocks +
                                                  entry_store_->Find(store_id)->private_blocks} *
                                        entry_store_->slot_bytes()
                                  : 0U;
  ++spill_stats_.restores;
  spill_stats_.restored_bytes += bytes;
  spill_stats_.restore_seconds += restore_seconds;
  branch.paged_.restored_bytes += bytes;
  branch.paged_.restore_seconds += restore_seconds;
  return true;
}

void Llm::DropStoreEntry(Branch& branch) {
  const std::uint64_t id = std::exchange(branch.store_entry_, 0);
  branch.store_entry_clean_ = false;
  branch.store_entry_evicted_ = false;
  branch.release_.reset();
  if (id != 0 && entry_store_ != nullptr) {
    if (pair_action_) {
      if (auto identity = entry_store_->PairVote(id);
          identity && pair_action_(pair::Verb::kDrop, *identity))
        return;
    }
    std::ignore = entry_store_->Drop(id);
  }
}

void Llm::MarkStoreEntryDirty(Branch& branch) { branch.store_entry_clean_ = false; }

void Llm::ReleaseBranchSpills(std::string_view scope, std::optional<Affinity> affinity,
                              std::uint64_t lineage) {
  for (std::uint32_t slot = 0; slot < branch_count_; ++slot) {
    Branch& branch = slot == 0 ? default_branch_ : *extra_branches_[slot - 1];
    if (!branch.release_ || branch.release_->scope != scope) continue;
    const bool by_affinity = affinity && branch.release_->affinity == affinity;
    const bool by_lineage = lineage != 0 && branch.release_->lineage == lineage;
    if (!by_affinity && !by_lineage) continue;
    if (branch.HeldByContinuation()) continue;
    const std::uint64_t id = branch.store_entry_;
    if (branch.store_entry_evicted_) {
      branch.release_.reset();
      if (id != 0) {
        if (entry_store_ != nullptr) std::ignore = entry_store_->Drop(id);
        StoreEntryEnded(id, MissReason::kReleased);
      } else {
        branch.turn_checkpoints_.clear();
        branch.score_rows_ = {};
        ReleaseHistory(branch);
        branch.needs_clear_ = false;
        branch.history_used_ = Clock::now();
      }
    } else {
      // Resident branch (D-007): release drops eligibility and any stale
      // spilled copy, never resident memory.
      branch.release_.reset();
      if (id != 0) DropStoreEntry(branch);
    }
  }
}

void Llm::StoreEntryEnded(std::uint64_t store, MissReason /*reason*/) {
  if (store == 0) return;
  for (std::uint32_t slot = 0; slot < branch_count_; ++slot) {
    Branch& branch = slot == 0 ? default_branch_ : *extra_branches_[slot - 1];
    if (branch.store_entry_ != store) continue;
    const bool was_evicted = branch.store_entry_evicted_;
    branch.store_entry_ = 0;
    branch.store_entry_clean_ = false;
    branch.store_entry_evicted_ = false;
    if (was_evicted && !branch.HeldByContinuation()) {
      branch.turn_checkpoints_.clear();
      branch.score_rows_ = {};
      ReleaseHistory(branch);
      branch.needs_clear_ = false;
      branch.history_used_ = Clock::now();
    }
  }
}

bool Llm::AdoptStoredConversation(std::uint64_t store, const spill::SpilledEntry& entry,
                                  const EntryMeta& meta, MemoryCharge token_charge) {
  if (store == 0 || !meta.conversation || meta.slot >= branch_count_ || entry.tokens.empty()) {
    return false;
  }
  Branch& branch = meta.slot == 0 ? default_branch_ : *extra_branches_[meta.slot - 1];
  if (branch.store_entry_ != 0 || !branch.history_.empty()) return false;
  if (!meta.decoding.empty()) {
    const double cost = BranchDecoding(branch).relative_cost();
    const auto loaded = execution::DraftSchedule::Load(meta.decoding);
    if (!loaded.has_value() || loaded->maximum() != BranchDecoding(branch).maximum()) {
      return false;
    }
    RestoreTurnDecodingStateFor(branch, loaded->WithCost(cost));
  }
  ReleaseHistory(branch);
  branch.history_ = entry.tokens;
  branch.history_charge_ = std::move(token_charge);
  branch.needs_clear_ = false;
  branch.history_used_ = serving_support::SteadyAt(entry.used_unix_ms);
  branch.store_entry_ = store;
  branch.store_entry_clean_ = true;
  branch.store_entry_evicted_ = true;
  return true;
}

}  // namespace llmp::runtime
