// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Retained entries on the entry spill store (M6 R5b2c; D-055 as amended
// 2026-12-17; docs/retention-policy.md "The entry store in serving"): an
// LLM's side of moving an entry's state onto the store block by block and
// restoring it into a branch.
//
// Both run on the driver thread, between jobs, as a turn checkpoint's
// capture and restore do, but their I/O runs on the node's storage lane
// (M6 R5b2e; engine::FileTransfers): a few pinned staging slots, each
// block's device copy into a free slot and its hash on the driver, its
// write (or read) on the lane, several in flight; the driver waits only for
// a slot it needs again and, at the end, for every transfer to retire. The
// claim (the source blocks) stays held until the last write retired; a
// write that failed, was cancelled or moved short never publishes its slot
// (SpillStore::FinishWrite), and one never started gives its charge back.
// None runs under the catalog's or scheduler's lock. A slot's digest is its
// bytes' XXH3-128 as they were written; a restore checks each slot in host
// memory before its device copy (spill::SpillStore::Verify), and a mismatch
// ends every entry using the block (Corrupt) and recomputes. No token or
// state content is logged (D-014).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/xxh3.h"
#include "catalog/catalog.h"
#include "engine/checkpoint_file.h"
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
// it does not map whole (SlotLifecycle::EntryRestorePlan), so a spilled
// private block holds no rows at or past the entry's length (a later
// turn's, appended in place) and a restored one gets none either.
void KeepOnly(std::byte* bytes, const en::LiveState::Range& page,
              std::span<const en::LiveState::Range> keeps, std::vector<std::byte>& scratch) {
  scratch.assign(page.bytes, std::byte{0});
  for (const en::LiveState::Range& k : keeps) {
    std::memcpy(scratch.data() + (k.offset - page.offset), bytes + (k.offset - page.offset),
                k.bytes);
  }
  std::memcpy(bytes, scratch.data(), page.bytes);
}

}  // namespace

std::expected<Llm::EntrySpillPlan, std::string> Llm::PrepareEntrySpill(
    StateHandle claim, std::span<const std::int32_t> tokens, std::int64_t used_unix_ms,
    EntryMeta meta) {
  if (!has_entry_store() || node_ == nullptr || entry_writes_ == nullptr || claim == 0 ||
      tokens.empty()) {
    return std::unexpected("no entry store");
  }
  spill::SpillStore& store = *entry_store_;
  en::SlotLifecycle& slots = runner_->slots();
  const auto count = meta.count != 0 ? meta.count : static_cast<std::uint32_t>(tokens.size());
  if (count == 0 || count > tokens.size()) {
    return std::unexpected("an entry's count is past its tokens");
  }
  const std::size_t stage_count = slots.stages();
  std::vector<std::uint32_t> stage_counts;
  if (stage_count > 1) {
    if (meta.stages.size() != stage_count || meta.stages[0].count != count) {
      return std::unexpected("a multi-stage entry must name every stage's sealed count");
    }
    stage_counts.reserve(stage_count);
    for (const auto& st : meta.stages) stage_counts.push_back(st.count);
  } else {
    meta.stages.clear();
  }
  auto extents = slots.EntryExtents(catalog::ClaimFromHandle(claim), count, stage_counts);
  if (!extents) return std::unexpected(extents.error());
  EntrySpillPlan plan;
  if (stage_count == 1) {
    // Packed when EntryExtents found pack extents (a snapshot entry, or a
    // shared-prefix entry created via SnapshotEntry on a per-position layout).
    const bool is_packed = std::ranges::any_of(*extents, &en::SlotLifecycle::EntryExtent::packed);
    // The rows a fork at its length keeps of each block (the restore's
    // plan): a private block is written with only those (or, for a packed
    // snapshot entry, its pack extents already hold only its used cells).
    auto keep = slots.EntryRestorePlan(count, is_packed);
    if (!keep) return std::unexpected(keep.error());
    plan.keep = std::move(*keep);
  } else {
    plan.stage_keeps.resize(stage_count);
    for (std::size_t s = 0; s < stage_count; ++s) {
      const std::uint32_t s_count = stage_counts[s];
      if (s_count == 0 || slots.layout(s).bytes == 0 ||
          slots.layout(s).extent != en::kPagedExtent) {
        continue;
      }
      const bool s_packed =
          std::ranges::any_of(*extents, [&](const auto& x) { return x.stage == s && x.packed; });
      auto keep = slots.EntryRestorePlan(static_cast<std::uint32_t>(s), s_count, s_packed);
      if (!keep) return std::unexpected(keep.error());
      plan.stage_keeps[s] = std::move(*keep);
    }
    plan.keep = plan.stage_keeps[0];
  }
  // The store's block order: the whole blocks (its shared lineage) in
  // (stage, offset) order, then the rest (its private blocks).
  for (const auto& x : *extents) (x.whole ? plan.shared : plan.privates).push_back(x);
  const std::uint64_t incarnation = node_->catalog().incarnation();
  plan.spec.artifact = meta.domain.artifact_id;
  plan.spec.layout = KeptLayout();
  plan.spec.tokens.assign(tokens.begin(), tokens.end());
  plan.spec.used_unix_ms = used_unix_ms;
  meta.count = count;
  meta.packed = stage_count == 1 ? plan.keep.is_packed
                                 : std::ranges::any_of(plan.stage_keeps,
                                                       &en::SlotLifecycle::EntryRestore::is_packed);
  meta.blocks.clear();
  if (stage_count > 1) {
    for (std::size_t s = 0; s < stage_count; ++s) {
      meta.stages[s].packed = plan.stage_keeps[s].is_packed;
      meta.stages[s].shared_blocks = 0;
      meta.stages[s].private_blocks = 0;
      meta.stages[s].blocks.clear();
    }
  }
  std::optional<en::CheckpointStaging> staging;
  for (const auto& x : plan.shared) {
    const spill::BlockKey key{
        .incarnation = incarnation, .lineage = x.lineage, .generation = x.generation};
    plan.spec.shared.push_back(key);
    if (stage_count == 1) {
      meta.blocks.push_back(x.index);
    } else {
      ++meta.stages[x.stage].shared_blocks;
      meta.stages[x.stage].blocks.push_back(x.index);
    }
    // Restored from the store and unchanged since: its slot is this block
    // (its key bound to it), so the spill writes it no more. A changed
    // content generation rules it out at once, but the same one does not
    // prove it unchanged (its branch's writer appends over an unclaimed
    // block in place unseen, catalog.h), so its bytes now are hashed
    // against the slot's digest (a device copy, never a write).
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
        plan.stopped = true;  // the staging may still change: nothing more through it
      }
    }
    // Checked and not this slot's any more: forgotten. Once the staging
    // stopped, the rest are left unchecked (still known: a later spill
    // hashes them again before binding).
    if (!bound && !plan.stopped) restored_blocks_.erase(it);
  }
  if (stage_count == 1) {
    for (std::size_t p = 0; p < plan.privates.size(); ++p) {
      meta.blocks.push_back(plan.keep.is_packed ? p : plan.privates[p].index);
    }
  } else {
    std::vector<std::size_t> pack_p(stage_count, 0);
    for (const auto& x : plan.privates) {
      const bool s_packed = plan.stage_keeps[x.stage].is_packed;
      ++meta.stages[x.stage].private_blocks;
      meta.stages[x.stage].blocks.push_back(s_packed ? pack_p[x.stage]++ : x.index);
    }
  }
  plan.spec.private_blocks = static_cast<std::uint32_t>(plan.privates.size());
  plan.spec.meta = EncodeEntryMeta(meta);
  // What it newly writes (the gate's size), its known shared blocks held
  // meanwhile so making room for those never frees one it claims.
  plan.held = spill::Holding(store, store.Hold(plan.spec.shared, plan.spec.private_blocks));
  plan.read_bytes =
      (std::uint64_t{plan.spec.shared.size()} + plan.spec.private_blocks) * store.slot_bytes();
  return plan;
}

Llm::EntrySpillResult Llm::WriteEntrySpill(EntrySpillPlan plan) {
  EntrySpillResult out{.store = 0, .refused = MissReason::kEvicted, .written = 0};
  if (!has_entry_store() || node_ == nullptr || entry_writes_ == nullptr) {
    return out;  // the plan's holds go with it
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
  // Its references taken (or refused): the holds have done their part.
  plan.held.Release();
  if (!begun) {
    out.refused = ReasonOf(begun.error());
    return out;
  }
  // The storage lane's staging slots, only for a spill that writes (one
  // whose every block is already on the store moves nothing); none usable
  // refunds every write.
  en::FileTransfers* io = entry_io_;
  if (!stopped && !begun->writes.empty() && (io == nullptr || io->usable_slots() == 0)) {
    why = "no staging for its writes";
    stopped = true;
  }
  // Each new slot's write in flight in a staging slot: the store's slot,
  // the digest of what was handed to the lane, its bytes.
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
  // A staging slot's write retired: published, or failed (the first
  // failure stops the rest; those never started are refunded).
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
  std::uint32_t next = 0;  // the staging slots in turn
  for (const spill::Transfer& t : begun->writes) {
    // A free staging slot: the next usable one, its write retired first.
    std::optional<std::uint32_t> at;
    if (!stopped) {
      for (std::uint32_t n = 0; n < io->slots() && !at; ++n) {
        const std::uint32_t i = (next + n) % io->slots();
        // Its own (a write of this spill's, retired below) or free: never
        // one another transfer still owns.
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
      // A copy whose end is unproven may still change the slot: never used again.
      if (retirement == en::LiveState::CopyRetirement::kUnproven) io->Lose(i);
      why = copied.error();
      stopped = true;
      settle(t.slot, spill::WriteOutcome::kNotStarted);
      continue;
    }
    // A private block of a per-position entry: only the rows below the
    // entry's length, the rest zero (a whole block holds none past it; a
    // packed snapshot extent already holds only its used cells, its unused
    // tail zeroed below).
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
  // Every write in flight retired before anything is published or the
  // claim (its source blocks) can be dropped.
  for (std::uint32_t i = 0; i < writing.size(); ++i) {
    if (writing[i]) retire(i);
  }
  // Another entry a failed slot ended (none waits on this one's writes
  // here, but a shared slot it was written for may be another's).
  for (const spill::EntryId id : failed) {
    if (id != begun->entry && store_ended_) store_ended_(id, MissReason::kSpillFull);
  }
  const spill::SpilledEntry* spilled = store.Find(begun->entry);
  if (spilled == nullptr || spilled->state != spill::EntryState::kSpilled) {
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

std::expected<bool, std::string> Llm::RestoreEntryFor(Branch& branch,
                                                      const Branch::EntryOffer& offer,
                                                      const PromptSession* prompt,
                                                      Conversation conversation) {
  if (!has_entry_store() || node_ == nullptr || offer.reuse == 0 || offer.spilled == 0) {
    return false;
  }
  spill::SpillStore& store = *entry_store_;
  en::SlotLifecycle& slots = runner_->slots();
  const auto position = static_cast<std::uint32_t>(offer.reuse);
  const std::uint32_t slot = Slot(branch);
  const auto miss = [&](std::string_view why) {
    Say(
        std::format("{}: a spilled entry's state of {} tokens was not restored ({}): the prompt "
                    "is prefilled from its start",
                    name_, position, why));
    return false;
  };
  const spill::SpilledEntry* entry = store.Find(offer.spilled);
  if (entry == nullptr || entry->state != spill::EntryState::kSpilled) {
    return miss("it is no longer on the store");
  }
  if (entry->layout != KeptLayout()) {
    // Another plan or layout: its state is not this branch's to read.
    if (store_ended_) store_ended_(offer.spilled, MissReason::kIncompatibleIdentity);
    std::ignore = store.Drop(offer.spilled);
    return miss("its layout is not this model's");
  }
  auto meta = ParseEntryMeta(entry->meta);
  if (!meta) {
    if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
    std::ignore = store.Drop(offer.spilled);
    return miss(meta.error());
  }
  if (!meta->stages.empty()) {
    // Multi-stage entry (R5b2f2): validate per-stage metadata, build full
    // footprint across all stages (so ValidateFootprint passes), and read
    // only the store blocks needed for this prefix.
    const std::size_t stage_count = slots.stages();
    std::size_t sum_shared = 0;
    std::size_t sum_private = 0;
    bool meta_ok = meta->stages.size() == stage_count && meta->blocks.empty() && meta->count != 0 &&
                   meta->count <= entry->tokens.size() && meta->stages[0].count == meta->count;
    for (std::size_t s = 0; meta_ok && s < stage_count; ++s) {
      const EntryStageMeta& st = meta->stages[s];
      sum_shared += st.shared_blocks;
      sum_private += st.private_blocks;
      meta_ok = st.blocks.size() == std::size_t{st.shared_blocks} + st.private_blocks &&
                st.count <= slots.layout(s).context;
    }
    if (!meta_ok || sum_shared != entry->shared_blocks || sum_private != entry->private_blocks) {
      if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
      std::ignore = store.Drop(offer.spilled);
      return miss("the multi-stage entry's description does not match its blocks");
    }
    if (position > meta->count) {
      return miss("the requested prefix passes the entry's count");
    }
    if (meta->stages[0].packed && position != meta->count) {
      return miss("a packed snapshot entry restores only at its own count");
    }
    for (std::size_t s = 0; s < stage_count; ++s) {
      if (meta->stages[s].count != 0 && !meta->stages[s].packed &&
          !en::SlotLifecycle::PerPositionOnly(slots.layout(s))) {
        if (store_ended_) store_ended_(offer.spilled, MissReason::kIncompatibleIdentity);
        std::ignore = store.Drop(offer.spilled);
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
      std::vector<std::pair<en::LiveState::Range, std::uint64_t>> slices{};  // (dest, pack_offset)
    };
    std::vector<en::LiveState::Range> footprint;
    std::vector<en::LiveState::Range> needed;
    std::vector<ReadOp> ops;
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
      const std::uint32_t s_pos =
          s == 0 ? position : std::min({position, st.count, layout.context});
      const bool skip_stage =
          s != 0 && (st.count == 0 || s_pos == 0 || layout.bytes == 0 ||
                     layout.extent != en::kPagedExtent || (st.packed && s_pos != st.count));
      if (!skip_stage) {
        auto s_plan = slots.EntryRestorePlan(static_cast<std::uint32_t>(s), s_pos, st.packed);
        if (!s_plan) return miss(s_plan.error());
        if (s_plan->is_packed) {
          any_packed_restored = true;
          std::vector<std::size_t> shared_pages;
          for (std::size_t f = 0; f < s_plan->footprint.size(); ++f) {
            if (s_plan->whole[f]) shared_pages.push_back(f);
          }
          if (st.shared_blocks != shared_pages.size() ||
              st.private_blocks != s_plan->pack_extents) {
            if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
            std::ignore = store.Drop(offer.spilled);
            return miss("the multi-stage snapshot's blocks do not match its count");
          }
          for (std::size_t i = 0; i < shared_pages.size(); ++i) {
            if (st.blocks[i] != s_plan->extents[shared_pages[i]]) {
              if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
              std::ignore = store.Drop(offer.spilled);
              return miss("the multi-stage snapshot's shared blocks do not match its layout");
            }
            const auto& page = s_plan->footprint[shared_pages[i]];
            needed.push_back(page);
            ops.push_back({.block = static_cast<std::uint32_t>(shared_base + i),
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
              if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
              std::ignore = store.Drop(offer.spilled);
              return miss("the multi-stage snapshot's packed blocks are out of order");
            }
            ops.push_back({.block = static_cast<std::uint32_t>(private_base + p),
                           .stage = static_cast<std::uint32_t>(s),
                           .whole = false,
                           .packed = true,
                           .slices = std::move(slices_of_pack[p])});
          }
        } else {
          for (std::size_t f = 0; f < s_plan->extents.size(); ++f) {
            const auto found = std::ranges::find(st.blocks, s_plan->extents[f]);
            if (found == st.blocks.end()) {
              return miss("a stage's blocks do not cover the prefix");
            }
            const std::size_t local = static_cast<std::size_t>(found - st.blocks.begin());
            const std::uint32_t b_idx = static_cast<std::uint32_t>(
                local < st.shared_blocks ? shared_base + local
                                         : private_base + (local - st.shared_blocks));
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
      shared_base += st.shared_blocks;
      private_base += st.private_blocks;
    }
    std::ranges::sort(ops, {}, &ReadOp::block);
    std::vector<std::uint32_t> blocks;
    blocks.reserve(ops.size());
    for (const ReadOp& op : ops) blocks.push_back(op.block);
    auto reads = store.BeginRestore(offer.spilled,
                                    {.shared_blocks = 0, .with_private = false, .blocks = blocks});
    if (!reads) return miss(std::string(spill::ToString(reads.error())));
    const auto end_reads = [&](std::size_t from) {
      for (std::size_t i = from; i < reads->size(); ++i) store.EndRead((*reads)[i].slot);
    };
    if (any_packed_restored && UsedStateBytesFor(branch) != 0) {
      end_reads(0);
      std::ignore = Clear(branch, prompt, conversation);
      return miss("its branch still holds state");
    }
    if (auto prepared = PreparePositionRestoreFor(branch, position, position, footprint,
                                                  KeptLayout(), /*full_footprint=*/false,
                                                  /*mutable_ranges=*/false, needed);
        !prepared) {
      end_reads(0);
      if (StateRefusedFor(branch) && StateUsableFor(branch)) return Error(prepared.error());
      return miss(prepared.error());
    }
    en::FileTransfers* io = entry_io_;
    std::vector<std::uint32_t> ring;
    for (std::uint32_t i = 0; io != nullptr && i < io->slots(); ++i) {
      if (io->usable(i) && !io->busy(i)) ring.push_back(i);
    }
    if (ring.empty() || reads->size() != ops.size()) {
      end_reads(0);
      std::ignore = Clear(branch, prompt, conversation);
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
          if (auto copied = CopyCheckpointStateFor(branch, bytes + off, in, /*to_host=*/false,
                                                   &retirement, {});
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
      std::ignore = Clear(branch, prompt, conversation);
      return miss(why);
    }
    if (auto completed = CompletePositionRestoreFor(branch, position); !completed) {
      std::ignore = Clear(branch, prompt, conversation);
      return miss(completed.error());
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
    ++entry_restores_;
    if (position < meta->count) ++partial_entry_restores_;
    return true;
  }
  if (!(meta->packed ? (meta->count != 0 && meta->count <= entry->tokens.size())
                     : (meta->count == entry->tokens.size())) ||
      meta->blocks.size() != std::size_t{entry->shared_blocks} + entry->private_blocks) {
    if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
    std::ignore = store.Drop(offer.spilled);
    return miss("its description does not match its blocks");
  }
  const bool per_position = en::SlotLifecycle::PerPositionOnly(slots.layout(0));
  if (!per_position && !meta->packed) {
    if (store_ended_) store_ended_(offer.spilled, MissReason::kIncompatibleIdentity);
    std::ignore = store.Drop(offer.spilled);
    return miss("its packing does not match this model's layout");
  }
  if (meta->packed ? (position != meta->count) : (position > meta->count)) {
    return miss(meta->packed ? "a snapshot entry restores only at its own count"
                             : "the requested prefix passes the entry's count");
  }
  auto plan = slots.EntryRestorePlan(position, meta->packed);
  if (!plan) return miss(plan.error());
  if (plan->is_packed) {
    std::vector<std::size_t> shared_pages;
    for (std::size_t f = 0; f < plan->footprint.size(); ++f) {
      if (plan->whole[f]) shared_pages.push_back(f);
    }
    if (entry->shared_blocks != shared_pages.size() ||
        entry->private_blocks != plan->pack_extents) {
      if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
      std::ignore = store.Drop(offer.spilled);
      return miss("the snapshot entry's blocks do not match its count");
    }
    for (std::size_t i = 0; i < shared_pages.size(); ++i) {
      if (meta->blocks[i] != plan->extents[shared_pages[i]]) {
        if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
        std::ignore = store.Drop(offer.spilled);
        return miss("the snapshot entry's shared blocks do not match its layout");
      }
    }
    for (std::size_t p = 0; p < plan->pack_extents; ++p) {
      if (meta->blocks[shared_pages.size() + p] != p) {
        if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
        std::ignore = store.Drop(offer.spilled);
        return miss("the snapshot entry's packed blocks are out of order");
      }
    }
    const std::size_t total = shared_pages.size() + plan->pack_extents;
    std::vector<std::uint32_t> blocks;
    blocks.reserve(total);
    for (std::size_t i = 0; i < total; ++i) blocks.push_back(static_cast<std::uint32_t>(i));
    auto reads = store.BeginRestore(offer.spilled,
                                    {.shared_blocks = 0, .with_private = false, .blocks = blocks});
    if (!reads) return miss(std::string(spill::ToString(reads.error())));
    const auto end_reads = [&](std::size_t from) {
      for (std::size_t i = from; i < reads->size(); ++i) store.EndRead((*reads)[i].slot);
    };
    // Exact ranges CompleteRestore requires: each shared whole block plus
    // every packed copy slice (gaps stay freshly zeroed).
    std::vector<en::LiveState::Range> needed;
    needed.reserve(shared_pages.size() + plan->packed.size());
    for (const std::size_t f : shared_pages) needed.push_back(plan->footprint[f]);
    std::vector<std::vector<std::size_t>> slices_of_pack(plan->pack_extents);
    for (std::size_t s = 0; s < plan->packed.size(); ++s) {
      const auto& c = plan->packed[s];
      needed.push_back({.region = 0, .offset = c.offset, .bytes = c.bytes});
      slices_of_pack[c.pack / en::kPagedExtent].push_back(s);
    }
    // Only what it copies is written (gaps grow fresh, zeroed), so the
    // branch holds no state here: its caller cleared it before reserving
    // the restored history (ReusePrompt). Clearing again would release that
    // reservation under the restored history; state left is refused.
    if (UsedStateBytesFor(branch) != 0) {
      end_reads(0);
      std::ignore = Clear(branch, prompt, conversation);
      return miss("its branch still holds state");
    }
    if (auto prepared = PreparePositionRestoreFor(branch, position, position, plan->footprint,
                                                  KeptLayout(), /*full_footprint=*/false,
                                                  /*mutable_ranges=*/false, needed);
        !prepared) {
      end_reads(0);
      if (StateRefusedFor(branch) && StateUsableFor(branch)) return Error(prepared.error());
      return miss(prepared.error());
    }
    en::FileTransfers* io = entry_io_;
    std::vector<std::uint32_t> ring;
    for (std::uint32_t i = 0; io != nullptr && i < io->slots(); ++i) {
      if (io->usable(i) && !io->busy(i)) ring.push_back(i);
    }
    if (ring.empty() || reads->size() != total) {
      end_reads(0);
      std::ignore = Clear(branch, prompt, conversation);
      return miss(ring.empty() ? "no staging for its reads" : "its reads are not its blocks");
    }
    std::vector<spill::EntryId> corrupt;
    std::string why;
    std::vector<bool> ended(total, false);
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
    while (issued < total && issued < ring.size() && start(issued)) ++issued;
    std::vector<std::pair<std::uint64_t, spill::SlotRef>> whole;
    for (std::size_t r = 0; r < total && why.empty(); ++r) {
      if (r >= issued) break;
      const spill::Transfer& t = (*reads)[r];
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
      if (r < shared_pages.size()) {
        const std::size_t f = shared_pages[r];
        const en::LiveState::Range& page = plan->footprint[f];
        if (page.bytes > t.bytes) {
          why = "a slot is not one block";
          break;
        }
        en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
        const en::LiveState::Range in[] = {page};
        if (auto copied =
                CopyCheckpointStateFor(branch, bytes, in, /*to_host=*/false, &retirement, {});
            !copied) {
          if (retirement == en::LiveState::CopyRetirement::kUnproven) io->Lose(at);
          why = copied.error();
          break;
        }
        whole.emplace_back(plan->extents[f], t.slot);
      } else {
        const std::size_t p = r - shared_pages.size();
        for (const std::size_t s_idx : slices_of_pack[p]) {
          const auto& c = plan->packed[s_idx];
          const std::uint64_t off = c.pack % en::kPagedExtent;
          if (off + c.bytes > t.bytes) {
            why = "a packed slice passes its slot";
            break;
          }
          en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
          const en::LiveState::Range in[] = {{.region = 0, .offset = c.offset, .bytes = c.bytes}};
          if (auto copied = CopyCheckpointStateFor(branch, bytes + off, in, /*to_host=*/false,
                                                   &retirement, {});
              !copied) {
            if (retirement == en::LiveState::CopyRetirement::kUnproven) io->Lose(at);
            why = copied.error();
            break;
          }
        }
        if (!why.empty()) break;
      }
      if (issued < total && start(issued)) ++issued;
    }
    for (std::size_t r = 0; r < total; ++r) {
      if (ended[r]) continue;
      if (r < issued) std::ignore = io->Wait(slot_of(r));
      store.EndRead((*reads)[r].slot);
      ended[r] = true;
    }
    for (const spill::EntryId id : corrupt) {
      if (store_ended_) store_ended_(id, MissReason::kIntegrityFailure);
    }
    if (!why.empty()) {
      std::ignore = Clear(branch, prompt, conversation);
      return miss(why);
    }
    if (auto completed = CompletePositionRestoreFor(branch, position); !completed) {
      std::ignore = Clear(branch, prompt, conversation);
      return miss(completed.error());
    }
    if (!restored_blocks_.empty()) {
      std::vector<catalog::ExtentId> known;
      for (const auto& [id, block] : restored_blocks_) known.push_back(id);
      const std::vector<bool> live = slots.Cataloged(known);
      for (std::size_t i = 0; i < known.size(); ++i) {
        if (!live[i]) restored_blocks_.erase(known[i]);
      }
    }
    std::vector<std::uint64_t> indices;
    for (const auto& [index, ref] : whole) indices.push_back(index);
    if (auto generations = slots.BlockGenerations(slot, indices); generations) {
      for (std::size_t i = 0; i < whole.size(); ++i) {
        restored_blocks_[(*generations)[i].first] =
            RestoredBlock{.generation = (*generations)[i].second, .slot = whole[i].second};
      }
    }
    ++entry_restores_;
    return true;
  }
  // Which of the entry's store blocks each footprint extent is: a restore
  // at fewer positions reads only those it needs (a partial prefix).
  std::vector<std::uint32_t> blocks;
  std::vector<std::size_t> order;  // footprint index of each read, in block order
  for (std::size_t f = 0; f < plan->extents.size(); ++f) {
    const auto found = std::ranges::find(meta->blocks, plan->extents[f]);
    if (found == meta->blocks.end()) return miss("the entry's blocks do not cover the prefix");
    blocks.push_back(static_cast<std::uint32_t>(found - meta->blocks.begin()));
  }
  {
    std::vector<std::size_t> idx(blocks.size());
    for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::ranges::sort(idx, {}, [&](std::size_t i) { return blocks[i]; });
    order = idx;
    std::ranges::sort(blocks);
  }
  auto reads = store.BeginRestore(offer.spilled,
                                  {.shared_blocks = 0, .with_private = false, .blocks = blocks});
  if (!reads) return miss(std::string(spill::ToString(reads.error())));
  const auto end_reads = [&](std::size_t from) {
    for (std::size_t i = from; i < reads->size(); ++i) store.EndRead((*reads)[i].slot);
  };
  if (auto prepared = PreparePositionRestoreFor(branch, position, position, plan->footprint,
                                                KeptLayout(), /*full_footprint=*/true,
                                                /*mutable_ranges=*/false);
      !prepared) {
    end_reads(0);
    if (StateRefusedFor(branch) && StateUsableFor(branch)) return Error(prepared.error());
    return miss(prepared.error());
  }
  // The storage lane's staging slots (R5b2e): the reads run ahead, up to
  // one a usable slot, each checked and copied in the footprint's order.
  en::FileTransfers* io = entry_io_;
  std::vector<std::uint32_t> ring;
  for (std::uint32_t i = 0; io != nullptr && i < io->slots(); ++i) {
    if (io->usable(i) && !io->busy(i)) ring.push_back(i);
  }
  if (ring.empty() || reads->size() != plan->footprint.size()) {
    end_reads(0);
    std::ignore = Clear(branch, prompt, conversation);
    return miss(ring.empty() ? "no staging for its reads" : "its reads are not its footprint");
  }
  std::vector<spill::EntryId> corrupt;
  std::vector<std::byte> scratch;
  std::string why;
  // In the footprint's order (CompleteRestore wants every page in it).
  std::vector<std::size_t> at_read(reads->size());
  for (std::size_t r = 0; r < order.size(); ++r) at_read[order[r]] = r;
  // Each read's state: ended (its EndRead given) once its I/O retired or
  // it was never started.
  std::vector<bool> ended(reads->size(), false);
  const std::size_t pages = plan->footprint.size();
  const auto slot_of = [&](std::size_t f) { return ring[f % ring.size()]; };
  // Starts footprint page f's read into its staging slot; false (nothing
  // started) if it cannot be.
  const auto start = [&](std::size_t f) {
    const spill::Transfer& t = (*reads)[at_read[f]];
    if (t.bytes > io->slot_bytes() || plan->footprint[f].bytes > t.bytes) {
      if (why.empty()) why = "a slot is not one block";
      return false;
    }
    if (auto started = io->Start(slot_of(f), EntryFd(t.fd, /*write=*/false), t.offset, t.bytes,
                                 /*write=*/false);
        !started) {
      if (why.empty()) why = started.error();
      return false;
    }
    return true;
  };
  std::size_t issued = 0;  // pages whose read was started (in order)
  while (issued < pages && issued < ring.size() && start(issued)) ++issued;
  std::vector<std::pair<std::uint64_t, spill::SlotRef>> whole;  // extent index, slot
  for (std::size_t f = 0; f < pages && why.empty(); ++f) {
    if (f >= issued) break;  // its read was never started (why says so)
    const std::size_t r = at_read[f];
    const spill::Transfer& t = (*reads)[r];
    const en::LiveState::Range& page = plan->footprint[f];
    const std::uint32_t at = slot_of(f);
    const en::FileTransfers::Result read = io->Wait(at);
    std::byte* bytes = io->memory(at);
    const std::span<const std::byte> slot_bytes(bytes, t.bytes);
    if (read.outcome == en::FileTransfers::Outcome::kNotStarted) {
      why = std::format("reading a slot: {}", read.why);
    } else if (read.outcome != en::FileTransfers::Outcome::kDone) {
      // Short or failed: not what was written (as a digest mismatch).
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
    // Only the rows the restore keeps (ForkEntry's), the rest zero.
    if (!plan->whole[f]) KeepOnly(bytes, page, plan->keeps[f], scratch);
    en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
    const en::LiveState::Range in[] = {page};
    if (auto copied = CopyCheckpointStateFor(branch, bytes, in, /*to_host=*/false, &retirement, {});
        !copied) {
      // A copy whose end is unproven may still read the slot: never reused.
      if (retirement == en::LiveState::CopyRetirement::kUnproven) io->Lose(at);
      why = copied.error();
      break;
    }
    if (plan->whole[f]) whole.emplace_back(plan->extents[f], t.slot);
    // Its slot is free again: the read ring.size() pages on.
    if (issued < pages && start(issued)) ++issued;
  }
  // Every read still in flight retired (whatever it read is not used),
  // and those never started ended too.
  for (std::size_t f = 0; f < pages; ++f) {
    const std::size_t r = at_read[f];
    if (ended[r]) continue;
    if (f < issued) std::ignore = io->Wait(slot_of(f));
    store.EndRead((*reads)[r].slot);
    ended[r] = true;
  }
  for (const spill::EntryId id : corrupt) {
    if (store_ended_) store_ended_(id, MissReason::kIntegrityFailure);
  }
  if (!why.empty()) {
    std::ignore = Clear(branch, prompt, conversation);
    return miss(why);
  }
  if (auto completed = CompletePositionRestoreFor(branch, position); !completed) {
    std::ignore = Clear(branch, prompt, conversation);
    return miss(completed.error());
  }
  // The whole blocks' provenance: a later spill of an entry claiming them
  // with the same bytes binds them to these slots instead of writing them
  // again.
  // Freed blocks' records go first (their identities never come back), so
  // the map holds at most the live blocks and this restore's.
  if (!restored_blocks_.empty()) {
    std::vector<catalog::ExtentId> known;
    for (const auto& [id, block] : restored_blocks_) known.push_back(id);
    const std::vector<bool> live = slots.Cataloged(known);
    for (std::size_t i = 0; i < known.size(); ++i) {
      if (!live[i]) restored_blocks_.erase(known[i]);
    }
  }
  std::vector<std::uint64_t> indices;
  for (const auto& [index, ref] : whole) indices.push_back(index);
  if (auto generations = slots.BlockGenerations(slot, indices); generations) {
    for (std::size_t i = 0; i < whole.size(); ++i) {
      restored_blocks_[(*generations)[i].first] =
          RestoredBlock{.generation = (*generations)[i].second, .slot = whole[i].second};
    }
  }
  ++entry_restores_;
  if (position < meta->count) ++partial_entry_restores_;
  return true;
}

}  // namespace llmp::runtime
