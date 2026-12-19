// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Retained entries on the entry spill store (M6 R5b2c; D-055 as amended
// 2026-12-17; docs/retention-policy.md "The entry store in serving"): an
// LLM's side of moving an entry's state onto the store block by block and
// restoring it into a branch.
//
// Both run on the driver thread, between jobs, as a turn checkpoint's
// capture and restore do: one slot at a time through the node's pinned
// checkpoint staging (engine::CheckpointStaging) and synchronous direct I/O
// on the store's slab descriptors (the store's file operations are short;
// none runs under the catalog's or scheduler's lock). A slot's digest is
// its bytes' XXH3-128 as they were written; a restore checks each slot in
// host memory before its device copy (spill::SpillStore::Verify), and a
// mismatch ends every entry using the block (Corrupt) and recomputes. No
// token or state content is logged (D-014).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "base/xxh3.h"
#include "catalog/catalog.h"
#include "engine/checkpoint_file.h"
#include "engine/live_state.h"
#include "engine/slot_lifecycle.h"
#include "platform/direct_io.h"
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

Llm::EntrySpillResult Llm::SpillEntry(StateHandle claim, std::span<const std::int32_t> tokens,
                                      std::int64_t used_unix_ms, EntryMeta meta) {
  EntrySpillResult out{.store = 0, .refused = MissReason::kEvicted, .written = 0};
  if (!has_entry_store() || node_ == nullptr || entry_writes_ == nullptr || claim == 0 ||
      tokens.empty()) {
    return out;
  }
  spill::SpillStore& store = *entry_store_;
  en::SlotLifecycle& slots = runner_->slots();
  const auto count = static_cast<std::uint32_t>(tokens.size());
  auto extents = slots.EntryExtents(catalog::ClaimFromHandle(claim), count);
  if (!extents) {
    Say(std::format("{}: a retained entry of {} tokens cannot be spilled ({}): it is dropped",
                    name_, tokens.size(), extents.error()));
    return out;
  }
  // The rows a fork at its length keeps of each block (the restore's
  // plan): a private block is written with only those.
  auto keep = slots.EntryRestorePlan(count);
  if (!keep) {
    Say(std::format("{}: a retained entry of {} tokens cannot be spilled ({}): it is dropped",
                    name_, tokens.size(), keep.error()));
    return out;
  }
  std::map<std::uint64_t, std::size_t> keep_of;  // extent index -> footprint index
  for (std::size_t f = 0; f < keep->extents.size(); ++f) keep_of.emplace(keep->extents[f], f);
  std::vector<std::byte> scratch;
  // The store's block order: the whole blocks (its shared lineage) in
  // offset order, then the rest (its private blocks).
  std::vector<const en::SlotLifecycle::EntryExtent*> shared;
  std::vector<const en::SlotLifecycle::EntryExtent*> privates;
  for (const auto& x : *extents) (x.whole ? shared : privates).push_back(&x);
  const std::uint64_t incarnation = node_->catalog().incarnation();
  en::CheckpointStaging staging(*node_);
  Status opened = staging.Open();
  bool stopped = !opened;
  std::string why = opened ? std::string{} : opened.error();
  spill::EntrySpec spec;
  spec.artifact = meta.domain.artifact_id;
  spec.layout = KeptLayout();
  spec.tokens.assign(tokens.begin(), tokens.end());
  spec.used_unix_ms = used_unix_ms;
  meta.count = count;
  meta.blocks.clear();
  for (const auto* x : shared) {
    const spill::BlockKey key{
        .incarnation = incarnation, .lineage = x->lineage, .generation = x->generation};
    spec.shared.push_back(key);
    meta.blocks.push_back(x->index);
    // Restored from the store and unchanged since: its slot is this block
    // (its key bound to it), so the spill below writes it no more. A
    // changed content generation rules it out at once, but the same one
    // does not prove it unchanged (its branch's writer appends over an
    // unclaimed block in place unseen, catalog.h), so its bytes now are
    // hashed against the slot's digest (a device copy, never a write).
    if (const auto it = restored_blocks_.find(x->id); it != restored_blocks_.end()) {
      bool bound = false;
      if (!stopped && it->second.generation == x->generation &&
          store.slot_bytes() <= staging.bytes() && x->bytes <= store.slot_bytes()) {
        en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
        std::byte* bytes = staging.memory();
        if (auto copied = slots.CopyEntryExtent(*x, bytes, &retirement); copied) {
          std::memset(bytes + x->bytes, 0, store.slot_bytes() - x->bytes);
          bound = store.Bind(
              it->second.slot, key,
              base::Xxh3_128(std::as_bytes(std::span<const std::byte>(bytes, store.slot_bytes()))));
        } else if (retirement == en::LiveState::CopyRetirement::kUnproven) {
          staging.Unknown();
          why = copied.error();
          stopped = true;  // the staging may still change: nothing more through it
        }
      }
      if (!bound) restored_blocks_.erase(it);
    }
  }
  for (const auto* x : privates) meta.blocks.push_back(x->index);
  spec.private_blocks = static_cast<std::uint32_t>(privates.size());
  spec.meta = EncodeEntryMeta(meta);
  const auto now = memory::SpillWriteBudget::Clock::now();
  auto plan = store.BeginSpill(std::move(spec), *entry_writes_, now, serving_support::NowUnixMs());
  if (!plan) {
    out.refused = ReasonOf(plan.error());
    return out;
  }
  // Each new slot written in turn; the first failure stops the rest
  // (never started: their charges refunded).
  std::vector<spill::EntryId> failed;
  for (const spill::Transfer& t : plan->writes) {
    const auto& list = t.shared ? shared : privates;
    if (stopped || t.index >= list.size() || t.bytes > staging.bytes() ||
        list[t.index]->bytes > t.bytes) {
      if (!stopped && why.empty()) why = "a block is not one slot";
      stopped = true;
      std::ignore = store.FinishWrite(t.slot, spill::WriteOutcome::kNotStarted, *entry_writes_);
      continue;
    }
    const auto& x = *list[t.index];
    en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
    std::byte* bytes = staging.memory();
    if (auto copied = slots.CopyEntryExtent(x, bytes, &retirement); !copied) {
      if (retirement == en::LiveState::CopyRetirement::kUnproven) staging.Unknown();
      why = copied.error();
      stopped = true;
      std::ignore = store.FinishWrite(t.slot, spill::WriteOutcome::kNotStarted, *entry_writes_);
      continue;
    }
    // A private block: only the rows below the entry's length, the rest
    // zero (a whole block holds none past it).
    if (!t.shared) {
      const auto k = keep_of.find(x.index);
      if (k == keep_of.end()) {
        why = "a private block is not in the entry's footprint";
        stopped = true;
        std::ignore = store.FinishWrite(t.slot, spill::WriteOutcome::kNotStarted, *entry_writes_);
        continue;
      }
      if (!keep->whole[k->second]) {
        KeepOnly(bytes, keep->footprint[k->second], keep->keeps[k->second], scratch);
      }
    }
    if (x.bytes < t.bytes) std::memset(bytes + x.bytes, 0, t.bytes - x.bytes);
    const std::span<std::byte> slot(bytes, t.bytes);
    const base::Xxh3Digest digest = base::Xxh3_128(std::as_bytes(slot));
    const auto wrote = platform::TransferDirectFile(t.fd, t.offset, slot, /*write=*/true);
    if (!wrote) {
      why = std::format("writing a slot: {}", std::system_category().message(wrote.error()));
      stopped = true;
    }
    const auto settled =
        store.FinishWrite(t.slot, wrote ? spill::WriteOutcome::kDone : spill::WriteOutcome::kFailed,
                          *entry_writes_, digest);
    failed.insert(failed.end(), settled.failed.begin(), settled.failed.end());
    if (wrote) out.written += t.bytes;
  }
  // Another entry a failed slot ended (none waits on this one's writes
  // here, but a shared slot it was written for may be another's).
  for (const spill::EntryId id : failed) {
    if (id != plan->entry && store_ended_) store_ended_(id, MissReason::kSpillFull);
  }
  const spill::SpilledEntry* spilled = store.Find(plan->entry);
  if (spilled == nullptr || spilled->state != spill::EntryState::kSpilled) {
    std::ignore = store.Drop(plan->entry);
    Say(std::format("{}: a retained entry of {} tokens was not spilled ({}): it is dropped", name_,
                    tokens.size(), why.empty() ? "a slot's write did not complete" : why));
    out.refused = MissReason::kSpillFull;
    return out;
  }
  out.store = plan->entry;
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
  if (!meta || meta->count != entry->tokens.size() || position > meta->count ||
      meta->blocks.size() != std::size_t{entry->shared_blocks} + entry->private_blocks) {
    if (store_ended_) store_ended_(offer.spilled, MissReason::kIntegrityFailure);
    std::ignore = store.Drop(offer.spilled);
    return miss(meta ? "its description does not match its blocks" : meta.error());
  }
  auto plan = slots.EntryRestorePlan(position);
  if (!plan) return miss(plan.error());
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
  en::CheckpointStaging staging(*node_);
  if (auto opened = staging.Open(); !opened) {
    end_reads(0);
    std::ignore = Clear(branch, prompt, conversation);
    return miss(opened.error());
  }
  std::vector<spill::EntryId> corrupt;
  std::vector<std::byte> scratch;
  std::string why;
  // In the footprint's order (CompleteRestore wants every page in it).
  std::vector<std::size_t> at_read(reads->size());
  for (std::size_t r = 0; r < order.size(); ++r) at_read[order[r]] = r;
  std::vector<std::pair<std::uint64_t, spill::SlotRef>> whole;  // extent index, slot
  for (std::size_t f = 0; f < plan->footprint.size() && why.empty(); ++f) {
    const spill::Transfer& t = (*reads)[at_read[f]];
    const en::LiveState::Range& page = plan->footprint[f];
    std::byte* bytes = staging.memory();
    const std::span<std::byte> slot_bytes(bytes, t.bytes);
    if (t.bytes > staging.bytes() || page.bytes > t.bytes) {
      why = "a slot is not one block";
      break;
    }
    if (auto read = platform::TransferDirectFile(t.fd, t.offset, slot_bytes, /*write=*/false);
        !read) {
      why = std::format("reading a slot: {}", std::system_category().message(read.error()));
      const auto ended = store.Corrupt(t.slot);
      corrupt.insert(corrupt.end(), ended.begin(), ended.end());
      break;
    }
    if (!store.Verify(t, std::as_bytes(slot_bytes))) {
      why = "a slot's digest differs from what was written";
      const auto ended = store.Corrupt(t.slot);
      corrupt.insert(corrupt.end(), ended.begin(), ended.end());
      break;
    }
    // Only the rows the restore keeps (ForkEntry's), the rest zero.
    if (!plan->whole[f]) KeepOnly(bytes, page, plan->keeps[f], scratch);
    en::LiveState::CopyRetirement retirement = en::LiveState::CopyRetirement::kProven;
    const en::LiveState::Range in[] = {page};
    if (auto copied = CopyCheckpointStateFor(branch, bytes, in, /*to_host=*/false, &retirement, {});
        !copied) {
      if (retirement == en::LiveState::CopyRetirement::kUnproven) staging.Unknown();
      why = copied.error();
      break;
    }
    if (plan->whole[f]) whole.emplace_back(plan->extents[f], t.slot);
  }
  end_reads(0);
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
