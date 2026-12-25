// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/trace.h"
#include "memory/reclaim.h"
#include "platform/memory_pressure.h"
#include "runtime/node_diagnostics.h"
#include "runtime/pair_service.h"
#include "runtime/serving.h"
#include "runtime/serving_internal.h"
#include "runtime/serving_support.h"
#include "runtime/serving_trace.h"
#include "runtime/swap_room.h"

namespace llmp::runtime {
namespace {
using serving_detail::SwapPhaseTimer;
using serving_support::Error;
using serving_support::kExtent;
using serving_support::Seconds;
// The reclaim order's cost of idle conversation state (Server::Reclaim):
// its write-back and its restore, at the node's rates measured so far, and
// before any at the rates measured on a GB10 (spark-b, DeepSeek's four
// slots' state, 1.42 GB written back at 11.0 GB/s and read again at 14.5
// GB/s; docs/experiments/memory-pressure). Dropping it instead (no spill
// budget) costs its recomputation: its tokens at the model's
// recompute_ms_per_token.
constexpr double kSpillBytesPerSecond = 11.0e9;
constexpr double kRestoreBytesPerSecond = 14.5e9;
// Prepared weight page-in measured on the GB10 (D-055, memory-pressure).
constexpr double kWeightReadBytesPerSecond = 13.3e9;
// A graph's capture and instantiation a GiB counted, measured on a GB10
// (0.33–0.45 s in the services' logs): what a graph's capture weighs
// against before any graph is held (Server::Reclaim).
constexpr double kGraphSecondsPerGiB = 0.36;
std::uint64_t WeightHandle(catalog::ExtentId extent) {
  return (static_cast<std::uint64_t>(extent.generation()) << 32U) | extent.index();
}

catalog::ExtentId WeightExtent(std::uint64_t handle) {
  return {static_cast<std::uint32_t>(handle), static_cast<std::uint32_t>(handle >> 32U)};
}

}  // namespace
std::uint64_t Server::SpilledBytes(SpillView view) {
  std::uint64_t bytes = 0;
  for (const auto& m : models_) {
    if (!m->llm()) {
      continue;
    }
    auto& l = static_cast<Llm&>(*m);
    // A model a swap wrote back holds all its state on disk until it returns.
    const bool written_back =
        m.get() != view.in && (view.Out(m.get()) || m->residency().written_back);
    for (std::size_t i = 0; i < l.branches(); ++i) {
      if (auto b = l.branch(i); b) {
        // A conversation a swap drops instead writes nothing back.
        const bool dropping = view.dropping != nullptr && view.dropping->contains(*b);
        // Otherwise its spilled conversations, and the files restored ones
        // keep for their next (incremental) spill: not the incoming model's
        // (its conversations stop counting once it is resident), nor those
        // of the one about to spill, whose whole state the caller counts.
        // Branches evicted onto or cleanly backed by entry_store_ are already
        // counted in entry_store_->used_bytes() below.
        const bool on_store =
            (*b)->store_entry_evicted() || ((*b)->store_entry() != 0 && (*b)->store_entry_clean());
        const bool retained = m.get() != view.in && *b != view.spilling;
        bytes += (written_back && !dropping && !on_store)
                     ? l.StateBytes(**b)
                     : l.SpilledStateBytes(**b) + (retained ? l.RetainedSpillBytes(**b) : 0);
      }
    }
  }
  // The entry store's slots in use (R5b2c: S_spill counts them beside the
  // slots' files; the store refuses past its own capacity, S_spill).
  if (entry_store_ != nullptr) bytes += entry_store_->used_bytes();
  return bytes;
}

void Server::ForEachDeletableSpill(
    SpillView view, std::optional<Clock::time_point> older_than,
    const std::function<void(Llm& model, Llm::Branch& branch, std::uint64_t counted,
                             bool retained)>& each) {
  for (const auto& m : models_) {
    if (!m->llm() || m.get() == view.in) {
      continue;  // the incoming model's stop counting once it is resident
    }
    auto& l = static_cast<Llm&>(*m);
    const bool written_back = view.Out(m.get()) || m->residency().written_back;
    for (std::size_t i = 0; i < l.branches(); ++i) {
      auto b = l.branch(i);
      if (!b || !l.BranchIdle(**b) || (*b)->HeldByContinuation() ||
          (older_than && l.LastUsed(**b) >= *older_than)) {
        continue;
      }
      // Counted as SpilledBytes counts it: one a swap drops instead holds
      // only its files on disk.
      const bool on_store =
          (*b)->store_entry_evicted() || ((*b)->store_entry() != 0 && (*b)->store_entry_clean());
      const bool whole =
          written_back && !on_store && (view.dropping == nullptr || !view.dropping->contains(*b));
      const std::uint64_t counted = whole ? l.StateBytes(**b) : l.SpilledStateBytes(**b);
      if (counted != 0) {
        each(l, **b, counted, false);
      } else if (const std::uint64_t retained =
                     whole || *b == view.spilling ? 0 : l.RetainedSpillBytes(**b);
                 retained != 0) {
        each(l, **b, retained, true);
      }
    }
  }
}

void Server::ForEachDeletableStoreEntry(
    std::optional<Clock::time_point> older_than,
    const std::function<void(spill::EntryId id, Clock::time_point used, std::uint64_t counted,
                             double seconds)>& each) {
  if (entry_store_ == nullptr) return;
  const auto now = Clock::now();
  const std::int64_t now_ms = serving_support::NowUnixMs();
  std::set<spill::EntryId> held_entries;
  for (const auto& m : models_) {
    if (!m->llm()) continue;
    auto& l = static_cast<Llm&>(*m);
    for (std::size_t i = 0; i < l.branches(); ++i) {
      if (auto b = l.branch(i);
          b && (*b)->store_entry() != 0 && (!l.BranchIdle(**b) || (*b)->HeldByContinuation())) {
        held_entries.insert((*b)->store_entry());
      }
    }
  }
  struct Deletable {
    spill::EntryId id;
    Clock::time_point used;
    double seconds;
  };
  std::vector<Deletable> found;
  for (const spill::EntryId id : entry_store_->entries()) {
    if (held_entries.contains(id)) continue;
    const spill::SpilledEntry* e = entry_store_->Find(id);
    if (e == nullptr || e->state != spill::EntryState::kSpilled) continue;
    const Clock::time_point used =
        now - std::chrono::milliseconds(std::max<std::int64_t>(0, now_ms - e->used_unix_ms));
    if (older_than && used >= *older_than) continue;
    double ms_per_token = 0.0;
    for (const auto& m : models_) {
      if (m->llm() && static_cast<const Llm&>(*m).ArtifactId() == e->artifact) {
        ms_per_token = static_cast<const Llm&>(*m).settings().recompute_ms_per_token.value;
        break;
      }
    }
    std::size_t tokens = e->tokens.size();
    if (auto meta = ParseEntryMeta(e->meta); meta && meta->any_packed() && meta->count() != 0) {
      tokens = std::min<std::size_t>(meta->count(), tokens);
    }
    found.push_back(
        {.id = id, .used = used, .seconds = static_cast<double>(tokens) * ms_per_token / 1000.0});
  }
  // In the order the budget deletes them (least recently used first), each
  // counted for the slots its end frees after those before it: a slot
  // shared with an entry not deletable here frees nothing.
  std::ranges::stable_sort(found, {}, &Deletable::used);
  std::vector<spill::EntryId> order;
  order.reserve(found.size());
  for (const Deletable& d : found) order.push_back(d.id);
  const std::vector<std::uint64_t> freed = entry_store_->FreedInOrder(order);
  for (std::size_t i = 0; i < found.size(); ++i) {
    each(found[i].id, found[i].used, freed[i], found[i].seconds);
  }
}

bool Server::SpillBudgetFits(std::uint64_t extra, SpillView view,
                             std::optional<Clock::time_point> older_than) {
  const std::uint64_t held = SpilledBytes(view);
  std::uint64_t deletable = 0;
  ForEachDeletableSpill(view, older_than, [&](Llm&, Llm::Branch&, std::uint64_t counted, bool) {
    deletable += counted;
  });
  // The entry store's: the distinct slots their ends free (a slot a newer
  // entry also uses frees nothing).
  ForEachDeletableStoreEntry(older_than,
                             [&](spill::EntryId, Clock::time_point, std::uint64_t counted, double) {
                               deletable += counted;
                             });
  const std::uint64_t left = held - std::min(held, deletable);
  // Eligible checkpoints may go before spilled conversations, but those
  // a request holds cannot: they consume disk at either admission point.
  return TurnCheckpointFits(spill_budget_, left, TurnCheckpointBytes(true), extra);
}

std::uint64_t Server::TurnCheckpointBytes(bool held_only) {
  std::uint64_t checkpoints = 0;
  for (const auto& m : models_) {
    if (m->llm()) {
      auto& l = static_cast<Llm&>(*m);
      for (std::size_t i = 0; i < l.branches(); ++i) {
        if (auto b = l.branch(i); b && (!held_only || !l.OldestTurnCheckpoint(**b))) {
          const auto bytes = (*b)->turn_checkpoint_bytes();
          if (bytes > std::numeric_limits<std::uint64_t>::max() - checkpoints)
            return std::numeric_limits<std::uint64_t>::max();
          checkpoints += bytes;
        }
      }
      const auto sp_bytes = l.shared_prefix_checkpoint_bytes(held_only);
      if (sp_bytes > std::numeric_limits<std::uint64_t>::max() - checkpoints)
        return std::numeric_limits<std::uint64_t>::max();
      checkpoints += sp_bytes;
    }
  }
  return checkpoints;
}

bool Server::WorthWriting(const Llm& model, const Llm::Branch& branch, std::uint64_t bytes,
                          std::uint64_t restore, Clock::time_point now) {
  // Worth writing (D-055's value gate), a paused request's state too: its
  // tokens are known, so recomputing it is the alternative.
  const RuntimeTuningRecord& tuning = pager_tuning_.record();
  const double spill_rate = tuning.spill_samples > 0 && tuning.spill_bytes_per_sec > 0.0
                                ? tuning.spill_bytes_per_sec
                                : kSpillBytesPerSecond;
  const double restore_rate = tuning.restore_samples > 0 && tuning.restore_bytes_per_sec > 0.0
                                  ? tuning.restore_bytes_per_sec
                                  : kRestoreBytesPerSecond;
  const double recompute = static_cast<double>(branch.history().size()) *
                           model.settings().recompute_ms_per_token.value / 1000.0;
  return spill_writes_.WorthSpilling(recompute, static_cast<double>(bytes) / spill_rate,
                                     static_cast<double>(restore) / restore_rate, now);
}

std::optional<MissReason> Server::SpillEntry(Llm& owner, const EntryVictim& v,
                                             const RetainedEntry& entry, SpillView view,
                                             std::uint64_t most_writes, bool may_delete,
                                             std::uint64_t reserved_writes) {
  ServingRetention* retention = retention_entries();
  const RetainedEntry* e = &entry;
  const RuntimeTuningRecord& tuning = pager_tuning_.record();
  const double spill_rate = tuning.spill_samples > 0 && tuning.spill_bytes_per_sec > 0.0
                                ? tuning.spill_bytes_per_sec
                                : kSpillBytesPerSecond;
  const double restore_rate = tuning.restore_samples > 0 && tuning.restore_bytes_per_sec > 0.0
                                  ? tuning.restore_bytes_per_sec
                                  : kRestoreBytesPerSecond;
  MissReason reason = spill_budget_ == 0 ? MissReason::kSpillFull : MissReason::kEvicted;
  const PrefixDomain domain{.artifact_id = e->artifact_id,
                            .plan_id = owner.KeptLayout(),
                            .conditioning = e->conditioning};
  const auto age = RetentionClock::now() - e->last_refresh;
  // Its last use on the server's clock, read with `age`: making room
  // deletes only spills used before it (not shifted by Prepare's time).
  const auto used_at = Clock::now() - std::chrono::duration_cast<Clock::duration>(age);
  const std::int64_t used_ms = serving_support::NowUnixMs() -
                               std::chrono::duration_cast<std::chrono::milliseconds>(age).count();
  std::vector<EntryStageMeta> stage_meta;
  if (!v.stage_counts.empty()) {
    stage_meta.reserve(v.stage_counts.size());
    for (const std::uint32_t sc : v.stage_counts) {
      stage_meta.push_back({.count = sc});
    }
  } else {
    stage_meta.push_back({.count = static_cast<std::uint32_t>(v.count)});
  }
  if (ComputePrefixDomainDigest(domain) != e->domain_digest) {
    reason = MissReason::kIncompatibleIdentity;
  } else if (auto plan = owner.PrepareEntrySpill(v.claim, e->tokens, used_ms,
                                                 EntryMeta{.entry_class = e->entry_class,
                                                           .domain = domain,
                                                           .restore = e->restore,
                                                           .input_end = e->input_end,
                                                           .scope = e->scope,
                                                           .affinity = e->affinity,
                                                           .stages = std::move(stage_meta)});
             !plan) {
    Log(std::format("{}: a retained entry of {} tokens cannot be spilled ({})", owner.name(),
                    e->length(), plan.error()));
  } else if (plan->stopped) {
    // Its staging failed while its restored blocks were checked:
    // nothing of it can be written, so no room is made (nothing else
    // deleted) for it (`spill full`, as a write that cannot complete).
    Log(std::format("{}: a retained entry of {} tokens cannot be spilled ({})", owner.name(),
                    e->length(), plan->why));
    reason = MissReason::kSpillFull;  // its holds go with the plan
  } else {
    // Gated on what it newly writes (R5b2d): the blocks not already
    // bound to a valid slot (a re-eviction mostly bound to its slots
    // writes, and asks room for, only its new ones); its restore reads
    // every block. Its known blocks are held meanwhile, so making room
    // never frees (or credits) one it claims.
    const std::uint64_t writes = plan->held.new_bytes;
    const std::uint64_t gate_writes =
        reserved_writes > std::numeric_limits<std::uint64_t>::max() - writes
            ? std::numeric_limits<std::uint64_t>::max()
            : writes + reserved_writes;
    const std::uint64_t gate_reads =
        reserved_writes > std::numeric_limits<std::uint64_t>::max() - plan->read_bytes
            ? std::numeric_limits<std::uint64_t>::max()
            : plan->read_bytes + reserved_writes;
    const auto now = Clock::now();
    // What a restore saves: the positions its state holds (a snapshot
    // entry's count, R5b5, not its generated tail, which is prefilled).
    const double recompute =
        static_cast<double>(v.restores()) * owner.settings().recompute_ms_per_token.value / 1000.0;
    std::optional<MissReason> refused;
    // A spill that writes nothing (every block already on the store)
    // spends no write budget, as SpillWriteAdmits: kept even with
    // writes disabled.
    if (writes > most_writes) {
      // More than its caller's bound (a conversation whose slot's file
      // would write less): nothing changed, no room made.
      refused = MissReason::kWriteBudget;
    } else if (gate_writes != 0 && !spill_writes_.WorthSpilling(
                                       recompute, static_cast<double>(gate_writes) / spill_rate,
                                       static_cast<double>(gate_reads) / restore_rate, now)) {
      refused = MissReason::kWriteBudget;
    } else if (!spill_writes_.Covers(gate_writes, now)) {
      // Asked before making room: nothing is deleted for a write the
      // budget refuses.
      refused = MissReason::kWriteBudget;
    } else if (writes != 0 && !(may_delete ? KeepWithinSpillBudget(writes, view, used_at)
                                           : TurnCheckpointFits(spill_budget_, SpilledBytes(view),
                                                                TurnCheckpointBytes(), writes))) {
      // S_spill (the slots' files and the store together) cannot hold
      // its new blocks without deleting a more recently used spill
      // (one that writes nothing asks no room; with may_delete false,
      // cohort room refuses rather than deleting anything).
      refused = MissReason::kSpillFull;
    } else if (retention->index().Get(v.id) == nullptr) {
      // Ended while room was made (a deletion's hooks): nothing to
      // spill (its holds go with the plan).
      return MissReason::kNone;
    }
    if (refused) {
      reason = *refused;  // its holds go with the plan
    } else {
      const auto result = owner.WriteEntrySpill(std::move(*plan));
      if (result.store != 0 && retention->Spilled(v.id, result.store)) {
        return std::nullopt;
      }
      if (result.store != 0 && entry_store_ != nullptr) {
        std::ignore = entry_store_->Drop(result.store);
      }
      // Stored but no longer its to hand over (`Spilled` refused): evicted.
      reason = result.store != 0 || result.refused == MissReason::kNone ? MissReason::kEvicted
                                                                        : result.refused;
    }
  }
  return reason;
}

std::size_t Server::SpillEntries(Llm& owner, std::span<const EntryVictim> victims, bool pressure,
                                 SpillView view) {
  ServingRetention* retention = retention_entries();
  if (retention == nullptr) return 0;
  std::size_t spilled = 0;
  for (const EntryVictim& v : victims) {
    const RetainedEntry* e = retention->index().Get(v.id);
    if (e == nullptr || v.claim == 0) continue;
    // Spilled only under pressure (never at publication or idle), only
    // where its recompute outweighs writing and reading it back (the
    // value gate, D-055) and the write budget covers its new blocks;
    // otherwise dropped for why (SpillEntry).
    // No spill budget (disk spill off) holds nothing: `spill full`; the
    // write budget's own refusals are `write budget`. Only an entry whose
    // claim holds its whole state is written (the others' state is their
    // branch's).
    MissReason reason = spill_budget_ == 0 ? MissReason::kSpillFull : MissReason::kEvicted;
    if (pressure && v.own && owner.has_entry_store()) {
      const std::optional<MissReason> why = SpillEntry(owner, v, *e, view);
      if (!why) {
        ++spilled;
        continue;
      }
      if (*why == MissReason::kNone) continue;  // ended meanwhile
      reason = *why;
    }
    std::ignore = retention->End(v.id, reason);
  }
  return spilled;
}

bool Server::ConversationOntoStore(Llm& owner, Llm::Branch& branch, std::uint64_t most_writes,
                                   SpillView view, bool may_delete, std::uint64_t reserved_writes) {
  ServingRetention* retention = retention_entries();
  if (retention == nullptr || entry_store_ == nullptr || spill_budget_ == 0 ||
      !owner.has_entry_store()) {
    return false;
  }
  // Exclude this branch's own kept spill file from S_spill room-making:
  // a successful move drops it right after (R5b2f1 review residual).
  if (view.spilling == nullptr) view.spilling = &branch;
  // The entry resting on it at its whole length, holding its whole state
  // (the conversation's own: its tokens are the branch's history).
  // Published shared-prefix entries are detached snapshots (attached = false)
  // and outlive this move independently.
  const auto lead = retention->Resting(owner.SourceOf(branch), RetentionClock::now());
  if (!lead) return false;
  const RetainedEntry* e = retention->index().Get(lead->id);
  if (e == nullptr || e->tokens != branch.history()) return false;
  // Spilled as a taken entry is (the value gate on its new blocks, the
  // write budget, room in S_spill, never deleting this branch's own spill
  // for it), or refused with the entry left resting on the branch, whose
  // own spill then decides.
  // Never more than its slot's file would write (Llm::SpillOntoStore).
  if (SpillEntry(owner, *lead, *e, view, most_writes, may_delete, reserved_writes)) return false;
  NotePersistableReclaim();  // moved for room or at a stop: as a spill
  return true;
}

bool Server::PublishPrefixEntry(Llm& owner, Llm::Branch& branch, std::uint64_t request_id,
                                std::size_t boundary) {
  ServingRetention* retention = retention_entries();
  if (retention == nullptr || !retention->CanPublishPrefix(request_id) ||
      branch.history().size() != boundary || boundary < retention->min_prefix_tokens()) {
    return false;
  }
  const auto now = RetentionClock::now();
  const std::span<const std::int32_t> prefix(branch.history().data(), boundary);
  if (retention->RefreshPrefix(request_id, prefix, now)) {
    return true;
  }
  const std::uint64_t cap = RetainedCap();
  retention->set_retained_cap(cap, now);
  if (cap == 0) return false;
  auto snapped = owner.SnapshotEntryBlocks(branch, cap);
  if (!snapped) {
    Log(std::format("{}: no shared-prefix entry at {} tokens ({})", owner.name(), boundary,
                    snapped.error()));
    return false;
  }
  RestorePoints restore{
      .rule = RestorePoints::Rule::kSnapshots, .lowest_resume = 0, .snapshots = {boundary}};
  auto published = retention->PublishPrefix(request_id, prefix, std::move(restore),
                                            owner.SourceOf(branch), std::move(*snapped), now);
  if (!published) {
    Log(std::format("{}: shared-prefix entry at {} tokens not published ({})", owner.name(),
                    boundary, published.error()));
    return false;
  }
  if (!*published) {
    // Either refused for room (MakeRoom) or an equal unexpired entry was
    // refreshed concurrently; check which so callers fall back only on refusal.
    return retention->RefreshPrefix(request_id, prefix, now);
  }
  return true;
}

bool Server::CaptureScopedSnapshot(Llm& owner, Llm::Branch& branch, std::uint64_t request_id,
                                   std::size_t boundary) {
  ServingRetention* retention = retention_entries();
  if (retention == nullptr || !owner.SnapshotEntries() ||
      !retention->CanPublishScopedSnapshot(request_id) || branch.history().size() != boundary ||
      boundary < retention->min_prefix_tokens()) {
    return false;
  }
  const auto now = RetentionClock::now();
  const std::span<const std::int32_t> prefix(branch.history().data(), boundary);
  if (retention->RefreshScopedSnapshot(request_id, prefix, now)) {
    return true;
  }
  // Never raise a lower cap set before this request (RetireRetention refreshes
  // M_state at retirement).
  const std::uint64_t cap = std::min(retention->retained_cap(), RetainedCap());
  if (cap == 0) return false;
  return owner.SnapshotScopedEntryFor(branch, cap);
}

bool Server::SpillWriteAdmits(const Llm& model, const Llm::Branch& branch, std::uint64_t bytes,
                              std::uint64_t restore) {
  const auto now = Clock::now();
  return bytes == 0 ||
         (WorthWriting(model, branch, bytes, restore, now) && spill_writes_.Covers(bytes, now));
}

bool Server::SpillWriteAdmits(const Llm& model, const Llm::Branch& branch) {
  const engine::LiveState::SpillSizes sizes = model.SpillSizesOf(branch);
  return SpillWriteAdmits(model, branch, sizes.writes, sizes.restores);
}

bool Server::ChargeSpillWrite(const Llm& model, const Llm::Branch& branch, std::uint64_t bytes,
                              std::uint64_t restore) {
  if (bytes == 0) {
    return true;  // nothing newly written
  }
  const auto now = Clock::now();
  if (!WorthWriting(model, branch, bytes, restore, now)) {
    return false;
  }
  if (entry_store_ != nullptr) {
    return entry_store_->Charge(spill_writes_, bytes, now, serving_support::NowUnixMs());
  }
  return spill_writes_.TryCharge(bytes, now);
}

bool Server::TrimTurnCheckpoints(std::uint64_t extra, SpillView view) {
  std::size_t dropped = 0;
  std::uint64_t dropped_bytes = 0;
  const auto drop = [&]() {
    // The oldest checkpoint of any idle conversation no request holds,
    // or the oldest unheld shared-prefix checkpoint.
    Llm* model = nullptr;
    Llm::Branch* branch = nullptr;
    std::optional<Clock::time_point> oldest;
    for (const auto& m : models_) {
      if (!m->llm()) {
        continue;
      }
      auto& l = static_cast<Llm&>(*m);
      for (std::size_t i = 0; i < l.branches(); ++i) {
        auto b = l.branch(i);
        if (!b) {
          continue;
        }
        if (const auto at = l.OldestTurnCheckpoint(**b); at && (!oldest || *at < *oldest)) {
          oldest = at;
          model = &l;
          branch = *b;
        }
      }
      if (const auto at = l.OldestSharedPrefixCheckpoint(); at && (!oldest || *at < *oldest)) {
        oldest = at;
        model = &l;
        branch = nullptr;
      }
    }
    if (model == nullptr) {
      return false;  // what is left, requests hold
    }
    const std::uint64_t bytes = branch != nullptr ? model->DropOldestTurnCheckpoint(*branch)
                                                  : model->DropOldestSharedPrefixCheckpoint();
    if (bytes == 0) {
      return false;
    }
    ++dropped;
    dropped_bytes += bytes;
    return true;
  };
  const bool fits = TrimTurnCheckpointBudget(
      spill_budget_, extra, [this, view] { return SpilledBytes(view); },
      [this] { return TurnCheckpointBytes(); }, drop);
  if (dropped != 0) {
    Log(std::format(
        "deleted {} turn checkpoints ({:.1f} MiB), the oldest, past the spill budget of {} GiB "
        "beside the spilled conversations",
        dropped, static_cast<double>(dropped_bytes) / (1U << 20U), spill_budget_ >> 30U));
  }
  return fits;
}

bool Server::KeepWithinSpillBudget(std::uint64_t extra, SpillView view,
                                   std::optional<Clock::time_point> older_than) {
  // Nothing deleted for a conversation (or a swap) that would not fit even
  // with every deletable one gone.
  return SpillBudgetFits(extra, view, older_than) && DeleteSpilledPast(extra, view, older_than);
}

bool Server::DeleteSpilledPast(std::uint64_t extra, SpillView view,
                               std::optional<Clock::time_point> older_than) {
  // Optional caches yield first, before deleting any conversation; held
  // checkpoints remain charged and may leave too little room for a spill.
  (void)TrimTurnCheckpoints(extra, view);
  std::size_t deleted = 0;
  std::uint64_t deleted_bytes = 0;
  bool fits = false;
  std::vector<const Llm::Branch*> tried;        // retained files released, or refused
  std::vector<spill::EntryId> dropped_entries;  // the entry store's, each tried once
  std::size_t deleted_entries = 0;
  for (;;) {
    const std::uint64_t held = SpilledBytes(view);
    if (TurnCheckpointFits(spill_budget_, held, TurnCheckpointBytes(), extra)) {
      fits = true;
      break;
    }
    // The least recently used spilled conversation no request holds; first
    // the files restored conversations kept, which cost only their next
    // spill's whole write.
    Llm* oldest = nullptr;
    Llm::Branch* branch = nullptr;
    bool file_only = false;
    ForEachDeletableSpill(
        view, older_than, [&](Llm& l, Llm::Branch& b, std::uint64_t, bool retained) {
          if (retained && std::ranges::find(tried, &b) != tried.end()) {
            return;  // released (or refused) once already
          }
          if (branch == nullptr || (retained && !file_only) ||
              (retained == file_only && l.LastUsed(b) < oldest->LastUsed(*branch))) {
            oldest = &l;
            branch = &b;
            file_only = retained;
          }
        });
    // An entry on the entry store goes in the same order (R5b2c): after
    // the retained files, before a conversation used more recently.
    if (!file_only) {
      std::optional<spill::EntryId> entry;
      Clock::time_point entry_used{};
      ForEachDeletableStoreEntry(
          older_than, [&](spill::EntryId id, Clock::time_point used, std::uint64_t, double) {
            if (std::ranges::find(dropped_entries, id) != dropped_entries.end()) return;
            if (!entry || used < entry_used) {
              entry = id;
              entry_used = used;
            }
          });
      if (entry && (branch == nullptr || entry_used < oldest->LastUsed(*branch))) {
        dropped_entries.push_back(*entry);  // once: a refused drop is not retried
        NotifyStoreEnded(*entry, MissReason::kSpillFull);
        if (entry_store_->Drop(*entry)) ++deleted_entries;
        continue;
      }
    }
    if (branch == nullptr) {
      break;  // nothing more to delete: still short
    }
    if (file_only) {
      // Once each: one refused (its state not wholly resident) stays counted.
      tried.push_back(branch);
      if (auto released = oldest->ReleaseRetainedSpill(*branch); !released) {
        Log(std::format("{}'s retained spill file could not be released: {}", oldest->name(),
                        released.error()));
      }
      continue;
    }
    const std::uint64_t bytes = oldest->StateBytes(*branch);
    if (auto released = branch->ReleaseIdleState(); !released) {
      Log(std::format("{}'s spilled conversation could not be deleted: {}", oldest->name(),
                      released.error()));
      break;
    }
    ++deleted;
    deleted_bytes += bytes;
  }
  if (deleted != 0) {
    Log(std::format(
        "deleted {} spilled conversations ({:.1f} MiB), the least recently used, "
        "past the spill budget of {} GiB",
        deleted, static_cast<double>(deleted_bytes) / (1U << 20U), spill_budget_ >> 30U));
  }
  if (deleted_entries != 0) {
    Log(
        std::format("deleted {} spilled retained entries, the least recently used, past the spill "
                    "budget of {} GiB",
                    deleted_entries, spill_budget_ >> 30U));
  }
  return fits;
}

std::optional<double> Server::SpillRoomSeconds(std::uint64_t extra, SpillView view) {
  // DeleteSpilledPast's victims, without deleting; every eligible turn
  // checkpoint is trimmed before any of them (only held ones count).
  std::vector<SpillVictim> victims;
  ForEachDeletableSpill(
      view, std::nullopt, [&](Llm& l, Llm::Branch& b, std::uint64_t counted, bool retained) {
        victims.push_back({.conversation = !retained,
                           .used = l.LastUsed(b),
                           .counted = counted,
                           .seconds = retained ? 0.0
                                               : static_cast<double>(b.history().size()) *
                                                     l.settings().recompute_ms_per_token.value /
                                                     1000.0});
      });
  ForEachDeletableStoreEntry(std::nullopt, [&](spill::EntryId, Clock::time_point used,
                                               std::uint64_t counted, double seconds) {
    victims.push_back({.conversation = true, .used = used, .counted = counted, .seconds = seconds});
  });
  return SpillRoomCost(std::move(victims), SpilledBytes(view), TurnCheckpointBytes(true),
                       spill_budget_, extra);
}

bool Server::RoomFor(std::uint64_t needed, std::string_view why, const Llm::Branch* spare) {
  if (needed == 0 || !started_ || torn_down_) {
    return true;
  }
  auto free = node_.FreeBytes();
  return runtime::RoomFor(
      needed, free ? std::optional(*free) : std::nullopt, [&](std::uint64_t shortfall) {
        return Reclaim(shortfall, true, why, nullptr, std::nullopt, false, spare);
      });
}

// One driver-owned reclaim attempt. Gather refreshes eligibility on each round;
// taking a candidate waits outside node.Call and credits actual retirement.
// Measured transfer rates stay fixed while per-kind accounting accumulates
// across rounds. A pending weight selection is credited only by its swap.
struct Server::Reclamation {
  Server& server;
  std::uint64_t needed;
  bool states;
  std::string_view why;
  const Served* running;
  // The model about to run, or one whose cohort runs as a lane (M6 P4b).
  bool Running(const Served* m) const {
    return m == running || (m != nullptr && server.InLane(*m));
  }
  std::optional<memory::ReclaimKind> below_kind;
  bool partial;
  bool ordinary_only = false;
  const Llm::Branch* spare;
  std::uint64_t token_incoming;
  PendingWeightEvictions* pending;
  bool allow_weights;
  bool diagnostic;
  bool host_domain = false;
  bool HostReclaim() const { return !server.node_.unified_memory() && host_domain; }
  std::set<catalog::ExtentId> protected_ids;
  std::uint64_t kept = 0;
  double spill_rate = kSpillBytesPerSecond;
  double restore_rate = kRestoreBytesPerSecond;
  double weight_rate = kWeightReadBytesPerSecond;
  std::array<std::uint64_t, memory::kReclaimKinds> count{};
  std::array<std::uint64_t, memory::kReclaimKinds> freed_by{};
  std::array<double, memory::kReclaimKinds> cost{};
  std::size_t dropped = 0;
  bool took = false;
  // Why the order chose its victims (M6 D1): each selection, as made.
  memory::ReclaimExplanation explanation{};
  bool preview = false;  // a what-if (PlanReclaim): records and changes nothing
  double below_bound = std::numeric_limits<double>::infinity();  // Gather's last bound
  struct HistoryVictim {
    Llm* model;
    Llm::Branch* branch;
    std::uint32_t owner;
    std::uint64_t slot;
  };
  std::vector<HistoryVictim> histories;
  std::vector<TokenReclaimGroup> history_groups;
  // A retained-entry candidate's whole group (R5b2b): it and the entries
  // whose freeable blocks all lie in its claim, ended together.
  std::map<std::uint64_t, std::vector<EntryId>> entry_groups;
  struct WeightView {
    std::uint32_t owner = 0;
    std::uint64_t generation = 0;
    std::uint64_t bytes = 0;
  };
  std::map<catalog::ExtentId, WeightView> weight_views;

  static std::size_t KindIndex(memory::ReclaimKind kind) { return static_cast<std::size_t>(kind); }

  void ReleaseEmptyBacking(std::span<const catalog::ExtentId> protect) {
    // Empty kept state goes before restore-cost selection, with the same
    // activation protection as all later candidates.
    protected_ids.insert(server.activation_protect_.begin(), server.activation_protect_.end());
    protected_ids.insert(protect.begin(), protect.end());
    const std::vector<catalog::ExtentId> extents(protected_ids.begin(), protected_ids.end());
    kept = server.ReleaseKept(needed, running, extents);
  }

  void MeasureRates() {
    // A what-if (preview) folds the transfers seen since the last reclaim
    // into a copy: the rates the next reclaim will use, nothing recorded.
    std::optional<RuntimeTuningTracker> copy;
    if (preview) copy.emplace(server.pager_tuning_);
    RuntimeTuningTracker& tuning = copy ? *copy : server.pager_tuning_;
    // Seed from persisted live-observed device transfer rates if available.
    {
      const RuntimeTuningRecord& pr = tuning.record();
      if (pr.spill_samples > 0 && pr.spill_bytes_per_sec > 0.0) {
        spill_rate = pr.spill_bytes_per_sec;
      }
      if (pr.restore_samples > 0 && pr.restore_bytes_per_sec > 0.0) {
        restore_rate = pr.restore_bytes_per_sec;
      }
      if (pr.weight_read_samples > 0 && pr.weight_read_bytes_per_sec > 0.0) {
        weight_rate = pr.weight_read_bytes_per_sec;
      }
    }
    // Fold newly observed in-process spill/restore transfers into the live EMA.
    {
      Llm::SpillStats all;
      for (const auto& m : server.models_) {
        if (m->llm()) {
          const Llm::SpillStats& s = static_cast<Llm&>(*m).spill_stats();
          all.spilled_bytes += s.spilled_bytes;
          all.spill_seconds += s.spill_seconds;
          all.restored_bytes += s.restored_bytes;
          all.restore_seconds += s.restore_seconds;
        }
      }
      if (all.spilled_bytes > server.last_observed_spilled_bytes_ &&
          all.spill_seconds > server.last_observed_spill_seconds_) {
        tuning.ObserveSpillTransfer(all.spilled_bytes - server.last_observed_spilled_bytes_,
                                    all.spill_seconds - server.last_observed_spill_seconds_);
        if (!preview) {
          server.last_observed_spilled_bytes_ = all.spilled_bytes;
          server.last_observed_spill_seconds_ = all.spill_seconds;
        }
      }
      if (all.restored_bytes > server.last_observed_restored_bytes_ &&
          all.restore_seconds > server.last_observed_restore_seconds_) {
        tuning.ObserveRestoreTransfer(all.restored_bytes - server.last_observed_restored_bytes_,
                                      all.restore_seconds - server.last_observed_restore_seconds_);
        if (!preview) {
          server.last_observed_restored_bytes_ = all.restored_bytes;
          server.last_observed_restore_seconds_ = all.restore_seconds;
        }
      }
      const RuntimeTuningRecord& pr = tuning.record();
      if (pr.spill_samples > 0 && pr.spill_bytes_per_sec > 0.0) {
        spill_rate = pr.spill_bytes_per_sec;
      }
      if (pr.restore_samples > 0 && pr.restore_bytes_per_sec > 0.0) {
        restore_rate = pr.restore_bytes_per_sec;
      }
      constexpr std::uint64_t kEnough = std::uint64_t{1} << 30U;
      if (all.spilled_bytes >= kEnough && all.spill_seconds > 0) {
        spill_rate = static_cast<double>(all.spilled_bytes) / all.spill_seconds;
      }
      if (all.restored_bytes >= kEnough && all.restore_seconds > 0) {
        restore_rate = static_cast<double>(all.restored_bytes) / all.restore_seconds;
      }
    }
    if (server.page_read_bytes_ >= (std::uint64_t{1} << 30U) && server.page_read_seconds_ > 0) {
      weight_rate = static_cast<double>(server.page_read_bytes_) / server.page_read_seconds_;
    } else if (tuning.record().weight_read_samples > 0 &&
               tuning.record().weight_read_bytes_per_sec > 0.0) {
      weight_rate = tuning.record().weight_read_bytes_per_sec;
    } else {
      weight_rate = kWeightReadBytesPerSecond;
    }
  }

  // A co-resident model that does not run but holds a request's state (a
  // request parked or yielded on it, its branch not idle) gives it back as
  // a swap would (M6 P4): its whole conversation state written back within
  // the spill budget, the model sent out (inactive), its state restored at
  // its next activation. One candidate a model (kParkedModel), offered only
  // while the budget could hold the write-back. Each conversation's
  // write-back is charged to the spill write budget as a swap's
  // (EvictPaged): an idle one it refuses is dropped instead (DropUnwritten,
  // the miss reason `write budget`), priced so (its recompute) and not
  // counted on disk; while it would refuse the parked request's own (a
  // live session, never dropped under it) the candidate is not offered.
  static constexpr std::uint64_t kParkedModel = ~std::uint64_t{0};
  void AddParkedCandidate(std::uint32_t i, std::vector<memory::ReclaimCandidate>& candidates) {
    auto& l = static_cast<Llm&>(*server.models_[i]);
    const std::array<Llm*, 1> one{&l};
    const std::set<const Llm::Branch*> dropping = server.PlannedDrops(one);
    bool parked = false;
    std::uint64_t bytes = 0;
    std::uint64_t writes = 0;
    std::uint64_t restored = 0;
    double recompute = 0;
    const Llm::Branch* latest = nullptr;
    for (std::size_t slot = 0; slot < l.branches(); ++slot) {
      auto b = l.branch(slot);
      if (!b) continue;
      const std::uint64_t held = l.ResidentStateBytes(**b);
      if (held == 0) continue;
      parked = parked || !l.BranchIdle(**b);
      bytes += held;
      if (dropping.contains(*b)) {
        recompute += static_cast<double>((*b)->history().size()) *
                     l.settings().recompute_ms_per_token.value / 1000.0;
      } else {
        writes += l.SpillWriteBytes(**b);
        restored += held;
      }
      if (latest == nullptr || l.LastUsed(**b) > l.LastUsed(*latest)) latest = *b;
    }
    if (!parked || Server::LiveDrop(dropping) ||
        !server.SpillBudgetFits(0, {.out = &l, .dropping = &dropping}))
      return;
    candidates.push_back(
        {.kind = memory::ReclaimKind::kIdleState,
         .owner = i,
         .id = kParkedModel,
         .bytes = bytes,
         .last_use = static_cast<std::uint64_t>(l.LastUsed(*latest).time_since_epoch().count()),
         .restore_seconds = (static_cast<double>(writes) / spill_rate) +
                            (static_cast<double>(restored) / restore_rate) + recompute,
         .running = false});
    memory::SetUse(candidates.back(), l.LastStamp(*latest));
  }

  // Takes a kParkedModel candidate: what its write-back freed.
  std::uint64_t TakeParked(Served& owner) {
    if (!owner.residency().active || Running(&owner) || &owner == server.current_ || !owner.llm())
      return 0;
    auto& l = static_cast<Llm&>(owner);
    // The spill budget's room first, less what the write budget will drop
    // (as a swap's preflight): EvictPaged charges each write-back, or drops
    // it, only once that room is made, and gives back a charge whose write
    // never started.
    const std::array<Llm*, 1> one{&l};
    const std::set<const Llm::Branch*> dropping = server.PlannedDrops(one);
    if (Server::LiveDrop(dropping) ||
        !server.KeepWithinSpillBudget(0, {.out = &owner, .dropping = &dropping}))
      return 0;
    const auto before = Occupancy();
    if (auto drained = l.DrainPipelined(/*discard_if_ran=*/false); !drained) {
      server.Log(std::format("{}'s parked state: {}", owner.name(), drained.error()));
      return 0;
    }
    if (server.node_.InRequest(l.paged().stream())) {
      if (auto ended = server.node_.EndRequest(l.paged().stream()); !ended) return 0;
    }
    for (std::size_t i = 0; i < l.branches(); ++i)
      if (auto b = l.branch(i); b && l.ResidentStateBytes(**b) != 0) (void)l.SettleIdle(**b);
    if (const Status out = server.EvictPaged(owner, /*weights=*/false); !out) {
      // A write-back that failed part way (a swap's undo, for this model
      // alone): its files do not hold its state whole, and what of it went
      // out comes back now, into the room it just gave, so the model stays
      // active with its state resident, in the reclaim set. Only the real
      // occupancy drop counts. When even that load fails it cannot stay
      // active (nothing may touch its absent state): it goes out, and its
      // next activation loads what its closure misses (the catalog says
      // what), as after a swap whose undo failed.
      server.Log(std::format("writing {}'s parked state back: {}", owner.name(), out.error()));
      l.StateWrittenBack(false);
      if (auto back = ReloadState(owner); !back) {
        server.Log(std::format("{}'s parked state could not come back ({}): it goes out",
                               owner.name(), back.error()));
        server.Deactivate(owner);
        server.DeactivateIdleModels();
      }
      const auto after = Occupancy();
      return before && after ? *before - std::min(*before, *after) : 0;
    }
    if (owner.HasRetainedState() && !owner.residency().written_back) Server::WroteBack(owner);
    server.Deactivate(owner);
    server.DeactivateIdleModels();  // its weight files close: it opens them when it next runs
    const auto after = Occupancy();
    return before && after ? *before - std::min(*before, *after) : 0;
  }

  // What of `owner`'s state and kept state is not resident, loaded back.
  Status ReloadState(Served& owner) {
    std::vector<catalog::ExtentId> own = owner.state();
    const std::vector<catalog::ExtentId> kept_extents = owner.kept_state();
    own.insert(own.end(), kept_extents.begin(), kept_extents.end());
    std::vector<catalog::ExtentId> again;
    auto listed = server.node_.Call(
        [&]() -> Status {
          for (const auto extent : own) {
            const auto view = server.node_.catalog().Describe(extent);
            if (view && view->state != catalog::ExtentState::kResident) again.push_back(extent);
          }
          return {};
        },
        "listing a failed parked write-back's extents");
    if (!listed || again.empty()) return listed;
    std::vector<engine::LoadStats> log;
    return server.node_.Load(again, std::format("{}'s parked state back", owner.name()), log);
  }

  // Plan-time group credit (M6 R5b2f2): a resident unleased block shared by
  // two or more candidate holders (idle branches via home/alias, or detached
  // retained-entry candidates) is credited to neither alone, so attach a
  // SharedBlockRef to every holder candidate when all holders of the block
  // are present in this gather (including idle branches whose own
  // `sizes.frees` was 0 and detached entries whose blocks are all aliased).
  void AddSharedBlockGroups(std::vector<memory::ReclaimCandidate>& candidates) {
    struct BranchInfo {
      std::uint32_t owner = 0;
      std::size_t slot = 0;
      Llm* model = nullptr;
      Llm::Branch* branch = nullptr;
      std::optional<std::size_t> candidate_idx;
      memory::ReclaimCandidate provisional;
      engine::SlotLifecycle::LiveBlockSets blocks;
      std::vector<StateHandle> resting_claims;
      bool will_drop = false;
      std::uint64_t spill_writes = 0;
      std::uint64_t spill_restores = 0;
      double room_seconds = 0.0;
    };
    struct EntryInfo {
      EntryId id = 0;
      StateHandle claim = 0;
      std::optional<std::size_t> candidate_idx = std::nullopt;
      memory::ReclaimCandidate provisional{};
      const std::vector<catalog::ExtentId>* detached_extents = nullptr;
    };
    std::vector<BranchInfo> branches;
    std::vector<EntryInfo> entries;
    std::map<std::pair<std::uint32_t, std::uint64_t>, std::size_t> idle_idx;
    std::map<std::uint64_t, std::size_t> entry_idx;
    for (std::size_t ci = 0; ci < candidates.size(); ++ci) {
      const auto& c = candidates[ci];
      if (c.held) continue;
      if (c.kind == memory::ReclaimKind::kIdleState && c.id != kParkedModel) {
        idle_idx.emplace(std::pair(c.owner, c.id), ci);
      } else if (c.kind == memory::ReclaimKind::kRetainedEntry) {
        entry_idx.emplace(c.id, ci);
      }
    }
    // Gather eligible idle non-spilled branches across active LLM models.
    for (std::uint32_t i = 0; i < server.models_.size(); ++i) {
      Served* active = server.models_[i].get();
      if (!active->residency().active || !active->llm()) continue;
      auto& l = static_cast<Llm&>(*active);
      const bool is_running = Running(active);
      for (std::size_t slot = 0; slot < l.branches(); ++slot) {
        auto b = l.branch(slot);
        if (!b || *b == spare || !l.BranchIdle(**b) || (*b)->history().empty() ||
            l.SpilledStateBytes(**b) != 0) {
          continue;
        }
        engine::SlotLifecycle::LiveBlockSets blocks = l.LiveBlocksOf(**b);
        if (blocks.own.empty() && blocks.mapped.empty()) continue;
        BranchInfo info{.owner = i,
                        .slot = slot,
                        .model = &l,
                        .branch = *b,
                        .candidate_idx = std::nullopt,
                        .provisional = {},
                        .blocks = std::move(blocks),
                        .resting_claims = l.EntryClaimsOf(**b)};
        if (const auto it = idle_idx.find({i, slot}); it != idle_idx.end()) {
          info.candidate_idx = it->second;
        } else {
          // Was skipped by AddIdleStateCandidates because sizes.frees == 0:
          // build a provisional candidate if it is reclaimable.
          const engine::LiveState::SpillSizes sizes = l.SpillSizesOf(**b);
          std::optional<double> room;
          if (sizes.file <= server.spill_budget_) {
            if (server.SpillWriteAdmits(l, **b, sizes.writes, sizes.restores)) {
              room = server.SpillRoomSeconds(sizes.file, {.spilling = *b});
            }
          }
          info.will_drop = !room.has_value();
          if (info.will_drop && (*b)->HeldByContinuation()) continue;
          info.spill_writes = sizes.writes;
          info.spill_restores = sizes.restores;
          info.room_seconds = room.value_or(0.0);
          info.provisional = memory::ReclaimCandidate{
              .kind = memory::ReclaimKind::kIdleState,
              .owner = i,
              .id = slot,
              .bytes = 0,
              .last_use = static_cast<std::uint64_t>(l.LastUsed(**b).time_since_epoch().count()),
              .restore_seconds = info.will_drop
                                     ? static_cast<double>((*b)->history().size()) *
                                           l.settings().recompute_ms_per_token.value / 1000.0
                                     : (static_cast<double>(sizes.writes) / spill_rate) +
                                           (static_cast<double>(sizes.restores) / restore_rate) +
                                           info.room_seconds,
              .running = is_running};
          memory::SetUse(info.provisional, l.LastStamp(**b));
        }
        branches.push_back(std::move(info));
      }
    }
    // Gather detached retained entries (existing candidates AND provisional
    // ones whose blocks are all aliased by idle branches, so a block held by
    // an idle fork and a detached entry is credited when both go).
    std::map<const void*, std::pair<std::uint32_t, std::vector<catalog::ExtentId>>> detached;
    for (std::uint32_t i = 0; i < server.models_.size(); ++i) {
      Served* m = server.models_[i].get();
      if (!m->residency().active || !m->llm()) continue;
      const auto& l = static_cast<const Llm&>(*m);
      if (auto blocks = l.DetachedState(); !blocks.empty()) {
        detached.emplace(static_cast<const void*>(&l), std::pair(i, std::move(blocks)));
      }
    }
    ServingRetention* retention = server.retention_entries();
    if (retention != nullptr && !detached.empty()) {
      const std::vector<EntryVictim> victims = retention->Victims(RetentionClock::now());
      std::map<EntryId, std::size_t> victim_rank;
      for (std::size_t rank = 0; rank < victims.size(); ++rank) {
        victim_rank.emplace(victims[rank].id, rank);
      }
      std::set<EntryId> covered;
      for (const auto& [lead_id, ci] : entry_idx) {
        std::vector<EntryId> ids{lead_id};
        if (const auto g = entry_groups.find(lead_id); g != entry_groups.end()) {
          ids = g->second;
        }
        for (const EntryId id : ids) {
          covered.insert(id);
          const auto vr = victim_rank.find(id);
          if (vr == victim_rank.end()) continue;
          const EntryVictim& v = victims[vr->second];
          if (v.claim == 0) continue;
          entries.push_back({.id = id, .claim = v.claim, .candidate_idx = ci, .provisional = {}});
        }
      }
      std::set<StateHandle> branch_resting_claims;
      for (const BranchInfo& info : branches) {
        branch_resting_claims.insert(info.resting_claims.begin(), info.resting_claims.end());
      }
      for (std::size_t rank = 0; rank < victims.size(); ++rank) {
        const EntryVictim& v = victims[rank];
        if (v.claim == 0 || covered.contains(v.id) || branch_resting_claims.contains(v.claim)) {
          continue;
        }
        const auto d_it = detached.find(v.source.model);
        if (d_it == detached.end()) continue;
        const std::uint32_t owner = d_it->second.first;
        const auto& l = static_cast<const Llm&>(*server.models_[owner]);
        entries.push_back(
            {.id = v.id,
             .claim = v.claim,
             .candidate_idx = std::nullopt,
             .provisional = EntryReclaimCandidate(v, rank, owner, /*bytes=*/0,
                                                  l.settings().recompute_ms_per_token.value,
                                                  Running(server.models_[owner].get())),
             .detached_extents = &d_it->second.second});
      }
    }
    if (branches.empty() && entries.empty()) return;
    // Live own extents of branches that are NOT eligible candidates
    // (busy, spare, unspillable): gathered outside the catalog lock (D-007).
    std::set<catalog::ExtentId> non_candidate_own;
    {
      std::set<std::pair<const Llm*, const Llm::Branch*>> candidate_branches;
      for (const BranchInfo& info : branches) candidate_branches.emplace(info.model, info.branch);
      for (const auto& m : server.models_) {
        if (!m->residency().active || !m->llm()) continue;
        auto& l = static_cast<Llm&>(*m);
        for (std::size_t s = 0; s < l.branches(); ++s) {
          const auto b = l.branch(s);
          if (!b || l.SpilledStateBytes(**b) != 0 || candidate_branches.contains({&l, *b})) {
            continue;
          }
          const auto own = l.LiveBlocksOf(**b).own;
          non_candidate_own.insert(own.begin(), own.end());
        }
      }
    }
    // Map each extent to its home branch and alias branches.
    std::map<catalog::ExtentId, std::size_t> home_of;
    std::map<catalog::ExtentId, std::vector<std::size_t>> aliases_of;
    std::set<catalog::ExtentId> interesting;
    for (std::size_t bi = 0; bi < branches.size(); ++bi) {
      for (const catalog::ExtentId id : branches[bi].blocks.own) {
        home_of.try_emplace(id, bi);
      }
      for (const catalog::ExtentId id : branches[bi].blocks.mapped) {
        aliases_of[id].push_back(bi);
        interesting.insert(id);
      }
    }
    struct Holder {
      bool is_entry = false;
      std::size_t idx = 0;  // branch index or entries[] index
      auto operator<=>(const Holder&) const noexcept = default;
    };
    std::map<std::vector<Holder>, std::uint64_t> groups;
    const auto analyzed = server.node_.Call(
        [&]() -> Status {
          const catalog::Catalog& catalog = server.node_.catalog();
          // Claims resting on each branch (dropped automatically if that branch spills).
          std::map<catalog::ExtentId, std::vector<std::size_t>> resting_by_extent;
          for (std::size_t bi = 0; bi < branches.size(); ++bi) {
            for (const StateHandle h : branches[bi].resting_claims) {
              const auto closure = catalog.ClaimClosure(catalog::ClaimFromHandle(h));
              if (!closure) continue;
              for (const auto& [extent, gen] : closure->extents) {
                (void)gen;
                resting_by_extent[extent].push_back(bi);
              }
            }
          }
          // Claims belonging to detached entries (existing or provisional).
          std::map<catalog::ExtentId, std::vector<std::size_t>> entry_by_extent;
          for (std::size_t ei = 0; ei < entries.size(); ++ei) {
            const EntryInfo& info = entries[ei];
            const auto closure = catalog.ClaimClosure(catalog::ClaimFromHandle(info.claim));
            if (!closure) continue;
            for (const auto& [extent, gen] : closure->extents) {
              (void)gen;
              if (info.detached_extents != nullptr &&
                  !std::ranges::binary_search(*info.detached_extents, extent)) {
                continue;
              }
              entry_by_extent[extent].push_back(ei);
              interesting.insert(extent);
            }
          }
          for (const catalog::ExtentId extent : interesting) {
            if (protected_ids.contains(extent)) continue;
            const auto view = catalog.Describe(extent);
            if (!view || view->state != catalog::ExtentState::kResident || view->leases != 0 ||
                view->registrations != 0) {
              continue;
            }
            const auto home_it = home_of.find(extent);
            const auto alias_it = aliases_of.find(extent);
            const std::size_t alias_count =
                alias_it == aliases_of.end() ? 0 : alias_it->second.size();
            if (alias_count != view->places) continue;
            // If the extent is currently mapped in its home slot, that home
            // branch must be one of our eligible candidates; otherwise the
            // home branch is busy/spare/unspillable and cannot release it.
            // An extent absent from `home_of` is freeable only when not owned
            // by a live non-candidate branch (checked via `non_candidate_own`).
            std::vector<Holder> holders;
            if (home_it != home_of.end()) {
              holders.push_back({.is_entry = false, .idx = home_it->second});
            }
            if (alias_it != aliases_of.end()) {
              for (const std::size_t bi : alias_it->second) {
                holders.push_back({.is_entry = false, .idx = bi});
              }
            }
            // Match every claim on `extent`: resting claims count only if
            // their branch is already in `holders`; detached kRetainedEntry
            // claims add their entry holder to `holders`.
            std::uint32_t matched_claims = 0;
            if (const auto r_it = resting_by_extent.find(extent); r_it != resting_by_extent.end()) {
              for (const std::size_t bi : r_it->second) {
                const bool branch_included = std::ranges::any_of(
                    holders, [&](const Holder& h) { return !h.is_entry && h.idx == bi; });
                if (branch_included) ++matched_claims;
              }
            }
            if (const auto e_it = entry_by_extent.find(extent); e_it != entry_by_extent.end()) {
              matched_claims += static_cast<std::uint32_t>(e_it->second.size());
              for (const std::size_t ei : e_it->second) {
                holders.push_back({.is_entry = true, .idx = ei});
              }
            }
            if (matched_claims != view->claims) continue;
            std::ranges::sort(holders);
            holders.erase(std::ranges::unique(holders).begin(), holders.end());
            if (holders.size() < 2) continue;
            // Verify the home isn't a live non-candidate branch.
            if (home_it == home_of.end() && non_candidate_own.contains(extent)) continue;
            groups[holders] += view->descriptor.size.value();
          }
          return {};
        },
        "grouping shared state blocks across reclaim candidates");
    if (!analyzed) return;
    // Sum each provisional branch's credited share so KindCosts is not biased
    // toward 0.0 when sizes.writes / sizes.restores are 0.
    std::map<std::size_t, double> branch_share;
    for (const auto& [holders, bytes] : groups) {
      if (bytes == 0) continue;
      const double per_member = static_cast<double>(bytes) / static_cast<double>(holders.size());
      for (const Holder& h : holders) {
        if (!h.is_entry && !branches[h.idx].candidate_idx) {
          branch_share[h.idx] += per_member;
        }
      }
    }
    std::uint64_t next_group = 1;
    for (const auto& [holders, bytes] : groups) {
      if (bytes == 0) continue;
      const std::uint64_t group_id = next_group++;
      std::set<std::size_t> attached_candidates;
      for (const Holder& h : holders) {
        std::size_t ci = 0;
        if (h.is_entry) {
          EntryInfo& info = entries[h.idx];
          if (!info.candidate_idx) {
            info.candidate_idx = candidates.size();
            candidates.push_back(std::move(info.provisional));
          }
          ci = *info.candidate_idx;
        } else {
          BranchInfo& info = branches[h.idx];
          if (!info.candidate_idx) {
            if (!info.will_drop) {
              const double share = branch_share[h.idx];
              const double w =
                  info.spill_writes != 0 ? static_cast<double>(info.spill_writes) : share;
              const double r =
                  info.spill_restores != 0 ? static_cast<double>(info.spill_restores) : share;
              info.provisional.restore_seconds =
                  (w / spill_rate) + (r / restore_rate) + info.room_seconds;
            }
            info.candidate_idx = candidates.size();
            candidates.push_back(std::move(info.provisional));
          }
          ci = *info.candidate_idx;
        }
        // Two entries belonging to one existing entry_group map to one
        // candidate: never count the same candidate twice for one group.
        if (attached_candidates.insert(ci).second) {
          candidates[ci].shared_blocks.push_back({.group = group_id, .bytes = bytes, .members = 0});
        }
      }
      const auto distinct_members = static_cast<std::uint32_t>(attached_candidates.size());
      for (const std::size_t ci : attached_candidates) {
        auto& ref = candidates[ci].shared_blocks.back();
        ref.members = distinct_members;
      }
      if (distinct_members < 2) {
        for (const std::size_t ci : attached_candidates) {
          candidates[ci].shared_blocks.pop_back();
        }
      }
    }
  }

  // Retained entries (M6 R6) whose ending frees memory: the blocks their
  // source model's branches let go (detached) that their claims alone hold
  // (no other claim, lease, registration or place: freeable), so admitted
  // state is never one (D-050). An entry whose freeable blocks all lie in
  // another's claim (an earlier turn of its conversation: the same blocks,
  // R5b2b) frees nothing alone: it goes with that one, one candidate per
  // entry no other contains, credited once with the freeable blocks only
  // its members claim, taking it ends them all, its stamp the newest
  // member's and stale only if every member is. Entries that only share a
  // prefix's blocks (new conversations forked from one entry) stay apart:
  // each frees its own blocks, the shared ones going with the last of
  // them, so a fresh conversation never keeps an old one's alive or ends
  // with it. An entry whose blocks its branch
  // still maps rides on that branch's kIdleState candidate instead: its
  // spill drops the entry's claim and keeps the entry, restorable with the
  // branch. Restored by recompute at the model's measured rate (until R5b2
  // spills entries); a superseded one past its grace carries the oldest
  // stamp, so it goes first of its kind.
  void AddEntryCandidates(std::vector<memory::ReclaimCandidate>& candidates) {
    ServingRetention* retention = server.retention_entries();
    if (retention == nullptr) return;
    std::map<const void*, std::pair<std::uint32_t, std::vector<catalog::ExtentId>>> detached;
    for (std::uint32_t i = 0; i < server.models_.size(); ++i) {
      Served* m = server.models_[i].get();
      if (!m->residency().active || !m->llm()) continue;
      const auto& l = static_cast<const Llm&>(*m);
      if (auto blocks = l.DetachedState(); !blocks.empty()) {
        detached.emplace(static_cast<const void*>(&l), std::pair(i, std::move(blocks)));
      }
    }
    if (detached.empty()) return;
    const std::vector<EntryVictim> victims = retention->Victims(RetentionClock::now());
    const auto listed = server.node_.Call(
        [&]() -> Status {
          const catalog::Catalog& catalog = server.node_.catalog();
          // Each victim's detached, unprotected extents, and who claims each.
          std::vector<std::vector<catalog::ExtentId>> held(victims.size());
          std::map<catalog::ExtentId, std::vector<std::size_t>> claimers;
          for (std::size_t rank = 0; rank < victims.size(); ++rank) {
            const EntryVictim& v = victims[rank];
            const auto at = detached.find(v.source.model);
            if (at == detached.end()) continue;
            const auto closure = catalog.ClaimClosure(catalog::ClaimFromHandle(v.claim));
            if (!closure) continue;
            for (const auto& [extent, generation] : closure->extents) {
              (void)generation;
              if (!std::ranges::binary_search(at->second.second, extent) ||
                  protected_ids.contains(extent)) {
                continue;
              }
              held[rank].push_back(extent);
              claimers[extent].push_back(rank);
            }
          }
          // Only resident blocks free memory by their eviction, and only
          // those no holder but these victims' claims keeps.
          std::map<catalog::ExtentId, std::uint64_t> freeable;
          for (const auto& [extent, ranks] : claimers) {
            const auto view = catalog.Describe(extent);
            if (view && view->state == catalog::ExtentState::kResident &&
                view->claims == ranks.size() && view->leases == 0 && view->registrations == 0 &&
                view->places == 0) {
              freeable.emplace(extent, view->descriptor.size.value());
            }
          }
          for (auto& h : held) {
            std::erase_if(h, [&](catalog::ExtentId e) { return !freeable.contains(e); });
            std::ranges::sort(h);
          }
          // Who contains each victim (claims all its freeable blocks):
          // only claimers of its least-claimed block can. Of two equal
          // sets the later victim (the newer) contains the earlier.
          std::vector<std::vector<std::size_t>> members(victims.size());
          std::vector<bool> head(victims.size(), false);
          for (std::size_t r = 0; r < victims.size(); ++r) {
            if (held[r].empty()) continue;
            const auto narrow = std::ranges::min(
                held[r], {}, [&](catalog::ExtentId e) { return claimers.at(e).size(); });
            head[r] = true;
            for (const std::size_t s : claimers.at(narrow)) {
              if (s == r || !std::ranges::includes(held[s], held[r])) continue;
              if (held[s].size() == held[r].size() && s < r) continue;
              members[s].push_back(r);  // s contains r
              head[r] = false;
            }
          }
          for (std::size_t t = 0; t < victims.size(); ++t) {
            if (!head[t]) continue;
            std::vector<std::size_t> group = members[t];
            group.push_back(t);
            std::ranges::sort(group);
            std::uint64_t bytes = 0;
            for (const catalog::ExtentId extent : held[t]) {
              if (std::ranges::all_of(claimers.at(extent), [&](std::size_t r) {
                    return std::ranges::binary_search(group, r);
                  })) {
                bytes += freeable.at(extent);
              }
            }
            if (bytes == 0) continue;
            // The containing entry names the candidate and its recompute
            // (its tokens restore every member); the newest member gives
            // its stamp; stale only if every member is.
            EntryVictim lead = victims[t];
            lead.stamp = victims[group.back()].stamp;
            lead.stale =
                std::ranges::all_of(group, [&](std::size_t r) { return victims[r].stale; });
            if (group.size() > 1) {
              std::vector<EntryId> ids;
              for (const std::size_t r : group) ids.push_back(victims[r].id);
              entry_groups[lead.id] = std::move(ids);
            }
            const std::uint32_t owner = detached.at(lead.source.model).first;
            const auto& l = static_cast<const Llm&>(*server.models_[owner]);
            candidates.push_back(EntryReclaimCandidate(lead, group.back(), owner, bytes,
                                                       l.settings().recompute_ms_per_token.value,
                                                       Running(server.models_[owner].get())));
          }
          return {};
        },
        "gathering retained entries' reclaim candidates");
    if (!listed) {
      server.Log(std::format("listing retained entries: {}", listed.error()));
      std::erase_if(candidates,
                    [](const auto& c) { return c.kind == memory::ReclaimKind::kRetainedEntry; });
    }
  }

  void Gather(std::vector<memory::ReclaimCandidate>& candidates, double& below) {
    const SwapPhaseTimer timer(diagnostic ? &server.swap_host_phases_.gather_seconds : nullptr);
    histories.clear();
    history_groups.clear();
    entry_groups.clear();
    weight_views.clear();
    const bool unified = server.node_.unified_memory();
    const bool host_reclaim = HostReclaim();
    for (std::uint32_t i = 0; i < server.models_.size(); ++i) {
      const std::size_t first_candidate = candidates.size();
      server.models_[i]->ReclaimCandidates(i, Running(server.models_[i].get()), candidates);
      FilterReclaimCandidatesForDomain(candidates, first_candidate, unified, host_reclaim);
      if (pending != nullptr && server.models_[i].get() == running) {
        // Room for an activation: its incoming model's plans and graphs are
        // used now (its prewarm and first output run them), however long it
        // sat idle. Their own stamps would count every reclaim since its
        // last turn as lost reuse and let the order take them, nearly free,
        // to make room for the model that is about to rebuild them (M6 P2).
        const memory::ReclaimStamp now = memory::StampUse();
        for (std::size_t c = first_candidate; c < candidates.size(); ++c)
          memory::SetUse(candidates[c], now);
      }
      if (states && (unified || host_reclaim) && server.models_[i]->llm()) {
        auto& model = static_cast<Llm&>(*server.models_[i]);
        for (std::size_t slot = 0; slot < model.branches(); ++slot) {
          auto branch = model.branch(slot);
          if (!branch || *branch == spare || !model.HistoryReclaimable(**branch)) {
            continue;
          }
          const auto bytes = model.IdleHistoryBytes(**branch);
          if (bytes == 0) {
            continue;
          }
          histories.push_back({.model = &model, .branch = *branch, .owner = i, .slot = slot});
        }
      }
    }
    if (allow_weights && !host_reclaim) {
      std::set<catalog::ExtentId> pending_ids;
      if (pending != nullptr) {
        pending_ids = pending->rejected;
        for (const auto& selected : pending->selected) pending_ids.insert(selected.extent);
      }
      std::vector<std::vector<catalog::ExtentId>> weights;
      std::vector<std::vector<catalog::ExtentId>> drafter_ids;
      weights.reserve(server.models_.size());
      drafter_ids.reserve(server.models_.size());
      for (const auto& model : server.models_) {
        const bool is_running = Running(model.get());
        weights.push_back(is_running ? std::vector<catalog::ExtentId>{} : model->weights());
        if (!is_running && server.options_.deferred_drafter) {
          auto ids = model->drafter_weights();
          std::ranges::sort(ids);
          drafter_ids.push_back(std::move(ids));
        } else {
          drafter_ids.emplace_back();
        }
      }
      const auto listed = server.node_.Call(
          [&]() -> Status {
            for (std::uint32_t i = 0; i < weights.size(); ++i) {
              for (const auto extent : weights[i]) {
                if (protected_ids.contains(extent) || pending_ids.contains(extent)) continue;
                const auto view = server.node_.catalog().Describe(extent);
                const auto* source = server.node_.scheduler().SourceOf(extent);
                if (!view || !catalog::Catalog::Evictable(*view) || source == nullptr ||
                    view->descriptor.memory_class != catalog::MemoryClass::kWeights ||
                    view->descriptor.recovery != catalog::Recovery::kFromArtifact)
                  continue;
                if (!weight_views
                         .try_emplace(extent, WeightView{.owner = i,
                                                         .generation = view->content_generation,
                                                         .bytes = view->descriptor.size.value()})
                         .second) {
                  return Error("a prepared weight extent has more than one owner");
                }
                candidates.push_back(
                    {.kind = memory::ReclaimKind::kIdleWeights,
                     .owner = i,
                     .id = WeightHandle(extent),
                     .bytes = view->descriptor.size.value(),
                     .last_use = view->last_use,
                     .restore_seconds = static_cast<double>(source->read.length) / weight_rate,
                     .drafter = !drafter_ids[i].empty() &&
                                std::ranges::binary_search(drafter_ids[i], extent)});
                memory::SetUse(candidates.back(), server.models_[i]->weight_use());
              }
            }
            return {};
          },
          "gathering inactive weight reclaim candidates");
      if (!listed) {
        server.Log(std::format("listing inactive weights: {}", listed.error()));
        std::erase_if(candidates,
                      [](const auto& c) { return c.kind == memory::ReclaimKind::kIdleWeights; });
        weight_views.clear();
      }
    }
    // Token histories share charges. Group ordinary histories first, and
    // treat a group crossing the boundary as protected.
    const auto realtime = server.RealtimeModels();
    std::vector<bool> connected;
    connected.reserve(server.models_.size());
    for (const auto& model : server.models_) connected.push_back(realtime.contains(model->name()));
    std::ranges::sort(histories, [&](const HistoryVictim& a, const HistoryVictim& b) {
      if (connected[a.owner] != connected[b.owner]) return !connected[a.owner];
      return a.model->LastUsed(*a.branch) < b.model->LastUsed(*b.branch);
    });
    std::vector<std::uint64_t> capacities;
    capacities.reserve(histories.size());
    for (const auto& history : histories) {
      capacities.push_back(history.model->IdleHistoryBytes(*history.branch));
    }
    history_groups = GroupTokenReclaim(capacities, server.token_memory_.used() + token_incoming,
                                       kExtent, needed);
    std::size_t first = 0;
    for (const auto& group : history_groups) {
      const auto& oldest = histories[first];
      double seconds = 0;
      bool group_running = false;
      for (std::size_t i = first; i < group.end; ++i) {
        const auto& h = histories[i];
        seconds += static_cast<double>(h.branch->history().size()) *
                   h.model->settings().recompute_ms_per_token.value / 1000.0;
        group_running = group_running || Running(h.model);
      }
      candidates.push_back({.kind = memory::ReclaimKind::kTokenHistory,
                            .owner = oldest.owner,
                            .id = oldest.slot,
                            .bytes = group.catalog_bytes,
                            .last_use = static_cast<std::uint64_t>(
                                oldest.model->LastUsed(*oldest.branch).time_since_epoch().count()),
                            .restore_seconds = seconds,
                            .running = group_running,
                            .realtime_protected = connected[histories[group.end - 1].owner]});
      memory::SetUse(candidates.back(), oldest.model->LastStamp(*oldest.branch));
      first = group.end;
    }
    // The running model's next step finds what its last ones used. With
    // concurrent cohorts (M6 P4b) every lane's model runs: each keeps its
    // own floor of its own plans.
    if (server.lanes_.empty()) {
      memory::ProtectFloor(candidates, running != nullptr ? running->plan_floor_bytes() : 0);
    } else {
      for (std::uint32_t i = 0; i < server.models_.size(); ++i) {
        const Served* model = server.models_[i].get();
        if (Running(model)) memory::ProtectFloor(candidates, model->plan_floor_bytes(), i);
      }
    }
    // What a step under way holds counted against its model's floor (F67);
    // it is no victim. Plans and graphs free only what their charge holds
    // past the node's host floor (inside a host charge's ask, the charge it
    // would need): the reclaim's rounds offer no more of them than that
    // (PlanCharge, after the victims tried before are out; RE-155).
    std::erase_if(candidates, [](const memory::ReclaimCandidate& c) { return c.held; });
    // Every active model's idle conversations (co-resident placements keep
    // theirs resident until the order takes them), owned by its index.
    for (std::uint32_t i = 0; states && !host_reclaim && i < server.models_.size(); ++i) {
      Served* active = server.models_[i].get();
      if (!active->residency().active || !active->llm()) continue;
      AddIdleStateCandidates(
          static_cast<Llm&>(*active), i, Running(active), spare,
          {.spill_rate = spill_rate,
           .restore_rate = restore_rate,
           .spill_budget = server.spill_budget_,
           .spill_room = [this, of = static_cast<Llm*>(active)](
                             const Llm::Branch& branch,
                             const engine::LiveState::SpillSizes& sizes) -> std::optional<double> {
             // A write the budget refuses is a drop; its
             // file is what the spill budget counts.
             if (!server.SpillWriteAdmits(*of, branch, sizes.writes, sizes.restores)) {
               return std::nullopt;
             }
             return server.SpillRoomSeconds(sizes.file, {.spilling = &branch});
           }},
          candidates);
      if (!Running(active) && active != server.current_) AddParkedCandidate(i, candidates);
    }
    if (states && !host_reclaim) {
      AddEntryCandidates(candidates);
      AddSharedBlockGroups(candidates);
    }
    if (!realtime.empty()) {
      for (auto& c : candidates) c.realtime_protected = c.realtime_protected || connected[c.owner];
    }
    if (ordinary_only)
      std::erase_if(candidates, [](const auto& c) { return c.realtime_protected; });
    cost = memory::KindCosts(candidates);
    if (below_kind) {
      // What the charge would cost to restore a GiB: its kind's measured
      // cost, or the GB10's when none is held.
      double charged = cost[KindIndex(*below_kind)];
      if (charged == 0) {
        charged = *below_kind == memory::ReclaimKind::kGraph ? kGraphSecondsPerGiB : 0;
      }
      below = memory::ReclaimInflation() + charged;
    }
    below_bound = below;
  }

  std::optional<std::uint64_t> Occupancy() {
    return HostReclaim() ? CatalogOccupancyOf(server.node_, server.node_.host_domain())
                         : CatalogOccupancy(server.node_);
  }

  std::uint64_t Take(const memory::ReclaimCandidate& c) {
    const SwapPhaseTimer timer(diagnostic ? &server.swap_host_phases_.take_seconds : nullptr);
    const bool unified = server.node_.unified_memory();
    const bool host_reclaim = HostReclaim();
    std::uint64_t got = 0;
    if (c.kind == memory::ReclaimKind::kTokenHistory) {
      if (!unified && host_reclaim && c.in_device_domain) return 0;
      if (!unified && !host_reclaim && !c.in_device_domain) return 0;
      std::size_t first = 0;
      bool matched_history = false;
      const auto prospective = [&]() {
        const auto target = server.token_memory_.used() + token_incoming;
        return ((target / kExtent) + (target % kExtent != 0 ? 1U : 0U)) * kExtent;
      };
      const auto before = prospective();
      const auto charged_before = server.node_.token_charged();
      const auto free_before =
          host_reclaim ? std::expected<std::uint64_t, std::string>{std::unexpected(std::string{})}
                       : server.node_.FreeBytes();
      for (const auto& group : history_groups) {
        const auto& oldest = histories[first];
        if (oldest.owner == c.owner && oldest.slot == c.id) {
          matched_history = true;
          for (std::size_t i = first; i < group.end; ++i) {
            auto& h = histories[i];
            if (h.branch != spare && h.model->HistoryReclaimable(*h.branch)) {
              std::ignore = h.branch->ReleaseIdleState();
            }
          }
          break;
        }
        first = group.end;
      }
      if (!matched_history) {
        // Model-owned kTokenHistory caches (e.g. EngineSpeech's VoiceCache or
        // Kokoro ISTFT constants) live outside history_groups: credit only the
        // actual catalog occupancy drop they produce, never raw host-heap bytes.
        const auto before_charge = Occupancy();
        std::uint64_t reclaimed = 0;
        if (c.owner < server.models_.size()) {
          reclaimed = server.models_[c.owner]->Reclaim(c.kind, c.id);
        }
        if (reclaimed != 0) {
          const SwapPhaseTimer heap_timer(
              diagnostic ? &server.swap_host_phases_.heap_release_seconds : nullptr);
          if (diagnostic) ++server.swap_host_phases_.heap_release_calls;
          platform::ReleaseFreeHeap();
        }
        if (before_charge) {
          const auto after_charge = Occupancy();
          got = after_charge ? *before_charge - std::min(*before_charge, *after_charge) : 0;
        }
      } else {
        const auto after = prospective();
        const auto actual_tokens =
            charged_before - std::min(charged_before, server.node_.token_charged());
        if (host_reclaim) {
          // On discrete GPUs, token histories live in host_domain_; never
          // credit VRAM free-byte drops against host-domain pressure.
          got = actual_tokens;
        } else {
          const auto free_after = server.node_.FreeBytes();
          // Dropping a history can also release its resident native state. Count
          // the measured catalog gain once, including overlapping idle victims.
          got = free_before && free_after && *free_after >= *free_before
                    ? *free_after - *free_before
                    : actual_tokens;
        }
        if (token_incoming != 0) {
          const auto target_drop = before - std::min(before, after);
          // The incoming allocation can change which rounded boundary matters.
          // Replace actual token release with the prospective target decrease.
          got = TokenReclaimCredit(got, actual_tokens, target_drop);
        }
      }
    } else if (c.kind == memory::ReclaimKind::kRetainedEntry) {
      if (host_reclaim) return 0;
      // Ended (its claim dropped, never a lease: D-007), then the blocks no
      // holder keeps any more evicted; credited with what that freed.
      ServingRetention* retention = server.retention_entries();
      Served& owner = *server.models_[c.owner];
      if (retention == nullptr || !owner.residency().active || !owner.llm()) return 0;
      got = MeasuredFree(&server.node_, [&]() -> std::optional<std::uint64_t> {
        // The candidate's whole group: its blocks free only with all. The
        // containing entry (the candidate's own) is spilled onto the entry
        // store where the value gate and the write budget admit it (R5b2c),
        // its claim then dropped; its members (earlier turns whose blocks
        // all lie in its claim) end: a hit on them is a prefix of it.
        std::vector<EntryId> ids{c.id};
        if (const auto group = entry_groups.find(c.id); group != entry_groups.end()) {
          ids = group->second;
        }
        const std::vector<EntryVictim> victims = retention->Victims(RetentionClock::now());
        std::vector<EntryVictim> lead;
        for (const EntryVictim& v : victims) {
          if (v.id == c.id) lead.push_back(v);
        }
        bool ended = false;
        if (!lead.empty()) {
          server.SpillEntries(static_cast<Llm&>(owner), lead, /*pressure=*/true);
          ended = true;
        }
        for (const EntryId id : ids) {
          if (id != c.id) ended = retention->End(id, MissReason::kEvicted) || ended;
        }
        if (!ended) return std::nullopt;
        if (const Status collected = static_cast<Llm&>(owner).CollectDetached(); !collected) {
          server.Log(std::format("an ended entry's blocks: {}", collected.error()));
          return 0;
        }
        return c.bytes;
      });
      // Persistable state dropped for room: pressure (D-055 as amended, R5b).
      if (got != 0) server.NotePersistableReclaim();
    } else if (c.kind == memory::ReclaimKind::kIdleState && c.id == kParkedModel) {
      if (host_reclaim) return 0;
      got = TakeParked(*server.models_[c.owner]);
    } else if (c.kind == memory::ReclaimKind::kIdleState) {
      if (host_reclaim) return 0;
      Served& owner = *server.models_[c.owner];
      if (!owner.residency().active || !owner.llm()) {
        return 0;  // only active models' idle state is a candidate
      }
      Llm* const idle_owner = &static_cast<Llm&>(owner);
      auto b = idle_owner->branch(c.id);
      if (!b) {
        return 0;
      }
      // Spill, not clear: within the spill budget (the least recently used
      // spilled state deleted first; once spilled its whole state counts);
      // past it, or with none, dropped. A state larger than the whole
      // budget deletes nothing else first.
      if (idle_owner->ResidentStateBytes(**b) == 0) {
        return 0;  // gone meanwhile: nothing to give back
      }
      // R5b2f: a conversation that is its entry goes onto the entry store
      // (its own gates, on the blocks it newly writes there) before its
      // file's are asked: credited with what its drop freed.
      bool onto_store = false;
      if (idle_owner->MovesOntoStore(**b)) {
        got = MeasuredFree(&server.node_, [&]() -> std::optional<std::uint64_t> {
          onto_store = idle_owner->SpillOntoStore(**b);
          if (!onto_store) return std::nullopt;
          return c.bytes;
        });
      }
      if (!onto_store) {
        // Sized once (M6 R5b2a): its file is what the spill budget counts.
        const engine::LiveState::SpillSizes sizes = idle_owner->SpillSizesOf(**b);
        const std::uint64_t held = sizes.file;
        // Within the spill write budget, asked first: nothing is deleted for
        // a write it refuses (dropped instead, with the reason `write budget`).
        const bool writable =
            server.SpillWriteAdmits(*idle_owner, **b, sizes.writes, sizes.restores);
        // Each way it goes is credited with what it actually freed (its
        // eviction or discard has landed): none of a state already out of
        // residence (a lease that could not page it in asked for this room),
        // none of blocks other holders keep. A victim that gives back less
        // than its count leaves the rest to the next round, or the room is
        // refused.
        got = MeasuredFree(&server.node_, [&]() -> std::optional<std::uint64_t> {
          if (held <= server.spill_budget_ && writable &&
              server.KeepWithinSpillBudget(held, {.spilling = *b})) {
            // Its file alone: the store was asked above.
            const Status spilled = idle_owner->SpillIdle(**b, /*try_store=*/false);
            if (spilled) return c.bytes;
            server.Log(std::format("{}'s idle conversation in slot {}: {}", idle_owner->name(),
                                   c.id, spilled.error()));
            // A spill that failed part way counts as spilled (its slot is out
            // of every closure) though some of it stays resident: never its
            // whole state.
            return 0;
          }
          if (auto released = !writable && !(*b)->HeldByContinuation() ? (*b)->DropUnwritten()
                                                                       : (*b)->ReleaseIdleState();
              !released) {
            return std::nullopt;
          }
          ++dropped;
          server.NotePersistableReclaim();  // dropped for room: pressure
          return c.bytes;
        });
      }
    } else {
      const bool plan_or_graph =
          c.kind == memory::ReclaimKind::kPlan || c.kind == memory::ReclaimKind::kGraph;
      if (host_reclaim && (c.in_device_domain || c.kind != memory::ReclaimKind::kPlan)) return 0;
      if (!unified && !host_reclaim && !c.in_device_domain && c.kind != memory::ReclaimKind::kGraph)
        return 0;
      const std::optional<std::uint64_t> before_charge = Occupancy();
      // Inside a host charge's ask (a plan or graph past the free budget),
      // its shortfall counts the occupancy without the current charge and
      // the charge being asked for: a dropped plan or graph gives back what
      // it took off the rest of the occupancy and off that charge
      // (PagedNode::host_reclaimable, below the floor too; RE-155), the
      // same measure Gather offered it by.
      if (host_reclaim && server.node_.host_asking() && plan_or_graph) {
        const std::uint64_t before_ask = server.node_.host_reclaimable();
        got = server.models_[c.owner]->Reclaim(c.kind, c.id);
        const std::uint64_t now_ask = server.node_.host_reclaimable();
        got = before_ask - std::min(before_ask, now_ask);
      } else {
        const bool host =
            !host_reclaim &&
            (unified ? server.node_.host_asking() : server.node_.device_graph_asking()) &&
            plan_or_graph;
        const std::uint64_t charged =
            host ? (unified ? server.node_.host_charged() : server.node_.device_graph_charged())
                 : 0;
        const std::uint64_t asked = host ? (unified ? server.node_.host_reclaimable()
                                                    : server.node_.device_graph_reclaimable())
                                         : 0;
        got = server.models_[c.owner]->Reclaim(c.kind, c.id);
        if (before_charge) {
          const auto after = Occupancy();
          got = after ? *before_charge - std::min(*before_charge, *after) : 0;
        }
        if (host) {
          const std::uint64_t now_charged =
              unified ? server.node_.host_charged() : server.node_.device_graph_charged();
          const std::uint64_t now_asked =
              unified ? server.node_.host_reclaimable() : server.node_.device_graph_reclaimable();
          const std::uint64_t charge_fell = charged - std::min(charged, now_charged);
          const std::uint64_t ask_fell = asked - std::min(asked, now_asked);
          got = got - std::min(got, charge_fell) + ask_fell;
        }
      }
    }
    if (got != 0) {
      took = true;
      ++count[KindIndex(c.kind)];
      freed_by[KindIndex(c.kind)] += got;
    }
    return got;
  }

  void TakeWeights(std::span<const memory::ReclaimCandidate> victims,
                   std::span<std::uint64_t> freed) {
    const SwapPhaseTimer timer(diagnostic ? &server.swap_host_phases_.take_seconds : nullptr);
    std::vector<catalog::ExtentId> eligible;
    const auto listed = server.node_.Call(
        [&]() -> Status {
          for (const auto& c : victims) {
            const auto extent = WeightExtent(c.id);
            const auto known = weight_views.find(extent);
            const auto view = server.node_.catalog().Describe(extent);
            if (known != weight_views.end() && known->second.owner == c.owner && view &&
                view->content_generation == known->second.generation &&
                view->descriptor.size.value() == c.bytes && catalog::Catalog::Evictable(*view) &&
                !protected_ids.contains(extent))
              eligible.push_back(extent);
          }
          return {};
        },
        "rechecking selected idle weights");
    if (!listed || eligible.empty()) return;
    const auto evicted = server.node_.Evict(eligible);
    if (!evicted) server.Log(std::format("reclaiming idle weights: {}", evicted.error()));
    const std::set<catalog::ExtentId> attempted(eligible.begin(), eligible.end());
    const auto reconciled = server.node_.Call(
        [&]() -> Status {
          for (std::size_t i = 0; i < victims.size(); ++i) {
            const auto extent = WeightExtent(victims[i].id);
            const auto view = server.node_.catalog().Describe(extent);
            if (attempted.contains(extent) && view &&
                view->state == catalog::ExtentState::kNonresident)
              freed[i] = victims[i].bytes;
          }
          return {};
        },
        "reconciling completed idle weight releases");
    if (!reconciled) return;
    for (std::size_t i = 0; i < freed.size(); ++i) {
      if (freed[i] != 0) {
        took = true;
        ++count[KindIndex(memory::ReclaimKind::kIdleWeights)];
        freed_by[KindIndex(memory::ReclaimKind::kIdleWeights)] += freed[i];
        // Inside an activation (its prewarm's plan charges): the switch's
        // displacement record counts them.
        if (auto* parts = server.displacing_;
            parts != nullptr && victims[i].owner < server.models_.size()) {
          parts->evicted_weight_bytes += freed[i];
          AddDisplaced(parts->displaced, server.models_[victims[i].owner]->name(), 1, freed[i]);
        }
      }
    }
  }

  memory::ReclaimRun SelectAndTake() {
    memory::ReclaimRun run;
    // All of it or nothing (memory::RunReclaim): a selection that cannot
    // cover what is needed reclaims nothing (the caller waits or refuses);
    // another round, without it, only when a victim gave back less than its
    // count (held, or gone meanwhile), and what the rounds before took then
    // stays taken even when the rest cannot be covered.
    const auto begin = diagnostic ? Clock::now() : Clock::time_point{};
    const auto gather_before = server.swap_host_phases_.gather_seconds;
    const auto take_before = server.swap_host_phases_.take_seconds;
    const auto gather = [this](auto& candidates, double& below) { Gather(candidates, below); };
    const auto take = [this](const auto& candidate) { return Take(candidate); };
    const auto explain = [this](auto candidates, const memory::ReclaimPlan& plan) {
      Explain(candidates, plan);
    };
    const auto plan_charge = [this] {
      return (server.node_.unified_memory() || HostReclaim())
                 ? server.node_.host_reclaimable()
                 : server.node_.device_graph_reclaimable();
    };
    if (pending == nullptr) {
      run = memory::RunReclaim(
          needed - kept, partial, gather, take,
          [this](auto victims, auto freed) { TakeWeights(victims, freed); }, explain, plan_charge);
    } else {
      // A swap's: its weight victims are left to the swap (`pending`),
      // which evicts them with its own outgoing extents; the rest are taken
      // here, round after round until what is needed is covered (RE-155).
      run = memory::RunDeferredReclaim(
          needed - kept, gather, take,
          [this](const memory::ReclaimCandidate& c, double priority) -> std::uint64_t {
            const auto extent = WeightExtent(c.id);
            const auto known = weight_views.find(extent);
            if (known == weight_views.end()) return 0;
            pending->selected.push_back({.extent = extent,
                                         .generation = known->second.generation,
                                         .candidate = c,
                                         .priority = priority});
            return c.bytes;
          },
          explain, plan_charge);
    }
    if (diagnostic) {
      server.swap_host_phases_.selection_bookkeeping_seconds +=
          std::max(0.0, Seconds(Clock::now() - begin) -
                            (server.swap_host_phases_.gather_seconds - gather_before) -
                            (server.swap_host_phases_.take_seconds - take_before));
    }
    return run;
  }

  void Explain(std::span<const memory::ReclaimCandidate> candidates,
               const memory::ReclaimPlan& plan) {
    // The first selection's need: what the order was asked after the
    // backing released first (later rounds select for what is still short).
    memory::ExplainSelection(candidates, plan, needed - kept, below_bound, explanation);
  }

  std::uint64_t Finish(const memory::ReclaimRun& run) {
    const std::uint64_t freed = run.freed + kept;
    if (explanation.rounds != 0) {
      memory::ReclaimRecord record{
          .unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count(),
          .why = std::string(why),
          .needed = needed,
          .freed = freed,
          .first = kept,
          .freed_by = freed_by,
          .explanation = std::move(explanation)};
      std::ignore = server.reclaim_log_.Push(std::move(record));  // kept only with victims
    }
    if (freed == 0 && run.deferred == 0 && run.short_of_need) {
      ++server.reclaims_short_;
    } else if (pending == nullptr && !partial && freed != 0 && freed < needed) {
      ++server.reclaims_cut_short_;
    }
    if (freed != 0) {
      const SwapPhaseTimer timer(diagnostic ? &server.swap_host_phases_.heap_release_seconds
                                            : nullptr);
      if (diagnostic) ++server.swap_host_phases_.heap_release_calls;
      platform::ReleaseFreeHeap();
    }
    if (took) {
      const auto mib = [](std::uint64_t b) { return static_cast<double>(b) / (1U << 20U); };
      using K = memory::ReclaimKind;
      // Counts, bytes and measured costs only (D-014).
      server.Log(std::format(
          "reclaimed {:.1f} MiB of {:.1f} MiB needed for {}: {} graphs ({:.1f} MiB), {} plans "
          "({:.1f} MiB), {} idle weights ({:.1f} MiB), {} idle conversations {} ({:.1f} MiB); "
          "measured s a GiB: graphs {:.2f}, "
          "plans {:.2f}, idle state {:.2f}; {} history groups discarded ({:.1f} MiB capacity); "
          "{} retained entries ended ({:.1f} MiB)",
          mib(freed), mib(needed), why, count[KindIndex(K::kGraph)],
          mib(freed_by[KindIndex(K::kGraph)]), count[KindIndex(K::kPlan)],
          mib(freed_by[KindIndex(K::kPlan)]), count[KindIndex(K::kIdleWeights)],
          mib(freed_by[KindIndex(K::kIdleWeights)]), count[KindIndex(K::kIdleState)],
          dropped != 0 ? "dropped" : "spilled", mib(freed_by[KindIndex(K::kIdleState)]),
          cost[KindIndex(K::kGraph)], cost[KindIndex(K::kPlan)], cost[KindIndex(K::kIdleState)],
          count[KindIndex(K::kTokenHistory)], mib(freed_by[KindIndex(K::kTokenHistory)]),
          count[KindIndex(K::kRetainedEntry)], mib(freed_by[KindIndex(K::kRetainedEntry)])));
    }
    return freed;
  }
};

std::uint64_t Server::Reclaim(std::uint64_t needed, bool states, std::string_view why,
                              const Served* running, std::optional<memory::ReclaimKind> below_kind,
                              bool partial, const Llm::Branch* spare, std::uint64_t token_incoming,
                              std::span<const catalog::ExtentId> protect,
                              PendingWeightEvictions* pending, bool allow_weights, bool host_domain,
                              bool ordinary_only) {
  if (reclaiming_ || !started_ || torn_down_ || needed == 0) {
    return 0;
  }
  reclaiming_ = true;
  const std::uint64_t traced = base::trace::Enabled() ? base::trace::Now() : 0;
  struct ReclaimGuard {
    explicit ReclaimGuard(bool& a) : active(a) {}
    ReclaimGuard(const ReclaimGuard&) = delete;
    ReclaimGuard& operator=(const ReclaimGuard&) = delete;
    ReclaimGuard(ReclaimGuard&&) = delete;
    ReclaimGuard& operator=(ReclaimGuard&&) = delete;
    bool& active;
    ~ReclaimGuard() { active = false; }
  } guard{reclaiming_};
  const bool diagnostic = options_.diagnostic_budget_cap_bytes.has_value();
  if (diagnostic) ++swap_host_phases_.reclaim_calls;
  Reclamation reclaim{.server = *this,
                      .needed = needed,
                      .states = states,
                      .why = why,
                      .running = running != nullptr ? running : resident(),
                      .below_kind = below_kind,
                      .partial = partial,
                      .ordinary_only = ordinary_only,
                      .spare = spare,
                      .token_incoming = token_incoming,
                      .pending = pending,
                      .allow_weights = allow_weights,
                      .diagnostic = diagnostic,
                      .host_domain = host_domain,
                      .protected_ids = {},
                      .histories = {},
                      .history_groups = {},
                      .entry_groups = {},
                      .weight_views = {}};
  const bool host_reclaim = reclaim.HostReclaim();
  if (!host_reclaim) {
    reclaim.ReleaseEmptyBacking(protect);
  }
  // Admission pressure runs the retention sweep at once (M6 R6): what is
  // past its retention or released goes before anything the order prices.
  // Not inside a swap (`pending`): its closures are being settled.
  // A token admission meets the rounded prospective target, not the
  // charge: the sweep is credited as a token history's take is.
  if (states && !host_reclaim && pending == nullptr && reclaim.kept < needed) {
    const std::uint64_t used_before = token_memory_.used();
    const std::uint64_t charged_before = node_.token_charged();
    const std::uint64_t swept = SweepRetention({}, spare);
    reclaim.kept += TokenFundingCredit(swept, charged_before, node_.token_charged(), used_before,
                                       token_memory_.used(), token_incoming, kExtent);
  }
  if (reclaim.kept >= needed) {
    if (traced != 0) {
      TraceReclaim(traced, why, needed, reclaim.kept, reclaim.count, reclaim.freed_by);
    }
    return reclaim.kept;
  }
  reclaim.MeasureRates();
  const auto run = reclaim.SelectAndTake();
  const std::uint64_t freed = reclaim.Finish(run);
  if (traced != 0) TraceReclaim(traced, why, needed, freed, reclaim.count, reclaim.freed_by);
  return freed;
}

ReclaimWhatIf Server::PlanReclaim(std::uint64_t needed, bool states, const Served* running,
                                  std::span<const catalog::ExtentId> protect, bool swap,
                                  bool host_domain) {
  ReclaimWhatIf plan{.needed = needed};
  if (needed == 0 || !started_ || torn_down_ || reclaiming_) return plan;
  // A swap's room defers its weight victims to the swap (MakeRoomForSwap):
  // its gather refreshes the incoming model's stamps as the swap's does.
  PendingWeightEvictions pending;
  Reclamation reclaim{.server = *this,
                      .needed = needed,
                      .states = states,
                      .why = "a what-if",
                      .running = running != nullptr ? running : resident(),
                      .below_kind = std::nullopt,
                      .partial = false,
                      .spare = nullptr,
                      .token_incoming = 0,
                      .pending = swap ? &pending : nullptr,
                      .allow_weights = true,
                      .diagnostic = false,
                      .host_domain = host_domain,
                      .protected_ids = {},
                      .histories = {},
                      .history_groups = {},
                      .entry_groups = {},
                      .weight_views = {}};
  const bool host_reclaim = reclaim.HostReclaim();
  // ReleaseEmptyBacking's, listed and not evicted.
  if (!host_reclaim) {
    reclaim.protected_ids.insert(activation_protect_.begin(), activation_protect_.end());
    reclaim.protected_ids.insert(protect.begin(), protect.end());
    const std::vector<catalog::ExtentId> held(reclaim.protected_ids.begin(),
                                              reclaim.protected_ids.end());
    if (auto kept = ListKeptBacking(needed, reclaim.running, held); kept) {
      plan.empty_backing = kept->bytes;
    }
    if (plan.empty_backing >= needed) return plan;
    reclaim.kept = plan.empty_backing;
  }
  reclaim.preview = true;
  reclaim.MeasureRates();
  std::vector<memory::ReclaimCandidate> candidates;
  double below = std::numeric_limits<double>::infinity();
  reclaim.Gather(candidates, below);
  memory::LimitPlansToCharge(candidates, (node_.unified_memory() || host_reclaim)
                                             ? node_.host_reclaimable()
                                             : node_.device_graph_reclaimable());
  const memory::ReclaimPlan selected =
      memory::SelectReclaim(candidates, needed - plan.empty_backing, below);
  memory::ExplainSelection(candidates, selected, needed - plan.empty_backing, below,
                           plan.selection);
  return plan;
}

Status Server::SizeSwapRoom(const Served& m, std::span<const catalog::ExtentId> out,
                            SwapRoomSize& size) {
  const auto add = [](std::uint64_t& value, std::uint64_t bytes) {
    if (bytes > UINT64_MAX - value) return false;
    value += bytes;
    return true;
  };
  // Physical occupancy afresh, including required charges above B.
  const auto& catalog = node_.catalog();
  const auto occupancy = catalog.OccupancyOf(node_.domain());
  size.occupancy = occupancy;
  std::uint64_t after = occupancy.Total().value();
  size.evicting = occupancy.evicting.value();
  for (const auto& [extent, generation] : m.activation_closure().extents) {
    const auto view = catalog.Describe(extent);
    if (!view || view->descriptor.domain != node_.domain() ||
        view->content_generation != generation || view->discarded ||
        view->state == catalog::ExtentState::kQuarantined)
      return Error("a swap's incoming closure is stale or invalid");
    const std::uint64_t bytes = view->descriptor.size.value();
    if (!add(after, IncomingCharge(view->state, bytes)))
      return Error("a swap's incoming occupancy overflows");
    if (view->state == catalog::ExtentState::kResident) {
      size.resident += bytes;
    } else if (view->state == catalog::ExtentState::kNonresident) {
      switch (view->descriptor.memory_class) {
        case catalog::MemoryClass::kWeights:
        case catalog::MemoryClass::kRoutedExperts:
          size.read += bytes;
          break;
        case catalog::MemoryClass::kLiveState:
        case catalog::MemoryClass::kRetainedState:
          size.restored += bytes;
          break;
        default:
          size.created += bytes;
          break;
      }
    }
    // The incoming model's own evicting bytes free no room for it: a
    // release tail of its own extents is not waited for.
    if (view->state == catalog::ExtentState::kEvicting)
      size.evicting -= std::min(size.evicting, bytes);
  }
  for (const auto extent : out) {
    const auto view = catalog.Describe(extent);
    if (size.counted.insert(extent).second && view &&
        view->state == catalog::ExtentState::kResident &&
        !add(size.credit, view->descriptor.size.value()))
      return Error("a swap's outgoing credit overflows");
  }
  size.need = after > node_.budget().value() ? after - node_.budget().value() : 0;
  return {};
}

Status Server::MakeRoomForSwap(Served& m, std::span<const catalog::ExtentId> out,
                               PendingWeightEvictions* pending) {
  const SwapPhaseTimer timer(options_.diagnostic_budget_cap_bytes ? &swap_host_phases_.room_seconds
                                                                  : nullptr);
  if (policy_.shrink_budget && budget_ < configured_budget_ && !pressure_.pressed()) {
    // Shared mode's budget back toward the configured one, a step at a time
    // past the target (AdjustSharedBudget's hysteresis), never in one jump.
    const auto pressure = platform::ReadMemoryPressure();
    const std::uint64_t current = node_.budget().value();
    const std::uint64_t raised =
        AdjustSharedBudget(pressure.available, /*pressed=*/false, 0, SharedFloor(), current,
                           configured_budget_, pressure_.limits());
    if (raised != current) {
      if (const auto applied = node_.SetBudget(base::Bytes(raised)); applied) {
        budget_ = applied->value();
      }
    }
  }
  // Round after round while each makes progress (RoomProgress): the bytes
  // still short shrink every round, so this ends.
  RoomProgress progress;
  // The last sizing's numbers, for the refusal (counts and bytes only).
  catalog::Occupancy seen{};
  std::uint64_t short_by = 0;
  // Unpublished entry snapshots (R5b3) go once the reclaim order falls
  // short, before the swap is refused (RelieveRefusedState's rule): what
  // dropping them frees shows in the next round's sizing.
  bool snapshots_dropped = false;
  const auto drop_snapshots = [&]() {
    if (snapshots_dropped) return false;
    snapshots_dropped = true;
    if (DropHeldEntrySnapshots() == 0) return false;
    progress = RoomProgress{};
    return true;
  };
  for (;;) {
    std::uint64_t need = 0;
    std::uint64_t credit = 0;
    std::uint64_t evicting = 0;
    auto sized = node_.Call(
        [&]() -> Status {
          SwapRoomSize size;
          if (auto counted = SizeSwapRoom(m, out, size); !counted) return counted;
          need = size.need;
          credit = size.credit;
          evicting = size.evicting;
          const auto& catalog = node_.catalog();
          seen = size.occupancy;
          const auto add = [](std::uint64_t& value, std::uint64_t bytes) {
            if (bytes > UINT64_MAX - value) return false;
            value += bytes;
            return true;
          };
          if (pending != nullptr) {
            std::erase_if(pending->selected, [&](const auto& selected) {
              const auto view = catalog.Describe(selected.extent);
              const bool valid = view && view->content_generation == selected.generation &&
                                 view->descriptor.size.value() == selected.candidate.bytes &&
                                 catalog::Catalog::Evictable(*view) &&
                                 !size.counted.contains(selected.extent);
              if (!valid) pending->rejected.insert(selected.extent);
              return !valid;
            });
            // Keep only the policy-ordered prefix still needed after actual
            // cache-charge rounding. A single final extent may overshoot.
            std::size_t keep = 0;
            while (keep < pending->selected.size() && credit < need) {
              const auto& selected = pending->selected[keep++];
              if (!add(credit, selected.candidate.bytes))
                return Error("a swap's selected weight credit overflows");
            }
            pending->selected.resize(keep);
          }
          return {};
        },
        "sizing actual missing incoming and selected swap extents");
    if (!sized) return sized;
    if (credit >= need) return {};
    short_by = need - credit;
    // An earlier activation's backing still being released (its lazy-
    // handoff tail, D-033) counts as occupancy until each release lands:
    // wait for it while it moves, before evicting any cache for room it is
    // about to give back (D-007), and size again.
    if (auto tail = release_tail_.lock()) {
      scheduler::EvictionReceipt::Snapshot snapshot;
      if (auto read = node_.Call(
              [&]() -> Status {
                snapshot = tail->Read();
                return {};
              },
              "reading an earlier activation's release tail");
          !read)
        return read;
      if (WaitForReleaseTail(snapshot, evicting, Clock::now(), node_.quiet()) == RoomWait::kWait) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      release_tail_.reset();
    }
    if (!progress.Shrank(need - credit)) {
      if (drop_snapshots()) continue;
      break;
    }
    const auto selected_before = pending == nullptr ? 0 : pending->selected.size();
    // What the swap itself evicts (`out`, credited above) is protected: the
    // order neither offers it again (a weight selected twice would be
    // dropped as counted next round, and the room refused with plans and
    // graphs untried) nor releases it ahead of the swap.
    const auto freed = Reclaim(need - credit, false, "a swap's incoming model", &m, std::nullopt,
                               false, nullptr, 0, out, pending);
    if (freed == 0 && (pending == nullptr || pending->selected.size() == selected_before)) {
      if (drop_snapshots()) continue;
      break;
    }
  }
  const Served* const outgoing = resident();
  const auto mib = [](std::uint64_t b) { return static_cast<double>(b) / (1U << 20U); };
  return Error(std::format(
      "{} to {}: the incoming closure cannot fit without held extents ({:.1f} MiB short of a "
      "{:.1f} MiB budget; occupancy held {:.1f}, retained {:.1f}, idle {:.1f}, pinned {:.1f}, "
      "loading {:.1f}, evicting {:.1f} MiB)",
      outgoing != nullptr ? outgoing->name() : "a swap", m.name(), mib(short_by),
      mib(node_.budget().value()), mib(seen.held.value()), mib(seen.retained.value()),
      mib(seen.idle.value()), mib(seen.pinned.value()), mib(seen.loading.value()),
      mib(seen.evicting.value())));
}

bool Server::AnyResidentState(const std::set<std::string>& keep) {
  for (const auto& m : models_) {
    if (keep.contains(m->name())) continue;
    if (m->llm() && !m->residency().written_back) {
      auto& l = static_cast<Llm&>(*m);
      for (std::size_t i = 0; i < l.branches(); ++i) {
        if (auto b = l.branch(i); b && l.ResidentStateBytes(**b) > 0) {
          return true;
        }
      }
    }
  }
  return false;
}

std::uint64_t Server::HeldStateBytes() const {
  std::uint64_t held = 0;
  for (const auto& m : models_) {
    if (!m->llm()) continue;
    auto& l = static_cast<Llm&>(*m);
    for (std::size_t i = 0; i < l.branches(); ++i) {
      if (auto b = l.branch(i); b && (!l.BranchIdle(**b) || (*b)->HeldByContinuation())) {
        const std::uint64_t bytes = l.ResidentStateBytes(**b);
        held = bytes > UINT64_MAX - held ? UINT64_MAX : held + bytes;
      }
    }
  }
  return held;
}

std::uint64_t Server::SharedFloor() const {
  return SharedBudgetFloor(floor_budget_, HeldStateBytes(), configured_budget_);
}

std::uint64_t Server::RelieveRefusedState(std::uint64_t needed, std::string_view why) {
  // Room is what the budget leaves: while more than it is occupied (a
  // budget lowered below what is held, as shared mode's shrink may), the
  // excess goes first, so it is asked for with the need, and only what is
  // made past it relieves the refusal (a drop that frees a little of the
  // excess makes no room).
  const std::optional<std::uint64_t> occupied = CatalogOccupancy(node_);
  if (!occupied) return 0;
  const std::uint64_t budget = node_.budget().value();
  const std::uint64_t over = *occupied > budget ? *occupied - budget : 0;
  const auto past = [over](std::uint64_t made) { return made > over ? made - over : 0; };
  const std::uint64_t want = needed > UINT64_MAX - over ? UINT64_MAX : needed + over;
  std::uint64_t freed = Reclaim(want, true, why);
  // Unpublished entry snapshots (R5b3) before any active work is refused,
  // waits or borrows: what dropping them freed counts as made.
  if (freed < want) freed += DropHeldEntrySnapshots();
  if (freed >= want || !policy_.shrink_budget || configured_budget_ == 0) return past(freed);
  // Shared mode, the budget shrunk by pressure from outside: the state a
  // request holds is its own (D-050), so its growth is lent the budget back
  // (toward the configured one) rather than refused or kept waiting; the
  // floor then holds it (SharedFloor).
  const std::uint64_t current = node_.budget().value();
  const std::uint64_t lifted = LiftSharedBudget(current, configured_budget_, want - freed);
  if (lifted <= current) return past(freed);
  const auto applied = node_.SetBudget(base::Bytes(lifted));
  if (!applied || applied->value() <= current) return past(freed);
  budget_ = applied->value();
  // Kept for the retry: a shrink in the maintenance before it would take
  // back what was lent (the floor holds the state only once it has grown).
  lent_at_ = Clock::now();
  return past(LiftRelief(want, freed, current, budget_, configured_budget_));
}

std::uint64_t Server::DropHeldEntrySnapshots() {
  const std::optional<std::uint64_t> before = CatalogOccupancy(node_);
  bool dropped = false;
  for (const auto& m : models_) {
    if (m->llm()) dropped = static_cast<Llm&>(*m).DropHeldEntrySnapshots() || dropped;
  }
  if (!dropped || !before) return 0;
  const std::optional<std::uint64_t> after = CatalogOccupancy(node_);
  return after && *after < *before ? *before - *after : 0;
}

std::uint64_t Server::RelieveRoom(std::uint64_t needed, std::string_view why) {
  if (reclaiming_ || !started_ || torn_down_ || needed == 0) return 0;
  const auto free_now = [this]() -> std::uint64_t {
    const auto free = node_.FreeBytes();
    return free ? *free : 0;
  };
  // An earlier activation's backing still being released counts as
  // occupancy until it lands: wait for it while it moves (MakeRoomForSwap's
  // rule, D-007) before spilling anything for room it is about to give.
  const std::uint64_t free_before = free_now();
  if (auto tail = release_tail_.lock()) {
    for (;;) {
      scheduler::EvictionReceipt::Snapshot snapshot;
      std::uint64_t evicting = 0;
      if (!node_.Call(
              [&]() -> Status {
                snapshot = tail->Read();
                evicting = node_.catalog().OccupancyOf(node_.domain()).evicting.value();
                return {};
              },
              "reading an earlier activation's release tail"))
        break;
      if (WaitForReleaseTail(snapshot, evicting, Clock::now(), node_.quiet()) != RoomWait::kWait) {
        release_tail_.reset();  // landed, stalled or holding nothing (as a swap's room)
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  const std::uint64_t free_after = free_now();
  const std::uint64_t landed = free_after > free_before ? free_after - free_before : 0;
  if (landed >= needed) return landed;
  const std::uint64_t short_of = needed - landed;
  // Room is what the budget leaves (RelieveRefusedState's rule): while more
  // than it is occupied, the excess is asked for with the shortfall, all of
  // it or nothing, and only what is made past it is room (with an excess,
  // nothing landed: free was none before and after).
  const std::optional<std::uint64_t> occupied = CatalogOccupancy(node_);
  if (!occupied) return landed;
  const std::uint64_t budget = node_.budget().value();
  const std::uint64_t over = *occupied > budget ? *occupied - budget : 0;
  const std::uint64_t ask = short_of > UINT64_MAX - over ? UINT64_MAX : short_of + over;
  // Every active model's idle conversations (co-resident placements, M6
  // P4), each priced at the rates the reclaim order prices its spill at:
  // its measured ones once a GiB has moved, else the GB10's.
  const auto realtime = RealtimeModels();
  std::vector<RoomOwner> owners;
  for (std::uint32_t i = 0; i < models_.size(); ++i) {
    if (!models_[i]->residency().active || !models_[i]->llm()) continue;
    auto& model = static_cast<Llm&>(*models_[i]);
    IdleStateRates rates{.spill_rate = kSpillBytesPerSecond,
                         .restore_rate = kRestoreBytesPerSecond};
    // No spilled conversation is deleted for this room (below): a spill's
    // room costs nothing more, unless the spill write budget refuses it.
    rates.spill_room = [this, of = &model](
                           const Llm::Branch& branch,
                           const engine::LiveState::SpillSizes& sizes) -> std::optional<double> {
      if (!SpillWriteAdmits(*of, branch, sizes.writes, sizes.restores)) return std::nullopt;
      return 0.0;
    };
    const Llm::SpillStats& s = model.spill_stats();
    constexpr std::uint64_t kEnough = std::uint64_t{1} << 30U;
    if (s.spilled_bytes >= kEnough && s.spill_seconds > 0)
      rates.spill_rate = static_cast<double>(s.spilled_bytes) / s.spill_seconds;
    if (s.restored_bytes >= kEnough && s.restore_seconds > 0)
      rates.restore_rate = static_cast<double>(s.restored_bytes) / s.restore_seconds;
    owners.push_back({.model = &model,
                      .owner = i,
                      .rates = rates,
                      .connected_realtime = realtime.contains(model.name())});
  }
  const auto past = [over](std::uint64_t made) { return made > over ? made - over : 0; };
  // Unpublished entry snapshots (R5b3) go when the idle conversations
  // cannot cover the ask (RelieveRefusedState's rule: before active work
  // waits or is refused); what dropping them freed counts as made, and
  // the idle conversations are asked for the rest.
  std::uint64_t dropped = 0;
  // Each within the spill budget's room as it stands: no spilled
  // conversation deleted, no turn checkpoint trimmed for it (D3a-k).
  const auto pick = [&](std::uint64_t bytes) -> std::vector<RoomVictim> {
    if (owners.empty() || bytes == 0) return {};
    const std::uint64_t spilled_now = SpilledBytes({});
    const std::uint64_t checkpoints = TurnCheckpointBytes();
    return RoomVictims(owners, bytes, [&](std::uint64_t b) {
      return TurnCheckpointFits(spill_budget_, spilled_now, checkpoints, b);
    });
  };
  auto victims = pick(ask);
  bool dropped_snapshots = false;
  if (victims.empty()) {
    dropped = DropHeldEntrySnapshots();
    dropped_snapshots = true;
    if (dropped >= ask) return landed + past(dropped);
    victims = pick(ask - dropped);
  }
  if (victims.empty()) {
    ++reclaims_short_;
    return landed + past(dropped);
  }
  reclaiming_ = true;
  struct Guard {
    explicit Guard(bool& a) : active(a) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    Guard(Guard&&) = delete;
    Guard& operator=(Guard&&) = delete;
    bool& active;
    ~Guard() { active = false; }
  } guard{reclaiming_};
  const std::uint64_t spilled = SpillForRoom(victims);
  if (!dropped_snapshots && spilled < ask) {
    dropped = DropHeldEntrySnapshots();
  }
  const std::uint64_t freed = spilled > UINT64_MAX - dropped ? UINT64_MAX : spilled + dropped;
  const std::uint64_t made = landed + past(freed);
  const auto mib = [](std::uint64_t b) { return static_cast<double>(b) / (1U << 20U); };
  // Counts and bytes only (D-014).
  Log(std::format(
      "room for {}: {:.1f} MiB short ({:.1f} MiB landed from a release tail, {:.1f} MiB occupied "
      "past the budget); {:.1f} MiB of entry snapshots dropped; {} idle conversations chosen, "
      "{:.1f} MiB freed{}",
      why, mib(short_of), mib(landed), mib(over), mib(dropped), victims.size(), mib(spilled),
      made < needed ? "; short (a spill failed, or freed less than its state counted)" : ""));
  if (spilled != 0) platform::ReleaseFreeHeap();
  return made;
}

bool Server::HasActiveNonStateWork() const {
  if (reclaiming_) return true;
  for (const auto& m : models_) {
    if (!m->llm() && m->has_paged() && node_.InRequest(m->paged().stream())) return true;
  }
  return false;
}

bool Server::HasActiveTurnWork() const {
  if (reclaiming_) {
    return true;
  }
  for (const auto& m : models_) {
    if (m->has_paged() && node_.InRequest(m->paged().stream())) {
      return true;
    }
    if (m->llm()) {
      auto& l = static_cast<Llm&>(*m);
      for (std::size_t i = 0; i < l.branches(); ++i) {
        if (auto b = l.branch(i); b) {
          if (!l.BranchIdle(**b) || (*b)->HeldByContinuation()) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

std::expected<api::ReleaseReport, std::string> Server::ReleaseWorkingSet(
    std::string_view reason, const std::set<std::string>& keep_models) {
  if (HasActiveTurnWork()) {
    return std::unexpected("busy");
  }
  CancelDeferredDrafter();
  api::ReleaseReport report;
  std::uint64_t before_occupancy = 0;
  if (auto r = node_.Call(
          [&]() -> Status {
            before_occupancy = node_.catalog().OccupancyOf(node_.domain()).Total().value();
            return {};
          },
          "reading occupancy before release");
      !r) {
    return std::unexpected(r.error());
  }
  const std::uint64_t released_before = node_.ReleasedBackings();
  // What the release gives back is physical memory, not only occupancy:
  // the node pool's empty handles go first (they cost nothing to restore,
  // D-124 as amended), and it stays empty until the next activation, so
  // the backing of everything evicted below is released to the system,
  // not pooled again.
  (void)node_.DrainPool(0);
  pool_released_ = true;
  // Keep connected placements active so their state stays visible to reclaim.
  // Close released models' files on every return.
  struct Settle {
    Settle(Server& s, const std::set<std::string>& names) : server(s), keep(names) {}
    Settle(const Settle&) = delete;
    Settle& operator=(const Settle&) = delete;
    Settle(Settle&&) = delete;
    Settle& operator=(Settle&&) = delete;
    Server& server;
    const std::set<std::string>& keep;
    ~Settle() { server.DeactivateIdleModels(keep); }
  } settle{*this, keep_models};
  for (const auto& m : models_) {
    if (!keep_models.contains(m->name())) m->DropPlans();
  }
  std::vector<std::pair<Llm*, Llm::Branch*>> branches;
  for (const auto& m : models_) {
    if (keep_models.contains(m->name()) || !m->llm() || m->residency().written_back) continue;
    auto& l = static_cast<Llm&>(*m);
    for (std::size_t i = 0; i < l.branches(); ++i) {
      auto b = l.branch(i);
      if (!b || !l.BranchIdle(**b) || (*b)->HeldByContinuation()) {
        continue;
      }
      if ((*b)->history().empty()) {
        if (l.ResidentStateBytes(**b) != 0) {
          if (auto released = (*b)->ReleaseIdleState(); !released) {
            return std::unexpected(
                std::format("releasing state of {}: {}", m->name(), released.error()));
          }
        }
        continue;
      }
      if (l.ResidentStateBytes(**b) != 0) {
        branches.emplace_back(&l, *b);
      }
    }
  }
  std::ranges::sort(branches, [](const auto& a, const auto& b) {
    return a.first->LastUsed(*a.second) > b.first->LastUsed(*b.second);
  });
  // Every model that goes out (ReleaseReport::evicted_models): the running
  // one, then any other whose state or weights were resident.
  std::set<const Served*> went;
  for (const Served* active : active_)
    if (!keep_models.contains(active->name())) went.insert(active);
  for (const auto& [l, branch] : branches) {
    const std::uint64_t held = l->ResidentStateBytes(*branch);
    if (held == 0) continue;
    went.insert(l);
    // R5b2f: a conversation that is its entry goes onto the entry store.
    if (l->SpillOntoStore(*branch)) {
      report.spilled_bytes += held;
      continue;
    }
    // Sized once (M6 R5b2a): its file is what the spill budget counts.
    const engine::LiveState::SpillSizes sizes = l->SpillSizesOf(*branch);
    // Within the spill write budget, asked first: nothing is deleted for a
    // write it refuses (dropped instead, with the reason `write budget`).
    const bool writable = SpillWriteAdmits(*l, *branch, sizes.writes, sizes.restores);
    if (spill_budget_ > 0 && sizes.file <= spill_budget_ && writable &&
        KeepWithinSpillBudget(sizes.file, {.spilling = branch}, l->LastUsed(*branch))) {
      if (auto spilled = l->SpillIdle(*branch, /*try_store=*/false); spilled) {
        report.spilled_bytes += held;
      } else if (l->ResidentStateBytes(*branch) != 0) {
        if (auto released = branch->ReleaseIdleState(); !released) {
          return std::unexpected(
              std::format("releasing state of {}: {}", l->name(), released.error()));
        }
      }
    } else if (auto released = writable ? branch->ReleaseIdleState() : branch->DropUnwritten();
               !released) {
      return std::unexpected(std::format("releasing state of {}: {}", l->name(), released.error()));
    }
  }
  if (const Served* active = resident(); went.contains(active)) {
    report.evicted_model = active->name();
    report.evicted_models.push_back(active->name());
  }
  if (pair_service_ && (resident() == nullptr || !keep_models.contains(resident()->name()))) {
    if (auto r = pair_service_->Release(); !r) return std::unexpected(r.error());
  }
  const auto active_before = active_;
  SetResident(nullptr);
  for (Served* active : active_before)
    if (keep_models.contains(active->name())) AddResident(*active);
  for (const auto& m : models_) {
    // Each model's state bookkeeping follows its own eviction at once, so
    // a failure further on leaves the ones before it consistent.
    std::uint64_t moved = 0;
    if (keep_models.contains(m->name())) continue;
    const auto evicted = EvictPaged(*m, true, &moved);
    if ((moved != 0 || went.contains(m.get())) && m->name() != report.evicted_model)
      report.evicted_models.push_back(m->name());
    if (m->llm() && evicted) {
      if (m->HasRetainedState()) {
        WroteBack(*m);
      } else {
        m->StateWrittenBack(false);
        ClearWrittenBack(*m);
      }
    }
    if (!evicted) {
      return std::unexpected(std::format("evicting {}: {}", m->name(), evicted.error()));
    }
  }

  if (active_.empty() && node_.workspace_pageable()) {
    std::vector<catalog::ExtentId> workspace_to_evict;
    if (auto r = node_.Call(
            [&]() -> Status {
              for (const catalog::ExtentId extent : node_.workspace_extents()) {
                if (const auto view = node_.catalog().Describe(extent);
                    view && view->state == catalog::ExtentState::kResident) {
                  workspace_to_evict.push_back(extent);
                }
              }
              return {};
            },
            "gathering resident workspace extents");
        !r) {
      return std::unexpected(r.error());
    }
    if (!workspace_to_evict.empty()) {
      if (auto evicted = node_.Evict(workspace_to_evict); !evicted) {
        return std::unexpected(std::format("evicting workspace: {}", evicted.error()));
      }
    }
  }
  // Whatever the evictions' releases left in the pool meanwhile.
  (void)node_.DrainPool(0);
  std::uint64_t after_occupancy = 0;
  if (auto r = node_.Call(
          [&]() -> Status {
            after_occupancy = node_.catalog().OccupancyOf(node_.domain()).Total().value();
            return {};
          },
          "reading occupancy after release");
      !r) {
    return std::unexpected(r.error());
  }
  report.reclaimed_bytes =
      before_occupancy > after_occupancy ? before_occupancy - after_occupancy : 0;
  platform::ReleaseFreeHeap();
  report.released_backings = static_cast<std::size_t>(node_.ReleasedBackings() - released_before);
  Log(std::format(
      "released working set ({}) [evicted={}, spilled={:.1f} MiB, reclaimed={:.1f} MiB, "
      "released_backings={}]",
      reason, report.evicted_model.empty() ? "none" : report.evicted_model,
      static_cast<double>(report.spilled_bytes) / (1ULL << 20U),
      static_cast<double>(report.reclaimed_bytes) / (1ULL << 20U), report.released_backings));
  return report;
}

}  // namespace llmp::runtime
