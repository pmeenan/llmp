// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The scheduler's page-ins and evictions (scheduler.h; D-033, D-048,
// D-081; docs/architecture.md#page-in-and-eviction-lifecycles-8): a load
// runs in stages, each an operation of its own, and the scheduler moves it
// from one to the next only on what the previous stage's completion
// proved. Publishing a stage can roll it back at once (a closed lane), which
// runs the load's next step before Publish returns; so a function that
// enters a stage does so last, and code that needs a load again after
// entering another's stage looks it up again.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/check.h"
#include "base/trace.h"
#include "catalog/catalog.h"
#include "providers/direct_reader.h"
#include "scheduler/commands.h"
#include "scheduler/completions.h"
#include "scheduler/group_load.h"
#include "scheduler/scheduler.h"
#include "scheduler/tasks.h"

namespace llmp::scheduler {
namespace {

// A load zeroes its backing on the device instead of reading (PageSource::zero).
bool Zeroes(const PageSource& source) { return source.zero && !source.write_back; }

void Remove(std::deque<catalog::ExtentId>& queue, catalog::ExtentId extent) {
  std::erase(queue, extent);
}

}  // namespace

std::size_t Scheduler::slots_busy() const {
  return static_cast<std::size_t>(std::ranges::count(slots_, SlotState::kBusy));
}

std::size_t Scheduler::slots_quarantined() const {
  return static_cast<std::size_t>(std::ranges::count(slots_, SlotState::kQuarantined));
}

std::size_t Scheduler::copying() const {
  return static_cast<std::size_t>(std::ranges::count_if(loads_, [this](const auto& entry) {
    const Load& load = entry.second;
    if (load.stage != Stage::kCopying || !load.operation.valid()) {
      return false;
    }
    const std::optional<Operation>& operation = operations_[load.operation.index()];
    return operation && operation->id == load.operation && operation->published;
  }));
}

bool Scheduler::NoMailboxEver() const {
  // Quarantine is sticky, so a mailbox it holds never frees.
  return board_.available() == 0 && (board_.exhausted() || board_.open() <= quarantined_);
}

// Sources ---------------------------------------------------------------------------

void Scheduler::SetSource(catalog::ExtentId extent, const providers::ReadSpec& source) {
  base::Check(
      SetSource(
          extent,
          PageSource{.read = source, .landed = false, .destination = 0, .backing = std::nullopt})
          .has_value(),
      "a direct source for an extent that can take one");
}

std::expected<void, WorkError> Scheduler::SetSource(catalog::ExtentId extent,
                                                    const PageSource& source) {
  const auto valid = [&](const auto& range) {
    if (range.piece_count > kMaxDeviceCopies || range.read.kind != providers::IoKind::kRead ||
        range.read.length == 0 || range.read.length > settings_.landing.slot_bytes.value() ||
        (range.file.valid() && !files_.Known(range.file)))
      return false;
    for (std::size_t i = 0; i < range.piece_count; ++i) {
      const auto& p = range.pieces.at(i);
      if (!p.destination || !p.length.value() || p.slot_offset >= range.read.length) return false;
      if (p.zero) {
        if (p.width || p.height || p.src_pitch || p.dst_pitch || p.slot_offset ||
            p.length.value() > UINT64_MAX - p.destination)
          return false;
        continue;
      }
      const auto available = range.read.length - p.slot_offset;
      if (!p.width) {
        if (p.height || p.src_pitch || p.dst_pitch || p.length.value() > available) return false;
      } else if (!p.height || p.width > available || p.width > p.src_pitch ||
                 p.width > p.dst_pitch || p.height - 1 > (available - p.width) / p.src_pitch ||
                 p.width * p.height != p.length.value() || p.width > UINT64_MAX - p.destination ||
                 p.height - 1 > (UINT64_MAX - p.destination - p.width) / p.dst_pitch)
        return false;
    }
    return true;
  };
  if ((source.piece_count && !valid(source)) ||
      (source.additional && (!source.piece_count || source.additional->empty() ||
                             !std::ranges::all_of(*source.additional, [&](const auto& r) {
                               return r.piece_count && valid(r);
                             }))))
    return std::unexpected(WorkError::kInvalid);
  // Pieces: only landed, never for write-back, each inside the read.
  bool pieces_valid = source.piece_count <= kMaxDeviceCopies &&
                      (source.piece_count == 0 || (source.landed && !source.write_back));
  if (source.read.length == 0 || source.read.kind != providers::IoKind::kRead || !pieces_valid ||
      (source.landed &&
       (slots_.empty() || (source.piece_count == 0 && source.destination == 0) ||
        (!source.fresh && source.read.length > settings_.landing.slot_bytes.value()))) ||
      (!source.landed && source.read.memory == nullptr) ||
      (source.backing && source.backing->size == Bytes()) ||
      (source.zero && (!source.landed || source.piece_count != 0 || !source.backing)) ||
      (source.fresh && (!source.landed || source.piece_count != 0 || !source.backing ||
                        source.zero || source.write_back))) {
    return std::unexpected(WorkError::kInvalid);
  }
  if (loads_.contains(extent) || evictions_.contains(extent)) {
    return std::unexpected(WorkError::kBusy);
  }
  const auto view = catalog_.Describe(extent);
  if (!view) {
    return std::unexpected(WorkError::kUnavailable);
  }
  if (source.write_back && view->descriptor.recovery != catalog::Recovery::kPreserve) {
    return std::unexpected(WorkError::kInvalid);  // only live mutable contents are written back
  }
  if (source.fresh && view->descriptor.recovery != catalog::Recovery::kDiscardable) {
    return std::unexpected(WorkError::kInvalid);  // only scratch has no contents to bring
  }
  if (source.file.valid() && (source.write_back || !files_.Known(source.file))) {
    return std::unexpected(WorkError::kInvalid);  // a write-back place names its own descriptor
  }
  const auto old = sources_.find(extent);
  if (pinned_.contains(extent) && (old == sources_.end() || !SamePlace(old->second, source))) {
    return std::unexpected(WorkError::kBusy);  // a captured graph names its place (D-090)
  }
  if (view->state != catalog::ExtentState::kNonresident) {
    // Its backing is where its last source put it: an eviction must unmap
    // that place, so the place cannot change until then. With no source
    // yet, its owner mapped it and says where.
    if (old != sources_.end() && old->second.backing != source.backing) {
      return std::unexpected(WorkError::kBusy);
    }
    // A write-back copies the live contents from where they are: the
    // destination (or memory, for a direct place) cannot move either.
    if (old != sources_.end() && source.write_back &&
        (old->second.landed != source.landed ||
         (source.landed ? old->second.destination != source.destination
                        : old->second.read.memory != source.read.memory))) {
      return std::unexpected(WorkError::kBusy);
    }
  } else if (view->preserved) {
    // The preserved contents are at the write-back place that wrote them
    // and nowhere else: a source naming another range would restore other
    // bytes under their generation (invariant 4). The backing may move.
    if (old == sources_.end() || !source.write_back || !old->second.write_back ||
        old->second.read.fd != source.read.fd || old->second.read.offset != source.read.offset ||
        old->second.read.length != source.read.length) {
      return std::unexpected(WorkError::kBusy);
    }
  }
  sources_[extent] = source;
  PlacementChanged();
  return {};
}

bool SamePlace(const PageSource& a, const PageSource& b) {
  if (a.backing != b.backing || a.landed != b.landed) {
    return false;
  }
  if (!a.landed) {
    return a.read.memory == b.read.memory;
  }
  const auto same = [](const auto& left, const auto& right) {
    if (left.piece_count != right.piece_count || left.piece_count > kMaxDeviceCopies) return false;
    for (std::size_t i = 0; i < left.piece_count; ++i) {
      const auto& x = left.pieces.at(i);
      const auto& y = right.pieces.at(i);
      if (x.destination != y.destination || x.length != y.length || x.width != y.width ||
          x.zero != y.zero || x.height != y.height || x.dst_pitch != y.dst_pitch)
        return false;
    }
    return true;
  };
  if (a.destination != b.destination || !same(a, b)) return false;
  if (a.additional == b.additional) return true;
  return a.additional && b.additional && std::ranges::equal(*a.additional, *b.additional, same);
}

std::expected<void, WorkError> Scheduler::PinPlaces(std::span<const catalog::ExtentId> extents) {
  for (const catalog::ExtentId extent : extents) {
    if (!sources_.contains(extent)) {
      return std::unexpected(WorkError::kUnavailable);
    }
  }
  for (const catalog::ExtentId extent : extents) {
    ++pinned_[extent];
  }
  if (!extents.empty()) PlacementChanged();
  return {};
}

void Scheduler::UnpinPlaces(std::span<const catalog::ExtentId> extents) {
  bool changed = false;
  for (const catalog::ExtentId extent : extents) {
    const auto found = pinned_.find(extent);
    if (found != pinned_.end()) {
      changed = true;
      if (--found->second == 0) pinned_.erase(found);
    }
  }
  if (changed) PlacementChanged();
}

std::expected<void, WorkError> Scheduler::ForgetPlaces(std::span<const catalog::ExtentId> extents) {
  for (const catalog::ExtentId extent : extents) {
    const auto view = catalog_.Describe(extent);
    if (loads_.contains(extent) || evictions_.contains(extent) || !view ||
        view->state != catalog::ExtentState::kNonresident) {
      return std::unexpected(WorkError::kBusy);
    }
  }
  bool changed = false;
  for (const catalog::ExtentId extent : extents) {
    changed = pinned_.erase(extent) + sources_.erase(extent) != 0 || changed;
  }
  if (changed) PlacementChanged();
  return {};
}

// Materialization -------------------------------------------------------------------

std::expected<bool, WorkError> Scheduler::PageInsRetired(
    std::span<const catalog::ExtentId> extents) const {
  bool retired = true;
  for (const auto extent : extents) {
    const auto view = catalog_.Describe(extent);
    if (!view) return std::unexpected(WorkError::kUnavailable);
    if (loads_.contains(extent)) {
      retired = false;
    } else if (view->state != catalog::ExtentState::kResident &&
               view->state != catalog::ExtentState::kNonresident) {
      return std::unexpected(WorkError::kUnavailable);
    }
  }
  return retired;
}

std::expected<Readiness, WorkError> Scheduler::AwaitPageIns(
    TaskId task, std::span<const catalog::ExtentId> extents) {
  auto* record = Record(task);
  const auto task_view = tasks_.Describe(task);
  if (!record || record->finished || !task_view || task_view->cancelled)
    return std::unexpected(WorkError::kClosed);
  // Authenticate the entire set before adding any waiter. Extent IDs include
  // their catalog generation; content/source authentication remains the owner
  // collecting the completed pages' responsibility.
  const auto retired = PageInsRetired(extents);
  if (!retired) return std::unexpected(retired.error());
  if (*retired) return Readiness::kReady;
  for (const auto extent : extents) {
    const auto load = loads_.find(extent);
    if (load == loads_.end()) continue;
    if (std::ranges::find(load->second.waiters, task) != load->second.waiters.end()) continue;
    if (load->second.waiters.size() >= settings_.waiters) return std::unexpected(WorkError::kBusy);
    Join(load->second, *record);
  }
  return Readiness::kWaiting;
}

std::expected<Readiness, WorkError> Scheduler::Materialize(TaskId task,
                                                           const catalog::Closure& closure) {
  TaskRecord* record = Record(task);
  const std::optional<TaskView> view = tasks_.Describe(task);
  if (record == nullptr || record->finished || !view || view->cancelled) {
    return std::unexpected(WorkError::kClosed);
  }
  bool waiting = false;
  // One budget for the whole decision: every check below, and each load it
  // begins, sees the same B (it changes only on this thread, SetBudget).
  const Bytes limit = budget();
  for (const auto& [extent, generation] : closure.extents) {
    const auto found = catalog_.Describe(extent);
    if (!found) {
      return std::unexpected(WorkError::kUnavailable);
    }
    switch (found->state) {
      case catalog::ExtentState::kResident:
        if (found->content_generation != generation || found->discarded) {
          return std::unexpected(WorkError::kStale);
        }
        continue;
      case catalog::ExtentState::kLoading: {
        const auto load = loads_.find(extent);
        base::Check(load != loads_.end(), "a loading extent without its page-in");
        if (std::ranges::find(load->second.waiters, task) == load->second.waiters.end()) {
          if (load->second.waiters.size() >= settings_.waiters) {
            return std::unexpected(WorkError::kBusy);
          }
          Join(load->second, *record);
        }
        waiting = true;
        continue;
      }
      case catalog::ExtentState::kNonresident: {
        const auto source = sources_.find(extent);
        if (source == sources_.end() || lanes_.storage == nullptr ||
            (source->second.landed && !CanCopy()) ||
            (source->second.backing && lanes_.device == nullptr && lanes_.backing == nullptr)) {
          return std::unexpected(WorkError::kUnavailable);
        }
        if (found->content_generation != generation) {
          return std::unexpected(WorkError::kStale);  // a load restores current contents only
        }
        if (source->second.write_back && !found->preserved) {
          // Nothing was written back at this generation: the place holds
          // no contents the closure could use (invariant 4).
          return std::unexpected(WorkError::kUnavailable);
        }
        if (board_.available() == 0) {
          return std::unexpected(NoMailboxEver() ? WorkError::kUnavailable : WorkError::kBusy);
        }
        if (auto begun = BeginPageIn(*record, extent, source->second, limit); !begun) {
          return std::unexpected(begun.error());
        }
        waiting = true;
        continue;
      }
      case catalog::ExtentState::kEvicting: {
        // An unmap in flight: wait for it, then materialize again.
        const auto eviction = evictions_.find(extent);
        if (eviction == evictions_.end()) {
          return std::unexpected(WorkError::kBusy);
        }
        if (eviction->second.stage == EvictStage::kParked) {
          // Parked with its backing kept: the extent takes its own backing
          // back, if the eviction keeps the contents' generation (artifact
          // contents or scratch, catalog::KeepsGenerationOnEviction, or
          // written back); otherwise they are gone.
          const auto source = sources_.find(extent);
          const bool keeps =
              catalog::KeepsGenerationOnEviction(found->descriptor) || eviction->second.write_back;
          if (!keeps || found->content_generation != generation) {
            return std::unexpected(WorkError::kStale);
          }
          if (source == sources_.end() || lanes_.storage == nullptr ||
              (source->second.landed && !CanCopy())) {
            return std::unexpected(WorkError::kUnavailable);
          }
          if (board_.available() == 0) {
            return std::unexpected(NoMailboxEver() ? WorkError::kUnavailable : WorkError::kBusy);
          }
          // Its bytes leave the occupancy and come back as the load's: the
          // load fits exactly when the occupancy is within B now.
          if (catalog_.OccupancyOf(found->descriptor.domain).Total() > limit) {
            return std::unexpected(WorkError::kOverBudget);
          }
          auto receipt = eviction->second.receipt;
          if (receipt) receipt->Transfer();
          EndParked(extent);
          if (auto begun = BeginPageIn(*record, extent, source->second, limit, /*own=*/true,
                                       std::move(receipt));
              !begun) {
            return std::unexpected(begun.error());
          }
          waiting = true;
          continue;
        }
        std::vector<TaskId>& waiters = eviction->second.waiters;
        if (std::ranges::find(waiters, task) == waiters.end()) {
          if (waiters.size() >= settings_.waiters) {
            return std::unexpected(WorkError::kBusy);
          }
          waiters.push_back(task);
          ++record->waiting;
        }
        waiting = true;
        continue;
      }
      case catalog::ExtentState::kQuarantined:
        return std::unexpected(WorkError::kUnavailable);
    }
  }
  return waiting ? Readiness::kWaiting : Readiness::kReady;
}

std::expected<Readiness, WorkError> Scheduler::MaterializeGroup(
    TaskId task, const catalog::Closure& closure, const std::shared_ptr<GroupEvent>& group_event) {
  const auto ready = Materialize(task, closure);
  if (!ready || !group_event || *ready == Readiness::kReady) {
    return ready;
  }
  if (std::ranges::any_of(pending_group_events_,
                          [&](const PendingGroupEvent& p) { return p.event == group_event; })) {
    return ready;
  }
  // Collect landed extents in this group whose Stage::kCopying has not yet
  // been published to the copy stream. The last one to enter OpenStage(kCopying)
  // will carry `group_event` so its fence orders after every earlier copy in
  // the group on the single FIFO copy stream (M6 P5c). A fence covers the
  // group only if every extent of it is resident or loading toward such a
  // copy: a fresh (scratch: mapped, never copied) or direct (read into its
  // backing, no copy) load is not behind it, nor one not yet begun. Then, or
  // with no copy left to carry it, the event completes when the group is
  // resident (GroupLoadProgress::MarkReady).
  std::vector<catalog::ExtentId> pending_copy;
  std::vector<catalog::ExtentId> members;
  for (const auto& [extent, generation] : closure.extents) {
    (void)generation;
    const auto load = loads_.find(extent);
    if (load == loads_.end()) {
      // Resident now, or loaded later (waiting out its eviction): only the
      // former is behind the fence.
      const auto view = catalog_.Describe(extent);
      if (!view || view->state != catalog::ExtentState::kResident) return ready;
      continue;
    }
    if (!load->second.source.landed || load->second.source.fresh) {
      return ready;  // no fence covers it
    }
    members.push_back(extent);
    const bool copy_published =
        (!load->second.source.additional ||
         load->second.next_read == load->second.source.additional->size()) &&
        load->second.stage == Stage::kCopying && load->second.operation.valid();
    if (!copy_published) {
      pending_copy.push_back(extent);
    }
  }
  if (!pending_copy.empty()) {
    pending_group_events_.push_back(PendingGroupEvent{
        .event = group_event,
        .pending_copy = std::move(pending_copy),
        .members = std::move(members),
    });
  }
  return ready;
}

void Scheduler::AttachGroupEvent(catalog::ExtentId extent, DeviceWork& work) {
  for (auto it = pending_group_events_.begin(); it != pending_group_events_.end();) {
    if (!std::ranges::contains(it->pending_copy, extent)) {
      ++it;
      continue;
    }
    if (it->event->failed.load()) {
      // An earlier extent of this group already failed: refuse to attach its
      // event as a waitable fence.
      it = pending_group_events_.erase(it);
      continue;
    }
    std::erase(it->pending_copy, extent);
    if (it->pending_copy.empty()) {
      if (!work.group_event) {
        work.group_event = std::move(it->event);
        it = pending_group_events_.erase(it);
        continue;
      }
      // Another group's event is already attached to this exact copy (only
      // possible when two callers overlap on one extent): keep it pending so
      // it never overwrites the first event.
      it->pending_copy.push_back(extent);
      ++it;
      continue;
    }
    // Non-last copy in a multi-extent group: poison the event if this copy is
    // refused or fails on the copy lane before the last copy finishes.
    if (!work.group_fail_event) {
      work.group_fail_event = it->event;
    }
    ++it;
  }
}

void Scheduler::FailGroupEvent(catalog::ExtentId extent) {
  for (auto it = pending_group_events_.begin(); it != pending_group_events_.end();) {
    if (std::ranges::contains(it->members, extent)) {
      it->event->failed.store(true);
      it = pending_group_events_.erase(it);
    } else {
      ++it;
    }
  }
}

void Scheduler::SettlePendingGroupEvents(catalog::ExtentId extent, bool loaded) {
  for (auto it = pending_group_events_.begin(); it != pending_group_events_.end();) {
    if (!std::ranges::contains(it->members, extent)) {
      ++it;
      continue;
    }
    if (!loaded) {
      it->event->failed.store(true);
      it = pending_group_events_.erase(it);
      continue;
    }
    if (!std::ranges::contains(it->pending_copy, extent)) {
      ++it;
      continue;
    }
    // Loaded without carrying the event (another group's event took its
    // copy): no fence of this event's covers it, so the event is left to
    // complete when its group is resident.
    it = pending_group_events_.erase(it);
  }
}

void Scheduler::WatchGroups(std::span<const LoadGroup> groups,
                            std::shared_ptr<GroupLoadProgress> progress) {
  if (!progress || groups.empty()) return;
  for (const GroupWatch& existing : group_watches_) {
    if (existing.progress.lock() == progress) return;
  }
  GroupWatch watch;
  watch.progress = progress;
  watch.remaining.assign(groups.size(), 0);
  watch.resident.assign(groups.size(), 0);
  watch.settled.assign(groups.size(), 0);
  for (std::size_t g = 0; g < groups.size(); ++g) {
    const auto& closure = groups[g].closure;
    for (const auto& [extent, expected_gen] : closure.extents) {
      const auto view = catalog_.Describe(extent);
      const bool already_resident = view && view->state == catalog::ExtentState::kResident &&
                                    view->content_generation == expected_gen && !view->discarded;
      if (already_resident) {
        ++watch.resident[g];
      } else {
        ++watch.remaining[g];
      }
      watch.index[extent].push_back(GroupWatch::Entry{
          .group = g,
          .expected_gen = expected_gen,
          .counted = already_resident,
      });
    }
    progress->UpdateResident(g, watch.resident[g]);
    if (watch.remaining[g] == 0) {
      watch.settled[g] = 1;
      progress->MarkReady(g, watch.resident[g]);
    }
  }
  while (watch.ready_prefix < groups.size() && watch.settled[watch.ready_prefix] == 1) {
    ++watch.ready_prefix;
  }
  if (!watch.failed && watch.ready_prefix >= progress->commit_after()) {
    watch.committed = true;
    progress->MarkCommitted(watch.ready_prefix);
  }
  group_watches_.push_back(std::move(watch));
}

void Scheduler::UnwatchGroups(const std::shared_ptr<GroupLoadProgress>& progress) {
  if (!progress) return;
  std::erase_if(group_watches_, [&](const GroupWatch& watch) {
    const auto live = watch.progress.lock();
    return !live || live == progress;
  });
}

void Scheduler::SettleGroupWatches(catalog::ExtentId extent, bool loaded, WorkError error) {
  for (auto it = group_watches_.begin(); it != group_watches_.end();) {
    const auto progress = it->progress.lock();
    if (!progress || progress->done()) {
      it = group_watches_.erase(it);  // its swap ended (SwapProgram::Finished)
      continue;
    }
    const auto found = it->index.find(extent);
    if (found == it->index.end()) {
      ++it;
      continue;
    }
    for (GroupWatch::Entry& entry : found->second) {
      const std::size_t g = entry.group;
      if (!loaded) {
        if (it->settled[g] != 2) {
          it->settled[g] = 2;
          it->failed = true;
          progress->MarkFailed(g, error, extent);
        }
        continue;
      }
      if (it->settled[g] != 0 || entry.counted) continue;
      const auto view = catalog_.Describe(extent);
      if (!view || view->state != catalog::ExtentState::kResident ||
          view->content_generation != entry.expected_gen || view->discarded) {
        it->settled[g] = 2;
        it->failed = true;
        progress->MarkFailed(g, WorkError::kStale, extent);
        continue;
      }
      entry.counted = true;
      ++it->resident[g];
      if (it->remaining[g] > 0) --it->remaining[g];
      progress->UpdateResident(g, it->resident[g]);
      if (it->remaining[g] == 0) {
        it->settled[g] = 1;
        progress->MarkReady(g, it->resident[g]);
      }
    }
    while (it->ready_prefix < it->settled.size() && it->settled[it->ready_prefix] == 1) {
      ++it->ready_prefix;
    }
    if (!it->committed && !it->failed && it->ready_prefix >= progress->commit_after()) {
      it->committed = true;
      progress->MarkCommitted(it->ready_prefix);
    }
    ++it;
  }
}

void Scheduler::SettleLeaseWaiters(catalog::ExtentId extent, Load& load, bool loaded) {
  for (const catalog::LeaseId lease : load.lease_waiters) {
    const auto found = held_.find(lease);
    if (found == held_.end()) continue;
    Held& held = found->second;
    const auto at = std::ranges::lower_bound(held.loading, extent, {},
                                             &std::pair<catalog::ExtentId, std::uint64_t>::first);
    if (at == held.loading.end() || at->first != extent) continue;
    const std::uint64_t expected_gen = at->second;
    held.loading.erase(at);
    if (held.ending) continue;
    if (loaded) {
      if (auto extended = catalog_.ExtendLease(lease, extent, expected_gen); extended) {
        const auto ins = std::ranges::lower_bound(held.extents, extent);
        if (ins == held.extents.end() || *ins != extent) {
          held.extents.insert(ins, extent);
        }
      } else {
        held.failed = true;
        if (!held.failed_extent.valid()) held.failed_extent = extent;
      }
    } else {
      held.failed = true;
      if (!held.failed_extent.valid()) held.failed_extent = extent;
    }
  }
}

std::expected<void, WorkError> Scheduler::BeginPageIn(TaskRecord& record, catalog::ExtentId extent,
                                                      const PageSource& source, Bytes limit,
                                                      bool own,
                                                      std::shared_ptr<EvictionReceipt> receipt) {
  // Backing a parked eviction kept, if one keeps a compatible one: the
  // load is allowed that extent's bytes over B because the parked
  // eviction completes in the same step, moving the charge.
  std::optional<catalog::ExtentId> donor;
  Bytes budget = limit;
  // Only where the extent's charge is its backing's size, so that moving a
  // charge moves exactly the bytes kept.
  const auto view = catalog_.Describe(extent);
  if (!own && source.backing && view && view->descriptor.size == source.backing->size) {
    donor = Donor(*source.backing, view->descriptor.domain);
    if (donor) {
      budget = budget.Plus(source.backing->size).value_or(budget);
    }
  }
  const auto ticket = catalog_.BeginLoad(extent, budget);
  if (!ticket) {
    // Own backing: its eviction has ended, and the kept backing is still
    // the lane's; it must not be left unaccounted. BeginLoad cannot refuse
    // here (the extent is nonresident and its bytes were just freed).
    base::Check(!own, "a load refused the backing its own parked eviction kept");
    return std::unexpected(ErrorOf(ticket.error()));
  }
  if (donor) {
    receipt = evictions_.at(*donor).receipt;
    if (receipt) receipt->Transfer();
    EndParked(*donor);
  }
  // Recorded before any lane can see it: the extent is LOADING and charged
  // until the load's last stage settles it.
  Load& load = loads_[extent];
  load = Load{};
  load.receipt = std::move(receipt);
  load.ticket = *ticket;
  load.source = source;
  load.reuse = own || donor.has_value();
  if (load.reuse) {
    ++stats_.handed_off;
  }
  load.waiters.reserve(settings_.waiters);
  Join(load, record);
  if (source.landed && started_ >= 2 * slots_.size()) {
    // As many landed loads are in flight as the window allows: wait, in
    // order, without backing.
    load.stage = Stage::kQueued;
    queued_.push_back(extent);
    return {};
  }
  Proceed(extent);
  return {};
}

void Scheduler::Join(Load& load, TaskRecord& record) {
  load.waiters.push_back(record.id);
  ++record.waiting;
  if (Operation* operation = Find(load.operation)) {
    SetCritical(*operation, true);
  }
}

// The stages ------------------------------------------------------------------------

void Scheduler::Proceed(catalog::ExtentId extent) {
  const auto found = loads_.find(extent);
  if (found == loads_.end()) {
    return;
  }
  Load& load = found->second;
  if (load.stage == Stage::kQueued) {
    // Starting: count it among the landed loads in flight, then map its
    // backing or go straight on. Its trace span (D-147) starts here: what
    // waits for the window is not in flight yet.
    load.traced_ns = base::trace::Enabled() ? base::trace::Now() : 0;
    if (load.source.landed) {
      load.started = true;
      ++started_;
    }
    if (load.source.backing) {
      load.stage = Stage::kMapping;
      if (!OpenStage(extent, load)) {
        blocked_.push_back(extent);
      }
      return;
    }
    load.stage = Stage::kMapping;  // nothing to map: as if mapped
    OnStage(extent, Outcome::kSucceeded, 0);
    return;
  }
  base::Check(load.stage == Stage::kSlot, "proceeding from a stage that waits for a completion");
  // A slot, in order: the first free one, else wait for one.
  const auto slot = std::ranges::find(slots_, SlotState::kFree);
  if (slot == slots_.end()) {
    slot_waiters_.push_back(extent);
    return;
  }
  const auto index = static_cast<std::size_t>(slot - slots_.begin());
  *slot = SlotState::kBusy;
  load.slot = index;
  load.stage = Stage::kReading;
  if (!OpenStage(extent, load)) {
    blocked_.push_back(extent);
  }
}

bool Scheduler::OpenStage(catalog::ExtentId extent, Load& load) {
  if (board_.available() == 0) {
    if (NoMailboxEver()) {
      // No identity will ever come: the stage can neither run nor be
      // proven not to be needed. What the load holds stays charged.
      QuarantineLoad(extent, Fault::kExhausted);
      return true;
    }
    return false;
  }
  Operation& operation = Open(Kind::kLoad);
  operation.extent = extent;
  load.operation = operation.id;
  const PageSource& source = load.source;
  switch (load.stage) {
    case Stage::kMapping:
    case Stage::kUnmapping:
    case Stage::kReleasing: {
      base::Check(source.backing.has_value(), "mapping backing a source does not manage");
      const BackingPlace place = source.backing.value_or(BackingPlace{});
      BackingWork::Kind kind = BackingWork::Kind::kUnmap;
      if (load.stage == Stage::kMapping) {
        kind = BackingWork::Kind::kMap;
      } else if (load.stage == Stage::kReleasing) {
        kind = BackingWork::Kind::kRelease;
      }
      operation.route = BackingRoute();
      operation.device = DeviceCommand{
          .operation = operation.id,
          .work = BackingWork{.kind = kind,
                              .reservation = place.reservation,
                              .offset = place.offset,
                              .size = place.size,
                              .allocation_class = place.allocation_class,
                              .retain = false,
                              .reuse = load.stage == Stage::kMapping && load.reuse,
                              .discardable = load.stage == Stage::kMapping && load.source.fresh}};
      break;
    }
    case Stage::kReading: {
      base::Check(!source.landed || load.slot.has_value(), "a landed read without a slot");
      providers::ReadSpec spec = source.read;
      if (source.file.valid()) {
        // The file's descriptor as the read starts, counted there until
        // this operation concludes (files.h); -1 while the file is closed
        // (its model not active), which the provider refuses: the read
        // moves nothing and the load fails.
        spec.fd = files_.BeginRead(source.file);
        if (spec.fd >= 0) {
          operation.file = source.file;
        } else {
          ++stats_.closed_file_reads;
        }
      }
      if (source.landed) {
        // The slot is host VMM the CPU maps (LandingZone).
        const std::uint64_t slot = settings_.landing.slots.at(load.slot.value_or(0));
        spec.memory = reinterpret_cast<std::byte*>(slot);  // NOLINT(performance-no-int-to-ptr)
      }
      // Initial reads are published in the order loads get slots: a
      // closure's extent order, which is file order when the extents were
      // registered in file order, as an artifact's chunks are. With
      // coalescing on (off by default), the storage lane's reader joins
      // those waiting behind a full provider that continue one another in
      // the file into one vectored request, a segment per slot (D-056,
      // BP-P1); each still completes as this operation alone, only once
      // its whole span has, so the slot is untouched after it.
      operation.route = Route::kStorage;
      operation.read = ReadCommand{.operation = operation.id, .spec = spec};
      if (settings_.observer != nullptr) {
        settings_.observer->Staged(extent, PageInEvent::kReading);
      }
      break;
    }
    case Stage::kCopying: {
      DeviceWork work;
      work.stream = settings_.landing.stream;
      if (Zeroes(source)) {
        work.copies.at(0) = DeviceCopy{.destination = source.destination,
                                       .source = 0,
                                       .size = Bytes(source.read.length),
                                       .zero = true};
        work.count = 1;
        operation.route = CopyRoute();
        AttachGroupEvent(extent, work);
        operation.device = DeviceCommand{.operation = operation.id, .work = work};
        break;
      }
      base::Check(load.slot.has_value(), "a copy without a slot");
      const std::uint64_t slot = settings_.landing.slots.at(load.slot.value_or(0));
      if (source.piece_count == 0) {
        work.copies.at(0) = DeviceCopy{
            .destination = source.destination, .source = slot, .size = Bytes(source.read.length)};
        work.count = 1;
      } else {
        for (std::size_t i = 0; i < source.piece_count; ++i) {
          const LandedPiece& piece = source.pieces.at(i);
          work.copies.at(i) = DeviceCopy{.destination = piece.destination,
                                         .source = piece.zero ? 0 : slot + piece.slot_offset,
                                         .size = piece.length,
                                         .zero = piece.zero,
                                         .width = piece.width,
                                         .src_pitch = piece.src_pitch,
                                         .dst_pitch = piece.dst_pitch,
                                         .height = piece.height};
        }
        work.count = source.piece_count;
      }
      operation.route = CopyRoute();
      if (!source.additional || load.next_read == source.additional->size())
        AttachGroupEvent(extent, work);
      operation.device = DeviceCommand{.operation = operation.id, .work = work};
      break;
    }
    case Stage::kQueued:
    case Stage::kSlot:
      base::Check(false, "opening an operation for a stage that has none");
      break;
  }
  SetCritical(operation, !load.cancelling && !load.waiters.empty());
  Publish(operation);  // last: a rollback runs the load's next step at once
  return true;
}

void Scheduler::OnStage(catalog::ExtentId extent, Outcome outcome, std::uint64_t bytes) {
  const auto found = loads_.find(extent);
  base::Check(found != loads_.end(), "a page-in stage lost its load");
  Load& load = found->second;
  load.operation = OperationId{};
  bool succeeded = outcome == Outcome::kSucceeded;
  switch (load.stage) {
    case Stage::kMapping:
      // Known outcomes only: a mapping that failed changed nothing (kept
      // backing it took is kept still, and released as the load unwinds).
      if (!succeeded) {
        Unwind(extent, load);
        return;
      }
      load.mapped = load.source.backing.has_value();
      load.reuse = false;  // the kept backing is mapped at the place now
      if (load.mapped && settings_.observer != nullptr) {
        settings_.observer->Staged(extent, PageInEvent::kMapped);
      }
      if (load.cancelling) {
        Unwind(extent, load);
        return;
      }
      if (load.source.fresh) {
        EndLoad(extent, true);  // scratch: mapped is loaded
        return;
      }
      if (Zeroes(load.source)) {
        load.stage = Stage::kCopying;  // zeroed where it is: no read, no slot
        if (!OpenStage(extent, load)) {
          blocked_.push_back(extent);
        }
        return;
      }
      if (load.source.landed) {
        load.stage = Stage::kSlot;
        Proceed(extent);
        return;
      }
      load.stage = Stage::kReading;
      if (!OpenStage(extent, load)) {
        blocked_.push_back(extent);
      }
      return;
    case Stage::kReading: {
      // Published only if the read moved the whole range.
      const bool whole = succeeded && bytes == load.source.read.length;
      if (!load.source.landed) {
        // A direct read that completed publishes even if every waiter
        // left meanwhile: its contents are whole.
        if (whole) {
          EndLoad(extent, true);
        } else {
          load.failed = true;
          Unwind(extent, load);
        }
        return;
      }
      if (whole && !load.cancelling) {
        load.stage = Stage::kCopying;
        if (!OpenStage(extent, load)) {
          blocked_.push_back(extent);
        }
        return;
      }
      // The read touches the slot no more, and no copy will read it.
      base::Check(load.slot.has_value(), "a landed load past its read without a slot");
      const std::size_t slot = load.slot.value_or(0);
      load.slot.reset();
      load.failed = true;
      FreeSlot(slot);
      Unwind(extent, loads_.at(extent));
      return;
    }
    case Stage::kCopying: {
      if (succeeded && load.source.additional && load.next_read < load.source.additional->size()) {
        if (!load.cancelling) {
          const auto& next = load.source.additional->at(load.next_read++);
          load.source.read = next.read;
          load.source.file = next.file;
          load.source.pieces = next.pieces;
          load.source.piece_count = next.piece_count;
          load.stage = Stage::kReading;
          if (!OpenStage(extent, load)) blocked_.push_back(extent);
          return;
        }
        succeeded = false;
      }
      // The copy's fence has completed (or it never started): the slot is
      // free, and the extent holds the whole range only if it succeeded. A
      // zeroing load never had one.
      base::Check(load.slot.has_value() || Zeroes(load.source),
                  "a landed load past its read without a slot");
      if (load.slot) {
        const std::size_t slot = *load.slot;
        load.slot.reset();
        FreeSlot(slot);
      }
      if (succeeded) {
        EndLoad(extent, true);
        return;
      }
      Load& again = loads_.at(extent);
      again.failed = true;
      FailGroupEvent(extent);
      Unwind(extent, again);
      return;
    }
    case Stage::kUnmapping:
      if (succeeded) {
        load.mapped = false;
        EndLoad(extent, false);
        return;
      }
      // Refused with nothing changed: the backing is still mapped, and the
      // catalog must not call it released. Keep it charged.
      QuarantineLoad(extent, Fault::kBacking);
      return;
    case Stage::kReleasing:
      if (succeeded) {
        load.reuse = false;
        ++stats_.released_unused;
        if (load.receipt) load.receipt->Released();
        EndLoad(extent, false);
        return;
      }
      // The kept backing was not released: it stays charged to this extent.
      QuarantineLoad(extent, Fault::kBacking);
      return;
    case Stage::kQueued:
    case Stage::kSlot:
      base::Check(false, "a completion for a stage that waits for none");
      return;
  }
}

void Scheduler::Unwind(catalog::ExtentId extent, Load& load) {
  load.failed = true;
  FailGroupEvent(extent);
  if (!load.mapped && !load.reuse) {
    EndLoad(extent, false);
    return;
  }
  // Mapped backing is unmapped (and released); kept backing the load took
  // but never mapped is released: either way the extent stays LOADING, and
  // charged, until the VMM lane has done it.
  load.stage = load.mapped ? Stage::kUnmapping : Stage::kReleasing;
  if (!OpenStage(extent, load)) {
    blocked_.push_back(extent);
  }
}

void Scheduler::EndLoad(catalog::ExtentId extent, bool loaded) {
  const auto found = loads_.find(extent);
  base::Check(found != loads_.end(), "ending a page-in that is not in flight");
  Load load = std::move(found->second);
  loads_.erase(found);
  base::Check(!load.slot && (loaded || !load.mapped) && !load.reuse,
              "a page-in ended holding a slot or kept backing, or failed with backing mapped");
  base::Check(loaded ? catalog_.CompleteLoad(load.ticket).has_value()
                     : catalog_.FailLoad(load.ticket, true).has_value(),
              "settling a page-in's load");
  SettlePendingGroupEvents(extent, loaded);
  SettleLeaseWaiters(extent, load, loaded);
  SettleGroupWatches(extent, loaded, WorkError::kUnavailable);
  if (load.receipt)
    load.receipt->End(
        false, catalog_.OccupancyOf(catalog_.Describe(extent)->descriptor.domain).Total().value());
  if (settings_.observer != nullptr) {
    settings_.observer->Staged(extent, loaded ? PageInEvent::kResident : PageInEvent::kFailed);
  }
  if (load.traced_ns != 0 && base::trace::Enabled()) {
    base::trace::RecordSpan(
        base::trace::Track::kPageIn, loaded ? "page-in" : "page-in (failed)", {}, load.traced_ns,
        base::trace::Now(),
        {{.key = "extent", .value = extent.index()},
         {.key = "bytes", .value = catalog_.Describe(extent)->descriptor.size.value()}});
  }
  // A task that joined after every other waiter left was waiting for the
  // drain, not the contents: it is not told of a failure it did not cause.
  for (const TaskId waiter : load.waiters) {
    Wake(waiter, !loaded && !load.cancelling);
  }
  if (load.started) {
    --started_;
  }
  StartQueued();
}

void Scheduler::StartQueued() {
  // Room in the window: start the loads waiting for it, in order. A
  // withdrawn one starts nothing (its CancelPageIn, still to come in the
  // same Withdraw, ends it).
  while (started_ < 2 * slots_.size() && !queued_.empty()) {
    const catalog::ExtentId next = queued_.front();
    queued_.pop_front();
    const auto found = loads_.find(next);
    if (found != loads_.end() && !found->second.cancelling) {
      Proceed(next);
    }
  }
}

void Scheduler::QuarantineLoad(catalog::ExtentId extent, Fault fault) {
  Fail(fault);
  const auto found = loads_.find(extent);
  if (found == loads_.end()) {
    return;
  }
  Load load = std::move(found->second);
  loads_.erase(found);
  Remove(queued_, extent);
  Remove(slot_waiters_, extent);
  Remove(blocked_, extent);
  if (load.slot) {
    // A read or copy may still touch it: never reused.
    slots_.at(*load.slot) = SlotState::kQuarantined;
  }
  base::Check(catalog_.FailLoad(load.ticket, false).has_value(), "quarantining a page-in's load");
  SettlePendingGroupEvents(extent, false);
  SettleLeaseWaiters(extent, load, false);
  SettleGroupWatches(extent, false, WorkError::kUnavailable);
  if (load.receipt)
    load.receipt->End(
        true, catalog_.OccupancyOf(catalog_.Describe(extent)->descriptor.domain).Total().value());
  for (const TaskId waiter : load.waiters) {
    Wake(waiter, true);
  }
  if (load.started) {
    --started_;
  }
  StartQueued();
}

void Scheduler::CancelPageIn(catalog::ExtentId extent, Load& load) {
  load.cancelling = true;
  Operation* operation = Find(load.operation);
  if (operation != nullptr) {
    SetCritical(*operation, false);
  }
  switch (load.stage) {
    case Stage::kQueued:
      // Never started: nothing mapped, nothing read (kept backing it took
      // is released first).
      Remove(queued_, extent);
      Unwind(extent, load);
      return;
    case Stage::kSlot:
      Remove(slot_waiters_, extent);
      Unwind(extent, load);
      return;
    case Stage::kMapping:
    case Stage::kReading:
    case Stage::kCopying:
      if (operation == nullptr) {
        // Waiting for a mailbox: the stage never started.
        Remove(blocked_, extent);
        OnStage(extent, Outcome::kFailed, 0);
        return;
      }
      if (!operation->published) {
        RollBack(*operation);  // no lane has it: nothing to drain
        return;
      }
      if (load.stage == Stage::kReading) {
        // Best effort, from the cleanup reserve; the read drains either
        // way. Mapping and copying cannot be cancelled: they complete.
        const base::PushResult pushed = lanes_.storage->Submit(
            CancelRead{.operation = operation->id}, base::PushKind::kCleanup);
        if (pushed == base::PushResult::kFull) {
          cancels_.push_back(operation->id);
        }
      }
      return;
    case Stage::kUnmapping:
    case Stage::kReleasing:
      return;  // unwinding already
  }
}

void Scheduler::FreeSlot(std::size_t slot) {
  base::Check(slots_.at(slot) == SlotState::kBusy, "freeing a slot that is not in use");
  slots_.at(slot) = SlotState::kFree;
  while (!slot_waiters_.empty()) {
    const catalog::ExtentId next = slot_waiters_.front();
    slot_waiters_.pop_front();
    // A withdrawn load starts no read (its CancelPageIn unwinds it).
    const auto found = loads_.find(next);
    if (found != loads_.end() && !found->second.cancelling) {
      Proceed(next);  // takes this slot
      return;
    }
    // A write-back waits in the same order (an extent is never loading
    // and evicting at once).
    const auto eviction = evictions_.find(next);
    if (eviction != evictions_.end() && eviction->second.stage == EvictStage::kSlot) {
      ProceedEviction(next);  // takes this slot
      return;
    }
  }
}

bool Scheduler::RetryBlocked() {
  bool progress = false;
  for (std::size_t n = blocked_.size(); n > 0 && !blocked_.empty(); --n) {
    const catalog::ExtentId extent = blocked_.front();
    blocked_.pop_front();
    const auto found = loads_.find(extent);
    const auto eviction = evictions_.find(extent);
    bool opened = false;
    if (found != loads_.end()) {
      opened = OpenStage(extent, found->second);
    } else if (eviction != evictions_.end() && !eviction->second.operation.valid()) {
      opened = OpenEvictStage(extent, eviction->second);
    } else {
      continue;
    }
    if (!opened) {
      blocked_.push_front(extent);  // still no mailbox: the rest wait too
      break;
    }
    progress = true;
  }
  return progress;
}

// Evictions -------------------------------------------------------------------------

std::expected<Readiness, WorkError> Scheduler::Evict(TaskId task, catalog::ExtentId extent,
                                                     const EvictOptions& options) {
  TaskRecord* record = Record(task);
  const std::optional<TaskView> view = tasks_.Describe(task);
  if (record == nullptr || record->finished || !view || view->cancelled) {
    return std::unexpected(WorkError::kClosed);
  }
  const auto source = sources_.find(extent);
  const auto extent_view = catalog_.Describe(extent);
  if (!extent_view) {
    return std::unexpected(WorkError::kUnavailable);
  }
  // Live mutable contents at a write-back place are written back first;
  // invalidated ones need nothing preserved.
  const bool write_back = source != sources_.end() && source->second.write_back &&
                          extent_view->descriptor.recovery == catalog::Recovery::kPreserve &&
                          !extent_view->discarded;
  if (!write_back && (source == sources_.end() || !source->second.backing)) {
    // Unmanaged backing: the catalog alone records it.
    const auto ticket = catalog_.BeginEvict(extent);
    if (!ticket) {
      return std::unexpected(ErrorOf(ticket.error()));
    }
    base::Check(catalog_.CompleteEvict(*ticket).has_value(), "completing a fresh eviction");
    return Readiness::kReady;
  }
  const PageSource& place = source->second;
  // Unchanged since its place saved these contents (its owner's word and
  // the catalog's generation): written back without writing anything.
  const bool saved = write_back && options.unchanged && extent_view->saved_generation != 0 &&
                     extent_view->saved_generation == extent_view->content_generation;
  const bool writes = write_back && !saved;
  if (writes && (lanes_.storage == nullptr || (place.landed && !CanCopy()))) {
    return std::unexpected(WorkError::kInvalid);
  }
  if (place.backing && lanes_.device == nullptr && lanes_.backing == nullptr) {
    return std::unexpected(WorkError::kInvalid);
  }
  if (board_.available() == 0) {
    return std::unexpected(NoMailboxEver() ? WorkError::kUnavailable : WorkError::kBusy);
  }
  // Excludes new leases at once; the contents are read, and the backing
  // released, only on the lanes, after every consumer has retired (the
  // lease rule).
  const auto ticket = catalog_.BeginEvict(extent, write_back);
  if (!ticket) {
    return std::unexpected(ErrorOf(ticket.error()));
  }
  Eviction& eviction = evictions_[extent];
  eviction = Eviction{.ticket = *ticket,
                      .operation = {},
                      .receipt = options.receipt,
                      .evictor = task,
                      .waiters = {},
                      .stage = EvictStage::kUnmapping,
                      .slot = std::nullopt,
                      .write_back = write_back,
                      // Only managed backing is kept: unmanaged stays mapped anyway.
                      .handoff = options.handoff && place.backing.has_value(),
                      .release_open = false,
                      .traced_ns = 0};
  if (eviction.receipt) eviction.receipt->Begin();
  eviction.waiters.reserve(settings_.waiters);
  eviction.waiters.push_back(task);
  ++record->waiting;
  if (saved) {
    ++stats_.unchanged_writebacks;
    stats_.unchanged_writeback_bytes += place.read.length;
  }
  if (writes) {
    ++stats_.writebacks;
    stats_.writeback_bytes += place.read.length;
  }
  if (writes && place.landed) {
    eviction.stage = EvictStage::kSlot;
    ProceedEviction(extent);  // last: it may settle the eviction at once
    return Readiness::kWaiting;
  }
  eviction.stage = writes ? EvictStage::kWriting : EvictStage::kUnmapping;
  if (writes) eviction.traced_ns = base::trace::Enabled() ? base::trace::Now() : 0;
  if (!OpenEvictStage(extent, eviction)) {
    blocked_.push_back(extent);
  }
  return Readiness::kWaiting;
}

void Scheduler::ProceedEviction(catalog::ExtentId extent) {
  const auto found = evictions_.find(extent);
  if (found == evictions_.end()) {
    return;
  }
  Eviction& eviction = found->second;
  base::Check(eviction.stage == EvictStage::kSlot, "a write-back proceeding past its slot");
  const auto slot = std::ranges::find(slots_, SlotState::kFree);
  if (slot == slots_.end()) {
    slot_waiters_.push_back(extent);
    return;
  }
  *slot = SlotState::kBusy;
  eviction.slot = static_cast<std::size_t>(slot - slots_.begin());
  eviction.stage = EvictStage::kCopyOut;
  eviction.traced_ns = base::trace::Enabled() ? base::trace::Now() : 0;  // writing (D-147)
  if (!OpenEvictStage(extent, eviction)) {
    blocked_.push_back(extent);
  }
}

bool Scheduler::OpenEvictStage(catalog::ExtentId extent, Eviction& eviction) {
  if (board_.available() == 0) {
    if (!NoMailboxEver()) {
      return false;
    }
    if (eviction.stage == EvictStage::kReleasing) {
      // Kept backing that can never be released: it stays charged.
      QuarantineEvicting(extent, Fault::kExhausted);
      return true;
    }
    if (eviction.stage == EvictStage::kUnmapping && !eviction.write_back) {
      // Plain evictions open their unmap when they begin; this one never
      // started, so nothing changed.
      EndEviction(extent, false);
      return true;
    }
    // Nothing a lane will run touched the backing: the extent keeps its
    // contents, resident again. A write already made is merely unused.
    if (eviction.slot) {
      const std::size_t slot = *eviction.slot;
      eviction.slot.reset();
      FreeSlot(slot);
    }
    EndEviction(extent, false);
    return true;
  }
  const PageSource& place = sources_.at(extent);
  Operation& operation = Open(Kind::kEvict);
  operation.extent = extent;
  eviction.operation = operation.id;
  switch (eviction.stage) {
    case EvictStage::kCopyOut: {
      base::Check(eviction.slot.has_value(), "a write-back's copy without a slot");
      DeviceWork work;
      work.stream = settings_.landing.spill_stream.value_or(settings_.landing.stream);
      work.coalesce = true;
      work.copies.at(0) =
          DeviceCopy{.destination = settings_.landing.slots.at(eviction.slot.value_or(0)),
                     .source = place.destination,
                     .size = Bytes(place.read.length)};
      work.count = 1;
      operation.route = CopyRoute();
      operation.device = DeviceCommand{.operation = operation.id, .work = work};
      break;
    }
    case EvictStage::kWriting: {
      providers::ReadSpec spec = place.read;
      spec.kind = providers::IoKind::kWrite;
      if (place.landed) {
        base::Check(eviction.slot.has_value(), "a landed write-back without a slot");
        const std::uint64_t slot = settings_.landing.slots.at(eviction.slot.value_or(0));
        spec.memory = reinterpret_cast<std::byte*>(slot);  // NOLINT(performance-no-int-to-ptr)
      }
      operation.route = Route::kStorage;
      operation.read = ReadCommand{.operation = operation.id, .spec = spec};
      break;
    }
    case EvictStage::kUnmapping:
    case EvictStage::kReleasing: {
      base::Check(place.backing.has_value(), "unmapping backing a source does not manage");
      const BackingPlace backing = place.backing.value_or(BackingPlace{});
      operation.route = BackingRoute();
      operation.device = DeviceCommand{
          .operation = operation.id,
          .work = BackingWork{
              .kind = eviction.stage == EvictStage::kUnmapping ? BackingWork::Kind::kUnmap
                                                               : BackingWork::Kind::kRelease,
              .reservation = backing.reservation,
              .offset = backing.offset,
              .size = backing.size,
              .allocation_class = backing.allocation_class,
              .retain = eviction.stage == EvictStage::kUnmapping && eviction.handoff,
              .lazy = eviction.stage == EvictStage::kUnmapping && eviction.handoff &&
                      settings_.lazy_handoff,
              .reuse = false}};
      break;
    }
    case EvictStage::kSlot:
    case EvictStage::kParked:
      base::Check(false, "opening an operation for an eviction that waits for none");
      break;
  }
  SetCritical(operation, true);
  Publish(operation);  // last: a rollback settles the stage at once
  return true;
}

void Scheduler::OnEvicted(catalog::ExtentId extent, Outcome outcome, std::uint64_t bytes) {
  const auto found = evictions_.find(extent);
  base::Check(found != evictions_.end(), "an eviction stage lost its eviction");
  Eviction& eviction = found->second;
  eviction.operation = OperationId{};
  const bool succeeded = outcome == Outcome::kSucceeded;
  const PageSource& place = sources_.at(extent);
  switch (eviction.stage) {
    case EvictStage::kCopyOut:
      if (succeeded) {
        eviction.stage = EvictStage::kWriting;
        if (!OpenEvictStage(extent, eviction)) {
          blocked_.push_back(extent);
        }
        return;
      }
      // The copy's fence completed (or it never started): the slot is
      // untouched from here on, and the extent's contents were only read.
      [[fallthrough]];
    case EvictStage::kWriting: {
      // The write has completed: the slot (or the extent's memory) is
      // touched no more. The contents are preserved only if it moved
      // the whole range.
      const bool whole =
          eviction.stage == EvictStage::kWriting && succeeded && bytes == place.read.length;
      if (eviction.slot) {
        const std::size_t slot = *eviction.slot;
        eviction.slot.reset();
        FreeSlot(slot);  // may hand the slot on; this eviction stays
      }
      Eviction& again = evictions_.at(extent);
      if (!whole) {
        EndEviction(extent, false);  // abandoned: resident again, contents intact
        return;
      }
      if (!place.backing) {
        EndEviction(extent, true);  // unmanaged backing: the catalog alone records it
        return;
      }
      again.stage = EvictStage::kUnmapping;
      if (!OpenEvictStage(extent, again)) {
        blocked_.push_back(extent);
      }
      return;
    }
    case EvictStage::kUnmapping:
      // Released: the backing generation advances. Refused with nothing
      // changed: the eviction is abandoned and the extent is resident
      // again. Kept for a handoff: parked.
      if (succeeded && evictions_.at(extent).handoff) {
        Park(extent);
        return;
      }
      EndEviction(extent, succeeded);
      return;
    case EvictStage::kReleasing:
      // The kept backing no load took is released: the eviction completes.
      // Refused: it is still kept, and stays charged.
      if (succeeded) {
        ++stats_.released_unused;
        if (eviction.receipt) eviction.receipt->Released();
        EndEviction(extent, true);
        return;
      }
      QuarantineEvicting(extent, Fault::kBacking);
      return;
    case EvictStage::kSlot:
    case EvictStage::kParked:
      base::Check(false, "a completion for an eviction that waits for none");
      return;
  }
}

void Scheduler::Park(catalog::ExtentId extent) {
  Eviction& eviction = evictions_.at(extent);
  eviction.stage = EvictStage::kParked;
  ++parked_count_;
  ++stats_.parked;
  const BackingPlace place = sources_.at(extent).backing.value_or(BackingPlace{});
  parked_[BackingKey{place.allocation_class, place.size.value()}].push_back(extent);
  // Done, as far as its waiters go: the evictor, and tasks that would
  // materialize the extent (they take its kept backing back when they do).
  const std::vector<TaskId> waiters = std::move(eviction.waiters);
  eviction.waiters.clear();
  for (const TaskId waiter : waiters) {
    Wake(waiter, false);
  }
  // An evictor that finished while the unmap ran will not release it.
  const TaskRecord* evictor = Record(eviction.evictor);
  if (evictor == nullptr || evictor->finished) {
    ReleaseParked(eviction.evictor);
  }
}

void Scheduler::ReleaseParked(std::optional<TaskId> task) {
  std::vector<catalog::ExtentId> release;
  for (const auto& [extent, eviction] : evictions_) {
    if (eviction.stage == EvictStage::kParked && (!task || eviction.evictor == *task)) {
      release.push_back(extent);
    }
  }
  for (const catalog::ExtentId extent : release) {
    Eviction& eviction = evictions_.at(extent);
    eviction.stage = EvictStage::kReleasing;
    --parked_count_;
    release_queue_.push_back(extent);
  }
  PumpReleases();
}

void Scheduler::PumpReleases() {
  if (pumping_releases_) {
    return;  // the loop below opens the next one
  }
  pumping_releases_ = true;
  while (releases_open_ < kReleaseWindow && !release_queue_.empty()) {
    const catalog::ExtentId extent = release_queue_.front();
    release_queue_.pop_front();
    const auto found = evictions_.find(extent);
    if (found == evictions_.end() || found->second.stage != EvictStage::kReleasing ||
        found->second.release_open) {
      continue;
    }
    found->second.release_open = true;
    ++releases_open_;
    if (!OpenEvictStage(extent, found->second)) {
      blocked_.push_back(extent);
    }
  }
  pumping_releases_ = false;
}

std::optional<catalog::ExtentId> Scheduler::Donor(const BackingPlace& place,
                                                  catalog::DomainId domain) {
  const auto found = parked_.find(BackingKey{place.allocation_class, place.size.value()});
  if (found == parked_.end()) {
    return std::nullopt;
  }
  std::deque<catalog::ExtentId>& queue = found->second;
  for (auto it = queue.begin(); it != queue.end();) {
    const catalog::ExtentId extent = *it;
    const auto eviction = evictions_.find(extent);
    const auto source = sources_.find(extent);
    const auto view = catalog_.Describe(extent);
    // Still parked, with backing of this class and size, charged exactly
    // that (a stale entry of an extent parked again elsewhere is dropped).
    if (eviction == evictions_.end() || eviction->second.stage != EvictStage::kParked ||
        source == sources_.end() || !source->second.backing ||
        source->second.backing->allocation_class != place.allocation_class ||
        source->second.backing->size != place.size || !view ||
        view->descriptor.size != place.size) {
      it = queue.erase(it);  // no longer parked here: its entry is stale
      continue;
    }
    // Only within the load's domain: moving a charge between domains would
    // let the load's exceed B.
    if (view->descriptor.domain == domain) {
      return extent;
    }
    ++it;
  }
  if (queue.empty()) {
    parked_.erase(found);
  }
  return std::nullopt;
}

void Scheduler::EndParked(catalog::ExtentId extent) {
  Eviction& eviction = evictions_.at(extent);
  base::Check(eviction.stage == EvictStage::kParked && eviction.waiters.empty(),
              "handing off backing an eviction does not keep");
  --parked_count_;
  if (eviction.receipt) eviction.receipt->Handoff();
  EndEviction(extent, true);  // its entry in parked_ goes stale
}

void Scheduler::EndEviction(catalog::ExtentId extent, bool evicted) {
  const auto found = evictions_.find(extent);
  base::Check(found != evictions_.end(), "ending an eviction that is not in flight");
  Eviction eviction = std::move(found->second);
  evictions_.erase(found);
  base::Check(!eviction.slot, "an eviction ended holding a slot");
  base::Check(evicted ? catalog_.CompleteEvict(eviction.ticket).has_value()
                      : catalog_.CancelEvict(eviction.ticket).has_value(),
              "settling an eviction");
  if (eviction.receipt)
    eviction.receipt->End(
        false, catalog_.OccupancyOf(catalog_.Describe(extent)->descriptor.domain).Total().value());
  if (eviction.traced_ns != 0 && base::trace::Enabled()) {
    base::trace::RecordSpan(
        base::trace::Track::kPageOut, evicted ? "page-out" : "page-out (refused)", {},
        eviction.traced_ns, base::trace::Now(),
        {{.key = "extent", .value = extent.index()},
         {.key = "bytes", .value = catalog_.Describe(extent)->descriptor.size.value()},
         {.key = "handoff", .value = eviction.handoff ? 1U : 0U}});
  }
  // Only the evictor is told of a refusal: a task materializing the extent
  // finds it resident again.
  for (const TaskId waiter : eviction.waiters) {
    Wake(waiter, !evicted && waiter == eviction.evictor);
  }
  if (eviction.release_open) {
    --releases_open_;
    PumpReleases();  // the next release of parked backing
  }
}

void Scheduler::QuarantineEvicting(catalog::ExtentId extent, Fault fault) {
  Fail(fault);
  const auto found = evictions_.find(extent);
  if (found == evictions_.end()) {
    return;
  }
  Eviction eviction = std::move(found->second);
  evictions_.erase(found);
  Remove(slot_waiters_, extent);
  Remove(blocked_, extent);
  Remove(release_queue_, extent);
  if (eviction.slot) {
    // A copy or write may still touch it: never reused.
    slots_.at(*eviction.slot) = SlotState::kQuarantined;
  }
  base::Check(catalog_.QuarantineEviction(eviction.ticket).has_value(), "quarantining an eviction");
  if (eviction.receipt)
    eviction.receipt->End(
        true, catalog_.OccupancyOf(catalog_.Describe(extent)->descriptor.domain).Total().value());
  for (const TaskId waiter : eviction.waiters) {
    Wake(waiter, true);
  }
  if (eviction.release_open) {
    --releases_open_;
    PumpReleases();
  }
}

}  // namespace llmp::scheduler
