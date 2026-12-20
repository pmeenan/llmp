// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Ordered load groups and per-group completion tracking for swaps (M6 P5c;
// D-008, D-048). Vendor-free resource core: describes a swap's incoming closure
// partitioned in first-use order (workspace, restored state, prelude tables/
// globals, layer groups in ascending order with each layer's routed experts,
// head) so SwapProgram materializes group by group instead of sorted by
// ExtentId, publishes one completion per group (catalog state + device-waitable
// GroupEvent), and can signal commit before the full closure is resident.

#ifndef LLMP_SCHEDULER_GROUP_LOAD_H_
#define LLMP_SCHEDULER_GROUP_LOAD_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/wake.h"
#include "catalog/catalog.h"
#include "scheduler/commands.h"

namespace llmp::scheduler {

enum class WorkError : std::uint8_t;

// One ordered group of extents inside a swap's incoming closure.
// `closure.extents` is sorted and unique by ExtentId.
struct LoadGroup {
  std::string name;
  catalog::Closure closure;
};

enum class GroupState : std::uint8_t {
  kPending,
  kLoading,
  kReady,
  kFailed,
};

struct GroupStatus {
  std::string name;
  GroupState state = GroupState::kPending;
  std::size_t total = 0;
  std::size_t resident = 0;
  std::optional<WorkError> error;
  catalog::ExtentId failed_extent;
  std::shared_ptr<GroupEvent> event;
};

// Shared progress record updated on the scheduler thread as each LoadGroup
// starts, becomes resident, or fails, and readable from the driver thread.
class GroupLoadProgress {
 public:
  using GroupReadyCallback = std::function<void(std::size_t group_index)>;

  GroupLoadProgress(std::span<const LoadGroup> groups, std::size_t commit_after_groups = 0,
                    GroupReadyCallback on_group_ready = {})
      : commit_after_(commit_after_groups == 0 ? groups.size() : commit_after_groups),
        on_group_ready_(std::move(on_group_ready)) {
    statuses_.reserve(groups.size());
    for (const LoadGroup& group : groups) {
      statuses_.push_back(GroupStatus{
          .name = group.name,
          .state = GroupState::kPending,
          .total = group.closure.extents.size(),
          .resident = 0,
          .error = std::nullopt,
          .failed_extent = {},
          .event = nullptr,
      });
    }
  }

  GroupLoadProgress(const GroupLoadProgress&) = delete;
  GroupLoadProgress& operator=(const GroupLoadProgress&) = delete;
  GroupLoadProgress(GroupLoadProgress&&) = delete;
  GroupLoadProgress& operator=(GroupLoadProgress&&) = delete;
  ~GroupLoadProgress() { RetireEvents(); }

  std::size_t group_count() const noexcept { return statuses_.size(); }
  std::size_t commit_after() const noexcept { return commit_after_; }
  std::size_t ready_count() const noexcept { return ready_count_.load(std::memory_order_acquire); }
  std::size_t failed_count() const noexcept {
    return failed_count_.load(std::memory_order_acquire);
  }
  bool committed() const noexcept { return committed_.load(std::memory_order_acquire); }
  bool done() const noexcept { return done_.load(std::memory_order_acquire); }
  bool failed() const noexcept { return failed_count() != 0; }
  base::WakeFlag& commit_wake() noexcept { return commit_wake_; }
  base::WakeFlag& group_wake() noexcept { return group_wake_; }

  void MarkLoading(std::size_t index) {
    std::scoped_lock lock(mutex_);
    if (index < statuses_.size() && statuses_[index].state == GroupState::kPending) {
      statuses_[index].state = GroupState::kLoading;
    }
  }

  void SetEvent(std::size_t index, std::shared_ptr<GroupEvent> event) {
    std::scoped_lock lock(mutex_);
    if (index < statuses_.size()) {
      statuses_[index].event = std::move(event);
      Settle(statuses_[index]);
    }
  }

  void UpdateResident(std::size_t index, std::size_t resident) {
    std::scoped_lock lock(mutex_);
    if (index < statuses_.size()) {
      statuses_[index].resident = resident;
    }
  }

  // Returns true if this call transitioned the group to kReady.
  bool MarkReady(std::size_t index, std::size_t resident) {
    GroupReadyCallback callback;
    {
      std::scoped_lock lock(mutex_);
      if (index >= statuses_.size() || statuses_[index].state == GroupState::kReady ||
          statuses_[index].state == GroupState::kFailed) {
        return false;
      }
      statuses_[index].state = GroupState::kReady;
      statuses_[index].resident = resident;
      Settle(statuses_[index]);
      callback = on_group_ready_;
    }
    ready_count_.fetch_add(1, std::memory_order_release);
    if (callback) callback(index);
    group_wake_.Signal();
    return true;
  }

  bool MarkFailed(std::size_t index, WorkError error, catalog::ExtentId extent = {}) {
    {
      std::scoped_lock lock(mutex_);
      if (index >= statuses_.size() || statuses_[index].state == GroupState::kFailed) {
        return false;
      }
      statuses_[index].state = GroupState::kFailed;
      statuses_[index].error = error;
      statuses_[index].failed_extent = extent;
      Settle(statuses_[index]);
    }
    failed_count_.fetch_add(1, std::memory_order_release);
    commit_wake_.Signal();
    group_wake_.Signal();
    return true;
  }

  void MarkCommitted(std::size_t groups_committed = 0) {
    bool signal = false;
    {
      std::scoped_lock lock(mutex_);
      if (!committed_.load(std::memory_order_relaxed)) {
        committed_at_ = std::chrono::steady_clock::now();
        groups_committed_ = groups_committed != 0 ? groups_committed : commit_after_;
        committed_.store(true, std::memory_order_release);
        signal = true;
      }
    }
    if (signal) {
      commit_wake_.Signal();
    }
  }

  // Exact timestamp and prefix count recorded when commit first fired (M6 P5c).
  std::pair<std::chrono::steady_clock::time_point, std::size_t> CommitRecord() const {
    std::scoped_lock lock(mutex_);
    return {committed_at_, groups_committed_};
  }

  void MarkAllDone() {
    done_.store(true, std::memory_order_release);
    commit_wake_.Signal();
    group_wake_.Signal();
  }

  GroupStatus StatusOf(std::size_t index) const {
    std::scoped_lock lock(mutex_);
    return statuses_.at(index);
  }

  std::vector<GroupStatus> Snapshot() const {
    std::scoped_lock lock(mutex_);
    return statuses_;
  }

  void RetireEvents() noexcept {
    std::scoped_lock lock(mutex_);
    for (GroupStatus& status : statuses_) {
      if (status.event) {
        status.event->Retire();
      }
    }
  }

 private:
  // A group's event follows its state: every extent resident proves it
  // loaded even where no copy fence covers the whole group (fresh scratch,
  // direct reads, copies published before it was materialized); any failed
  // extent fails it, whichever copy carried its fence.
  static void Settle(GroupStatus& status) {
    if (!status.event) return;
    if (status.state == GroupState::kReady) status.event->complete.store(true);
    if (status.state == GroupState::kFailed) status.event->failed.store(true);
  }

  std::size_t commit_after_ = 0;
  GroupReadyCallback on_group_ready_;
  mutable std::mutex mutex_;
  std::vector<GroupStatus> statuses_;
  std::chrono::steady_clock::time_point committed_at_{};
  std::size_t groups_committed_ = 0;
  std::atomic<std::size_t> ready_count_{0};
  std::atomic<std::size_t> failed_count_{0};
  std::atomic<bool> committed_{false};
  std::atomic<bool> done_{false};
  base::WakeFlag commit_wake_;
  base::WakeFlag group_wake_;
};

// Partitions `closure` into ordered LoadGroups in first-use order:
//   1. `workspace` (extents in `closure`)
//   2. `state` (restored state extents in `closure`)
//   3. each `(name, extents)` in `layer_groups` (in caller order)
//   4. `"other"` for any remaining extent in `closure` not placed above
//
// Each extent appears in at most one group (first match wins) with the exact
// content generation recorded in `closure`. Empty groups are omitted.
inline std::vector<LoadGroup> BuildSwapGroups(
    const catalog::Closure& closure, std::span<const catalog::ExtentId> workspace,
    std::span<const catalog::ExtentId> state,
    std::span<const std::pair<std::string, std::vector<catalog::ExtentId>>> layer_groups) {
  std::set<catalog::ExtentId> placed;
  std::vector<LoadGroup> out;

  const auto lookup = [&closure](catalog::ExtentId extent) -> std::optional<std::uint64_t> {
    const auto it = std::ranges::lower_bound(closure.extents, extent, {},
                                             &std::pair<catalog::ExtentId, std::uint64_t>::first);
    if (it != closure.extents.end() && it->first == extent) {
      return it->second;
    }
    return std::nullopt;
  };

  const auto emit = [&](std::string name, std::span<const catalog::ExtentId> candidates) {
    catalog::Closure sub;
    for (const catalog::ExtentId extent : candidates) {
      if (placed.contains(extent)) continue;
      const auto gen = lookup(extent);
      if (!gen) continue;
      placed.insert(extent);
      sub.extents.emplace_back(extent, *gen);
    }
    if (sub.extents.empty()) return;
    std::ranges::sort(sub.extents);
    out.push_back(LoadGroup{.name = std::move(name), .closure = std::move(sub)});
  };

  emit("workspace", workspace);
  emit("state", state);
  for (const auto& [name, extents] : layer_groups) {
    emit(name, extents);
  }

  catalog::Closure other;
  for (const auto& [extent, gen] : closure.extents) {
    if (!placed.contains(extent)) {
      other.extents.emplace_back(extent, gen);
    }
  }
  if (!other.extents.empty()) {
    std::ranges::sort(other.extents);
    out.push_back(LoadGroup{.name = "other", .closure = std::move(other)});
  }
  return out;
}

}  // namespace llmp::scheduler

#endif  // LLMP_SCHEDULER_GROUP_LOAD_H_
