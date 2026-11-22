// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/fit_memo.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "runtime/intake_limits.h"

namespace llmp::runtime {

FitMemo::~FitMemo() {
  const std::scoped_lock lock(mutex_);
  entries_.clear();
  SettleLocked();
}

std::optional<FitMemo::Fit> FitMemo::Recall(const Key& key, Clock::duration retention,
                                            Clock::time_point now) {
  const std::scoped_lock lock(mutex_);
  const auto it = entries_.find(key);
  if (it == entries_.end()) return std::nullopt;
  if (now - it->second.used > retention) {
    entries_.erase(it);
    SettleLocked();
    return std::nullopt;
  }
  it->second.used = now;
  return it->second.fit;
}

void FitMemo::Remember(const Key& key, Fit fit, Clock::duration retention,
                       const std::shared_ptr<RequestMemory>& pool, Clock::time_point now) {
  const std::scoped_lock lock(mutex_);
  if (!pool_ && pool) pool_ = pool;
  entries_.insert_or_assign(key, Entry{.fit = fit, .used = now});
  // Entries past the retention swept whenever the memo has doubled since
  // the last sweep (amortized constant an entry).
  if (entries_.size() >= 2 * std::max<std::size_t>(swept_, 64)) {
    std::erase_if(entries_, [&](const auto& entry) { return now - entry.second.used > retention; });
    // The bucket array shrunk to the entries left, so each entry's charge
    // (one bucket slot among its bytes) stays an upper estimate (N6).
    entries_.rehash(0);
    swept_ = entries_.size();
  }
  SettleLocked();
}

std::size_t FitMemo::size() const {
  const std::scoped_lock lock(mutex_);
  return entries_.size();
}

std::uint64_t FitMemo::charged() const {
  const std::scoped_lock lock(mutex_);
  return charged_;
}

void FitMemo::SettleLocked() {
  if (!pool_) return;
  const std::uint64_t target = std::uint64_t{entries_.size()} * kEntryBytes;
  if (target > charged_) {
    // Already built: charged whatever the grant (the driver grows it).
    pool_->Force(target - charged_);
  } else if (target < charged_) {
    pool_->Release(charged_ - target);
  }
  charged_ = target;
}

}  // namespace llmp::runtime
