// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "memory/spill_budget.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>

namespace llmp::memory {
namespace {
constexpr double kSecondsADay = 86400.0;
}  // namespace

SpillBudgetSettings SpillBudgetFor(std::uint64_t filesystem_bytes, std::uint64_t spill_bytes,
                                   std::optional<std::uint64_t> gib_per_day) {
  const double per_day = gib_per_day.has_value()
                             ? static_cast<double>(*gib_per_day) * static_cast<double>(1ULL << 30U)
                             : kSpillWriteShareADay * static_cast<double>(filesystem_bytes);
  return {.burst_bytes = spill_bytes, .refill_bytes_per_second = per_day / kSecondsADay};
}

std::uint64_t EffectiveSpillBytes(std::uint64_t budget_bytes, std::uint64_t free_bytes) {
  return std::min(budget_bytes, free_bytes > kSpillFilesystemReserveBytes
                                    ? free_bytes - kSpillFilesystemReserveBytes
                                    : 0);
}

SpillWriteBudget::SpillWriteBudget(SpillBudgetSettings settings, Clock::time_point now)
    : settings_(settings), at_(now) {
  if (!(settings_.refill_bytes_per_second > 0.0) ||
      !std::isfinite(settings_.refill_bytes_per_second)) {
    settings_.refill_bytes_per_second = 0.0;
  }
  tokens_ = enabled() ? static_cast<double>(settings_.burst_bytes) : 0.0;
}

bool SpillWriteBudget::enabled() const {
  return settings_.burst_bytes != 0 && settings_.refill_bytes_per_second > 0.0;
}

void SpillWriteBudget::Refill(Clock::time_point now) {
  if (now <= at_) {
    return;  // time never runs back: a caller's older stamp adds nothing
  }
  const double seconds = std::chrono::duration<double>(now - at_).count();
  at_ = now;
  if (!enabled()) {
    return;
  }
  tokens_ = std::min(static_cast<double>(settings_.burst_bytes),
                     tokens_ + (seconds * settings_.refill_bytes_per_second));
}

void SpillWriteBudget::Restore(SpillBudgetLevel saved, Clock::time_point now,
                               std::int64_t now_unix_ms) {
  at_ = now;
  if (!enabled()) {
    tokens_ = 0.0;
    return;
  }
  if (saved.unix_ms < 0) {
    tokens_ = 0.0;  // no wall time a record is written at: torn
    return;
  }
  // A clock stepped back counts as no time. In double: no stamps overflow.
  const double seconds = std::max(
      0.0, (static_cast<double>(now_unix_ms) - static_cast<double>(saved.unix_ms)) / 1000.0);
  tokens_ =
      std::min(static_cast<double>(settings_.burst_bytes),
               static_cast<double>(saved.bytes) + (seconds * settings_.refill_bytes_per_second));
}

SpillBudgetLevel SpillWriteBudget::Level(Clock::time_point now, std::int64_t now_unix_ms) {
  return {.bytes = Available(now), .unix_ms = now_unix_ms};
}

std::uint64_t SpillWriteBudget::Available(Clock::time_point now) {
  Refill(now);
  return static_cast<std::uint64_t>(std::floor(tokens_));
}

double SpillWriteBudget::Fill(Clock::time_point now) {
  Refill(now);
  return enabled() ? tokens_ / static_cast<double>(settings_.burst_bytes) : 0.0;
}

bool SpillWriteBudget::WorthSpilling(double recompute_seconds, double spill_seconds,
                                     double restore_seconds, Clock::time_point now) {
  if (!enabled()) {
    return false;
  }
  const double margin = 1.0 / std::max(Fill(now), 1.0 / kMostSpillMargin);
  return recompute_seconds > margin * (spill_seconds + restore_seconds);
}

bool SpillWriteBudget::Covers(std::uint64_t bytes, Clock::time_point now) {
  if (bytes == 0) {
    return true;
  }
  Refill(now);
  return enabled() && static_cast<double>(bytes) <= tokens_;
}

bool SpillWriteBudget::TryCharge(std::uint64_t bytes, Clock::time_point now) {
  if (!Covers(bytes, now)) {
    ++refusals_;
    return false;
  }
  tokens_ -= static_cast<double>(bytes);
  return true;
}

void SpillWriteBudget::Refund(std::uint64_t bytes) {
  if (enabled()) {
    tokens_ =
        std::min(static_cast<double>(settings_.burst_bytes), tokens_ + static_cast<double>(bytes));
  }
}

}  // namespace llmp::memory
