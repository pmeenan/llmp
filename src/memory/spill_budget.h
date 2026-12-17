// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The spill write budget (D-055 as amended 2026-12-17;
// docs/retention-policy.md#bounds-and-defaults): how many bytes the node
// may newly write to its spill directory, independent of any drive's rated
// endurance (owner, 2026-12-15: "writes minimized but available when
// needed"). Writes are minimized elsewhere: a spill happens only under
// memory pressure, and a block already on disk is never written again
// (runtime/spill_store.h charges only newly written bytes). This is the
// rest of the policy:
//
// - A token bucket: it holds at most the burst (S_spill, the spill
//   capacity the filesystem leaves: EffectiveSpillBytes), starts full on
//   the node's first start, and refills continuously at the refill rate,
//   by default 2% of the spill filesystem's capacity a day
//   (`[memory] spill_write_gib_per_day` overrides it; 0 disables spill
//   writes: every spill is refused, the state dropped instead). A write the
//   bucket cannot cover is refused whole (the `write budget` miss reason),
//   never split. Its level outlives the process (Level and Restore, kept
//   by runtime/spill_store.h before each charge): a restart refills it by
//   the wall time since, never more, so a restart loop is no way around it.
// - A value gate: a spill is worth its writes only if recomputing the
//   state costs more than writing and restoring it, by a margin that rises
//   as the bucket empties (1 / fill, so a full bucket asks only that the
//   spill pay for itself, a half-full one twice that, and so on). The costs
//   are the caller's measured seconds (the node's spill and restore rates
//   and the model's recompute rate, runtime/serving_memory.cc).
//
// A charge takes its tokens before any space is reserved or I/O started;
// a write known never to have started gives them back (Refund), one that
// may have run keeps them. Only bytes of writes retired whole count in
// written_bytes (Wrote; `llmp_spill_write_bytes_total`).
// Vendor-free and host-only; the driver thread owns it (no lock).

#ifndef LLMP_MEMORY_SPILL_BUDGET_H_
#define LLMP_MEMORY_SPILL_BUDGET_H_

#include <chrono>
#include <cstdint>
#include <optional>

namespace llmp::memory {

// The default refill: this share of the spill filesystem's capacity a day.
inline constexpr double kSpillWriteShareADay = 0.02;
// The value gate's largest margin: below 1/kMostSpillMargin of the burst
// left, a spill must save that many times its own cost.
inline constexpr double kMostSpillMargin = 1024.0;
// The spill filesystem's room held back from spill (and left to installs,
// D-054): S_spill = min(spill_budget_gib, max(0, free - this)).
inline constexpr std::uint64_t kSpillFilesystemReserveBytes = std::uint64_t{16} << 30U;

// S_spill for a spill budget of `budget_bytes` on a filesystem with
// `free_bytes` free (counting the spill state already there as free).
std::uint64_t EffectiveSpillBytes(std::uint64_t budget_bytes, std::uint64_t free_bytes);

// The bucket's level at a wall-clock time, as kept across a restart.
struct SpillBudgetLevel {
  std::uint64_t bytes = 0;
  std::int64_t unix_ms = 0;
};

struct SpillBudgetSettings {
  std::uint64_t burst_bytes = 0;         // the bucket's size (S_spill)
  double refill_bytes_per_second = 0.0;  // 0: spill writes disabled
};

// The settings for a spill filesystem of `filesystem_bytes` (its capacity,
// not its free space), a spill capacity of `spill_bytes` and the
// configuration's override in GiB a day, if set (0 disables).
SpillBudgetSettings SpillBudgetFor(std::uint64_t filesystem_bytes, std::uint64_t spill_bytes,
                                   std::optional<std::uint64_t> gib_per_day);

class SpillWriteBudget {
 public:
  using Clock = std::chrono::steady_clock;

  // Starts full at `now` (a node's first start: Restore otherwise).
  SpillWriteBudget(SpillBudgetSettings settings, Clock::time_point now);

  // The level an earlier process kept, refilled for the wall time since
  // (none when the clock was stepped back), at most the burst; a negative
  // stamp is a torn record: empty.
  void Restore(SpillBudgetLevel saved, Clock::time_point now, std::int64_t now_unix_ms);
  // The level at `now`, stamped with the wall clock's `now_unix_ms`.
  SpillBudgetLevel Level(Clock::time_point now, std::int64_t now_unix_ms);

  // Whether any spill write may ever be made (a refill rate and a burst).
  bool enabled() const;
  // Bytes the bucket holds at `now` (never before the last call's time).
  std::uint64_t Available(Clock::time_point now);
  // What the bucket holds of its burst at `now`, 0 to 1 (0 disabled).
  double Fill(Clock::time_point now);
  // The value gate (above), at `now`: false when disabled.
  bool WorthSpilling(double recompute_seconds, double spill_seconds, double restore_seconds,
                     Clock::time_point now);
  // Whether `bytes` could be charged at `now` (TryCharge without charging).
  bool Covers(std::uint64_t bytes, Clock::time_point now);
  // Charges `bytes` about to be newly written: all or nothing; false (and
  // nothing charged) when disabled or the bucket holds fewer. Zero bytes
  // always pass.
  bool TryCharge(std::uint64_t bytes, Clock::time_point now);
  // Gives back the charge of `bytes` whose write never started.
  void Refund(std::uint64_t bytes);
  // `bytes` charged earlier were written, the write retired whole.
  void Wrote(std::uint64_t bytes) { written_ += bytes; }

  // Bytes of writes retired whole since the start.
  std::uint64_t written_bytes() const { return written_; }
  // Charges refused for want of tokens (or disabled).
  std::uint64_t refusals() const { return refusals_; }
  const SpillBudgetSettings& settings() const { return settings_; }

 private:
  void Refill(Clock::time_point now);

  SpillBudgetSettings settings_;
  double tokens_ = 0.0;
  Clock::time_point at_;
  std::uint64_t written_ = 0;
  std::uint64_t refusals_ = 0;
};

}  // namespace llmp::memory

#endif  // LLMP_MEMORY_SPILL_BUDGET_H_
