// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Why the reclaim order chose what it chose (M6 D1; architecture.md
// "Observability and privacy", docs/runtime-serving.md#node-diagnostics).
// An explanation is built from a selection itself: the candidates the
// order was offered and SelectReclaim's plan for them (memory/reclaim.h),
// so it describes the decision actually made, never a parallel estimate.
// The runtime records one for each reclaim as it selects (RunReclaim's
// ReclaimSelected) in a bounded log, and its admission what-if builds one
// from a selection it does not take.
//
// Each row aggregates the victims (or the candidates kept) of one kind and
// one owner: their count and bytes, the lowest priority H among them (the
// order's rule: H = L + cost a GiB x chance of reuse, the lowest first),
// their highest chance of reuse and the seconds restoring them all would
// take. The rows kept are the cheapest candidates the selection passed
// over (by priority): what would have gone next, and why it did not (a
// higher H, or not needed). Owners are registration indices, kinds and
// numbers only: never request content (D-014).
//
// Bounded (D-102: memory, not time): a selection's victims take at most
// kExplainedVictimRows rows (the rest counted), its kept candidates
// kExplainedKeptRows, and the log holds the last kReclaimLogRecords
// reclaims, the oldest dropped and counted. Vendor-free and host-only; the
// driver thread owns a log (no lock).

#ifndef LLMP_MEMORY_RECLAIM_EXPLAIN_H_
#define LLMP_MEMORY_RECLAIM_EXPLAIN_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "memory/reclaim.h"

namespace llmp::memory {

inline constexpr std::size_t kExplainedVictimRows = 12;
inline constexpr std::size_t kExplainedKeptRows = 4;
inline constexpr std::size_t kReclaimLogRecords = 64;
// A record's occasion is the code's own text; longer ones are cut.
inline constexpr std::size_t kReclaimWhyBytes = 96;

struct ExplainedRow {
  ReclaimKind kind = ReclaimKind::kPlan;
  std::uint32_t owner = 0;     // the model's registration index
  std::uint64_t count = 0;     // candidates in the row
  std::uint64_t bytes = 0;     // what they count
  double priority = 0;         // the lowest priority H among them
  double reuse = 0;            // the highest chance of reuse among them
  double restore_seconds = 0;  // what restoring them all costs, measured
  bool stale = false;          // any is stale (nothing will reuse it)
  bool running = false;        // any belongs to the model about to run
};

struct ReclaimExplanation {
  // The first selection's: what it was asked to cover, the inflation L
  // then, its bound (infinite: none) and each kind's cost a GiB.
  std::uint64_t needed = 0;
  double inflation = 0;
  double below = std::numeric_limits<double>::infinity();
  std::array<double, kReclaimKinds> cost{};
  std::uint32_t rounds = 0;             // selections made (memory::RunReclaim's rounds)
  bool sufficient = false;              // the last selection covered what it was asked
  std::uint64_t selected_bytes = 0;     // what the selections counted
  std::uint64_t candidates = 0;         // offered to the last selection
  std::vector<ExplainedRow> victims;    // in selection order
  std::uint64_t victims_past_rows = 0;  // victims in no row (past the bound), counted
  std::vector<ExplainedRow> kept;       // the last selection's cheapest passed over
};

// Adds one selection (`plan`, SelectReclaim's for `candidates`, asked to
// cover `needed` below `below`) to `out`: its victims merged into `out`'s
// rows, its kept candidates replacing the last selection's.
void ExplainSelection(std::span<const ReclaimCandidate> candidates, const ReclaimPlan& plan,
                      std::uint64_t needed, double below, ReclaimExplanation& out);

// One reclaim, as the runtime took it.
struct ReclaimRecord {
  std::uint64_t sequence = 0;  // set by ReclaimLog::Push, from 1
  std::int64_t unix_ms = 0;
  std::string why;           // the occasion (the code's text)
  std::uint64_t needed = 0;  // what the reclaim was asked for
  std::uint64_t freed = 0;   // what it freed, all told
  std::uint64_t first = 0;   // of which the retention sweep and empty kept backing, first
  std::array<std::uint64_t, kReclaimKinds> freed_by{};  // what the order's victims freed, by kind
  ReclaimExplanation explanation{};
};

class ReclaimLog {
 public:
  explicit ReclaimLog(std::size_t capacity = kReclaimLogRecords) : capacity_(capacity) {}

  // Numbers it and keeps it; past the capacity the oldest goes (counted).
  // A record whose selections chose no victim is not kept (false): the ring
  // holds only decisions that took something.
  bool Push(ReclaimRecord record);
  // Oldest first.
  const std::deque<ReclaimRecord>& records() const { return records_; }
  std::uint64_t recorded() const { return next_ - 1; }
  std::uint64_t dropped() const { return dropped_; }
  std::size_t capacity() const { return capacity_; }

 private:
  std::size_t capacity_{};
  std::deque<ReclaimRecord> records_;
  std::uint64_t next_ = 1;
  std::uint64_t dropped_ = 0;
};

}  // namespace llmp::memory

#endif  // LLMP_MEMORY_RECLAIM_EXPLAIN_H_
