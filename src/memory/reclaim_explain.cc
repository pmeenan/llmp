// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "memory/reclaim_explain.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

namespace llmp::memory {
namespace {

// Adds `c` (at priority `h`) to the row of its kind and owner, or a new
// one while `rows` has room; false when it fits no row.
bool AddToRow(std::vector<ExplainedRow>& rows, std::size_t most, const ReclaimCandidate& c,
              double h) {
  auto row = std::ranges::find_if(
      rows, [&](const ExplainedRow& r) { return r.kind == c.kind && r.owner == c.owner; });
  if (row == rows.end()) {
    if (rows.size() >= most) return false;
    rows.push_back({.kind = c.kind, .owner = c.owner, .priority = h});
    row = std::prev(rows.end());
  }
  ++row->count;
  row->bytes = c.bytes > UINT64_MAX - row->bytes ? UINT64_MAX : row->bytes + c.bytes;
  row->priority = std::min(row->priority, h);
  row->reuse = std::max(row->reuse, c.stale ? 0.0 : ReuseChance(c));
  row->restore_seconds += std::max(c.restore_seconds, 0.0);
  row->stale = row->stale || c.stale;
  row->running = row->running || c.running;
  return true;
}

}  // namespace

void ExplainSelection(std::span<const ReclaimCandidate> candidates, const ReclaimPlan& plan,
                      std::uint64_t needed, double below, ReclaimExplanation& out) {
  const std::array<double, kReclaimKinds> cost = KindCosts(candidates);
  if (out.rounds == 0) {
    out.needed = needed;
    out.inflation = ReclaimInflation();
    out.below = below;
    out.cost = cost;
  }
  ++out.rounds;
  out.sufficient = plan.sufficient;
  out.candidates = candidates.size();
  out.selected_bytes =
      plan.bytes > UINT64_MAX - out.selected_bytes ? UINT64_MAX : out.selected_bytes + plan.bytes;
  std::vector<bool> chosen(candidates.size(), false);
  for (std::size_t v = 0; v < plan.victims.size(); ++v) {
    const std::size_t i = plan.victims[v];
    if (i >= candidates.size()) continue;
    chosen[i] = true;
    const double h =
        v < plan.priorities.size() ? plan.priorities[v] : ReclaimPriority(candidates[i], cost);
    if (!AddToRow(out.victims, kExplainedVictimRows, candidates[i], h)) ++out.victims_past_rows;
  }
  // What would have gone next: the order's first candidates it passed over.
  out.kept.clear();
  for (const std::size_t i : ReclaimOrder(candidates)) {
    if (chosen[i]) continue;
    if (!AddToRow(out.kept, kExplainedKeptRows, candidates[i],
                  ReclaimPriority(candidates[i], cost))) {
      break;
    }
  }
}

bool ReclaimLog::Push(ReclaimRecord record) {
  if (record.explanation.victims.empty() && record.explanation.victims_past_rows == 0) {
    return false;
  }
  record.sequence = next_++;
  if (record.why.size() > kReclaimWhyBytes) record.why.resize(kReclaimWhyBytes);
  if (capacity_ == 0) {
    ++dropped_;
    return true;
  }
  while (records_.size() >= capacity_) {
    records_.pop_front();
    ++dropped_;
  }
  records_.push_back(std::move(record));
  return true;
}

}  // namespace llmp::memory
