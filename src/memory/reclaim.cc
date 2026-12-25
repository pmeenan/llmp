// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "memory/reclaim.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "base/check.h"

namespace llmp::memory {
namespace {

std::atomic<double> inflation{0.0};
std::atomic<std::uint64_t> reclaims{0};

using SharedGroupKey = std::pair<std::uint32_t, std::uint64_t>;

std::map<SharedGroupKey, std::uint32_t> CountSharedPlanGroups(
    std::span<const ReclaimCandidate> candidates) {
  std::map<SharedGroupKey, std::uint32_t> counts;
  for (const ReclaimCandidate& c : candidates) {
    if (c.kind == ReclaimKind::kPlan && !c.held && c.shared_group != 0 && c.shared_bytes != 0 &&
        c.shared_members != 0) {
      ++counts[{c.owner, c.shared_group}];
    }
  }
  return counts;
}

bool SharedGroupEligible(const ReclaimCandidate& c,
                         const std::map<SharedGroupKey, std::uint32_t>& group_counts) {
  if (c.kind != ReclaimKind::kPlan || c.shared_group == 0 || c.shared_bytes == 0 ||
      c.shared_members == 0) {
    return false;
  }
  const auto it = group_counts.find({c.owner, c.shared_group});
  return it != group_counts.end() && it->second == c.shared_members;
}

bool IsBlockKind(ReclaimKind kind) {
  return kind == ReclaimKind::kIdleState || kind == ReclaimKind::kRetainedEntry;
}

std::map<std::uint64_t, std::uint32_t> CountSharedBlockGroups(
    std::span<const ReclaimCandidate> candidates) {
  std::map<std::uint64_t, std::uint32_t> counts;
  for (const ReclaimCandidate& c : candidates) {
    if (c.held || !IsBlockKind(c.kind)) continue;
    for (const SharedBlockRef& ref : c.shared_blocks) {
      if (ref.group != 0 && ref.bytes != 0 && ref.members >= 2) {
        ++counts[ref.group];
      }
    }
  }
  return counts;
}

bool SharedBlockEligible(const SharedBlockRef& ref,
                         const std::map<std::uint64_t, std::uint32_t>& block_counts) {
  if (ref.group == 0 || ref.bytes == 0 || ref.members < 2) return false;
  const auto it = block_counts.find(ref.group);
  return it != block_counts.end() && it->second == ref.members;
}

bool HasEligibleSharedBlock(const ReclaimCandidate& c,
                            const std::map<std::uint64_t, std::uint32_t>& block_counts) {
  if (!IsBlockKind(c.kind)) return false;
  for (const SharedBlockRef& ref : c.shared_blocks) {
    if (SharedBlockEligible(ref, block_counts)) return true;
  }
  return false;
}

}  // namespace

double ReclaimInflation() { return inflation.load(std::memory_order_relaxed); }

std::uint64_t ReclaimsTaken() { return reclaims.load(std::memory_order_relaxed); }

void RaiseReclaimInflation(double priority) {
  reclaims.fetch_add(1, std::memory_order_relaxed);
  double now = inflation.load(std::memory_order_relaxed);
  while (priority > now &&
         !inflation.compare_exchange_weak(now, priority, std::memory_order_relaxed)) {
  }
}

ReclaimStamp StampUse() {
  return {.inflation = ReclaimInflation(),
          .reclaims = ReclaimsTaken(),
          .at = std::chrono::steady_clock::now()};
}

void SetUse(ReclaimCandidate& candidate, const ReclaimStamp& stamp) {
  candidate.inflation = stamp.inflation;
  const std::uint64_t taken = ReclaimsTaken();
  candidate.reclaims_since = taken > stamp.reclaims ? taken - stamp.reclaims : 0;
  const auto idle = std::chrono::steady_clock::now() - stamp.at;
  candidate.idle_seconds = stamp.at == std::chrono::steady_clock::time_point{}
                               ? 0
                               : std::max(0.0, std::chrono::duration<double>(idle).count());
}

std::string_view ToString(ReclaimKind kind) {
  switch (kind) {
    case ReclaimKind::kIdleWeights:
      return "idle weights";
    case ReclaimKind::kGraph:
      return "graph";
    case ReclaimKind::kPlan:
      return "plan";
    case ReclaimKind::kTokenHistory:
      return "idle token history";
    case ReclaimKind::kIdleState:
      return "idle conversation state";
    case ReclaimKind::kRetainedEntry:
      return "retained entry";
  }
  return "unknown";
}

std::array<double, kReclaimKinds> KindCosts(std::span<const ReclaimCandidate> candidates) {
  std::array<double, kReclaimKinds> seconds{};
  std::array<double, kReclaimKinds> bytes{};
  const auto group_counts = CountSharedPlanGroups(candidates);
  const auto block_counts = CountSharedBlockGroups(candidates);
  std::set<SharedGroupKey> group_counted;
  for (const ReclaimCandidate& c : candidates) {
    const auto k = static_cast<std::size_t>(c.kind);
    if (k >= kReclaimKinds || c.held) {
      continue;
    }
    const bool eligible_shared = SharedGroupEligible(c, group_counts);
    const bool eligible_block = HasEligibleSharedBlock(c, block_counts);
    if (c.bytes != 0 || eligible_shared || eligible_block) {
      seconds[k] += std::max(c.restore_seconds, 0.0);
      bytes[k] += static_cast<double>(c.bytes);
      if (eligible_shared && group_counted.emplace(c.owner, c.shared_group).second) {
        bytes[k] += static_cast<double>(c.shared_bytes);
      }
      if (eligible_block) {
        for (const SharedBlockRef& ref : c.shared_blocks) {
          if (SharedBlockEligible(ref, block_counts)) {
            bytes[k] += static_cast<double>(ref.bytes) / static_cast<double>(ref.members);
          }
        }
      }
    }
  }
  std::array<double, kReclaimKinds> cost{};
  for (std::size_t k = 0; k < kReclaimKinds; ++k) {
    cost[k] = bytes[k] > 0 ? seconds[k] / (bytes[k] / static_cast<double>(1ULL << 30U)) : 0;
  }
  return cost;
}

double ReclaimPriority(const ReclaimCandidate& candidate,
                       const std::array<double, kReclaimKinds>& cost) {
  // A stale candidate's priority is nothing: no reuse, and no inflation
  // from its last use, which no later use will follow.
  if (candidate.stale) return 0;
  const auto k = static_cast<std::size_t>(candidate.kind);
  return candidate.inflation + ((k < kReclaimKinds ? cost[k] : 0.0) * ReuseChance(candidate));
}

std::vector<std::size_t> ReclaimOrder(std::span<const ReclaimCandidate> candidates) {
  const std::array<double, kReclaimKinds> cost = KindCosts(candidates);
  const auto group_counts = CountSharedPlanGroups(candidates);
  const auto block_counts = CountSharedBlockGroups(candidates);
  std::vector<std::size_t> order;
  order.reserve(candidates.size());
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const ReclaimCandidate& c = candidates[i];
    const bool has_bytes = c.bytes != 0 || SharedGroupEligible(c, group_counts) ||
                           HasEligibleSharedBlock(c, block_counts);
    if (has_bytes && !c.held && static_cast<std::size_t>(c.kind) < kReclaimKinds) {
      order.push_back(i);
    }
  }
  using Key = std::tuple<bool, double, std::size_t, bool, bool, std::uint64_t, std::uint32_t,
                         std::uint64_t>;
  std::vector<Key> keys;
  keys.reserve(candidates.size());
  for (const ReclaimCandidate& c : candidates) {
    keys.emplace_back(c.realtime_protected, ReclaimPriority(c, cost),
                      static_cast<std::size_t>(c.kind), c.running, !c.drafter, c.last_use, c.owner,
                      c.id);
  }
  const auto key = [&](std::size_t i) -> const Key& { return keys[i]; };
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return key(a) < key(b); });
  return order;
}

double ReuseChance(const ReclaimCandidate& candidate) {
  if (candidate.stale) return 0;
  return std::exp2(-((static_cast<double>(candidate.reclaims_since) / kReuseHalfLifeReclaims) +
                     (candidate.idle_seconds / kReuseHalfLifeSeconds)));
}

namespace {

// The order's selection (SelectReclaim) among the candidates whose kind is
// in `kinds` (bit k: kind k), and in `expected` the victims' expected cost
// to restore (each its restore seconds times its chance of reuse). With
// `skip_large`, an entry larger than what is still needed is passed over
// while a later entry of its kind would fit in what is left (a newer small
// conversation before an old large one); least recent use stands
// otherwise.
ReclaimPlan SelectFrom(std::span<const ReclaimCandidate> candidates,
                       std::span<const std::size_t> all_order, std::uint64_t needed, double below,
                       const std::array<double, kReclaimKinds>& cost, unsigned kinds,
                       bool skip_large, double& expected,
                       const std::map<std::pair<std::uint32_t, std::uint64_t>,
                                      const ReclaimCandidate*>& graph_by_handle) {
  ReclaimPlan plan;
  expected = 0;
  // A plan's bytes include its graphs': a graph taken before its plan is
  // not counted again, and a graph whose plan was taken is skipped. A shared
  // plan group's `shared_bytes` is credited only when its final live wrapper
  // is selected.
  std::set<std::pair<std::uint32_t, std::uint64_t>> plans;
  std::set<std::pair<std::uint32_t, std::uint64_t>> graphs;
  std::map<std::pair<std::uint32_t, std::uint64_t>, std::uint32_t> group_selected;
  std::vector<std::size_t> order;
  std::map<std::uint64_t, std::uint32_t> block_counts;
  for (const std::size_t i : all_order) {
    if ((kinds & (1U << static_cast<unsigned>(candidates[i].kind))) != 0) {
      order.push_back(i);
      const ReclaimCandidate& c = candidates[i];
      if (!c.held && IsBlockKind(c.kind) && ReclaimPriority(c, cost) < below) {
        for (const SharedBlockRef& ref : c.shared_blocks) {
          if (ref.group != 0 && ref.bytes != 0 && ref.members >= 2) {
            ++block_counts[ref.group];
          }
        }
      }
    }
  }
  std::map<std::uint64_t, std::uint32_t> block_selected;
  bool any_zero_block = false;
  const auto graph_of = [&](const ReclaimCandidate& plan_candidate) -> const ReclaimCandidate* {
    const auto found = graph_by_handle.find({plan_candidate.owner, plan_candidate.id});
    return found != graph_by_handle.end() ? found->second : nullptr;
  };
  const auto effective_bytes = [&](const ReclaimCandidate& c) -> std::uint64_t {
    if (c.kind == ReclaimKind::kGraph && plans.contains({c.owner, c.id})) {
      return 0;
    }
    std::uint64_t b = c.bytes;
    if (c.kind == ReclaimKind::kPlan) {
      if (graphs.contains({c.owner, c.id})) {
        if (const ReclaimCandidate* graph = graph_of(c); graph != nullptr) {
          b -= std::min(b, graph->bytes);
        }
      }
      if (c.shared_group != 0 && c.shared_bytes != 0 && c.shared_members != 0) {
        const auto it = group_selected.find({c.owner, c.shared_group});
        const std::uint32_t selected = it != group_selected.end() ? it->second : 0;
        if (selected + 1 == c.shared_members) {
          b = c.shared_bytes > UINT64_MAX - b ? UINT64_MAX : b + c.shared_bytes;
        }
      }
    } else if (IsBlockKind(c.kind)) {
      for (const SharedBlockRef& ref : c.shared_blocks) {
        if (!SharedBlockEligible(ref, block_counts)) continue;
        const auto it = block_selected.find(ref.group);
        const std::uint32_t selected = it != block_selected.end() ? it->second : 0;
        if (selected + 1 == ref.members) {
          b = ref.bytes > UINT64_MAX - b ? UINT64_MAX : b + ref.bytes;
        }
      }
    }
    return b;
  };
  std::vector<bool> taken(order.size(), false);
  for (std::size_t p = 0; p < order.size(); ++p) {
    if (plan.bytes >= needed) {
      break;
    }
    if (taken[p]) {
      continue;
    }
    std::size_t at = p;
    // No more than needed: a candidate far larger than what is left (an
    // idle conversation for a plan's few KiB) gives way to a later one of
    // another kind that covers the rest at no more absolute cost to
    // restore (within a kind, least recent use stands).
    const std::uint64_t left = needed - plan.bytes;
    const std::uint64_t cur_bytes = effective_bytes(candidates[order[p]]);
    if (skip_large && cur_bytes > left && !candidates[order[p]].stale) {
      bool later_fits = false;
      for (std::size_t q = p + 1; q < order.size() && !later_fits; ++q) {
        const ReclaimCandidate& later = candidates[order[q]];
        if (!taken[q] && later.kind == candidates[order[p]].kind) {
          const std::uint64_t later_bytes = effective_bytes(later);
          later_fits = later_bytes != 0 && later_bytes <= left;
        }
      }
      if (later_fits) {
        continue;
      }
    }
    if (cur_bytes / 8 > left && !candidates[order[p]].stale) {
      for (std::size_t q = p + 1; q < order.size(); ++q) {
        const ReclaimCandidate& alt = candidates[order[q]];
        if (alt.realtime_protected != candidates[order[p]].realtime_protected) break;
        if (!taken[q] && alt.kind != candidates[order[p]].kind) {
          const std::uint64_t alt_bytes = effective_bytes(alt);
          if (alt_bytes >= left && alt_bytes < cur_bytes &&
              alt.restore_seconds <= candidates[order[p]].restore_seconds &&
              ReclaimPriority(alt, cost) < below) {
            at = q;
            break;
          }
        }
      }
    }
    taken[at] = true;
    if (at != p) {
      --p;  // the one passed over stays next in the order
    }
    const std::size_t i = order[at];
    const ReclaimCandidate& c = candidates[i];
    const double priority = ReclaimPriority(c, cost);
    if ((c.realtime_protected && std::isfinite(below)) || !(priority < below)) {
      continue;
    }
    const std::uint64_t b = effective_bytes(c);
    double seconds = std::max(c.restore_seconds, 0.0);
    const auto handle = std::pair(c.owner, c.id);
    if (c.kind == ReclaimKind::kGraph) {
      if (plans.contains(handle)) {
        continue;  // gone with its plan
      }
      graphs.insert(handle);
    } else if (c.kind == ReclaimKind::kPlan) {
      if (graphs.contains(handle)) {
        if (const ReclaimCandidate* graph = graph_of(c); graph != nullptr) {
          seconds = std::max(0.0, seconds - std::max(graph->restore_seconds, 0.0));
        }
      }
      plans.insert(handle);
      if (c.shared_group != 0 && c.shared_bytes != 0 && c.shared_members != 0) {
        ++group_selected[{c.owner, c.shared_group}];
      }
    } else if (IsBlockKind(c.kind)) {
      if (c.bytes == 0) any_zero_block = true;
      for (const SharedBlockRef& ref : c.shared_blocks) {
        if (SharedBlockEligible(ref, block_counts)) {
          ++block_selected[ref.group];
        }
      }
    }
    plan.victims.push_back(i);
    plan.priorities.push_back(priority);
    plan.bytes = b > UINT64_MAX - plan.bytes ? UINT64_MAX : plan.bytes + b;
    expected += seconds * ReuseChance(c);
  }
  // Prune any zero-byte block victim whose shared-block groups did not all
  // complete (e.g., an intervening victim met `needed` first or a co-holder
  // was cut off): iterating to a fixed point preserves `plan.bytes` while
  // avoiding wasting a spill/drop for 0 freed bytes.
  if (any_zero_block) {
    std::vector<bool> keep(plan.victims.size(), true);
    bool pruned = true;
    while (pruned) {
      pruned = false;
      for (std::size_t k = 0; k < plan.victims.size(); ++k) {
        if (!keep[k]) continue;
        const ReclaimCandidate& c = candidates[plan.victims[k]];
        if (!IsBlockKind(c.kind) || c.bytes != 0) continue;
        bool completed_any = false;
        for (const SharedBlockRef& ref : c.shared_blocks) {
          if (!SharedBlockEligible(ref, block_counts)) continue;
          const auto it = block_selected.find(ref.group);
          if (it != block_selected.end() && it->second == ref.members) {
            completed_any = true;
            break;
          }
        }
        if (completed_any) continue;
        keep[k] = false;
        pruned = true;
        expected = std::max(0.0, expected - (std::max(c.restore_seconds, 0.0) * ReuseChance(c)));
        for (const SharedBlockRef& ref : c.shared_blocks) {
          if (SharedBlockEligible(ref, block_counts)) {
            auto it = block_selected.find(ref.group);
            if (it != block_selected.end() && it->second > 0) --it->second;
          }
        }
      }
    }
    std::vector<std::size_t> kept_victims;
    std::vector<double> kept_priorities;
    kept_victims.reserve(plan.victims.size());
    kept_priorities.reserve(plan.priorities.size());
    for (std::size_t k = 0; k < plan.victims.size(); ++k) {
      if (keep[k]) {
        kept_victims.push_back(plan.victims[k]);
        kept_priorities.push_back(plan.priorities[k]);
      }
    }
    plan.victims = std::move(kept_victims);
    plan.priorities = std::move(kept_priorities);
  }
  plan.sufficient = plan.bytes >= needed;
  return plan;
}

}  // namespace

std::vector<std::size_t> SelectSpills(std::span<const ReclaimCandidate> candidates,
                                      std::span<const std::uint64_t> files, std::uint64_t needed,
                                      const std::function<bool(std::uint64_t)>& fits) {
  auto order = ReclaimOrder(candidates);
  const auto select = [&] {
    std::vector<std::size_t> chosen;
    std::uint64_t filed = 0;
    auto remaining = needed;
    for (const auto i : order) {
      if (remaining == 0) break;
      if (files[i] > std::numeric_limits<std::uint64_t>::max() - filed || !fits(filed + files[i]))
        continue;
      chosen.push_back(i);
      remaining -= std::min(remaining, candidates[i].bytes);
      filed += files[i];
    }
    if (remaining != 0) chosen.clear();
    return chosen;
  };
  auto chosen = select();
  // An ordinary prefix can consume the space needed for a larger spill.
  if (chosen.empty() && !order.empty() && !candidates[order.front()].realtime_protected &&
      candidates[order.back()].realtime_protected) {
    std::ranges::stable_partition(order, [&](auto i) { return candidates[i].realtime_protected; });
    return select();
  }
  return chosen;
}

ReclaimPlan SelectReclaim(std::span<const ReclaimCandidate> candidates, std::uint64_t needed,
                          double below) {
  const std::array<double, kReclaimKinds> cost = KindCosts(candidates);
  const std::vector<std::size_t> order = ReclaimOrder(candidates);
  std::map<std::pair<std::uint32_t, std::uint64_t>, const ReclaimCandidate*> graph_by_handle;
  for (const ReclaimCandidate& c : candidates) {
    if (c.kind == ReclaimKind::kGraph && !c.held) graph_by_handle.try_emplace({c.owner, c.id}, &c);
  }
  // Optimize cost among ordinary victims first. If they are insufficient,
  // retain their entire prefix when extending into the connected models.
  const auto ordinary = std::span(order).first(static_cast<std::size_t>(
      std::ranges::find_if(order, [&](auto i) { return candidates[i].realtime_protected; }) -
      order.begin()));
  unsigned present = 0;
  for (const std::size_t i : ordinary) {
    present |= 1U << static_cast<unsigned>(candidates[i].kind);
  }
  // The order over every kind, and over each smaller set of the kinds
  // present: the cheapest total expected cost to restore that covers the
  // need wins (ties keep the larger set's, every kind's first). The order
  // ranks a GiB; a small need can cost less to restore from a costlier
  // kind's few small entries than from one large cheap one (a whole idle
  // conversation for a few MiB). Each selection keeps the order within its
  // kinds, but for one variant: an entry larger than what is still needed
  // may give way to a later, smaller one of its kind that fits (an old
  // large conversation for a newer small one).
  double best_expected = 0;
  ReclaimPlan best = SelectFrom(candidates, ordinary, needed, below, cost, present, false,
                                best_expected, graph_by_handle);
  if (!best.sufficient && ordinary.size() != order.size()) {
    for (const auto i : order) present |= 1U << static_cast<unsigned>(candidates[i].kind);
    return SelectFrom(candidates, order, needed, below, cost, present, false, best_expected,
                      graph_by_handle);
  }
  for (unsigned kinds = present; kinds != 0; kinds = (kinds - 1) & present) {
    for (const bool skip_large : {false, true}) {
      if (kinds == present && !skip_large) {
        continue;
      }
      double expected = 0;
      ReclaimPlan plan = SelectFrom(candidates, ordinary, needed, below, cost, kinds, skip_large,
                                    expected, graph_by_handle);
      if (plan.sufficient && (!best.sufficient || expected < best_expected)) {
        best = std::move(plan);
        best_expected = expected;
      }
    }
  }
  return best;
}

namespace {

using Tried = std::set<std::tuple<ReclaimKind, std::uint32_t, std::uint64_t>>;

bool HostKind(ReclaimKind kind) {
  return kind == ReclaimKind::kPlan || kind == ReclaimKind::kGraph;
}

// A round's candidates: what a step holds was offered for its model's floor
// (ProtectFloor) only, and what was tried is gone or failed: neither is a
// victim. Then, with `plan_charge`, the plans and graphs no further than
// what their charge can give back (LimitPlansToCharge, after the tried are
// out, so a tried plan that is still there uses none of it); with
// `no_host`, none (an earlier round's took nothing).
void RoundCandidates(std::vector<ReclaimCandidate>& candidates, const Tried& tried,
                     const PlanCharge& plan_charge, bool no_host) {
  std::erase_if(candidates, [&](const ReclaimCandidate& c) {
    return c.held || tried.contains(std::tuple(c.kind, c.owner, c.id)) ||
           (no_host && HostKind(c.kind));
  });
  if (plan_charge && !no_host) LimitPlansToCharge(candidates, plan_charge());
}

}  // namespace

ReclaimRun RunReclaim(std::uint64_t needed, bool partial, const GatherReclaim& gather,
                      const TakeReclaim& take, const TakeWeightBatch& weights,
                      const ReclaimSelected& selected, const PlanCharge& plan_charge) {
  ReclaimRun run;
  // Every victim tried so far, by kind, owner and handle: taken (gone) or
  // failed, never offered again within this reclaim.
  Tried tried;
  bool no_host = false;
  for (int round = 0; round < kReclaimRounds && run.freed < needed; ++round) {
    std::vector<ReclaimCandidate> candidates;
    double below = std::numeric_limits<double>::infinity();
    gather(candidates, below);
    RoundCandidates(candidates, tried, plan_charge, no_host);
    const ReclaimPlan plan = SelectReclaim(candidates, needed - run.freed, below);
    if (selected) selected(candidates, plan);
    if (!plan.sufficient) {
      run.short_of_need = true;
      if (!partial || plan.victims.empty()) {
        break;
      }
    }
    std::uint64_t got_round = 0;
    bool host_taken = false;
    std::uint64_t host_got = 0;
    for (std::size_t v = 0; v < plan.victims.size() && run.freed < needed; ++v) {
      const ReclaimCandidate& c = candidates[plan.victims[v]];
      if (weights && c.kind == ReclaimKind::kIdleWeights) {
        std::size_t end = v;
        std::vector<ReclaimCandidate> batch;
        std::uint64_t credit = 0;
        while (end < plan.victims.size() && credit < needed - run.freed &&
               candidates[plan.victims[end]].kind == ReclaimKind::kIdleWeights) {
          const auto& victim = candidates[plan.victims[end++]];
          batch.push_back(victim);
          credit = victim.bytes > UINT64_MAX - credit ? UINT64_MAX : credit + victim.bytes;
          tried.emplace(victim.kind, victim.owner, victim.id);
        }
        std::vector<std::uint64_t> freed(batch.size(), 0);
        weights(batch, freed);
        // One reclaim per model whose weights went, at their highest
        // priority: its weights are one thing to restore, not one per
        // extent, or a single switch would age every other candidate's
        // chance of reuse (ReuseChance) by thousands of reclaims.
        std::map<std::uint32_t, double> raised;
        for (std::size_t i = 0; i < batch.size(); ++i) {
          base::Check(freed[i] <= batch[i].bytes, "a weight batch credits only its own bytes");
          if (freed[i] != 0) {
            const auto [at, added] = raised.try_emplace(batch[i].owner, plan.priorities[v + i]);
            if (!added) at->second = std::max(at->second, plan.priorities[v + i]);
            run.freed += freed[i];
            got_round += freed[i];
          }
        }
        for (const auto& [owner, priority] : raised) RaiseReclaimInflation(priority);
        v = end - 1;
        continue;
      }
      tried.emplace(c.kind, c.owner, c.id);
      const std::uint64_t got = take(c);
      if (HostKind(c.kind)) {
        host_taken = true;
        host_got += got;
      }
      if (got != 0) {
        RaiseReclaimInflation(plan.priorities[v]);
        run.freed += got;
        got_round += got;
      }
    }
    // Plans and graphs that gave nothing back (their charge moves in whole
    // extents: none crossed) are not offered again: the next round takes
    // the rest from the other kinds.
    no_host = no_host || (plan_charge && host_taken && host_got == 0);
    // With `partial`, a selection short of the need was all there was.
    if (!plan.sufficient && got_round != 0) {
      break;
    }
  }
  return run;
}

ReclaimRun RunDeferredReclaim(std::uint64_t needed, const GatherReclaim& gather,
                              const TakeReclaim& take, const DeferReclaim& defer,
                              const ReclaimSelected& selected, const PlanCharge& plan_charge) {
  ReclaimRun run;
  Tried tried;
  bool no_host = false;
  const auto covered = [&run]() {
    return run.freed > UINT64_MAX - run.deferred ? UINT64_MAX : run.freed + run.deferred;
  };
  for (int round = 0; round < kReclaimRounds && covered() < needed; ++round) {
    std::vector<ReclaimCandidate> candidates;
    double below = std::numeric_limits<double>::infinity();
    gather(candidates, below);
    RoundCandidates(candidates, tried, plan_charge, no_host);
    const ReclaimPlan plan = SelectReclaim(candidates, needed - covered(), below);
    if (selected) selected(candidates, plan);
    if (!plan.sufficient) {
      run.short_of_need = true;
      break;
    }
    bool host_taken = false;
    std::uint64_t host_got = 0;
    for (std::size_t v = 0; v < plan.victims.size() && covered() < needed; ++v) {
      const ReclaimCandidate& c = candidates[plan.victims[v]];
      tried.emplace(c.kind, c.owner, c.id);
      if (c.kind == ReclaimKind::kIdleWeights) {
        const std::uint64_t counted = defer(c, plan.priorities[v]);
        run.deferred = counted > UINT64_MAX - run.deferred ? UINT64_MAX : run.deferred + counted;
        continue;
      }
      const std::uint64_t got = take(c);
      if (HostKind(c.kind)) {
        host_taken = true;
        host_got += got;
      }
      if (got != 0) {
        RaiseReclaimInflation(plan.priorities[v]);
        run.freed = got > UINT64_MAX - run.freed ? UINT64_MAX : run.freed + got;
      }
    }
    no_host = no_host || (plan_charge && host_taken && host_got == 0);
  }
  return run;
}

void LimitPlansToCharge(std::vector<ReclaimCandidate>& candidates, std::uint64_t charged) {
  // The plans and graphs alone: their order among themselves is the full
  // order's (a kind's cost and the shared groups count only its own).
  std::vector<std::size_t> index;
  std::vector<ReclaimCandidate> cached;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const ReclaimCandidate& c = candidates[i];
    if (c.kind != ReclaimKind::kPlan && c.kind != ReclaimKind::kGraph) continue;
    index.push_back(i);
    cached.push_back(c);
  }
  const auto groups = CountSharedPlanGroups(cached);
  const auto add = [](std::uint64_t a, std::uint64_t b) {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
  };
  std::uint64_t offered = 0;
  std::set<SharedGroupKey> counted_groups;
  for (const ReclaimCandidate& c : cached) {
    offered = add(offered, c.bytes);
    if (SharedGroupEligible(c, groups) && counted_groups.emplace(c.owner, c.shared_group).second)
      offered = add(offered, c.shared_bytes);
  }
  if (offered <= charged) return;  // all of it within the charge
  std::vector<std::size_t> order = ReclaimOrder(cached);
  for (std::size_t& i : order) i = index[i];
  // In that order each counts what is left of the charge, all of it or
  // the rest; those after it is used up count nothing.
  std::uint64_t left = charged;
  const auto count = [&left](std::uint64_t worth) {
    const std::uint64_t n = std::min(worth, left);
    left -= n;
    return n;
  };
  // A plan's candidate includes its graphs' bytes: whichever of the two
  // comes first counts them, the other only the rest; a graph after its
  // plan counts no more than the plan did (taken alone it frees no more).
  // A shared program's bytes (freed with a group's last member) count with
  // the group's last member in the order.
  struct Graph {
    std::uint64_t bytes = 0;    // its own, all within its plan's
    std::uint64_t counted = 0;  // what of them the charge held
  };
  std::map<std::pair<std::uint32_t, std::uint64_t>, Graph> graphs;
  std::map<std::pair<std::uint32_t, std::uint64_t>, std::uint64_t> plans;
  std::map<SharedGroupKey, std::uint32_t> members;
  std::map<SharedGroupKey, std::uint64_t> shared;
  for (const std::size_t i : order) {
    ReclaimCandidate& c = candidates[i];
    const std::pair key(c.owner, c.id);
    if (c.kind == ReclaimKind::kGraph) {
      if (const auto p = plans.find(key); p != plans.end()) {
        c.bytes = std::min(c.bytes, p->second);
      } else {
        const std::uint64_t bytes = c.bytes;
        c.bytes = count(bytes);
        graphs[key] = {.bytes = bytes, .counted = c.bytes};
      }
      continue;
    }
    std::uint64_t within = 0;  // what of it a graph before it counted
    std::uint64_t own = c.bytes;
    if (const auto g = graphs.find(key); g != graphs.end()) {
      own -= std::min(own, g->second.bytes);
      within = g->second.counted;
    }
    c.bytes = add(within, count(own));
    plans[key] = c.bytes;
    if (SharedGroupEligible(c, groups)) {
      const SharedGroupKey group(c.owner, c.shared_group);
      if (++members[group] == c.shared_members) shared[group] = count(c.shared_bytes);
    }
  }
  // A group's members carry what the charge held of its shared bytes;
  // what counts nothing is no candidate.
  std::size_t kept = 0;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    ReclaimCandidate& c = candidates[i];
    if ((c.kind == ReclaimKind::kPlan || c.kind == ReclaimKind::kGraph) && !c.held) {
      if (c.kind == ReclaimKind::kPlan && c.shared_group != 0) {
        const auto it = shared.find({c.owner, c.shared_group});
        c.shared_bytes = it != shared.end() ? it->second : 0;
      }
      const bool group = c.kind == ReclaimKind::kPlan && c.shared_group != 0 && c.shared_bytes != 0;
      if (c.bytes == 0 && !group) continue;
    }
    candidates[kept++] = c;
  }
  candidates.resize(kept);
}

void ProtectFloor(std::vector<ReclaimCandidate>& candidates, std::uint64_t floor_bytes,
                  std::optional<std::uint32_t> owner) {
  if (floor_bytes == 0) {
    return;
  }
  std::vector<std::size_t> plans;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (candidates[i].running && candidates[i].kind == ReclaimKind::kPlan &&
        (!owner || candidates[i].owner == *owner)) {
      plans.push_back(i);
    }
  }
  // What a step under way holds first (F67): it stays whatever the floor,
  // so it counts against the floor before any other plan; then the newest.
  const auto first = [&](std::size_t a, std::size_t b) {
    const ReclaimCandidate& x = candidates[a];
    const ReclaimCandidate& y = candidates[b];
    return std::tuple(x.held, x.last_use, x.owner, x.id) >
           std::tuple(y.held, y.last_use, y.owner, y.id);
  };
  std::ranges::sort(plans, first);
  std::vector<std::pair<std::uint32_t, std::uint64_t>> kept;
  std::set<std::pair<std::uint32_t, std::uint64_t>> held_groups;
  std::uint64_t counted = 0;
  for (const std::size_t i : plans) {
    const ReclaimCandidate& plan = candidates[i];
    // A plan's bytes include its graphs' (as the floor's working set counts
    // them); a shared program's once, with the first member kept.
    std::uint64_t bytes = plan.bytes;
    const bool group = plan.shared_group != 0 && plan.shared_bytes != 0 &&
                       plan.shared_members != 0 &&
                       !held_groups.contains({plan.owner, plan.shared_group});
    if (group) {
      bytes = plan.shared_bytes > UINT64_MAX - bytes ? UINT64_MAX : bytes + plan.shared_bytes;
    }
    // Never past the floor: what is charged inside the budget stays a
    // candidate for the conversation state the start promised it to. A
    // held plan is kept regardless, and what it holds leaves that much
    // less of the floor to the others.
    if (!plan.held && (counted > floor_bytes || bytes > floor_bytes - counted)) {
      break;
    }
    counted = bytes > UINT64_MAX - counted ? UINT64_MAX : counted + bytes;
    if (group) held_groups.emplace(plan.owner, plan.shared_group);
    if (!plan.held) kept.emplace_back(plan.owner, plan.id);
  }
  std::erase_if(candidates, [&](const ReclaimCandidate& c) {
    return c.running && !c.held &&
           (c.kind == ReclaimKind::kPlan || c.kind == ReclaimKind::kGraph) &&
           std::ranges::find(kept, std::pair(c.owner, c.id)) != kept.end();
  });
}

}  // namespace llmp::memory
