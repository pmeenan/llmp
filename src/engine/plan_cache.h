// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A runner's plans by key, whatever its kernels (docs/engine.md): the
// cache every runner keeps per kind of plan, its charge to the node's
// account (plan_account.h) and its plans and graphs as the reclaim order's
// candidates. `Runs` is a plan's runs (StepPlanRuns for step programs,
// step_runs.h): it has_graph(), and holds that graph's `seconds` (what
// capturing it again costs), its `measured_bytes` and DropGraph().
// Part of the engine core.

#ifndef LLMP_ENGINE_PLAN_CACHE_H_
#define LLMP_ENGINE_PLAN_CACHE_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/plan_account.h"
#include "memory/reclaim.h"

namespace llmp::engine {

// What a captured graph holds outside the catalog (the driver's host and
// device memory) for each node its plan launches: calibrated from GB10
// measurements across 86 captured graphs (642.2 MiB actual vs 1,872 MiB at
// 16 KiB/node = ~5,620 B/node), with ~18% headroom (6,656 B = 6.5 KiB/node).
inline constexpr std::uint64_t kGraphNodeHostBytes = 6656;

// A model's planned shapes, by key (a shape and what the model computes
// beside it), each with its runs: `Variants` of them where one plan runs
// with different outputs (a Qwen3.8 verify with and without its logits'
// copy). No fixed number is kept: plans and their graphs grow into the
// memory the node's budget leaves free and go only when the node reclaims
// them (PlanAccount, the reclaim order) or the runner forgets them all
// (Clear). Each is charged to `account` as it is added (PlannedHostBytes)
// and each graph before its capture (ChargeGraph; kGraphNodeHostBytes a
// node its plan launches), and uncharged as it goes. Entries never move:
// one stays put until it is dropped, and a step's own (used since its
// PlanStep began) are never reclaimed. Found by an index of the keys'
// hashes (`Hash`), each candidate's whole key compared only on a match.
template <typename Key, typename Planned, std::size_t Variants, typename Runs,
          typename Hash = std::hash<Key>>
class BasicPlanCache final : public PlanCacheBase {
 public:
  static constexpr std::uint64_t kNever = std::numeric_limits<std::uint64_t>::max();
  struct Entry {
    Key key{};
    std::unique_ptr<Planned> planned;
    std::array<Runs, Variants> runs;
    std::uint64_t host_bytes = 0;     // PlannedHostBytes, as the runner counted it
    std::uint64_t nodes = 0;          // PlannedNodes: its graphs' cost (kGraphNodeHostBytes each)
    std::uint64_t used = 0;           // NextPlanUse at its last Find or Add
    memory::ReclaimStamp stamp;       // the reclaim order's at its last Find or Add
    std::uint32_t graph_skip = 0;     // uses left before a refused graph charge is asked again
    std::uint32_t graph_backoff = 0;  // the last such wait (doubling)
    std::uint64_t serial = 0;         // its identity among the process's plans
    double seconds = 0;               // its planning, measured: what planning it again costs
    std::array<bool, Variants> charged{};  // each variant's graph charged

    bool has_graph() const {
      return std::ranges::any_of(runs, [](const Runs& r) { return r.has_graph(); });
    }
    std::uint64_t graph_count() const {
      return static_cast<std::uint64_t>(
          std::ranges::count_if(runs, [](const Runs& r) { return r.has_graph(); }));
    }
    std::uint64_t graph_bytes() const { return graph_count() * nodes * kGraphNodeHostBytes; }
    double graph_seconds() const {
      double s = 0;
      for (const Runs& r : runs) {
        s += r.has_graph() ? r.seconds : 0;
      }
      return s;
    }
  };

  explicit BasicPlanCache(PlanAccount* account = nullptr) : account_(account) {}
  ~BasicPlanCache() override = default;
  BasicPlanCache(const BasicPlanCache&) = delete;
  BasicPlanCache& operator=(const BasicPlanCache&) = delete;
  BasicPlanCache(BasicPlanCache&&) = delete;
  BasicPlanCache& operator=(BasicPlanCache&&) = delete;
  void set_account(PlanAccount* account) { account_ = account; }
  void set_before_charge_refuse(std::function<bool()> fn) { before_charge_refuse_ = std::move(fn); }

  Entry* Find(const Key& key) {
    const auto [first, last] = index_.equal_range(Hash{}(key));
    for (auto it = first; it != last; ++it) {
      Entry* e = it->second;
      if (e->key == key) {
        Settle(*e);
        e->used = NextPlanUse();
        e->stamp = memory::StampUse();
        return e;
      }
    }
    return nullptr;
  }
  void Touch(Entry& e) {
    e.used = NextPlanUse();
    e.stamp = memory::StampUse();
    Settle(e);
  }
  // Its plan's bytes charged first (required: the step under way needs
  // it), which may reclaim others not in use.
  Entry& Add(Key key, std::unique_ptr<Planned> planned, std::uint64_t host_bytes = 0,
             std::uint64_t nodes = 0, double seconds = 0) {
    const void* pin_owner = nullptr;
    if constexpr (kHasSharedPlan) {
      if (planned && planned->shared_owner != nullptr && !planned->owns_shared_bytes) {
        if (HasSharedOwnerEntry(planned->shared_owner)) {
          pin_owner = planned->shared_owner;
        } else {
          SetSharedOwnership(*planned, true);
          host_bytes += planned->shared_bytes;
        }
      }
    }
    const SharedOwnerPin pin(pinned_shared_owner_, pin_owner);
    Settle();
    if (account_ != nullptr) {
      (void)account_->Charge(host_bytes, true);
    }
    if constexpr (kHasSharedPlan) {
      if (planned && planned->shared_owner != nullptr && !planned->owns_shared_bytes &&
          !HasSharedOwnerEntry(planned->shared_owner)) {
        SetSharedOwnership(*planned, true);
        host_bytes += planned->shared_bytes;
        if (account_ != nullptr) {
          (void)account_->Charge(planned->shared_bytes, true);
        }
      }
    }
    auto entry = std::make_unique<Entry>();
    entry->key = std::move(key);
    entry->planned = std::move(planned);
    entry->host_bytes = host_bytes;
    entry->nodes = nodes;
    entry->seconds = seconds;
    ++installations_;
    entry->serial = NextPlanUse();
    entry->used = NextPlanUse();
    entry->stamp = memory::StampUse();
    index_.emplace(Hash{}(entry->key), entry.get());
    return *entries_.emplace_back(std::move(entry));
  }
  // Before capturing variant `variant` of `entry`'s plan: its graph's
  // bytes charged; false (not charged) if they do not fit even after the
  // node reclaimed what it could: the plan then runs launch by launch. A
  // refused charge is not asked again at once: the next 1, 2, 4 … up to
  // kGraphRetryMost uses of the plan skip it, so a full budget is not
  // searched for room at every step.
  static constexpr std::uint32_t kGraphRetryMost = 256;
  bool ChargeGraph(Entry& entry, std::size_t variant = 0) {
    Settle(entry);
    if (variant >= Variants || entry.charged[variant]) {
      return variant < Variants;
    }
    if (entry.graph_skip > 0) {
      --entry.graph_skip;
      return false;
    }
    const std::uint64_t bytes = entry.nodes * kGraphNodeHostBytes;
    if (account_ != nullptr && !account_->ChargeDevice(bytes, false)) {
      const bool freed = before_charge_refuse_ && before_charge_refuse_();
      if (!freed || !account_->ChargeDevice(bytes, false)) {
        entry.graph_backoff =
            std::min(std::max<std::uint32_t>(1, 2 * entry.graph_backoff), kGraphRetryMost);
        entry.graph_skip = entry.graph_backoff;
        return false;
      }
    }
    entry.graph_backoff = 0;
    entry.charged[variant] = true;
    return true;
  }
  // NOLINTBEGIN(portability-template-virtual-member-function)
  // PlanCache is a template implementing PlanCacheBase; every override is
  // instantiated for all concrete PlanCache<Key> specializations.
  // Destroys every plan and graph (before the launch context), only
  // between jobs.
  void Clear() override {
    std::uint64_t host_bytes = 0;
    std::uint64_t graph_bytes = 0;
    for (const auto& e : entries_) {
      host_bytes += e->host_bytes;
      graph_bytes += Charged(*e);
    }
    index_.clear();
    entries_.clear();
    if (account_ != nullptr) {
      account_->Uncharge(host_bytes);
      account_->UnchargeDevice(graph_bytes);
    }
  }
  template <typename F>
  void ForEach(F&& f) const {
    for (const auto& e : entries_) {
      f(*e);
    }
  }
  // A replacement under memory pressure can leave size() unchanged.
  std::uint64_t installations() const { return installations_; }
  std::size_t size() const override { return entries_.size(); }
  // The host bytes its plans hold, as counted at Add.
  std::uint64_t host_bytes() const override {
    std::uint64_t n = 0;
    for (const auto& e : entries_) {
      n += e->host_bytes;
    }
    return n;
  }
  // What its graphs hold, as counted (each its plan's nodes at
  // kGraphNodeHostBytes).
  std::uint64_t graph_bytes() const override {
    std::uint64_t n = 0;
    for (const auto& e : entries_) {
      n += e->graph_bytes();
    }
    return n;
  }
  std::uint64_t graph_measured_bytes() const override {
    std::uint64_t n = 0;
    for (const auto& e : entries_) {
      for (const Runs& r : e->runs) {
        n += r.has_graph() ? r.measured_bytes : 0;
      }
    }
    return n;
  }
  // Graphs kept, every variant's.
  std::size_t graphs() const override {
    std::size_t n = 0;
    for (const auto& e : entries_) {
      n += e->graph_count();
    }
    return n;
  }

  void Collect(std::uint32_t owner, bool running,
               std::vector<memory::ReclaimCandidate>& out) override {
    Settle();
    const std::uint64_t since = PlanStepStart();
    for (const auto& e : entries_) {
      // What the step under way or an incoming shared alias holds is no
      // victim: offered `held` (no graph of its own), only so the running
      // model's floor counts it (memory::ProtectFloor, F67).
      const bool held = IsPinned(*e, since);
      const std::uint64_t graphs = Charged(*e);
      std::uint64_t plan_bytes = e->host_bytes;
      std::uint64_t shared_group = 0;
      std::uint64_t shared_bytes = 0;
      std::uint32_t shared_members = 0;
      if constexpr (kHasSharedPlan) {
        if (e->planned && e->planned->shared_owner != nullptr) {
          std::uint32_t total_members = 0;
          std::uint64_t min_serial = kNever;
          for (const auto& other : entries_) {
            if (!other->planned || other->planned->shared_owner != e->planned->shared_owner) {
              continue;
            }
            ++total_members;
            min_serial = std::min(min_serial, other->serial);
          }
          // When multiple live wrappers share a program, report each wrapper's
          // own bytes separately and expose the shared group explicitly so
          // reclaim accounting credits `shared_bytes` strictly when all
          // `shared_members` wrappers are selected (regardless of victim order
          // or whether a sibling is pinned/protected). A sole wrapper keeps
          // `shared_group == 0` and carries its full `host_bytes`.
          if (total_members > 1 && e->planned->shared_bytes != 0) {
            if (e->planned->owns_shared_bytes) {
              plan_bytes -= std::min(plan_bytes, e->planned->shared_bytes);
            }
            shared_group = min_serial;
            shared_bytes = e->planned->shared_bytes;
            shared_members = total_members;
          }
        }
      }
      out.push_back({.kind = memory::ReclaimKind::kPlan,
                     .owner = owner,
                     .id = e->serial,
                     .bytes = plan_bytes + graphs,
                     .last_use = e->used,
                     .restore_seconds = e->seconds + e->graph_seconds(),
                     .running = running,
                     .held = held,
                     .shared_group = shared_group,
                     .shared_bytes = shared_bytes,
                     .shared_members = shared_members});
      memory::SetUse(out.back(), e->stamp);
      if (graphs != 0 && !held) {
        out.push_back({.kind = memory::ReclaimKind::kGraph,
                       .owner = owner,
                       .id = e->serial,
                       .bytes = graphs,
                       .last_use = e->used,
                       .restore_seconds = e->graph_seconds(),
                       .running = running});
        memory::SetUse(out.back(), e->stamp);
      }
    }
  }
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t serial) override {
    Settle();
    const std::uint64_t since = PlanStepStart();
    const auto at = std::ranges::find_if(
        entries_, [serial](const std::unique_ptr<Entry>& e) { return e->serial == serial; });
    if (at == entries_.end() || IsPinned(**at, since)) {
      return 0;
    }
    Entry& e = **at;
    const std::uint64_t graph_bytes = Charged(e);
    std::uint64_t host_bytes = 0;
    if (kind == memory::ReclaimKind::kGraph) {
      if (graph_bytes == 0) {
        return 0;
      }
      for (std::size_t v = 0; v < Variants; ++v) {
        e.runs[v].DropGraph();
        e.charged[v] = false;
      }
      ++reclaimed_graphs_;
    } else if (kind == memory::ReclaimKind::kPlan) {
      host_bytes = Erase(at);
      ++reclaimed_plans_;
    } else {
      return 0;
    }
    if (account_ != nullptr) {
      if (host_bytes != 0) account_->Uncharge(host_bytes);
      if (graph_bytes != 0) account_->UnchargeDevice(graph_bytes);
    }
    return host_bytes + graph_bytes;
  }
  // Erases one entry immediately (e.g. a deferred rebind that failed on next
  // use), uncharging its host and graph bytes.
  void EraseEntry(Entry& target) {
    const auto at = std::ranges::find_if(
        entries_, [&target](const std::unique_ptr<Entry>& e) { return e.get() == &target; });
    if (at == entries_.end()) return;
    const std::uint64_t graph_bytes = Charged(**at);
    const std::uint64_t host_bytes = Erase(at);
    if (account_ != nullptr) {
      if (host_bytes != 0) account_->Uncharge(host_bytes);
      if (graph_bytes != 0) account_->UnchargeDevice(graph_bytes);
    }
  }
  // Every plan whose key `binds` names (bound to addresses that moved,
  // R3e2's branch regions), whatever the reclaim order's pins: its graphs
  // destroyed (or handed to `defer_graph(runs, bytes)`, which keeps those
  // graph bytes charged until it destroys them and uncharges them), and the
  // plan rebound in place where `rebind(entry)` could (its host bytes
  // unchanged), else destroyed. Only between the owner's own jobs, with no
  // run of them in flight. Returns the plans destroyed.
  template <typename B, typename R, typename D = std::nullptr_t>
  std::size_t RebindIf(B&& binds, R&& rebind, D&& defer_graph = nullptr) {
    Settle();
    std::uint64_t host_bytes = 0;
    std::uint64_t graph_bytes = 0;
    std::size_t dropped = 0;
    for (std::size_t i = 0; i < entries_.size();) {
      Entry& e = *entries_[i];
      if (!binds(e.key)) {
        ++i;
        continue;
      }
      const std::uint64_t charged = Charged(e);
      std::uint64_t kept = 0;
      for (std::size_t v = 0; v < Variants; ++v) {
        const bool uncapturable = e.runs[v].uncapturable;  // the program's, not its addresses'
        if constexpr (!std::is_same_v<std::decay_t<D>, std::nullptr_t>) {
          if (e.charged[v] && e.runs[v].has_graph()) {
            const std::uint64_t vbytes = e.nodes * kGraphNodeHostBytes;
            defer_graph(e.runs[v], vbytes);
            kept += vbytes;
          } else {
            e.runs[v].DropGraph();
          }
        } else {
          e.runs[v].DropGraph();
        }
        e.runs[v].uncapturable = uncapturable;
        e.runs[v].eager_runs = 0;
        e.charged[v] = false;
      }
      graph_bytes += charged - std::min(charged, kept);
      if (rebind(e)) {
        ++i;
        continue;
      }
      host_bytes += Erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
      ++dropped;
    }
    if (account_ != nullptr) {
      if (host_bytes != 0) account_->Uncharge(host_bytes);
      if (graph_bytes != 0) account_->UnchargeDevice(graph_bytes);
    }
    return dropped;
  }

 private:
  // Erases one plan, its shared program's bytes passed to another entry
  // over the same program if it owned them: the host bytes it held.
  std::uint64_t Erase(typename std::vector<std::unique_ptr<Entry>>::iterator at) {
    Entry& e = **at;
    std::uint64_t bytes = e.host_bytes;
    if constexpr (kHasSharedPlan) {
      if (e.planned && e.planned->owns_shared_bytes && e.planned->shared_owner != nullptr) {
        for (const auto& candidate : entries_) {
          if (candidate.get() != &e && candidate->planned &&
              candidate->planned->shared_owner == e.planned->shared_owner) {
            SetSharedOwnership(*candidate->planned, true);
            SetSharedOwnership(*e.planned, false);
            candidate->host_bytes += e.planned->shared_bytes;
            candidate->seconds = std::max(candidate->seconds, e.seconds);
            bytes -= std::min(bytes, e.planned->shared_bytes);
            break;
          }
        }
      }
    }
    Unindex(e);
    entries_.erase(at);
    return bytes;
  }
  static constexpr bool kHasSharedPlan = requires(Planned& p) {
    p.shared_owner;
    p.shared_bytes;
    p.owns_shared_bytes;
  };

  struct SharedOwnerPin {
    const void*& slot;
    const void* previous = nullptr;
    SharedOwnerPin(const void*& target, const void* owner) : slot(target), previous(target) {
      if (owner != nullptr) {
        slot = owner;
      }
    }
    ~SharedOwnerPin() { slot = previous; }
    SharedOwnerPin(const SharedOwnerPin&) = delete;
    SharedOwnerPin& operator=(const SharedOwnerPin&) = delete;
    SharedOwnerPin(SharedOwnerPin&&) = delete;
    SharedOwnerPin& operator=(SharedOwnerPin&&) = delete;
  };

  static void SetSharedOwnership(Planned& planned, bool owns) {
    if constexpr (requires(Planned& p) { p.SetOwnsSharedBytes(true); }) {
      planned.SetOwnsSharedBytes(owns);
    } else {
      planned.owns_shared_bytes = owns;
    }
  }

  bool HasSharedOwnerEntry(const void* shared_owner) const {
    if constexpr (kHasSharedPlan) {
      if (shared_owner == nullptr) {
        return false;
      }
      return std::ranges::any_of(entries_, [shared_owner](const std::unique_ptr<Entry>& e) {
        return e->planned && e->planned->shared_owner == shared_owner &&
               e->planned->owns_shared_bytes;
      });
    } else {
      (void)shared_owner;
      return false;
    }
  }

  bool IsPinned(const Entry& e, std::uint64_t since) const {
    if (e.used >= since) {
      return true;
    }
    if constexpr (kHasSharedPlan) {
      if (pinned_shared_owner_ != nullptr && e.planned &&
          e.planned->shared_owner == pinned_shared_owner_ && e.planned->owns_shared_bytes) {
        return true;
      }
    }
    return false;
  }
  // The bytes charged for an entry's graphs.
  static std::uint64_t Charged(const Entry& e) {
    return static_cast<std::uint64_t>(std::ranges::count(e.charged, true)) * e.nodes *
           kGraphNodeHostBytes;
  }
  // Reconciles each graph's charge with its graph: a capture that was
  // refused, or a graph dropped by its runner (a moved place), gives its
  // charge back once no step holds its plan (a step under way charged it
  // for the capture its job is about to make); a graph captured without
  // one is charged now.
  void Settle() {
    std::uint64_t release = 0;
    const std::uint64_t since = PlanStepStart();
    for (const auto& e : entries_) {
      release += Reconcile(*e, since);
    }
    if (release != 0 && account_ != nullptr) {
      account_->UnchargeDevice(release);
    }
  }

  // Lookups and captures inspect only their own entry. Reclaim and cache
  // growth still reconcile every entry, so stale graph charges elsewhere
  // are released before memory pressure makes a decision about them.
  void Settle(Entry& e) {
    const std::uint64_t release = Reconcile(e, PlanStepStart());
    if (release != 0 && account_ != nullptr) {
      account_->UnchargeDevice(release);
    }
  }

  std::uint64_t Reconcile(Entry& e, std::uint64_t since) {
    std::uint64_t release = 0;
    for (std::size_t v = 0; v < Variants; ++v) {
      const bool has = e.runs[v].has_graph();
      if (e.charged[v] && !has && e.used < since) {
        release += e.nodes * kGraphNodeHostBytes;
        e.charged[v] = false;
      } else if (!e.charged[v] && has) {
        if (account_ != nullptr) {
          (void)account_->ChargeDevice(e.nodes * kGraphNodeHostBytes, true);
        }
        e.charged[v] = true;
      }
    }
    return release;
  }

  void Unindex(const Entry& e) {
    const auto [first, last] = index_.equal_range(Hash{}(e.key));
    for (auto it = first; it != last; ++it) {
      if (it->second == &e) {
        index_.erase(it);
        return;
      }
    }
  }

  PlanAccount* account_ = nullptr;
  std::function<bool()> before_charge_refuse_;
  const void* pinned_shared_owner_ = nullptr;
  std::uint64_t installations_ = 0;
  std::vector<std::unique_ptr<Entry>> entries_;
  std::unordered_multimap<std::size_t, Entry*> index_;  // by the key's hash
};
// NOLINTEND(portability-template-virtual-member-function)

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_PLAN_CACHE_H_
