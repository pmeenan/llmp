// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The node's one reclaim order (D-055 as amended 2026-10-02,
// docs/retention-policy.md#victims-spill-and-exhaustion): everything that
// can give memory back under pressure, whoever owns it, chosen by one rule.
// It only chooses; each victim's owner reclaims it (the runtime's
// reclaimer drops a plan or a graph, spills an idle conversation), between
// completed units, and never anything a unit in flight uses.
//
// Connected Realtime models come last. Within each group the rule
// is GreedyDual-Size over expected costs per byte: each
// candidate's priority is H = L + c × p, where c is its kind's measured
// cost to restore a GiB freed, p the chance it is used again, and L the
// inflation value (ReclaimInflation) when the candidate was last used.
// The lowest H goes first, and each reclaim raises L to the priority it
// took. The chance of reuse decays with staleness directly: it halves
// with every reclaim since the candidate's last use and with every
// kReuseHalfLifeSeconds of idleness, so a costly entry left unused (a
// one-off prompt's plan) falls behind a fresh cheap one (an idle
// conversation) within a few reclaims or minutes, not the dozens of
// reclaims L alone would take to rise past their cost difference. Both
// terms only fall with staleness, so among candidates of one cost (one
// kind) the order is strict least recent use, never largest first; a
// costly kind (plans) outlasts a cheap one (idle state) while both are in
// use. A model that is not running goes before the running one at equal
// priority. Costs are measured, not assumed: a plan's is the seconds its
// planning took (and its graphs' captures), a graph's its capture and
// instantiation, idle conversation state the seconds its spill (only what
// changed since its last spill) and its restore take at the node's
// measured rates, idle weights their page-in at the measured rate, a
// retained entry its recompute at the model's measured rate. A kind's cost
// a GiB is its candidates' seconds over their GiB.
//
// Vendor-free and host-only: the CPU tests hold the order.

#ifndef LLMP_MEMORY_RECLAIM_H_
#define LLMP_MEMORY_RECLAIM_H_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace llmp::memory {

// The chance of reuse halves with every reclaim since a candidate's last
// use and with every this many seconds idle (ReclaimPriority). A reclaim is
// one victim taken; one model's weights taken together, however many
// extents, count as one.
inline constexpr double kReuseHalfLifeReclaims = 1.0;
inline constexpr double kReuseHalfLifeSeconds = 300.0;

// What an owner records at each use of something reclaimable: the
// inflation value, the reclaims taken so far and the time.
struct ReclaimStamp {
  double inflation = 0;
  std::uint64_t reclaims = 0;
  std::chrono::steady_clock::time_point at;
};
// Now (process-wide counters, as engine::NextPlanUse's ticks are).
ReclaimStamp StampUse();

enum class ReclaimKind : std::uint8_t {
  kIdleWeights,   // clean weights of a model between its requests: paged in again
  kGraph,         // a captured graph, its plan kept: captured again from it
  kPlan,          // a planned shape with its graphs: planned again at its next use
  kIdleState,     // an idle conversation's resident state: spilled, restored at its next turn
  kTokenHistory,  // idle host tokens and state: discarded, recomputed at next turn
  // A retained entry's blocks no branch maps (D-055, M6 R6): dropped (until
  // R5b2 spills them), recomputed when a request would have reused them.
  kRetainedEntry,
};
inline constexpr std::size_t kReclaimKinds = 6;

std::string_view ToString(ReclaimKind kind);

// Shared state-block group accounting across resident holders
// (kIdleState and kRetainedEntry, R5b2f2): `bytes` is freed only once
// every one of the `members` live candidates referencing `group` is
// reclaimed in the same selection.
struct SharedBlockRef {
  std::uint64_t group = 0;
  std::uint64_t bytes = 0;
  std::uint32_t members = 0;
  bool operator==(const SharedBlockRef&) const noexcept = default;
};

struct ReclaimCandidate {
  ReclaimKind kind = ReclaimKind::kPlan;
  std::uint32_t owner = 0;     // the model's registration index
  std::uint64_t id = 0;        // the owner's handle for it
  std::uint64_t bytes = 0;     // what reclaiming it frees (a plan's includes its graphs')
  std::uint64_t last_use = 0;  // a tick comparable within the kind: smaller is older
  double inflation = 0;        // ReclaimInflation() at its last use
  double restore_seconds = 0;  // what bringing it back costs, measured
  bool running = false;        // its model is the one running
  // A plan (with its graphs) a step under way holds (engine::PlanStep,
  // engine::PlanHold): never a victim (the order never ranks it, its bytes
  // are no kind's cost, RunReclaim drops it after the gather), offered only
  // so its model's in-use floor counts it (ProtectFloor, F67).
  bool held = false;
  // Nothing will reuse it (a retained entry past its idle cap, or a
  // superseded one past its grace, D-055): no chance of reuse, so it goes
  // before every candidate with any, and SelectReclaim never passes it over
  // for a smaller one of its kind. Ties among such break by `last_use`.
  bool stale = false;
  // A drafter's idle weights (M6 P5b4): reclaimed strictly before its target's
  // weights of the same priority/running state even when loaded more recently,
  // so returning to the target brings the target back fast and pages the
  // drafter in after the first token.
  bool drafter = false;
  // Staleness: reclaims taken since its last use, and seconds idle since.
  std::uint64_t reclaims_since = 0;
  double idle_seconds = 0;
  // Optional shared-plan group accounting (non-zero `shared_group` scoped by
  // `(owner, shared_group)`): `shared_bytes` is freed only when all
  // `shared_members` live wrappers of the group are reclaimed.
  std::uint64_t shared_group = 0;
  std::uint64_t shared_bytes = 0;
  std::uint32_t shared_members = 0;
  // True when a kPlan or kTokenHistory candidate is booked in the device
  // catalog domain (e.g. cached staged geometry or speech metadata caches)
  // rather than the host domain on discrete GPUs.
  bool in_device_domain = false;
  // Optional shared state-block group credits (R5b2f2): one entry per
  // distinct holder set sharing resident unleased blocks with this candidate.
  std::vector<SharedBlockRef> shared_blocks{};
  // Connected session preference only. Never excludes a required victim.
  bool realtime_protected = false;
};

// Sets a candidate's inflation and staleness from its owner's stamp, now.
void SetUse(ReclaimCandidate& candidate, const ReclaimStamp& stamp);

// GreedyDual's inflation value L, process-wide (as engine::NextPlanUse's
// ticks are): owners record it at each use of a candidate; Raise sets it
// to a reclaimed candidate's priority if that is higher (never decreases)
// and counts one reclaim taken.
double ReclaimInflation();
void RaiseReclaimInflation(double priority);
std::uint64_t ReclaimsTaken();

// Each kind's measured cost: restore seconds per GiB freed over its
// candidates (0 for a kind with none).
std::array<double, kReclaimKinds> KindCosts(std::span<const ReclaimCandidate> candidates);

// A candidate's priority H under `cost` (KindCosts): its inflation at its
// last use plus its kind's cost a GiB times its chance of reuse (halved
// per kReuseHalfLifeReclaims reclaims and per kReuseHalfLifeSeconds idle).
double ReclaimPriority(const ReclaimCandidate& candidate,
                       const std::array<double, kReclaimKinds>& cost);

// Every candidate's index, in reclaim order (above). Deterministic: ties
// break by kind, the running model's last, last use, owner, then id.
std::vector<std::size_t> ReclaimOrder(std::span<const ReclaimCandidate> candidates);

// Spill whole files within the budget, crediting only the bytes each frees.
std::vector<std::size_t> SelectSpills(std::span<const ReclaimCandidate> candidates,
                                      std::span<const std::uint64_t> files, std::uint64_t needed,
                                      const std::function<bool(std::uint64_t)>& fits);

// A candidate's chance of reuse: halved per kReuseHalfLifeReclaims
// reclaims and per kReuseHalfLifeSeconds idle since its last use.
double ReuseChance(const ReclaimCandidate& candidate);

// Candidates in reclaim order until their bytes cover `needed`, only those
// whose priority is below `below` (an optional charge reclaims only what
// costs less to restore than what it charges). A plan and its graph are
// counted once. The order ranks a GiB, so the same is taken over each
// smaller set of the kinds present too, and the selection that covers the
// need at the least total expected cost to restore (each victim's restore
// seconds times its chance of reuse) wins: a small need takes a few small
// plans and graphs rather than a whole idle conversation when they cost
// less to bring back. Within a kind the order, strict least recent use,
// stands, but that an entry larger than what is still needed may give way
// to a later one of its kind that fits. Victims chosen this way can stand
// later in the full order, so raising the inflation to their priorities
// (RaiseReclaimInflation) can raise it more than the full order's first
// victims would have. `sufficient` says whether they cover it; a caller
// that needs all of it reclaims nothing otherwise.
struct ReclaimPlan {
  std::vector<std::size_t> victims;  // indices into the candidates
  std::vector<double> priorities;    // each victim's priority, for ReclaimInflation
  std::uint64_t bytes = 0;
  bool sufficient = false;
};
ReclaimPlan SelectReclaim(std::span<const ReclaimCandidate> candidates, std::uint64_t needed,
                          double below = std::numeric_limits<double>::infinity());

// One reclaim's rounds (the runtime's Server::Reclaim). Each round has
// `gather` collect the candidates afresh (and set `below`, SelectReclaim's
// bound), selects for what is still needed, and has `take` reclaim the
// victims in order until it is covered; `take` returns what a victim gave
// back, and each one that gave something raises the inflation to its
// priority (RaiseReclaimInflation). A selection that cannot cover what is
// still needed takes nothing (with `partial`, whatever it has). A victim
// that gives back less than it counted (held, or gone meanwhile) leaves
// the round short: the next one, at most kReclaimRounds in all, selects for
// the rest without any victim tried before. So a reclaim takes all it was
// asked for or nothing, but for what earlier rounds took before a victim
// failed, which stays taken (nothing reclaimed comes back): it then ends
// short of `needed`, and its caller, which compares what it freed with
// what it asked for, waits or refuses as for nothing. With `plan_charge`,
// each round offers the plans and graphs not tried before only up to what
// it returns (LimitPlansToCharge), and once a round's plan and graph
// victims gave back nothing together (their charge moves in whole extents,
// and none was crossed) later rounds offer none of them, so the rest comes
// from the other kinds (RE-155).
inline constexpr int kReclaimRounds = 4;
struct ReclaimRun {
  std::uint64_t freed = 0;
  // RunDeferredReclaim's: what the victims deferred to the caller count for.
  std::uint64_t deferred = 0;
  bool short_of_need = false;  // a selection could not cover what was still needed
};
using GatherReclaim = std::function<void(std::vector<ReclaimCandidate>& out, double& below)>;
using TakeReclaim = std::function<std::uint64_t(const ReclaimCandidate& victim)>;
// Consecutive selected idle-weight victims may be evicted in one owner call.
// `freed` has the same size, initially zero: publish each victim's actual
// completed release (at most its bytes), including releases before a failure.
using TakeWeightBatch =
    std::function<void(std::span<const ReclaimCandidate> victims, std::span<std::uint64_t> freed)>;
// What plans and graphs can give back now (LimitPlansToCharge's `charged`),
// asked before each round's selection.
using PlanCharge = std::function<std::uint64_t()>;
// Told each round's selection (its candidates and SelectReclaim's plan for
// them) before any of it is taken: the eviction explanations (M6 D1,
// reclaim_explain.h) record why each victim was chosen. Never changes the
// selection.
using ReclaimSelected =
    std::function<void(std::span<const ReclaimCandidate> candidates, const ReclaimPlan& plan)>;
ReclaimRun RunReclaim(std::uint64_t needed, bool partial, const GatherReclaim& gather,
                      const TakeReclaim& take, const TakeWeightBatch& weights = {},
                      const ReclaimSelected& selected = {}, const PlanCharge& plan_charge = {});

// A swap's reclaim (Server::MakeRoomForSwap): RunReclaim's rounds, all of
// it or nothing, but each idle-weight victim is deferred to the swap, which
// evicts it with its own outgoing extents: `defer` records it with its
// priority and returns what it counts for (run.deferred), never taking it
// here. While the taken and deferred victims do not cover `needed` (a plan
// or graph whose charge moved less than it counted, held, or gone
// meanwhile), the next round, without any victim tried before, selects for
// the rest (RE-155: one round alone ended with the room short and the
// weights untried, so the swap was refused).
using DeferReclaim = std::function<std::uint64_t(const ReclaimCandidate& victim, double priority)>;
ReclaimRun RunDeferredReclaim(std::uint64_t needed, const GatherReclaim& gather,
                              const TakeReclaim& take, const DeferReclaim& defer,
                              const ReclaimSelected& selected = {},
                              const PlanCharge& plan_charge = {});

// Takes out of `candidates` the plans and graphs whose taking would free no
// room (RE-155). Plans and graphs give the budget back only what their
// host charge holds past the node's floor (`charged`,
// engine::PagedNode::host_reclaimable: inside a host charge's ask, the
// charge it would need): below the floor they are paid outside the budget
// (the start sets the floor apart), so once the charge is gone, taking
// more of them only destroys them. In reclaim order the plans and graphs
// are counted against `charged`: a plan and its own graphs' candidate once
// (a graph after its plan counts no more than the plan did), a shared
// program's bytes (freed with its group's last member) with the group's
// last member; those after it is used up are dropped, and the one that
// crosses it counts only what is left. Other kinds and held candidates
// are left as they are.
void LimitPlansToCharge(std::vector<ReclaimCandidate>& candidates, std::uint64_t charged);

// Takes the running model's in-use floor out of `candidates`: its most
// recently used plans with their graphs, newest first, while their bytes
// (a plan's own and its graphs', as the floor counts them) stay within
// `floor_bytes` (its working set's plans and graphs,
// Served::plan_floor_bytes, which the start sets apart outside the budget
// as the node's host floor). Its next step then finds them, so no reclaim
// (a capacity refusal's, a swap's, pressure from outside) has it plan and
// capture them again at once; and nothing it keeps lies inside the budget,
// so the conversation state room the start reported can always take back
// what plans and graphs were charged there (F63). What a step under way
// uses never is a victim (engine/plan_account.h, PlanStep, PlanHold): its
// plans come `held`, and count against the floor first, so the floor
// keeps no more than its bytes in total, held and kept together (F67). A floor of 0
// keeps nothing. With `owner`, only that running model's plans count toward
// (and are kept by) its floor, so each of several running models (M6 P4b's
// lanes) keeps its own floor however the others' plans' ages compare.
void ProtectFloor(std::vector<ReclaimCandidate>& candidates, std::uint64_t floor_bytes,
                  std::optional<std::uint32_t> owner = std::nullopt);

}  // namespace llmp::memory

#endif  // LLMP_MEMORY_RECLAIM_H_
