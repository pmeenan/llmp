// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Which unit a cooperative chat cohort runs next (docs/runtime-serving.md,
// "The chat route"): a prompt unit of one member, or a decode wave of every
// generating member. Vendor-free and host-only, so the CPU tests drive it;
// service_cohort.cc keeps the counters and applies the choice.
//
// - Prompts: the one with the fewest prompt tokens left to prefill (after
//   what its conversation can reuse) goes next, the oldest of equals, so a
//   short prompt is not held behind a long one that arrived first, and
//   prompts of equal length finish one after another instead of all at the
//   end. A prompt passed over while other units ran goes next once its
//   calibrated wait time reaches the starvation bound (starvation_bound_seconds,
//   the one that waited longest, then the oldest), so a long prompt is not
//   starved while other members cycle short ones, unless the shortest is a
//   started prompt about to finish (kPromptFinishRows).
// - Decode: a generating member waits within the same calibrated starvation
//   bound (default 60 s; D-102); once reached, a wave of every generating
//   member runs before the next prompt unit, avoiding interruption after
//   single short prompt units and maximizing aggregate completion.

#ifndef LLMP_SCHEDULER_COHORT_SCHEDULE_H_
#define LLMP_SCHEDULER_COHORT_SCHEDULE_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace llmp::scheduler {

// Calibrated unit time (seconds) concurrent requests wait on a resident model
// before throughput-first batching yields to them (D-102, 2026-10-20).
inline constexpr double kDefaultStarvationBoundSeconds = 60.0;
// A prompt waits for at most this many other prompt units (legacy count bound).
inline constexpr std::uint32_t kPromptAgeUnits = 12;
// A started prompt with at most this many tokens left goes before an aged
// one: finishing it costs little and gives its first token.
inline constexpr std::uint32_t kPromptFinishRows = 256;

// One runnable cohort member, as the schedule sees it.
struct ScheduledMember {
  enum class Stage : std::uint8_t { kPrompt, kGeneration };
  Stage stage = Stage::kPrompt;
  std::uint64_t admitted = 0;   // admission order: smaller is older
  std::uint32_t remaining = 0;  // a prompt's tokens left to prefill
  std::uint32_t passed = 0;     // a prompt's: other prompt units since its own last
  std::uint32_t waited = 0;     // a generation's: prompt units since its last wave
  // Calibrated unit time (seconds) this member's next unit has waited
  // while other units ran on the resident model (D-102, 2026-10-20).
  double waited_seconds = 0.0;
  // A prompt's: started (its reuse settled) with at most kPromptFinishRows
  // tokens left.
  bool finishing = false;
};

struct ScheduleChoice {
  bool decode = false;                // a wave of every generating member
  std::optional<std::size_t> prompt;  // else this member's next prompt unit
};

// The next unit for `members` (runnable members only); neither a wave nor a
// prompt when there is none.
ScheduleChoice NextCohortUnit(std::span<const ScheduledMember> members,
                              double starvation_bound_seconds = kDefaultStarvationBoundSeconds);

// What a cohort member needs before its next unit, as the gate below sees it.
struct GatedMember {
  // Accepted output not yet delivered (an output-only continuation, a paused
  // parser or unread tokens, or a generation done): host-only work.
  bool output = false;
  // A prompt or a generation still to run on the model (resident) now: a
  // generation whose client is behind waits at its completed step, so its
  // caller does not count it until that client reads.
  bool device = false;
  bool paused = false;  // its client is behind (backpressure)
};
enum class CohortGate : std::uint8_t {
  kOutput,    // drain the members with output whose clients read
  kSwap,      // make the cohort's model resident
  kSchedule,  // NextCohortUnit chooses among the device work
  kPaused,    // every member waits for its client
};
// Before the schedule: delivering output that is already generated needs
// neither residency nor the device, so it goes first, and a member that only
// needs its output delivered never makes the cohort swap (with its client
// behind, the cohort waits for it). A swap only when a member needs device
// work and the model is not `resident`.
CohortGate GateCohortUnit(std::span<const GatedMember> members, bool resident);

// ------------------------------------------------------ concurrent lanes

// One lane's next unit (M6 P4b, P4c: each co-resident model's cohort its own
// lane), as the lane choice below sees it.
struct LaneUnit {
  bool waits = false;    // only a media fit or its readers: no work now
  bool media = false;    // of those, it waits on a media fit
  bool swap = false;     // its model's activation (runs alone)
  bool prefill = false;  // a prompt chunk: compute-bound, runs alone
  bool output = false;   // host-only: delivers output already generated
  // Its expected time at its model's calibrated floors (a prefill's: its
  // rows over the model's measured prefill speed, M6 P4d).
  double expected_seconds = 0;
  // A prefill's: the admission order (smaller is older; one count across
  // lanes) of its lane's oldest member still waiting for a prompt unit
  // (M6 P4e).
  std::uint64_t admitted = 0;
  // Its runnable members' longest wait (seconds): each member's
  // ScheduledMember::waited_seconds, the cohort's calibrated accounting, to
  // which other lanes' units add as its own peers' do (M6 P4e; not wall
  // time since the lane last ran; D-102).
  double waited_seconds = 0;
};
// The lanes whose units the next unit runs, in lane order: several
// overlapped (each lane's step in flight beside the others'), or one.
struct LaneChoice {
  std::vector<std::size_t> lanes;
  bool overlapped = false;
};
// Lanes exist only with ServingOptions::overlapped_lanes on. The order across
// lanes is the order within one cohort (NextCohortUnit), with lanes in place
// of members (M6 P4e):
// - A lane whose unit is a swap runs alone first (an activation, once as its
//   lane forms).
// - A lane that waited past the starvation bound (its waited_seconds, in
//   calibrated unit time) runs next, the one that waited longest (the first
//   in rotation order of equals): a prefill alone, a decode step overlapped
//   with every other lane that decodes.
// - Prompts before decode steps: while any lane's unit is a prefill, one
//   prefill runs alone (compute-bound, it gained nothing beside another lane
//   and delayed both models' first tokens; M6 P4c, GB10), the lane whose
//   oldest waiting prompt was admitted first (then the shortest, then
//   rotation order). So the first-arriving model's prompts all run before a
//   later model's, as time-slicing would run them, and the later model's
//   prompts run before the first's decode, not after its whole cohort. A
//   lane that only delivers output (host-only: its tokens are generated
//   already) goes before another lane's prefill.
// - Otherwise every lane that decodes (a decode step or output) runs in one
//   overlapped unit when there are two or more, else the one alone.
// With no lane with work, the first in rotation order (from `start`, the
// lane after the one that ran last) that waits on a media fit, else the
// rotation's first.
LaneChoice ChooseLanes(std::span<const LaneUnit> lanes, std::size_t start,
                       double starvation_bound_seconds = kDefaultStarvationBoundSeconds);

// ------------------------------------------------ compatible group batching

// One candidate request competing for admission into a batched execution cohort
// (LLM, Clef prefill-only decisions, image/video diffusion; docs/plan.md:1924-1934).
struct BatchCandidate {
  std::uint64_t id = 0;
  std::uint64_t admitted = 0;  // admission order: smaller is older
  std::uint64_t compatibility_group =
      0;  // e.g. (width << 32) | (height << 16) | (edit_count << 1) | guidance_active
  std::uint64_t prefix_hash =
      0;  // optional shared-prefix key for copy-on-fork agent branches; 0 if none
  std::uint32_t prefix_tokens = 0;
  std::uint64_t memory_bytes = 0;  // state memory required to admit this request
  double waited_seconds = 0.0;     // calibrated wait time since admission or last unit
};

struct CompatibleGroupSelection {
  std::uint64_t compatibility_group = 0;
  std::vector<std::size_t> selected_indices;
  std::optional<std::size_t> fork_leader_index;
  std::uint64_t total_memory_bytes = 0;
  bool aged_preemption = false;
};

// Selects an admitted cohort group from candidates sharing the same compatibility_group,
// honoring memory_budget_bytes and max_batch_size, with starvation-bounded aging to
// prevent continuous arrivals of one size or decision head starving others.
CompatibleGroupSelection SelectCompatibleCohortGroup(
    std::span<const BatchCandidate> candidates, std::size_t max_batch_size,
    std::uint64_t memory_budget_bytes,
    double starvation_bound_seconds = kDefaultStarvationBoundSeconds);

// --------------------------------------------------------- copy-on-fork plan

struct CopyOnForkPlan {
  std::uint64_t naive_prefill_rows = 0;
  std::uint64_t forked_prefill_rows = 0;
  std::uint32_t forked_branches = 0;
};

// Computes prompt prefill row savings when parallel agent branches share a common prefix.
CopyOnForkPlan ComputeCopyOnForkPrefillRows(std::span<const BatchCandidate> branch_requests,
                                            std::span<const std::uint32_t> prompt_tokens);

// ------------------------------------------------- agent workload simulation

struct AgentWorkloadMetrics {
  double total_completion_seconds = 0.0;
  double worst_prompt_wait_seconds = 0.0;
  double worst_inter_token_gap_seconds = 0.0;
  std::uint32_t prefill_units = 0;
  std::uint32_t standalone_decode_waves = 0;
  std::uint32_t mixed_causal_waves = 0;
};

// Simulates completion of an agent workload (C2/C4 multi-request scenarios) comparing
// legacy unit-count scheduling against M3.5 throughput-first starvation-bounded scheduling
// (with and without mixed causal waves).
AgentWorkloadMetrics SimulateAgentWorkload(
    std::span<const ScheduledMember> initial_members, std::uint32_t generate_tokens_per_member,
    std::uint32_t chunk_rows, double prefill_ms_per_token, double decode_wave_ms,
    bool causal_mixed_waves, bool legacy_unit_count_schedule,
    double starvation_bound_seconds = kDefaultStarvationBoundSeconds);

}  // namespace llmp::scheduler

#endif  // LLMP_SCHEDULER_COHORT_SCHEDULE_H_
