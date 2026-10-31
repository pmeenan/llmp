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

}  // namespace llmp::scheduler

#endif  // LLMP_SCHEDULER_COHORT_SCHEDULE_H_
