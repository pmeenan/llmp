// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_SCHEDULER_SWITCHING_POLICY_H_
#define LLMP_SCHEDULER_SWITCHING_POLICY_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

namespace llmp::scheduler {

// A request's class (D-042): interactive by default; background when its
// client says so (D-045's advisory request class).
enum class RequestClass : std::uint8_t { kBackground, kInteractive };

// The switching policies (D-069; docs/runtime-serving.md, "Switching
// policies"): when running work pauses, at a completed boundary, for work
// that waits.
//   priority-aware (the default): an interactive waiter pauses background
//     work after the minimum run; work of one class time-slices at the
//     quantum (the owner's 2026-10-03 amendment of D-069, which replaced
//     same-class run-to-completion); a background waiter pauses interactive
//     work only by the starvation bound;
//   run-to-completion: nothing pauses but by the starvation bound;
//   time-slicing: any waiter pauses the running work after the quantum.
enum class SwitchingPolicy : std::uint8_t { kPriorityAware, kRunToCompletion, kTimeSlicing };

// One switching rule for every consumer: the M2 admission model
// (admission.h, in logical ticks) and the runtime's model turns
// (cohort_policy.h, in steady-clock time). Pure: no clock, queue or state.
//
// Guards, under every policy (D-069): no pause before the minimum run, and
// a request already paused pause_cap times is not paused again by the
// policy. A waiter that has waited the starvation bound pauses the running
// work whatever the policy and the cap (rule 11: the bound wins under every
// policy and setting; it reorders, it never refuses or cancels); the
// configuration keeps the minimum run within the bound. Times are measured
// from the start of the running work's turn.
template <typename Time>
struct SwitchingRules {
  SwitchingPolicy policy = SwitchingPolicy::kPriorityAware;
  // Time-slicing's quantum, and priority-aware's between requests of one
  // class. None: those never pause (M2's run-to-completion between peers).
  std::optional<Time> quantum{};
  Time minimum_run{};
  std::uint32_t pause_cap = 0;             // 0: no cap
  std::optional<Time> starvation_bound{};  // none: no bound

  // Whether the policy may pause a request paused `pauses` times (the cap;
  // the starvation bound pauses it regardless, StarvedAt).
  bool MayPause(std::uint32_t pauses) const { return pause_cap == 0 || pauses < pause_cap; }

  // When a waiter that began waiting `since` into the turn has waited the
  // starvation bound; none: no bound. The bound wins over the minimum run
  // too (the configuration keeps that within the bound).
  std::optional<Time> StarvedAt(Time since) const {
    if (!starvation_bound) {
      return std::nullopt;
    }
    return Add(since, *starvation_bound);
  }

  // How long work of class `running`, already paused `pauses` times, runs
  // into its turn before it pauses for a waiter of class `waiting` that
  // began waiting `since` into that turn (zero if before it); none: never.
  // At its cap only the starvation bound pauses it.
  std::optional<Time> PauseAt(RequestClass running, RequestClass waiting, Time since,
                              std::uint32_t pauses = 0) const {
    std::optional<Time> at;
    if (MayPause(pauses)) {
      switch (policy) {
        case SwitchingPolicy::kRunToCompletion:
          break;
        case SwitchingPolicy::kTimeSlicing:
          at = quantum;
          break;
        case SwitchingPolicy::kPriorityAware:
          if (waiting > running) {
            at = Time{};
          } else if (waiting == running) {
            at = quantum;
          }
          break;
      }
      if (at) {
        at = std::max(*at, minimum_run);
      }
    }
    if (const std::optional<Time> starved = StarvedAt(since)) {
      at = at ? std::min(*at, *starved) : starved;
    }
    return at;
  }

 private:
  // Saturating: neither operand is negative.
  static Time Add(Time a, Time b) {
    const Time most = [] {
      if constexpr (std::is_arithmetic_v<Time>) {
        return std::numeric_limits<Time>::max();
      } else {
        return Time::max();
      }
    }();
    return a > most - b ? most : a + b;
  }
};

}  // namespace llmp::scheduler

#endif  // LLMP_SCHEDULER_SWITCHING_POLICY_H_
