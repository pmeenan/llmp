// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "scheduler/cohort_schedule.h"

#include <cstddef>
#include <optional>
#include <span>

namespace llmp::scheduler {

ScheduleChoice NextCohortUnit(std::span<const ScheduledMember> members,
                              double starvation_bound_seconds) {
  using Stage = ScheduledMember::Stage;
  bool generating = false;
  bool due = false;
  std::optional<std::size_t> shortest;
  std::optional<std::size_t> aged;
  for (std::size_t i = 0; i < members.size(); ++i) {
    const ScheduledMember& m = members[i];
    if (m.stage == Stage::kGeneration) {
      generating = true;
      due = due || m.waited_seconds >= starvation_bound_seconds;
      continue;
    }
    const auto older = [&](std::optional<std::size_t> other) {
      return !other || m.admitted < members[*other].admitted;
    };
    if (!shortest || m.remaining < members[*shortest].remaining ||
        (m.remaining == members[*shortest].remaining && older(shortest))) {
      shortest = i;
    }
    if (m.waited_seconds >= starvation_bound_seconds &&
        (!aged || m.waited_seconds > members[*aged].waited_seconds ||
         (m.waited_seconds == members[*aged].waited_seconds && older(aged)))) {
      aged = i;
    }
  }
  if (generating && (due || !shortest)) {
    return {.decode = true, .prompt = std::nullopt};
  }
  // A started prompt about to finish goes before an aged one.
  const bool finishing = shortest && members[*shortest].finishing;
  return {.decode = false, .prompt = aged && !finishing ? aged : shortest};
}

CohortGate GateCohortUnit(std::span<const GatedMember> members, bool resident) {
  bool device = false;
  for (const GatedMember& m : members) {
    if (m.output && !m.paused) return CohortGate::kOutput;
    device = device || m.device;
  }
  if (!device) return CohortGate::kPaused;
  return resident ? CohortGate::kSchedule : CohortGate::kSwap;
}

}  // namespace llmp::scheduler
