// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_SPEED_POLICY_H_
#define LLMP_EXECUTION_SPEED_POLICY_H_

namespace llmp::execution {

// The rule every speed-only feature's choice follows (AGENTS.md rule 11, "a
// speed-only feature must win where it runs"; docs/engine-components.md,
// "The speed policy"): a feature (speculation, a fast path, a joined form)
// runs where its measured gain over the better baseline is at least kWin,
// and the baseline runs elsewhere. The gain is the feature's expected work a
// unit over its measured cost a unit, from the engine's own counts and
// calibration (shape, batch width, acceptance), never a per-model or
// per-family switch.
//
// A choice that follows a moving estimate keeps a preference past kWin and
// takes one up only past kEnter, so an estimate that wanders near kWin does
// not flap; the feature never stays preferred below kWin.
struct SpeedPolicy {
  static constexpr double kWin = 1.05;
  static constexpr double kEnter = kWin * 1.03;

  // Whether a feature measured at `gain` (its work over its cost, both
  // against the baseline's) is preferred, given whether it is now.
  static constexpr bool Prefers(double gain, bool preferred) {
    return preferred ? gain >= kWin : gain >= kEnter;
  }
};

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_SPEED_POLICY_H_
