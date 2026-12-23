// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/adaptive_wave_mode.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "execution/speed_policy.h"

namespace {

using llmp::execution::AdaptiveWaveMode;
using llmp::execution::SpeedPolicy;
using Mode = AdaptiveWaveMode::Mode;

// Costs by width from 1, like a measured DeepSeek + DSpark calibration: a
// lone draft-verify step costs 1.4 plain steps; a draft-verify wave about
// 1.9, 2.2 and 2.9 plain waves at widths 2, 3 and 4.
constexpr AdaptiveWaveMode::Costs kCost = {0, 1.40, 1.94, 2.21, 2.90};

// `waves` waves of `width`: a draft-verify wave commits `kept` tokens a
// request, a plain one one. Returns how many ran plain.
std::uint32_t RunWaves(AdaptiveWaveMode& policy, std::uint32_t width, std::uint32_t waves,
                       std::uint32_t kept, bool sampling = false) {
  std::uint32_t plain = 0;
  for (std::uint32_t i = 0; i < waves; ++i) {
    const Mode m = policy.Choose(width, sampling);
    plain += m == Mode::kPlain ? 1 : 0;
    policy.Observe(width, m, kept * width, width, sampling);
  }
  return plain;
}

TEST(SpeedPolicyTest, AFeatureRunsOnlyPastItsWinAndTakesItUpPastTheMargin) {
  EXPECT_FALSE(SpeedPolicy::Prefers(1.049, true));
  EXPECT_TRUE(SpeedPolicy::Prefers(1.05, true));
  EXPECT_FALSE(SpeedPolicy::Prefers(1.07, false));
  EXPECT_TRUE(SpeedPolicy::Prefers(1.09, false));
}

TEST(AdaptiveWaveModeTest, ALoneRequestFallsBackToPlainAndAnUnmeasuredWidthSpeculates) {
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 1, 8, 1);  // acceptance nil
  RunWaves(policy, 4, 8, 1);
  EXPECT_EQ(policy.Choose(1), Mode::kPlain);
  EXPECT_EQ(policy.Choose(4), Mode::kPlain);
  EXPECT_EQ(policy.Choose(3), Mode::kSpeculative);  // no waves of its own yet
  AdaptiveWaveMode uncalibrated;
  EXPECT_EQ(uncalibrated.Choose(5), Mode::kSpeculative);  // no width costed: measured first
  RunWaves(uncalibrated, 4, 8, 1);
  EXPECT_EQ(uncalibrated.Choose(4), Mode::kSpeculative);
  // Its first measured cost takes effect at once; a cost in force stays.
  uncalibrated.Calibrate(4, 2.9);
  EXPECT_EQ(uncalibrated.Choose(4), Mode::kPlain);
  uncalibrated.Calibrate(4, 0.5);
  EXPECT_EQ(uncalibrated.cost(4), 2.9);
  EXPECT_EQ(uncalibrated.Choose(4), Mode::kPlain);
}

TEST(AdaptiveWaveModeTest, SpeculatesOnlyWhereItWinsByTheMargin) {
  // 2 tokens a request: 2 / 1.94 = 1.03 at width 2, short of 1.05, so plain
  // there; 2 / 1.40 = 1.43 alone, so a lone request speculates.
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 2, 8, 2);
  RunWaves(policy, 1, 8, 2);
  EXPECT_EQ(policy.Choose(2), Mode::kPlain);
  EXPECT_EQ(policy.Choose(1), Mode::kSpeculative);
  // Three tokens a request: past 2.9 by 1.03 only, so plain at width 4;
  // past widths 2 and 3 by more than 1.05.
  AdaptiveWaveMode three(kCost);
  for (const std::uint32_t width : {2U, 3U, 4U}) {
    RunWaves(three, width, 8, 3);
    EXPECT_NEAR(three.kept(width), 3.0, 1e-9);
  }
  EXPECT_EQ(three.Choose(2), Mode::kSpeculative);
  EXPECT_EQ(three.Choose(3), Mode::kSpeculative);
  EXPECT_EQ(three.Choose(4), Mode::kPlain);
  // A width decides only after three of its own waves.
  AdaptiveWaveMode early(kCost);
  RunWaves(early, 4, 2, 1);
  EXPECT_EQ(early.Choose(4), Mode::kSpeculative);
  RunWaves(early, 4, 1, 1);
  EXPECT_EQ(early.Choose(4), Mode::kPlain);
}

TEST(AdaptiveWaveModeTest, AnEstimateNearTheWinDoesNotFlap) {
  // At width 2 (cost 100): kept 106 is 1.06x, kept 107 is 1.07x: below the
  // 1.0815 needed to take speculation up, above the 1.05 that keeps it.
  constexpr AdaptiveWaveMode::Costs cost = {0, 0, 100.0};
  AdaptiveWaveMode policy(cost);
  for (int i = 0; i < 60; ++i) policy.Observe(2, Mode::kSpeculative, 212, 2);  // 106
  EXPECT_EQ(policy.Choose(2), Mode::kSpeculative);  // kept since the start
  for (int i = 0; i < 60; ++i) policy.Observe(2, Mode::kSpeculative, 200, 2);  // 100
  EXPECT_EQ(policy.Choose(2), Mode::kPlain);
  for (int i = 0; i < 60; ++i) policy.Observe(2, Mode::kSpeculative, 214, 2);  // 107
  EXPECT_EQ(policy.Choose(2), Mode::kPlain);
  for (int i = 0; i < 60; ++i) policy.Observe(2, Mode::kSpeculative, 220, 2);  // 110
  EXPECT_EQ(policy.Choose(2), Mode::kSpeculative);
}

TEST(AdaptiveWaveModeTest, SamplingKeepsItsOwnAverageAndCostAndAForcedFormTakesEveryWave) {
  AdaptiveWaveMode policy(kCost);
  // Sampled waves' costs start unmeasured (0): speculate until measured.
  EXPECT_EQ(policy.cost(4, /*sampling=*/true), 0.0);
  RunWaves(policy, 4, 8, 4);                     // greedy: 4 a request
  RunWaves(policy, 4, 8, 1, /*sampling=*/true);  // sampled: none accepted
  EXPECT_EQ(policy.Choose(4, /*sampling=*/true), Mode::kSpeculative);
  policy.Calibrate(4, 2.9, /*sampling=*/true);
  EXPECT_EQ(policy.cost(4, true), 2.9);
  EXPECT_EQ(policy.cost(4), 2.9);  // the greedy cost is its own: kCost[4]
  EXPECT_EQ(policy.Choose(4), Mode::kSpeculative);
  EXPECT_EQ(policy.Choose(4, /*sampling=*/true), Mode::kPlain);
  EXPECT_NEAR(policy.kept(4, true), 1.0, 1e-9);
  EXPECT_NEAR(policy.kept(4), 4.0, 1e-9);
  // A sampled cost in force stays, and the greedy table is untouched.
  policy.Calibrate(4, 0.5, true);
  EXPECT_EQ(policy.cost(4, true), 2.9);
  policy.Calibrate(5, 3.0, true);
  EXPECT_EQ(policy.cost(5, true), 3.0);
  EXPECT_EQ(policy.cost(5), 0.0);

  // A forced form takes every wave of two or more; a lone request follows
  // its cost either way.
  AdaptiveWaveMode plain(kCost, AdaptiveWaveMode::Force::kPlain);
  for (int i = 0; i < 4; ++i) plain.Observe(1, Mode::kSpeculative, 2, 1);  // 2 / 1.40
  EXPECT_EQ(plain.Choose(2), Mode::kPlain);
  EXPECT_EQ(plain.Choose(1), Mode::kSpeculative);
  AdaptiveWaveMode spec(kCost, AdaptiveWaveMode::Force::kSpeculative);
  RunWaves(spec, 4, 8, 1);
  for (int i = 0; i < 4; ++i) spec.Observe(1, Mode::kSpeculative, 1, 1);  // 1 / 1.40
  EXPECT_EQ(spec.Choose(4), Mode::kSpeculative);
  EXPECT_EQ(spec.Choose(2), Mode::kSpeculative);
  EXPECT_EQ(spec.Choose(1), Mode::kPlain);
}

TEST(AdaptiveWaveModeTest, ProbesThatConfirmPlainBackOff) {
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 3, 1);  // low acceptance: plain preferred from here
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  // Each probe pair that confirms plain doubles the next interval: probes
  // after 64, 128, 256, 512 and then every 1,024 plain waves.
  std::vector<std::uint32_t> gaps;
  std::uint32_t since = 0;
  for (std::uint32_t i = 0; i < 64 + 128 + 256 + 512 + 2 * 1024 + 20; ++i) {
    const Mode m = policy.Choose(4);
    if (m == Mode::kSpeculative) {
      if (since != 0) gaps.push_back(since);
      since = 0;
      policy.Observe(4, m, 4, 4);  // one token a request
    } else {
      ++since;
      policy.Observe(4, m);
    }
  }
  ASSERT_EQ(gaps.size(), 6U);
  EXPECT_EQ(gaps[0], 64U);
  EXPECT_EQ(std::vector<std::uint32_t>(gaps.begin() + 1, gaps.end()),
            (std::vector<std::uint32_t>{128, 256, 512, 1024, 1024}));
  // A probe that finds speculation winning starts the interval over.
  for (int i = 0; i < 2000 && policy.Choose(4) == Mode::kPlain; ++i)
    policy.Observe(4, Mode::kPlain);
  for (int i = 0; i < 40; ++i) policy.Observe(4, Mode::kSpeculative, 24, 4);
  ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
  for (int i = 0; i < 100 && policy.Choose(4) == Mode::kSpeculative; ++i)
    policy.Observe(4, Mode::kSpeculative, 4, 4);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  std::uint32_t plain = 0;
  while (policy.Choose(4) == Mode::kPlain && plain < 2000) {
    policy.Observe(4, Mode::kPlain);
    ++plain;
  }
  EXPECT_EQ(plain, 64U);
}

TEST(AdaptiveWaveModeTest, TheProbeClockRunsOnlyWhilePlainIsChosen) {
  AdaptiveWaveMode policy(kCost);
  // Plain waves while speculation is preferred (a calibration's exploration,
  // a reply's last wave) start no probe.
  RunWaves(policy, 4, 8, 5);
  for (int i = 0; i < 200; ++i) policy.Observe(4, Mode::kPlain);
  ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
  EXPECT_FALSE(policy.probing(4));
  // Acceptance falls; the first probe comes a full interval after plain is
  // preferred.
  for (int i = 0; i < 40 && policy.Choose(4) == Mode::kSpeculative; ++i)
    policy.Observe(4, Mode::kSpeculative, 4, 4);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  std::uint32_t plain = 0;
  while (policy.Choose(4) == Mode::kPlain && plain < 2000) {
    policy.Observe(4, Mode::kPlain);
    ++plain;
  }
  EXPECT_EQ(plain, 64U);
  EXPECT_TRUE(policy.probing(4));
}

TEST(AdaptiveWaveModeTest, AProbePairsMeasuredLossLengthensTheInterval) {
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 8, 1);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  for (int i = 0; i < 64; ++i) policy.Observe(4, Mode::kPlain);
  // Each probe wave takes seven plain waves' time (a drafter's catch-up,
  // 4.1 past its cost of 2.9) and keeps one token: the pair lost 12 waves,
  // so the next probe waits until they are at most 1% of plain's time
  // (1,200 waves, capped 1,024).
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
    policy.Observe(4, Mode::kSpeculative, 4, 4);
    policy.ChargeProbe(4, 7.0);
  }
  std::uint32_t plain = 0;
  while (policy.Choose(4) == Mode::kPlain && plain < 4000) {
    policy.Observe(4, Mode::kPlain);
    ++plain;
  }
  EXPECT_EQ(plain, 1024U);
  EXPECT_NEAR(policy.probe_charge(4), 4.1, 1e-9);
  // A probe at its cost (no catch-up) that keeps 2.5 tokens a request lost
  // 0.8 waves: the doubling (128) is already longer than 1% needs.
  AdaptiveWaveMode cheap(kCost);
  RunWaves(cheap, 4, 8, 1);
  for (int i = 0; i < 64; ++i) cheap.Observe(4, Mode::kPlain);
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(cheap.Choose(4), Mode::kSpeculative);
    cheap.Observe(4, Mode::kSpeculative, 10, 4);
    cheap.ChargeProbe(4, 2.9);
  }
  plain = 0;
  while (cheap.Choose(4) == Mode::kPlain && plain < 4000) {
    cheap.Observe(4, Mode::kPlain);
    ++plain;
  }
  EXPECT_EQ(plain, 128U);
}

TEST(AdaptiveWaveModeTest, LeavingSpeculationAfterAMeasuredCatchUpWaitsItsShare) {
  // An average near the line (DeepSeek V4's width 4, SpeedPolicy-1's gate):
  // a probe pair that pays a measured catch-up takes speculation up again,
  // the average falls back under the win, and plain is chosen again. The
  // next probe pays the catch-up again, so it waits until that loss is at
  // most 1% of plain's time, not the base 64 waves.
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 8, 1);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  for (int i = 0; i < 64; ++i) policy.Observe(4, Mode::kPlain);
  // The pair's first wave keeps six tokens a request and takes seven plain
  // waves' time (4.1 past its cost): speculation is preferred again, the
  // pair ends there, and its catch-up is charged over the pair's two waves.
  ASSERT_TRUE(policy.probing(4));
  policy.Observe(4, Mode::kSpeculative, 24, 4);
  policy.ChargeProbe(4, 7.0);
  ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
  EXPECT_FALSE(policy.probing(4));
  EXPECT_NEAR(policy.probe_charge(4), 2.05, 1e-9);
  int stint = 0;
  while (policy.Choose(4) == Mode::kSpeculative && stint < 400) {
    policy.Observe(4, Mode::kSpeculative, 8, 4);  // two tokens a request
    ++stint;
  }
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  // The next pair would lose 2 x (2.9 + 2.05) less twice the latest
  // counted waves' mean (the slow average leaves just under the win): the
  // three explored at one, the probe's six, the stint's two each.
  ASSERT_LE(stint, 4);
  const double recent = (3.0 + 6.0 + (2.0 * stint)) / (4 + stint);
  const double lost = 2 * (2.90 + 2.05) - (2 * recent);
  const auto expected = static_cast<std::uint32_t>(std::ceil((lost / 0.01) - 1e-6));
  ASSERT_GT(expected, 64U);
  std::uint32_t plain = 0;
  while (policy.Choose(4) == Mode::kPlain && plain < 4000) {
    policy.Observe(4, Mode::kPlain);
    ++plain;
  }
  EXPECT_EQ(plain, std::min<std::uint32_t>(expected, 1024));
  // With no charge measured (no timed probe), leaving starts at 64:
  // ProbesThatConfirmPlainBackOff.
}

TEST(AdaptiveWaveModeTest, ARecordedChargeHoldsUntilTheServicesOwnFirstPair) {
  // A calibrated service starts with the record's charge: leaving
  // speculation already waits for the interval that bounds a probe's loss
  // (an uncharged one probes after 64 plain waves).
  AdaptiveWaveMode fresh(kCost);
  RunWaves(fresh, 4, 8, 1);
  ASSERT_EQ(fresh.Choose(4), Mode::kPlain);
  EXPECT_EQ(fresh.probe_every(4), 64U);
  AdaptiveWaveMode policy(kCost);
  policy.RecordedCharge(4, 1.1);
  EXPECT_NEAR(policy.probe_charge(4), 1.1, 1e-12);
  EXPECT_FALSE(policy.charge_measured(4));
  RunWaves(policy, 4, 8, 1);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  // 2 x (2.90 + 1.1) less the two tokens the pair would keep: 6 waves, 1%.
  const double lost = 2 * (2.90 + 1.1) - (2 * policy.kept(4));
  const auto expected = static_cast<std::uint32_t>(std::ceil((lost / 0.01) - 1e-6));
  ASSERT_GT(expected, 64U);
  EXPECT_EQ(policy.probe_every(4), std::min<std::uint32_t>(expected, 1024));
  std::uint32_t plain = 0;
  while (policy.Choose(4) == Mode::kPlain && plain < 4000) {
    policy.Observe(4, Mode::kPlain);
    ++plain;
  }
  EXPECT_GT(plain, 64U);
  // Its own first charged pair replaces the record, smaller here (a stale
  // record falls back to the service's measurement either way).
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(policy.probing(4));
    policy.Observe(4, Mode::kSpeculative, 4, 4);
    policy.ChargeProbe(4, 3.4);
  }
  EXPECT_NEAR(policy.probe_charge(4), 0.5, 1e-9);
  EXPECT_TRUE(policy.charge_measured(4));  // recorded from its first pair
  // A record arriving after the service measured its own is ignored.
  policy.RecordedCharge(4, 9.0);
  EXPECT_NEAR(policy.probe_charge(4), 0.5, 1e-9);
  // Out-of-range records are ignored; sampled waves keep their own.
  AdaptiveWaveMode odd(kCost);
  odd.RecordedCharge(4, -1.0);
  odd.RecordedCharge(9, 1.0);
  EXPECT_EQ(odd.probe_charge(4), 0.0);
  odd.RecordedCharge(4, 2.0);
  EXPECT_EQ(odd.probe_charge(4, /*sampling=*/true), 0.0);
}

// The charge is reported (to record) from the service's first charged pair,
// and follows later pairs as they raise it (SpeedPolicy-1 r7: a priming
// service with one cheap charged pair left the record without any).
TEST(AdaptiveWaveModeTest, AChargeIsReportedMeasuredFromItsFirstPair) {
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 8, 1);
  EXPECT_FALSE(policy.charge_measured(4));
  for (int pair = 0; pair < 3; ++pair) {
    while (!policy.probing(4)) policy.Observe(4, Mode::kPlain);
    for (int i = 0; i < 2; ++i) {
      policy.Observe(4, Mode::kSpeculative, 4, 4);
      policy.ChargeProbe(4, 3.9 + pair);
    }
    EXPECT_TRUE(policy.charge_measured(4));
    EXPECT_NEAR(policy.probe_charge(4), 1.0 + pair, 1e-9);
  }
  // A recorded charge is the record's own, not this service's measurement.
  AdaptiveWaveMode seeded(kCost);
  seeded.RecordedCharge(4, 2.0);
  EXPECT_FALSE(seeded.charge_measured(4));
}

// A width with no cost takes the nearest decided width's form (the wider
// first): a reply tail of a plain-preferred wave runs plain, not speculating
// blind; with no width decided, it speculates (and is measured).
TEST(AdaptiveWaveModeTest, AReplyTailTakesTheNearestWiderDecidedWidthsForm) {
  AdaptiveWaveMode::Costs costs{};
  costs[4] = 2.9;
  AdaptiveWaveMode policy(costs);
  EXPECT_EQ(policy.Choose(2), Mode::kSpeculative);  // nothing decided yet
  RunWaves(policy, 4, 2, 1);
  policy.Shaped(4, Mode::kSpeculative, 5, 1);
  EXPECT_EQ(policy.Choose(3), Mode::kSpeculative);  // width 4 still exploring
  RunWaves(policy, 4, 1, 1);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  EXPECT_EQ(policy.Choose(3), Mode::kPlain);  // a tail of the width-4 run
  policy.Shaped(3, Mode::kPlain, 6, 2);
  EXPECT_EQ(policy.Choose(3), Mode::kPlain);  // the whole tail, not its first wave
  policy.Shaped(3, Mode::kPlain, 6, 2);
  EXPECT_EQ(policy.Choose(3), Mode::kPlain);
  EXPECT_EQ(policy.Choose(2), Mode::kPlain);
  policy.Shaped(2, Mode::kPlain, 7, 3);
  EXPECT_EQ(policy.Choose(1), Mode::kPlain);
  EXPECT_EQ(policy.Choose(2, /*sampling=*/true), Mode::kSpeculative);  // its own track
  // Not a tail (the run ended, or a wider wave): an uncosted width
  // speculates (a lone request at long context is never measured).
  policy.Shaped(2, Mode::kPlain, 0, 3);
  EXPECT_EQ(policy.Choose(1), Mode::kSpeculative);
  EXPECT_EQ(policy.Choose(3), Mode::kSpeculative);
  EXPECT_EQ(policy.Choose(5), Mode::kSpeculative);
  // The nearest wider decided width: width 2 speculating decides width 1.
  costs[2] = 1.2;
  AdaptiveWaveMode near(costs);
  RunWaves(near, 4, 3, 1);
  RunWaves(near, 2, 3, 4);
  ASSERT_EQ(near.Choose(2), Mode::kSpeculative);
  near.Shaped(2, Mode::kSpeculative, 8, 4);
  EXPECT_EQ(near.Choose(1), Mode::kSpeculative);  // a new run: speculates
  near.Shaped(4, Mode::kPlain, 9, 5);
  EXPECT_EQ(near.Choose(3), Mode::kPlain);  // a reply of the width-4 run ended
  near.Shaped(3, Mode::kPlain, 10, 6);
  EXPECT_EQ(near.Choose(3), Mode::kPlain);        // and the tail holds
  EXPECT_EQ(near.Choose(1), Mode::kSpeculative);  // width 2 is nearer than 4
}

// A due probe waits for a run shape whose draft-verify graphs exist (two
// draft-verify waves beside it) and keeps no count while it waits, however
// long: it never runs at a shape without them (SpeedPolicy-1 r9).
TEST(AdaptiveWaveModeTest, AProbeWaitsForAShapeWithDraftVerifyGraphs) {
  AdaptiveWaveMode policy(kCost);
  constexpr std::uint64_t kA = 11, kB = 22, kMembers = 7;
  // A run that speculated three waves at its start, then plain at shape A.
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
    policy.Observe(4, Mode::kSpeculative, 4, 4);
    policy.Shaped(4, Mode::kSpeculative, 100U + static_cast<std::uint64_t>(i), kMembers);
  }
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  while (!policy.probing(4)) {
    policy.Observe(4, Mode::kPlain);
    policy.Shaped(4, Mode::kPlain, kA, kMembers);
  }
  EXPECT_TRUE(policy.ShapeKnown(4, kMembers));
  EXPECT_TRUE(policy.ProbeReady(4, kMembers));
  // The same requests at a new shape (a context past a read class): not
  // known; nor is a new run (other members) at shape A until it pairs.
  policy.Shaped(4, Mode::kPlain, kB, kMembers);
  EXPECT_FALSE(policy.ShapeKnown(4, kMembers));
  EXPECT_FALSE(policy.ProbeReady(4, kMembers));
  policy.Shaped(4, Mode::kPlain, kA, kMembers + 1);
  EXPECT_TRUE(policy.ShapeKnown(4, kMembers + 1));  // shape A's graphs exist, any run's
  // A wave about to start a new run is judged on no shape (not the old run's).
  EXPECT_FALSE(policy.ShapeKnown(4, kMembers + 5));
  // A run ended (a wave on its replies' last steps) knows no shape.
  policy.Shaped(4, Mode::kPlain, 0, kMembers + 1);
  policy.Shaped(3, Mode::kPlain, kB, kMembers + 2);
  policy.Shaped(4, Mode::kPlain, kB, kMembers + 2);
  EXPECT_FALSE(policy.ProbeReady(4, kMembers + 2));
  // Waiting keeps the probe due (no count, no pair) for many intervals.
  const std::uint32_t every = policy.probe_every(4);
  for (std::uint32_t i = 0; i < 4 * every; ++i) {
    ASSERT_FALSE(policy.ProbeReady(4, kMembers + 2));
    ASSERT_TRUE(policy.probing(4));
    policy.Observe(4, Mode::kPlain);
    policy.Shaped(4, Mode::kPlain, kB, kMembers + 2);
  }
  EXPECT_EQ(policy.seen(4), 3U);
  EXPECT_FALSE(policy.ProbeReady(4, kMembers + 2));
  // A known shape in the run: the probe may run.
  policy.Shaped(4, Mode::kPlain, kA, kMembers + 2);
  EXPECT_TRUE(policy.ProbeReady(4, kMembers + 2));
  policy.Shaped(4, Mode::kPlain, kB, kMembers + 2);
  // One draft-verify wave beside shape B does not make it known (planned,
  // not captured); two do.
  policy.Observe(4, Mode::kSpeculative, 4, 4);
  policy.Shaped(4, Mode::kSpeculative, 200, kMembers + 2);
  EXPECT_FALSE(policy.ShapeKnown(4, kMembers + 2));
  policy.Observe(4, Mode::kSpeculative, 4, 4);
  policy.Shaped(4, Mode::kSpeculative, 200, kMembers + 2);
  EXPECT_TRUE(policy.ShapeKnown(4, kMembers + 2));
}

TEST(AdaptiveWaveModeTest, ASecondWaveTakingSpeculationAfterAnUnchargedFirstMeasuresNothing) {
  // The pair's first wave (unsteady, not charged) paid the catch-up; its
  // second takes speculation up again and is charged, but the pair's
  // catch-up was not measured, so it sets no charge.
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 8, 1);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  for (int i = 0; i < 64; ++i) policy.Observe(4, Mode::kPlain);
  ASSERT_TRUE(policy.probing(4));
  policy.Observe(4, Mode::kSpeculative, 8, 4);  // two tokens: still plain
  ASSERT_TRUE(policy.probing(4));
  policy.Observe(4, Mode::kSpeculative, 32, 4);  // eight: speculation again
  policy.ChargeProbe(4, 3.0);
  ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
  EXPECT_DOUBLE_EQ(policy.probe_charge(4), 0.0);
}

TEST(AdaptiveWaveModeTest, AWidthsProbeChargeIsMeasuredThenHeld) {
  // The first three pairs whose two waves are charged set the charge (their
  // largest); later pairs' times do not move it, so the spacing reads no
  // clock after.
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 3, 1);
  const auto pair = [&](double plain_waves, bool charge_both) {
    while (policy.Choose(4) == Mode::kPlain) policy.Observe(4, Mode::kPlain);
    for (int i = 0; i < 2; ++i) {
      ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
      policy.Observe(4, Mode::kSpeculative, 4, 4);
      if (charge_both || i == 0) policy.ChargeProbe(4, plain_waves);
    }
  };
  pair(9.0, false);  // one wave unsteady: not a measurement
  EXPECT_DOUBLE_EQ(policy.probe_charge(4), 0.0);
  EXPECT_EQ(policy.probe_every(4), 128U);
  pair(3.4, true);  // 0.5 past the cost
  EXPECT_NEAR(policy.probe_charge(4), 0.5, 1e-9);
  // The pair lost 2 * 3.4 - 2 = 4.8 waves: 480 for 1%, past the doubled 256.
  EXPECT_EQ(policy.probe_every(4), 480U);
  pair(20.0, true);  // a longer run's catch-up: 17.1, the interval at most
  EXPECT_NEAR(policy.probe_charge(4), 17.1, 1e-9);
  EXPECT_EQ(policy.probe_every(4), 1024U);
  pair(3.4, true);  // the third: the largest stays
  EXPECT_NEAR(policy.probe_charge(4), 17.1, 1e-9);
  pair(50.0, true);  // held
  EXPECT_NEAR(policy.probe_charge(4), 17.1, 1e-9);
}

TEST(AdaptiveWaveModeTest, APairWhoseOwnTokensWinDoesNotDoubleTheInterval) {
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 3, 1);  // 1 / 2.9: plain
  while (policy.Choose(4) == Mode::kPlain) policy.Observe(4, Mode::kPlain);
  // 3.25 a request each: past kWin x 2.9 on its own, while the average
  // (1, then 2.125, then 2.69) stays below kEnter.
  policy.Observe(4, Mode::kSpeculative, 13, 4);
  policy.Observe(4, Mode::kSpeculative, 13, 4);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  EXPECT_EQ(policy.probe_every(4), 64U);
}

TEST(AdaptiveWaveModeTest, ACutShortProbeStillEndsItsPair) {
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 3, 1);
  while (policy.Choose(4) == Mode::kPlain) policy.Observe(4, Mode::kPlain);
  // Two probe waves whose verifies were all cut short (none complete).
  policy.Observe(4, Mode::kSpeculative, 0, 0);
  EXPECT_TRUE(policy.probing(4));
  policy.Observe(4, Mode::kSpeculative, 0, 0);
  EXPECT_FALSE(policy.probing(4));
  EXPECT_EQ(policy.seen(4), 3U);  // the average is unchanged
  EXPECT_EQ(policy.Choose(4), Mode::kPlain);
  EXPECT_EQ(policy.probe_every(4), 128U);
}

TEST(AdaptiveWaveModeTest, AProbeThatFindsSpeculationWinningEndsThePair) {
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 3, 2);  // 2 / 2.9: plain
  while (policy.Choose(4) == Mode::kPlain) policy.Observe(4, Mode::kPlain);
  policy.Observe(4, Mode::kSpeculative, 20, 4);  // 5 a request: 2 + 3 / 2 = 3.5 wins
  ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
  EXPECT_FALSE(policy.probing(4));
  EXPECT_EQ(policy.probe_every(4), 64U);
}

TEST(AdaptiveWaveModeTest, AMeasuredCostReplacesABoundButNotTheReverse) {
  AdaptiveWaveMode policy;
  policy.Calibrate(4, 2.54, false, /*bound=*/true);
  RunWaves(policy, 4, 3, 2);  // 2 / 2.54: plain against the bound
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  policy.Calibrate(4, 1.86);  // measured: 2.0 / 1.86 < kEnter, still plain
  EXPECT_DOUBLE_EQ(policy.cost(4), 1.86);
  policy.Calibrate(4, 3.0, false, /*bound=*/true);  // a bound never replaces
  policy.Calibrate(4, 1.5);                         // nor does a second measurement
  EXPECT_DOUBLE_EQ(policy.cost(4), 1.86);
  AdaptiveWaveMode wins;
  wins.Calibrate(4, 2.54, false, true);
  RunWaves(wins, 4, 3, 2);
  ASSERT_EQ(wins.Choose(4), Mode::kPlain);
  wins.Calibrate(4, 1.5);  // 2.0 / 1.5 wins
  EXPECT_EQ(wins.Choose(4), Mode::kSpeculative);
}

TEST(AdaptiveWaveModeTest, TheServicesOwnMeasurementReplacesAnyCostInForce) {
  // A recorded 2.9 at width 4 with 3.2 kept: 1.10, speculation.
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 3, 3);
  for (int i = 0; i < 2; ++i) policy.Observe(4, Mode::kSpeculative, 14, 4);  // to 3.2
  ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
  // The service's own waves measure 3.4: 3.2 / 3.4 < kWin, plain at once.
  policy.Calibrate(4, 3.4, false, false, /*measured=*/true);
  EXPECT_DOUBLE_EQ(policy.cost(4), 3.4);
  EXPECT_EQ(policy.Choose(4), Mode::kPlain);
  // It keeps following them (a cost that falls again takes speculation up
  // past kEnter); a bound or an unmeasured settle still never replaces it.
  policy.Calibrate(4, 2.5, false, false, true);
  EXPECT_DOUBLE_EQ(policy.cost(4), 2.5);
  policy.Calibrate(4, 9.0, false, /*bound=*/true, true);
  policy.Calibrate(4, 9.0);
  EXPECT_DOUBLE_EQ(policy.cost(4), 2.5);
  // No cost in force: a measurement is taken as any first one.
  AdaptiveWaveMode fresh;
  fresh.Calibrate(2, 1.4, false, false, true);
  EXPECT_DOUBLE_EQ(fresh.cost(2), 1.4);
}

TEST(AdaptiveWaveModeTest, TheFirstWavesWeighEquallyInTheAverage) {
  AdaptiveWaveMode policy(kCost);
  policy.Observe(3, Mode::kSpeculative, 3, 3);   // one token: a reply's start
  policy.Observe(3, Mode::kSpeculative, 12, 3);  // then four
  policy.Observe(3, Mode::kSpeculative, 12, 3);
  EXPECT_DOUBLE_EQ(policy.kept(3), 3.0);
  EXPECT_EQ(policy.Choose(3), Mode::kSpeculative);  // 3.0 / 2.21 wins
}

TEST(AdaptiveWaveModeTest, ProbesFollowAcceptanceAndTheScheduleRepeats) {
  AdaptiveWaveMode policy(kCost);
  // Low acceptance: plain, with two draft-verify waves after every 64.
  EXPECT_GE(RunWaves(policy, 4, 132, 1), 124U);
  // Acceptance rises: the probes see it and speculation returns.
  EXPECT_LE(RunWaves(policy, 4, 5 * 66, 4), 5U * 64U);
  EXPECT_EQ(RunWaves(policy, 4, 50, 4), 0U);
  // No clock: the same tokens give the same choices.
  AdaptiveWaveMode a(kCost);
  AdaptiveWaveMode b(kCost);
  for (std::uint32_t i = 0; i < 300; ++i) {
    const std::uint32_t kept = 1 + ((i / 37) % 3);
    ASSERT_EQ(a.Choose(4), b.Choose(4));
    RunWaves(a, 4, 1, kept);
    RunWaves(b, 4, 1, kept);
    EXPECT_EQ(a, b);
  }
  // Empty observations, and a draft-verify wave without a complete verify,
  // are ignored.
  const AdaptiveWaveMode before = a;
  a.Observe(4, Mode::kSpeculative, 0, 4);
  a.Observe(4, Mode::kSpeculative, 7, 0);
  a.Observe(4, Mode::kSpeculative, 7, 5);
  a.Observe(9, Mode::kSpeculative, 3, 1);
  EXPECT_EQ(a, before);
}

TEST(AdaptiveWaveModeTest, OnlyCompleteVerifiesFeedTheAverage) {
  // Two of four requests verified their full rows and kept 3 each; the
  // others' cut-short verifies do not dilute the average.
  AdaptiveWaveMode policy(kCost);
  for (std::uint32_t i = 0; i < 6; ++i) {
    policy.Observe(4, Mode::kSpeculative, 6, 2);
  }
  EXPECT_NEAR(policy.kept(4), 3.0, 1e-9);
  // 3 / 2.0 = 1.5 speculates; a count diluted by the cut-short verifies
  // (1.5 / 2.0) would not.
  AdaptiveWaveMode costed({0, 0, 0, 0, 2.0});
  for (std::uint32_t i = 0; i < 6; ++i) {
    costed.Observe(4, Mode::kSpeculative, 6, 2);
  }
  EXPECT_EQ(costed.Choose(4), Mode::kSpeculative);
}

TEST(AdaptiveWaveModeTest, OneWidthsWavesDoNotChangeAnothersChoice) {
  AdaptiveWaveMode policy(kCost);
  RunWaves(policy, 4, 8, 1);  // 1 / 2.9: plain at width 4
  EXPECT_EQ(policy.Choose(4), Mode::kPlain);
  EXPECT_EQ(policy.Choose(3), Mode::kSpeculative);  // no waves of its own
  RunWaves(policy, 3, 8, 4);                        // 4 / 2.21: speculation at width 3
  EXPECT_EQ(policy.Choose(3), Mode::kSpeculative);
  EXPECT_EQ(policy.Choose(4), Mode::kPlain);
  EXPECT_NEAR(policy.kept(3), 4.0, 1e-9);
  EXPECT_NEAR(policy.kept(4), 1.0, 1e-9);
  EXPECT_EQ(policy.kept(2), 0.0);
  // Probes count per width too: plain waves at width 4 do not start width
  // 3's.
  AdaptiveWaveMode probes(kCost);
  RunWaves(probes, 3, 8, 1);
  EXPECT_EQ(probes.Choose(3), Mode::kPlain);
  EXPECT_EQ(RunWaves(probes, 4, 100, 4), 0U);
  EXPECT_EQ(probes.Choose(3), Mode::kPlain);
}

// A calibrated service starts from the record's average at each costed
// width, decided at once: no draft-verify waves first where the record
// prefers plain (SpeedPolicy-1 r8: six at each service's start).
TEST(AdaptiveWaveModeTest, ARecordedAverageStartsInTheRecordedForm) {
  AdaptiveWaveMode policy(kCost);
  policy.RecordedKept(4, 1.0);  // 1.0 / 2.90: plain
  policy.RecordedKept(3, 3.0);  // 3.0 / 2.21: speculation
  policy.RecordedKept(5, 9.0);  // no cost in force: ignored
  EXPECT_EQ(policy.Choose(4), Mode::kPlain);
  EXPECT_EQ(policy.Choose(3), Mode::kSpeculative);
  EXPECT_EQ(policy.seen(4), 3U);
  EXPECT_EQ(policy.seen(5), 0U);
  EXPECT_EQ(policy.Choose(4, /*sampling=*/true), Mode::kSpeculative);  // sampled: its own
  // The record is not the service's own: reported measured only after
  // kExplore of its own counted waves.
  EXPECT_FALSE(policy.kept_measured(3));
  RunWaves(policy, 3, 2, 3);
  EXPECT_FALSE(policy.kept_measured(3));
  RunWaves(policy, 3, 1, 3);
  EXPECT_TRUE(policy.kept_measured(3));
  // Once the width counted its own waves, a record is ignored.
  policy.RecordedKept(3, 0.5);
  EXPECT_EQ(policy.Choose(3), Mode::kSpeculative);
  // Out of range: ignored.
  AdaptiveWaveMode odd(kCost);
  odd.RecordedKept(4, -1.0);
  odd.RecordedKept(4, std::nan(""));
  odd.RecordedKept(9, 1.0);
  EXPECT_EQ(odd.seen(4), 0U);
  EXPECT_EQ(odd.Choose(4), Mode::kSpeculative);
}

// A width whose average sits near the line (neither form wins by kWin)
// probes so its pairs' whole time is at most 1% of plain's, and backs off
// geometrically while its pairs stay near the line.
TEST(AdaptiveWaveModeTest, ANearTieWidthBacksOffGeometrically) {
  AdaptiveWaveMode policy(kCost);
  policy.RecordedKept(4, 2.95);  // 1.017 x 2.90: near the line, plain
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  // The pair's whole time, 2 x 2.90 plain waves, is 1% of 580.
  EXPECT_EQ(policy.probe_every(4), 580U);
  std::vector<std::uint32_t> gaps;
  std::uint32_t since = 0;
  for (std::uint32_t i = 0; i < 580 + 1160 + 2320 + 4640 + 10; ++i) {
    const Mode m = policy.Choose(4);
    if (m == Mode::kSpeculative) {
      if (since != 0) gaps.push_back(since);
      since = 0;
      policy.Observe(4, m, 12, 4);  // three tokens a request: 1.03 x cost
    } else {
      ++since;
      policy.Observe(4, m);
    }
  }
  EXPECT_EQ(gaps, (std::vector<std::uint32_t>{580, 1160, 2320, 4640}));
  // Far from the line, the ordinary schedule: a clear loss leaves at 64.
  AdaptiveWaveMode clear(kCost);
  clear.RecordedKept(4, 1.0);
  EXPECT_EQ(clear.probe_every(4), 64U);
}

// A probe that takes speculation up starts a trial: once its waves' mean
// cannot clear kWin x cost, plain is taken again at once, not when the slow
// moving average follows (SpeedPolicy-1 r8: eight waves at a near tie).
TEST(AdaptiveWaveModeTest, AProbeRunEndsOnceItsMeanCannotClearTheWin) {
  AdaptiveWaveMode policy(kCost);
  for (int i = 0; i < 100; ++i) policy.Observe(4, Mode::kSpeculative, 13, 4);  // 3.25
  ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
  int left = 0;
  while (policy.Choose(4) == Mode::kSpeculative && left < 400) {
    policy.Observe(4, Mode::kSpeculative, 11, 4);  // 2.75 a request
    ++left;
  }
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  while (!policy.probing(4)) policy.Observe(4, Mode::kPlain);
  // The probe's first wave keeps four a request: up again on half weight.
  policy.Observe(4, Mode::kSpeculative, 16, 4);
  ASSERT_EQ(policy.Choose(4), Mode::kSpeculative);
  // Then 2.75 a request: the trial's upper bound falls below 1.05 x 2.90
  // at its ninth sample (eight more waves); the average alone would have
  // run about thirty.
  int run = 0;
  while (policy.Choose(4) == Mode::kSpeculative && run < 100) {
    policy.Observe(4, Mode::kSpeculative, 11, 4);
    ++run;
  }
  EXPECT_EQ(run, 8);
  EXPECT_NEAR(policy.kept(4), (4.0 + (8 * 2.75)) / 9, 1e-9);
  // Near the line: the next probe waits its pair's whole time's 1%.
  EXPECT_GE(policy.probe_every(4), 580U);
  // A trial whose lower bound clears the win ends: speculation then stays
  // on the slow average. Both below leave a long run at the line, probe,
  // and take speculation up on a probe at four a request; then 2.75 a
  // request for fourteen waves (the average needs about thirty to fall
  // under the win; a running trial leaves after eight).
  const auto near_the_line = [] {
    AdaptiveWaveMode p(kCost);
    for (int i = 0; i < 100; ++i) p.Observe(4, Mode::kSpeculative, 13, 4);
    while (p.Choose(4) == Mode::kSpeculative) p.Observe(4, Mode::kSpeculative, 11, 4);
    while (!p.probing(4)) p.Observe(4, Mode::kPlain);
    p.Observe(4, Mode::kSpeculative, 16, 4);
    return p;
  };
  AdaptiveWaveMode winning = near_the_line();
  ASSERT_EQ(winning.Choose(4), Mode::kSpeculative);
  winning.Observe(4, Mode::kSpeculative, 16, 4);  // two at four, no spread: won
  for (int i = 0; i < 14; ++i) winning.Observe(4, Mode::kSpeculative, 11, 4);
  EXPECT_EQ(winning.Choose(4), Mode::kSpeculative);  // the average decides
  AdaptiveWaveMode running = near_the_line();
  ASSERT_EQ(running.Choose(4), Mode::kSpeculative);
  for (int i = 0; i < 14; ++i)
    if (running.Choose(4) == Mode::kSpeculative) running.Observe(4, Mode::kSpeculative, 11, 4);
  EXPECT_EQ(running.Choose(4), Mode::kPlain);  // the trial left
}

// A width that knows no shape with draft-verify graphs (a calibrated
// service that started plain from its record) probes at its first due wave
// rather than waiting for a known shape that would never come.
TEST(AdaptiveWaveModeTest, AWidthThatKnowsNoShapeProbesAtOnce) {
  AdaptiveWaveMode policy(kCost);
  policy.RecordedKept(4, 1.0);
  ASSERT_EQ(policy.Choose(4), Mode::kPlain);
  constexpr std::uint64_t kMembers = 9;
  while (!policy.probing(4)) {
    policy.Observe(4, Mode::kPlain);
    policy.Shaped(4, Mode::kPlain, 31, kMembers);
  }
  EXPECT_FALSE(policy.ShapeKnown(4, kMembers));
  EXPECT_TRUE(policy.ProbeReady(4, kMembers));
  // Once the probe's waves ran twice beside the shape, it is known; a probe
  // at another shape then waits.
  for (int i = 0; i < 2; ++i) {
    policy.Observe(4, Mode::kSpeculative, 4, 4);
    policy.Shaped(4, Mode::kSpeculative, 300, kMembers);
  }
  EXPECT_TRUE(policy.ShapeKnown(4, kMembers));
  while (!policy.probing(4)) {
    policy.Observe(4, Mode::kPlain);
    policy.Shaped(4, Mode::kPlain, 32, kMembers);
  }
  EXPECT_FALSE(policy.ProbeReady(4, kMembers));
}

// Multi-wave per-member SkewRatio ignores single-wave acceptance noise on
// balanced cohorts while catching persistent skew after kMemberWindow (16) waves.
TEST(AdaptiveWaveModeTest, MultiWaveMemberSkewIgnoresNoiseAndCatchesPersistentSkew) {
  EXPECT_NEAR(AdaptiveWaveMode::SkewAdjustedKept(std::array{3.0, 3.0, 3.0, 3.0}), 3.0, 1e-9);
  EXPECT_NEAR(AdaptiveWaveMode::SkewAdjustedKept(std::array{4.0, 4.0, 4.0, 1.0}),
              std::sqrt(4.0 / (3.0 / 16.0 + 1.0)), 1e-9);
  EXPECT_NEAR(AdaptiveWaveMode::SkewAdjustedKept(std::array{4.0, 4.0, 1.0, 1.0}),
              std::sqrt(4.0 / (2.0 / 16.0 + 2.0)), 1e-9);
  EXPECT_NEAR(AdaptiveWaveMode::SkewAdjustedKept(std::array{4.0, 1.0, 1.0, 1.0}),
              std::sqrt(4.0 / (1.0 / 16.0 + 3.0)), 1e-9);

  AdaptiveWaveMode::Costs cost{};
  cost[4] = 2.0;

  // Balanced noisy waves: every member alternates {4, 1} so the single-wave
  // p=-2 mean would be 1.37 < 2.0, yet each member's 16-wave mean is 2.50 > 2.0
  // and SkewRatio stays 1.0 (never clipping lucky waves).
  AdaptiveWaveMode balanced(cost);
  constexpr std::array<std::uint32_t, 4> kAltA{4, 1, 4, 1};
  constexpr std::array<std::uint32_t, 4> kAltB{1, 4, 1, 4};
  for (int i = 0; i < 24; ++i) {
    const auto& m = (i % 2 == 0) ? kAltA : kAltB;
    balanced.Observe(4, Mode::kSpeculative, 10, 4, false, m, 100);
  }
  EXPECT_EQ(balanced.Choose(4), Mode::kSpeculative);
  EXPECT_NEAR(balanced.kept(4), 2.5, 1e-9);

  // Persistent skew {4, 4, 4, 1}: arithmetic mean 3.25 > 2.0, so through wave
  // 15 it stays speculative; once kMemberWindow (16) waves fill the window,
  // SkewRatio (1.835 / 3.25) pulls the EWMA below cost 2.0 and switches to plain.
  AdaptiveWaveMode skewed(cost);
  constexpr std::array<std::uint32_t, 4> kSkew{4, 4, 4, 1};
  for (int i = 0; i < static_cast<int>(AdaptiveWaveMode::kMemberWindow) - 1; ++i) {
    skewed.Observe(4, Mode::kSpeculative, 13, 4, false, kSkew, 200);
    EXPECT_EQ(skewed.Choose(4), Mode::kSpeculative);
  }
  for (int i = 0; i < 64; ++i) {
    skewed.Observe(4, Mode::kSpeculative, 13, 4, false, kSkew, 200);
  }
  EXPECT_EQ(skewed.Choose(4), Mode::kPlain);
  EXPECT_LT(skewed.kept(4), 2.0);

  // Changing member_sig resets the per-member window so a new cohort starts fresh.
  AdaptiveWaveMode reset(cost);
  for (int i = 0; i < static_cast<int>(AdaptiveWaveMode::kMemberWindow) - 1; ++i) {
    reset.Observe(4, Mode::kSpeculative, 13, 4, false, kSkew, 300);
  }
  reset.Observe(4, Mode::kSpeculative, 10, 4, false, kAltA, 301);
  EXPECT_EQ(reset.Choose(4), Mode::kSpeculative);
  EXPECT_GT(reset.kept(4), 2.5);
}

// Seeded Monte Carlo guardrail: randomly varying balanced waves at 1.1-1.3x
// true speedup must keep the same plain share with per-member skew tracking
// as without `members`, never clipping lucky waves or tripping on sampling noise.
TEST(AdaptiveWaveModeTest, BalancedNoisyWavesMatchNoMembersPlainShare) {
  struct Case {
    const char* name;
    std::uint32_t width;
    double cost;
    bool geom;
    double p;
  };
  const std::array<Case, 4> cases{{
      {"c4_geom_1.20x", 4, 2.0, true, 0.616},
      {"c4_hist14_1.20x", 4, 2.0, false, 1.4 / 3.0},
      {"c2_hist14_1.30x", 2, 2.0, false, 1.6 / 3.0},
      {"c4_hist14_1.10x", 4, 2.0, false, 1.2 / 3.0},
  }};
  constexpr int kTrials = 1000;
  constexpr int kWaves = 128;

  for (const Case& c : cases) {
    std::uint64_t rng = 0x517cc1b727220a95ULL ^ c.width ^ static_cast<std::uint64_t>(c.p * 1e6);
    auto next_unit = [&]() -> double {
      rng ^= rng >> 12U;
      rng ^= rng << 25U;
      rng ^= rng >> 27U;
      return static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11U) /
             static_cast<double>(1ULL << 53U);
    };
    auto draw = [&]() -> std::uint32_t {
      if (c.geom) {
        std::uint32_t k = 1;
        for (int d = 0; d < 4; ++d) {
          if (next_unit() < c.p) {
            ++k;
          } else {
            break;
          }
        }
        return k;
      }
      return next_unit() < c.p ? 4U : 1U;
    };

    AdaptiveWaveMode::Costs costs{};
    costs[c.width] = c.cost;
    std::uint64_t plain_no_members = 0;
    std::uint64_t plain_with_members = 0;
    for (int t = 0; t < kTrials; ++t) {
      AdaptiveWaveMode base(costs);
      AdaptiveWaveMode with_m(costs);
      for (int w = 0; w < kWaves; ++w) {
        std::array<std::uint32_t, AdaptiveWaveMode::kMaxWidth> m{};
        std::uint32_t sum = 0;
        for (std::uint32_t i = 0; i < c.width; ++i) {
          m[i] = draw();
          sum += m[i];
        }
        const auto mspan = std::span<const std::uint32_t>(m.data(), c.width);
        if (base.Choose(c.width) == Mode::kPlain) {
          ++plain_no_members;
        } else {
          base.Observe(c.width, Mode::kSpeculative, sum, c.width);
        }
        if (with_m.Choose(c.width) == Mode::kPlain) {
          ++plain_with_members;
        } else {
          with_m.Observe(c.width, Mode::kSpeculative, sum, c.width, false, mspan, 42);
        }
      }
    }
    const double share_base = static_cast<double>(plain_no_members) / (kTrials * kWaves);
    const double share_with = static_cast<double>(plain_with_members) / (kTrials * kWaves);
    EXPECT_LE(share_with - share_base, 0.025)
        << c.name << " base=" << share_base << " with_members=" << share_with;
  }
}

}  // namespace
