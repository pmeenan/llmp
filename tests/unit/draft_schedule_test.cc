// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/draft_schedule.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace {
using llmp::execution::AcceptanceProfile;
using llmp::execution::DraftSchedule;
using llmp::execution::ProposalSource;

TEST(DraftScheduleTest, ExploresTheDeepestThenKeepsItWhileItPays) {
  DraftSchedule s(3, 1.16);
  // Every draft accepted: E(3) = 4 against E(2) = 3, 4 / 1.16 > 3.
  for (int i = 0; i < 40; ++i) {
    EXPECT_EQ(s.Choose(), 3U) << i;
    s.Observe(3, 4);
  }
  // No probe of the shorter depth: at 3, depth 2's acceptance is observed too.
  EXPECT_EQ(s.profile().Seen(ProposalSource::kLearnedDrafter, 2), 40U);
}

TEST(DraftScheduleTest, LowDeepAcceptanceSelectsTheShorterThenProbesTheDeepest) {
  DraftSchedule s(3, 1.16);
  // The first two drafts accepted, the third never: E(3) = E(2) = 3, and
  // 3 / 1.16 loses.
  for (std::uint32_t i = 0; i < DraftSchedule::kExplore; ++i) {
    EXPECT_EQ(s.Choose(), 3U);
    s.Observe(3, 3);
  }
  EXPECT_EQ(s.Choose(), 2U);
  std::vector<std::uint32_t> depths;
  for (int i = 0; i < 40; ++i) {
    depths.push_back(s.Choose());
    s.Observe(depths.back(), 3U);
  }
  // 32 units at 2, then a probe of 3 for four, then back to 2.
  for (std::size_t i = 0; i < 32; ++i) EXPECT_EQ(depths[i], 2U) << i;
  for (std::size_t i = 32; i < 36; ++i) EXPECT_EQ(depths[i], 3U) << i;
  EXPECT_EQ(depths[36], 2U);
}

TEST(DraftScheduleTest, AProbeThatPaysReturnsToTheDeepest) {
  DraftSchedule s(3, 1.16);
  for (std::uint32_t i = 0; i < DraftSchedule::kExplore; ++i) s.Observe(3, 3);
  ASSERT_EQ(s.Choose(), 2U);
  int units = 0;
  while (s.Choose() == 2U && units < 100) {
    s.Observe(2, 3);
    ++units;
  }
  ASSERT_EQ(s.Choose(), 3U);
  // The deepest now accepts: a probe or two switch the preference back.
  for (int i = 0; i < 150; ++i) s.Observe(s.Choose(), s.Choose() + 1);
  for (int i = 0; i < 40; ++i) {
    EXPECT_EQ(s.Choose(), 3U) << i;
    s.Observe(3, 4);
  }
}

TEST(DraftScheduleTest, AUnitCappedBelowItsChoiceTeachesTheProfileOnly) {
  DraftSchedule s(3, 1.16);
  // A joined wave's shared depth cap runs 2 while the schedule chose 3.
  for (int i = 0; i < 10; ++i) s.Observe(2, 3);
  EXPECT_EQ(s.profile().Seen(ProposalSource::kLearnedDrafter, 2), 10U);
  // Still exploring: none of those was the schedule's own unit.
  const auto words = s.Save();
  EXPECT_EQ(words[4], 0U);
  EXPECT_EQ(s.Choose(), 3U);
  // While preferring 2, a probe is not used up by a capped unit either.
  DraftSchedule p(3, 1.16);
  for (std::uint32_t i = 0; i < DraftSchedule::kExplore; ++i) p.Observe(3, 3);
  for (std::uint32_t i = 0; i < DraftSchedule::kProbeEvery; ++i) p.Observe(2, 3);
  ASSERT_EQ(p.Choose(), 3U);  // probing
  p.Observe(2, 3);            // capped
  EXPECT_EQ(p.Save()[6], DraftSchedule::kProbe);
}

TEST(DraftScheduleTest, CutOrInvalidUnitsTeachNothing) {
  DraftSchedule s(3, 1.16);
  const DraftSchedule fresh = s;
  s.Observe(3, 1, /*complete=*/false);
  s.Observe(4, 2);  // past its maximum
  s.Observe(3, 0);
  s.Observe(3, 5);  // more than depth + 1
  EXPECT_EQ(s, fresh);
}

TEST(DraftScheduleTest, TheProfileWeighsThePriorAsOneObservation) {
  DraftSchedule s(3, 1.16);
  s.Observe(3, 2);  // depth 1 accepted, depth 2 refused, depth 3 not reached
  const auto& p = s.profile();
  EXPECT_DOUBLE_EQ(p.Conditional(ProposalSource::kLearnedDrafter, 1), 0.75);
  EXPECT_DOUBLE_EQ(p.Conditional(ProposalSource::kLearnedDrafter, 2), 0.25);
  EXPECT_DOUBLE_EQ(p.Conditional(ProposalSource::kLearnedDrafter, 3), 0.5);
  // Other sources learn apart.
  s.ObserveDrafts(ProposalSource::kHistoryCopy, 4, 4);
  EXPECT_DOUBLE_EQ(p.Conditional(ProposalSource::kHistoryCopy, 4), 0.75);
  EXPECT_DOUBLE_EQ(p.Conditional(ProposalSource::kLearnedDrafter, 4), 0.5);
}

TEST(DraftScheduleTest, AFixedDepthAlwaysChoosesItAndStillLearns) {
  DraftSchedule s(1);
  s.Observe(1, 2);
  EXPECT_EQ(s.Choose(), 1U);
  EXPECT_EQ(s.profile().Steps(ProposalSource::kLearnedDrafter), 1U);
}

TEST(DraftScheduleTest, ItsStateSavesAndLoadsWholeAndRestoresTheSameChoices) {
  DraftSchedule s(3, 1.16);
  for (std::uint32_t i = 0; i < DraftSchedule::kExplore; ++i) s.Observe(3, 3);
  for (int i = 0; i < 33; ++i) s.Observe(s.Choose(), 3);  // into a probe
  const auto words = s.Save();
  const auto loaded = DraftSchedule::Load(words);
  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(*loaded, s);
  DraftSchedule a = s, b = *loaded;
  for (int i = 0; i < 50; ++i) {
    ASSERT_EQ(a.Choose(), b.Choose()) << i;
    const std::uint32_t kept = i % 3 == 0 ? 4U : 2U;
    a.Observe(a.Choose(), std::min(kept, a.Choose() + 1));
    b.Observe(b.Choose(), std::min(kept, b.Choose() + 1));
  }
  // A cost measured since: the same state at that cost.
  EXPECT_EQ(s.WithCost(1.3).relative_cost(), 1.3);
  EXPECT_EQ(s.WithCost(-1.0).relative_cost(), 1.16);
}

TEST(DraftScheduleTest, LoadRefusesWordsNoStateCouldGive) {
  const DraftSchedule s(3, 1.16);
  const auto good = s.Save();
  ASSERT_TRUE(DraftSchedule::Load(good).has_value());
  EXPECT_FALSE(DraftSchedule::Load(std::span(good).first(good.size() - 1)).has_value());
  const auto refused = [&](std::size_t word, std::uint64_t value) {
    auto bad = good;
    bad[word] = value;
    return !DraftSchedule::Load(bad).has_value();
  };
  EXPECT_TRUE(refused(0, 0));                                   // depth 0
  EXPECT_TRUE(refused(0, 8));                                   // past the profile's depths
  EXPECT_TRUE(refused(1, 3));                                   // a minimum not max - 1
  EXPECT_TRUE(refused(2, 1));                                   // a preference of neither depth
  EXPECT_TRUE(refused(2, 2));                                   // the shorter before exploring
  EXPECT_TRUE(refused(4, DraftSchedule::kExplore + 1));         // units past the count
  EXPECT_TRUE(refused(6, 1));                                   // a probe while preferring max
  EXPECT_TRUE(refused(7, std::bit_cast<std::uint64_t>(1.5)));   // p > 1
  EXPECT_TRUE(refused(7 + AcceptanceProfile::kMaxDepth, 129));  // seen past the memory
}

TEST(VerifyWidthSelectorTest, DenseAnchorBlocksUseWholePassOrPlainAcrossBands) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(15U, false, false, true);
  ASSERT_EQ(sel.buckets().size(), 2U);
  EXPECT_EQ(sel.buckets().front(), 0U);
  EXPECT_EQ(sel.buckets().back(), 15U);
  AcceptanceProfile profile;
  const std::array<const AcceptanceProfile*, 4> wave{&profile, &profile, &profile, &profile};
  for (const auto past : {1024U, 8192U}) {
    for (int step = 0; step < 8; ++step) {
      EXPECT_EQ(sel.Choose(wave, past, 15U).width, 15U);
      profile.Observe(ProposalSource::kLearnedDrafter, 15U, 3U);
    }
  }
  EXPECT_EQ(sel.Choose(wave, 8192U, 7U, false).width, 7U);
  EXPECT_EQ(sel.compact_wave_cap(5U), 0U);
  AcceptanceProfile rejected;
  for (int step = 0; step < 32; ++step) rejected.Observe(ProposalSource::kLearnedDrafter, 15U, 0U);
  const std::array<const AcceptanceProfile*, 2> poor{&rejected, &rejected};
  EXPECT_EQ(sel.Choose(poor, 8192U, 15U).width, 0U);
  EXPECT_EQ(sel.Choose(poor, 8192U, 15U, false).width, 15U);
  EXPECT_GT(VerifyWidthSelector(15U, false, true, true).buckets().size(), 2U);
  EXPECT_GT(VerifyWidthSelector(15U, true, false, true).buckets().size(), 2U);
}

TEST(VerifyWidthSelectorTest, BucketsAndContextBands) {
  using llmp::execution::VerifyWidthSelector;
  const VerifyWidthSelector sel7(7);
  const std::vector<std::uint32_t> expected7{0U, 1U, 2U, 3U, 4U, 5U, 7U};
  EXPECT_EQ(std::vector<std::uint32_t>(sel7.buckets().begin(), sel7.buckets().end()), expected7);

  const VerifyWidthSelector sel4(4);
  const std::vector<std::uint32_t> expected4{0U, 1U, 2U, 3U, 4U};
  EXPECT_EQ(std::vector<std::uint32_t>(sel4.buckets().begin(), sel4.buckets().end()), expected4);

  EXPECT_EQ(VerifyWidthSelector::ContextBand(0U), 0U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(2047U), 0U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(2048U), 1U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(8192U), 2U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(32768U), 3U);
}

TEST(VerifyWidthSelectorTest, ColdStartGuardCoversThrough8KAndCapsWideOr32K) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7);
  AcceptanceProfile prof;
  const std::array<const AcceptanceProfile*, 1> c1{&prof};

  // C=1, short prompt (band 0) and 8K prompt (band 2, < 32768), < 4 steps:
  // held at max_depth (7).
  for (std::uint64_t step = 0; step < VerifyWidthSelector::kColdStartSteps; ++step) {
    const auto short_choice = sel.Choose(c1, /*max_past_positions=*/512U, 7U);
    EXPECT_EQ(short_choice.width, 7U) << step;
    EXPECT_TRUE(short_choice.cold_start) << step;
    EXPECT_FALSE(short_choice.probing);

    const auto band2_choice = sel.Choose(c1, /*max_past_positions=*/8192U, 7U);
    EXPECT_EQ(band2_choice.width, 7U) << step;
    EXPECT_TRUE(band2_choice.cold_start) << step;
    EXPECT_FALSE(band2_choice.probing);
    prof.Observe(ProposalSource::kLearnedDrafter, 7, 1);
  }
  // After 4 low-acceptance steps, cold start ends and width shrinks.
  const auto after = sel.Choose(c1, /*max_past_positions=*/8192U, 7U);
  EXPECT_FALSE(after.cold_start);
  EXPECT_LT(after.width, 7U);

  // C=2 at 8K (band 2) calibrates plain first before entering cold start, then
  // holds at max_depth (7) during cold start when max_depth <= 7 and cost ratio
  // is not high.
  AcceptanceProfile fresh_a;
  AcceptanceProfile fresh_b;
  const std::array<const AcceptanceProfile*, 2> c2{&fresh_a, &fresh_b};
  const auto c2_plain_first = sel.Choose(c2, /*max_past_positions=*/8192U, 7U);
  EXPECT_FALSE(c2_plain_first.cold_start);
  EXPECT_EQ(c2_plain_first.width, 0U);
  sel.ObserveCost(2U, 2U, 0U, 20.0);
  const auto c2_8k = sel.Choose(c2, /*max_past_positions=*/8192U, 7U);
  EXPECT_TRUE(c2_8k.cold_start);
  EXPECT_EQ(c2_8k.width, 7U);

  // C=1 at 32K (band 3) caps cold-start width to 3.
  const std::array<const AcceptanceProfile*, 1> c1_fresh{&fresh_a};
  const auto c1_32k = sel.Choose(c1_fresh, /*max_past_positions=*/32768U, 7U);
  EXPECT_TRUE(c1_32k.cold_start);
  EXPECT_EQ(c1_32k.width, 3U);

  // C=4 at short/8K on a parallel block drafter (!autoregressive_) calibrates plain
  // first, then explores up to compact_wave_cap() (7), while C=8 and 32K cap at 3.
  AcceptanceProfile fresh_c;
  AcceptanceProfile fresh_d;
  const std::array<const AcceptanceProfile*, 4> c4{&fresh_a, &fresh_b, &fresh_c, &fresh_d};
  EXPECT_EQ(sel.Choose(c4, /*max_past_positions=*/8192U, 7U).width, 0U);
  sel.ObserveCost(4U, 2U, 0U, 30.0);
  const auto c4_8k = sel.Choose(c4, /*max_past_positions=*/8192U, 7U);
  EXPECT_TRUE(c4_8k.cold_start);
  EXPECT_EQ(c4_8k.width, 7U);

  // Calibrated baseline overhead (c0 > 1.5 * plain_ms) still guards C=4 block drafter at 3.
  VerifyWidthSelector guarded_sel(7U);
  guarded_sel.ObserveCost(4U, 2U, 0U, 30.0);
  guarded_sel.ObserveCost(4U, 2U, 1U, 52.0);
  guarded_sel.ObserveCost(4U, 2U, 2U, 54.0);
  guarded_sel.ObserveCost(4U, 2U, 3U, 56.0);
  const auto c4_guarded = guarded_sel.Choose(c4, /*max_past_positions=*/8192U, 7U);
  EXPECT_TRUE(c4_guarded.cold_start);
  EXPECT_EQ(c4_guarded.width, 3U);

  // An autoregressive drafter at C=4 still caps cold-start to 3.
  VerifyWidthSelector ar_sel(7U, /*autoregressive=*/true);
  ar_sel.ObserveCost(4U, 2U, 0U, 30.0);
  const auto c4_ar = ar_sel.Choose(c4, /*max_past_positions=*/8192U, 7U);
  EXPECT_TRUE(c4_ar.cold_start);
  EXPECT_EQ(c4_ar.width, 3U);

  // A MoE autoregressive drafter skips the forced plain-first wave at C>=2 and
  // keeps the standard w=3 cold-start cap for C>=3 (deriving plain_ms from the
  // c0 prior until low acceptance triggers the one-time plain calibration probe).
  VerifyWidthSelector moe_ar_sel(7U, /*autoregressive=*/true, /*is_moe=*/true);
  const auto c3_moe_ar =
      moe_ar_sel.Choose(std::span<const AcceptanceProfile* const>(c4.data(), 3), 256U, 7U);
  EXPECT_TRUE(c3_moe_ar.cold_start);
  EXPECT_EQ(c3_moe_ar.width, 3U);
  const auto c4_moe_ar = moe_ar_sel.Choose(c4, /*max_past_positions=*/256U, 7U);
  EXPECT_TRUE(c4_moe_ar.cold_start);
  EXPECT_EQ(c4_moe_ar.width, 3U);
  const auto c2_moe_ar =
      moe_ar_sel.Choose(std::span<const AcceptanceProfile* const>(c4.data(), 2), 256U, 7U);
  EXPECT_TRUE(c2_moe_ar.cold_start);
  EXPECT_GT(c2_moe_ar.width, 0U);
}

TEST(VerifyWidthSelectorTest, MoeAutoregressiveMultiSlotPlainProbeRespectsAcceptance) {
  using llmp::execution::VerifyWidthSelector;
  auto run_case = [](std::uint32_t wave_width, std::uint32_t accepted_per_step) {
    VerifyWidthSelector sel(7U, /*autoregressive=*/true, /*is_moe=*/true);
    std::vector<AcceptanceProfile> profs(wave_width);
    std::vector<const AcceptanceProfile*> ptrs(wave_width);
    for (std::uint32_t i = 0; i < wave_width; ++i) {
      ptrs[i] = &profs[i];
    }
    // Observe >= 2 positive-width timings without any direct plain timing.
    for (std::uint64_t step = 0; step < VerifyWidthSelector::kColdStartSteps; ++step) {
      const auto c = sel.Choose(ptrs, /*max_past_positions=*/256U, 7U);
      EXPECT_TRUE(c.cold_start) << "wave=" << wave_width << " step=" << step;
      EXPECT_GT(c.width, 0U) << "wave=" << wave_width << " step=" << step;
      sel.ObserveStep(ptrs, /*max_past_positions=*/256U, c);
      sel.ObserveCost(wave_width, 0U, c.width, 30.0 + (3.0 * static_cast<double>(c.width)));
      for (auto& p : profs) {
        p.Observe(ProposalSource::kLearnedDrafter, c.width, std::min(accepted_per_step, c.width));
      }
    }
    // Advance two post-cold-start steady steps (matching
    // PlainCalibrationProbeWaitsForColdStartSteps) so last_best_width settles
    // and steps_since_probe >= 1.
    for (int step = 0; step < 2; ++step) {
      const auto warm = sel.Choose(ptrs, /*max_past_positions=*/256U, 7U);
      EXPECT_FALSE(warm.cold_start) << "wave=" << wave_width << " step=" << step;
      EXPECT_GT(warm.width, 0U) << "wave=" << wave_width << " step=" << step;
      sel.ObserveStep(ptrs, /*max_past_positions=*/256U, warm);
      sel.ObserveCost(wave_width, 0U, warm.width, 30.0 + (3.0 * static_cast<double>(warm.width)));
    }
    return sel.Choose(ptrs, /*max_past_positions=*/256U, 7U);
  };

  // Low-acceptance C2/C4 MoE AR triggers the one-time w == 0 plain probe.
  for (const std::uint32_t w : {2U, 4U}) {
    const auto low = run_case(w, /*accepted_per_step=*/1U);
    EXPECT_FALSE(low.cold_start) << "wave=" << w;
    EXPECT_EQ(low.width, 0U) << "wave=" << w;
    EXPECT_FALSE(low.probing) << "wave=" << w;

    // High-acceptance C2/C4 MoE AR skips the plain probe and keeps speculating.
    const auto high = run_case(w, /*accepted_per_step=*/7U);
    EXPECT_FALSE(high.cold_start) << "wave=" << w;
    EXPECT_GT(high.width, 0U) << "wave=" << w;
  }
}

TEST(VerifyWidthSelectorTest, PlainCalibrationProbeWaitsForColdStartSteps) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7U);

  // Two steady-state warm steps advance last_best_width and steps_since_probe >= 1,
  // and record >= 2 positive-width timings in (C=1, band=2), so only the
  // min_profile_steps guard stands between a fresh session and a w == 0 plain probe.
  AcceptanceProfile warm;
  for (int i = 0; i < 20; ++i) warm.Observe(ProposalSource::kLearnedDrafter, 7U, 1U);
  const std::array<const AcceptanceProfile*, 1> c1_warm{&warm};
  for (int step = 0; step < 2; ++step) {
    const auto warm_choice = sel.Choose(c1_warm, /*max_past_positions=*/8192U, 7U);
    ASSERT_FALSE(warm_choice.cold_start) << step;
    ASSERT_GT(warm_choice.width, 0U) << step;
    sel.ObserveStep(c1_warm, /*max_past_positions=*/8192U, warm_choice);
    sel.ObserveCost(1U, 2U, warm_choice.width, 30.0);
  }

  // Fresh 8K session: during its first kColdStartSteps, Choose() stays in cold
  // start at w = 7 and never fires a premature w == 0 plain probe.
  AcceptanceProfile fresh;
  const std::array<const AcceptanceProfile*, 1> c1_fresh{&fresh};
  for (std::uint64_t step = 0; step < VerifyWidthSelector::kColdStartSteps; ++step) {
    const auto c = sel.Choose(c1_fresh, /*max_past_positions=*/8192U, 7U);
    EXPECT_TRUE(c.cold_start) << step;
    EXPECT_EQ(c.width, 7U) << step;
    fresh.Observe(ProposalSource::kLearnedDrafter, 7U, 1U);
  }

  // Once min_profile_steps reaches kColdStartSteps with low acceptance, the
  // w == 0 plain calibration probe is now allowed to fire.
  const auto probe = sel.Choose(c1_fresh, /*max_past_positions=*/8192U, 7U);
  EXPECT_FALSE(probe.cold_start);
  EXPECT_EQ(probe.width, 0U);
  EXPECT_FALSE(probe.probing);
}

TEST(VerifyWidthSelectorTest, ProseShrinksAndCodeStaysAtMaxDepth) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7);

  // Low-acceptance prose: p_1 ~ 0.6, p_2 ~ 0.4, p_3+ ~ 0.2.
  AcceptanceProfile prose;
  for (int i = 0; i < 40; ++i) {
    prose.Observe(ProposalSource::kLearnedDrafter, 7, (i % 5 == 0) ? 2U : ((i % 2 == 0) ? 1U : 0U));
  }
  const std::array<const AcceptanceProfile*, 1> c1_prose{&prose};
  const auto prose_choice = sel.Choose(c1_prose, 256U, 7U);
  EXPECT_FALSE(prose_choice.cold_start);
  EXPECT_LE(prose_choice.width, 3U);
  EXPECT_GE(prose_choice.width, 1U);

  // High-acceptance code: all 7 drafts accepted.
  AcceptanceProfile code;
  for (int i = 0; i < 20; ++i) {
    code.Observe(ProposalSource::kLearnedDrafter, 7, 7U);
  }
  const std::array<const AcceptanceProfile*, 1> c1_code{&code};
  const auto code_choice = sel.Choose(c1_code, 256U, 7U);
  EXPECT_FALSE(code_choice.cold_start);
  EXPECT_EQ(code_choice.width, 7U);
}

TEST(VerifyWidthSelectorTest, C4CompactCapShrinksOnModerateAcceptance) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7);

  // Moderate acceptance (AL ~ 2.5): once plain_ms is calibrated, C=4 stays
  // <= kCompactWaveCap (3).
  sel.ObserveCost(4U, 0U, 0U, 20.0);
  std::array<AcceptanceProfile, 4> profs;
  for (auto& p : profs) {
    for (int i = 0; i < 20; ++i) {
      p.Observe(ProposalSource::kLearnedDrafter, 7, (i % 2 == 0) ? 2U : 1U);
    }
  }
  const std::array<const AcceptanceProfile*, 4> c4{&profs[0], &profs[1], &profs[2], &profs[3]};
  const auto choice = sel.Choose(c4, 256U, 7U);
  EXPECT_FALSE(choice.cold_start);
  EXPECT_LE(choice.width, VerifyWidthSelector::kCompactWaveCap);
  EXPECT_GE(choice.width, 1U);
}

TEST(VerifyWidthSelectorTest, OlsLinearCostFitAndOutlierRejection) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7);

  // Before 3 distinct widths, uses uncalibrated prior.
  EXPECT_FALSE(sel.CostModel(1U, 0U).calibrated);
  sel.ObserveCost(1U, 0U, 1U, 21.5);
  sel.ObserveCost(1U, 0U, 1U, 21.5);
  sel.ObserveCost(1U, 0U, 3U, 28.5);
  sel.ObserveCost(1U, 0U, 3U, 28.5);
  EXPECT_FALSE(sel.CostModel(1U, 0U).calibrated);

  // 3rd width completes exact linear relation y = 18.0 + 3.5 * w.
  sel.ObserveCost(1U, 0U, 7U, 42.5);
  const auto fit = sel.CostModel(1U, 0U);
  ASSERT_TRUE(fit.calibrated);
  EXPECT_NEAR(fit.c0, 18.0, 1e-6);
  EXPECT_NEAR(fit.c1, 3.5, 1e-6);
  EXPECT_NEAR(sel.VerifyCost(5U, 1U, 0U), 35.5, 1e-6);

  // Outlier spike (> 4x min_warm = 4 * 21.5 = 86.0) is rejected.
  sel.ObserveCost(1U, 0U, 7U, 250.0);
  const auto after_spike = sel.CostModel(1U, 0U);
  EXPECT_NEAR(after_spike.c0, 18.0, 1e-6);
  EXPECT_NEAR(after_spike.c1, 3.5, 1e-6);
}

TEST(VerifyWidthSelectorTest, HopelessWidthPruningAndRepaymentBackoff) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7);

  // Very low acceptance at depth 1: 0/40 accepted -> p_1 = 0.5 / 41 ~ 0.012.
  // Even if every position > 1 accepted 100%, E_opt(5) ~ 1.06, 1.06 / 1.50 < E(1) / 1.10,
  // so wider widths are mathematically hopeless.
  AcceptanceProfile hopeless_prof;
  for (int i = 0; i < 40; ++i) {
    hopeless_prof.Observe(ProposalSource::kLearnedDrafter, 7, 0U);
  }
  const std::array<const AcceptanceProfile*, 1> h_ptrs{&hopeless_prof};
  EXPECT_TRUE(sel.IsHopeless(h_ptrs, 1U, 5U, 1U, 0U));
  EXPECT_TRUE(sel.IsHopeless(h_ptrs, 1U, 7U, 1U, 0U));

  // Moderate acceptance where w=2 wins, w=3 is NOT hopeless (high survival at w=2,
  // but p_3 is currently low so w=2 beats w=3).
  AcceptanceProfile probe_prof;
  for (int i = 0; i < 30; ++i) {
    probe_prof.Observe(ProposalSource::kLearnedDrafter, 7, 2U);
  }
  const std::array<const AcceptanceProfile*, 1> p_ptrs{&probe_prof};
  const auto initial = sel.Choose(p_ptrs, 256U, 7U);
  ASSERT_EQ(initial.width, 2U);
  ASSERT_FALSE(initial.probing);
  ASSERT_FALSE(sel.IsHopeless(p_ptrs, 2U, 3U, 1U, 0U));

  // Run steps until first probe fires, verify failed probe backs off.
  int first_probe_step = -1;
  for (int step = 0; step < 64; ++step) {
    const auto c = sel.Choose(p_ptrs, 256U, 7U);
    sel.ObserveStep(p_ptrs, 256U, c);
    if (c.probing) {
      first_probe_step = step;
      EXPECT_EQ(c.width, 3U);
      break;
    }
  }
  ASSERT_GE(first_probe_step, static_cast<int>(VerifyWidthSelector::kBaseProbeInterval));

  int second_probe_gap = -1;
  for (int step = 0; step < 128; ++step) {
    const auto c = sel.Choose(p_ptrs, 256U, 7U);
    sel.ObserveStep(p_ptrs, 256U, c);
    if (c.probing) {
      second_probe_gap = step;
      break;
    }
  }
  ASSERT_GT(second_probe_gap, first_probe_step);

  // Ceiling-clip fast recovery: 3 consecutive full-acceptance steps trigger an
  // immediate probe even after exponential backoff.
  for (int i = 0; i < 3; ++i) {
    const auto c = sel.Choose(p_ptrs, 256U, 7U);
    sel.ObserveStep(p_ptrs, 256U, c, /*ceiling_clipped=*/true);
  }
  const auto fast_probe = sel.Choose(p_ptrs, 256U, 7U);
  EXPECT_TRUE(fast_probe.probing);
  EXPECT_EQ(fast_probe.width, 3U);
}

TEST(VerifyWidthSelectorTest, EdgeCasesAndNumericalStability) {
  using llmp::execution::VerifyWidthSelector;
  // max_depth == 0 clamps to 1, max_depth == 1 has buckets {0, 1}.
  const VerifyWidthSelector sel0(0U);
  EXPECT_EQ(sel0.max_depth(), 1U);
  EXPECT_EQ(sel0.buckets().size(), 2U);
  const VerifyWidthSelector sel1(1U);
  EXPECT_EQ(sel1.max_depth(), 1U);
  EXPECT_EQ(sel1.buckets().size(), 2U);

  // ContextBand bounds: 0, boundaries, >1M, UINT32_MAX.
  EXPECT_EQ(VerifyWidthSelector::ContextBand(0U), 0U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(2047U), 0U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(2048U), 1U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(8192U), 2U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(32768U), 3U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(2'000'000U), 3U);
  EXPECT_EQ(VerifyWidthSelector::ContextBand(UINT32_MAX), 3U);

  // C == 0 and C > kMaxWaveWidth clamp cleanly without out-of-bounds access.
  VerifyWidthSelector sel(7U);
  EXPECT_GT(sel.VerifyCost(3U, 0U, 0U), 0.0);
  EXPECT_GT(sel.VerifyCost(3U, 32U, 99U), 0.0);

  // Non-finite, zero, negative, and out-of-range cost observations are ignored.
  sel.ObserveCost(1U, 0U, 1U, std::numeric_limits<double>::quiet_NaN());
  sel.ObserveCost(1U, 0U, 2U, std::numeric_limits<double>::infinity());
  sel.ObserveCost(1U, 0U, 3U, -5.0);
  sel.ObserveCost(1U, 0U, 5U, 0.0);
  sel.ObserveCost(1U, 99U, 1U, 10.0);
  sel.ObserveCost(1U, 0U, 99U, 10.0);
  EXPECT_FALSE(sel.CostModel(1U, 0U).calibrated);

  // Negative OLS slope clamps c1 to 0 and keeps finite positive c0.
  sel.ObserveCost(2U, 0U, 1U, 20.0);
  sel.ObserveCost(2U, 0U, 3U, 15.0);
  sel.ObserveCost(2U, 0U, 7U, 10.0);
  const auto flat = sel.CostModel(2U, 0U);
  EXPECT_TRUE(flat.calibrated);
  EXPECT_DOUBLE_EQ(flat.c1, 0.0);
  EXPECT_GT(flat.c0, 0.0);

  // Empty profiles or max_allowed_width == 0 returns width 0 safely.
  AcceptanceProfile prof;
  const std::array<const AcceptanceProfile*, 1> ptrs{&prof};
  EXPECT_EQ(sel.Choose({}, 256U, 7U).width, 0U);
  EXPECT_EQ(sel.Choose(ptrs, 256U, 0U).width, 0U);
}

TEST(VerifyWidthSelectorTest, PlainCostSeparatedFromPositiveWidthOls) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7U);

  // Plain (w == 0, drafter skipped) is 30.0 ms, while w >= 1 follows 40.0 + 5.0 * w.
  sel.ObserveCost(4U, 0U, 0U, 30.0);
  sel.ObserveCost(4U, 0U, 0U, 30.0);
  sel.ObserveCost(4U, 0U, 1U, 45.0);
  sel.ObserveCost(4U, 0U, 2U, 50.0);
  sel.ObserveCost(4U, 0U, 3U, 55.0);

  const auto fit = sel.CostModel(4U, 0U);
  ASSERT_TRUE(fit.calibrated);
  ASSERT_TRUE(fit.plain_calibrated);
  EXPECT_NEAR(fit.plain_ms, 30.0, 1e-6);
  EXPECT_NEAR(fit.c0, 40.0, 1e-6);
  EXPECT_NEAR(fit.c1, 5.0, 1e-6);
  EXPECT_NEAR(sel.VerifyCost(0U, 4U, 0U), 30.0, 1e-6);
  EXPECT_NEAR(sel.VerifyCost(1U, 4U, 0U), 45.0, 1e-6);
  EXPECT_NEAR(sel.VerifyCost(2U, 4U, 0U), 50.0, 1e-6);
  EXPECT_NEAR(sel.VerifyCost(3U, 4U, 0U), 55.0, 1e-6);

  // Fast plain step (10 ms) must NOT reject a heavier w >= 1 observation (> 4x plain).
  VerifyWidthSelector sep(7U);
  sep.ObserveCost(1U, 0U, 0U, 10.0);
  sep.ObserveCost(1U, 0U, 0U, 10.0);
  sep.ObserveCost(1U, 0U, 1U, 45.0);
  sep.ObserveCost(1U, 0U, 3U, 55.0);
  sep.ObserveCost(1U, 0U, 7U, 75.0);
  const auto sep_fit = sep.CostModel(1U, 0U);
  ASSERT_TRUE(sep_fit.calibrated);
  ASSERT_TRUE(sep_fit.plain_calibrated);
  EXPECT_NEAR(sep_fit.plain_ms, 10.0, 1e-6);
  EXPECT_NEAR(sep_fit.c0, 40.0, 1e-6);
  EXPECT_NEAR(sep_fit.c1, 5.0, 1e-6);
}

TEST(VerifyWidthSelectorTest, PlainCostBeatsDraftPlusVerifyAndProbeReEnablesOnCode) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7U);

  // C=4 calibrated timings: plain 30 ms (0.0333 tok/ms), draft+verify 42 + 6*w ms.
  sel.ObserveCost(4U, 0U, 0U, 30.0);
  sel.ObserveCost(4U, 0U, 1U, 48.0);
  sel.ObserveCost(4U, 0U, 2U, 54.0);
  sel.ObserveCost(4U, 0U, 3U, 60.0);

  // Low acceptance (AL ~ 1.35): 1.35 / 48.0 = 0.0281 < 1.0 / 30.0 = 0.0333 -> w == 0 wins.
  std::array<AcceptanceProfile, 4> profs;
  for (auto& p : profs) {
    for (int i = 0; i < 30; ++i) {
      p.Observe(ProposalSource::kLearnedDrafter, 3U, (i % 3 == 0) ? 1U : 0U);
    }
  }
  const std::array<const AcceptanceProfile*, 4> c4{&profs[0], &profs[1], &profs[2], &profs[3]};

  const auto first = sel.Choose(c4, 256U, 7U);
  EXPECT_EQ(first.width, 0U);
  EXPECT_FALSE(first.probing);

  // Sustained low acceptance: mostly w == 0, with bounded periodic probes that back off.
  int zero_steps = 0;
  int probe_steps = 0;
  for (int step = 0; step < 80; ++step) {
    const auto c = sel.Choose(c4, 256U, 7U);
    if (c.probing) {
      ++probe_steps;
      EXPECT_GE(c.width, 1U);
      for (auto& p : profs) p.Observe(ProposalSource::kLearnedDrafter, c.width, 0U);
      sel.ObserveStep(c4, 256U, c, /*ceiling_clipped=*/false);
    } else {
      ++zero_steps;
      EXPECT_EQ(c.width, 0U);
      sel.ObserveStep(c4, 256U, c, /*ceiling_clipped=*/false);
    }
  }
  EXPECT_GT(zero_steps, 70);
  EXPECT_GE(probe_steps, 1);
  EXPECT_LE(probe_steps, 4);

  // Regime shift to high-acceptance code: periodic probe detects full acceptance
  // and smoothly re-enables drafting (non-probing width > 0).
  bool reenabled = false;
  for (int step = 0; step < 300; ++step) {
    const auto c = sel.Choose(c4, 256U, 7U);
    if (c.width > 0U && !c.probing) {
      reenabled = true;
      break;
    }
    if (c.width > 0U) {
      for (auto& p : profs) p.Observe(ProposalSource::kLearnedDrafter, c.width, c.width);
      sel.ObserveStep(c4, 256U, c, /*ceiling_clipped=*/true);
    } else {
      sel.ObserveStep(c4, 256U, c, /*ceiling_clipped=*/false);
    }
  }
  EXPECT_TRUE(reenabled);
}

TEST(VerifyWidthSelectorTest, PlainCalibrationProbeAndC1HighAcceptanceUnregressed) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7U);

  // C=4 with moderate acceptance (E(2) ~ 1.65) where uncalibrated prior picks w > 0,
  // but real timings have plain = 30 ms vs w=2 = 55 ms (1.65/55 = 0.030 < 1/30 = 0.0333).
  std::array<AcceptanceProfile, 4> profs;
  for (auto& p : profs) {
    for (int i = 0; i < 20; ++i) {
      p.Observe(ProposalSource::kLearnedDrafter, 3U, (i % 2 == 0) ? 1U : 0U);
    }
  }
  const std::array<const AcceptanceProfile*, 4> c4{&profs[0], &profs[1], &profs[2], &profs[3]};

  // Multi-slot C=4 calibrates plain_ms FIRST (w == 0, !probing) before running
  // speculative waves.
  const auto cal = sel.Choose(c4, 256U, 7U);
  EXPECT_EQ(cal.width, 0U);
  EXPECT_FALSE(cal.probing);
  sel.ObserveStep(c4, 256U, cal);
  sel.ObserveCost(4U, 0U, 0U, 30.0);

  // Record 2 steady-state positive-width steps at w=2 (55 ms).
  for (int step = 0; step < 2; ++step) {
    const auto s = sel.Choose(c4, 256U, 7U);
    if (step == 0) EXPECT_GE(s.width, 1U);
    sel.ObserveStep(c4, 256U, s);
    sel.ObserveCost(4U, 0U, 2U, 55.0);
  }

  // Now plain_ms = 30 ms is calibrated against anchored w=2 = 55 ms: w == 0 wins.
  EXPECT_TRUE(sel.CostModel(4U, 0U).plain_calibrated);
  const auto after = sel.Choose(c4, 256U, 7U);
  EXPECT_EQ(after.width, 0U);
  EXPECT_FALSE(after.probing);

  // High-acceptance C=1 code stays at w == 7 and does not trigger a plain probe.
  AcceptanceProfile code;
  for (int i = 0; i < 20; ++i) code.Observe(ProposalSource::kLearnedDrafter, 7U, 7U);
  const std::array<const AcceptanceProfile*, 1> c1{&code};
  sel.ObserveCost(1U, 0U, 7U, 35.0);
  sel.ObserveCost(1U, 0U, 7U, 35.0);
  for (int step = 0; step < 10; ++step) {
    const auto c = sel.Choose(c1, 256U, 7U);
    EXPECT_EQ(c.width, 7U) << step;
    EXPECT_FALSE(c.probing);
    sel.ObserveStep(c1, 256U, c, /*ceiling_clipped=*/true);
  }
}

TEST(VerifyWidthSelectorTest, ExportAndSeedCostsWarmStartAndLiveOverride) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector src(7U);

  // Calibrate two cells: (C=1, band=0) and (C=4, band=1).
  src.ObserveCost(1U, 0U, 0U, 12.0);
  src.ObserveCost(1U, 0U, 1U, 18.0);
  src.ObserveCost(1U, 0U, 3U, 22.0);
  src.ObserveCost(1U, 0U, 7U, 30.0);

  src.ObserveCost(4U, 1U, 0U, 30.0);
  src.ObserveCost(4U, 1U, 1U, 45.0);
  src.ObserveCost(4U, 1U, 2U, 50.0);
  src.ObserveCost(4U, 1U, 3U, 55.0);

  const auto exported = src.ExportCosts();
  ASSERT_EQ(exported.size(), 2U);

  // Seed a fresh selector: immediately starts warm without cold re-exploration.
  VerifyWidthSelector dst(7U);
  dst.SeedCosts(exported);

  const auto c1 = dst.CostModel(1U, 0U);
  EXPECT_TRUE(c1.calibrated);
  EXPECT_TRUE(c1.plain_calibrated);
  EXPECT_NEAR(c1.plain_ms, 12.0, 1e-6);
  EXPECT_NEAR(c1.c0, 16.0, 1e-6);
  EXPECT_NEAR(c1.c1, 2.0, 1e-6);

  const auto c4 = dst.CostModel(4U, 1U);
  EXPECT_TRUE(c4.calibrated);
  EXPECT_TRUE(c4.plain_calibrated);
  EXPECT_NEAR(c4.plain_ms, 30.0, 1e-6);
  EXPECT_NEAR(c4.c0, 40.0, 1e-6);
  EXPECT_NEAR(c4.c1, 5.0, 1e-6);

  // Export from seeded selector without new observations is lossless.
  EXPECT_EQ(dst.ExportCosts(), exported);

  // Seeded plain_ms skips the cold one-time plain calibration probe on C=4.
  std::array<AcceptanceProfile, 4> profs;
  for (auto& p : profs) {
    for (int i = 0; i < 20; ++i) {
      p.Observe(ProposalSource::kLearnedDrafter, 3U, 3U);
    }
  }
  const std::array<const AcceptanceProfile*, 4> c4_ptrs{&profs[0], &profs[1], &profs[2], &profs[3]};
  dst.ObserveCost(4U, 1U, 3U, 55.0);
  dst.ObserveCost(4U, 1U, 3U, 55.0);
  const auto first = dst.Choose(c4_ptrs, 4096U, 7U);
  EXPECT_GT(first.width, 0U);
  dst.ObserveStep(c4_ptrs, 4096U, first);
  const auto second = dst.Choose(c4_ptrs, 4096U, 7U);
  EXPECT_GT(second.width, 0U);  // no cold w == 0 probe fired

  // Live observations supersede seeded values once live OLS / live plain arrives.
  dst.ObserveCost(1U, 0U, 0U, 15.0);
  dst.ObserveCost(1U, 0U, 1U, 23.0);
  dst.ObserveCost(1U, 0U, 3U, 29.0);
  dst.ObserveCost(1U, 0U, 7U, 41.0);
  const auto updated = dst.CostModel(1U, 0U);
  EXPECT_TRUE(updated.calibrated);
  EXPECT_TRUE(updated.plain_calibrated);
  EXPECT_NEAR(updated.plain_ms, 15.0, 1e-6);
  EXPECT_NEAR(updated.c0, 20.0, 1e-6);
  EXPECT_NEAR(updated.c1, 3.0, 1e-6);

  // Bad / corrupt seeded cells (out-of-range, NaN, Inf, negative, zero c0)
  // are safely ignored without poisoning VerifyWidthSelector.
  VerifyWidthSelector guarded(7U);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const std::array<VerifyWidthSelector::PersistedCostCell, 6> bad_cells{{
      {.wave_width = 0U,
       .context_band = 0U,
       .plain_ms = 5.0,
       .c0 = 6.0,
       .c1 = 1.0,
       .calibrated = true,
       .plain_calibrated = true},
      {.wave_width = VerifyWidthSelector::kMaxWaveWidth + 1U,
       .context_band = 0U,
       .plain_ms = 5.0,
       .c0 = 6.0,
       .c1 = 1.0,
       .calibrated = true,
       .plain_calibrated = true},
      {.wave_width = 1U,
       .context_band = static_cast<std::uint32_t>(VerifyWidthSelector::kContextBands),
       .plain_ms = 5.0,
       .c0 = 6.0,
       .c1 = 1.0,
       .calibrated = true,
       .plain_calibrated = true},
      {.wave_width = 1U,
       .context_band = 0U,
       .plain_ms = nan,
       .c0 = inf,
       .c1 = 1.0,
       .calibrated = true,
       .plain_calibrated = true},
      {.wave_width = 1U,
       .context_band = 0U,
       .plain_ms = -5.0,
       .c0 = 0.0,
       .c1 = -1.0,
       .calibrated = true,
       .plain_calibrated = true},
      {.wave_width = 1U,
       .context_band = 0U,
       .plain_ms = 1e-9,
       .c0 = 10.0,
       .c1 = -0.1,
       .calibrated = true,
       .plain_calibrated = true},
  }};
  guarded.SeedCosts(bad_cells);
  EXPECT_TRUE(guarded.ExportCosts().empty());
  const auto uncal = guarded.CostModel(1U, 0U);
  EXPECT_FALSE(uncal.calibrated);
  EXPECT_FALSE(uncal.plain_calibrated);
}

TEST(VerifyWidthSelectorTest, ObserveVerifyOnlyCostDerivesPlainMsWithoutW0) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7U);

  // Calibrate w >= 1 OLS: c0 = 15.0 ms, c1 = 2.0 ms/row. Never observe w == 0.
  sel.ObserveCost(1U, 0U, 1U, 17.0);
  sel.ObserveCost(1U, 0U, 3U, 21.0);
  sel.ObserveCost(1U, 0U, 7U, 29.0);
  const auto before = sel.CostModel(1U, 0U);
  ASSERT_TRUE(before.calibrated);
  EXPECT_FALSE(before.plain_calibrated);
  EXPECT_NEAR(before.c0, 15.0, 1e-6);
  EXPECT_NEAR(before.c1, 2.0, 1e-6);

  // Uniform history-preempted verify of 5 drafts takes 21.0 ms = 11.0 + 2.0 * 5.
  sel.ObserveVerifyOnlyCost(1U, 0U, 5U, 21.0);
  const auto after = sel.CostModel(1U, 0U);
  EXPECT_TRUE(after.calibrated);
  EXPECT_TRUE(after.plain_calibrated);
  EXPECT_NEAR(after.plain_ms, 11.0, 1e-6);

  // Small-width live update refines derived plain_ms via EMA.
  sel.ObserveVerifyOnlyCost(1U, 0U, 2U, 13.0);  // derived = 13.0 - 4.0 = 9.0 -> avg = 10.0
  const auto refined = sel.CostModel(1U, 0U);
  EXPECT_TRUE(refined.plain_calibrated);
  EXPECT_NEAR(refined.plain_ms, 10.0, 1e-6);

  // Deferred derivation: verify-only observed before OLS calibrates c1 still
  // unlocks plain_calibrated once OLS finishes.
  sel.ObserveVerifyOnlyCost(2U, 0U, 4U, 28.0);
  EXPECT_FALSE(sel.CostModel(2U, 0U).plain_calibrated);
  sel.ObserveCost(2U, 0U, 1U, 26.0);
  sel.ObserveCost(2U, 0U, 2U, 29.0);
  sel.ObserveCost(2U, 0U, 3U, 32.0);  // c0 = 23.0, c1 = 3.0 -> plain = 28.0 - 12.0 = 16.0
  const auto deferred = sel.CostModel(2U, 0U);
  EXPECT_TRUE(deferred.calibrated);
  EXPECT_TRUE(deferred.plain_calibrated);
  EXPECT_NEAR(deferred.plain_ms, 16.0, 1e-6);
}

TEST(VerifyWidthSelectorTest, ObserveVerifyOnlyCostIgnoresOutOfDomainHistoryDrafts) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7U);

  // Calibrate w >= 1 OLS on [1..7]: c0 = 15.0 ms, c1 = 2.0 ms/row.
  sel.ObserveCost(1U, 0U, 1U, 17.0);
  sel.ObserveCost(1U, 0U, 3U, 21.0);
  sel.ObserveCost(1U, 0U, 7U, 29.0);
  ASSERT_TRUE(sel.CostModel(1U, 0U).calibrated);
  ASSERT_FALSE(sel.CostModel(1U, 0U).plain_calibrated);

  // Out-of-domain 16-row MoE history step (history_drafts == 15 > max_depth_ == 7)
  // must be ignored rather than deriving a distorted plain_ms.
  sel.ObserveVerifyOnlyCost(1U, 0U, 15U, 95.0);
  EXPECT_FALSE(sel.CostModel(1U, 0U).plain_calibrated);

  // Valid in-domain observation derives plain_ms = 21.0 - 2.0 * 5 = 11.0, and a
  // subsequent out-of-domain observation leaves plain_ms untouched.
  sel.ObserveVerifyOnlyCost(1U, 0U, 5U, 21.0);
  ASSERT_TRUE(sel.CostModel(1U, 0U).plain_calibrated);
  EXPECT_NEAR(sel.CostModel(1U, 0U).plain_ms, 11.0, 1e-6);
  sel.ObserveVerifyOnlyCost(1U, 0U, 15U, 95.0);
  EXPECT_NEAR(sel.CostModel(1U, 0U).plain_ms, 11.0, 1e-6);

  // Deferred path: out-of-domain verify-only observed before OLS calibrates must
  // not populate verify_only or unlock plain_calibrated once OLS finishes.
  sel.ObserveVerifyOnlyCost(2U, 0U, 15U, 95.0);
  sel.ObserveCost(2U, 0U, 1U, 26.0);
  sel.ObserveCost(2U, 0U, 2U, 29.0);
  sel.ObserveCost(2U, 0U, 3U, 32.0);
  EXPECT_TRUE(sel.CostModel(2U, 0U).calibrated);
  EXPECT_FALSE(sel.CostModel(2U, 0U).plain_calibrated);
}

TEST(VerifyWidthSelectorTest, DirectPlainProbeRunsDespiteDerivedPlainOnLowAcceptance) {
  using llmp::execution::VerifyWidthSelector;
  VerifyWidthSelector sel(7U);

  // Calibrate w >= 1 OLS: c0 = 15.0 ms, c1 = 2.0 ms/row, then derive plain_ms = 14.0 ms
  // from an in-domain verify-only step (no direct w == 0 observation yet).
  sel.ObserveCost(1U, 0U, 1U, 17.0);
  sel.ObserveCost(1U, 0U, 3U, 21.0);
  sel.ObserveCost(1U, 0U, 7U, 29.0);
  sel.ObserveVerifyOnlyCost(1U, 0U, 5U, 24.0);
  const auto derived_cost = sel.CostModel(1U, 0U);
  ASSERT_TRUE(derived_cost.calibrated);
  ASSERT_TRUE(derived_cost.plain_calibrated);
  EXPECT_NEAR(derived_cost.plain_ms, 14.0, 1e-6);

  // Low-acceptance prose (AvgExpectedTokens < 3.0) where best_w > 0 beats derived plain
  // (E(1) ~ 1.6, 1.6 / 17.0 = 0.094 > 1.0 / 14.0 = 0.071).
  AcceptanceProfile prose;
  for (int i = 0; i < 40; ++i) {
    prose.Observe(ProposalSource::kLearnedDrafter, 7U, (i % 5 < 3) ? 1U : 0U);
  }
  const std::array<const AcceptanceProfile*, 1> c1_prose{&prose};

  // Two steady-state non-cold-start steps advance last_best_width and steps_since_probe >= 1.
  for (int step = 0; step < 2; ++step) {
    const auto warmup = sel.Choose(c1_prose, 256U, 7U);
    ASSERT_GT(warmup.width, 0U) << step;
    ASSERT_FALSE(warmup.cold_start) << step;
    sel.ObserveStep(c1_prose, 256U, warmup);
  }

  // Next Choose() must still trigger the 1-time direct w == 0 plain calibration probe
  // because only derived_plain (not live timings[0] or seeded_plain) is present.
  const auto probe = sel.Choose(c1_prose, 256U, 7U);
  EXPECT_EQ(probe.width, 0U);
  EXPECT_FALSE(probe.probing);
  sel.ObserveStep(c1_prose, 256U, probe);
  sel.ObserveCost(1U, 0U, 0U, 14.0);

  // Once live timings[0] is observed, plain calibration probing stops and drafting resumes.
  for (int step = 0; step < 5; ++step) {
    const auto after = sel.Choose(c1_prose, 256U, 7U);
    EXPECT_GT(after.width, 0U) << step;
    sel.ObserveStep(c1_prose, 256U, after);
  }
}

TEST(VerifyBucketCostsTest, BucketIndexMonotoneInterpolationAndExtrapolation) {
  using llmp::execution::VerifyBucketCosts;
  EXPECT_EQ(VerifyBucketCosts::BucketIndex(0U), 0U);
  EXPECT_EQ(VerifyBucketCosts::BucketIndex(1U), 1U);
  EXPECT_EQ(VerifyBucketCosts::BucketIndex(2U), 2U);
  EXPECT_EQ(VerifyBucketCosts::BucketIndex(3U), 2U);
  EXPECT_EQ(VerifyBucketCosts::BucketIndex(4U), 3U);
  EXPECT_EQ(VerifyBucketCosts::BucketIndex(7U), 3U);
  EXPECT_EQ(VerifyBucketCosts::BucketIndex(8U), 4U);
  EXPECT_EQ(VerifyBucketCosts::BucketIndex(15U), 4U);

  VerifyBucketCosts costs;
  // Empty cell: analytical prior 1.0 + 0.025 * C * (rows - 1).
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 0U), 1.0, 1e-6);
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 2U), 1.0 + (0.025 * 3.0), 1e-6);
  EXPECT_NEAR(costs.EstimateMs(4U, 0U, 4U), 1.0 + (0.025 * 4.0 * 15.0), 1e-6);
  // Empty cell with linear fallback.
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 3U, 10.0, 2.0), 10.0 + (2.0 * 7.0), 1e-6);

  // Single observation at bucket 2 (rows = 4): extrapolates up and down via wave-scaled prior.
  costs.Observe(1U, 0U, 3U, 100.0);
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 2U), 100.0, 1e-6);
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 3U), 100.0 * (1.0 + (0.025 * 4.0)), 1e-6);
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 0U), 100.0 / (1.0 + (0.025 * 3.0)), 1e-6);

  // Nearest-band fallback when band 1 is empty at same C.
  EXPECT_NEAR(costs.EstimateMs(1U, 1U, 2U), 100.0, 1e-6);

  // Observe bucket 0 (rows = 1) at 55.0 ms:
  // - bucket 1 (rows = 2) is bracketed between rows=1 (55) and rows=4 (100): 55 + (1/3)*45 = 70.
  // - bucket 3 (rows = 8) extrapolates above hi=2 using measured slope (45 / 3 = 15 ms/row):
  //   100 + 15 * 4 = 160.
  costs.Observe(1U, 0U, 0U, 55.0);
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 1U), 70.0, 1e-6);
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 3U), 160.0, 1e-6);

  // Monotone floor: if bucket 3 is observed slightly below bucket 2 (e.g. 90 < 100),
  // EstimateMs floors it to 0.98 * 100 = 98.0.
  costs.Observe(1U, 0U, 7U, 90.0);
  EXPECT_NEAR(costs.EstimateMs(1U, 0U, 3U), 98.0, 1e-6);
}

TEST(VerifyBucketCostsTest, ExportSeedAndProbeBackoff) {
  using llmp::execution::VerifyBucketCosts;
  VerifyBucketCosts src;
  src.Observe(1U, 0U, 0U, 30.0);
  src.Observe(1U, 0U, 3U, 126.0);
  src.Observe(1U, 0U, 7U, 252.0);
  src.Observe(1U, 0U, 15U, 483.0);

  const auto exported = src.ExportCosts();
  ASSERT_EQ(exported.size(), 1U);
  EXPECT_EQ(exported[0].wave_width, 1U);
  EXPECT_EQ(exported[0].context_band, 0U);
  EXPECT_EQ(exported[0].observed_mask,
            static_cast<std::uint8_t>((1U << 0U) | (1U << 2U) | (1U << 3U) | (1U << 4U)));

  VerifyBucketCosts dst;
  dst.SeedCosts(exported);
  EXPECT_EQ(dst.Count(1U, 0U, 2U), VerifyBucketCosts::kSeededCount);
  EXPECT_NEAR(dst.EstimateMs(1U, 0U, 2U), 126.0, 1e-6);
  EXPECT_NEAR(dst.EstimateMs(1U, 0U, 3U), 252.0, 1e-6);
  EXPECT_NEAR(dst.EstimateMs(1U, 0U, 4U), 483.0, 1e-6);

  // Exponential probe backoff: 1 -> 16 -> 64 -> 256.
  EXPECT_TRUE(dst.ShouldProbe(2U, 0U, 3U));
  dst.RecordProbe(2U, 0U, 3U, /*won=*/false);
  EXPECT_FALSE(dst.ShouldProbe(2U, 0U, 3U));
  for (int i = 0; i < 15; ++i) dst.TickStep(2U, 0U);
  EXPECT_FALSE(dst.ShouldProbe(2U, 0U, 3U));
  dst.TickStep(2U, 0U);
  EXPECT_TRUE(dst.ShouldProbe(2U, 0U, 3U));

  dst.RecordProbe(2U, 0U, 3U, /*won=*/false);
  for (int i = 0; i < 63; ++i) dst.TickStep(2U, 0U);
  EXPECT_FALSE(dst.ShouldProbe(2U, 0U, 3U));
  dst.TickStep(2U, 0U);
  EXPECT_TRUE(dst.ShouldProbe(2U, 0U, 3U));

  dst.RecordProbe(2U, 0U, 3U, /*won=*/false);
  for (int i = 0; i < 255; ++i) dst.TickStep(2U, 0U);
  EXPECT_FALSE(dst.ShouldProbe(2U, 0U, 3U));
  dst.TickStep(2U, 0U);
  EXPECT_TRUE(dst.ShouldProbe(2U, 0U, 3U));
}

TEST(VerifyWidthSelectorTest, MtpDepth3DropsToPlainAtC4WhenPlainBeatsMtp) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(3U, /*autoregressive=*/true);
  AcceptanceProfile prose;
  // ~50% per-token acceptance (E(1)~1.5, E(2)~1.75, E(3)~1.875)
  for (int i = 0; i < 40; ++i) {
    prose.Observe(ProposalSource::kLearnedDrafter, 3U, (i % 2 == 0) ? 1U : 0U);
  }
  const std::array<const AcceptanceProfile*, 4> c4{&prose, &prose, &prose, &prose};
  const std::array<const AcceptanceProfile*, 1> c1{&prose};

  // Autoregressive MTP must ignore history-only verify steps (history_drafts >= 1)
  // for derived_plain estimation, relying only on direct w == 0 observations.
  sel.ObserveCost(4U, 0U, 1U, 62.0);
  sel.ObserveCost(4U, 0U, 2U, 73.0);
  sel.ObserveCost(4U, 0U, 3U, 85.0);
  sel.ObserveVerifyOnlyCost(4U, 0U, 3U, 42.0);
  EXPECT_FALSE(sel.CostModel(4U, 0U).plain_calibrated);

  // Direct plain observation via ObserveVerifyOnlyCost(..., 0U, ...) calibrates plain_ms
  // and drops C=4 MTP to plain decode (w == 0) when plain beats MTP.
  sel.ObserveVerifyOnlyCost(4U, 0U, 0U, 36.8);
  EXPECT_TRUE(sel.CostModel(4U, 0U).plain_calibrated);
  EXPECT_EQ(sel.Choose(c4, 256U, 3U).width, 0U);

  // Meanwhile at C=1: plain is 25.3 ms (39.5 tok/s), MTP w=1..3 is 29..34 ms
  // (faster per token than plain -> keeps drafting).
  sel.ObserveCost(1U, 0U, 0U, 25.3);
  sel.ObserveCost(1U, 0U, 1U, 29.0);
  sel.ObserveCost(1U, 0U, 2U, 31.5);
  sel.ObserveCost(1U, 0U, 3U, 34.0);
  EXPECT_GT(sel.Choose(c1, 256U, 3U).width, 0U);
}

TEST(VerifyWidthSelectorTest, BlockDepth15CanonicalBucketsProbesPlainAtC4AndDropsWhenPlainWins) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(15U, /*autoregressive=*/false);
  EXPECT_EQ(sel.max_depth(), 15U);
  const std::vector<std::uint32_t> expected15{0U, 1U, 2U, 3U, 4U, 5U, 7U, 11U, 15U};
  EXPECT_EQ(std::vector<std::uint32_t>(sel.buckets().begin(), sel.buckets().end()), expected15);

  // High-acceptance profile at C=1 with cheap per-row slope picks w = 15 via
  // ExpectedTokensExtended beyond AcceptanceProfile::kMaxDepth (7).
  AcceptanceProfile high_acc;
  for (int i = 0; i < 40; ++i) {
    high_acc.Observe(ProposalSource::kLearnedDrafter, 7U, 7U);
  }
  const std::array<const AcceptanceProfile*, 1> c1{&high_acc};
  sel.ObserveCost(1U, 0U, 0U, 10.0);
  sel.ObserveCost(1U, 0U, 3U, 12.0);
  sel.ObserveCost(1U, 0U, 7U, 13.0);
  sel.ObserveCost(1U, 0U, 15U, 15.0);
  EXPECT_TRUE(sel.CostModel(1U, 0U).calibrated);
  EXPECT_EQ(sel.Choose(c1, 256U, 15U).width, 15U);

  // Moderate-acceptance profile at C=4: uncalibrated plain_ms probes w = 0 FIRST
  // before running speculative waves, and switches to plain once measured
  // plain_ms beats draft+verify.
  AcceptanceProfile mod_acc;
  for (int i = 0; i < 40; ++i) {
    mod_acc.Observe(ProposalSource::kLearnedDrafter, 7U, (i % 2 == 0) ? 1U : 0U);
  }
  const std::array<const AcceptanceProfile*, 4> c4{&mod_acc, &mod_acc, &mod_acc, &mod_acc};
  EXPECT_FALSE(sel.CostModel(4U, 0U).plain_calibrated);
  const auto probe_plain = sel.Choose(c4, 256U, 15U);
  EXPECT_EQ(probe_plain.width, 0U);
  EXPECT_FALSE(probe_plain.probing);

  // Record fast plain decode (12 ms) and positive-width timings (30 / 45 ms):
  // selector stays at w == 0.
  sel.ObserveCost(4U, 0U, 0U, 12.0);
  sel.ObserveStep(c4, 256U, probe_plain);
  EXPECT_TRUE(sel.CostModel(4U, 0U).plain_calibrated);

  const auto s1 = sel.Choose(c4, 256U, 15U);
  EXPECT_GT(s1.width, 0U);
  sel.ObserveCost(4U, 0U, s1.width, 30.0);
  sel.ObserveStep(c4, 256U, s1);

  sel.ObserveCost(4U, 0U, 15U, 45.0);
  EXPECT_EQ(sel.Choose(c4, 256U, 15U).width, 0U);
}

TEST(VerifyWidthSelectorTest, UnsteadyAndColdSpikeDoNotPoisonObserveCost) {
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(3U, /*autoregressive=*/true);

  // Unsteady observations (e.g. graph capture / eager run) must be ignored.
  sel.ObserveCost(4U, 0U, 3U, 250.0, /*steady=*/false);
  sel.ObserveCost(4U, 0U, 0U, 120.0, /*steady=*/false);
  EXPECT_FALSE(sel.CostModel(4U, 0U).plain_calibrated);
  EXPECT_FALSE(sel.CostModel(4U, 0U).calibrated);

  // A cold first-sample spike (>2.5x slower than sample #2) is replaced when
  // the steady second sample arrives instead of poisoning the mean.
  sel.ObserveCost(4U, 0U, 3U, 95.0, /*steady=*/true);
  sel.ObserveCost(4U, 0U, 3U, 30.0, /*steady=*/true);
  sel.ObserveCost(4U, 0U, 0U, 18.0, /*steady=*/true);
  const auto lc = sel.CostModel(4U, 0U);
  EXPECT_TRUE(lc.plain_calibrated);
  EXPECT_NEAR(lc.plain_ms, 18.0, 1e-6);
  EXPECT_NEAR(lc.At(3U), 30.0, 1e-3);
}

TEST(VerifyBucketCostsTest, ReplacesColdFirstWaveSpike) {
  using llmp::execution::VerifyBucketCosts;

  VerifyBucketCosts buckets;
  // Cold first-wave spike (100 ms) followed by a warm steady wave (30 ms):
  // the bucket settles on the faster of its first two samples.
  buckets.Observe(4U, 0U, 3U, 100.0);
  EXPECT_TRUE(buckets.IsObserved(4U, 0U, 2U));
  EXPECT_FALSE(buckets.IsSettled(4U, 0U, 2U));
  EXPECT_EQ(buckets.Count(4U, 0U, 2U), 1U);
  EXPECT_NEAR(buckets.EstimateMs(4U, 0U, 2U), 100.0, 1e-6);

  buckets.Observe(4U, 0U, 3U, 30.0);
  EXPECT_EQ(buckets.Count(4U, 0U, 2U), 2U);
  EXPECT_TRUE(buckets.IsSettled(4U, 0U, 2U));
  EXPECT_NEAR(buckets.EstimateMs(4U, 0U, 2U), 30.0, 1e-6);

  // Settled, later samples follow the EMA.
  buckets.Observe(4U, 0U, 3U, 34.0);
  EXPECT_EQ(buckets.Count(4U, 0U, 2U), 3U);
  EXPECT_NEAR(buckets.EstimateMs(4U, 0U, 2U), 31.0, 1e-6);
}

// M6 F50: a slow first sample (here 2x, under the old 2.5x replacement rule)
// must neither stand as the bucket's settled cost nor price it out of
// exploration: the probe weighs it by what the other buckets predict.
TEST(VerifyBucketCostsTest, SlowFirstSampleStaysUnsettledAndProbesByItsNeighbours) {
  using llmp::execution::VerifyBucketCosts;

  VerifyBucketCosts buckets;
  for (int i = 0; i < 2; ++i) {
    buckets.Observe(1U, 0U, 0U, 26.0);
    buckets.Observe(1U, 0U, 3U, 37.0);
  }
  buckets.Observe(1U, 0U, 7U, 110.0);  // cold: steady waves take about 54 ms
  EXPECT_FALSE(buckets.IsSettled(1U, 0U, 3U));
  EXPECT_NEAR(buckets.EstimateMs(1U, 0U, 3U), 110.0, 1e-6);
  // Extrapolated from buckets 0 and 2: 37 + (37 - 26) / 3 * 4 rows.
  EXPECT_NEAR(buckets.ProbeEstimateMs(1U, 0U, 3U), 37.0 + (11.0 / 3.0 * 4.0), 1e-6);
  // An unobserved bucket's probe estimate is its ordinary estimate.
  EXPECT_NEAR(buckets.ProbeEstimateMs(1U, 0U, 1U), buckets.EstimateMs(1U, 0U, 1U), 1e-9);

  buckets.Observe(1U, 0U, 7U, 54.0);
  EXPECT_TRUE(buckets.IsSettled(1U, 0U, 3U));
  EXPECT_NEAR(buckets.EstimateMs(1U, 0U, 3U), 54.0, 1e-6);

  // A persisted cost seeds a bucket as one sample: the next service confirms it.
  VerifyBucketCosts seeded;
  seeded.SeedCosts(buckets.ExportCosts());
  EXPECT_TRUE(seeded.IsObserved(1U, 0U, 3U));
  EXPECT_FALSE(seeded.IsSettled(1U, 0U, 3U));
  seeded.Observe(1U, 0U, 7U, 50.0);
  EXPECT_TRUE(seeded.IsSettled(1U, 0U, 3U));
  EXPECT_NEAR(seeded.EstimateMs(1U, 0U, 3U), 50.0, 1e-6);
}

TEST(VerifyWidthSelectorTest, MultiSlotC4PlainProbeAndObserveStepReEnablesWiderProbe) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(15U, /*autoregressive=*/false);
  std::array<AcceptanceProfile, 4> profs{};
  const std::array<const AcceptanceProfile*, 4> c4{&profs[0], &profs[1], &profs[2], &profs[3]};

  // Observe moderate-low acceptance (~1.5 tok/step) across C=4 slots past cold
  // start so the analytical prior initially prefers w > 0.
  for (std::uint64_t step = 0; step < VerifyWidthSelector::kColdStartSteps; ++step) {
    for (auto& p : profs) p.Observe(ProposalSource::kLearnedDrafter, 3U, 1U);
  }
  sel.ObserveCost(4U, 0U, 3U, 26.0);
  sel.ObserveCost(4U, 0U, 5U, 32.0);
  sel.ObserveCost(4U, 0U, 5U, 32.0);

  // Multi-slot plain-first calibration probe fires immediately and caps
  // attempts at kMaxPlainProbeAttempts if plain_ms cannot be observed (e.g.
  // unsteady waves).
  for (std::uint8_t a = 0; a < VerifyWidthSelector::kMaxPlainProbeAttempts; ++a) {
    const auto probe = sel.Choose(c4, 256U, 4U);
    EXPECT_EQ(probe.width, 0U);
    EXPECT_FALSE(probe.probing);
    sel.ObserveStep(c4, 256U, probe);
  }
  EXPECT_GT(sel.Choose(c4, 256U, 4U).width, 0U);

  // Once plain_ms is observed (10 ms vs 32 ms), calibrated plain wins at C=4
  // and ObserveStep(w=0) advances steps_since_probe until a wider probe fires.
  sel.ObserveCost(4U, 0U, 0U, 10.0);
  EXPECT_EQ(sel.Choose(c4, 256U, 4U).width, 0U);
  bool saw_wider_probe = false;
  for (std::uint32_t step = 0; step <= VerifyWidthSelector::kMaxProbeInterval; ++step) {
    const auto s = sel.Choose(c4, 256U, 4U);
    if (s.probing && s.width > 0U) {
      saw_wider_probe = true;
      break;
    }
    EXPECT_EQ(s.width, 0U);
    sel.ObserveStep(c4, 256U, s);
  }
  EXPECT_TRUE(saw_wider_probe);
}

TEST(VerifyWidthSelectorTest,
     C4LosingSpeculativeExitsColdStartEarlyBacksOffFromRepaymentAndPreservesAcrossBands) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(15U, /*autoregressive=*/false);
  // Calibrate C=4 band 0 with measured plain (39 ms) vs speculative w=3 (108 ms),
  // matching a 2.77x draft+verify cost ratio where moderate acceptance (~1.9 tok/slot)
  // loses to plain decode.
  sel.ObserveCost(4U, 0U, 0U, 39.0);
  sel.ObserveCost(4U, 0U, 3U, 108.0);
  sel.ObserveCost(4U, 0U, 3U, 108.0);

  // Fresh C=4 prose batch: requires at least 2 verify steps before
  // early-plain-exit disables the drafter (never tripped by 1 noisy wave).
  std::array<AcceptanceProfile, 4> prose{};
  const std::array<const AcceptanceProfile*, 4> c4_prose{&prose[0], &prose[1], &prose[2],
                                                         &prose[3]};
  const auto first_cold = sel.Choose(c4_prose, 256U, 4U);
  EXPECT_TRUE(first_cold.cold_start);
  EXPECT_EQ(first_cold.width, 3U);
  for (auto& p : prose) p.Observe(ProposalSource::kLearnedDrafter, 3U, 1U);
  const auto after_one = sel.Choose(c4_prose, 256U, 4U);
  EXPECT_TRUE(after_one.cold_start);
  EXPECT_EQ(after_one.width, 3U);
  for (auto& p : prose) p.Observe(ProposalSource::kLearnedDrafter, 3U, 1U);
  const auto after_two = sel.Choose(c4_prose, 256U, 4U);
  EXPECT_FALSE(after_two.cold_start);
  EXPECT_EQ(after_two.width, 0U);
  EXPECT_FALSE(after_two.probing);

  // Fresh C=4 80-85% code batch (2/3 accepted on both steps): despite the
  // weight-1 0.5 prior dragging posterior E(3) below 2.77, empirical acceptance
  // beats plain so it must NOT exit cold-start early.
  std::array<AcceptanceProfile, 4> code{};
  const std::array<const AcceptanceProfile*, 4> c4_code{&code[0], &code[1], &code[2], &code[3]};
  for (int step = 0; step < 2; ++step) {
    const auto s = sel.Choose(c4_code, 256U, 4U);
    EXPECT_TRUE(s.cold_start) << step;
    for (auto& p : code) p.Observe(ProposalSource::kLearnedDrafter, 3U, 2U);
  }
  const auto code_step2 = sel.Choose(c4_code, 256U, 4U);
  EXPECT_TRUE(code_step2.cold_start);
  EXPECT_EQ(code_step2.width, 3U);

  // Sustained prose over 250 steps: failed probes back off from the actual
  // repayment interval (~77 -> ~154 -> 256), burning at most 2 probes in 250 steps.
  for (int i = 0; i < 20; ++i) {
    for (auto& p : prose) p.Observe(ProposalSource::kLearnedDrafter, 3U, 1U);
  }
  sel.ResetProbeState();
  int probes = 0;
  for (int step = 0; step < 250; ++step) {
    const auto s = sel.Choose(c4_prose, 256U, 4U);
    if (s.probing) {
      ++probes;
      EXPECT_GT(s.width, 0U);
    } else {
      EXPECT_EQ(s.width, 0U);
    }
    sel.ObserveStep(c4_prose, 256U, s, /*ceiling_clipped=*/false);
  }
  EXPECT_LE(probes, 2);

  // Crossing from band 0 (< 2048) into band 1 (>= 2048) preserves the measured
  // draft+verify vs plain ratio both before and after band 1 observes plain_ms,
  // staying on w == 0 without flipping back to speculative, and ExportCosts()
  // never exports an inherited band as calibrated.
  sel.ResetProbeState();
  EXPECT_EQ(sel.Choose(c4_prose, 2048U, 4U).width, 0U);
  EXPECT_FALSE(sel.CostModel(4U, 1U).plain_calibrated);
  EXPECT_FALSE(sel.CostModel(4U, 1U).calibrated);
  const auto exported_before_band1 = sel.ExportCosts();
  ASSERT_EQ(exported_before_band1.size(), 1U);
  EXPECT_EQ(exported_before_band1[0].context_band, 0U);

  sel.ObserveCost(4U, 1U, 0U, 40.0);
  const auto band1_cost = sel.CostModel(4U, 1U);
  EXPECT_TRUE(band1_cost.plain_calibrated);
  EXPECT_FALSE(band1_cost.calibrated);
  EXPECT_NEAR(band1_cost.plain_ms, 40.0, 1e-6);
  EXPECT_GT(band1_cost.At(3U), 100.0);
  EXPECT_EQ(sel.Choose(c4_prose, 2048U, 4U).width, 0U);
  const auto exported_after_band1 = sel.ExportCosts();
  ASSERT_EQ(exported_after_band1.size(), 2U);
  for (const auto& cell : exported_after_band1) {
    if (cell.context_band == 1U) {
      EXPECT_TRUE(cell.plain_calibrated);
      EXPECT_FALSE(cell.calibrated);
      EXPECT_NEAR(cell.plain_ms, 40.0, 1e-6);
      EXPECT_EQ(cell.c0, 0.0);
      EXPECT_EQ(cell.c1, 0.0);
    }
  }
}

TEST(VerifyWidthSelectorTest, ForcedSpeculativeNeverSelectsPlainOrProbesPlain) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(7U, /*autoregressive=*/false);
  // Seed positive-width timings without plain_ms first (conditions that normally
  // trigger a one-time w == 0 plain-decode calibration probe).
  sel.ObserveCost(1U, 0U, 1U, 50.0);
  sel.ObserveCost(1U, 0U, 3U, 70.0);
  sel.ObserveCost(1U, 0U, 7U, 110.0);

  AcceptanceProfile low;
  for (int i = 0; i < 40; ++i) {
    low.Observe(ProposalSource::kLearnedDrafter, 7U, 0U);
  }
  const std::array<const AcceptanceProfile*, 1> c1{&low};

  for (int step = 0; step < 10; ++step) {
    const auto forced = sel.Choose(c1, 256U, 7U, /*allow_plain=*/false);
    EXPECT_GE(forced.width, 1U) << "step=" << step;
    sel.ObserveStep(c1, 256U, forced, /*ceiling_clipped=*/false, /*allow_plain=*/false);
  }

  // Now inject an overwhelmingly fast plain_ms (5 ms vs 50+ ms draft+verify):
  // allow_plain = true must choose w == 0, while allow_plain = false must still
  // choose a positive bucket >= 1.
  sel.ObserveCost(1U, 0U, 0U, 5.0);
  EXPECT_EQ(sel.Choose(c1, 256U, 7U, /*allow_plain=*/true).width, 0U);
  for (int step = 0; step < 10; ++step) {
    const auto forced = sel.Choose(c1, 256U, 7U, /*allow_plain=*/false);
    EXPECT_GE(forced.width, 1U) << "after plain_ms step=" << step;
    sel.ObserveStep(c1, 256U, forced, /*ceiling_clipped=*/false, /*allow_plain=*/false);
  }

  // Also verify multi-slot cold-start early-plain-exit is suppressed when allow_plain = false.
  VerifyWidthSelector sel_c4(7U, /*autoregressive=*/false);
  sel_c4.ObserveCost(4U, 0U, 0U, 5.0);
  sel_c4.ObserveCost(4U, 0U, 3U, 120.0);
  std::array<AcceptanceProfile, 4> cold;
  for (auto& p : cold) {
    p.Observe(ProposalSource::kLearnedDrafter, 3U, 0U);
    p.Observe(ProposalSource::kLearnedDrafter, 3U, 0U);
  }
  const std::array<const AcceptanceProfile*, 4> c4{&cold[0], &cold[1], &cold[2], &cold[3]};
  EXPECT_EQ(sel_c4.Choose(c4, 256U, 4U, /*allow_plain=*/true).width, 0U);
  EXPECT_GE(sel_c4.Choose(c4, 256U, 4U, /*allow_plain=*/false).width, 1U);
}

TEST(VerifyWidthSelectorTest, C2DeepDrafterCapsColdStartCalibratesPlainFirstAndExitsEarly) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  // Deep autoregressive drafter (max_depth = 15) at C=2 caps cold-start to <= 3,
  // while deep parallel block drafter (max_depth = 15, !autoregressive) holds
  // at compact_wave_cap() == 7 unless c0 > 1.5 * plain_ms indicates contention.
  VerifyWidthSelector ar15(15U, /*autoregressive=*/true);
  VerifyWidthSelector sel15(15U, /*autoregressive=*/false);
  std::array<AcceptanceProfile, 2> profs{};
  const std::array<const AcceptanceProfile*, 2> c2{&profs[0], &profs[1]};

  EXPECT_EQ(ar15.Choose(c2, 256U, 15U, /*allow_plain=*/false).width, 3U);

  const auto plain_first = sel15.Choose(c2, 256U, 15U, /*allow_plain=*/true);
  EXPECT_EQ(plain_first.width, 0U);
  EXPECT_FALSE(plain_first.cold_start);
  EXPECT_FALSE(plain_first.probing);

  const auto forced_cold = sel15.Choose(c2, 256U, 15U, /*allow_plain=*/false);
  EXPECT_TRUE(forced_cold.cold_start);
  EXPECT_EQ(forced_cold.width, 7U);

  // 2) Record plain_ms = 18 ms: before high overhead is observed, C=2 cold-start
  //    starts at compact_wave_cap() == 7. Once w = 7 cost (70 ms -> c0 > 1.5 * 18)
  //    shows contention, cold-start drops back to w = 3, and at 4 slot-steps
  //    exits early to plain decode when allow_plain=true.
  sel15.ObserveStep(c2, 256U, plain_first);
  sel15.ObserveCost(2U, 0U, 0U, 18.0);
  const auto cold0 = sel15.Choose(c2, 256U, 15U, /*allow_plain=*/true);
  EXPECT_TRUE(cold0.cold_start);
  EXPECT_EQ(cold0.width, 7U);

  sel15.ObserveCost(2U, 0U, 7U, 70.0);
  for (auto& p : profs) p.Observe(ProposalSource::kLearnedDrafter, 7U, 1U);

  const auto cold1 = sel15.Choose(c2, 256U, 15U, /*allow_plain=*/true);
  EXPECT_TRUE(cold1.cold_start);
  EXPECT_EQ(cold1.width, 3U);

  sel15.ObserveCost(2U, 0U, 3U, 55.0);
  for (auto& p : profs) p.Observe(ProposalSource::kLearnedDrafter, 3U, 1U);

  const auto early_exit = sel15.Choose(c2, 256U, 15U, /*allow_plain=*/true);
  EXPECT_FALSE(early_exit.cold_start);
  EXPECT_EQ(early_exit.width, 0U);
  EXPECT_FALSE(early_exit.probing);

  const auto forced_after = sel15.Choose(c2, 256U, 15U, /*allow_plain=*/false);
  EXPECT_GE(forced_after.width, 1U);

  // 3) Even with max_depth == 7, C=2 caps cold-start to <= 3 when C=1 or C=2
  //    already shows c0 > 1.5 * plain_ms.
  VerifyWidthSelector sel7(7U, /*autoregressive=*/false);
  sel7.ObserveCost(1U, 0U, 0U, 12.0);
  sel7.ObserveCost(1U, 0U, 1U, 24.0);
  sel7.ObserveCost(1U, 0U, 3U, 28.0);
  sel7.ObserveCost(1U, 0U, 7U, 36.0);  // c0 = 22.0 > 1.5 * 12.0 = 18.0
  sel7.ObserveCost(2U, 0U, 0U, 18.0);
  std::array<AcceptanceProfile, 2> fresh7{};
  const std::array<const AcceptanceProfile*, 2> c2_fresh7{&fresh7[0], &fresh7[1]};
  const auto c2_capped = sel7.Choose(c2_fresh7, 256U, 7U, /*allow_plain=*/true);
  EXPECT_TRUE(c2_capped.cold_start);
  EXPECT_EQ(c2_capped.width, 3U);
}

TEST(VerifyWidthSelectorTest, DeepParallelBlockDrafterColdStartByWaveWidthAndBand) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel15(15U, /*autoregressive=*/false);
  sel15.ObserveCost(2U, 0U, 0U, 18.0);
  sel15.ObserveCost(2U, 1U, 0U, 20.0);
  sel15.ObserveCost(2U, 2U, 0U, 24.0);
  sel15.ObserveCost(2U, 3U, 0U, 32.0);
  sel15.ObserveCost(4U, 0U, 0U, 22.0);
  sel15.ObserveCost(4U, 1U, 0U, 24.0);
  sel15.ObserveCost(4U, 2U, 0U, 28.0);
  sel15.ObserveCost(4U, 3U, 0U, 38.0);

  std::array<AcceptanceProfile, 5> profs{};
  const std::array<const AcceptanceProfile*, 1> c1{&profs[0]};
  const std::array<const AcceptanceProfile*, 2> c2{&profs[0], &profs[1]};
  const std::array<const AcceptanceProfile*, 4> c4{&profs[0], &profs[1], &profs[2], &profs[3]};
  const std::array<const AcceptanceProfile*, 5> c5{&profs[0], &profs[1], &profs[2], &profs[3],
                                                   &profs[4]};

  // Bands 0..2 (< 32K): C=1 holds at full 15, C=2/C=4 hold at compact_wave_cap() == 7.
  for (const std::uint32_t past : {256U, 4096U, 16384U}) {
    const auto s1 = sel15.Choose(c1, past, 15U);
    EXPECT_TRUE(s1.cold_start);
    EXPECT_EQ(s1.width, 15U);

    const auto s2 = sel15.Choose(c2, past, 15U);
    EXPECT_TRUE(s2.cold_start);
    EXPECT_EQ(s2.width, 7U);

    const auto s4 = sel15.Choose(c4, past, 15U);
    EXPECT_TRUE(s4.cold_start);
    EXPECT_EQ(s4.width, 7U);
  }

  // Band 3 (>= 32K) and C >= 5 fall back to <= 3 cold-start cap.
  EXPECT_EQ(sel15.Choose(c1, 32768U, 15U).width, 3U);
  EXPECT_EQ(sel15.Choose(c2, 32768U, 15U).width, 3U);
  EXPECT_EQ(sel15.Choose(c4, 32768U, 15U).width, 3U);
  EXPECT_EQ(sel15.Choose(c5, 256U, 15U, /*allow_plain=*/false).width, 3U);
}

TEST(VerifyWidthSelectorTest, ResetProbeStatePreservesMultiSlotBackoffWhenPlainWon) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(15U, /*autoregressive=*/false);
  // Plain = 20 ms (0.05 tok/ms), w >= 1 = 44 + 4*w ms (w=1: 48, w=2: 52, w=3: 56).
  sel.ObserveCost(2U, 0U, 0U, 20.0);
  sel.ObserveCost(2U, 0U, 1U, 48.0);
  sel.ObserveCost(2U, 0U, 2U, 52.0);
  sel.ObserveCost(2U, 0U, 3U, 56.0);

  // Even after low-acceptance observations, IsHopeless(profiles, 0, wider)
  // evaluates from current=0 (1 + wider) so plain decode never permanently
  // blocks mid-request prose->code recovery; instead RepaymentInterval +
  // exponential backoff cap probe overhead.
  std::array<AcceptanceProfile, 2> low{};
  for (auto& p : low) {
    for (int i = 0; i < 10; ++i) p.Observe(ProposalSource::kLearnedDrafter, 3U, 0U);
  }
  const std::array<const AcceptanceProfile*, 2> c2_low{&low[0], &low[1]};
  EXPECT_FALSE(sel.IsHopeless(c2_low, 0U, 3U, 2U, 0U));

  // ResetProbeState() preserves multi-slot backoff_interval when last_best_width == 0:
  // run until first probe fires and fails (backing off interval past repayment),
  // call ResetProbeState(), and verify no probe fires within the original interval.
  int first_probe = -1;
  for (int step = 0; step < 200; ++step) {
    const auto s = sel.Choose(c2_low, 256U, 3U);
    sel.ObserveStep(c2_low, 256U, s, /*ceiling_clipped=*/false);
    if (s.probing) {
      first_probe = step;
      break;
    }
  }
  ASSERT_GT(first_probe, 0);

  sel.ResetProbeState();
  for (int step = 0; step <= first_probe; ++step) {
    const auto s = sel.Choose(c2_low, 256U, 3U);
    EXPECT_FALSE(s.probing) << "reset wiped multi-slot backoff at step=" << step;
    sel.ObserveStep(c2_low, 256U, s, /*ceiling_clipped=*/false);
  }
}

TEST(VerifyWidthSelectorTest, CompactWaveCapLiftsForParallelBlockDraftersOnly) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector ar_sel(15U, /*autoregressive=*/true);
  VerifyWidthSelector blk_sel(15U, /*autoregressive=*/false);
  EXPECT_EQ(ar_sel.compact_wave_cap(), VerifyWidthSelector::kCompactWaveCap);
  EXPECT_EQ(blk_sel.compact_wave_cap(), VerifyWidthSelector::kBlockCompactWaveCap);
  EXPECT_EQ(VerifyWidthSelector::kCompactWaveCap, 3U);
  EXPECT_EQ(VerifyWidthSelector::kBlockCompactWaveCap, 7U);

  // Calibrate flat per-row verify slope at C=4 so w=7 beats w=3 on tok/ms when
  // acceptance reaches ~3.1 (< kHighAcceptanceE3 = 3.4) over depths 1..7.
  for (VerifyWidthSelector* sel : {&ar_sel, &blk_sel}) {
    sel->ObserveCost(4U, 0U, 0U, 20.0);
    sel->ObserveCost(4U, 0U, 1U, 21.0);
    sel->ObserveCost(4U, 0U, 3U, 22.0);
    sel->ObserveCost(4U, 0U, 7U, 24.0);
  }

  std::array<AcceptanceProfile, 4> profs{};
  for (auto& p : profs) {
    // 50% of steps accept 7 drafts, 50% accept 0 -> E(3) ~ 2.4 < 3.4, E(7) ~ 4.5 < 6.6
    // (scaled threshold 1.0 + 0.80 * 7 = 6.6 prevents lifting to w=15 on 50% acceptance).
    for (int i = 0; i < 20; ++i) {
      p.Observe(ProposalSource::kLearnedDrafter, 7U, (i % 2 == 0) ? 7U : 0U);
    }
  }
  const std::array<const AcceptanceProfile*, 4> c4{&profs[0], &profs[1], &profs[2], &profs[3]};

  // Autoregressive drafter stays capped at kCompactWaveCap (3).
  const auto ar_choice = ar_sel.Choose(c4, 256U, 15U);
  EXPECT_LE(ar_choice.width, 3U);

  // Parallel block drafter lifts the C>=4 compact cap to 7 (allowing w=7, while
  // still capping max_depth=15 to <= 7 when E(7) < 1.0 + 0.80 * 7 = 6.6).
  const auto blk_choice = blk_sel.Choose(c4, 256U, 15U);
  EXPECT_EQ(blk_choice.width, 7U);
}

TEST(VerifyWidthSelectorTest, MoeBlockColdStartCapsByBatchExpandsAndRequiresTwoStepsForPlainExit) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  for (const std::uint32_t max_depth : {7U, 15U}) {
    VerifyWidthSelector sel(max_depth, /*autoregressive=*/false, /*is_moe=*/true);
    VerifyWidthSelector dense_sel(max_depth, /*autoregressive=*/false, /*is_moe=*/false);
    VerifyWidthSelector ar_moe_sel(max_depth, /*autoregressive=*/true, /*is_moe=*/true);
    EXPECT_TRUE(sel.is_moe());
    // MoE-aware base slope prior (0.16 * c) applies only to MoE block
    // drafters; dense models and MoE + autoregressive drafters keep the dense prior.
    EXPECT_NEAR(sel.CostModel(1U, 0U).c1, 0.16, 1e-6);
    EXPECT_NEAR(sel.CostModel(2U, 0U).c1, 0.32, 1e-6);
    EXPECT_NEAR(sel.CostModel(3U, 0U).c1, 0.48, 1e-6);
    EXPECT_NEAR(sel.CostModel(4U, 0U).c1, 0.64, 1e-6);
    EXPECT_NEAR(sel.CostModel(1U, 2U).c1, 0.16 * 1.30, 1e-6);
    EXPECT_NEAR(ar_moe_sel.CostModel(1U, 0U).c1, dense_sel.CostModel(1U, 0U).c1, 1e-6);
    EXPECT_NEAR(ar_moe_sel.CostModel(4U, 0U).c1, dense_sel.CostModel(4U, 0U).c1, 1e-6);
    EXPECT_GT(sel.CostModel(1U, 0U).c1, dense_sel.CostModel(1U, 0U).c1);
    EXPECT_GT(sel.CostModel(4U, 0U).c1, dense_sel.CostModel(4U, 0U).c1);

    // Explicit MoeBlockCap vs MoeColdStartCap table check.
    EXPECT_EQ(VerifyWidthSelector::MoeBlockCap(1U, 0U), 5U);
    EXPECT_EQ(VerifyWidthSelector::MoeBlockCap(1U, 2U), 3U);
    EXPECT_EQ(VerifyWidthSelector::MoeBlockCap(2U, 0U), 3U);
    EXPECT_EQ(VerifyWidthSelector::MoeBlockCap(3U, 0U), 2U);
    EXPECT_EQ(VerifyWidthSelector::MoeBlockCap(4U, 0U), 3U);
    EXPECT_EQ(VerifyWidthSelector::MoeColdStartCap(1U, 0U), 4U);
    EXPECT_EQ(VerifyWidthSelector::MoeColdStartCap(1U, 2U), 3U);
    EXPECT_EQ(VerifyWidthSelector::MoeColdStartCap(2U, 0U), 3U);
    EXPECT_EQ(VerifyWidthSelector::MoeColdStartCap(3U, 0U), 2U);
    EXPECT_EQ(VerifyWidthSelector::MoeColdStartCap(4U, 0U), 3U);

    sel.ObserveCost(1U, 0U, 0U, 46.0);
    sel.ObserveCost(1U, 2U, 0U, 54.0);
    sel.ObserveCost(2U, 0U, 0U, 52.0);
    sel.ObserveCost(3U, 0U, 0U, 60.0);
    sel.ObserveCost(4U, 0U, 0U, 69.0);
    // Steep MoE verify slope where plain beats low acceptance.
    sel.ObserveCost(4U, 0U, 1U, 100.0);
    sel.ObserveCost(4U, 0U, 2U, 120.0);
    sel.ObserveCost(4U, 0U, 3U, 150.0);

    std::array<AcceptanceProfile, 4> profs{};
    const std::array<const AcceptanceProfile*, 1> c1{profs.data()};
    const std::array<const AcceptanceProfile*, 2> c2{profs.data(), &profs[1]};
    const std::array<const AcceptanceProfile*, 3> c3{profs.data(), &profs[1], &profs[2]};
    const std::array<const AcceptanceProfile*, 4> c4{profs.data(), &profs[1], &profs[2], &profs[3]};

    // Cold-start caps across all MoE regimes (MoeColdStartCap):
    // - C1 short (band <= 1): b=4 (M=5)
    // - C1 8K+ (band >= 2):   b=3 (M=4)
    // - C2:                   b=3 (M=8)
    // - C3:                   b=2 (M=9)
    // - C4:                   b=3 (M=16)
    const auto s1_short = sel.Choose(c1, 256U, max_depth);
    EXPECT_TRUE(s1_short.cold_start);
    EXPECT_EQ(s1_short.width, 4U);

    const auto s1_8k = sel.Choose(c1, 8192U, max_depth);
    EXPECT_TRUE(s1_8k.cold_start);
    EXPECT_EQ(s1_8k.width, 3U);

    const auto s2 = sel.Choose(c2, 256U, max_depth);
    EXPECT_TRUE(s2.cold_start);
    EXPECT_EQ(s2.width, 3U);

    const auto s3 = sel.Choose(c3, 256U, max_depth);
    EXPECT_TRUE(s3.cold_start);
    EXPECT_EQ(s3.width, 2U);

    const auto s4_0 = sel.Choose(c4, 256U, max_depth);
    EXPECT_TRUE(s4_0.cold_start);
    EXPECT_EQ(s4_0.width, 3U);

    // After 1 bad C4 verify wave, must NOT trigger early_plain_exit yet!
    for (auto& p : profs) p.Observe(ProposalSource::kLearnedDrafter, 3U, 0U);
    const auto s4_1 = sel.Choose(c4, 256U, max_depth);
    EXPECT_TRUE(s4_1.cold_start);
    EXPECT_EQ(s4_1.width, 3U);

    // After 2 consecutive bad C4 verify waves, early_plain_exit triggers.
    for (auto& p : profs) p.Observe(ProposalSource::kLearnedDrafter, 3U, 0U);
    const auto s4_2 = sel.Choose(c4, 256U, max_depth);
    EXPECT_FALSE(s4_2.cold_start);
    EXPECT_EQ(s4_2.width, 0U);

    // Post-cold-start EffectiveCap across all MoE regimes:
    // 1. C1 short (band <= 1): hard-capped to b <= 5 even on high acceptance.
    AcceptanceProfile hot_c1;
    for (int i = 0; i < 8; ++i) hot_c1.Observe(ProposalSource::kLearnedDrafter, 7U, 7U);
    sel.ObserveCost(1U, 0U, 5U, 75.0);
    sel.ObserveCost(1U, 0U, 7U, 95.0);
    if (max_depth == 15U) sel.ObserveCost(1U, 0U, 15U, 160.0);
    const std::array<const AcceptanceProfile*, 1> c1_hot{&hot_c1};
    EXPECT_EQ(sel.Choose(c1_hot, 256U, max_depth).width, 5U);

    // 2. C1 8K (band >= 2): hard-capped to b <= 3 even on high acceptance.
    AcceptanceProfile mod_c1_8k;
    for (int i = 0; i < 8; ++i) mod_c1_8k.Observe(ProposalSource::kLearnedDrafter, 7U, 2U);
    sel.ObserveCost(1U, 2U, 3U, 70.0);
    sel.ObserveCost(1U, 2U, 7U, 71.0);
    const std::array<const AcceptanceProfile*, 1> c1_8k_mod{&mod_c1_8k};
    EXPECT_LE(sel.Choose(c1_8k_mod, 8192U, max_depth).width, 3U);
    EXPECT_LE(sel.Choose(c1_hot, 8192U, max_depth).width, 3U);
    EXPECT_GT(sel.Choose(c1_hot, 8192U, max_depth).width, 0U);

    // 3. C2: hard-capped to b <= 3 (M <= 8) even on high acceptance.
    std::array<AcceptanceProfile, 2> mod_c2{};
    std::array<AcceptanceProfile, 2> hot_c2{};
    for (auto& p : mod_c2) {
      for (int i = 0; i < 8; ++i) p.Observe(ProposalSource::kLearnedDrafter, 7U, 3U);
    }
    for (auto& p : hot_c2) {
      for (int i = 0; i < 8; ++i) p.Observe(ProposalSource::kLearnedDrafter, 7U, 7U);
    }
    sel.ObserveCost(2U, 0U, 3U, 68.0);
    sel.ObserveCost(2U, 0U, 7U, 71.0);
    const std::array<const AcceptanceProfile*, 2> c2_mod{&mod_c2[0], &mod_c2[1]};
    const std::array<const AcceptanceProfile*, 2> c2_hot{&hot_c2[0], &hot_c2[1]};
    EXPECT_LE(sel.Choose(c2_mod, 256U, max_depth).width, 3U);
    EXPECT_LE(sel.Choose(c2_hot, 256U, max_depth).width, 3U);
    EXPECT_GT(sel.Choose(c2_hot, 256U, max_depth).width, 0U);

    // 4. C4: hard-capped to b <= 3 even on high acceptance.
    std::array<AcceptanceProfile, 4> mod_c4{};
    std::array<AcceptanceProfile, 4> hot_c4{};
    for (auto& p : mod_c4) {
      for (int i = 0; i < 8; ++i) p.Observe(ProposalSource::kLearnedDrafter, 7U, 2U);
    }
    for (auto& p : hot_c4) {
      for (int i = 0; i < 8; ++i) p.Observe(ProposalSource::kLearnedDrafter, 7U, 7U);
    }
    VerifyWidthSelector sel_c4(max_depth, /*autoregressive=*/false, /*is_moe=*/true);
    sel_c4.ObserveCost(4U, 0U, 0U, 69.0);
    sel_c4.ObserveCost(4U, 0U, 3U, 80.0);
    sel_c4.ObserveCost(4U, 0U, 7U, 81.0);
    const std::array<const AcceptanceProfile*, 4> c4_mod{&mod_c4[0], &mod_c4[1], &mod_c4[2],
                                                         &mod_c4[3]};
    const std::array<const AcceptanceProfile*, 4> c4_hot{&hot_c4[0], &hot_c4[1], &hot_c4[2],
                                                         &hot_c4[3]};
    EXPECT_LE(sel_c4.Choose(c4_mod, 256U, max_depth).width, 3U);
    EXPECT_LE(sel_c4.Choose(c4_hot, 256U, max_depth).width, 3U);
    EXPECT_GT(sel_c4.Choose(c4_hot, 256U, max_depth).width, 0U);

    // 5. Even flat costs cannot select a C4 shape outside the prewarm table.
    VerifyWidthSelector flat_c4(max_depth, /*autoregressive=*/false, /*is_moe=*/true);
    flat_c4.ObserveCost(4U, 0U, 0U, 69.0);
    flat_c4.ObserveCost(4U, 0U, 1U, 80.0);
    flat_c4.ObserveCost(4U, 0U, 3U, 82.0);
    flat_c4.ObserveCost(4U, 0U, 7U, 84.0);
    const auto flat_cost = flat_c4.CostModel(4U, 0U);
    ASSERT_TRUE(flat_cost.calibrated);
    ASSERT_LT(flat_cost.c1 / flat_cost.c0, 0.08);
    EXPECT_EQ(flat_c4.Choose(c4_mod, 256U, max_depth).width,
              VerifyWidthSelector::MoeBlockCap(4U, 0U));
  }
}

TEST(VerifyWidthSelectorTest, BestBucketUsesDirectObservedTimingsOverOlsOnNonLinearMoe) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(7U, /*autoregressive=*/false, /*is_moe=*/true);
  // A flat fit favors the longest prefix. Direct timings instead favor
  // b=2 within the prewarmed C4 range, even with an attractive stale b=7.
  sel.ObserveCost(4U, 0U, 0U, 69.0);
  sel.ObserveCost(4U, 0U, 1U, 110.0);
  sel.ObserveCost(4U, 0U, 2U, 75.0);
  sel.ObserveCost(4U, 0U, 3U, 100.0);
  sel.ObserveCost(4U, 0U, 7U, 70.0);

  std::array<AcceptanceProfile, 4> profs{};
  for (auto& p : profs) {
    for (int i = 0; i < 8; ++i) {
      p.Observe(ProposalSource::kLearnedDrafter, 7U, 2U);
    }
  }
  const std::array<const AcceptanceProfile*, 4> c4{profs.data(), &profs[1], &profs[2], &profs[3]};
  const auto choice = sel.Choose(c4, 256U, 7U);
  EXPECT_FALSE(choice.cold_start);
  EXPECT_EQ(choice.width, 2U);

  // A directly observed faster b=3 beats the fitted b=2.
  VerifyWidthSelector sel2(7U, /*autoregressive=*/false, /*is_moe=*/true);
  sel2.ObserveCost(4U, 0U, 0U, 69.0);
  sel2.ObserveCost(4U, 0U, 1U, 120.0);
  sel2.ObserveCost(4U, 0U, 3U, 70.0);
  sel2.ObserveCost(4U, 0U, 7U, 130.0);
  const auto choice2 = sel2.Choose(c4, 256U, 7U);
  EXPECT_FALSE(choice2.cold_start);
  EXPECT_EQ(choice2.width, 3U);
}

TEST(VerifyWidthSelectorTest, IntermediateBucketProbedBeforePlainFallbackAtC1AndC4) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  // C1 MoE: cold-start runs w=4 (leaving w=1..3 unobserved). When plain (46 ms)
  // beats w=4 (115 ms) and the anchored prior over-predicts w=2, Choose() must
  // probe the midpoint intermediate bucket w=2 once before ever allowing plain.
  VerifyWidthSelector sel_c1(7U, /*autoregressive=*/false, /*is_moe=*/true);
  AcceptanceProfile prof_c1;
  for (std::uint64_t step = 0; step < VerifyWidthSelector::kColdStartSteps; ++step) {
    prof_c1.Observe(ProposalSource::kLearnedDrafter, 4U, 1U);
  }
  const std::array<const AcceptanceProfile*, 1> c1{&prof_c1};
  sel_c1.ObserveCost(1U, 0U, 0U, 46.0);
  sel_c1.ObserveCost(1U, 0U, 4U, 195.0);

  const auto probe_c1 = sel_c1.Choose(c1, 256U, 7U);
  EXPECT_EQ(probe_c1.width, 2U);
  EXPECT_TRUE(probe_c1.probing);
  EXPECT_FALSE(probe_c1.cold_start);

  // If w=2 turns out fast (60 ms -> E(2)/60 > 1/46), selector adopts w=2 and
  // avoids plain fallback completely.
  sel_c1.ObserveCost(1U, 0U, 2U, 60.0);
  sel_c1.ObserveStep(c1, 256U, probe_c1);
  const auto adopted_c1 = sel_c1.Choose(c1, 256U, 7U);
  EXPECT_EQ(adopted_c1.width, 2U);
  EXPECT_FALSE(adopted_c1.probing);

  // C4 MoE: when w=7 was observed (340 ms) leaving narrower buckets unobserved
  // and plain (69 ms) beats w=7 under C4's effective cap (b <= 3), Choose()
  // probes the closest unobserved intermediate bucket within cap (w=3) once
  // before plain.
  VerifyWidthSelector sel_c4(7U, /*autoregressive=*/false, /*is_moe=*/true);
  std::array<AcceptanceProfile, 4> profs_c4{};
  for (auto& p : profs_c4) {
    for (std::uint64_t step = 0; step < VerifyWidthSelector::kColdStartSteps; ++step) {
      p.Observe(ProposalSource::kLearnedDrafter, 7U, 1U);
    }
  }
  const std::array<const AcceptanceProfile*, 4> c4{&profs_c4[0], &profs_c4[1], &profs_c4[2],
                                                   &profs_c4[3]};
  sel_c4.ObserveCost(4U, 0U, 0U, 69.0);
  sel_c4.ObserveCost(4U, 0U, 7U, 420.0);

  const auto probe_c4 = sel_c4.Choose(c4, 256U, 7U);
  EXPECT_EQ(probe_c4.width, 3U);
  EXPECT_TRUE(probe_c4.probing);
  EXPECT_FALSE(probe_c4.cold_start);

  // If w=3 also loses to plain (280 ms), plain fallback is now allowed.
  sel_c4.ObserveCost(4U, 0U, 3U, 280.0);
  sel_c4.ObserveStep(c4, 256U, probe_c4);
  const auto fallback_c4 = sel_c4.Choose(c4, 256U, 7U);
  EXPECT_EQ(fallback_c4.width, 0U);
  EXPECT_FALSE(fallback_c4.probing);
}

TEST(VerifyWidthSelectorTest, WaveRowCostsReflectsLiveObservedMoeTimings) {
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(7U, /*autoregressive=*/false, /*is_moe=*/true);
  // Seed C1 with a steep M=3->4->5 MoE cliff (b=2 -> b=3 -> b=4).
  sel.ObserveCost(1U, 0U, 1U, 50.0);
  sel.ObserveCost(1U, 0U, 2U, 56.0);
  sel.ObserveCost(1U, 0U, 3U, 64.0);
  sel.ObserveCost(1U, 0U, 4U, 95.0);
  sel.ObserveCost(1U, 0U, 5U, 110.0);
  sel.ObserveCost(1U, 0U, 7U, 130.0);

  const std::vector<double> c1_costs = sel.WaveRowCosts(1U, 0U, 7U);
  ASSERT_EQ(c1_costs.size(), 8U);
  EXPECT_GT(c1_costs[0], 0.0);
  EXPECT_NEAR(c1_costs[1], 50.0, 1e-6);
  EXPECT_NEAR(c1_costs[2], 56.0, 1e-6);
  EXPECT_NEAR(c1_costs[3], 64.0, 1e-6);
  EXPECT_NEAR(c1_costs[4], 95.0, 1e-6);
  EXPECT_NEAR(c1_costs[5], 110.0, 1e-6);
  EXPECT_NEAR(c1_costs[7], 130.0, 1e-6);

  // Uncalibrated widths must leave the configured confidence floor alone.
  const std::array<float, 3> low{0.99F, 0.01F, 0.01F};
  const std::array<std::span<const float>, 2> wave{low, low};
  EXPECT_TRUE(sel.AdmitMoeConfidence(wave, 2U, 0U, 0.0F).empty());
  // A solo neural owner beside a history hit needs C2 calibration too.
  const auto mixed = std::span(wave).first(1);
  EXPECT_TRUE(sel.AdmitMoeConfidence(mixed, 2U, 0U, 0.0F).empty());
  // C2: total draft rows = 2 * b, interpolated for odd total rows.
  sel.ObserveCost(2U, 0U, 1U, 60.0);
  sel.ObserveCost(2U, 0U, 2U, 72.0);
  sel.ObserveCost(2U, 0U, 3U, 88.0);
  const std::vector<double> c2_costs = sel.WaveRowCosts(2U, 0U, 3U);
  ASSERT_EQ(c2_costs.size(), 7U);
  EXPECT_NEAR(c2_costs[2], 60.0, 1e-6);
  EXPECT_NEAR(c2_costs[3], 66.0, 1e-6);
  EXPECT_NEAR(c2_costs[4], 72.0, 1e-6);
  EXPECT_NEAR(c2_costs[6], 88.0, 1e-6);
  // At 20% confidence the interpolated one-row cost would buy a draft,
  // but the actual C2 verify pays for two rows and should decline it.
  const std::array<float, 1> marginal{0.20F};
  const std::array<std::span<const float>, 1> one{marginal};
  EXPECT_EQ(sel.AdmitMoeConfidence(one, 2U, 0U, 0.0F), (std::vector<std::uint32_t>{0U}));
  EXPECT_EQ(sel.AdmitMoeConfidence(mixed, 2U, 0U, 0.0F), (std::vector<std::uint32_t>{1U}));
  EXPECT_EQ(sel.AdmitMoeConfidence(wave, 2U, 0U, 0.0F), (std::vector<std::uint32_t>{1U, 1U}));
}

TEST(VerifyWidthSelectorTest, PlainFallbackHysteresisHoldsNarrowSpeculationOnNoise) {
  using llmp::execution::AcceptanceProfile;
  using llmp::execution::ProposalSource;
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector sel(7U, /*autoregressive=*/false, /*is_moe=*/true);
  // Active C2 speculation at w=2 before a noisy dip.
  sel.ObserveCost(2U, 0U, 0U, 50.0);
  sel.ObserveCost(2U, 0U, 1U, 72.0);
  sel.ObserveCost(2U, 0U, 2U, 88.0);
  sel.ObserveCost(2U, 0U, 3U, 108.0);

  std::array<AcceptanceProfile, 2> hot{};
  for (auto& p : hot) {
    for (int i = 0; i < 8; ++i) p.Observe(ProposalSource::kLearnedDrafter, 3U, 3U);
  }
  const std::array<const AcceptanceProfile*, 2> c2_hot{&hot[0], &hot[1]};
  const auto active = sel.Choose(c2_hot, 256U, 7U);
  ASSERT_GT(active.width, 0U);
  sel.ObserveStep(c2_hot, 256U, active);

  // Mildly noisy profile: E(1) ~ 1.41 at 72 ms (0.01958 tok/ms) vs plain 1/50 = 0.0200 tok/ms
  // (plain wins by only ~2.1% < 5% hysteresis margin -> must stay speculative at w=1..2).
  std::array<AcceptanceProfile, 2> noisy{};
  for (auto& p : noisy) {
    for (int i = 0; i < 10; ++i) {
      p.Observe(ProposalSource::kLearnedDrafter, 2U, (i % 5 < 2) ? 1U : 0U);
    }
  }
  const std::array<const AcceptanceProfile*, 2> c2_noisy{&noisy[0], &noisy[1]};
  for (int step = 0; step < 5; ++step) {
    const auto choice = sel.Choose(c2_noisy, 256U, 7U);
    EXPECT_GE(choice.width, 1U) << "step=" << step;
    sel.ObserveStep(c2_noisy, 256U, choice);
  }

  // Sustained ~7.5% plain win (plain=47.5 ms -> 0.02105 vs E(1)/72 ~ 0.01958, ratio ~1.075 in
  // [1.05, 1.09)): holds speculative during kPlainHysteresisSteps - 1 steps, then cleanly exits to
  // plain.
  sel.ObserveCost(2U, 0U, 0U, 45.0);  // EMA moves plain_ms to 47.5 ms
  for (std::uint32_t step = 0; step + 1U < VerifyWidthSelector::kPlainHysteresisSteps; ++step) {
    const auto held = sel.Choose(c2_noisy, 256U, 7U);
    EXPECT_GE(held.width, 1U) << "held step=" << step;
    sel.ObserveStep(c2_noisy, 256U, held);
  }
  const auto last_held = sel.Choose(c2_noisy, 256U, 7U);
  sel.ObserveStep(c2_noisy, 256U, last_held);
  const auto exited = sel.Choose(c2_noisy, 256U, 7U);
  EXPECT_EQ(exited.width, 0U);
}

TEST(VerifyWidthSelectorTest, MoePlainMsTwoPointAnchorLeavesDenseAndAutoregressiveUntouched) {
  using llmp::execution::VerifyWidthSelector;

  VerifyWidthSelector moe_blk(7U, /*autoregressive=*/false, /*is_moe=*/true);
  VerifyWidthSelector dense_blk(7U, /*autoregressive=*/false, /*is_moe=*/false);
  VerifyWidthSelector ar_moe(7U, /*autoregressive=*/true, /*is_moe=*/true);

  // Single positive-width observation (n_pos == 1 < kMinOlsWidths) plus plain_ms
  // at C=4, band=0: prior_plain_ratio = 0.85 - 0.015 * 3 = 0.805.
  constexpr double kPlainMs = 69.0;
  constexpr double kPosMs = 150.0;
  constexpr double kPriorPlainRatio = 0.805;
  constexpr double kExpectedPlainC0 = kPlainMs / kPriorPlainRatio;
  constexpr double kExpectedTwoPointC1 = (kPosMs - kExpectedPlainC0) / 2.0;

  for (VerifyWidthSelector* s : {&moe_blk, &dense_blk, &ar_moe}) {
    s->ObserveCost(4U, 0U, 0U, kPlainMs);
    s->ObserveCost(4U, 0U, 2U, kPosMs);
  }

  // MoE block drafter uses the 2-point anchor from plain_ms -> (w=2, y=150).
  const auto moe_cost = moe_blk.CostModel(4U, 0U);
  EXPECT_FALSE(moe_cost.calibrated);
  EXPECT_TRUE(moe_cost.plain_calibrated);
  EXPECT_NEAR(moe_cost.plain_ms, kPlainMs, 1e-6);
  EXPECT_NEAR(moe_cost.c0, kExpectedPlainC0, 1e-6);
  EXPECT_NEAR(moe_cost.c1, kExpectedTwoPointC1, 1e-6);
  EXPECT_NEAR(moe_cost.At(2U), kPosMs, 1e-6);

  // Dense and autoregressive MoE remain on the single-point dense-prior anchor.
  constexpr double kDenseSlopeC4 = 0.11 + (0.005 * 3.0);
  constexpr double kExpectedDenseC0 = kPosMs / (1.0 + (kDenseSlopeC4 * 2.0));
  for (const VerifyWidthSelector* s : {&dense_blk, &ar_moe}) {
    const auto lc = s->CostModel(4U, 0U);
    EXPECT_FALSE(lc.calibrated);
    EXPECT_NEAR(lc.plain_ms, kPlainMs, 1e-6);
    EXPECT_NEAR(lc.c0, kExpectedDenseC0, 1e-6);
    EXPECT_NEAR(lc.c1, kExpectedDenseC0 * kDenseSlopeC4, 1e-6);
  }

  // Guard check: when mean_pos_y <= plain_c0 * 1.05, MoE block drafter falls
  // back to the single-point MoE prior anchor instead of producing a flat/negative slope.
  VerifyWidthSelector moe_flat(7U, /*autoregressive=*/false, /*is_moe=*/true);
  moe_flat.ObserveCost(4U, 0U, 0U, kPlainMs);
  moe_flat.ObserveCost(4U, 0U, 2U, kExpectedPlainC0 * 1.02);
  const auto flat_lc = moe_flat.CostModel(4U, 0U);
  constexpr double kMoeSlopeC4 = 0.16 * 4.0;
  constexpr double kExpectedFallbackC0 = (kExpectedPlainC0 * 1.02) / (1.0 + (kMoeSlopeC4 * 2.0));
  EXPECT_FALSE(flat_lc.calibrated);
  EXPECT_NEAR(flat_lc.c0, kExpectedFallbackC0, 1e-6);
  EXPECT_NEAR(flat_lc.c1, kExpectedFallbackC0 * kMoeSlopeC4, 1e-6);
}

}  // namespace
