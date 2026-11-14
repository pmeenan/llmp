// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/draft_schedule.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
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

}  // namespace
