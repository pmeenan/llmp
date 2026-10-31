// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The cooperative chat cohort's schedule (scheduler/cohort_schedule.h): the
// shortest remaining prompt first, the oldest of equals; a long prompt or
// generating member bounded by calibrated unit time (D-102).

#include "scheduler/cohort_schedule.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <utility>
#include <vector>

namespace llmp::scheduler {
namespace {

using Stage = ScheduledMember::Stage;

ScheduledMember Prompt(std::uint64_t admitted, std::uint32_t remaining,
                       double waited_seconds = 0.0) {
  return {.stage = Stage::kPrompt,
          .admitted = admitted,
          .remaining = remaining,
          .passed = 0,
          .waited = 0,
          .waited_seconds = waited_seconds,
          .finishing = false};
}

ScheduledMember Generating(std::uint64_t admitted, double waited_seconds = 0.0) {
  return {.stage = Stage::kGeneration,
          .admitted = admitted,
          .remaining = 0,
          .passed = 0,
          .waited = 0,
          .waited_seconds = waited_seconds,
          .finishing = false};
}

ScheduleChoice Next(const std::vector<ScheduledMember>& members,
                    double starvation_bound_seconds = kDefaultStarvationBoundSeconds) {
  return NextCohortUnit(members, starvation_bound_seconds);
}

// A cohort the backend drives: each prompt unit prefills up to `chunk`
// tokens of its member, and the counters move as service_cohort.cc moves them.
class Simulated {
 public:
  explicit Simulated(std::vector<ScheduledMember> members, std::uint32_t chunk = 4096,
                     double ms_per_token = 1.4,
                     double starvation_bound_seconds = kDefaultStarvationBoundSeconds)
      : members_(std::move(members)),
        chunk_(chunk),
        ms_per_token_(ms_per_token),
        starvation_bound_seconds_(starvation_bound_seconds) {}

  // One unit; false when nothing is runnable.
  bool Step() {
    const ScheduleChoice c = NextCohortUnit(members_, starvation_bound_seconds_);
    if (c.decode) {
      waves_.push_back(order_.size());
      for (ScheduledMember& m : members_) {
        if (m.stage == Stage::kGeneration) {
          m.waited = 0;
          m.waited_seconds = 0.0;
        }
      }
      return true;
    }
    if (!c.prompt) {
      return false;
    }
    const std::size_t p = *c.prompt;
    order_.push_back(p);
    ScheduledMember& run = members_[p];
    last_prompt_waited_seconds_ = run.waited_seconds;
    const std::uint32_t chunk_rows = std::min(run.remaining, chunk_);
    const double unit_seconds = static_cast<double>(chunk_rows) * (ms_per_token_ / 1000.0);
    for (std::size_t i = 0; i < members_.size(); ++i) {
      ScheduledMember& m = members_[i];
      if (m.stage == Stage::kGeneration) {
        ++m.waited;
        m.waited_seconds += unit_seconds;
      } else if (i != p) {
        ++m.passed;
        m.waited_seconds += unit_seconds;
      }
    }
    run.passed = 0;
    run.waited_seconds = 0.0;
    run.remaining -= chunk_rows;
    if (run.remaining == 0) {
      run.stage = Stage::kGeneration;
      run.waited = 0;
      run.waited_seconds = 0.0;
    }
    return true;
  }

  std::vector<ScheduledMember>& members() { return members_; }
  const std::vector<std::size_t>& order() const { return order_; }
  const std::vector<std::size_t>& waves() const { return waves_; }
  double last_prompt_waited_seconds() const { return last_prompt_waited_seconds_; }

 private:
  std::vector<ScheduledMember> members_;
  std::uint32_t chunk_ = 4096;
  double ms_per_token_ = 1.4;
  double starvation_bound_seconds_ = kDefaultStarvationBoundSeconds;
  double last_prompt_waited_seconds_ = 0.0;
  std::vector<std::size_t> order_;  // prompt units, by member
  std::vector<std::size_t> waves_;  // the prompt units run before each wave
};

TEST(CohortSchedule, NothingRunnableChoosesNothing) {
  const ScheduleChoice c = Next({});
  EXPECT_FALSE(c.decode);
  EXPECT_FALSE(c.prompt.has_value());
}

TEST(CohortSchedule, TheShortestPromptGoesFirstTheOldestOfEquals) {
  // A long prompt that arrived first does not hold short ones behind it.
  EXPECT_EQ(Next({Prompt(1, 32000), Prompt(2, 126), Prompt(3, 120), Prompt(4, 126)}).prompt,
            std::optional<std::size_t>(2));
  EXPECT_EQ(Next({Prompt(3, 7043), Prompt(1, 7043), Prompt(2, 7043)}).prompt,
            std::optional<std::size_t>(1));
}

TEST(CohortSchedule, EqualPromptsFinishOneAfterAnother) {
  Simulated s({Prompt(1, 7043), Prompt(2, 7043), Prompt(3, 7043), Prompt(4, 7043)});
  for (int i = 0; i < 40 && s.order().size() < 8; ++i) {
    ASSERT_TRUE(s.Step());
  }
  EXPECT_EQ(s.order(), (std::vector<std::size_t>{0, 0, 1, 1, 2, 2, 3, 3}));
}

TEST(CohortSchedule, AGeneratingMemberWaitsWithinTheCalibratedStarvationBound) {
  // Member 0 generates; three long prompts remain.
  Simulated s({Generating(1, 0.0), Prompt(2, 400000), Prompt(3, 400000), Prompt(4, 400000)});
  for (int i = 0; i < 60; ++i) {
    ASSERT_TRUE(s.Step());
  }
  ASSERT_FALSE(s.waves().empty());
  // Generating member waits within the calibrated starvation bound before a wave runs.
  // With 4096 rows @ 1.4 ms/token (~5.73 s/chunk) and starvation_bound_seconds = 60 s,
  // multiple prompt units run between waves, maximizing aggregate completion.
  std::size_t last = 0;
  for (const std::size_t at : s.waves()) {
    EXPECT_GT(at - last, 1U);
    EXPECT_LE(static_cast<double>(at - last - 1) * (4096.0 * 0.0014),
              kDefaultStarvationBoundSeconds);
    last = at;
  }
  // A member that has not waited the starvation bound lets a prompt unit run first.
  EXPECT_EQ(Next({Generating(1, 0.0), Prompt(2, 10)}).prompt, std::optional<std::size_t>(1));
  EXPECT_EQ(Next({Generating(1, 59.9), Prompt(2, 10)}).prompt, std::optional<std::size_t>(1));
  EXPECT_TRUE(Next({Generating(1, 60.0), Prompt(2, 10)}).decode);
  EXPECT_TRUE(Next({Generating(1, 0.0)}).decode);
  // Custom starvation bound:
  EXPECT_EQ(Next({Generating(1, 9.9), Prompt(2, 10)}, 10.0).prompt, std::optional<std::size_t>(1));
  EXPECT_TRUE(Next({Generating(1, 10.0), Prompt(2, 10)}, 10.0).decode);
}

TEST(CohortSchedule, ALongPromptIsNeverStarvedPastStarvationBoundAcrossChunkLengthsAndBounds) {
  constexpr std::array<std::uint32_t, 3> kChunks = {512, 4096, 16384};
  constexpr std::array<double, 3> kBounds = {10.0, 60.0, 120.0};
  constexpr double kMsPerToken = 1.4;

  for (const std::uint32_t chunk : kChunks) {
    for (const double bound : kBounds) {
      SCOPED_TRACE(std::format("chunk={} bound={}", chunk, bound));
      // A long prompt beside three slots that keep receiving 2000-row prompts.
      Simulated s({Prompt(1, 1000000), Prompt(2, 2000), Prompt(3, 2000), Prompt(4, 2000)}, chunk,
                  kMsPerToken, bound);
      std::uint64_t admitted = 4;
      double max_wait_seconds = 0.0;
      std::size_t long_runs = 0;

      for (int i = 0; i < 300; ++i) {
        ASSERT_TRUE(s.Step());
        if (s.order().back() == 0) {
          max_wait_seconds = std::max(max_wait_seconds, s.last_prompt_waited_seconds());
          ++long_runs;
        }
        for (std::size_t m = 1; m < s.members().size(); ++m) {
          if (s.members()[m].stage == Stage::kGeneration) {
            s.members()[m] = Prompt(++admitted, 2000);
          }
        }
      }
      EXPECT_GT(long_runs, 0U);
      // The long prompt never waited more than the starvation bound plus at most one chunk
      // duration.
      const double max_chunk_seconds = static_cast<double>(chunk) * (kMsPerToken / 1000.0);
      EXPECT_LE(max_wait_seconds, bound + max_chunk_seconds);
    }
  }

  // The prompt that waited the longest goes first, then the oldest of equals.
  EXPECT_EQ(Next({Prompt(1, 50, 60.0), Prompt(2, 900, 75.0), Prompt(3, 10, 0.0)}).prompt,
            std::optional<std::size_t>(1));
  EXPECT_EQ(Next({Prompt(2, 900, 60.0), Prompt(1, 950, 60.0), Prompt(3, 10, 0.0)}).prompt,
            std::optional<std::size_t>(1));
}

// A started prompt about to finish (its last few rows) goes before an aged
// one: aging bounds a wait in units, and this unit costs little and gives a
// first token. One not started yet (still to settle its reuse) does not.
TEST(CohortSchedule, AStartedPromptAboutToFinishGoesBeforeAnAgedOne) {
  ScheduledMember tail = Prompt(2, 2);
  tail.finishing = true;
  EXPECT_EQ(Next({Prompt(1, 4096, kDefaultStarvationBoundSeconds), tail}).prompt,
            std::optional<std::size_t>(1));
  EXPECT_EQ(Next({Prompt(1, 4096, kDefaultStarvationBoundSeconds), Prompt(2, 2)}).prompt,
            std::optional<std::size_t>(0));
  EXPECT_LE(kPromptFinishRows, 512U);
}

// The gate before the schedule (A11): output already generated is host-only
// work, so a member that only needs its output delivered never makes the
// cohort swap, and with its client behind the cohort waits for it.
TEST(CohortGate, OutputNeedsNoResidencyAndOnlyDeviceWorkSwaps) {
  constexpr GatedMember kDrain{.output = true, .device = false, .paused = false};
  constexpr GatedMember kBehind{.output = true, .device = false, .paused = true};
  constexpr GatedMember kWork{.output = false, .device = true, .paused = false};
  constexpr GatedMember kWorkBehind{.output = false, .device = true, .paused = true};
  constexpr GatedMember kHeldCall{.output = true, .device = true, .paused = false};
  struct Case {
    std::vector<GatedMember> members;
    bool resident;
    CohortGate expected;
  };
  const std::vector<Case> cases = {
      // Output-only members whose readers are behind: no swap, a wait.
      {{kBehind}, false, CohortGate::kPaused},
      {{kBehind, kBehind}, false, CohortGate::kPaused},
      {{kBehind}, true, CohortGate::kPaused},
      // Output whose reader reads drains first, resident or not.
      {{kDrain}, false, CohortGate::kOutput},
      {{kBehind, kDrain, kWork}, false, CohortGate::kOutput},
      {{kHeldCall}, false, CohortGate::kOutput},
      // Device work swaps only when the model is not resident.
      {{kBehind, kWork}, false, CohortGate::kSwap},
      {{kBehind, kWork}, true, CohortGate::kSchedule},
      {{kWorkBehind}, false, CohortGate::kSwap},
      {{kWorkBehind}, true, CohortGate::kSchedule},  // the schedule pauses it
      {{kHeldCall, kBehind}, false, CohortGate::kOutput},
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(GateCohortUnit(cases[i].members, cases[i].resident), cases[i].expected);
  }
}

}  // namespace
}  // namespace llmp::scheduler
