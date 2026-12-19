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

TEST(CohortBatchScheduler, EmptyCandidatesReturnsEmptySelection) {
  const auto selection = SelectCompatibleCohortGroup({}, 8, 16ULL * 1024 * 1024 * 1024);
  EXPECT_TRUE(selection.selected_indices.empty());
  EXPECT_EQ(selection.total_memory_bytes, 0ULL);
  EXPECT_EQ(selection.compatibility_group, 0ULL);
  EXPECT_FALSE(selection.fork_leader_index.has_value());
  EXPECT_FALSE(selection.aged_preemption);
}

TEST(CohortBatchScheduler, GroupsMatchingCompatibilityGroupWithinBudget) {
  constexpr std::uint64_t kGroup1024 = 1;
  constexpr std::uint64_t kGroup512 = 2;
  const std::vector<BatchCandidate> candidates = {
      {.id = 1,
       .admitted = 1,
       .compatibility_group = kGroup1024,
       .memory_bytes = 4ULL * 1024 * 1024 * 1024,
       .waited_seconds = 2.0},
      {.id = 2,
       .admitted = 2,
       .compatibility_group = kGroup512,
       .memory_bytes = 4ULL * 1024 * 1024 * 1024,
       .waited_seconds = 1.0},
      {.id = 3,
       .admitted = 3,
       .compatibility_group = kGroup1024,
       .memory_bytes = 4ULL * 1024 * 1024 * 1024,
       .waited_seconds = 0.5},
      {.id = 4,
       .admitted = 4,
       .compatibility_group = kGroup1024,
       .memory_bytes = 10ULL * 1024 * 1024 * 1024,
       .waited_seconds = 0.2},
  };

  // Budget is 10 GB. Candidates 1 (4GB) and 3 (4GB) fit (total 8GB).
  // Candidate 4 (10GB) would exceed budget (8 + 10 = 18 > 10).
  const auto selection = SelectCompatibleCohortGroup(
      candidates, /*max_batch_size=*/4, /*memory_budget_bytes=*/10ULL * 1024 * 1024 * 1024);

  EXPECT_EQ(selection.compatibility_group, kGroup1024);
  EXPECT_EQ(selection.selected_indices, (std::vector<std::size_t>{0, 2}));
  EXPECT_EQ(selection.total_memory_bytes, 8ULL * 1024 * 1024 * 1024);
  EXPECT_FALSE(selection.aged_preemption);
}

TEST(CohortBatchScheduler, StarvationBoundAgedPreemption) {
  const std::vector<BatchCandidate> candidates = {
      {.id = 1,
       .admitted = 1,
       .compatibility_group = 10,
       .memory_bytes = 2ULL * 1024 * 1024 * 1024,
       .waited_seconds = 5.0},
      {.id = 2,
       .admitted = 2,
       .compatibility_group = 20,
       .memory_bytes = 3ULL * 1024 * 1024 * 1024,
       .waited_seconds = 65.0},  // Aged past starvation bound (60s)
      {.id = 3,
       .admitted = 3,
       .compatibility_group = 20,
       .memory_bytes = 3ULL * 1024 * 1024 * 1024,
       .waited_seconds = 10.0},
  };

  const auto selection = SelectCompatibleCohortGroup(
      candidates, /*max_batch_size=*/4, /*memory_budget_bytes=*/16ULL * 1024 * 1024 * 1024,
      /*starvation_bound_seconds=*/60.0);

  // Group 20 should be chosen due to candidate 2 aging preemption.
  EXPECT_TRUE(selection.aged_preemption);
  EXPECT_EQ(selection.compatibility_group, 20ULL);
  EXPECT_EQ(selection.selected_indices, (std::vector<std::size_t>{1, 2}));
}

TEST(CohortBatchScheduler, ForkLeaderElectedWhenCandidatesShareParent) {
  const std::vector<BatchCandidate> candidates = {
      {.id = 10,
       .admitted = 1,
       .compatibility_group = 1,
       .prefix_hash = 0xbeef,
       .prefix_tokens = 4096,
       .memory_bytes = 1024,
       .waited_seconds = 1.0},
      {.id = 11,
       .admitted = 2,
       .compatibility_group = 1,
       .prefix_hash = 0xbeef,
       .prefix_tokens = 4096,
       .memory_bytes = 1024,
       .waited_seconds = 0.8},
      {.id = 12,
       .admitted = 3,
       .compatibility_group = 1,
       .prefix_hash = 0xfeed,
       .prefix_tokens = 2048,
       .memory_bytes = 1024,
       .waited_seconds = 0.5},
  };

  const auto selection =
      SelectCompatibleCohortGroup(candidates, /*max_batch_size=*/4,
                                  /*memory_budget_bytes=*/16ULL * 1024 * 1024 * 1024);
  EXPECT_EQ(selection.selected_indices, (std::vector<std::size_t>{0, 1, 2}));
  // First candidate (index 0) has prefix_hash=0xbeef matching candidate 1
  EXPECT_EQ(selection.fork_leader_index, std::optional<std::size_t>(0));
}

TEST(CohortCopyOnFork, CalculatesPrefillRowsAndSavings) {
  // Single branch: no savings
  const std::vector<BatchCandidate> branches1 = {
      {.prefix_hash = 0xcafe, .prefix_tokens = 4096},
  };
  const std::vector<std::uint32_t> lengths1 = {5000};
  const auto single = ComputeCopyOnForkPrefillRows(branches1, lengths1);
  EXPECT_EQ(single.forked_branches, 0U);
  EXPECT_EQ(single.naive_prefill_rows, 5000ULL);
  EXPECT_EQ(single.forked_prefill_rows, 5000ULL);

  // Two branches: shared prefix of 4096 tokens, prompt lengths 5000 and 6000
  // Branch 1: 5000 rows
  // Branch 2: 6000 - 4096 = 1904 rows
  // Total: 6904 rows. Without fork: 5000 + 6000 = 11000 rows. Saved = 4096.
  const std::vector<BatchCandidate> branches2 = {
      {.prefix_hash = 0xcafe, .prefix_tokens = 4096},
      {.prefix_hash = 0xcafe, .prefix_tokens = 4096},
  };
  const std::vector<std::uint32_t> lengths2 = {5000, 6000};
  const auto plan2 = ComputeCopyOnForkPrefillRows(branches2, lengths2);
  EXPECT_EQ(plan2.forked_branches, 1U);
  EXPECT_EQ(plan2.naive_prefill_rows, 11000ULL);
  EXPECT_EQ(plan2.forked_prefill_rows, 6904ULL);
  EXPECT_EQ(plan2.naive_prefill_rows - plan2.forked_prefill_rows, 4096ULL);

  // Four branches: shared prefix of 8192 tokens, prompt lengths {9000, 9500, 10000, 10500}
  // Branch 0: 9000
  // Branch 1: 9500 - 8192 = 1308
  // Branch 2: 10000 - 8192 = 1808
  // Branch 3: 10500 - 8192 = 2308
  // Total: 9000 + 1308 + 1808 + 2308 = 14424
  // Unshared: 9000 + 9500 + 10000 + 10500 = 39000
  // Saved: 3 * 8192 = 24576
  const std::vector<BatchCandidate> branches4 = {
      {.prefix_hash = 0xabcd, .prefix_tokens = 8192},
      {.prefix_hash = 0xabcd, .prefix_tokens = 8192},
      {.prefix_hash = 0xabcd, .prefix_tokens = 8192},
      {.prefix_hash = 0xabcd, .prefix_tokens = 8192},
  };
  const std::vector<std::uint32_t> lengths4 = {9000, 9500, 10000, 10500};
  const auto plan4 = ComputeCopyOnForkPrefillRows(branches4, lengths4);
  EXPECT_EQ(plan4.forked_branches, 3U);
  EXPECT_EQ(plan4.naive_prefill_rows, 39000ULL);
  EXPECT_EQ(plan4.forked_prefill_rows, 14424ULL);
  EXPECT_EQ(plan4.naive_prefill_rows - plan4.forked_prefill_rows, 24576ULL);
}

TEST(CohortAgentWorkloadSimulation, C2WorkloadThroughputFirstOutperformsLegacy) {
  // C2: 1 generating member (started before) + 1 8K prompt (8192 tokens)
  const std::vector<ScheduledMember> initial_c2 = {
      Generating(/*admitted=*/1),
      Prompt(/*admitted=*/2, /*remaining=*/8192),
  };
  const auto legacy =
      SimulateAgentWorkload(initial_c2, /*generate_tokens_per_member=*/256, /*chunk_rows=*/4096,
                            /*prefill_ms_per_token=*/1.4, /*decode_wave_ms=*/25.0,
                            /*causal_mixed_waves=*/false, /*legacy_unit_count_schedule=*/true);

  const auto throughput =
      SimulateAgentWorkload(initial_c2, /*generate_tokens_per_member=*/256, /*chunk_rows=*/4096,
                            /*prefill_ms_per_token=*/1.4, /*decode_wave_ms=*/25.0,
                            /*causal_mixed_waves=*/false, /*legacy_unit_count_schedule=*/false);

  const auto mixed =
      SimulateAgentWorkload(initial_c2, /*generate_tokens_per_member=*/256, /*chunk_rows=*/4096,
                            /*prefill_ms_per_token=*/1.4, /*decode_wave_ms=*/25.0,
                            /*causal_mixed_waves=*/true, /*legacy_unit_count_schedule=*/false);

  // Throughput-first completes earlier or equal to legacy unit-count
  EXPECT_LE(throughput.total_completion_seconds, legacy.total_completion_seconds);
  EXPECT_LE(mixed.total_completion_seconds, legacy.total_completion_seconds);

  // Latencies remain well within the 60s starvation bound, and mixed causal waves
  // strictly reduce worst inter-token gap vs standalone throughput-first
  EXPECT_LE(throughput.worst_prompt_wait_seconds, kDefaultStarvationBoundSeconds + 10.0);
  EXPECT_LE(throughput.worst_inter_token_gap_seconds, kDefaultStarvationBoundSeconds + 10.0);
  EXPECT_LE(mixed.worst_prompt_wait_seconds, kDefaultStarvationBoundSeconds + 10.0);
  EXPECT_LE(mixed.worst_inter_token_gap_seconds, kDefaultStarvationBoundSeconds + 10.0);
  EXPECT_LT(mixed.worst_inter_token_gap_seconds, throughput.worst_inter_token_gap_seconds);
}

TEST(CohortAgentWorkloadSimulation, C4WorkloadThroughputFirstOutperformsLegacy) {
  // C4: 2 generating members + 2 prompts (4096 and 8192 tokens)
  const std::vector<ScheduledMember> initial_c4 = {
      Generating(/*admitted=*/1),
      Generating(/*admitted=*/2),
      Prompt(/*admitted=*/3, /*remaining=*/4096),
      Prompt(/*admitted=*/4, /*remaining=*/8192),
  };
  const auto legacy =
      SimulateAgentWorkload(initial_c4, /*generate_tokens_per_member=*/256, /*chunk_rows=*/4096,
                            /*prefill_ms_per_token=*/1.4, /*decode_wave_ms=*/25.0,
                            /*causal_mixed_waves=*/false, /*legacy_unit_count_schedule=*/true);

  const auto throughput =
      SimulateAgentWorkload(initial_c4, /*generate_tokens_per_member=*/256, /*chunk_rows=*/4096,
                            /*prefill_ms_per_token=*/1.4, /*decode_wave_ms=*/25.0,
                            /*causal_mixed_waves=*/false, /*legacy_unit_count_schedule=*/false);

  const auto mixed =
      SimulateAgentWorkload(initial_c4, /*generate_tokens_per_member=*/256, /*chunk_rows=*/4096,
                            /*prefill_ms_per_token=*/1.4, /*decode_wave_ms=*/25.0,
                            /*causal_mixed_waves=*/true, /*legacy_unit_count_schedule=*/false);

  // Throughput-first completes faster than legacy
  EXPECT_LT(throughput.total_completion_seconds, legacy.total_completion_seconds);
  EXPECT_LT(mixed.total_completion_seconds, legacy.total_completion_seconds);

  // Latencies remain well within the 60s starvation bound, and mixed causal waves
  // strictly reduce worst inter-token gap vs standalone throughput-first
  EXPECT_LE(throughput.worst_prompt_wait_seconds, kDefaultStarvationBoundSeconds + 10.0);
  EXPECT_LE(throughput.worst_inter_token_gap_seconds, kDefaultStarvationBoundSeconds + 10.0);
  EXPECT_LE(mixed.worst_prompt_wait_seconds, kDefaultStarvationBoundSeconds + 10.0);
  EXPECT_LE(mixed.worst_inter_token_gap_seconds, kDefaultStarvationBoundSeconds + 10.0);
  EXPECT_LT(mixed.worst_inter_token_gap_seconds, throughput.worst_inter_token_gap_seconds);
}

TEST(CohortBatchScheduler, FinishingPromptAndAgedPeerOverBudgetNeverBothSelected) {
  // Reproduces the service_cohort prefill wave scenario:
  // NextCohortUnit picks a finishing prompt (index 0) ahead of an aged peer
  // (index 1), then SelectCompatibleCohortGroup runs with both as candidates
  // under a budget that fits either alone (6 GiB) but NOT both (12 GiB > 8 GiB).
  constexpr std::uint64_t kGroup = 0x20U;
  constexpr std::uint64_t kMemEach = 6ULL << 30U;
  constexpr std::uint64_t kBudget = 8ULL << 30U;
  const std::vector<BatchCandidate> candidates = {
      {.id = 0,
       .admitted = 0,
       .compatibility_group = kGroup,
       .memory_bytes = kMemEach,
       .waited_seconds = 0.0},
      {.id = 1,
       .admitted = 1,
       .compatibility_group = kGroup,
       .memory_bytes = kMemEach,
       .waited_seconds = kDefaultStarvationBoundSeconds + 5.0},
  };
  const auto selection = SelectCompatibleCohortGroup(
      candidates, /*max_batch_size=*/4, kBudget, kDefaultStarvationBoundSeconds);
  ASSERT_EQ(selection.selected_indices.size(), 1U);
  EXPECT_EQ(selection.selected_indices[0], 1U);
  EXPECT_LE(selection.total_memory_bytes, kBudget);
  EXPECT_TRUE(selection.aged_preemption);
}

// The lanes' choice (M6 P4b, P4c): overlapped, every decoding lane runs in
// one unit when the rotation's lane decodes (a swap alone first, a prefill
// alone in its turn); otherwise one lane, from the rotation's place; with
// none to run, a media wait before a pause.
TEST(ChooseLanes, OverlapsDecodingLanesAndRunsAnActivationOrPrefillAlone) {
  const LaneUnit work{};
  const LaneUnit paused{.waits = true};
  const LaneUnit media{.waits = true, .media = true};
  const LaneUnit swap{.swap = true};
  const LaneUnit prefill{.prefill = true};
  struct Case {
    std::vector<LaneUnit> lanes;
    std::size_t start;
    std::vector<std::size_t> expected;
    bool overlapped;
  };
  const std::vector<Case> cases = {
      {{work, work}, 0, {0, 1}, true},
      {{work, work, work}, 2, {0, 1, 2}, true},
      {{work, paused, work}, 1, {0, 2}, true},
      {{work, paused}, 1, {0}, false},      // one lane with work runs alone
      {{work, swap, work}, 0, {1}, false},  // the activation first, alone
      {{swap, work}, 1, {0}, false},
      {{paused, media, paused}, 2, {1}, false},  // a media wait before a pause
      {{paused, paused}, 1, {1}, false},
      {{prefill, work}, 0, {0}, false},  // the rotation's prefill: alone
      {{prefill, work}, 1, {1}, false},  // one decoding lane: alone
      {{prefill, work, work}, 0, {0}, false},
      {{prefill, work, work}, 1, {1, 2}, true},  // the decoders, the prefill after
      {{work, prefill, work}, 2, {0, 2}, true},
      {{prefill, prefill}, 1, {1}, false},
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const LaneChoice choice = ChooseLanes(cases[i].lanes, cases[i].start);
    EXPECT_EQ(choice.lanes, cases[i].expected) << "case " << i;
    EXPECT_EQ(choice.overlapped, cases[i].overlapped) << "case " << i;
  }
  EXPECT_TRUE(ChooseLanes({}, 0).lanes.empty());
}

// A prefill left out of an overlapped unit runs next, wherever it sits in
// lane order: with decoding lanes on both sides of it, resuming after the
// last overlapped lane would come back to the first decoding lane and
// overlap them again, unit after unit, for as long as both decode.
TEST(ChooseLanes, APrefillLeftOutOfAnOverlapRunsNext) {
  const LaneUnit work{};
  const LaneUnit prefill{.prefill = true};
  const LaneUnit paused{.waits = true};
  const std::vector<LaneUnit> lanes = {work, prefill, work};
  const LaneChoice overlapped = ChooseLanes(lanes, 0);
  ASSERT_TRUE(overlapped.overlapped);
  EXPECT_EQ(overlapped.lanes, (std::vector<std::size_t>{0, 2}));
  ASSERT_TRUE(overlapped.next.has_value());
  EXPECT_EQ(*overlapped.next, 1U);
  // The rotation resumes there: the prefill runs alone.
  const LaneChoice after = ChooseLanes(lanes, *overlapped.next);
  EXPECT_FALSE(after.overlapped);
  EXPECT_EQ(after.lanes, (std::vector<std::size_t>{1}));
  // The first left out in rotation order, from the rotation's place.
  const std::vector<LaneUnit> four = {prefill, work, work, prefill};
  const LaneChoice wrapped = ChooseLanes(four, 1);
  ASSERT_TRUE(wrapped.overlapped);
  ASSERT_TRUE(wrapped.next.has_value());
  EXPECT_EQ(*wrapped.next, 3U);
  // Nothing left out with work (a pause is no turn): no lane is owed next.
  const std::vector<LaneUnit> held = {work, paused, work};
  EXPECT_FALSE(ChooseLanes(held, 0).next.has_value());
  EXPECT_FALSE(ChooseLanes(lanes, 1).next.has_value());  // the prefill runs now
}

// Across lanes (M6 P4d): output already generated is delivered before
// another lane's prefill, and the shortest prefill goes first wherever the
// rotation stands, so a small model's first tokens do not wait behind a
// large model's prompt (the P4c Gemma pair's time-to-first-token loss).
TEST(ChooseLanes, OutputThenTheShortestPrefillGoFirstAcrossLanes) {
  const LaneUnit output{.output = true};
  const LaneUnit short_prefill{.prefill = true, .expected_seconds = 0.01};
  const LaneUnit long_prefill{.prefill = true, .expected_seconds = 0.5};
  // The rotation stands at the long prefill: the other lane's output first.
  EXPECT_EQ(ChooseLanes(std::vector{output, long_prefill}, 1).lanes, (std::vector<std::size_t>{0}));
  // Two prefills: the shorter, from either place.
  EXPECT_EQ(ChooseLanes(std::vector{long_prefill, short_prefill}, 0).lanes,
            (std::vector<std::size_t>{1}));
  EXPECT_EQ(ChooseLanes(std::vector{short_prefill, long_prefill}, 1).lanes,
            (std::vector<std::size_t>{0}));
  // Left out of an overlapped unit, the shortest prefill is owed the next turn.
  const LaneUnit work{};
  const LaneChoice overlapped =
      ChooseLanes(std::vector{work, long_prefill, work, short_prefill}, 0);
  ASSERT_TRUE(overlapped.overlapped);
  ASSERT_TRUE(overlapped.next.has_value());
  EXPECT_EQ(*overlapped.next, 3U);
}

// A lane kept waiting past the starvation bound takes the rotation's place:
// its prefill before a shorter one and before another lane's output, aged
// prefills in rotation order (not shortest), its decode step in the
// overlapped unit, and its prefill next after one.
TEST(ChooseLanes, AnAgedLaneTakesItsTurn) {
  const LaneUnit short_prefill{.prefill = true, .expected_seconds = 0.01};
  const LaneUnit aged_prefill{.prefill = true, .expected_seconds = 0.5, .aged = true};
  const LaneUnit aged_short_prefill{.prefill = true, .expected_seconds = 0.1, .aged = true};
  const LaneUnit output{.output = true};
  const LaneUnit work{};
  const LaneUnit aged{.aged = true};
  EXPECT_EQ(ChooseLanes(std::vector{short_prefill, aged_prefill}, 0).lanes,
            (std::vector<std::size_t>{1}));
  // Aged, its prompt goes before another lane's generated output.
  EXPECT_EQ(ChooseLanes(std::vector{aged_prefill, output}, 0).lanes, (std::vector<std::size_t>{0}));
  // Two aged prefills: rotation order, not the shorter; then the other.
  const std::vector two_aged{aged_prefill, aged_short_prefill, short_prefill};
  EXPECT_EQ(ChooseLanes(two_aged, 0).lanes, (std::vector<std::size_t>{0}));
  EXPECT_EQ(ChooseLanes(two_aged, 1).lanes, (std::vector<std::size_t>{1}));
  // Aged, a prefill runs alone before decoding lanes overlap.
  const LaneChoice prompt = ChooseLanes(std::vector{work, work, aged_prefill}, 0);
  EXPECT_FALSE(prompt.overlapped);
  EXPECT_EQ(prompt.lanes, (std::vector<std::size_t>{2}));
  // An aged decoding lane runs with the others.
  const LaneChoice both = ChooseLanes(std::vector{work, aged}, 0);
  EXPECT_TRUE(both.overlapped);
  EXPECT_EQ(both.lanes, (std::vector<std::size_t>{0, 1}));
  // After an overlapped unit, an aged prefill goes next before a shorter one.
  const LaneChoice overlapped =
      ChooseLanes(std::vector{aged, work, short_prefill, aged_prefill}, 0);
  EXPECT_TRUE(overlapped.overlapped);
  EXPECT_EQ(overlapped.lanes, (std::vector<std::size_t>{0, 1}));
  ASSERT_TRUE(overlapped.next.has_value());
  EXPECT_EQ(*overlapped.next, 3U);
}

}  // namespace
}  // namespace llmp::scheduler
