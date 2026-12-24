// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/collective_schedule.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
namespace llmp::providers {
namespace {
TEST(CollectiveSchedule, Pipeline) {
  CollectiveLimits limits{.max_chunk_bytes = 9};
  CollectiveCall call{
      .op = CollectiveOp::kAllReduceSum, .element = CollectiveElement::kF32, .count = 7};
  const auto plan = PlanChunks(call, limits);
  ASSERT_TRUE(plan);
  EXPECT_EQ(WireOpsFor(call, limits), 4U);
  EXPECT_EQ(plan->At(2).offset, 16U);
  EXPECT_EQ(plan->At(2).bytes, 8U);
  EXPECT_EQ(plan->At(3).bytes, 4U);
  const std::array<PipelineStep, 8> order{
      {{true, 0}, {true, 1}, {false, 0}, {true, 2}, {false, 1}, {true, 3}, {false, 2}, {false, 3}}};
  for (std::size_t i = 0; i < order.size(); ++i) EXPECT_EQ(plan->Step(i), order[i]);
  EXPECT_EQ(RingSlot(9, limits), 1U);
  limits.ring_slots = 6;
  EXPECT_EQ(RingSlot(MakeSeqBase(1, 9), limits), 3U);
  EXPECT_EQ(RingSlot(MakeSeqBase(2, 9), limits), 3U);
  call.count = UINT64_MAX;
  EXPECT_FALSE(PlanChunks(call, limits));
  call.count = 1;
  limits.ring_slots = 3;
  EXPECT_FALSE(PlanChunks(call, limits));
}
TEST(CollectiveSchedule, Sequence) {
  auto base = MakeSeqBase(65535, UINT32_MAX);
  ASSERT_TRUE(AdvanceSeqBase(base, 1));
  EXPECT_EQ(SeqSession(base + 1), 65535);
  EXPECT_EQ(SeqCounter(base + 1), 1ULL << 32);
  EXPECT_EQ(AdvanceSeqBase(base, kMaxSeqCounter - UINT32_MAX), UINT64_MAX);
  EXPECT_FALSE(AdvanceSeqBase(UINT64_MAX, 1));
  EXPECT_FALSE(AdvanceSeqBase(base, UINT64_MAX));
}
TEST(CollectiveSchedule, Digest) {
  std::array<CollectiveCall, 2> calls{{{CollectiveOp::kBarrier, CollectiveElement::kByte},
                                       {CollectiveOp::kBroadcast, CollectiveElement::kI32}}};
  const auto digest = ScheduleDigest(calls, "fake", {});
  calls[0].phase = 8;
  calls[1].input = 10;
  calls[1].output = 11;
  EXPECT_EQ(ScheduleDigest(calls, "fake", {}), digest);
  EXPECT_NE(ScheduleDigest(calls, "other", {}), digest);
  EXPECT_NE(ScheduleDigest(calls, "fake", {.world_size = 4}), digest);
  EXPECT_NE(ScheduleDigest(calls, "fake", {.max_chunk_bytes = 8}), digest);
  EXPECT_NE(ScheduleDigest(calls, "fake", {.pipeline_depth = 1}), digest);
  EXPECT_NE(ScheduleDigest(calls, "fake", {.ring_slots = 6}), digest);
  auto changed = [&](auto member, auto value) {
    auto copy = calls;
    copy[1].*member = value;
    EXPECT_NE(ScheduleDigest(copy, "fake", {}), digest);
  };
  changed(&CollectiveCall::op, CollectiveOp::kAllGather);
  changed(&CollectiveCall::element, CollectiveElement::kByte);
  changed(&CollectiveCall::root, std::uint8_t{1});
  changed(&CollectiveCall::count, 3U);
  calls[1].ordinal++;
  EXPECT_NE(ScheduleDigest(calls, "fake", {}), digest);
}
TEST(CollectiveSchedule, Argmax) {
  constexpr auto inf = std::numeric_limits<float>::infinity();
  std::array<VocabCandidate, 3> row{{{3, 99}, {3, 5}, {-inf, 1}}};
  auto invalid = [&] {
    const auto result = VocabArgmaxReduce(row);
    EXPECT_TRUE(std::isnan(result.value));
    EXPECT_EQ(result.global_id, kInvalidArgmaxId);
  };
  EXPECT_EQ(VocabArgmaxReduce(row).global_id, 5U);
  row[2].value = std::numeric_limits<float>::quiet_NaN();
  invalid();
  row[2].value = inf;
  invalid();
  row.fill({-inf, 0});
  invalid();
}
}  // namespace
}  // namespace llmp::providers
