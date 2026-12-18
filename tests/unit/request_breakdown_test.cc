// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A request's breakdown (runtime/request_breakdown.h, M6 S2): each part
// accumulates on its own, and with the remainder they add up to the wall
// time; the first token closes the first-token compute.

#include "runtime/request_breakdown.h"

#include <gtest/gtest.h>

#include <chrono>
#include <string>

namespace {

using llmp::runtime::api::Paging;
using llmp::runtime::api::RequestBreakdown;
using std::chrono::milliseconds;

double Sum(const RequestBreakdown::Report& r) {
  return r.queue + r.paging + r.first_token + r.compute + r.paused + r.other;
}

TEST(RequestBreakdown, PartsAndTheRemainderAddUpToTheWallTime) {
  const RequestBreakdown::Clock::time_point t0{};
  RequestBreakdown b;
  b.TakenUp(t0, t0 + milliseconds(1000));  // queued for 1 s
  b.Paged({.seconds = 2.0,
           .restore_seconds = 0.5,
           .read_bytes = 100,
           .written_bytes = 50,
           .swap = true});
  b.Computed(0.5);  // a prefill chunk
  b.Emitted(t0 + milliseconds(3750));
  b.Computed(0.25);                    // the unit that committed the first token
  b.Computed(1.0);                     // decode after it
  b.Emitted(t0 + milliseconds(4800));  // a later token: not the first
  b.SetAside(t0 + milliseconds(5000));
  b.SetAside(t0 + milliseconds(5500));  // already waiting: one pause
  b.TakenUp(t0, t0 + milliseconds(7000));
  b.Preempted(0.5);
  b.Paged({.seconds = 0.25, .restore_seconds = 0.25, .read_bytes = 10});  // its own restore
  const auto r = b.Finish(t0, t0 + milliseconds(10000));
  EXPECT_NEAR(r.wall, 10.0, 1e-9);
  EXPECT_NEAR(r.queue, 1.0, 1e-9);
  EXPECT_NEAR(r.paging, 2.25, 1e-9);
  EXPECT_NEAR(r.restore, 0.75, 1e-9);
  EXPECT_NEAR(r.first_token, 0.75, 1e-9);
  EXPECT_NEAR(r.compute, 1.0, 1e-9);
  EXPECT_NEAR(r.paused, 2.5, 1e-9);
  EXPECT_EQ(r.pauses, 2U);
  EXPECT_EQ(r.swaps, 1U);
  EXPECT_EQ(r.read_bytes, 110U);
  EXPECT_EQ(r.written_bytes, 50U);
  ASSERT_TRUE(r.time_to_first_token.has_value());
  EXPECT_NEAR(*r.time_to_first_token, 3.75, 1e-9);
  EXPECT_NEAR(r.other, 2.5, 1e-9);
  EXPECT_NEAR(Sum(r), r.wall, 1e-9);
  EXPECT_TRUE(r.involved());
  const std::string text = Describe(r);
  EXPECT_NE(text.find("paging 2.250 s (1 swaps"), std::string::npos) << text;
  EXPECT_NE(text.find("paused 2 times 2.500 s"), std::string::npos) << text;
  EXPECT_NE(text.find("other 2.500 s"), std::string::npos) << text;
}

TEST(RequestBreakdown, AnOrdinaryRequestIsNotInvolved) {
  const RequestBreakdown::Clock::time_point t0{};
  RequestBreakdown b;
  b.TakenUp(t0, t0 + milliseconds(10));
  b.Computed(0.05);                  // its prefill
  b.Emitted(t0 + milliseconds(80));  // during the next unit,
  b.Computed(0.02);                  // reported after it: still the first token's
  b.Computed(0.01);                  // a decode step
  const auto r = b.Finish(t0, t0 + milliseconds(100));
  EXPECT_FALSE(r.involved());
  EXPECT_NEAR(r.first_token, 0.07, 1e-9);
  EXPECT_NEAR(r.compute, 0.01, 1e-9);
  EXPECT_NEAR(r.other, 0.01, 1e-12);
  EXPECT_NEAR(Sum(r), r.wall, 1e-9);
}

TEST(RequestBreakdown, OneNeverTakenUpWaitedThroughout) {
  const RequestBreakdown::Clock::time_point t0{};
  const auto r = RequestBreakdown{}.Finish(t0, t0 + milliseconds(250));
  EXPECT_NEAR(r.queue, 0.25, 1e-9);
  EXPECT_NEAR(r.other, 0.0, 1e-9);
  EXPECT_FALSE(r.time_to_first_token.has_value());
}

TEST(RequestBreakdown, APauseStillOpenAtTheEndCountsToTheEnd) {
  const RequestBreakdown::Clock::time_point t0{};
  RequestBreakdown b;
  b.TakenUp(t0, t0);
  b.SetAside(t0 + milliseconds(100));
  const auto r = b.Finish(t0, t0 + milliseconds(400));
  EXPECT_NEAR(r.paused, 0.3, 1e-9);
  EXPECT_EQ(r.pauses, 1U);
  EXPECT_NEAR(Sum(r), r.wall, 1e-9);
}

}  // namespace
