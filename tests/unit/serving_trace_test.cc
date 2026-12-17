// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A swap's displacement record (runtime/serving_trace.h): which models'
// weights it displaced and how much it reloaded, as the swap log line's
// text and as `displaced` trace events beside the swap's own.

#include "runtime/serving_trace.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <string_view>

#include "base/trace.h"
#include "runtime/serving.h"

namespace {

namespace rt = llmp::runtime;
namespace trace = llmp::base::trace;

constexpr std::uint64_t kExtent = std::uint64_t{2} << 20U;

rt::SwapParts Parts() {
  rt::SwapParts parts;
  parts.from = "a";
  parts.to = "b";
  parts.requested = rt::Clock::now();
  parts.ready = parts.requested + std::chrono::milliseconds(5);
  parts.displaced.push_back({.model = "a", .extents = 3, .bytes = 3 * kExtent});
  parts.displaced.push_back({.model = "c", .extents = 512, .bytes = 512 * kExtent});
  parts.reloaded_extents = 1024;
  parts.reloaded_bytes = 1024 * kExtent;
  return parts;
}

std::uint64_t Arg(const trace::Event& e, std::string_view key) {
  for (std::uint8_t i = 0; i < e.arg_count; ++i) {
    if (e.args[i].key == key) return e.args[i].value;
  }
  ADD_FAILURE() << "no argument " << key << " on " << e.name;
  return 0;
}

TEST(ServingTrace, DescribesEachDisplacedModelAndTheReload) {
  EXPECT_EQ(rt::DescribeDisplacement(Parts()),
            "displaced a 3 weight extents (0.006 GiB), c 512 weight extents (1.000 GiB); "
            "reloaded 1024 extents (2.000 GiB)");
  const rt::SwapParts none;
  EXPECT_EQ(rt::DescribeDisplacement(none), "displaced nothing; reloaded 0 extents (0.000 GiB)");
}

TEST(ServingTrace, ASwapRecordsOneDisplacedEventPerModel) {
  // A capture keeps only what began after it started.
  ASSERT_TRUE(trace::Process().Start(64));
  const rt::SwapParts parts = Parts();
  rt::TraceSwap(parts, parts.ready);
  const auto capture = trace::Process().Stop();
  ASSERT_TRUE(capture.has_value());
  int swaps = 0;
  int displaced = 0;
  for (const trace::Event& e : capture->events) {
    if (e.name == "swap") {
      ++swaps;
      EXPECT_EQ(Arg(e, "reloaded_bytes"), 1024 * kExtent);
    } else if (e.name == "displaced") {
      EXPECT_EQ(e.track, trace::Track::kSwap);
      EXPECT_EQ(e.detail_text(), "b");
      EXPECT_EQ(e.start_ns, trace::Ns(parts.requested));
      const bool first = displaced++ == 0;
      EXPECT_EQ(e.model_text(), first ? "a" : "c");
      EXPECT_EQ(Arg(e, "weight_extents"), first ? 3U : 512U);
      EXPECT_EQ(Arg(e, "weight_bytes"), (first ? 3U : 512U) * kExtent);
    }
  }
  EXPECT_EQ(swaps, 1);
  EXPECT_EQ(displaced, 2);
}

}  // namespace
