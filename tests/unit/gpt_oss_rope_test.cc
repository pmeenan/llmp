// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// gpt-oss's YaRN rotation in the reference executor (op.h's kRope with
// RopeParams::yarn_unrounded) against Hugging Face transformers' own
// frequencies (gpt_oss_rope_cases.h's golden): the unrounded correction
// range is HF's truncate false, the rounded one HF's truncate true.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "format/encoding.h"
#include "gpt_oss_rope_cases.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/reference/exec.h"

namespace llmp {
namespace {

namespace go = test_gpt_oss;

std::vector<float> RunReference(const go::YarnGolden& g, bool unrounded) {
  ir::Builder b;
  const auto tokens = static_cast<std::uint64_t>(go::kPositions.size());
  const auto x = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({g.head_dim, 1, tokens})));
  const auto pos = b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({tokens})));
  const auto out = b.Rope(x, pos, {}, go::Rotation(g, unrounded));
  b.Output(out);
  auto graph = std::move(b).Finish();
  EXPECT_TRUE(graph.has_value()) << (graph ? "" : graph.error().detail);
  if (!graph) return {};
  auto exec = kernels::reference::Executor::Create(*graph);
  EXPECT_TRUE(exec.has_value());
  if (!exec) return {};
  const std::vector<float> heads = go::UnitHeads(g.head_dim);
  EXPECT_TRUE(exec->BindValues(x, heads));
  std::vector<std::int64_t> positions(go::kPositions.begin(), go::kPositions.end());
  EXPECT_TRUE(exec->BindInts(pos, positions));
  EXPECT_TRUE(exec->Run().has_value());
  auto values = exec->Values(out);
  EXPECT_TRUE(values.has_value());
  return values ? *values : std::vector<float>{};
}

TEST(GptOssRopeTest, ReferenceYarnMatchesTransformersRoundedAndUnrounded) {
  const auto g = go::LoadYarnGolden();
  ASSERT_TRUE(g) << g.error();
  const std::vector<double> want_unrounded = go::Expected(*g, g->cases[0]);
  const std::vector<double> want_rounded = go::Expected(*g, g->cases[1]);
  const std::vector<float> unrounded = RunReference(*g, true);
  const std::vector<float> rounded = RunReference(*g, false);
  EXPECT_LE(go::WorstGap(unrounded, want_unrounded), go::kBound);
  EXPECT_LE(go::WorstGap(rounded, want_rounded), go::kBound);
  // The two ranges are told apart: each output is far from the other's.
  EXPECT_GT(go::WorstGap(unrounded, want_rounded), 0.1);
  EXPECT_GT(go::WorstGap(rounded, want_unrounded), 0.1);
}

// The IR refuses an unrounded range without YaRN or off a one-dimensional
// rotation over positions.
TEST(GptOssRopeTest, UnroundedRangeNeedsOneDimensionalYarn) {
  const auto build = [](ir::RopeParams p) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({64, 1, 4})));
    // A position a token, four a token for the multi-section modes.
    const bool multi = p.mode != ir::RopeMode::kNeox && p.mode != ir::RopeMode::kNormal;
    const auto pos =
        b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({multi ? 16ULL : 4ULL})));
    b.Output(b.Rope(x, pos, {}, p));
    return std::move(b).Finish().has_value();
  };
  const ir::RopeParams yarn{.mode = ir::RopeMode::kNeox,
                            .yarn_unrounded = true,
                            .dims = 64,
                            .original_context = 4096,
                            .base = 150000.0F,
                            .scale = 1.0F / 32.0F,
                            .ext_factor = 1.0F};
  EXPECT_TRUE(build(yarn));
  auto p = yarn;
  p.ext_factor = 0.0F;
  EXPECT_FALSE(build(p));
  p = yarn;
  p.mode = ir::RopeMode::kInterleavedMulti;
  p.sections = {11, 11, 10, 0};
  EXPECT_FALSE(build(p));
  p = yarn;
  p.reserved = {1, 0, 0};
  EXPECT_FALSE(build(p));
  p = yarn;
  p.llama3 = true;
  EXPECT_FALSE(build(p));
  p = yarn;
  p.table = true;
  EXPECT_FALSE(build(p));
  p = yarn;
  p.mode = ir::RopeMode::kNormal;
  EXPECT_TRUE(build(p));
}

}  // namespace
}  // namespace llmp
