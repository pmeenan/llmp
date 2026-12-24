// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "format/tensor_format.h"

namespace llmp::format {
namespace {
TEST(FormatSliceTest, EncodingQuanta) {
  const auto check = [](Encoding e, Layout l, EncodingParams p, std::uint64_t k, std::uint64_t n) {
    TensorFormat f{
        .encoding = e, .params = p, .layout = l, .shape = {.ne = {256, 256, 1, 1}, .rank = 2}};
    SCOPED_TRACE(static_cast<int>(e));
    ASSERT_TRUE(Validate(f));
    EXPECT_EQ(SliceQuantum(f, 0), k);
    EXPECT_EQ(SliceQuantum(f, 1), n);
    EXPECT_TRUE(SliceFormat(f, 1, 2));
    EXPECT_EQ(SliceFormat(f, 0, 2).has_value(), k <= 128);
    EXPECT_FALSE(SliceFormat(f, 1, 3));
  };
  check(Encoding::kExl3Trellis, Layout::kExl3Tiles, {.k_bits = 4, .codebook = Codebook::kMcg}, 128,
        128);
  check(Encoding::kExl3Trellis, Layout::kSplit,
        {.k_bits = 4, .codebook = Codebook::kMul1, .group = 64}, 64, 1);
  check(Encoding::kFitqTrellis, Layout::kSplit,
        {.fitq_code = FitqCode::kFq4p5, .fitq_scale = AffineScale::kF16, .unit_bits = 0x3DFCE181U},
        256, 1);
  check(Encoding::kFitqTrellis, Layout::kFitqTiles,
        {.fitq_code = FitqCode::kFq4p5,
         .fitq_scale = AffineScale::kF32,
         .rot_in = 1,
         .rot_out = 1,
         .fitq_a8_block_size = 64,
         .unit_bits = 0x3DFCE181U},
        64, 16);
  check(Encoding::kAffine, Layout::kSplit,
        {.bits = 4, .group = 128, .scale = AffineScale::kF16, .zero_point = true}, 256, 1);
  check(Encoding::kTfq6, Layout::kTfq6Tiles, {.tfq6_rate_x2 = 1, .tfq6_a8 = true}, 128, 128);
  check(Encoding::kNvfp4, Layout::kScaleAtoms, {}, 64, 128);
  check(Encoding::kMxfp4, Layout::kScaleAtoms, {}, 128, 128);
  check(Encoding::kMxfp8, Layout::kScaleAtoms, {}, 128, 128);
  check(Encoding::kFp8Scaled, Layout::kSplit, {.block_rows = 32, .block_cols = 128}, 128, 32);
  check(Encoding::kQ4_K, Layout::kGgmlBlocks, {}, 256, 1);
  check(Encoding::kAffine, Layout::kSplit, {.bits = 4, .group = 128, .scale = AffineScale::kF16},
        128, 1);
}
TEST(FormatSliceTest, RejectsPermutedInputsAndPaddedTrellis) {
  TensorFormat f{
      .encoding = Encoding::kAffine,
      .params = {.bits = 4, .group = 128, .scale = AffineScale::kF16, .zero_point = true},
      .layout = Layout::kPermutedSplit,
      .shape = {.ne = {256, 256, 1, 1}, .rank = 2}};
  ASSERT_TRUE(Validate(f));
  EXPECT_FALSE(SliceQuantum(f, 0));
  EXPECT_FALSE(SliceFormat(f, 0, 2));
  EXPECT_TRUE(SliceFormat(f, 1, 2));
  f = {.encoding = Encoding::kExl3Trellis,
       .params = {.k_bits = 4, .codebook = Codebook::kMcg},
       .layout = Layout::kExl3Tiles,
       .shape = {.ne = {144, 256, 1, 1}, .rank = 2}};
  ASSERT_TRUE(Validate(f));
  EXPECT_FALSE(SliceFormat(f, 1, 2));
}
TEST(FormatSliceTest, ExpertAndStackBoundaries) {
  TensorFormat f{.encoding = Encoding::kFitqTrellis,
                 .params = {.fitq_code = FitqCode::kFq4p5,
                            .fitq_scale = AffineScale::kF32,
                            .rot_in = 128,
                            .rot_out = 128,
                            .unit_bits = 0x3DFCE181U,
                            .fitq_input_major = true},
                 .layout = Layout::kFitqTiles,
                 .shape = {.ne = {128, 256, 4, 1}, .rank = 3}};
  ASSERT_TRUE(Validate(f));
  EXPECT_FALSE(SliceFormat(f, 0, 2));
  EXPECT_TRUE(SliceFormat(f, 2, 2));
  EXPECT_FALSE(SliceFormat(f, 2, 3));
  EXPECT_FALSE(SliceFormat(f, 3, 2));
  EXPECT_FALSE(SliceFormat(f, 1, 0));
  f.stacked = 2;
  EXPECT_FALSE(SliceFormat(f, 1, 2));
  f.shape.ne[1] = 512;
  EXPECT_TRUE(SliceFormat(f, 1, 2));
}
}  // namespace
}  // namespace llmp::format
