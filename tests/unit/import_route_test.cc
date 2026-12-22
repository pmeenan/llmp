// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/route.h"
#include "kernels/reference/decode.h"

namespace llmp::import {
namespace {
using format::Encoding;
using format::Layout;
using format::PartRole;

std::expected<void, Error> Stop() {
  return std::unexpected(Error{.rule = Rule::kIo, .reason = "test sink refused"});
}
void Check(const PartRoutePlan& plan, std::span<const std::byte> source,
           std::span<const std::byte> expected, std::size_t chunk,
           std::span<std::byte> workspace = {}) {
  auto run = plan.Start(workspace);
  ASSERT_TRUE(run);
  EXPECT_FALSE(run->Finish());
  std::vector<std::byte> guarded(expected.size() + 2, std::byte{0xAB});
  auto output = std::span(guarded).subspan(1, expected.size());
  std::vector<unsigned> coverage(expected.size(), 0);
  const PartSink sink = [&](std::uint64_t at,
                            std::span<const std::byte> bytes) -> std::expected<void, Error> {
    EXPECT_LE(at, output.size());
    if (at > output.size() || bytes.size() > output.size() - at) return Stop();
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      const auto dest = static_cast<std::size_t>(at) + i;
      ++coverage[dest];
      output[dest] = bytes[i];
    }
    return {};
  };
  for (std::size_t at = 0; at < source.size();) {
    const auto count = std::min(chunk, source.size() - at);
    ASSERT_TRUE(run->Consume(at, source.subspan(at, count), sink));
    at += count;
    EXPECT_EQ(run->received(), at);
  }
  ASSERT_TRUE(run->Finish());
  EXPECT_TRUE(std::ranges::equal(output, expected));
  EXPECT_TRUE(std::ranges::all_of(coverage, [](unsigned n) { return n == 1; }));
  EXPECT_EQ(guarded.front(), std::byte{0xAB});
  EXPECT_EQ(guarded.back(), std::byte{0xAB});
}

TEST(ImportRouteTest, CopiesOddFragmentsAndMovesAcknowledgedProgress) {
  std::array<std::byte, 1031> bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::byte>(i % 251);
  auto plan = PartRoutePlan::Copy(bytes.size());
  ASSERT_TRUE(plan);
  for (const std::size_t chunk : {1U, 3U, 37U, 4096U}) Check(*plan, bytes, bytes, chunk);
  auto first = plan->Start();
  ASSERT_TRUE(first);
  std::size_t written = 0;
  const PartSink sink = [&](std::uint64_t at,
                            std::span<const std::byte> part) -> std::expected<void, Error> {
    EXPECT_EQ(at, written);
    EXPECT_TRUE(std::ranges::equal(part, std::span(bytes).subspan(written, part.size())));
    written += part.size();
    return {};
  };
  ASSERT_TRUE(first->Consume(0, std::span(bytes).first(1), sink));
  auto moved = std::move(*first);
  EXPECT_FALSE(first->Finish());
  EXPECT_FALSE(first->Consume(1, std::span(bytes).subspan(1), sink));
  EXPECT_EQ(written, 1U);
  ASSERT_TRUE(moved.Consume(1, std::span(bytes).subspan(1), sink));
  EXPECT_TRUE(moved.Finish());
  EXPECT_EQ(written, bytes.size());
}

TEST(ImportRouteTest, PermutationsCoverEveryByteInEitherPartOrder) {
  // Two groups of three heads become three pairs. This fixed reference
  // ordering is independent of the cursor's source-to-destination formula.
  constexpr std::array<std::size_t, 6> source_heads{0, 3, 1, 4, 2, 5};
  for (const auto encoding :
       {Encoding::kF32, Encoding::kBF16, Encoding::kMxfp8, Encoding::kAffine}) {
    for (const auto axis : {HeadAxis::kRows, HeadAxis::kColumns}) {
      format::TensorFormat format{
          .encoding = encoding,
          .layout = encoding == Encoding::kMxfp8 || encoding == Encoding::kAffine ? Layout::kSplit
                                                                                  : Layout::kDense,
          .shape = {.ne = axis == HeadAxis::kRows ? std::array<std::uint64_t, 4>{64, 9, 1, 1}
                                                  : std::array<std::uint64_t, 4>{192, 3, 1, 1},
                    .rank = 2}};
      if (encoding == Encoding::kAffine)
        format.params = {.bits = 4, .group = 32, .scale = format::AffineScale::kBF16};
      auto permutation = HeadPermutationPlan::Make(
          format, axis, 2, 6, axis == HeadAxis::kRows ? 1 : 32, axis == HeadAxis::kRows ? 2 : 0);
      ASSERT_TRUE(permutation);
      EXPECT_FALSE(PartRoutePlan::Permute(*permutation, PartRole::kTensorScale));
      for (const bool reverse : {false, true}) {
        for (std::size_t i = 0; i < permutation->parts().size(); ++i) {
          const auto part = permutation->parts()[reverse ? permutation->parts().size() - 1 - i : i];
          const auto row_bytes = format::RowBytes(format, part.role);
          ASSERT_TRUE(row_bytes);
          const auto row = static_cast<std::size_t>(*row_bytes);
          std::vector<std::byte> source(static_cast<std::size_t>(part.bytes));
          for (std::size_t j = 0; j < source.size(); ++j)
            source[j] = static_cast<std::byte>((j * 7 + i * 23) % 251);
          auto expected = source;
          if (axis == HeadAxis::kRows) {
            for (std::size_t h = 0; h < source_heads.size(); ++h)
              std::copy_n(source.begin() + static_cast<std::ptrdiff_t>((2 + source_heads[h]) * row),
                          row, expected.begin() + static_cast<std::ptrdiff_t>((2 + h) * row));
          } else {
            const auto head = row / 6;
            for (std::size_t r = 0; r < 3; ++r)
              for (std::size_t h = 0; h < source_heads.size(); ++h)
                std::copy_n(
                    source.begin() + static_cast<std::ptrdiff_t>(r * row + source_heads[h] * head),
                    head, expected.begin() + static_cast<std::ptrdiff_t>(r * row + h * head));
          }
          const auto original = source;
          auto plan = PartRoutePlan::Permute(*permutation, part.role);
          ASSERT_TRUE(plan);
          for (const std::size_t chunk : {1U, 3U, 37U, 4096U})
            Check(*plan, source, expected, chunk);
          EXPECT_EQ(source, original);
        }
      }
    }
  }
}

// ModelOpt FP8 (one scalar scale for the whole matrix, described as one
// fp8_scaled block): the head permutation moves the codes' rows or columns and
// copies the one scale whole, and a format with more than one block is refused.
TEST(ImportRouteTest, SingleBlockFp8PermutesCodesAndCopiesTheScale) {
  constexpr std::array<std::size_t, 6> source_heads{0, 3, 1, 4, 2, 5};
  for (const auto axis : {HeadAxis::kRows, HeadAxis::kColumns}) {
    format::TensorFormat format{
        .encoding = Encoding::kFp8Scaled,
        .layout = Layout::kSplit,
        .shape = {.ne = axis == HeadAxis::kRows ? std::array<std::uint64_t, 4>{64, 9, 1, 1}
                                                : std::array<std::uint64_t, 4>{192, 3, 1, 1},
                  .rank = 2}};
    format.params.block_rows = static_cast<std::uint32_t>(format.shape.ne[1]);
    format.params.block_cols = static_cast<std::uint32_t>(format.shape.ne[0]);
    auto permutation = HeadPermutationPlan::Make(
        format, axis, 2, 6, axis == HeadAxis::kRows ? 1 : 32, axis == HeadAxis::kRows ? 2 : 0);
    ASSERT_TRUE(permutation);
    const auto find = [&](PartRole role) {
      return std::ranges::find(permutation->parts(), role, &format::PartExtent::role);
    };
    const auto codes = find(PartRole::kCodes);
    const auto scale = find(PartRole::kBlockScales);
    ASSERT_TRUE(codes != permutation->parts().end() && scale != permutation->parts().end());
    EXPECT_EQ(scale->bytes, 4U);
    const auto row = static_cast<std::size_t>(format.shape.ne[0]);
    std::vector<std::byte> source(static_cast<std::size_t>(codes->bytes));
    for (std::size_t j = 0; j < source.size(); ++j) source[j] = static_cast<std::byte>(j * 7 % 251);
    auto expected = source;
    if (axis == HeadAxis::kRows) {
      for (std::size_t h = 0; h < source_heads.size(); ++h)
        std::copy_n(source.begin() + static_cast<std::ptrdiff_t>((2 + source_heads[h]) * row), row,
                    expected.begin() + static_cast<std::ptrdiff_t>((2 + h) * row));
    } else {
      const auto head = row / 6;
      for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t h = 0; h < source_heads.size(); ++h)
          std::copy_n(
              source.begin() + static_cast<std::ptrdiff_t>(r * row + source_heads[h] * head), head,
              expected.begin() + static_cast<std::ptrdiff_t>(r * row + h * head));
    }
    auto code_plan = PartRoutePlan::Permute(*permutation, PartRole::kCodes);
    ASSERT_TRUE(code_plan);
    for (const std::size_t chunk : {1U, 3U, 37U, 4096U}) Check(*code_plan, source, expected, chunk);
    const std::array<std::byte, 4> one_scale{std::byte{1}, std::byte{2}, std::byte{3},
                                             std::byte{4}};
    auto scale_plan = PartRoutePlan::Permute(*permutation, PartRole::kBlockScales);
    ASSERT_TRUE(scale_plan);
    for (const std::size_t chunk : {1U, 3U}) Check(*scale_plan, one_scale, one_scale, chunk);
  }
  // A blocked grid is not one scale: refused.
  format::TensorFormat blocked{.encoding = Encoding::kFp8Scaled,
                               .layout = Layout::kSplit,
                               .shape = {.ne = {64, 9, 1, 1}, .rank = 2}};
  blocked.params.block_rows = 3;
  blocked.params.block_cols = 32;
  EXPECT_FALSE(HeadPermutationPlan::Make(blocked, HeadAxis::kRows, 2, 6, 1, 2));
}

TEST(ImportRouteTest, ScalarIdentityWidensExactBitsAcrossFragmentBoundaries) {
  constexpr std::array<std::uint16_t, 8> bf16{0x0000, 0x8000, 0x0001, 0x3F80,
                                              0xBF80, 0x7F80, 0x7F81, 0xFFFF};
  constexpr std::array<std::uint16_t, 8> f16{0x0000, 0x8000, 0x0001, 0x3C00,
                                             0xBC00, 0x7C00, 0x7C01, 0xFFFF};
  constexpr std::array<std::uint32_t, 8> f16_f32{0x00000000, 0x80000000, 0x33800000, 0x3F800000,
                                                 0xBF800000, 0x7F800000, 0x7F802000, 0xFFFFE000};
  for (const auto encoding : {Encoding::kBF16, Encoding::kF16, Encoding::kF32}) {
    std::vector<std::byte> source, expected;
    for (std::size_t i = 0; i < bf16.size(); ++i) {
      const auto bits = encoding == Encoding::kBF16 ? std::uint32_t{bf16[i]} << 16U : f16_f32[i];
      for (unsigned byte = 0; byte < 4; ++byte)
        expected.push_back(static_cast<std::byte>((bits >> (8U * byte)) & 0xFFU));
      const auto input = encoding == Encoding::kBF16  ? bf16[i]
                         : encoding == Encoding::kF16 ? f16[i]
                                                      : bits;
      for (unsigned byte = 0; byte < (encoding == Encoding::kF32 ? 4U : 2U); ++byte)
        source.push_back(static_cast<std::byte>((input >> (8U * byte)) & 0xFFU));
    }
    auto plan = PartRoutePlan::Fold(ScalarFold::kIdentity, bf16.size(), encoding);
    ASSERT_TRUE(plan);
    EXPECT_FALSE(plan->Start());
    std::array<std::byte, 64> workspace{};
    for (const std::size_t chunk : {1U, 3U, 5U, 64U})
      Check(*plan, source, expected, chunk, workspace);
  }
}

TEST(ImportRouteTest, ScalarCarryMatchesHistoricalBytesWithPaidWorkspace) {
  constexpr std::array<std::uint16_t, 4> words{0x0000, 0x8000, 0x3F00, 0xBF80};
  constexpr std::array<std::uint32_t, 4> norm{0x3F800000, 0x3F800000, 0x3FC00000, 0x00000000};
  constexpr std::array<std::uint32_t, 4> exp{0xBF800000, 0xBF800000, 0xBFD3094C, 0xBEBC5AB2};
  std::array<std::byte, 8> source{};
  for (std::size_t i = 0; i < words.size(); ++i)
    for (std::size_t b = 0; b < 2; ++b)
      source[2 * i + b] = static_cast<std::byte>(words[i] >> (8 * b));
  for (const auto fold : {ScalarFold::kNormPlusOne, ScalarFold::kANegExp}) {
    auto plan = PartRoutePlan::Fold(fold, words.size());
    ASSERT_TRUE(plan);
    std::array<std::byte, 16> expected{};
    const auto& values = fold == ScalarFold::kNormPlusOne ? norm : exp;
    for (std::size_t i = 0; i < values.size(); ++i)
      for (std::size_t b = 0; b < 4; ++b)
        expected[4 * i + b] = static_cast<std::byte>(values[i] >> (8 * b));
    for (const std::size_t workspace_size : {4U, 5U, 65536U}) {
      std::vector<std::byte> workspace(workspace_size);
      for (const std::size_t chunk : {1U, 3U, 7U, 4096U})
        Check(*plan, source, expected, chunk, workspace);
    }
  }
}

// Row-major one-byte block scales into the scale atoms (format/layout.h
// ScaleAtomOffset), losslessly, whatever the input's fragments.
TEST(ImportRouteTest, ScaleAtomsSwizzleWholeBandsLosslessly) {
  constexpr std::uint64_t kRows = 384, kBlocks = 12;
  std::vector<std::byte> source(kRows * kBlocks);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<std::byte>((i * 131 + 7) % 251);
  std::vector<std::byte> expected(source.size());
  for (std::uint64_t r = 0; r < kRows; ++r)
    for (std::uint64_t b = 0; b < kBlocks; ++b)
      expected[format::ScaleAtomOffset(r, b, kBlocks)] = source[(r * kBlocks) + b];
  auto plan = PartRoutePlan::ScaleAtoms(kRows, kBlocks);
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->input_bytes(), source.size());
  EXPECT_EQ(plan->output_bytes(), source.size());
  std::vector<std::byte> workspace(65536);
  for (const std::size_t chunk : {1U, 3U, 37U, 1536U, 4096U})
    Check(*plan, source, expected, chunk, workspace);
  // Whole 128-row output atoms of a multiple of 4 scales; padded whole
  // inputs require a multiple of 64 rows (matching NVFP4 relayout).
  EXPECT_FALSE(PartRoutePlan::ScaleAtoms(100, 12));
  EXPECT_FALSE(PartRoutePlan::ScaleAtoms(128, 6));
  EXPECT_FALSE(PartRoutePlan::ScaleAtoms(0, 4));
  EXPECT_FALSE(PartRoutePlan::ScaleAtoms(128, 0));
  // Two bands must be representable.
  EXPECT_FALSE(
      PartRoutePlan::ScaleAtoms(128, (std::numeric_limits<std::uint64_t>::max() / 256) + 4 -
                                         ((std::numeric_limits<std::uint64_t>::max() / 256) % 4)));
  EXPECT_EQ(plan->workspace_bytes(), 2 * 128 * kBlocks);
  EXPECT_FALSE(plan->Start(std::span(workspace).first(2 * 128 * kBlocks - 1)));
  EXPECT_TRUE(plan->Start(std::span(workspace).first(2 * 128 * kBlocks)));
}

TEST(ImportRouteTest, ScaleAtomsPadPartialTrailingBandWithZeros) {
  constexpr std::uint64_t kRows = 192, kPadded = 256, kBlocks = 12;
  std::vector<std::byte> source(kRows * kBlocks);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<std::byte>((i * 131 + 11) % 251);
  std::vector<std::byte> expected(kPadded * kBlocks, std::byte{0});
  for (std::uint64_t r = 0; r < kRows; ++r)
    for (std::uint64_t b = 0; b < kBlocks; ++b)
      expected[format::ScaleAtomOffset(r, b, kBlocks)] = source[(r * kBlocks) + b];
  auto plan = PartRoutePlan::ScaleAtoms(kRows, kBlocks);
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->input_bytes(), source.size());
  EXPECT_EQ(plan->output_bytes(), expected.size());
  std::vector<std::byte> workspace(65536);
  for (const std::size_t chunk : {1U, 37U, 1536U, 4096U})
    Check(*plan, source, expected, chunk, workspace);
}

TEST(ImportRouteTest, ScaleAtomsPadsEachExpertIndependently) {
  constexpr std::uint64_t kRows = 192, kPadded = 256, kBlocks = 12, kExperts = 3;
  std::vector<std::byte> source(kExperts * kRows * kBlocks);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<std::byte>((i * 97 + 19) % 251);
  std::vector<std::byte> expected(kExperts * kPadded * kBlocks, std::byte{0});
  for (std::uint64_t e = 0; e < kExperts; ++e) {
    const std::uint64_t src_base = e * kRows * kBlocks;
    const std::uint64_t dst_base = e * kPadded * kBlocks;
    for (std::uint64_t r = 0; r < kRows; ++r)
      for (std::uint64_t b = 0; b < kBlocks; ++b)
        expected[dst_base + format::ScaleAtomOffset(r, b, kBlocks)] =
            source[src_base + (r * kBlocks) + b];
  }
  auto plan = PartRoutePlan::ScaleAtoms(kRows, kBlocks, 0, 0, kExperts);
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->input_bytes(), source.size());
  EXPECT_EQ(plan->output_bytes(), expected.size());
  EXPECT_EQ(plan->span(), expected.size());
  std::vector<std::byte> workspace(65536);
  for (const std::size_t chunk : {1U, 37U, 1536U, 4096U})
    Check(*plan, source, expected, chunk, workspace);
}

// Two stacked half-atom halves (e.g. gate + up of 704 rows each -> 1408 rows =
// 11 whole 128-row scale-atom bands) share one span and write disjoint bytes
// matching a single concatenated ScaleAtoms swizzle.
TEST(ImportRouteTest, ScaleAtomsStackedHalfBandsCoverWholeSpanLosslessly) {
  constexpr std::uint64_t kHalf = 704, kTotal = 2 * kHalf, kBlocks = 12;
  std::vector<std::byte> full(kTotal * kBlocks);
  for (std::size_t i = 0; i < full.size(); ++i)
    full[i] = static_cast<std::byte>((i * 131 + 19) % 251);
  std::vector<std::byte> expected(full.size());
  for (std::uint64_t r = 0; r < kTotal; ++r)
    for (std::uint64_t b = 0; b < kBlocks; ++b)
      expected[format::ScaleAtomOffset(r, b, kBlocks)] = full[(r * kBlocks) + b];
  auto gate = PartRoutePlan::ScaleAtoms(kHalf, kBlocks, 0, kTotal);
  auto up = PartRoutePlan::ScaleAtoms(kHalf, kBlocks, kHalf, kTotal);
  ASSERT_TRUE(gate);
  ASSERT_TRUE(up);
  EXPECT_EQ(gate->span(), kTotal * kBlocks);
  EXPECT_EQ(up->span(), kTotal * kBlocks);
  EXPECT_EQ(gate->output_bytes(), kHalf * kBlocks);
  EXPECT_EQ(up->output_bytes(), kHalf * kBlocks);
  std::vector<std::byte> ws(static_cast<std::size_t>(gate->workspace_bytes()));
  for (const std::size_t chunk : {1U, 37U, 1536U, 4096U}) {
    std::vector<std::byte> actual(kTotal * kBlocks, std::byte{0xFF});
    std::vector<bool> written(kTotal * kBlocks, false);
    auto run_half = [&](const PartRoutePlan& plan, std::span<const std::byte> src) {
      auto exec = plan.Start(ws);
      ASSERT_TRUE(exec);
      for (std::size_t at = 0; at < src.size(); at += chunk) {
        const auto piece = src.subspan(at, std::min(chunk, src.size() - at));
        ASSERT_TRUE(exec->Consume(
            at, piece,
            [&](std::uint64_t off, std::span<const std::byte> bytes) -> std::expected<void, Error> {
              EXPECT_LE(off + bytes.size(), actual.size());
              for (std::size_t i = 0; i < bytes.size(); ++i) {
                EXPECT_FALSE(written[off + i]);
                written[off + i] = true;
                actual[off + i] = bytes[i];
              }
              return {};
            }));
      }
      ASSERT_TRUE(exec->Finish());
    };
    run_half(*gate, std::span(full).first(kHalf * kBlocks));
    run_half(*up, std::span(full).subspan(kHalf * kBlocks));
    EXPECT_TRUE(std::ranges::all_of(written, [](bool v) { return v; }));
    EXPECT_EQ(actual, expected);
  }
  EXPECT_FALSE(PartRoutePlan::ScaleAtoms(704, kBlocks, 0, 704));
  EXPECT_FALSE(PartRoutePlan::ScaleAtoms(16, kBlocks, 0, 128));
  EXPECT_FALSE(PartRoutePlan::ScaleAtoms(64, kBlocks, 16, 128));
}

TEST(ImportRouteTest, PermutedAtomsHaveFundedWorkspaceAndTerminalSinkFailures) {
  const format::TensorFormat f{.encoding = Encoding::kMxfp8,
                               .layout = Layout::kSplit,
                               .shape = {.ne = {384, 384, 1, 1}, .rank = 2}};
  auto permutation = HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 32, 64);
  ASSERT_TRUE(permutation);
  auto plan = PartRoutePlan::PermuteScaleAtoms(*permutation);
  ASSERT_TRUE(plan);
  constexpr std::uint64_t kBlocks = 12, kRows = 384;
  EXPECT_EQ(plan->workspace_bytes(), (kRows + 128) * kBlocks);
  std::vector<std::byte> workspace(static_cast<std::size_t>(plan->workspace_bytes()));
  EXPECT_FALSE(plan->Start(std::span(workspace).first(workspace.size() - 1)));
  std::vector<std::byte> source(kRows * kBlocks), expected(source.size());
  for (std::uint64_t r = 0; r < kRows; ++r) {
    const auto head = r >= 64 && r < 256 ? (r - 64) / 32 : 0;
    const auto dest = r >= 64 && r < 256 ? 64 + (head % 3 * 2 + head / 3) * 32 + r % 32 : r;
    for (std::uint64_t b = 0; b < kBlocks; ++b) {
      const auto value = static_cast<std::byte>((r * 17 + b * 13) % 251);
      source[r * kBlocks + b] = value;
      expected[format::ScaleAtomOffset(dest, b, kBlocks)] = value;
    }
  }
  for (const std::size_t chunk : {1U, 37U, 1536U, 4096U})
    Check(*plan, source, expected, chunk, workspace);
  auto run = plan->Start(workspace);
  ASSERT_TRUE(run);
  unsigned calls = 0;
  const PartSink fail = [&](std::uint64_t, std::span<const std::byte>) {
    ++calls;
    return Stop();
  };
  EXPECT_FALSE(run->Consume(0, source, fail));
  EXPECT_EQ(calls, 1U);
  EXPECT_FALSE(run->Finish());
  EXPECT_FALSE(run->Consume(source.size(), {}, fail));
  EXPECT_EQ(calls, 1U);
}

// Past 256 scales a row (NVFP4 at hidden 5120 and 7168: 320 and 448), a
// band outgrows half of 64 KiB: the route asks for its own two bands.
TEST(ImportRouteTest, ScaleAtomsOfWideRowsNeedTheirOwnTwoBands) {
  for (const std::uint64_t blocks : {260U, 320U, 448U}) {
    SCOPED_TRACE(blocks);
    constexpr std::uint64_t kRows = 256;
    std::vector<std::byte> source(kRows * blocks);
    for (std::size_t i = 0; i < source.size(); ++i)
      source[i] = static_cast<std::byte>((i * 131 + 7) % 251);
    std::vector<std::byte> expected(source.size());
    for (std::uint64_t r = 0; r < kRows; ++r)
      for (std::uint64_t b = 0; b < blocks; ++b)
        expected[format::ScaleAtomOffset(r, b, blocks)] = source[(r * blocks) + b];
    auto plan = PartRoutePlan::ScaleAtoms(kRows, blocks);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->workspace_bytes(), 2 * 128 * blocks);
    std::vector<std::byte> workspace(static_cast<std::size_t>(plan->workspace_bytes()));
    if (blocks > 256) {
      EXPECT_FALSE(plan->Start(std::span(workspace).first(65536)));
    }
    for (const std::size_t chunk : {1U, 37U, 4096U})
      Check(*plan, source, expected, chunk, workspace);
  }
}

// Two parts' rows side by side: each lane's rows at its offset in a row,
// as they arrive.
TEST(ImportRouteTest, StridedLanesInterleaveRows) {
  constexpr std::uint64_t kRows = 37, kCodes = 8, kScales = 2, kStride = kCodes + kScales;
  std::vector<std::byte> codes(kRows * kCodes), scales(kRows * kScales);
  for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<std::byte>(i % 251);
  for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<std::byte>(200 + i % 50);
  for (const bool scale_lane : {false, true}) {
    const auto& source = scale_lane ? scales : codes;
    const auto row = scale_lane ? kScales : kCodes;
    auto plan = PartRoutePlan::Strided(kRows, row, kStride, scale_lane ? kCodes : 0);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->output_bytes(), source.size());
    EXPECT_EQ(plan->span(), kRows * kStride);
    for (const std::size_t chunk : {1U, 3U, 9U, 4096U}) {
      auto run = plan->Start();
      ASSERT_TRUE(run);
      std::vector<std::byte> out(kRows * kStride, std::byte{0xEE});
      const PartSink sink = [&](std::uint64_t at,
                                std::span<const std::byte> bytes) -> std::expected<void, Error> {
        if (at > out.size() || bytes.size() > out.size() - at) return Stop();
        std::ranges::copy(bytes, out.begin() + static_cast<std::ptrdiff_t>(at));
        return {};
      };
      for (std::size_t at = 0; at < source.size(); at += chunk)
        ASSERT_TRUE(run->Consume(
            at, std::span(source).subspan(at, std::min(chunk, source.size() - at)), sink));
      ASSERT_TRUE(run->Finish());
      for (std::uint64_t r = 0; r < kRows; ++r)
        for (std::uint64_t b = 0; b < kStride; ++b) {
          const bool mine = scale_lane ? b >= kCodes : b < kCodes;
          const auto want =
              !mine ? std::byte{0xEE} : source[(r * row) + (scale_lane ? b - kCodes : b)];
          ASSERT_EQ(out[(r * kStride) + b], want) << r << ':' << b;
        }
    }
  }
  EXPECT_FALSE(PartRoutePlan::Strided(4, 8, 6, 0));   // a row past its stride
  EXPECT_FALSE(PartRoutePlan::Strided(4, 2, 10, 9));  // a lane past its stride
  EXPECT_FALSE(PartRoutePlan::Strided(0, 2, 10, 0));
}

// A fold under a head reorder (A: -exp(A_log) per value head, tiled): each
// value folded into its reordered place.
TEST(ImportRouteTest, PermutedFoldsFoldEachHeadIntoItsPlace) {
  constexpr std::array<std::size_t, 6> source_heads{0, 3, 1, 4, 2, 5};
  const format::TensorFormat bf16{.encoding = Encoding::kBF16,
                                  .layout = Layout::kDense,
                                  .shape = {.ne = {6, 1, 1, 1}, .rank = 2}};
  auto permutation = HeadPermutationPlan::Make(bf16, HeadAxis::kColumns, 2, 6, 1, 0);
  ASSERT_TRUE(permutation);
  constexpr std::array<std::uint16_t, 6> words{0x0000, 0x3F00, 0xBF80, 0x4000, 0x3E80, 0xC040};
  std::array<std::byte, 12> source{};
  for (std::size_t i = 0; i < words.size(); ++i)
    for (std::size_t b = 0; b < 2; ++b)
      source[2 * i + b] = static_cast<std::byte>(words[i] >> (8 * b));
  for (const auto fold : {ScalarFold::kNormPlusOne, ScalarFold::kANegExp}) {
    std::array<std::byte, 24> expected{};
    for (std::size_t h = 0; h < source_heads.size(); ++h)
      ASSERT_TRUE(FoldBf16(fold, std::span(source).subspan(2 * source_heads[h], 2),
                           std::span(expected).subspan(4 * h, 4)));
    auto plan = PartRoutePlan::PermuteFold(*permutation, PartRole::kData, fold);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->output_bytes(), 24U);
    std::vector<std::byte> workspace(65536);
    for (const std::size_t chunk : {1U, 5U, 4096U})
      Check(*plan, source, expected, chunk, workspace);
    EXPECT_FALSE(plan->Start(std::span(workspace).first(35)));
  }
  EXPECT_FALSE(
      PartRoutePlan::PermuteFold(*permutation, PartRole::kData, static_cast<ScalarFold>(255)));
}

// spec::SourceRelayout's transposes, bit for bit: a [R, C] source's element
// (r, c) lands at c * R + r (kTranspose) or, rows reversed, source (R - 1 - r,
// c) at c * R + r (kTransposeReversed), each widened exactly to F32; at
// Inkling 2's shapes (rel_logits_proj [16, 1024], a static convolution's
// lag-major [4, 1024]) and a small odd one, across fragment boundaries.
TEST(ImportRouteTest, TransposeFoldsPlaceEachWidenedElementBitExactly) {
  for (const auto encoding : {Encoding::kBF16, Encoding::kF16, Encoding::kF32})
    for (const auto [rows, cols] :
         {std::pair<std::uint64_t, std::uint64_t>{3, 5}, {16, 1024}, {4, 1024}})
      for (const bool reversed : {false, true}) {
        const std::uint64_t n = rows * cols;
        const unsigned elem = encoding == Encoding::kF32 ? 4 : 2;
        std::vector<std::byte> source(n * elem);
        std::vector<std::uint32_t> widened(n);
        for (std::uint64_t i = 0; i < n; ++i) {
          // Finite values of every sign and magnitude (F16: an exact F32 via
          // its own 2^-24 grid; small normal and subnormal ones).
          std::uint32_t bits = 0, stored = 0;
          if (encoding == Encoding::kBF16) {
            stored = static_cast<std::uint32_t>(((i * 7919U) & 0x7F7FU) | ((i & 1U) << 15U));
            bits = stored << 16U;
          } else if (encoding == Encoding::kF16) {
            stored = static_cast<std::uint32_t>(((i * 31U) & 0x03FFU) | ((i % 3U) << 10U) |
                                                ((i & 1U) << 15U));
            const float value = static_cast<float>(F16Double(static_cast<std::uint16_t>(stored)));
            bits = std::bit_cast<std::uint32_t>(value);
          } else {
            stored = bits = static_cast<std::uint32_t>(i * 2654435761U) & 0xBF7FFFFFU;
          }
          for (unsigned b = 0; b < elem; ++b)
            source[(i * elem) + b] = static_cast<std::byte>((stored >> (8U * b)) & 0xFFU);
          widened[i] = bits;
        }
        std::vector<std::byte> expected(n * 4);
        for (std::uint64_t c = 0; c < cols; ++c)
          for (std::uint64_t r = 0; r < rows; ++r) {
            const std::uint64_t from = ((reversed ? rows - 1 - r : r) * cols) + c;
            for (unsigned b = 0; b < 4; ++b)
              expected[((c * rows + r) * 4) + b] =
                  static_cast<std::byte>((widened[from] >> (8U * b)) & 0xFFU);
          }
        auto plan = PartRoutePlan::TransposeFold({.rows = rows, .cols = cols, .reversed = reversed},
                                                 encoding);
        ASSERT_TRUE(plan);
        EXPECT_EQ(plan->input_bytes(), n * elem);
        EXPECT_EQ(plan->output_bytes(), n * 4);
        EXPECT_EQ(plan->workspace_bytes(), n * 4);
        ASSERT_TRUE(plan->transpose());
        std::vector<std::byte> workspace(n * 4);
        EXPECT_FALSE(plan->Start(std::span(workspace).first(workspace.size() - 1)));
        for (const std::size_t chunk : {std::size_t{1}, std::size_t{3}, std::size_t{4096}})
          Check(*plan, source, expected, chunk, workspace);
      }
  // Only a small whole BF16/F16/F32 table: none empty, above 2^18 elements,
  // overflowing or quantized.
  EXPECT_FALSE(PartRoutePlan::TransposeFold({.rows = 0, .cols = 4}, Encoding::kBF16));
  EXPECT_FALSE(PartRoutePlan::TransposeFold({.rows = 4, .cols = 0}, Encoding::kBF16));
  EXPECT_TRUE(PartRoutePlan::TransposeFold({.rows = 256, .cols = 1024}, Encoding::kF32));
  EXPECT_FALSE(PartRoutePlan::TransposeFold({.rows = 257, .cols = 1024}, Encoding::kF32));
  EXPECT_FALSE(PartRoutePlan::TransposeFold(
      {.rows = std::uint64_t{1} << 40U, .cols = std::uint64_t{1} << 40U}, Encoding::kF32));
  EXPECT_FALSE(PartRoutePlan::TransposeFold({.rows = 4, .cols = 16}, Encoding::kNvfp4));
  EXPECT_FALSE(PartRoutePlan::TransposeFold({.rows = 4, .cols = 16}, Encoding::kI32));
}

TEST(ImportRouteTest, RejectsGeometryWorkspaceAndNoncontiguousInputBeforeSink) {
  EXPECT_FALSE(PartRoutePlan::Copy(0));
  EXPECT_FALSE(PartRoutePlan::Fold(static_cast<ScalarFold>(255), 1));
  EXPECT_FALSE(PartRoutePlan::Fold(ScalarFold::kNormPlusOne, 0));
  EXPECT_FALSE(
      PartRoutePlan::Fold(ScalarFold::kNormPlusOne, std::numeric_limits<std::uint64_t>::max()));
  auto plan = PartRoutePlan::Fold(ScalarFold::kNormPlusOne, 2);
  ASSERT_TRUE(plan);
  std::array<std::byte, 8> bytes{};
  EXPECT_FALSE(plan->Start(std::span(bytes).first(3)));
  std::size_t calls = 0;
  const PartSink sink = [&](std::uint64_t,
                            std::span<const std::byte>) -> std::expected<void, Error> {
    ++calls;
    return {};
  };
  for (const int bad : {0, 1, 2}) {
    auto run = plan->Start(bytes);
    ASSERT_TRUE(run);
    const std::array<std::byte, 5> source{};
    if (bad == 0) EXPECT_FALSE(run->Consume(1, std::span(source).first(2), sink));
    if (bad == 1) EXPECT_FALSE(run->Consume(0, source, sink));
    if (bad == 2) EXPECT_FALSE(run->Consume(0, std::span(bytes).first(2), sink));
    EXPECT_FALSE(run->Finish());
    EXPECT_FALSE(run->Consume(0, {}, sink));
  }
  EXPECT_EQ(calls, 0U);
}

TEST(ImportRouteTest, SinkFailureCancellationReentryAndAssignmentAreTerminal) {
  auto plan = PartRoutePlan::Copy(4);
  ASSERT_TRUE(plan);
  std::array<std::byte, 4> bytes{};
  for (const int failure : {0, 1, 2, 3}) {
    auto run = plan->Start();
    ASSERT_TRUE(run);
    std::size_t calls = 0;
    const PartSink sink = [&](std::uint64_t,
                              std::span<const std::byte>) -> std::expected<void, Error> {
      ++calls;
      EXPECT_FALSE(run->Finish());
      if (failure == 0) return Stop();
      if (failure == 1) run->Cancel();
      if (failure == 2) {
        const PartSink nested = [](std::uint64_t, std::span<const std::byte>) { return Stop(); };
        EXPECT_FALSE(run->Consume(0, {}, nested));
      }
      if (failure == 3) {
        // Replacing an active destination used to overwrite its four-byte
        // bound with one, then let the outer Consume advance past that bound.
        auto replacement_plan = PartRoutePlan::Copy(1);
        EXPECT_TRUE(replacement_plan);
        if (!replacement_plan) return Stop();
        auto replacement = replacement_plan->Start();
        EXPECT_TRUE(replacement);
        if (!replacement) return Stop();
        *run = std::move(*replacement);
      }
      return {};
    };
    EXPECT_FALSE(run->Consume(0, bytes, sink));
    EXPECT_FALSE(run->Finish());
    EXPECT_FALSE(run->Consume(0, bytes, sink));
    EXPECT_FALSE(run->Consume(4, bytes, sink));
    EXPECT_EQ(calls, 1U);
    EXPECT_EQ(run->received(), 0U);
  }
  auto fold = PartRoutePlan::Fold(ScalarFold::kANegExp, 2);
  ASSERT_TRUE(fold);
  std::array<std::byte, 4> workspace{};
  auto run = fold->Start(workspace);
  ASSERT_TRUE(run);
  // First scalar writes privately, second overflows binary64. No retry or
  // completion may certify this partially written output.
  const std::array source{std::byte{0}, std::byte{0}, std::byte{0x7F}, std::byte{0x7F}};
  std::size_t written = 0;
  EXPECT_FALSE(run->Consume(
      0, source,
      [&](std::uint64_t, std::span<const std::byte> output) -> std::expected<void, Error> {
        written += output.size();
        return {};
      }));
  EXPECT_EQ(written, 4U);
  EXPECT_EQ(run->received(), 2U);
  EXPECT_FALSE(run->Finish());
}

TEST(ImportRouteTest, CsfNvfp4DecodesSplitAndScaleAtoms) {
  constexpr std::uint64_t kRows = 128;
  constexpr std::uint64_t kCols = 32;
  constexpr std::uint64_t kTileBytes = 16 + 16 * (kCols / 2);    // 16 + 256 = 272
  constexpr std::uint64_t kTotalIn = (kRows / 16) * kTileBytes;  // 8 * 272 = 2176
  constexpr std::uint64_t kTotalOut = kRows * kCols;             // 4096

  std::vector<std::byte> input(kTotalIn);
  std::vector<std::byte> expected_split(kTotalOut);
  std::vector<std::byte> expected_atoms(kTotalOut);

  // Fill tiles
  for (std::uint64_t t = 0; t < kRows / 16; ++t) {
    auto* tile = reinterpret_cast<std::uint8_t*>(input.data() + t * kTileBytes);
    for (std::uint64_t r_in = 0; r_in < 16; ++r_in) {
      tile[r_in] = static_cast<std::uint8_t>(0x10 + ((t * 16 + r_in) % 32));
    }
    for (std::uint64_t r_in = 0; r_in < 16; ++r_in) {
      auto* nib_data = tile + 16 + r_in * (kCols / 2);
      for (std::uint64_t c = 0; c < kCols; ++c) {
        const std::uint8_t nib = static_cast<std::uint8_t>((r_in + c) % 15);
        if ((c & 1) == 0) {
          nib_data[c >> 1] = nib;
        } else {
          nib_data[c >> 1] |= static_cast<std::uint8_t>(nib << 4);
        }
        const std::uint64_t r_global = t * 16 + r_in;
        expected_split[r_global * kCols + c] = static_cast<std::byte>(tile[r_in] + nib);
      }
    }
  }

  // Add 3 exceptions
  std::vector<std::uint32_t> exceptions = {
      (0x25u << 24) | 17u,
      (0x3Au << 24) | 500u,
      (0x44u << 24) | 4000u,
  };
  for (std::uint32_t x : exceptions) {
    const std::uint32_t idx = x & 0x00ffffffu;
    const auto val = static_cast<std::uint8_t>((x >> 24) & 0xffu);
    expected_split[idx] = static_cast<std::byte>(val);
  }

  // Swizzle for expected atoms (for 128 rows)
  for (std::uint64_t r = 0; r < kRows; ++r) {
    for (std::uint64_t c = 0; c < kCols; ++c) {
      const auto dest = format::ScaleAtomOffset(r, c, kCols);
      expected_atoms[dest] = expected_split[r * kCols + c];
    }
  }

  // Test split output
  auto plan_split = PartRoutePlan::Csf(CsfCodec::kNvfp4Csf, kRows, kCols, false, exceptions);
  ASSERT_TRUE(plan_split);
  EXPECT_EQ(plan_split->input_bytes(), kTotalIn);
  EXPECT_EQ(plan_split->output_bytes(), kTotalOut);
  std::vector<std::byte> ws_split(plan_split->workspace_bytes());
  for (const std::size_t chunk : {1U, 17U, 272U, 1024U, 4096U}) {
    Check(*plan_split, input, expected_split, chunk, ws_split);
  }

  // Test scale atoms output
  auto plan_atoms = PartRoutePlan::Csf(CsfCodec::kNvfp4Csf, kRows, kCols, true, exceptions);
  ASSERT_TRUE(plan_atoms);
  EXPECT_EQ(plan_atoms->input_bytes(), kTotalIn);
  EXPECT_EQ(plan_atoms->output_bytes(), kTotalOut);
  std::vector<std::byte> ws_atoms(plan_atoms->workspace_bytes());
  for (const std::size_t chunk : {1U, 31U, 272U, 2176U, 4096U}) {
    Check(*plan_atoms, input, expected_atoms, chunk, ws_atoms);
  }
}

TEST(ImportRouteTest, CsfMxfp4DecodesSplitAndScaleAtoms) {
  constexpr std::uint64_t kRows = 128;
  constexpr std::uint64_t kCols = 32;
  constexpr std::uint64_t kTileBytes = 16 + 16 * (kCols / 8);    // 16 + 64 = 80
  constexpr std::uint64_t kTotalIn = (kRows / 16) * kTileBytes;  // 8 * 80 = 640
  constexpr std::uint64_t kTotalOut = kRows * kCols;             // 4096

  std::vector<std::byte> input(kTotalIn);
  std::vector<std::byte> expected_split(kTotalOut);
  std::vector<std::byte> expected_atoms(kTotalOut);

  // Fill tiles
  for (std::uint64_t t = 0; t < kRows / 16; ++t) {
    auto* tile = reinterpret_cast<std::uint8_t*>(input.data() + t * kTileBytes);
    for (std::uint64_t r_in = 0; r_in < 16; ++r_in) {
      tile[r_in] = static_cast<std::uint8_t>(0x20 + ((t * 16 + r_in) % 64));
    }
    for (std::uint64_t r_in = 0; r_in < 16; ++r_in) {
      auto* bit_data = tile + 16 + r_in * (kCols / 8);
      for (std::uint64_t c = 0; c < kCols; ++c) {
        const std::uint8_t bit = static_cast<std::uint8_t>((c >> 1) & 1);
        if (bit) {
          bit_data[c >> 3] |= static_cast<std::uint8_t>(1U << (c & 7));
        }
        const std::uint64_t r_global = t * 16 + r_in;
        expected_split[r_global * kCols + c] = static_cast<std::byte>(tile[r_in] + bit);
      }
    }
  }

  // Add exceptions
  std::vector<std::uint32_t> exceptions = {
      (0x7Eu << 24) | 42u,
      (0x88u << 24) | 1200u,
  };
  for (std::uint32_t x : exceptions) {
    const std::uint32_t idx = x & 0x00ffffffu;
    const auto val = static_cast<std::uint8_t>((x >> 24) & 0xffu);
    expected_split[idx] = static_cast<std::byte>(val);
  }

  // Swizzle for expected atoms
  for (std::uint64_t r = 0; r < kRows; ++r) {
    for (std::uint64_t c = 0; c < kCols; ++c) {
      const auto dest = format::ScaleAtomOffset(r, c, kCols);
      expected_atoms[dest] = expected_split[r * kCols + c];
    }
  }

  // Test split output
  auto plan_split = PartRoutePlan::Csf(CsfCodec::kMxfp4Csf, kRows, kCols, false, exceptions);
  ASSERT_TRUE(plan_split);
  EXPECT_EQ(plan_split->input_bytes(), kTotalIn);
  EXPECT_EQ(plan_split->output_bytes(), kTotalOut);
  std::vector<std::byte> ws_split(plan_split->workspace_bytes());
  for (const std::size_t chunk : {1U, 9U, 80U, 512U, 2048U}) {
    Check(*plan_split, input, expected_split, chunk, ws_split);
  }

  // Test scale atoms output
  auto plan_atoms = PartRoutePlan::Csf(CsfCodec::kMxfp4Csf, kRows, kCols, true, exceptions);
  ASSERT_TRUE(plan_atoms);
  EXPECT_EQ(plan_atoms->input_bytes(), kTotalIn);
  EXPECT_EQ(plan_atoms->output_bytes(), kTotalOut);
  std::vector<std::byte> ws_atoms(plan_atoms->workspace_bytes());
  for (const std::size_t chunk : {1U, 13U, 80U, 640U, 4096U}) {
    Check(*plan_atoms, input, expected_atoms, chunk, ws_atoms);
  }
}

TEST(ImportRouteTest, CsfRefusesInvalidGeometryExceptionsAndUndefinedCodes) {
  // NVFP4: cols % 2 != 0
  EXPECT_FALSE(PartRoutePlan::Csf(CsfCodec::kNvfp4Csf, 16, 3, false));
  // MXFP4: cols % 8 != 0
  EXPECT_FALSE(PartRoutePlan::Csf(CsfCodec::kMxfp4Csf, 16, 4, false));
  // Out of range exception
  EXPECT_FALSE(PartRoutePlan::Csf(CsfCodec::kNvfp4Csf, 16, 16, false, {(0x10u << 24) | 256u}));
  // Scale atoms requires rows % 128 == 0 and cols % 4 == 0
  EXPECT_FALSE(PartRoutePlan::Csf(CsfCodec::kNvfp4Csf, 64, 16, true));
  EXPECT_FALSE(PartRoutePlan::Csf(CsfCodec::kNvfp4Csf, 128, 2, true));

  // Undefined codes refusal during Consume:
  // For NVFP4 (UE4M3): 0x7F is undefined / NaN.
  {
    auto plan = PartRoutePlan::Csf(CsfCodec::kNvfp4Csf, 16, 2, false);
    ASSERT_TRUE(plan);
    std::vector<std::byte> ws(plan->workspace_bytes());
    auto run = plan->Start(ws);
    ASSERT_TRUE(run);
    std::vector<std::byte> in(plan->input_bytes(), std::byte{0});
    in[0] = std::byte{0x7F};
    const PartSink sink =
        [](std::uint64_t, std::span<const std::byte>) -> std::expected<void, Error> { return {}; };
    auto res = run->Consume(0, in, sink);
    EXPECT_FALSE(res);
  }

  // For MXFP4 (E8M0): 0xFF is undefined / NaN.
  {
    auto plan = PartRoutePlan::Csf(CsfCodec::kMxfp4Csf, 16, 8, false);
    ASSERT_TRUE(plan);
    std::vector<std::byte> ws(plan->workspace_bytes());
    auto run = plan->Start(ws);
    ASSERT_TRUE(run);
    std::vector<std::byte> in(plan->input_bytes(), std::byte{0});
    in[0] = std::byte{0xFF};
    const PartSink sink =
        [](std::uint64_t, std::span<const std::byte>) -> std::expected<void, Error> { return {}; };
    auto res = run->Consume(0, in, sink);
    EXPECT_FALSE(res);
  }
}

TEST(ImportRouteTest, CsfRealCheckpointBitExact) {
  namespace fs = std::filesystem;
  const fs::path dsv4_path =
      "/mnt/llm/checkpoints/hf/local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF@"
      "45fd997626821b131a904b1ae2304bb673c9458d/tensors/model-00002-of-00048.safetensors";
  if (fs::exists(dsv4_path)) {
    // layers.0.ffn.experts.0.w1.scale:
    // Fixed: offset 11748152, bytes 34816, shape [2048, 128]
    // Exceptions: offset 11782968, bytes 1108 (277 u32s), shape [277]
    int fd = ::open(dsv4_path.c_str(), O_RDONLY);
    ASSERT_GE(fd, 0);
    std::vector<std::byte> fixed_bytes(34816);
    ASSERT_EQ(::pread(fd, fixed_bytes.data(), fixed_bytes.size(), 11748152), 34816);
    std::vector<std::uint32_t> exceptions(277);
    ASSERT_EQ(::pread(fd, exceptions.data(), 1108, 11782968), 1108);
    ::close(fd);

    auto plan = PartRoutePlan::Csf(CsfCodec::kMxfp4Csf, 2048, 128, false, std::move(exceptions));
    ASSERT_TRUE(plan);
    std::vector<std::byte> output(2048 * 128);
    std::vector<std::byte> ws(plan->workspace_bytes());
    auto run = plan->Start(ws);
    ASSERT_TRUE(run);
    const PartSink sink = [&](std::uint64_t at,
                              std::span<const std::byte> part) -> std::expected<void, Error> {
      std::memcpy(output.data() + at, part.data(), part.size());
      return {};
    };
    ASSERT_TRUE(run->Consume(0, fixed_bytes, sink));
    ASSERT_TRUE(run->Finish());
    const auto hash = base::ToHex(base::Sha256().Update(output).Finish());
    EXPECT_EQ(hash, "f6d1dded5050229778c779005661fabd9db83ff6b78ea0c1ea488aa41d57ff5c");
  }

  const fs::path qwen_path =
      "/mnt/llm/checkpoints/hf/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD@"
      "dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2/tensors/model-00001-of-00021.safetensors";
  if (fs::exists(qwen_path)) {
    // model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale:
    // Fixed: offset 2864687024, bytes 53760, shape [160, 336]
    // Exceptions: offset 1150860, bytes 904 (226 u32s), shape [226]
    // Rows = 2560, cols = 40
    int fd = ::open(qwen_path.c_str(), O_RDONLY);
    ASSERT_GE(fd, 0);
    std::vector<std::byte> fixed_bytes(53760);
    ASSERT_EQ(::pread(fd, fixed_bytes.data(), fixed_bytes.size(), 2864687024), 53760);
    std::vector<std::uint32_t> exceptions(226);
    ASSERT_EQ(::pread(fd, exceptions.data(), 904, 1150860), 904);
    ::close(fd);

    auto plan = PartRoutePlan::Csf(CsfCodec::kNvfp4Csf, 2560, 40, false, std::move(exceptions));
    ASSERT_TRUE(plan);
    std::vector<std::byte> output(2560 * 40);
    std::vector<std::byte> ws(plan->workspace_bytes());
    auto run = plan->Start(ws);
    ASSERT_TRUE(run);
    const PartSink sink = [&](std::uint64_t at,
                              std::span<const std::byte> part) -> std::expected<void, Error> {
      std::memcpy(output.data() + at, part.data(), part.size());
      return {};
    };
    ASSERT_TRUE(run->Consume(0, fixed_bytes, sink));
    ASSERT_TRUE(run->Finish());
    const auto hash = base::ToHex(base::Sha256().Update(output).Finish());
    EXPECT_EQ(hash, "e7a16aa0efb0bebaf528eb5053d011875e12ed7b06e183ecebd07ff14ea99220");
  }
}

TEST(ImportRouteTest, AffineUnpackAwqAndGptqMatchReferenceDecode) {
  constexpr std::array<std::uint8_t, 8> kAwqOrder = {0, 2, 4, 6, 1, 3, 5, 7};
  auto RunUnpack = [](const PartRoutePlan& plan,
                      std::span<const std::byte> input) -> std::vector<std::byte> {
    std::vector<std::byte> output(static_cast<std::size_t>(plan.output_bytes()));
    std::vector<std::byte> ws(static_cast<std::size_t>(plan.workspace_bytes()));
    auto run = plan.Start(ws);
    EXPECT_TRUE(run);
    const PartSink sink = [&](std::uint64_t at,
                              std::span<const std::byte> part) -> std::expected<void, Error> {
      std::memcpy(output.data() + at, part.data(), part.size());
      return {};
    };
    EXPECT_TRUE(run->Consume(0, input, sink));
    EXPECT_TRUE(run->Finish());
    return output;
  };

  // 1. AWQ: K = 64, N = 16, group = 32, bits = 4
  {
    constexpr std::uint64_t K = 64;
    constexpr std::uint64_t N = 16;
    constexpr std::uint32_t group = 32;
    constexpr std::uint64_t G = K / group;

    std::vector<std::uint8_t> codes(N * K);
    std::vector<float> scales(N * G);
    std::vector<std::uint8_t> zeros(N * G);
    std::vector<float> expected(N * K);

    for (std::uint64_t n = 0; n < N; ++n) {
      for (std::uint64_t g = 0; g < G; ++g) {
        scales[n * G + g] = 0.25f + static_cast<float>(n + g) * 0.125f;
        zeros[n * G + g] = static_cast<std::uint8_t>((n + g * 3) % 16);
      }
      for (std::uint64_t k = 0; k < K; ++k) {
        codes[n * K + k] = static_cast<std::uint8_t>((n * 3 + k * 7) % 16);
        const auto g = k / group;
        expected[n * K + k] =
            scales[n * G + g] * static_cast<float>(static_cast<int>(codes[n * K + k]) -
                                                   static_cast<int>(zeros[n * G + g]));
      }
    }

    // Pack into AWQ layout
    // qweight: [K, N / 8] uint32
    std::vector<std::uint32_t> awq_qweight(K * (N / 8), 0);
    for (std::uint64_t k = 0; k < K; ++k) {
      for (std::uint64_t c = 0; c < N / 8; ++c) {
        std::uint32_t word = 0;
        for (std::uint8_t p = 0; p < 8; ++p) {
          const auto n = c * 8 + kAwqOrder[p];
          word |= (static_cast<std::uint32_t>(codes[n * K + k] & 0xFU)) << (4U * p);
        }
        awq_qweight[k * (N / 8) + c] = word;
      }
    }

    // qzeros: [G, N / 8] uint32
    std::vector<std::uint32_t> awq_qzeros(G * (N / 8), 0);
    for (std::uint64_t g = 0; g < G; ++g) {
      for (std::uint64_t c = 0; c < N / 8; ++c) {
        std::uint32_t word = 0;
        for (std::uint8_t p = 0; p < 8; ++p) {
          const auto n = c * 8 + kAwqOrder[p];
          word |= (static_cast<std::uint32_t>(zeros[n * G + g] & 0xFU)) << (4U * p);
        }
        awq_qzeros[g * (N / 8) + c] = word;
      }
    }

    // scales: [G, N] float
    std::vector<float> awq_scales(G * N);
    for (std::uint64_t g = 0; g < G; ++g) {
      for (std::uint64_t n = 0; n < N; ++n) {
        awq_scales[g * N + n] = scales[n * G + g];
      }
    }

    // Unpack
    auto w_plan = PartRoutePlan::AffineUnpack(AffinePackInfo{
        .kind = AffinePackKind::kAwqCodes, .k = K, .n = N, .group = group, .bits = 4});
    ASSERT_TRUE(w_plan);
    auto z_plan = PartRoutePlan::AffineUnpack(AffinePackInfo{
        .kind = AffinePackKind::kAwqZeros, .k = K, .n = N, .group = group, .bits = 4});
    ASSERT_TRUE(z_plan);
    auto s_plan =
        PartRoutePlan::AffineUnpack(AffinePackInfo{.kind = AffinePackKind::kTransposeScales,
                                                   .k = K,
                                                   .n = N,
                                                   .group = group,
                                                   .bits = 4,
                                                   .scale_bytes = 4});
    ASSERT_TRUE(s_plan);

    auto unpacked_codes =
        RunUnpack(*w_plan, std::as_bytes(std::span<const std::uint32_t>(awq_qweight)));
    auto unpacked_zeros =
        RunUnpack(*z_plan, std::as_bytes(std::span<const std::uint32_t>(awq_qzeros)));
    auto unpacked_scales = RunUnpack(*s_plan, std::as_bytes(std::span<const float>(awq_scales)));

    format::TensorFormat f{
        .encoding = Encoding::kAffine,
        .params =
            {
                .bits = 4,
                .group = group,
                .scale = format::AffineScale::kF32,
                .zero_point = true,
            },
        .layout = Layout::kSplit,
        .shape = {.ne = {K, N, 1, 1}, .rank = 2},
    };
    std::array<kernels::reference::PartView, 3> views{
        kernels::reference::PartView{PartRole::kCodes, unpacked_codes},
        kernels::reference::PartView{PartRole::kBlockScales, unpacked_scales},
        kernels::reference::PartView{PartRole::kZeros, unpacked_zeros},
    };
    std::vector<float> decoded(N * K);
    auto decode_ok = kernels::reference::DecodeRows(f, views, 0, 0, N, decoded);
    ASSERT_TRUE(decode_ok);
    for (std::size_t i = 0; i < N * K; ++i) {
      EXPECT_FLOAT_EQ(decoded[i], expected[i]);
    }
  }

  // 2. GPTQ 4-bit (v1 and v2): K = 64, N = 16, group = 32, bits = 4
  for (bool v1 : {true, false}) {
    constexpr std::uint64_t K = 64;
    constexpr std::uint64_t N = 16;
    constexpr std::uint32_t group = 32;
    constexpr std::uint64_t G = K / group;
    constexpr std::uint64_t P = 32 / 4;  // 8

    std::vector<std::uint8_t> codes(N * K);
    std::vector<float> scales(N * G);
    std::vector<std::uint8_t> zeros(N * G);
    std::vector<float> expected(N * K);

    for (std::uint64_t n = 0; n < N; ++n) {
      for (std::uint64_t g = 0; g < G; ++g) {
        scales[n * G + g] = 0.5f + static_cast<float>(n * 2 + g) * 0.1f;
        zeros[n * G + g] = static_cast<std::uint8_t>((n * 2 + g) % 16);
      }
      for (std::uint64_t k = 0; k < K; ++k) {
        codes[n * K + k] = static_cast<std::uint8_t>((n * 5 + k * 11) % 16);
        const auto g = k / group;
        expected[n * K + k] =
            scales[n * G + g] * static_cast<float>(static_cast<int>(codes[n * K + k]) -
                                                   static_cast<int>(zeros[n * G + g]));
      }
    }

    // Pack into GPTQ layout
    // qweight: [K / 8, N] uint32
    std::vector<std::uint32_t> gptq_qweight((K / P) * N, 0);
    for (std::uint64_t w_idx = 0; w_idx < K / P; ++w_idx) {
      for (std::uint64_t n = 0; n < N; ++n) {
        std::uint32_t word = 0;
        for (std::uint8_t p = 0; p < P; ++p) {
          const auto k = w_idx * P + p;
          word |= (static_cast<std::uint32_t>(codes[n * K + k] & 0xFU)) << (4U * p);
        }
        gptq_qweight[w_idx * N + n] = word;
      }
    }

    // qzeros: [G, N / 8] uint32
    std::vector<std::uint32_t> gptq_qzeros(G * (N / P), 0);
    for (std::uint64_t g = 0; g < G; ++g) {
      for (std::uint64_t c = 0; c < N / P; ++c) {
        std::uint32_t word = 0;
        for (std::uint8_t p = 0; p < P; ++p) {
          const auto n = c * P + p;
          const auto raw_z = zeros[n * G + g] & 0xFU;
          const auto stored_z = v1 ? (raw_z + 15U) & 0xFU : raw_z;
          word |= stored_z << (4U * p);
        }
        gptq_qzeros[g * (N / P) + c] = word;
      }
    }

    // scales: [G, N] float
    std::vector<float> gptq_scales(G * N);
    for (std::uint64_t g = 0; g < G; ++g) {
      for (std::uint64_t n = 0; n < N; ++n) {
        gptq_scales[g * N + n] = scales[n * G + g];
      }
    }

    auto w_plan = PartRoutePlan::AffineUnpack(AffinePackInfo{
        .kind = AffinePackKind::kGptqCodes, .k = K, .n = N, .group = group, .bits = 4});
    ASSERT_TRUE(w_plan);
    auto z_plan = PartRoutePlan::AffineUnpack(AffinePackInfo{.kind = AffinePackKind::kGptqZeros,
                                                             .k = K,
                                                             .n = N,
                                                             .group = group,
                                                             .bits = 4,
                                                             .gptq_v1_offset = v1});
    ASSERT_TRUE(z_plan);
    auto s_plan =
        PartRoutePlan::AffineUnpack(AffinePackInfo{.kind = AffinePackKind::kTransposeScales,
                                                   .k = K,
                                                   .n = N,
                                                   .group = group,
                                                   .bits = 4,
                                                   .scale_bytes = 4});
    ASSERT_TRUE(s_plan);

    auto unpacked_codes =
        RunUnpack(*w_plan, std::as_bytes(std::span<const std::uint32_t>(gptq_qweight)));
    auto unpacked_zeros =
        RunUnpack(*z_plan, std::as_bytes(std::span<const std::uint32_t>(gptq_qzeros)));
    auto unpacked_scales = RunUnpack(*s_plan, std::as_bytes(std::span<const float>(gptq_scales)));

    format::TensorFormat f{
        .encoding = Encoding::kAffine,
        .params =
            {
                .bits = 4,
                .group = group,
                .scale = format::AffineScale::kF32,
                .zero_point = true,
            },
        .layout = Layout::kSplit,
        .shape = {.ne = {K, N, 1, 1}, .rank = 2},
    };
    std::array<kernels::reference::PartView, 3> views{
        kernels::reference::PartView{PartRole::kCodes, unpacked_codes},
        kernels::reference::PartView{PartRole::kBlockScales, unpacked_scales},
        kernels::reference::PartView{PartRole::kZeros, unpacked_zeros},
    };
    std::vector<float> decoded(N * K);
    auto decode_ok = kernels::reference::DecodeRows(f, views, 0, 0, N, decoded);
    ASSERT_TRUE(decode_ok);
    for (std::size_t i = 0; i < N * K; ++i) {
      EXPECT_FLOAT_EQ(decoded[i], expected[i]);
    }
  }

  // 3. GPTQ 8-bit: K = 64, N = 16, group = 32, bits = 8
  {
    constexpr std::uint64_t K = 64;
    constexpr std::uint64_t N = 16;
    constexpr std::uint32_t group = 32;
    constexpr std::uint64_t G = K / group;
    constexpr std::uint64_t P = 32 / 8;  // 4

    std::vector<std::uint8_t> codes(N * K);
    std::vector<float> scales(N * G);
    std::vector<std::uint8_t> zeros(N * G);
    std::vector<float> expected(N * K);

    for (std::uint64_t n = 0; n < N; ++n) {
      for (std::uint64_t g = 0; g < G; ++g) {
        scales[n * G + g] = 0.125f + static_cast<float>(n + g) * 0.05f;
        zeros[n * G + g] = static_cast<std::uint8_t>((n * 7 + g * 13) % 256);
      }
      for (std::uint64_t k = 0; k < K; ++k) {
        codes[n * K + k] = static_cast<std::uint8_t>((n * 13 + k * 17) % 256);
        const auto g = k / group;
        expected[n * K + k] =
            scales[n * G + g] * static_cast<float>(static_cast<int>(codes[n * K + k]) -
                                                   static_cast<int>(zeros[n * G + g]));
      }
    }

    std::vector<std::uint32_t> gptq_qweight((K / P) * N, 0);
    for (std::uint64_t w_idx = 0; w_idx < K / P; ++w_idx) {
      for (std::uint64_t n = 0; n < N; ++n) {
        std::uint32_t word = 0;
        for (std::uint8_t p = 0; p < P; ++p) {
          const auto k = w_idx * P + p;
          word |= (static_cast<std::uint32_t>(codes[n * K + k])) << (8U * p);
        }
        gptq_qweight[w_idx * N + n] = word;
      }
    }

    std::vector<std::uint32_t> gptq_qzeros(G * (N / P), 0);
    for (std::uint64_t g = 0; g < G; ++g) {
      for (std::uint64_t c = 0; c < N / P; ++c) {
        std::uint32_t word = 0;
        for (std::uint8_t p = 0; p < P; ++p) {
          const auto n = c * P + p;
          word |= (static_cast<std::uint32_t>(zeros[n * G + g])) << (8U * p);
        }
        gptq_qzeros[g * (N / P) + c] = word;
      }
    }

    std::vector<float> gptq_scales(G * N);
    for (std::uint64_t g = 0; g < G; ++g) {
      for (std::uint64_t n = 0; n < N; ++n) {
        gptq_scales[g * N + n] = scales[n * G + g];
      }
    }

    auto w_plan = PartRoutePlan::AffineUnpack(AffinePackInfo{
        .kind = AffinePackKind::kGptqCodes, .k = K, .n = N, .group = group, .bits = 8});
    ASSERT_TRUE(w_plan);
    auto z_plan = PartRoutePlan::AffineUnpack(AffinePackInfo{.kind = AffinePackKind::kGptqZeros,
                                                             .k = K,
                                                             .n = N,
                                                             .group = group,
                                                             .bits = 8,
                                                             .gptq_v1_offset = false});
    ASSERT_TRUE(z_plan);
    auto s_plan =
        PartRoutePlan::AffineUnpack(AffinePackInfo{.kind = AffinePackKind::kTransposeScales,
                                                   .k = K,
                                                   .n = N,
                                                   .group = group,
                                                   .bits = 8,
                                                   .scale_bytes = 4});
    ASSERT_TRUE(s_plan);

    auto unpacked_codes =
        RunUnpack(*w_plan, std::as_bytes(std::span<const std::uint32_t>(gptq_qweight)));
    auto unpacked_zeros =
        RunUnpack(*z_plan, std::as_bytes(std::span<const std::uint32_t>(gptq_qzeros)));
    auto unpacked_scales = RunUnpack(*s_plan, std::as_bytes(std::span<const float>(gptq_scales)));

    format::TensorFormat f{
        .encoding = Encoding::kAffine,
        .params =
            {
                .bits = 8,
                .group = group,
                .scale = format::AffineScale::kF32,
                .zero_point = true,
            },
        .layout = Layout::kSplit,
        .shape = {.ne = {K, N, 1, 1}, .rank = 2},
    };
    std::array<kernels::reference::PartView, 3> views{
        kernels::reference::PartView{PartRole::kCodes, unpacked_codes},
        kernels::reference::PartView{PartRole::kBlockScales, unpacked_scales},
        kernels::reference::PartView{PartRole::kZeros, unpacked_zeros},
    };
    std::vector<float> decoded(N * K);
    auto decode_ok = kernels::reference::DecodeRows(f, views, 0, 0, N, decoded);
    ASSERT_TRUE(decode_ok);
    for (std::size_t i = 0; i < N * K; ++i) {
      EXPECT_FLOAT_EQ(decoded[i], expected[i]);
    }
  }

  // 4. Row packed codes: K = 64, N = 16, group = 32, bits = 4
  {
    constexpr std::uint64_t K = 64;
    constexpr std::uint64_t N = 16;
    constexpr std::uint32_t group = 32;
    constexpr std::uint64_t P = 32 / 4;  // 8

    std::vector<std::uint32_t> row_packed(N * (K / P));
    for (std::size_t i = 0; i < row_packed.size(); ++i) {
      row_packed[i] = static_cast<std::uint32_t>(0x12345678U + i);
    }
    auto plan = PartRoutePlan::AffineUnpack(AffinePackInfo{
        .kind = AffinePackKind::kRowPackedCodes, .k = K, .n = N, .group = group, .bits = 4});
    ASSERT_TRUE(plan);
    auto unpacked = RunUnpack(*plan, std::as_bytes(std::span<const std::uint32_t>(row_packed)));
    EXPECT_EQ(unpacked.size(), N * (K / 2));
    EXPECT_TRUE(std::memcmp(unpacked.data(), row_packed.data(), unpacked.size()) == 0);

    // 5. Reciprocal scalar fold route (for compressed-tensors nvfp4 weight_global_scale)
    auto recip_plan = PartRoutePlan::Fold(ScalarFold::kReciprocal, 1, Encoding::kF32);
    ASSERT_TRUE(recip_plan);
    const float global_scale = 4.0f;
    auto recip_out =
        RunUnpack(*recip_plan, std::as_bytes(std::span<const float>(&global_scale, 1)));
    ASSERT_EQ(recip_out.size(), 4U);
    float inverted = 0.0f;
    std::memcpy(&inverted, recip_out.data(), sizeof(float));
    EXPECT_FLOAT_EQ(inverted, 0.25f);
  }
}
// A stacked input-major plane transpose and a broadcast scalar refuse hostile
// geometry, and a whole-plane transpose with more than one band of columns
// puts input column c0 + i of input row j at output row c0 + i, byte j.
TEST(ImportRouteTest, TransposePlanesAndBroadcastRefuseHostileGeometryAndTransposeBands) {
  const auto make = [](AffinePackInfo i) {
    i.kind = AffinePackKind::kTransposePlanes;
    i.scale_bytes = 1;
    return PartRoutePlan::AffineUnpack(i);
  };
  EXPECT_FALSE(make({.k = 0, .n = 8, .planes = 1, .cols_taken = 8}));
  EXPECT_FALSE(make({.k = 4, .n = 0, .planes = 1, .cols_taken = 8}));
  EXPECT_FALSE(make({.k = 4, .n = 8, .planes = 0, .cols_taken = 8}));
  EXPECT_FALSE(make({.k = 4, .n = 8, .planes = 1, .cols_taken = 0}));
  EXPECT_FALSE(make({.k = 4, .n = 8, .planes = 1, .col_begin = 9, .cols_taken = 1}));
  EXPECT_FALSE(make({.k = 4, .n = 8, .planes = 1, .col_begin = 4, .cols_taken = 5}));
  // A plane over the cursor's bound; a plane stack whose input bytes overflow.
  EXPECT_FALSE(make({.k = std::uint64_t{1} << 20, .n = 1U << 10, .planes = 1, .cols_taken = 8}));
  EXPECT_FALSE(make(
      {.k = std::uint64_t{1} << 20, .n = 64, .planes = std::uint64_t{1} << 50, .cols_taken = 8}));
  // Scale atoms need whole 128-row atoms and k a multiple of 4.
  EXPECT_FALSE(make({.k = 4, .n = 192, .planes = 1, .cols_taken = 192, .scale_atoms = true}));
  EXPECT_FALSE(make({.k = 6, .n = 128, .planes = 1, .cols_taken = 128, .scale_atoms = true}));
  EXPECT_FALSE(
      PartRoutePlan::AffineUnpack({.kind = AffinePackKind::kBroadcastScalar, .planes = 0}));
  EXPECT_FALSE(PartRoutePlan::AffineUnpack(
      {.kind = AffinePackKind::kBroadcastScalar, .planes = (std::uint64_t{1} << 16) + 1}));

  const auto run = [](const PartRoutePlan& plan, std::span<const std::byte> input) {
    std::vector<std::byte> output(static_cast<std::size_t>(plan.output_bytes()));
    auto cursor = plan.Start({});
    EXPECT_TRUE(cursor);
    const PartSink sink = [&](std::uint64_t at,
                              std::span<const std::byte> part) -> std::expected<void, Error> {
      std::memcpy(output.data() + at, part.data(), part.size());
      return {};
    };
    EXPECT_TRUE(cursor->Consume(0, input, sink));
    EXPECT_TRUE(cursor->Finish());
    return output;
  };
  // Row-major bands: a wide k (8192) makes a 1 MiB band hold fewer than the
  // 260 taken columns, so the output arrives in several bands.
  {
    constexpr std::uint64_t k = 8192, n = 300, begin = 20, taken = 260, planes = 2;
    auto plan = make({.k = k, .n = n, .planes = planes, .col_begin = begin, .cols_taken = taken});
    ASSERT_TRUE(plan);
    std::vector<std::byte> in(planes * k * n);
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<std::byte>((i * 37 + 11) % 256);
    const auto out = run(*plan, in);
    ASSERT_EQ(out.size(), planes * taken * k);
    for (std::uint64_t p = 0; p < planes; ++p)
      for (std::uint64_t r = 0; r < taken; ++r)
        for (std::uint64_t j = 0; j < k; ++j)
          ASSERT_EQ(out[((p * taken) + r) * k + j], in[(p * k + j) * n + begin + r])
              << p << " " << r << " " << j;
  }
  // Scale atoms: two 128-row atoms bands of the columns [128, 384) of 512.
  {
    constexpr std::uint64_t k = 8, n = 512, begin = 128, taken = 256, planes = 2;
    auto plan = make({.k = k,
                      .n = n,
                      .planes = planes,
                      .col_begin = begin,
                      .cols_taken = taken,
                      .scale_atoms = true});
    ASSERT_TRUE(plan);
    std::vector<std::byte> in(planes * k * n);
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<std::byte>((i * 53 + 7) % 256);
    const auto out = run(*plan, in);
    ASSERT_EQ(out.size(), planes * taken * k);
    for (std::uint64_t p = 0; p < planes; ++p)
      for (std::uint64_t r = 0; r < taken; ++r)
        for (std::uint64_t j = 0; j < k; ++j) {
          const std::uint64_t band = r / format::kScaleAtomRows;
          const std::uint64_t at = ((p * taken) + band * format::kScaleAtomRows) * k +
                                   format::ScaleAtomOffset(r % format::kScaleAtomRows, j, k);
          ASSERT_EQ(out[at], in[(p * k + j) * n + begin + r]) << p << " " << r << " " << j;
        }
  }
}
// A fused gate-and-up stack (w13: plane p's row 2i its gate row i, 2i + 1
// its up row i) relaid out plane by plane as k gate rows then k up rows:
// every byte moved once, for any chunking; hostile geometry is refused.
TEST(ImportRouteTest, DeinterleavePlanesSplitsEachPlanesRowPairs) {
  const auto make = [](std::uint64_t k, std::uint64_t n, std::uint64_t planes,
                       std::uint64_t scale_bytes = 1) {
    return PartRoutePlan::AffineUnpack({.kind = AffinePackKind::kDeinterleavePlanes,
                                        .k = k,
                                        .n = n,
                                        .scale_bytes = static_cast<std::uint8_t>(scale_bytes),
                                        .planes = planes});
  };
  for (const auto& [k, n, planes, scale_bytes] : std::vector<std::array<std::uint64_t, 4>>{
           {1, 1, 1, 1}, {3, 5, 2, 1}, {4, 7, 3, 2}, {64, 1200, 2, 1}}) {
    SCOPED_TRACE(std::format("{} {} {} {}", k, n, planes, scale_bytes));
    auto plan = make(k, n, planes, scale_bytes);
    ASSERT_TRUE(plan) << plan.error().ToString();
    const std::uint64_t row = n * scale_bytes;
    EXPECT_EQ(plan->input_bytes(), planes * 2 * k * row);
    EXPECT_EQ(plan->output_bytes(), plan->input_bytes());
    EXPECT_EQ(plan->workspace_bytes(), 0U);
    std::vector<std::byte> in(static_cast<std::size_t>(plan->input_bytes()));
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<std::byte>((i * 37 + 11) % 251);
    std::vector<std::byte> want(in.size());
    for (std::uint64_t p = 0; p < planes; ++p)
      for (std::uint64_t r = 0; r < 2 * k; ++r) {
        const std::uint64_t dst = p * 2 * k + (r % 2) * k + r / 2;
        std::memcpy(want.data() + dst * row, in.data() + (p * 2 * k + r) * row, row);
      }
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{3}, std::size_t{17}, in.size()})
      Check(*plan, in, want, chunk);
  }
  EXPECT_FALSE(make(0, 8, 1));
  EXPECT_FALSE(make(4, 0, 1));
  EXPECT_FALSE(make(4, 8, 0));
  EXPECT_FALSE(make(4, 8, 1, 0));
  EXPECT_FALSE(make(std::uint64_t{1} << 30, std::uint64_t{1} << 20, std::uint64_t{1} << 20));
  EXPECT_FALSE(make(1, std::numeric_limits<std::uint64_t>::max() / 2 + 1, 1, 2));
}
// Block scales de-interleaved into a table relaid into scale atoms (INK-4b:
// Inkling's NVFP4 gate/up w13): each plane's de-interleaved rows land in
// 128-row atoms (format::ScaleAtomOffset), at the plane's rows, for any
// chunking; planes of other than whole atoms are refused. Pins the bug the
// INK-4b diagnosis found (docs/experiments/m35-ink4/README.md): the scales
// were written in row order under a scale_atoms layout.
TEST(ImportRouteTest, DeinterleavePlanesWritesBlockScalesInScaleAtoms) {
  const auto make = [](std::uint64_t k, std::uint64_t n, std::uint64_t planes,
                       std::uint8_t scale_bytes = 1) {
    return PartRoutePlan::AffineUnpack({.kind = AffinePackKind::kDeinterleavePlanes,
                                        .k = k,
                                        .n = n,
                                        .scale_bytes = scale_bytes,
                                        .planes = planes,
                                        .scale_atoms = true});
  };
  for (const auto& [k, n, planes] :
       std::vector<std::array<std::uint64_t, 3>>{{128, 4, 1}, {256, 8, 2}, {384, 12, 2}}) {
    SCOPED_TRACE(std::format("{} {} {}", k, n, planes));
    auto plan = make(k, n, planes);
    ASSERT_TRUE(plan) << plan.error().ToString();
    EXPECT_EQ(plan->input_bytes(), planes * 2 * k * n);
    EXPECT_EQ(plan->output_bytes(), plan->input_bytes());
    std::vector<std::byte> in(static_cast<std::size_t>(plan->input_bytes()));
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<std::byte>((i * 53 + 7) % 251);
    // The de-interleaved rows, then each row's scales at their atom offsets
    // (a 128-row band's atoms are contiguous from the band's first row).
    std::vector<std::byte> rows(in.size()), want(in.size());
    for (std::uint64_t p = 0; p < planes; ++p)
      for (std::uint64_t r = 0; r < 2 * k; ++r) {
        const std::uint64_t dst = p * 2 * k + (r % 2) * k + r / 2;
        std::memcpy(rows.data() + dst * n, in.data() + (p * 2 * k + r) * n, n);
      }
    for (std::uint64_t r = 0; r < planes * 2 * k; ++r)
      for (std::uint64_t b = 0; b < n; ++b) {
        const std::uint64_t band = r / format::kScaleAtomRows;
        want[band * format::kScaleAtomRows * n +
             format::ScaleAtomOffset(r % format::kScaleAtomRows, b, n)] = rows[r * n + b];
      }
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{5}, std::size_t{700}, in.size()})
      Check(*plan, in, want, chunk);
  }
  EXPECT_FALSE(make(64, 4, 1));   // a plane of half an atom
  EXPECT_FALSE(make(128, 6, 1));  // scales not whole atom columns
  EXPECT_FALSE(make(128, 4, 1, 2));
}

// A merged kv_b (heads x [nope K rows, v V rows] of lora elements) split into
// k_b (each head's K block transposed, lora x nope) and v_b (each head's V
// rows): the elements only move, for 2- and 4-byte elements and any chunking.
TEST(ImportRouteTest, KvbSplitTransposesKAndSlicesV) {
  constexpr std::uint64_t kHeads = 3, kNope = 4, kV = 5, kLora = 6;
  for (const std::uint64_t element : {2U, 4U}) {
    std::vector<std::byte> source(kHeads * (kNope + kV) * kLora * element);
    for (std::size_t i = 0; i < source.size(); ++i) source[i] = static_cast<std::byte>(i * 7 + 3);
    const auto at = [&](std::uint64_t row, std::uint64_t l) {
      return std::span(source).subspan((row * kLora + l) * element, element);
    };
    std::vector<std::byte> k_expected(kHeads * kNope * kLora * element),
        v_expected(kHeads * kV * kLora * element);
    for (std::uint64_t h = 0; h < kHeads; ++h)
      for (std::uint64_t l = 0; l < kLora; ++l) {
        for (std::uint64_t n = 0; n < kNope; ++n)
          std::ranges::copy(at(h * (kNope + kV) + n, l),
                            k_expected.begin() + static_cast<std::ptrdiff_t>(
                                                     (((h * kLora + l) * kNope) + n) * element));
        for (std::uint64_t v = 0; v < kV; ++v)
          std::ranges::copy(at(h * (kNope + kV) + kNope + v, l),
                            v_expected.begin() + static_cast<std::ptrdiff_t>(
                                                     (((h * kV + v) * kLora) + l) * element));
      }
    for (const bool values : {false, true}) {
      auto plan = PartRoutePlan::KvbSplit({.heads = kHeads,
                                           .nope = kNope,
                                           .v = kV,
                                           .lora = kLora,
                                           .element_bytes = element,
                                           .values = values});
      ASSERT_TRUE(plan);
      EXPECT_EQ(plan->input_bytes(), source.size());
      EXPECT_EQ(plan->output_bytes(), (values ? v_expected : k_expected).size());
      EXPECT_TRUE(plan->kvb_split());
      std::vector<std::byte> workspace(static_cast<std::size_t>(plan->workspace_bytes()));
      EXPECT_EQ(plan->workspace_bytes(), values ? 0U : 2 * kNope * kLora * element);
      for (const std::size_t chunk : {1U, 5U, 12U, 4096U})
        Check(*plan, source, values ? v_expected : k_expected, chunk, workspace);
      if (!values) EXPECT_FALSE(plan->Start(std::span(workspace).first(workspace.size() - 1)));
    }
  }
  EXPECT_FALSE(
      PartRoutePlan::KvbSplit({.heads = 0, .nope = 4, .v = 5, .lora = 6, .element_bytes = 2}));
  EXPECT_FALSE(
      PartRoutePlan::KvbSplit({.heads = 1, .nope = 4, .v = 5, .lora = 6, .element_bytes = 1}));
}

TEST(ImportRouteTest, TrimsZeroTailAndRefusesNonZeroTail) {
  constexpr std::size_t kLogical = 2880 * 2;
  constexpr std::size_t kPadded = 2944 * 2;
  std::vector<std::byte> source(kPadded, std::byte{0});
  for (std::size_t i = 0; i < kLogical; ++i)
    source[i] = static_cast<std::byte>((i * 37 + 11) % 251);
  auto plan = PartRoutePlan::TrimZeroTail(kPadded, kLogical);
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->input_bytes(), kPadded);
  EXPECT_EQ(plan->output_bytes(), kLogical);
  EXPECT_EQ(plan->workspace_bytes(), 0U);
  const auto expected = std::span<const std::byte>(source).first(kLogical);
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{7}, std::size_t{137}, kLogical - 1,
                                  kLogical, kLogical + 1, std::size_t{8192}})
    Check(*plan, source, expected, chunk);

  // Any non-zero byte in the dropped padding tail is refused with Rule::kQuantization.
  for (const std::size_t bad_at : {kLogical, kLogical + 33, kPadded - 1}) {
    auto bad = source;
    bad[bad_at] = std::byte{1};
    auto run = plan->Start();
    ASSERT_TRUE(run);
    std::vector<std::byte> out(kLogical);
    const PartSink sink = [&](std::uint64_t at,
                              std::span<const std::byte> bytes) -> std::expected<void, Error> {
      std::ranges::copy(bytes, out.begin() + static_cast<std::ptrdiff_t>(at));
      return {};
    };
    auto res = run->Consume(0, bad, sink);
    ASSERT_FALSE(res);
    EXPECT_EQ(res.error().rule, Rule::kQuantization);
  }
  EXPECT_FALSE(PartRoutePlan::TrimZeroTail(kPadded, 0));
  EXPECT_FALSE(PartRoutePlan::TrimZeroTail(kPadded, kPadded));
  EXPECT_FALSE(PartRoutePlan::TrimZeroTail(kLogical, kPadded));
}

namespace {
float DecodeF16Le(const std::byte* p) {
  const auto bits = static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
      static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1]) << 8U));
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
  const std::uint32_t exp = (bits >> 10U) & 0x1FU;
  const std::uint32_t frac = bits & 0x03FFU;
  if (exp == 0) {
    if (frac == 0) return std::bit_cast<float>(sign);
    const unsigned shift = static_cast<unsigned>(std::countl_zero(frac) - 21);
    return std::bit_cast<float>(sign | (((127U - 14U) - shift) << 23U) |
                                (((frac << shift) & 0x03FFU) << 13U));
  }
  if (exp == 31U) return std::bit_cast<float>(sign | 0x7F800000U | (frac << 13U));
  return std::bit_cast<float>(sign | ((exp + (127U - 15U)) << 23U) | (frac << 13U));
}

std::vector<std::byte> EncodeBf16(std::span<const float> vals) {
  std::vector<std::byte> out(vals.size() * 2);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const std::uint16_t bf16 =
        static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(vals[i]) >> 16U);
    out[(i * 2) + 0] = static_cast<std::byte>(bf16 & 0xFFU);
    out[(i * 2) + 1] = static_cast<std::byte>((bf16 >> 8U) & 0xFFU);
  }
  return out;
}

std::vector<float> DequantizeQ4_0(std::span<const std::byte> bytes, std::size_t n) {
  std::vector<float> out(n);
  const std::size_t nb = n / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::byte* blk = bytes.data() + (b * 18);
    const float d = DecodeF16Le(blk);
    for (std::size_t j = 0; j < 16; ++j) {
      const auto q = std::to_integer<std::uint8_t>(blk[2 + j]);
      const int x0 = static_cast<int>(q & 0x0FU) - 8;
      const int x1 = static_cast<int>(q >> 4U) - 8;
      out[(b * 32) + j] = static_cast<float>(x0) * d;
      out[(b * 32) + j + 16] = static_cast<float>(x1) * d;
    }
  }
  return out;
}

std::vector<float> DequantizeQ4K(std::span<const std::byte> bytes, std::size_t n) {
  std::vector<float> out(n);
  const std::size_t nb = n / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::byte* blk = bytes.data() + (b * 144);
    const float d = DecodeF16Le(blk);
    const float dmin = DecodeF16Le(blk + 2);
    std::array<std::uint8_t, 12> sc{};
    for (std::size_t k = 0; k < 12; ++k) sc[k] = std::to_integer<std::uint8_t>(blk[4 + k]);
    const std::byte* qs = blk + 16;
    const auto get_sc_m = [&](std::size_t j) -> std::pair<std::uint8_t, std::uint8_t> {
      if (j < 4)
        return {static_cast<std::uint8_t>(sc[j] & 63U), static_cast<std::uint8_t>(sc[j + 4] & 63U)};
      return {static_cast<std::uint8_t>((sc[j + 4] & 0x0FU) |
                                        ((static_cast<unsigned>(sc[j - 4]) >> 6U) << 4U)),
              static_cast<std::uint8_t>((static_cast<unsigned>(sc[j + 4]) >> 4U) |
                                        ((static_cast<unsigned>(sc[j]) >> 6U) << 4U))};
    };
    std::size_t is = 0;
    for (std::size_t j = 0; j < 256; j += 64) {
      const auto [sc1, m1] = get_sc_m(is++);
      const auto [sc2, m2] = get_sc_m(is++);
      const float d1 = d * static_cast<float>(sc1);
      const float min1 = dmin * static_cast<float>(m1);
      const float d2 = d * static_cast<float>(sc2);
      const float min2 = dmin * static_cast<float>(m2);
      for (std::size_t l = 0; l < 32; ++l) {
        const auto q = std::to_integer<std::uint8_t>(qs[(j / 2) + l]);
        out[(b * 256) + j + l] = (d1 * static_cast<float>(q & 0x0FU)) - min1;
        out[(b * 256) + j + 32 + l] = (d2 * static_cast<float>(q >> 4U)) - min2;
      }
    }
  }
  return out;
}
}  // namespace

TEST(ImportRouteTest, QuantizeQ4_0AndQ4KStreamAcrossChunksAndMatchGgmlLayout) {
  constexpr std::uint64_t kRows = 2;
  constexpr std::uint64_t kCols = 512;
  std::vector<float> src_f32(kRows * kCols);
  for (std::size_t i = 0; i < src_f32.size(); ++i) {
    // Deterministic smooth + mixed-sign weights in [-2, 2].
    src_f32[i] = std::sin(static_cast<float>(i) * 0.137F) * 1.5F +
                 std::cos(static_cast<float>(i) * 0.043F) * 0.5F;
  }
  const std::vector<std::byte> src_bf16 = EncodeBf16(src_f32);

  for (const format::Encoding target :
       {format::Encoding::kQ4_0, format::Encoding::kQ4_1, format::Encoding::kQ4_K}) {
    auto plan = PartRoutePlan::Quantize(format::Encoding::kBF16, target, kRows, kCols);
    ASSERT_TRUE(plan) << plan.error().ToString();
    const auto& info = format::Info(target);
    EXPECT_EQ(plan->input_bytes(), src_bf16.size());
    EXPECT_EQ(plan->output_bytes(), (kRows * kCols / info.block_elements) * info.block_bytes);
    std::vector<std::byte> ws(static_cast<std::size_t>(plan->workspace_bytes()));
    EXPECT_FALSE(plan->Start(std::span(ws).first(ws.size() - 1)));

    // Run whole-buffer reference and verify arbitrary chunk sizes match byte-for-byte.
    std::vector<std::byte> whole(static_cast<std::size_t>(plan->output_bytes()));
    {
      auto run = plan->Start(ws);
      ASSERT_TRUE(run);
      const PartSink sink = [&](std::uint64_t at,
                                std::span<const std::byte> bytes) -> std::expected<void, Error> {
        std::ranges::copy(bytes, whole.begin() + static_cast<std::ptrdiff_t>(at));
        return {};
      };
      ASSERT_TRUE(run->Consume(0, src_bf16, sink));
      ASSERT_TRUE(run->Finish());
    }
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{17}, std::size_t{63},
                                    std::size_t{511}, std::size_t{1025}, std::size_t{8192}}) {
      Check(*plan, src_bf16, whole, chunk, ws);
    }
    std::vector<float> deq;
    if (target == format::Encoding::kQ4_K) {
      deq = DequantizeQ4K(whole, src_f32.size());
    } else if (target == format::Encoding::kQ4_1) {
      const format::TensorFormat q41_fmt{.encoding = format::Encoding::kQ4_1,
                                         .layout = format::Layout::kGgmlBlocks,
                                         .shape = {.ne = {kCols, kRows, 1, 1}, .rank = 2}};
      const std::array<kernels::reference::PartView, 1> parts{
          {{.role = PartRole::kData, .bytes = whole}}};
      auto decoded = kernels::reference::DecodeLinearToF32(q41_fmt, parts);
      ASSERT_TRUE(decoded);
      deq = std::move(*decoded);
    } else {
      deq = DequantizeQ4_0(whole, src_f32.size());
    }
    double sq_err = 0.0;
    double max_err = 0.0;
    for (std::size_t i = 0; i < src_f32.size(); ++i) {
      const double e = std::fabs(static_cast<double>(deq[i]) - static_cast<double>(src_f32[i]));
      sq_err += e * e;
      max_err = std::max(max_err, e);
    }
    const double rmse = std::sqrt(sq_err / static_cast<double>(src_f32.size()));
    EXPECT_LT(rmse, target == format::Encoding::kQ4_K ? 0.12 : 0.18);
    EXPECT_LT(max_err, target == format::Encoding::kQ4_K ? 0.35 : 0.55);
  }

  // Non-multiple cols and non-finite inputs are refused with Rule::kQuantization.
  EXPECT_FALSE(PartRoutePlan::Quantize(format::Encoding::kBF16, format::Encoding::kQ4_K, 2, 128));
  EXPECT_FALSE(PartRoutePlan::Quantize(format::Encoding::kBF16, format::Encoding::kQ4_0, 2, 48));
  EXPECT_FALSE(PartRoutePlan::Quantize(format::Encoding::kBF16, format::Encoding::kQ4_1, 2, 48));
  EXPECT_FALSE(PartRoutePlan::Quantize(format::Encoding::kQ8_0, format::Encoding::kQ4_K, 2, 256));

  auto nan_plan = PartRoutePlan::Quantize(format::Encoding::kBF16, format::Encoding::kQ4_0, 1, 32);
  ASSERT_TRUE(nan_plan);
  std::vector<float> nan_vals(32, 0.5F);
  nan_vals[7] = std::numeric_limits<float>::quiet_NaN();
  const auto nan_bytes = EncodeBf16(nan_vals);
  std::vector<std::byte> ws(static_cast<std::size_t>(nan_plan->workspace_bytes()));
  auto run = nan_plan->Start(ws);
  ASSERT_TRUE(run);
  const PartSink sink = [](std::uint64_t,
                           std::span<const std::byte>) -> std::expected<void, Error> { return {}; };
  auto res = run->Consume(0, nan_bytes, sink);
  ASSERT_FALSE(res);
  EXPECT_EQ(res.error().rule, Rule::kQuantization);
}

TEST(ImportRouteTest, QuantizeQ4_1MatchesGgmlDequantAcrossPositiveNegativeMixedAndConstantBlocks) {
  // 5 blocks x 32 weights = 160 F32 weights:
  //   block 0: strictly positive [1.0, 2.55] (verifies unconstrained m > 0)
  //   block 1: strictly negative [-2.55, -1.0]
  //   block 2: mixed-sign [-2.0, 2.0]
  //   block 3: constant non-zero (3.25) -> d == 0, all zero nibbles
  //   block 4: constant zero (0.0) -> d == 0, m == 0, all zero nibbles
  constexpr std::uint64_t kRows = 5;
  constexpr std::uint64_t kCols = 32;
  std::vector<float> src_f32(kRows * kCols, 0.0F);
  for (std::size_t j = 0; j < 32; ++j) {
    src_f32[j] = 1.0F + (static_cast<float>(j) * 0.05F);
    src_f32[32 + j] = -2.55F + (static_cast<float>(j) * 0.05F);
    src_f32[64 + j] = (std::sin(static_cast<float>(j) * 0.31F) * 1.8F) - 0.15F;
    src_f32[96 + j] = 3.25F;
    src_f32[128 + j] = 0.0F;
  }
  std::vector<std::byte> src_bytes(src_f32.size() * sizeof(float));
  std::memcpy(src_bytes.data(), src_f32.data(), src_bytes.size());

  auto plan =
      PartRoutePlan::Quantize(format::Encoding::kF32, format::Encoding::kQ4_1, kRows, kCols);
  ASSERT_TRUE(plan) << plan.error().ToString();
  EXPECT_EQ(plan->input_bytes(), src_bytes.size());
  EXPECT_EQ(plan->output_bytes(), kRows * 20U);

  std::vector<std::byte> ws(static_cast<std::size_t>(plan->workspace_bytes()));
  std::vector<std::byte> whole(static_cast<std::size_t>(plan->output_bytes()));
  {
    auto run = plan->Start(ws);
    ASSERT_TRUE(run);
    const PartSink sink = [&](std::uint64_t at,
                              std::span<const std::byte> bytes) -> std::expected<void, Error> {
      std::ranges::copy(bytes, whole.begin() + static_cast<std::ptrdiff_t>(at));
      return {};
    };
    ASSERT_TRUE(run->Consume(0, src_bytes, sink));
    ASSERT_TRUE(run->Finish());
  }
  for (const std::size_t chunk :
       {std::size_t{1}, std::size_t{7}, std::size_t{19}, std::size_t{63}, std::size_t{129}}) {
    Check(*plan, src_bytes, whole, chunk, ws);
  }

  // Positive-only block must store a positive min (no clamping to <= 0).
  EXPECT_GT(DecodeF16Le(whole.data() + 2), 0.5F);
  // Constant non-zero block must store d == 0, m == 3.25, and zero nibbles.
  const std::byte* const_blk = whole.data() + (std::size_t{3} * std::size_t{20});
  EXPECT_EQ(DecodeF16Le(const_blk), 0.0F);
  EXPECT_FLOAT_EQ(DecodeF16Le(const_blk + 2), 3.25F);
  for (std::size_t j = 0; j < 16; ++j) {
    EXPECT_EQ(const_blk[4 + j], std::byte{0});
  }

  // Decode with GGML's real dequantize_row_q4_1 via DecodeLinearToF32.
  const format::TensorFormat q41_fmt{.encoding = format::Encoding::kQ4_1,
                                     .layout = format::Layout::kGgmlBlocks,
                                     .shape = {.ne = {kCols, kRows, 1, 1}, .rank = 2}};
  const std::array<kernels::reference::PartView, 1> parts{
      {{.role = PartRole::kData, .bytes = whole}}};
  auto decoded = kernels::reference::DecodeLinearToF32(q41_fmt, parts);
  ASSERT_TRUE(decoded);
  ASSERT_EQ(decoded->size(), src_f32.size());

  // Positive-only and negative-only ranges have width 1.55 -> step ~0.103 -> max err <= 0.06.
  for (std::size_t j = 0; j < 64; ++j) {
    EXPECT_NEAR((*decoded)[j], src_f32[j], 0.065F);
  }
  // Mixed-sign block [-1.95, 1.65] -> step ~0.24 -> max err <= 0.16.
  for (std::size_t j = 64; j < 96; ++j) {
    EXPECT_NEAR((*decoded)[j], src_f32[j], 0.16F);
  }
  // Constant blocks reconstruct exactly.
  for (std::size_t j = 96; j < 128; ++j) EXPECT_FLOAT_EQ((*decoded)[j], 3.25F);
  for (std::size_t j = 128; j < 160; ++j) EXPECT_FLOAT_EQ((*decoded)[j], 0.0F);

  // Non-finite (NaN / Inf) inputs are refused with Rule::kQuantization.
  for (const float bad_val :
       {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    auto bad_plan = PartRoutePlan::Quantize(format::Encoding::kF32, format::Encoding::kQ4_1, 1, 32);
    ASSERT_TRUE(bad_plan);
    std::vector<float> bad_vals(32, 0.25F);
    bad_vals[19] = bad_val;
    std::vector<std::byte> bad_bytes(bad_vals.size() * sizeof(float));
    std::memcpy(bad_bytes.data(), bad_vals.data(), bad_bytes.size());
    std::vector<std::byte> bad_ws(static_cast<std::size_t>(bad_plan->workspace_bytes()));
    auto run = bad_plan->Start(bad_ws);
    ASSERT_TRUE(run);
    const PartSink sink =
        [](std::uint64_t, std::span<const std::byte>) -> std::expected<void, Error> { return {}; };
    auto res = run->Consume(0, bad_bytes, sink);
    ASSERT_FALSE(res);
    EXPECT_EQ(res.error().rule, Rule::kQuantization);
  }
}

}  // namespace
}  // namespace llmp::import
