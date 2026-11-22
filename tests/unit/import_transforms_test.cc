// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/route.h"
#include "import/transforms.h"

namespace llmp::import {
namespace {

using format::Encoding;
using format::Layout;
using format::PartRole;

std::array<std::byte, 2> Bf16(std::uint16_t bits) {
  return {static_cast<std::byte>(bits & 0xFFU), static_cast<std::byte>(bits >> 8U)};
}

std::uint32_t Bits(std::span<const std::byte> bytes) {
  std::uint32_t bits = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    bits |= std::to_integer<std::uint32_t>(bytes[i]) << (i * 8);
  }
  return bits;
}

TEST(ImportTransformsTest, HistoricalScalarValuesAndSpecials) {
  struct Sample {
    std::uint16_t source;
    std::uint32_t norm;
    std::uint32_t a;
  };
  // Pinned historical converter, Python 3.14.7 on spark-b, 2026-10-11.
  constexpr std::array samples = {
      Sample{0x0000, 0x3F800000, 0xBF800000}, Sample{0x8000, 0x3F800000, 0xBF800000},
      Sample{0x3F00, 0x3FC00000, 0xBFD3094C}, Sample{0xBF80, 0x00000000, 0xBEBC5AB2},
      Sample{0x3F80, 0x40000000, 0xC02DF854}, Sample{0x42B1, 0x42B30000, 0xFF4CDCC4},
      Sample{0x42B2, 0x42B40000, 0xFF800000}, Sample{0x4431, 0x44314000, 0xFF800000},
      Sample{0x7F80, 0x7F800000, 0xFF800000}, Sample{0xFF80, 0xFF800000, 0x80000000},
      Sample{0x7F81, 0x7FC10000, 0xFFC10000}, Sample{0xFF81, 0xFFC10000, 0x7FC10000},
      Sample{0x7FC1, 0x7FC10000, 0xFFC10000}, Sample{0xFFC1, 0xFFC10000, 0x7FC10000},
  };
  for (const Sample& s : samples) {
    std::array<std::byte, 4> out{};
    ASSERT_TRUE(FoldBf16(ScalarFold::kNormPlusOne, Bf16(s.source), out).has_value());
    EXPECT_EQ(Bits(out), s.norm) << s.source;
    ASSERT_TRUE(FoldBf16(ScalarFold::kANegExp, Bf16(s.source), out).has_value());
    EXPECT_EQ(Bits(out), s.a) << s.source;
  }
}

TEST(ImportTransformsTest, SoftplusMatchesPythonOnBf16Words) {
  // log(1 + exp(x)) as Python's math (binary64: max(x, 0) + log1p(exp(-|x|)),
  // infinities by their limits), rounded once to F32, on Python 3.14 on the
  // workstation, 2026-11-21: the attn.softplus_scale fold's reference
  // (Gemma 4's audio per_dim_scale; llama.cpp's converter computes the same
  // function in F32).
  struct Sample {
    std::uint16_t source;
    std::uint32_t softplus;
  };
  constexpr std::array samples = {
      Sample{0x0000, 0x3F317218}, Sample{0x8000, 0x3F317218}, Sample{0x3F80, 0x3FA818F5},
      Sample{0xBF80, 0x3EA063D6}, Sample{0xC14E, 0x362BE28D}, Sample{0x41A0, 0x41A00000},
      Sample{0x41F0, 0x41F00000}, Sample{0xC1F0, 0x29D2B706}, Sample{0x3F00, 0x3F795D1C},
      Sample{0xBF00, 0x3EF2BA38}, Sample{0x7F80, 0x7F800000}, Sample{0xFF80, 0x00000000},
      Sample{0x0001, 0x3F317218}, Sample{0x4200, 0x42000000}, Sample{0xC2C8, 0x0000001B},
      Sample{0x3C23, 0x3F32B8E8},
  };
  for (const Sample& s : samples) {
    std::array<std::byte, 4> out{};
    ASSERT_TRUE(FoldBf16(ScalarFold::kSoftplus, Bf16(s.source), out).has_value());
    EXPECT_EQ(Bits(out), s.softplus) << s.source;
  }
  // F32 and F16 sources reach the same values (-12.875 is exact in both).
  const std::array<std::byte, 4> f32{std::byte{0}, std::byte{0}, std::byte{0x4E}, std::byte{0xC1}};
  std::array<std::byte, 4> out{};
  ASSERT_TRUE(FoldScalar(ScalarFold::kSoftplus, Encoding::kF32, f32, out).has_value());
  EXPECT_EQ(Bits(out), 0x362BE28DU);
  const std::array<std::byte, 2> f16{std::byte{0x70}, std::byte{0xCA}};  // -12.875 as F16
  ASSERT_TRUE(FoldScalar(ScalarFold::kSoftplus, Encoding::kF16, f16, out).has_value());
  EXPECT_EQ(Bits(out), 0x362BE28DU);
}

TEST(ImportTransformsTest, EveryBf16WordMatchesHistoricalReference) {
  // Each independently generated historical table is 65,536 five-byte
  // records in BF16-word order: tag 0 + F32 little-endian bytes, or tag 1
  // + four zeros for Python OverflowError. These are the hashes of the
  // actual Python tables on the Spark's libm, not hashes computed by the
  // C++ implementation. Other libm implementations are not qualified by
  // this source alone; a mismatch requires investigation, not a new hash.
  // Converter modelopt_qwen38.py SHA-256:
  // 59457799c83abe75dd21fe76c310686a1d7b5fa6e2d94ee52122bb2efe2bffbb.
  constexpr std::array folds = {ScalarFold::kNormPlusOne, ScalarFold::kANegExp};
  constexpr std::array<std::string_view, 2> hashes = {
      "f487a87ca80e4753a5049b19c02ad5af3dfa395436dfe52b8f062f3996e45b28",
      "f0d4497f94e1cc6eaea0640f4a516fbefe6cd794bd612ca000f5d97b7ffc5822"};
  constexpr std::array<std::uint32_t, 2> refused = {0, 15182};
  for (std::size_t f = 0; f < folds.size(); ++f) {
    base::Sha256 hash;
    std::uint32_t failures = 0;
    std::uint32_t partial_writes = 0;
    for (std::uint32_t word = 0; word < 65536; ++word) {
      std::array<std::byte, 4> out;
      out.fill(std::byte{0x5A});
      const auto result = FoldBf16(folds[f], Bf16(static_cast<std::uint16_t>(word)), out);
      std::array<std::byte, 5> record{};
      if (result) {
        std::ranges::copy(out, record.begin() + 1);
      } else {
        ++failures;
        if (!std::ranges::all_of(out, [](std::byte b) { return b == std::byte{0x5A}; })) {
          ++partial_writes;
        }
        record[0] = std::byte{1};
      }
      hash.Update(record);
    }
    EXPECT_EQ(failures, refused[f]);
    EXPECT_EQ(partial_writes, 0U);
    EXPECT_EQ(base::ToHex(hash.Finish()), hashes[f]) << "fold " << f;
  }
}

TEST(ImportTransformsTest, NonzeroSubnormalsAndUnderflowKeepReferenceBits) {
  // Binary64 exp is normal for every nonzero F32 result here. Encoding
  // its F32 bits as integers avoids any hardware F32 flush-to-zero cast.
  // These fixed results straddle the normal/subnormal and zero boundaries.
  constexpr std::array<std::uint16_t, 10> words = {0xC2AE, 0xC2AF, 0xC2B0, 0xC2B1, 0xC2B2,
                                                   0xC2B4, 0xC2CE, 0xC2CF, 0xC2D0, 0xC2D1};
  constexpr std::array<std::uint32_t, 10> expected = {
      0x80B33687, 0x806CB2BC, 0x8041EDC4, 0x8027FCE2, 0x801840FC,
      0x8008EC28, 0x80000001, 0x80000001, 0x80000000, 0x80000000};
  for (std::size_t i = 0; i < words.size(); ++i) {
    std::array<std::byte, 4> out{};
    ASSERT_TRUE(FoldBf16(ScalarFold::kANegExp, Bf16(words[i]), out).has_value());
    EXPECT_EQ(Bits(out), expected[i]) << words[i];
  }
}

TEST(ImportTransformsTest, ScalarRefusalsDoNotWriteAnyDestinationByte) {
  std::array<std::byte, 8> out;
  out.fill(std::byte{0x35});
  const auto original = out;
  const std::array<std::byte, 4> later_overflow = {std::byte{0}, std::byte{0}, std::byte{0x32},
                                                   std::byte{0x44}};
  EXPECT_FALSE(FoldBf16(ScalarFold::kANegExp, later_overflow, out).has_value());
  EXPECT_EQ(out, original);
  EXPECT_FALSE(FoldBf16(static_cast<ScalarFold>(255), later_overflow, out).has_value());
  EXPECT_EQ(out, original);
  EXPECT_FALSE(
      FoldBf16(ScalarFold::kNormPlusOne, std::span(later_overflow).first(3), out).has_value());
  EXPECT_EQ(out, original);
  EXPECT_FALSE(
      FoldBf16(ScalarFold::kNormPlusOne, later_overflow, std::span(out).first(7)).has_value());
  EXPECT_EQ(out, original);
  EXPECT_FALSE(FoldBf16(ScalarFold::kNormPlusOne, std::span(out).first(4), out).has_value());
  EXPECT_EQ(out, original);
  const int old_rounding = std::fegetround();
  ASSERT_EQ(std::fesetround(FE_DOWNWARD), 0);
  const auto rounded = FoldBf16(ScalarFold::kNormPlusOne, later_overflow, out);
  const int restored = std::fesetround(old_rounding);
  ASSERT_EQ(restored, 0);
  EXPECT_FALSE(rounded.has_value());
  EXPECT_EQ(out, original);
  EXPECT_TRUE(FoldBf16(ScalarFold::kNormPlusOne, {}, {}).has_value());
}

TEST(ImportTransformsTest, ScalarChunksKeepTheirMeaningAndGuardBytes) {
  const std::array<std::byte, 8> input = {std::byte{0},    std::byte{0},   std::byte{0x80},
                                          std::byte{0xBF}, std::byte{0},   std::byte{0x3F},
                                          std::byte{0x80}, std::byte{0x3F}};
  for (const ScalarFold fold : {ScalarFold::kNormPlusOne, ScalarFold::kANegExp}) {
    std::array<std::byte, 16> together{};
    std::array<std::byte, 18> guarded;
    guarded.fill(std::byte{0x6B});
    ASSERT_TRUE(FoldBf16(fold, input, together).has_value());
    for (std::size_t i = 0; i < input.size(); i += 2) {
      ASSERT_TRUE(
          FoldBf16(fold, std::span(input).subspan(i, 2), std::span(guarded).subspan(1 + i * 2, 4))
              .has_value());
    }
    EXPECT_TRUE(std::ranges::equal(together, std::span(guarded).subspan(1, 16)));
    EXPECT_EQ(guarded.front(), std::byte{0x6B});
    EXPECT_EQ(guarded.back(), std::byte{0x6B});
  }
}

TEST(ImportTransformsTest, FoldScalarSupportsF16AndF32) {
  // F16: 1.0 is 0x3C00. NormPlusOne -> 2.0f.
  const std::array<std::byte, 2> f16_one = {std::byte{0x00}, std::byte{0x3C}};
  std::array<std::byte, 4> out_f32{};
  ASSERT_TRUE(FoldScalar(ScalarFold::kNormPlusOne, Encoding::kF16, f16_one, out_f32).has_value());
  float val = 0.0f;
  std::memcpy(&val, out_f32.data(), 4);
  EXPECT_EQ(val, 2.0f);

  // F16: 0.0 is 0x0000. ANegExp -> -1.0f.
  const std::array<std::byte, 2> f16_zero = {std::byte{0x00}, std::byte{0x00}};
  ASSERT_TRUE(FoldScalar(ScalarFold::kANegExp, Encoding::kF16, f16_zero, out_f32).has_value());
  std::memcpy(&val, out_f32.data(), 4);
  EXPECT_EQ(val, -1.0f);

  // F32: 1.0f is 0x3F800000. NormPlusOne -> 2.0f.
  float one_f32 = 1.0f;
  std::array<std::byte, 4> in_f32{};
  std::memcpy(in_f32.data(), &one_f32, 4);
  ASSERT_TRUE(FoldScalar(ScalarFold::kNormPlusOne, Encoding::kF32, in_f32, out_f32).has_value());
  std::memcpy(&val, out_f32.data(), 4);
  EXPECT_EQ(val, 2.0f);

  // F32: 0.0f. ANegExp -> -1.0f.
  float zero_f32 = 0.0f;
  std::memcpy(in_f32.data(), &zero_f32, 4);
  ASSERT_TRUE(FoldScalar(ScalarFold::kANegExp, Encoding::kF32, in_f32, out_f32).has_value());
  std::memcpy(&val, out_f32.data(), 4);
  EXPECT_EQ(val, -1.0f);
}

// ScalarFold::kDivide: each F32 element over the divisor, one correctly
// rounded F32 division (ModelOpt's amax / outer_scale_denominator), for
// every chunking; a divisor that is not finite and nonzero is refused.
TEST(ImportTransformsTest, DivideScalarFoldRoundsOnceAndRefusesBadDivisors) {
  const auto bits = [](float f) { return std::bit_cast<std::uint32_t>(f); };
  const std::array<float, 6> amax{2688.0F, 1.0F, 6.0F * 448.0F * 3.5F, -5376.0F, 1e-40F, 0.0F};
  std::array<std::byte, 24> in{};
  std::memcpy(in.data(), amax.data(), in.size());
  std::array<std::byte, 24> out{};
  ASSERT_TRUE(FoldScalar(ScalarFold::kDivide, Encoding::kF32, in, out, 2688.0F));
  std::array<float, 6> got{};
  std::memcpy(got.data(), out.data(), out.size());
  EXPECT_EQ(got[0], 1.0F);
  // 1 / 2688 correctly rounded (the nearest F32 to the exact quotient).
  EXPECT_EQ(bits(got[1]), bits(static_cast<float>(1.0 / 2688.0)));
  EXPECT_EQ(got[2], 3.5F);
  EXPECT_EQ(got[3], -2.0F);
  EXPECT_EQ(bits(got[4]), bits(static_cast<float>(double{1e-40F} / 2688.0)));  // subnormal
  EXPECT_EQ(got[5], 0.0F);
  // 1 / 3 rounds to 0x3EAAAAAB; a divisor of 1 is the identity.
  std::array<std::byte, 4> one{};
  const float f1 = 1.0F;
  std::memcpy(one.data(), &f1, 4);
  std::array<std::byte, 4> third{};
  ASSERT_TRUE(FoldScalar(ScalarFold::kDivide, Encoding::kF32, one, third, 3.0F));
  std::uint32_t b = 0;
  std::memcpy(&b, third.data(), 4);
  EXPECT_EQ(b, 0x3EAAAAABU);
  ASSERT_TRUE(FoldScalar(ScalarFold::kDivide, Encoding::kF32, one, third, 1.0F));
  std::memcpy(&b, third.data(), 4);
  EXPECT_EQ(b, bits(1.0F));
  // The route carries the divisor; chunked input folds the same.
  auto plan = PartRoutePlan::Fold(ScalarFold::kDivide, 6, Encoding::kF32, 2688.0F);
  ASSERT_TRUE(plan) << plan.error().ToString();
  std::array<std::byte, 24> routed{};
  std::vector<std::byte> workspace(static_cast<std::size_t>(plan->workspace_bytes()));
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{3}, std::size_t{24}}) {
    routed.fill(std::byte{0xEE});
    auto run = plan->Start(workspace);
    ASSERT_TRUE(run);
    const PartSink sink = [&](std::uint64_t at,
                              std::span<const std::byte> part) -> std::expected<void, Error> {
      std::memcpy(routed.data() + at, part.data(), part.size());
      return {};
    };
    for (std::size_t at = 0; at < in.size(); at += chunk)
      ASSERT_TRUE(
          run->Consume(at, std::span(in).subspan(at, std::min(chunk, in.size() - at)), sink));
    ASSERT_TRUE(run->Finish());
    EXPECT_EQ(routed, out) << chunk;
  }
  for (const float bad : {0.0F, -0.0F, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_FALSE(FoldScalar(ScalarFold::kDivide, Encoding::kF32, in, out, bad)) << bad;
    EXPECT_FALSE(PartRoutePlan::Fold(ScalarFold::kDivide, 6, Encoding::kF32, bad)) << bad;
  }
}

TEST(ImportTransformsTest, ReciprocalScalarFoldExactAndRefusals) {
  float val_f32 = 2.0f;
  std::array<std::byte, 4> in_f32{};
  std::array<std::byte, 4> out_f32{};
  std::memcpy(in_f32.data(), &val_f32, 4);
  ASSERT_TRUE(FoldScalar(ScalarFold::kReciprocal, Encoding::kF32, in_f32, out_f32).has_value());
  float res = 0.0f;
  std::memcpy(&res, out_f32.data(), 4);
  EXPECT_EQ(res, 0.5f);

  // F16: 4.0 is 0x4400. 1.0 / 4.0 = 0.25f.
  const std::array<std::byte, 2> f16_four = {std::byte{0x00}, std::byte{0x44}};
  ASSERT_TRUE(FoldScalar(ScalarFold::kReciprocal, Encoding::kF16, f16_four, out_f32).has_value());
  std::memcpy(&res, out_f32.data(), 4);
  EXPECT_EQ(res, 0.25f);

  // BF16: 0.125 is 0x3E00. 1.0 / 0.125 = 8.0f.
  const std::array<std::byte, 2> bf16_eighth = {std::byte{0x00}, std::byte{0x3E}};
  ASSERT_TRUE(
      FoldScalar(ScalarFold::kReciprocal, Encoding::kBF16, bf16_eighth, out_f32).has_value());
  std::memcpy(&res, out_f32.data(), 4);
  EXPECT_EQ(res, 8.0f);

  // Refusal: 0.0f
  val_f32 = 0.0f;
  std::memcpy(in_f32.data(), &val_f32, 4);
  EXPECT_FALSE(FoldScalar(ScalarFold::kReciprocal, Encoding::kF32, in_f32, out_f32).has_value());

  // Refusal: -0.0f
  val_f32 = -0.0f;
  std::memcpy(in_f32.data(), &val_f32, 4);
  EXPECT_FALSE(FoldScalar(ScalarFold::kReciprocal, Encoding::kF32, in_f32, out_f32).has_value());

  // Refusal: Infinity
  val_f32 = std::numeric_limits<float>::infinity();
  std::memcpy(in_f32.data(), &val_f32, 4);
  EXPECT_FALSE(FoldScalar(ScalarFold::kReciprocal, Encoding::kF32, in_f32, out_f32).has_value());

  // Refusal: NaN
  val_f32 = std::numeric_limits<float>::quiet_NaN();
  std::memcpy(in_f32.data(), &val_f32, 4);
  EXPECT_FALSE(FoldScalar(ScalarFold::kReciprocal, Encoding::kF32, in_f32, out_f32).has_value());

  // Refusal: Overflow (1e-40f -> 1e40 overflows F32)
  val_f32 = 1e-40f;
  std::memcpy(in_f32.data(), &val_f32, 4);
  EXPECT_FALSE(FoldScalar(ScalarFold::kReciprocal, Encoding::kF32, in_f32, out_f32).has_value());
}

format::TensorFormat Matrix(Encoding encoding, std::uint64_t columns, std::uint64_t rows) {
  return {.encoding = encoding,
          .layout = encoding == Encoding::kMxfp8 ? Layout::kSplit : Layout::kDense,
          .shape = {.ne = {columns, rows, 1, 1}, .rank = 2}};
}

// Tiny test-only byte coverage, independently constructing destination ->
// source indices. The production cursor keeps constant metadata, no bitmap.
void CheckPermutation(const HeadPermutationPlan& plan, HeadAxis axis, std::uint64_t keys,
                      std::uint64_t heads, std::uint64_t width, std::uint64_t first) {
  // Visit scales before codes to prove there is no global part-order dependency.
  for (std::size_t pi = plan.parts().size(); pi > 0; --pi) {
    const format::PartExtent part = plan.parts()[pi - 1];
    const auto row_bytes = format::RowBytes(plan.format(), part.role);
    ASSERT_TRUE(row_bytes.has_value());
    const auto n = static_cast<std::size_t>(part.bytes);
    ASSERT_LE(n, 131072U);
    std::vector<std::byte> source(n);
    for (std::size_t i = 0; i < n; ++i) {
      source[i] = static_cast<std::byte>((i * 7 + pi * 19) % 251);
    }
    const auto original_source = source;
    std::vector<std::byte> expected(n);
    for (std::uint64_t dst = 0; dst < part.bytes; ++dst) {
      std::uint64_t src = dst;
      if (axis == HeadAxis::kRows) {
        const auto row = dst / *row_bytes;
        if (row >= first && row < first + heads * width) {
          const auto out_head = (row - first) / width;
          const auto in_head = (out_head % keys) * (heads / keys) + out_head / keys;
          src = (first + in_head * width + (row - first) % width) * *row_bytes + dst % *row_bytes;
        }
      } else {
        const auto head_bytes = *row_bytes / heads;
        const auto column = dst % *row_bytes;
        const auto out_head = column / head_bytes;
        const auto in_head = (out_head % keys) * (heads / keys) + out_head / keys;
        src = (dst / *row_bytes) * *row_bytes + in_head * head_bytes + column % head_bytes;
      }
      expected[static_cast<std::size_t>(dst)] = source[static_cast<std::size_t>(src)];
    }
    for (const std::uint64_t maximum : {std::uint64_t{1}, std::uint64_t{13}, std::uint64_t{37},
                                        std::numeric_limits<std::uint64_t>::max()}) {
      auto cursor = plan.CursorFor(part.role);
      ASSERT_TRUE(cursor.has_value());
      EXPECT_FALSE(cursor->Next(0).has_value());
      std::vector<std::byte> guarded(n + 2, std::byte{0x6B});
      auto result = std::span(guarded).subspan(1, n);
      std::vector<bool> written(n, false);
      std::uint64_t consumed = 0;
      for (;;) {
        auto next = cursor->Next(maximum);
        ASSERT_TRUE(next.has_value());
        if (!*next) break;
        const CopyRun run = **next;
        ASSERT_EQ(run.part, part.role);
        ASSERT_EQ(run.source, consumed);
        ASSERT_GT(run.bytes, 0U);
        ASSERT_LE(run.bytes, maximum);
        ASSERT_LE(run.source, part.bytes);
        ASSERT_LE(run.bytes, part.bytes - run.source);
        ASSERT_LE(run.destination, part.bytes);
        ASSERT_LE(run.bytes, part.bytes - run.destination);
        for (std::uint64_t j = 0; j < run.bytes; ++j) {
          const auto dest = static_cast<std::size_t>(run.destination + j);
          ASSERT_FALSE(written[dest]);
          written[dest] = true;
          result[dest] = source[static_cast<std::size_t>(run.source + j)];
        }
        consumed += run.bytes;
      }
      EXPECT_EQ(consumed, part.bytes);
      EXPECT_TRUE(std::ranges::all_of(written, [](bool v) { return v; }));
      EXPECT_TRUE(std::ranges::equal(result, expected));
      EXPECT_EQ(guarded.front(), std::byte{0x6B});
      EXPECT_EQ(guarded.back(), std::byte{0x6B});
      EXPECT_EQ(source, original_source);
      auto end = cursor->Next(maximum);
      ASSERT_TRUE(end.has_value());
      EXPECT_FALSE(end->has_value());
    }
  }
}

TEST(ImportTransformsTest, HeadRowsAndColumnsMoveCompletePairedParts) {
  for (const auto encoding : {Encoding::kF32, Encoding::kMxfp8}) {
    const auto rows_format = Matrix(encoding, 64, 17);
    auto rows = HeadPermutationPlan::Make(rows_format, HeadAxis::kRows, 2, 6, 2, 3);
    ASSERT_TRUE(rows.has_value());
    EXPECT_EQ(rows->format(), rows_format);
    CheckPermutation(*rows, HeadAxis::kRows, 2, 6, 2, 3);
    const auto columns_format = Matrix(encoding, 192, 2);
    auto columns = HeadPermutationPlan::Make(columns_format, HeadAxis::kColumns, 2, 6, 32);
    ASSERT_TRUE(columns.has_value());
    EXPECT_EQ(columns->format(), columns_format);
    CheckPermutation(*columns, HeadAxis::kColumns, 2, 6, 32, 0);
  }
  auto vector = Matrix(Encoding::kF32, 6, 1);
  vector.shape.rank = 1;
  auto plan = HeadPermutationPlan::Make(vector, HeadAxis::kColumns, 2, 6, 1);
  ASSERT_TRUE(plan.has_value());
  CheckPermutation(*plan, HeadAxis::kColumns, 2, 6, 1, 0);
  EXPECT_FALSE(plan->CursorFor(PartRole::kBlockScales).has_value());
}

TEST(ImportTransformsTest, Bf16HeadsPreserveCompleteRolePayloads) {
  // The six layouts cover scalar-head parameters, QKV's unchanged Q/K prefix,
  // gate rows, an already descriptor-reshaped convolution, and output columns.
  // The plan only describes byte movement; it neither reshapes nor casts data.
  struct Role {
    std::uint64_t columns, rows, width, first;
    HeadAxis axis;
    bool vector;
  };
  const std::array roles{Role{48, 1, 1, 0, HeadAxis::kColumns, true},
                         Role{1, 48, 1, 0, HeadAxis::kRows, false},
                         Role{3, 10242, 128, 4096, HeadAxis::kRows, false},
                         Role{3, 6144, 128, 0, HeadAxis::kRows, false},
                         Role{4, 10240, 128, 4096, HeadAxis::kRows, false},
                         Role{6144, 3, 128, 0, HeadAxis::kColumns, false}};
  for (const auto& role : roles) {
    auto format = Matrix(Encoding::kBF16, role.columns, role.rows);
    if (role.vector) format.shape.rank = 1;
    auto plan = HeadPermutationPlan::Make(format, role.axis, 16, 48, role.width, role.first);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->format(), format);
    ASSERT_EQ(plan->parts().size(), 1U);
    EXPECT_EQ(plan->parts()[0].role, PartRole::kData);
    EXPECT_EQ(plan->parts()[0].bytes, 2 * role.columns * role.rows);
    CheckPermutation(*plan, role.axis, 16, 48, role.width, role.first);
    for (const auto absent : {PartRole::kCodes, PartRole::kBlockScales, PartRole::kTensorScale})
      EXPECT_FALSE(plan->CursorFor(absent).has_value());
  }
}

TEST(ImportTransformsTest, Bf16HeadRefusalsLeaveSourceAndCursorUnchanged) {
  const auto format = Matrix(Encoding::kBF16, 7, 17);
  auto plan = HeadPermutationPlan::Make(format, HeadAxis::kRows, 2, 6, 2, 3);
  ASSERT_TRUE(plan.has_value());
  auto cursor = plan->CursorFor(PartRole::kData);
  auto control = plan->CursorFor(PartRole::kData);
  ASSERT_TRUE(cursor.has_value());
  ASSERT_TRUE(control.has_value());
  for (unsigned i = 0; i < 20; ++i) {
    // Refuse both before and after partial progress, including odd-byte cuts.
    EXPECT_FALSE(cursor->Next(0).has_value());
    auto actual = cursor->Next(13);
    auto expected = control->Next(13);
    ASSERT_TRUE(actual.has_value());
    ASSERT_TRUE(expected.has_value());
    ASSERT_EQ(actual->has_value(), expected->has_value());
    if (!*actual) break;
    EXPECT_EQ((**actual).source, (**expected).source);
    EXPECT_EQ((**actual).destination, (**expected).destination);
    EXPECT_EQ((**actual).bytes, (**expected).bytes);
    EXPECT_EQ((**actual).part, (**expected).part);
  }
  const auto refuse = [](format::TensorFormat candidate, HeadAxis axis, std::uint64_t keys,
                         std::uint64_t heads, std::uint64_t width, std::uint64_t first = 0) {
    const auto original = candidate;
    EXPECT_FALSE(HeadPermutationPlan::Make(candidate, axis, keys, heads, width, first).has_value());
    EXPECT_EQ(candidate, original);
  };
  refuse(format, HeadAxis::kRows, 0, 6, 2);
  refuse(format, HeadAxis::kRows, 4, 6, 2);
  refuse(format, HeadAxis::kRows, 2, 6, 0);
  refuse(format, HeadAxis::kRows, 2, 6, 2, 6);
  refuse(format, HeadAxis::kColumns, 2, 6, 1);
  refuse(format, static_cast<HeadAxis>(255), 2, 6, 2);
  refuse(format, HeadAxis::kRows, 2, 6, std::numeric_limits<std::uint64_t>::max());
  auto bad = format;
  bad.shape.rank = 1;
  bad.shape.ne[1] = 1;
  refuse(bad, HeadAxis::kRows, 2, 6, 1);
  bad = format;
  bad.shape.rank = 3;
  bad.shape.ne[2] = 2;
  refuse(bad, HeadAxis::kRows, 2, 6, 1);
  bad = format;
  bad.stacked = 2;
  refuse(bad, HeadAxis::kRows, 2, 6, 1);
  bad = format;
  bad.layout = Layout::kSplit;
  refuse(bad, HeadAxis::kRows, 2, 6, 1);
  bad = format;
  bad.params.tensor_scale = true;
  refuse(bad, HeadAxis::kRows, 2, 6, 1);
  bad = format;
  bad.shape.ne[0] = std::numeric_limits<std::uint64_t>::max() / 2 + 1;
  refuse(bad, HeadAxis::kRows, 2, 6, 1);
}

format::TensorFormat AffineMatrix(std::uint64_t columns, std::uint64_t rows) {
  return {.encoding = Encoding::kAffine,
          .params = {.bits = 4, .group = 32, .scale = format::AffineScale::kBF16},
          .layout = Layout::kSplit,
          .shape = {.ne = {columns, rows, 1, 1}, .rank = 2}};
}

TEST(ImportTransformsTest, AffineHeadsPreserveAllCodesScalesAndBiases) {
  struct Geometry {
    HeadAxis axis;
    std::uint64_t columns, rows, keys, heads, width, first;
  };
  const std::array cases{Geometry{HeadAxis::kRows, 64, 17, 2, 6, 2, 3},
                         Geometry{HeadAxis::kRows, 32, 101, 16, 48, 2, 3},
                         Geometry{HeadAxis::kColumns, 192, 3, 2, 6, 32, 0},
                         Geometry{HeadAxis::kColumns, 6144, 3, 16, 48, 128, 0}};
  for (const auto& g : cases) {
    const auto format = AffineMatrix(g.columns, g.rows);
    auto plan = HeadPermutationPlan::Make(format, g.axis, g.keys, g.heads, g.width, g.first);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->format(), format);
    ASSERT_EQ(plan->parts().size(), 3U);
    for (const auto& part : plan->parts()) {
      const auto row = part.role == PartRole::kCodes ? g.columns / 2 : g.columns / 32 * 2;
      EXPECT_EQ(part.bytes, row * g.rows);
      const auto row_bytes = format::RowBytes(format, part.role);
      ASSERT_TRUE(row_bytes);
      EXPECT_EQ(*row_bytes, row);
    }
    // Complete independent destination->source reference, byte coverage,
    // input/output guards, odd-byte chunks, and reverse physical part order.
    CheckPermutation(*plan, g.axis, g.keys, g.heads, g.width, g.first);
    for (const auto absent : {PartRole::kData, PartRole::kTensorScale, PartRole::kZeros})
      EXPECT_FALSE(plan->CursorFor(absent).has_value());
  }
}

TEST(ImportTransformsTest, AffineHeadPermutationCoversEveryReaderBitsGroupAndScale) {
  for (const auto bits : {4U, 8U})
    for (const auto group : {32U, 64U, 128U})
      for (const auto scale :
           {format::AffineScale::kBF16, format::AffineScale::kF16, format::AffineScale::kF32}) {
        auto f = AffineMatrix(768, 17);
        f.params.bits = static_cast<std::uint8_t>(bits);
        f.params.group = group;
        f.params.scale = scale;
        auto rows = HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 2, 3);
        ASSERT_TRUE(rows);
        CheckPermutation(*rows, HeadAxis::kRows, 2, 6, 2, 3);
        auto columns = HeadPermutationPlan::Make(f, HeadAxis::kColumns, 2, 6, 128);
        ASSERT_TRUE(columns);
        CheckPermutation(*columns, HeadAxis::kColumns, 2, 6, 128, 0);
      }
}

// Which formats a head permutation moves at all, before any geometry:
// OrderHeads keeps a stage's source order (attention.gdn runs it) where one
// is not, so the predicate agrees with Make on every format class.
TEST(ImportTransformsTest, PermutableNamesTheFormatsAHeadPermutationMoves) {
  const auto dense = [](format::Encoding e) {
    return format::TensorFormat{.encoding = e,
                                .layout = format::Layout::kDense,
                                .shape = {.ne = {256, 24, 1, 1}, .rank = 2}};
  };
  for (const auto e : {format::Encoding::kF32, format::Encoding::kBF16, format::Encoding::kF16})
    EXPECT_TRUE(HeadPermutationPlan::Permutable(dense(e)));
  EXPECT_TRUE(HeadPermutationPlan::Permutable(AffineMatrix(768, 17)));
  // An HF block-FP8 matrix of several 128 x 128 blocks: its scales are one
  // a block, not a row; a block-granular head move is not built (one block
  // the matrix is permutable).
  format::TensorFormat fp8{.encoding = format::Encoding::kFp8Scaled,
                           .layout = format::Layout::kSplit,
                           .shape = {.ne = {256, 256, 1, 1}, .rank = 2}};
  fp8.params.block_rows = 128;
  fp8.params.block_cols = 128;
  EXPECT_FALSE(HeadPermutationPlan::Permutable(fp8));
  EXPECT_FALSE(HeadPermutationPlan::Make(fp8, HeadAxis::kRows, 1, 2, 64));
  fp8.params.block_rows = 256;
  fp8.params.block_cols = 256;
  EXPECT_TRUE(HeadPermutationPlan::Permutable(fp8));
  // An EXL3 trellis (Hadamard-rotated tiles) and GGML blocks never move.
  format::TensorFormat trellis{.encoding = format::Encoding::kExl3Trellis,
                               .layout = format::Layout::kExl3Tiles,
                               .shape = {.ne = {256, 256, 1, 1}, .rank = 2}};
  trellis.params.k_bits = 4;
  EXPECT_FALSE(HeadPermutationPlan::Permutable(trellis));
  EXPECT_FALSE(HeadPermutationPlan::Make(trellis, HeadAxis::kRows, 1, 2, 64));
  format::TensorFormat q8{.encoding = format::Encoding::kQ8_0,
                          .layout = format::Layout::kGgmlBlocks,
                          .shape = {.ne = {256, 24, 1, 1}, .rank = 2}};
  EXPECT_FALSE(HeadPermutationPlan::Permutable(q8));
  // A stacked matrix never does either.
  auto stacked = dense(format::Encoding::kF32);
  stacked.stacked = 2;
  EXPECT_FALSE(HeadPermutationPlan::Permutable(stacked));
}

TEST(ImportTransformsTest, AffineHeadFactoryRefusesPartialGroupsAndUnsupportedFormats) {
  const auto good = AffineMatrix(192, 17);
  const auto refuse = [](format::TensorFormat candidate, HeadAxis axis = HeadAxis::kRows,
                         std::uint64_t keys = 2, std::uint64_t heads = 6, std::uint64_t width = 2,
                         std::uint64_t first = 3) {
    const auto original = candidate;
    EXPECT_FALSE(HeadPermutationPlan::Make(candidate, axis, keys, heads, width, first));
    EXPECT_EQ(candidate, original);
  };
  // Both cuts exactly cover K; one divides an affine group, the other also
  // divides a packed code byte. A positive matrix format alone is insufficient.
  refuse(good, HeadAxis::kColumns, 2, 12, 16, 0);
  refuse(good, HeadAxis::kColumns, 1, 192, 1, 0);
  refuse(good, HeadAxis::kColumns, 2, 6, 32, 1);
  refuse(good, HeadAxis::kRows, 0, 6, 2);
  refuse(good, HeadAxis::kRows, 4, 6, 2);
  refuse(good, HeadAxis::kRows, 2, 6, 0);
  refuse(good, HeadAxis::kRows, 2, 6, 3);
  refuse(good, HeadAxis::kRows, 2, 6, 2, 6);
  refuse(good, HeadAxis::kRows, 2, 6, std::numeric_limits<std::uint64_t>::max());
  refuse(good, static_cast<HeadAxis>(255));
  for (const auto bits : {2U, 3U, 5U}) {
    auto bad = good;
    bad.params.bits = static_cast<std::uint8_t>(bits);
    refuse(bad);
  }
  for (const auto group : {0U, 16U, 48U}) {
    auto bad = good;
    bad.params.group = group;
    refuse(bad);
  }
  for (const auto scale : {format::AffineScale::kNone, static_cast<format::AffineScale>(255)}) {
    auto bad = good;
    bad.params.scale = scale;
    refuse(bad);
  }
  auto zp = good;
  zp.params.zero_point = true;
  EXPECT_TRUE(HeadPermutationPlan::Make(zp, HeadAxis::kRows, 2, 6, 2, 3).has_value());
  // Column heads that leave partial zero-point bytes are refused.
  refuse(zp, HeadAxis::kColumns, 2, 6, 32, 0);
  auto bad = good;
  bad.params.tensor_scale = true;
  refuse(bad);
  bad = good;
  bad.layout = Layout::kRowInterleaved;
  refuse(bad);
  bad = good;
  bad.stacked = 2;
  refuse(bad);
  bad = good;
  bad.shape.rank = 1;
  bad.shape.ne[1] = 1;
  refuse(bad, HeadAxis::kColumns, 2, 6, 32, 0);
  bad = good;
  bad.shape.rank = 3;
  bad.shape.ne[2] = 2;
  refuse(bad);
  bad = good;
  bad.shape.ne[0] = 191;
  refuse(bad);
  bad = good;
  bad.shape.ne[0] = std::numeric_limits<std::uint64_t>::max() - 31;
  refuse(bad);
}

TEST(ImportTransformsTest, HeadFactoryRefusesUnprovablePermutations) {
  auto f = Matrix(Encoding::kMxfp8, 192, 16);
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 0, 6, 1).has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 0, 1).has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 4, 6, 1).has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 0).has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 3).has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 2, 5).has_value());
  EXPECT_FALSE(
      HeadPermutationPlan::Make(f, HeadAxis::kRows, 1, 2, std::numeric_limits<std::uint64_t>::max())
          .has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kColumns, 2, 6, 31).has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kColumns, 2, 12, 16).has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kColumns, 2, 6, 32, 1).has_value());
  EXPECT_FALSE(HeadPermutationPlan::Make(f, static_cast<HeadAxis>(255), 2, 6, 1).has_value());
  f.shape.ne[0] = 191;
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 1).has_value());
  f = Matrix(Encoding::kI32, 192, 16);
  f.layout = Layout::kDense;
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 1).has_value());
  f = Matrix(Encoding::kF16, 192, 16);
  f.layout = Layout::kDense;
  EXPECT_TRUE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 1).has_value());
  f = Matrix(Encoding::kMxfp8, 192, 16);
  f.params.tensor_scale = true;
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 1).has_value());
  f = Matrix(Encoding::kF32, 192, 16);
  f.stacked = 2;
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 1).has_value());
  f = Matrix(Encoding::kF32, 192, 16);
  f.shape.rank = 3;
  f.shape.ne[2] = 2;
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 1).has_value());
  f = Matrix(Encoding::kF32, std::numeric_limits<std::uint64_t>::max(), 16);
  EXPECT_FALSE(HeadPermutationPlan::Make(f, HeadAxis::kRows, 2, 6, 1).has_value());
}

}  // namespace
}  // namespace llmp::import
