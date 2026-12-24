// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/part_slicer.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstring>

#include "kernels/reference/decode.h"
#include "kernels/reference/decode_fitq.h"
namespace llmp::import {
namespace {
using namespace format;
using namespace kernels::reference;
void RoundTrip(Encoding encoding, Layout layout, EncodingParams params = {},
               std::uint8_t bands = 1) {
  TensorFormat f{.encoding = encoding,
                 .params = params,
                 .layout = layout,
                 .stacked = bands,
                 .shape = {.ne = {512, 256ULL * bands, 1, 1}, .rank = 2}};
  auto parts = PartsOf(f);
  ASSERT_TRUE(parts);
  std::vector<std::vector<std::byte>> storage;
  std::vector<PartView> views;
  for (auto part : parts->parts()) {
    auto& bytes = storage.emplace_back(part.bytes);
    for (std::size_t i = 0; i < bytes.size(); ++i)
      bytes[i] = std::byte(1 + ((i * 31 + i / 137) % 56));
    views.push_back({part.role, bytes});
  }
  auto whole = DecodeLinearToF32(f, views);
  ASSERT_TRUE(whole) << DecodeErrorName(whole.error());
  for (std::uint8_t dim = 0; dim < 2; ++dim) {
    auto local = SliceFormat(f, dim, 2);
    ASSERT_TRUE(local);
    std::vector<std::vector<std::byte>> stitched;
    for (const auto& part : storage) stitched.emplace_back(part.size());
    for (std::uint32_t rank = 0; rank < 2; ++rank) {
      std::vector<std::vector<std::byte>> buffers;
      std::vector<PartView> sliced;
      for (auto& view : views) {
        auto bytes = SlicePartBytes(f, view.role, view.bytes, dim, rank, 2, bands);
        ASSERT_TRUE(bytes);
        auto extent = PartsOf(*local)->Find(view.role);
        ASSERT_EQ(bytes->size(), extent->readable);
        for (auto j = extent->bytes; j < extent->readable; ++j) ASSERT_EQ((*bytes)[j], std::byte{});
        auto stripes = SlicePartStripes(f, view.role, dim, rank, 2, bands);
        ASSERT_TRUE(stripes);
        auto& dst = stitched[sliced.size()];
        const auto stride = stripes->source_stride ? stripes->source_stride : stripes->bytes;
        for (std::size_t matrix = 0; matrix < stripes->bytes / stride; ++matrix)
          for (std::size_t row = 0; row < stride / stripes->period; ++row) {
            auto from = matrix * stripes->local_stride + row * stripes->width;
            auto to = matrix * stride + row * stripes->period + stripes->skip;
            ASSERT_LE(from + stripes->width, bytes->size());
            ASSERT_LE(to + stripes->width, dst.size());
            std::memcpy(dst.data() + to, bytes->data() + from, stripes->width);
          }
        bytes->resize(extent->bytes);
        sliced.push_back({view.role, buffers.emplace_back(std::move(*bytes))});
      }
      auto decoded = DecodeLinearToF32(*local, sliced);
      ASSERT_TRUE(decoded) << DecodeErrorName(decoded.error());
      for (std::size_t i = 0; i < decoded->size(); ++i) {
        auto width = dim == 0 ? 256U : 128U * 512U;
        auto index = (i / width * 2 + rank) * width + i % width;
        ASSERT_EQ((*decoded)[i], (*whole)[index]) << i << " dimension " << +dim;
      }
    }
    EXPECT_EQ(stitched, storage);
  }
}
TEST(PartSlicerTest, RowInterleavedOnlySplitsWholeRows) {
  for (auto e : {Encoding::kNvfp4, Encoding::kMxfp4, Encoding::kMxfp8}) {
    TensorFormat f{.encoding = e,
                   .layout = Layout::kRowInterleaved,
                   .shape = {.ne = {512, 4, 1, 1}, .rank = 2}};
    auto parts = PartsOf(f);
    ASSERT_TRUE(parts);
    EXPECT_FALSE(SliceQuantum(f, 0));
    EXPECT_EQ(SliceQuantum(f, 1), 1U);
    for (auto part : parts->parts()) {
      EXPECT_FALSE(SlicePartStripes(f, part.role, 0, 0, 2));
      EXPECT_TRUE(SlicePartStripes(f, part.role, 1, 0, 2));
    }
  }
}

TEST(PartSlicerTest, FitqPackedRowsKeepWholeRings) {
  constexpr auto code = FitqCode::kFq4p5;
  TensorFormat f{
      .encoding = Encoding::kFitqTrellis,
      .params = {.fitq_code = code, .fitq_scale = AffineScale::kF16, .unit_bits = 0x3DFCE181U},
      .layout = Layout::kSplit,
      .shape = {.ne = {384, 2, 1, 1}, .rank = 2}};
  ASSERT_TRUE(PartsOf(f));
  EXPECT_FALSE(SliceFormat(f, 0, 2));
  EXPECT_FALSE(SlicePartStripes(f, PartRole::kCodes, 0, 0, 2));
  f.shape.ne[0] = 512;
  EXPECT_FALSE(SliceFormat(f, 0, 4));
  EXPECT_FALSE(SlicePartStripes(f, PartRole::kCodes, 0, 0, 4));
  auto local = SliceFormat(f, 0, 2);
  ASSERT_TRUE(local);
  ASSERT_EQ(local->shape.ne[0], 256U);
  const auto words = *FitqPackedRowWords(code, 512);
  std::vector<std::uint32_t> data(2 * words);
  for (std::size_t i = 0; i < data.size(); ++i)
    data[i] = static_cast<std::uint32_t>(i + 1) * 0x9e3779b9U;
  const std::array<std::uint16_t, 2> scales{0x3c00, 0x3800};
  const auto unit = std::bit_cast<float>(f.params.unit_bits);
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    auto bytes = SlicePartBytes(f, PartRole::kCodes, std::as_bytes(std::span(data)), 0, rank, 2);
    auto scale =
        SlicePartBytes(f, PartRole::kBlockScales, std::as_bytes(std::span(scales)), 0, rank, 2);
    ASSERT_TRUE(bytes && scale);
    ASSERT_GE(bytes->size(), words * 4);
    ASSERT_GE(scale->size(), sizeof(scales));
    std::vector<std::uint32_t> cut(words);
    std::memcpy(cut.data(), bytes->data(), words * 4);
    for (std::size_t row = 0; row < 2; ++row) {
      std::uint16_t factor{};
      std::memcpy(&factor, scale->data() + row * 2, 2);
      std::array<float, 512> whole{};
      std::array<float, 256> decoded{};
      ASSERT_TRUE(fitq::DecodePackedRow(code, std::span(data).subspan(row * words, words), 512,
                                        unit, scales[row], whole));
      ASSERT_TRUE(fitq::DecodePackedRow(code, std::span(cut).subspan(row * words / 2, words / 2),
                                        256, unit, factor, decoded));
      EXPECT_EQ(std::memcmp(decoded.data(), whole.data() + rank * 256, sizeof(decoded)), 0);
    }
  }
}

TEST(PartSlicerTest, Dense) {
  for (auto e : {Encoding::kF32, Encoding::kF16, Encoding::kBF16}) RoundTrip(e, Layout::kDense);
}
TEST(PartSlicerTest, Qkv) { RoundTrip(Encoding::kF32, Layout::kDense, {}, 3); }
TEST(PartSlicerTest, Nvfp4) { RoundTrip(Encoding::kNvfp4, Layout::kScaleAtoms, {}, 2); }
TEST(PartSlicerTest, Exl3) {
  RoundTrip(Encoding::kExl3Trellis, Layout::kExl3Tiles,
            {.k_bits = 4, .codebook = Codebook::k3Inst});
}
TEST(PartSlicerTest, Fp8) {
  RoundTrip(Encoding::kFp8Scaled, Layout::kSplit, {.block_rows = 32, .block_cols = 128});
}
TEST(PartSlicerTest, Affine) {
  RoundTrip(Encoding::kAffine, Layout::kSplit,
            {.bits = 4, .group = 128, .scale = AffineScale::kF16});
}
TEST(PartSlicerTest, MicroScaling) {
  for (auto e : {Encoding::kMxfp4, Encoding::kMxfp8}) {
    RoundTrip(e, Layout::kSplit);
    RoundTrip(e, Layout::kScaleAtoms);
  }
}
TEST(PartSlicerTest, TiledExpertPlanes) {
  for (auto f : {TensorFormat{.encoding = Encoding::kFitqTrellis,
                              .params = {.fitq_code = FitqCode::kFq4p5,
                                         .fitq_scale = AffineScale::kF32,
                                         .rot_in = 128,
                                         .rot_out = 128,
                                         .unit_bits = 0x3DFCE181U,
                                         .fitq_input_major = true},
                              .layout = Layout::kFitqTiles},
                 TensorFormat{.encoding = Encoding::kTfq6,
                              .params = {.tfq6_rate_x2 = 1, .tfq6_a8 = true},
                              .layout = Layout::kTfq6Tiles}}) {
    f.shape = {.ne = {256, 256, 4, 1}, .rank = 3};
    auto parts = PartsOf(f);
    ASSERT_TRUE(parts);
    for (auto part : parts->parts()) {
      std::vector<std::byte> data(part.bytes);
      for (std::size_t i = 0; i < data.size(); ++i) data[i] = std::byte(i % 251);
      auto last = SlicePartBytes(f, part.role, data, 2, 1, 2);
      ASSERT_TRUE(last);
      EXPECT_EQ(*last,
                (std::vector<std::byte>(data.begin() + static_cast<std::ptrdiff_t>(part.bytes / 2),
                                        data.end())));
      for (std::uint8_t dim = 0; dim < 2; ++dim) {
        std::vector<std::byte> stitched(part.bytes);
        for (std::uint32_t band = 0; band < 2; ++band) {
          auto stripe = SlicePartStripes(f, part.role, dim, band, 2);
          ASSERT_TRUE(stripe);
          auto local_bytes = SlicePartBytes(f, part.role, data, dim, band, 2);
          ASSERT_TRUE(local_bytes);
          const auto stride = stripe->source_stride ? stripe->source_stride : stripe->bytes;
          for (std::size_t m = 0; m < stripe->bytes / stride; ++m)
            for (std::size_t row = 0; row < stride / stripe->period; ++row) {
              auto from = m * stripe->local_stride + row * stripe->width;
              auto to = m * stride + row * stripe->period + stripe->skip;
              ASSERT_LE(from + stripe->width, local_bytes->size());
              ASSERT_LE(to + stripe->width, stitched.size());
              std::memcpy(stitched.data() + to, local_bytes->data() + from, stripe->width);
            }
        }
        EXPECT_EQ(stitched, data);
        auto cut = SlicePartBytes(f, part.role, data, dim, 1, 2);
        ASSERT_TRUE(cut);
        auto local = SliceFormat(f, dim, 2);
        ASSERT_TRUE(local);
        EXPECT_EQ(cut->size(), PartsOf(*local)->Find(part.role)->readable);
      }
      EXPECT_FALSE(SlicePartBytes(f, part.role, data, 2, 2, 2));
    }
  }
}
TEST(PartSlicerTest, Gguf) { RoundTrip(Encoding::kQ4_K, Layout::kGgmlBlocks); }
}  // namespace
}  // namespace llmp::import
