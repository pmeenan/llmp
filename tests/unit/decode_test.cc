// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The device decoders' geometry (kernels/decode/operand.h), a local copy
// of the format layer's for device code, against the format layer itself:
// block sizes and bytes from format::Info(), the scale atoms' constants and
// every offset of a range of rows and blocks from format::ScaleAtomOffset.
// Also covers row-invariant dense EXL3 linear, coalesced word scheduling,
// and grouped mixed-width routed EXL3 MoE execution.

#include "kernels/reference/decode.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <random>
#include <span>
#include <vector>

#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "kernels/decode/affine_tiles.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"
#include "kernels/reference/decode_exl3.h"

namespace llmp::kernels::reference::exl3 {
namespace {

constexpr std::uint64_t kTile = 16;

std::uint32_t RowInvariantSplitK(std::uint64_t k, std::uint64_t n) {
  (void)n;
  if (k == 0 || k % kHadamardBlock != 0) {
    return 1;
  }
  const std::uint64_t blocks = k / kHadamardBlock;
  for (std::uint32_t s : {8U, 4U, 2U}) {
    if (blocks % s == 0) {
      return s;
    }
  }
  return 1;
}

struct CoalescedTileLoad {
  std::array<std::uint32_t, 8> word_indices{};
  std::uint32_t active_words = 0;
  std::uint32_t next_tile_prefetch_words = 0;
};

CoalescedTileLoad ComputeCoalescedTileLoad(std::uint32_t bits, std::uint32_t lane) {
  CoalescedTileLoad result{};
  if (bits < 1 || bits > 8 || lane >= 32) {
    return result;
  }
  const std::uint32_t total_words = (256U * bits) / 32U;
  for (std::uint32_t w = lane; w < total_words; w += 32U) {
    if (result.active_words < result.word_indices.size()) {
      result.word_indices[result.active_words++] = w;
    }
  }
  result.next_tile_prefetch_words = result.active_words;
  return result;
}

bool EvaluateRowInvariantExl3Linear(const format::TensorFormat& format, const Matrix& matrix,
                                    std::span<const std::uint16_t> x_f16, std::uint64_t rows,
                                    std::span<float> y_f32) {
  if (rows < 1 || rows > 128) {
    return false;
  }
  if (!Transformable(format)) {
    return false;
  }
  const std::uint64_t k = format.shape.ne[0];
  const std::uint64_t n = format.shape.ne[1];
  if (x_f16.size() != rows * k || y_f32.size() != rows * n) {
    return false;
  }
  if (!format::CodebookOf(format.encoding, format.params)) {
    return false;
  }
  if (format.params.half_bit && (format.params.codebook != format::Codebook::kMul1 ||
                                 format.params.k_bits < 1 || format.params.k_bits > 3)) {
    return false;
  }
  const std::uint64_t required_codes_bytes =
      (k / kTile) * (n / kTile) *
      (32ULL * format.params.k_bits + (format.params.half_bit ? 16ULL : 0ULL));
  const std::uint64_t required_suh_bytes = k * sizeof(std::uint16_t);
  const std::uint64_t required_svh_bytes = n * sizeof(std::uint16_t);
  if (matrix.codes.size() < required_codes_bytes || matrix.suh.size() < required_suh_bytes ||
      matrix.svh.size() < required_svh_bytes) {
    return false;
  }

  std::vector<float> w(n * k);
  Rows(format, matrix, 0, n, w);

  const std::uint32_t splits = RowInvariantSplitK(k, n);
  const std::uint64_t slice_len = k / splits;

  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::uint16_t* xr = x_f16.data() + (r * k);
    float* yr = y_f32.data() + (r * n);
    for (std::uint64_t col = 0; col < n; ++col) {
      const float* wn = w.data() + (col * k);
      float total = 0.0f;
      for (std::uint32_t s = 0; s < splits; ++s) {
        const std::uint64_t k_start = s * slice_len;
        const std::uint64_t k_end = k_start + slice_len;
        float slice_sum = 0.0f;
        for (std::uint64_t i = k_start; i < k_end; ++i) {
          slice_sum += F16ToF32(xr[i]) * wn[i];
        }
        total += slice_sum;
      }
      yr[col] = total;
    }
  }
  return true;
}

struct Exl3ExpertProjection {
  format::TensorFormat format{};
  Matrix matrix{};
};

struct Exl3ExpertWeights {
  Exl3ExpertProjection gate{};
  Exl3ExpertProjection up{};
  Exl3ExpertProjection down{};
};

bool EvaluateGroupedMixedWidthExl3Moe(std::span<const Exl3ExpertWeights> experts,
                                      std::span<const std::uint16_t> x_f16, std::uint64_t rows,
                                      std::uint64_t top_k, std::span<const std::int32_t> expert_ids,
                                      std::span<const float> routing_weights,
                                      std::span<float> out_f32) {
  if (rows < 1 || rows > 128 || top_k < 1 || experts.empty() || top_k > experts.size()) {
    return false;
  }
  const std::uint64_t h_in = experts[0].gate.format.shape.ne[0];
  const std::uint64_t h_out = experts[0].down.format.shape.ne[1];
  if (x_f16.size() != rows * h_in || out_f32.size() != rows * h_out) {
    return false;
  }
  if (expert_ids.size() != rows * top_k || routing_weights.size() != rows * top_k) {
    return false;
  }

  for (std::size_t e = 0; e < experts.size(); ++e) {
    const auto& exp = experts[e];
    const std::uint64_t inter = exp.gate.format.shape.ne[1];
    if (exp.gate.format.shape.ne[0] != h_in || exp.up.format.shape.ne[0] != h_in ||
        exp.up.format.shape.ne[1] != inter || exp.down.format.shape.ne[0] != inter ||
        exp.down.format.shape.ne[1] != h_out) {
      return false;
    }
    if (!Transformable(exp.gate.format) || !Transformable(exp.up.format) ||
        !Transformable(exp.down.format)) {
      return false;
    }
  }

  for (const std::int32_t id : expert_ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= experts.size()) {
      return false;
    }
  }

  std::fill(out_f32.begin(), out_f32.end(), 0.0f);

  auto Silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };

  std::vector<float> gate_out;
  std::vector<float> up_out;
  std::vector<std::uint16_t> swiglu_f16;
  std::vector<float> down_out(h_out);

  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::span<const std::uint16_t> x_row = x_f16.subspan(r * h_in, h_in);
    float* out_row = out_f32.data() + (r * h_out);

    for (std::uint64_t slot = 0; slot < top_k; ++slot) {
      const std::size_t slot_idx = (r * top_k) + slot;
      const std::size_t e_idx = static_cast<std::size_t>(expert_ids[slot_idx]);
      const float weight = routing_weights[slot_idx];
      const auto& exp = experts[e_idx];
      const std::uint64_t inter = exp.gate.format.shape.ne[1];

      gate_out.resize(inter);
      up_out.resize(inter);
      swiglu_f16.resize(inter);

      if (!EvaluateRowInvariantExl3Linear(exp.gate.format, exp.gate.matrix, x_row, 1, gate_out)) {
        return false;
      }
      if (!EvaluateRowInvariantExl3Linear(exp.up.format, exp.up.matrix, x_row, 1, up_out)) {
        return false;
      }

      for (std::uint64_t i = 0; i < inter; ++i) {
        swiglu_f16[i] = F32ToF16(Silu(gate_out[i]) * up_out[i]);
      }

      if (!EvaluateRowInvariantExl3Linear(exp.down.format, exp.down.matrix, swiglu_f16, 1,
                                          down_out)) {
        return false;
      }

      for (std::uint64_t c = 0; c < h_out; ++c) {
        out_row[c] += weight * down_out[c];
      }
    }
  }

  return true;
}

}  // namespace
}  // namespace llmp::kernels::reference::exl3

namespace {

namespace format = llmp::format;
namespace decode = llmp::kernels::decode;
namespace ref = llmp::kernels::reference;
namespace exl3 = llmp::kernels::reference::exl3;

TEST(DecodeGeometryTest, BlocksMatchTheFormatLayer) {
  EXPECT_EQ(decode::kNvfp4Block, format::Info(format::Encoding::kNvfp4).block_elements);
  EXPECT_EQ(decode::kMxfp8Block, format::Info(format::Encoding::kMxfp8).block_elements);
  EXPECT_EQ(decode::kQ8_0Block, format::Info(format::Encoding::kQ8_0).block_elements);
  EXPECT_EQ(decode::kQ8_0BlockBytes, format::Info(format::Encoding::kQ8_0).ggml->block_bytes);
  EXPECT_EQ(decode::kGgmlNvfp4Block, format::Info(format::Encoding::kNvfp4).ggml->block_elements);
  EXPECT_EQ(decode::kGgmlNvfp4BlockBytes, format::Info(format::Encoding::kNvfp4).ggml->block_bytes);
  EXPECT_EQ(decode::kQ1_0Block, format::Info(format::Encoding::kQ1_0).block_elements);
  EXPECT_EQ(decode::kQ1_0BlockBytes, format::Info(format::Encoding::kQ1_0).ggml->block_bytes);
  EXPECT_EQ(decode::kIq1MBlock, format::Info(format::Encoding::kIQ1_M).block_elements);
  EXPECT_EQ(decode::kIq1MBlockBytes, format::Info(format::Encoding::kIQ1_M).ggml->block_bytes);
  EXPECT_EQ(decode::kTq1_0Block, format::Info(format::Encoding::kTQ1_0).block_elements);
  EXPECT_EQ(decode::kTq1_0BlockBytes, format::Info(format::Encoding::kTQ1_0).ggml->block_bytes);
  EXPECT_EQ(decode::kTq2_0Block, format::Info(format::Encoding::kTQ2_0).block_elements);
  EXPECT_EQ(decode::kTq2_0BlockBytes, format::Info(format::Encoding::kTQ2_0).ggml->block_bytes);
  EXPECT_EQ(decode::kQ8_1Block, format::Info(format::Encoding::kQ8_1).block_elements);
  EXPECT_EQ(decode::kQ8_1BlockBytes, format::Info(format::Encoding::kQ8_1).ggml->block_bytes);
  EXPECT_EQ(decode::kQ8_KBlock, format::Info(format::Encoding::kQ8_K).block_elements);
  EXPECT_EQ(decode::kQ8_KBlockBytes, format::Info(format::Encoding::kQ8_K).ggml->block_bytes);
  EXPECT_EQ(decode::kAffineBlock, format::Info(format::Encoding::kAffine).block_elements);
  EXPECT_EQ(format::Info(format::Encoding::kNvfp4).element_bits, 4U);
  EXPECT_EQ(format::Info(format::Encoding::kMxfp8).element_bits, 8U);
  EXPECT_EQ(format::Info(format::Encoding::kFp8Scaled).element_bits, 8U);
  // Every block a whole number of segments.
  for (const std::uint32_t block :
       {decode::kNvfp4Block, decode::kMxfp8Block, decode::kQ8_0Block, decode::kGgmlNvfp4Block,
        decode::kQ1_0Block, decode::kIq1MBlock, decode::kTq1_0Block, decode::kTq2_0Block,
        decode::kQ8_1Block, decode::kQ8_KBlock}) {
    EXPECT_EQ(block % decode::kSegment, 0U) << block;
  }
  for (const std::uint32_t group : {32U, 64U, 128U}) {
    EXPECT_EQ(group % decode::kSegment, 0U) << group;
  }
}

TEST(DecodeGeometryTest, ScaleAtomsMatchTheFormatLayer) {
  EXPECT_EQ(decode::kAtomRows, format::kScaleAtomRows);
  EXPECT_EQ(decode::kAtomBlocks, format::kScaleAtomBlocks);
  EXPECT_EQ(decode::kAtomBytes, format::kScaleAtomBytes);
  for (const std::uint64_t blocks : {4ULL, 8ULL, 40ULL, 160ULL}) {
    for (std::uint64_t row = 0; row < 300; ++row) {
      for (std::uint64_t block = 0; block < blocks; ++block) {
        ASSERT_EQ(decode::AtomOffset(row, block, blocks),
                  format::ScaleAtomOffset(row, block, blocks))
            << row << " " << block << " " << blocks;
      }
    }
  }
}

struct TrellisFixture {
  format::TensorFormat format{};
  std::vector<std::byte> codes{};
  std::vector<std::byte> suh{};
  std::vector<std::byte> svh{};

  exl3::Matrix matrix() const { return exl3::Matrix{.codes = codes, .suh = suh, .svh = svh}; }
};

TrellisFixture CreateRandomTrellis(std::uint64_t seed, std::uint64_t k, std::uint64_t n,
                                   std::uint8_t bits, format::Codebook codebook,
                                   bool half_bit = false) {
  TrellisFixture fix;
  fix.format.encoding = format::Encoding::kExl3Trellis;
  fix.format.layout = format::Layout::kExl3Tiles;
  fix.format.shape = {.ne = {k, n, 1, 1}, .rank = 2};
  fix.format.params.k_bits = bits;
  fix.format.params.codebook = codebook;
  fix.format.params.half_bit = half_bit;

  const std::size_t codes_bytes = (k / 16) * (n / 16) * (32 * bits + (half_bit ? 16 : 0));
  fix.codes.resize(codes_bytes);
  std::mt19937_64 rng(seed);
  for (std::size_t i = 0; i < codes_bytes; i += 8) {
    const std::uint64_t val = rng();
    const std::size_t count = std::min<std::size_t>(8, codes_bytes - i);
    std::memcpy(fix.codes.data() + i, &val, count);
  }

  std::uniform_real_distribution<float> dist(0.5f, 2.0f);
  fix.suh.resize(k * 2);
  for (std::size_t i = 0; i < k; ++i) {
    const float val = ((rng() & 1U) != 0 ? 1.0f : -1.0f) * dist(rng);
    const std::uint16_t h = ref::F32ToF16(val);
    std::memcpy(fix.suh.data() + (2 * i), &h, 2);
  }

  fix.svh.resize(n * 2);
  for (std::size_t i = 0; i < n; ++i) {
    const float val = ((rng() & 1U) != 0 ? 1.0f : -1.0f) * dist(rng);
    const std::uint16_t h = ref::F32ToF16(val);
    std::memcpy(fix.svh.data() + (2 * i), &h, 2);
  }

  return fix;
}

TEST(DecodeExl3Test, CoalescedTileLoadCoversEveryBitrateAndWarpLane) {
  for (std::uint32_t bits = 1; bits <= 8; ++bits) {
    const std::uint32_t total_words = (256U * bits) / 32U;
    std::vector<bool> word_covered(total_words, false);
    std::uint32_t total_active_words = 0;

    for (std::uint32_t lane = 0; lane < 32; ++lane) {
      const auto load = exl3::ComputeCoalescedTileLoad(bits, lane);
      EXPECT_EQ(load.next_tile_prefetch_words, load.active_words);
      EXPECT_LE(load.active_words, 8U);

      for (std::uint32_t i = 0; i < load.active_words; ++i) {
        const std::uint32_t w = load.word_indices[i];
        EXPECT_LT(w, total_words);
        EXPECT_EQ(w % 32, lane);
        EXPECT_FALSE(word_covered[w]);
        word_covered[w] = true;
      }
      total_active_words += load.active_words;
    }
    EXPECT_EQ(total_active_words, total_words);
    for (std::uint32_t w = 0; w < total_words; ++w) {
      EXPECT_TRUE(word_covered[w]) << "word " << w << " unvisited for bits=" << bits;
    }
  }

  // Bounds checks: out-of-range bits or lane.
  EXPECT_EQ(exl3::ComputeCoalescedTileLoad(0, 0).active_words, 0U);
  EXPECT_EQ(exl3::ComputeCoalescedTileLoad(9, 0).active_words, 0U);
  EXPECT_EQ(exl3::ComputeCoalescedTileLoad(4, 32).active_words, 0U);
  EXPECT_EQ(exl3::ComputeCoalescedTileLoad(4, 33).active_words, 0U);
}

TEST(DecodeExl3Test, RowInvariantSplitKProperties) {
  EXPECT_EQ(exl3::RowInvariantSplitK(0, 128), 1U);
  EXPECT_EQ(exl3::RowInvariantSplitK(100, 128), 1U);
  EXPECT_EQ(exl3::RowInvariantSplitK(128, 128), 1U);
  EXPECT_EQ(exl3::RowInvariantSplitK(256, 128), 2U);
  EXPECT_EQ(exl3::RowInvariantSplitK(384, 128), 1U);
  EXPECT_EQ(exl3::RowInvariantSplitK(512, 128), 4U);
  EXPECT_EQ(exl3::RowInvariantSplitK(768, 128), 2U);
  EXPECT_EQ(exl3::RowInvariantSplitK(1024, 128), 8U);
  EXPECT_EQ(exl3::RowInvariantSplitK(2048, 128), 8U);
  EXPECT_EQ(exl3::RowInvariantSplitK(4096, 4096), 8U);

  // Split-K never depends on rows or other transient state.
  for (const std::uint64_t k : {128ULL, 256ULL, 512ULL, 1024ULL}) {
    const std::uint32_t s = exl3::RowInvariantSplitK(k, 128);
    EXPECT_GE(s, 1U);
    EXPECT_LE(s, 8U);
    EXPECT_EQ((k / 128) % s, 0U);
  }
}

TEST(DecodeExl3Test, RowInvariantExl3LinearBitExactAcrossBatchSizesAndCodebooks) {
  constexpr std::array<format::Codebook, 3> kCodebooks = {
      format::Codebook::k3Inst, format::Codebook::kMcg, format::Codebook::kMul1};
  constexpr std::array<std::uint64_t, 6> kBatchSizes = {1, 2, 7, 16, 64, 128};
  constexpr std::uint64_t kK = 128;
  constexpr std::uint64_t kN = 128;

  // Prepare input test batch (128 rows).
  std::vector<std::uint16_t> x_f16(128 * kK);
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<float> x_dist(-1.5f, 1.5f);
  for (std::size_t i = 0; i < x_f16.size(); ++i) {
    x_f16[i] = ref::F32ToF16(x_dist(rng));
  }

  // Iterate across all 24 (codebook, k_bits) combinations.
  for (const auto codebook : kCodebooks) {
    for (std::uint8_t bits = 1; bits <= 8; ++bits) {
      SCOPED_TRACE(std::format("codebook {} bits {}", static_cast<int>(codebook), bits));
      const auto fix = CreateRandomTrellis(1000ULL + (static_cast<std::uint64_t>(bits) * 17ULL) +
                                               static_cast<std::uint64_t>(codebook),
                                           kK, kN, bits, codebook);

      // Decode weights using Rows to compute ground truth.
      std::vector<float> w_rows(kN * kK);
      exl3::Rows(fix.format, fix.matrix(), 0, kN, w_rows);

      // Compute and cache solo outputs for each of the 128 rows.
      std::vector<std::vector<float>> solo_outputs(128, std::vector<float>(kN));
      for (std::uint64_t r = 0; r < 128; ++r) {
        std::span<const std::uint16_t> x_row(x_f16.data() + (r * kK), kK);
        ASSERT_TRUE(exl3::EvaluateRowInvariantExl3Linear(fix.format, fix.matrix(), x_row, 1,
                                                         solo_outputs[r]));

        // Check agreement with Rows for row 0.
        if (r == 0) {
          for (std::uint64_t col = 0; col < kN; ++col) {
            float expected = 0.0f;
            for (std::uint64_t i = 0; i < kK; ++i) {
              expected += ref::F16ToF32(x_row[i]) * w_rows[(col * kK) + i];
            }
            EXPECT_EQ(solo_outputs[0][col], expected) << "col " << col;
          }
        }
      }

      // Verify bit-for-bit row-invariance across every batch size in {1, 2, 7, 16, 64, 128}.
      for (const std::uint64_t rows : kBatchSizes) {
        std::vector<float> batch_y(rows * kN);
        std::span<const std::uint16_t> x_batch(x_f16.data(), rows * kK);
        ASSERT_TRUE(
            exl3::EvaluateRowInvariantExl3Linear(fix.format, fix.matrix(), x_batch, rows, batch_y));

        for (std::uint64_t r = 0; r < rows; ++r) {
          for (std::uint64_t col = 0; col < kN; ++col) {
            ASSERT_EQ(batch_y[(r * kN) + col], solo_outputs[r][col])
                << "Mismatch at row " << r << " col " << col << " batch_rows " << rows;
          }
        }
      }
    }
  }

  // Also test multi-split K (K=256, splits=2) with kMul1, bits=4.
  {
    constexpr std::uint64_t kK256 = 256;
    const auto fix256 = CreateRandomTrellis(9999, kK256, kN, 4, format::Codebook::kMul1);
    std::vector<std::uint16_t> x256(128 * kK256);
    for (std::size_t i = 0; i < x256.size(); ++i) {
      x256[i] = ref::F32ToF16(x_dist(rng));
    }

    std::vector<float> solo0(kN);
    ASSERT_TRUE(exl3::EvaluateRowInvariantExl3Linear(fix256.format, fix256.matrix(),
                                                     std::span(x256.data(), kK256), 1, solo0));

    for (const std::uint64_t rows : kBatchSizes) {
      std::vector<float> batch(rows * kN);
      ASSERT_TRUE(exl3::EvaluateRowInvariantExl3Linear(
          fix256.format, fix256.matrix(), std::span(x256.data(), rows * kK256), rows, batch));
      for (std::uint64_t col = 0; col < kN; ++col) {
        EXPECT_EQ(batch[col], solo0[col]) << "K=256 batch_rows " << rows << " col " << col;
      }
    }
  }
}

TEST(DecodeExl3Test, GroupedMixedWidthExl3MoeBitExactAndRowInvariant) {
  constexpr std::uint64_t kHIn = 128;
  constexpr std::uint64_t kInter = 128;
  constexpr std::uint64_t kHOut = 128;
  constexpr std::uint64_t kNumExperts = 5;
  constexpr std::uint64_t kTopK = 2;
  constexpr std::uint64_t kMaxRows = 16;

  // Build heterogeneous mixed-width experts covering bitrates {2, 3, 4, 6, 8} and all 3 codebooks.
  struct ExpertSpec {
    std::uint8_t gate_bits;
    format::Codebook gate_cb;
    std::uint8_t up_bits;
    format::Codebook up_cb;
    std::uint8_t down_bits;
    format::Codebook down_cb;
  };
  constexpr std::array<ExpertSpec, 5> kSpecs = {{
      {.gate_bits = 2,
       .gate_cb = format::Codebook::kMcg,
       .up_bits = 2,
       .up_cb = format::Codebook::k3Inst,
       .down_bits = 3,
       .down_cb = format::Codebook::kMul1},
      {.gate_bits = 3,
       .gate_cb = format::Codebook::k3Inst,
       .up_bits = 4,
       .up_cb = format::Codebook::kMul1,
       .down_bits = 2,
       .down_cb = format::Codebook::kMcg},
      {.gate_bits = 4,
       .gate_cb = format::Codebook::kMul1,
       .up_bits = 6,
       .up_cb = format::Codebook::kMcg,
       .down_bits = 4,
       .down_cb = format::Codebook::k3Inst},
      {.gate_bits = 6,
       .gate_cb = format::Codebook::kMcg,
       .up_bits = 8,
       .up_cb = format::Codebook::k3Inst,
       .down_bits = 6,
       .down_cb = format::Codebook::kMul1},
      {.gate_bits = 8,
       .gate_cb = format::Codebook::k3Inst,
       .up_bits = 3,
       .up_cb = format::Codebook::kMcg,
       .down_bits = 8,
       .down_cb = format::Codebook::kMul1},
  }};

  std::vector<TrellisFixture> gate_fixtures;
  std::vector<TrellisFixture> up_fixtures;
  std::vector<TrellisFixture> down_fixtures;
  std::vector<exl3::Exl3ExpertWeights> experts(kNumExperts);

  for (std::size_t e = 0; e < kNumExperts; ++e) {
    const auto& spec = kSpecs[e];
    gate_fixtures.push_back(
        CreateRandomTrellis(100ULL + e, kHIn, kInter, spec.gate_bits, spec.gate_cb));
    up_fixtures.push_back(CreateRandomTrellis(200ULL + e, kHIn, kInter, spec.up_bits, spec.up_cb));
    down_fixtures.push_back(
        CreateRandomTrellis(300ULL + e, kInter, kHOut, spec.down_bits, spec.down_cb));

    experts[e].gate = {.format = gate_fixtures.back().format,
                       .matrix = gate_fixtures.back().matrix()};
    experts[e].up = {.format = up_fixtures.back().format, .matrix = up_fixtures.back().matrix()};
    experts[e].down = {.format = down_fixtures.back().format,
                       .matrix = down_fixtures.back().matrix()};
  }

  // Inputs for 16 rows.
  std::vector<std::uint16_t> x_f16(kMaxRows * kHIn);
  std::mt19937_64 rng(777);
  std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
  for (std::size_t i = 0; i < x_f16.size(); ++i) {
    x_f16[i] = ref::F32ToF16(x_dist(rng));
  }

  std::vector<std::int32_t> expert_ids(kMaxRows * kTopK);
  std::vector<float> routing_weights(kMaxRows * kTopK);
  for (std::uint64_t r = 0; r < kMaxRows; ++r) {
    expert_ids[(r * kTopK) + 0] = static_cast<std::int32_t>(r % kNumExperts);
    expert_ids[(r * kTopK) + 1] = static_cast<std::int32_t>((r + 2) % kNumExperts);
    routing_weights[(r * kTopK) + 0] = 0.65f;
    routing_weights[(r * kTopK) + 1] = 0.35f;
  }

  // Precompute solo outputs for all rows.
  std::vector<std::vector<float>> solo_outputs(kMaxRows, std::vector<float>(kHOut));
  for (std::uint64_t r = 0; r < kMaxRows; ++r) {
    std::span<const std::uint16_t> x_row(x_f16.data() + (r * kHIn), kHIn);
    std::span<const std::int32_t> ids_row(expert_ids.data() + (r * kTopK), kTopK);
    std::span<const float> weights_row(routing_weights.data() + (r * kTopK), kTopK);
    ASSERT_TRUE(exl3::EvaluateGroupedMixedWidthExl3Moe(experts, x_row, 1, kTopK, ids_row,
                                                       weights_row, solo_outputs[r]));
  }

  // Verify bit-for-bit exact across batch sizes {1, 4, 16}.
  for (const std::uint64_t rows : {1ULL, 4ULL, 16ULL}) {
    std::vector<float> batch_out(rows * kHOut);
    std::span<const std::uint16_t> x_batch(x_f16.data(), rows * kHIn);
    std::span<const std::int32_t> ids_batch(expert_ids.data(), rows * kTopK);
    std::span<const float> weights_batch(routing_weights.data(), rows * kTopK);

    ASSERT_TRUE(exl3::EvaluateGroupedMixedWidthExl3Moe(experts, x_batch, rows, kTopK, ids_batch,
                                                       weights_batch, batch_out));

    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t c = 0; c < kHOut; ++c) {
        ASSERT_EQ(batch_out[(r * kHOut) + c], solo_outputs[r][c])
            << "MoE mismatch at row " << r << " col " << c << " batch_rows " << rows;
      }
    }
  }
}

TEST(DecodeExl3Test, RowInvariantLinearAndMoeRejectInvalidInputs) {
  constexpr std::uint64_t kK = 128;
  constexpr std::uint64_t kN = 128;
  auto fix = CreateRandomTrellis(1234, kK, kN, 4, format::Codebook::kMcg);
  std::vector<std::uint16_t> x(kK, 0x3C00);  // 1.0 in F16
  std::vector<float> y(kN, 0.0f);

  // Linear: rows bounds
  EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(fix.format, fix.matrix(), x, 0, y));
  EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(fix.format, fix.matrix(), x, 129, y));

  // Linear: size mismatch
  std::vector<std::uint16_t> x_short(kK - 1);
  EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(fix.format, fix.matrix(), x_short, 1, y));
  std::vector<float> y_short(kN - 1);
  EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(fix.format, fix.matrix(), x, 1, y_short));

  // Linear: non-transformable
  auto unaligned = fix.format;
  unaligned.shape.ne[0] = 100;
  EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(unaligned, fix.matrix(), x, 1, y));

  // Linear: invalid codebook or bits
  auto bad_cb = fix.format;
  bad_cb.params.codebook = format::Codebook::kNone;
  EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(bad_cb, fix.matrix(), x, 1, y));
  auto bad_bits = fix.format;
  bad_bits.params.k_bits = 0;
  EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(bad_bits, fix.matrix(), x, 1, y));

  // Linear: truncated matrix parts
  exl3::Matrix trunc = fix.matrix();
  trunc.codes = trunc.codes.subspan(0, trunc.codes.size() - 1);
  EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(fix.format, trunc, x, 1, y));

  // MoE error checks
  exl3::Exl3ExpertWeights exp{.gate = {.format = fix.format, .matrix = fix.matrix()},
                              .up = {.format = fix.format, .matrix = fix.matrix()},
                              .down = {.format = fix.format, .matrix = fix.matrix()}};
  std::array<exl3::Exl3ExpertWeights, 1> experts = {exp};
  std::array<std::int32_t, 1> ids = {0};
  std::array<float, 1> weights = {1.0f};

  // MoE: rows bounds
  EXPECT_FALSE(exl3::EvaluateGroupedMixedWidthExl3Moe(experts, x, 0, 1, ids, weights, y));
  EXPECT_FALSE(exl3::EvaluateGroupedMixedWidthExl3Moe(experts, x, 129, 1, ids, weights, y));

  // MoE: top_k bounds
  EXPECT_FALSE(exl3::EvaluateGroupedMixedWidthExl3Moe(experts, x, 1, 0, ids, weights, y));
  EXPECT_FALSE(exl3::EvaluateGroupedMixedWidthExl3Moe(experts, x, 1, 2, ids, weights, y));

  // MoE: expert_ids out of bounds
  std::array<std::int32_t, 1> bad_ids = {1};
  EXPECT_FALSE(exl3::EvaluateGroupedMixedWidthExl3Moe(experts, x, 1, 1, bad_ids, weights, y));
  std::array<std::int32_t, 1> neg_ids = {-1};
  EXPECT_FALSE(exl3::EvaluateGroupedMixedWidthExl3Moe(experts, x, 1, 1, neg_ids, weights, y));
}

TEST(DecodeExl3Test, HalfBitLinearEvaluationAndCodesValidation) {
  constexpr std::uint64_t kK = 128;
  constexpr std::uint64_t kN = 128;
  constexpr std::array<std::uint64_t, 4> kBatchSizes{1, 2, 7, 16};

  std::mt19937_64 rng(42);
  std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
  std::vector<std::uint16_t> x_f16(16 * kK);
  for (std::size_t i = 0; i < x_f16.size(); ++i) {
    x_f16[i] = ref::F32ToF16(x_dist(rng));
  }

  for (const std::uint8_t bits : std::array<std::uint8_t, 3>{1, 2, 3}) {
    SCOPED_TRACE(std::format("bits {}.5", bits));
    const auto fix =
        CreateRandomTrellis(5000ULL + bits, kK, kN, bits, format::Codebook::kMul1, true);

    // If codes only holds the integer-rate size (missing 16 bytes per tile), evaluation must fail.
    const std::size_t integer_codes_bytes = (kK / 16) * (kN / 16) * 32 * bits;
    auto truncated_matrix = fix.matrix();
    truncated_matrix.codes = truncated_matrix.codes.subspan(0, integer_codes_bytes);
    std::vector<float> y(kN);
    EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(fix.format, truncated_matrix,
                                                      std::span(x_f16.data(), kK), 1, y));

    // With the complete half-bit size, evaluation succeeds and matches Rows.
    std::vector<float> w_rows(kN * kK);
    exl3::Rows(fix.format, fix.matrix(), 0, kN, w_rows);

    std::vector<std::vector<float>> solo_outputs(16, std::vector<float>(kN));
    for (std::uint64_t r = 0; r < 16; ++r) {
      std::span<const std::uint16_t> x_row(x_f16.data() + (r * kK), kK);
      ASSERT_TRUE(exl3::EvaluateRowInvariantExl3Linear(fix.format, fix.matrix(), x_row, 1,
                                                       solo_outputs[r]));
      if (r == 0) {
        for (std::uint64_t col = 0; col < kN; ++col) {
          float expected = 0.0f;
          for (std::uint64_t i = 0; i < kK; ++i) {
            expected += ref::F16ToF32(x_row[i]) * w_rows[(col * kK) + i];
          }
          EXPECT_EQ(solo_outputs[0][col], expected) << "col " << col;
        }
      }
    }

    // Row-invariance across batch sizes.
    for (const std::uint64_t rows : kBatchSizes) {
      std::vector<float> batch_y(rows * kN);
      std::span<const std::uint16_t> x_batch(x_f16.data(), rows * kK);
      ASSERT_TRUE(
          exl3::EvaluateRowInvariantExl3Linear(fix.format, fix.matrix(), x_batch, rows, batch_y));
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t col = 0; col < kN; ++col) {
          ASSERT_EQ(batch_y[(r * kN) + col], solo_outputs[r][col])
              << "Mismatch at row " << r << " col " << col << " batch_rows " << rows;
        }
      }
    }
  }

  // Reject uncompiled half_bit rates (bits > 3) and non-mul1 codebooks.
  for (const std::uint8_t bad_bits : std::array<std::uint8_t, 2>{4, 8}) {
    auto bad_half =
        CreateRandomTrellis(5000ULL + bad_bits, kK, kN, bad_bits, format::Codebook::kMul1, true);
    EXPECT_FALSE(format::Validate(bad_half.format).has_value());
    std::vector<float> y(kN);
    EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(bad_half.format, bad_half.matrix(),
                                                      std::span(x_f16.data(), kK), 1, y));
  }
  for (const auto bad_cb : {format::Codebook::k3Inst, format::Codebook::kMcg}) {
    auto bad_half = CreateRandomTrellis(5100ULL, kK, kN, 2, bad_cb, true);
    EXPECT_FALSE(format::Validate(bad_half.format).has_value());
    std::vector<float> y(kN);
    EXPECT_FALSE(exl3::EvaluateRowInvariantExl3Linear(bad_half.format, bad_half.matrix(),
                                                      std::span(x_f16.data(), kK), 1, y));
  }
}

// DevThresh's affine tiles rule (affine_tiles.h): row-blind for the
// row-invariant declarations, by measured row counts for the `.rows` ones;
// F11-2d's prepared-input rule by rows.
TEST(DecodeAffineTilesTest, RowBlindRuleIgnoresRowsAndByRowsFollowsTheMeasuredCells) {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  for (const auto& d : decode::kAffineTilesData) {
    SCOPED_TRACE(std::format("sm_{} groups {} offset {} kind {}", d.arch, d.groups, d.offset,
                             static_cast<int>(d.kind)));
    const int sms = d.arch == 121 ? 48 : 80;
    for (const std::uint64_t codes : {kMiB, 4 * kMiB, 20 * kMiB, 32 * kMiB, 224 * kMiB}) {
      const bool blind =
          decode::AffineTilesRule(d.arch, sms, d.groups, d.offset, d.kind, codes, 1, false);
      for (std::uint32_t rows = 1; rows <= decode::kMaxVectorRows; ++rows) {
        // A verify plan's choice is the same at every row count, and a
        // one-row step's is the same under either rule.
        EXPECT_EQ(
            decode::AffineTilesRule(d.arch, sms, d.groups, d.offset, d.kind, codes, rows, false),
            blind);
        const bool by_rows =
            decode::AffineTilesRule(d.arch, sms, d.groups, d.offset, d.kind, codes, rows, true);
        if (rows == 1) EXPECT_EQ(by_rows, blind);
        // The row-blind rule is the strictest: where it takes the tiles, so
        // does every row count.
        if (blind) EXPECT_TRUE(by_rows) << rows;
        // Between measured row counts both neighbours' thresholds hold.
        const auto at = [&](std::uint32_t r) {
          return decode::AffineTilesRule(d.arch, sms, d.groups, d.offset, d.kind, codes, r, true);
        };
        const auto prepared_at = [&](std::uint32_t r) {
          return decode::AffinePreparedRule(d.arch, sms, d.groups, d.offset, d.kind, codes, r);
        };
        if (by_rows) EXPECT_TRUE(at(std::bit_floor(rows)) && at(std::bit_ceil(rows))) << rows;
        // Between 8 and 16 rows both neighbours' thresholds hold (1 to 8 may
        // have their own measurement, XM8b).
        if (rows > 8 && rows < 16 && prepared_at(rows))
          EXPECT_TRUE(prepared_at(8) && prepared_at(16)) << rows;
      }
      EXPECT_FALSE(
          decode::AffineTilesRule(d.arch, sms, d.groups, d.offset, d.kind, codes, 0, true));
      EXPECT_FALSE(decode::AffineTilesRule(d.arch, sms, d.groups, d.offset, d.kind, codes,
                                           decode::kMaxVectorRows + 1, true));
      EXPECT_FALSE(decode::AffinePreparedRule(d.arch, sms, d.groups, d.offset, d.kind, codes, 0));
      EXPECT_FALSE(decode::AffinePreparedRule(d.arch, sms, d.groups, d.offset, d.kind, codes,
                                              decode::kMaxVectorRows + 1));
    }
  }
  using decode::AffineTilesKind;
  // GB10 GLUs of one input, groups of 128: F32 at one row at every size, the
  // tiles from 2 rows at the smallest measured GLU (4 MiB), F32 below it;
  // an act-order GLU of two gathered inputs the same (F11-2d).
  for (const auto kind : {AffineTilesKind::kGlu, AffineTilesKind::kGlu2}) {
    EXPECT_FALSE(decode::AffineTilesRule(121, 48, 1, false, kind, 224 * kMiB, 1, true));
    EXPECT_TRUE(decode::AffineTilesRule(121, 48, 1, false, kind, 4 * kMiB, 2, true));
    EXPECT_FALSE(decode::AffineTilesRule(121, 48, 1, false, kind, 3 * kMiB, 2, true));
    EXPECT_FALSE(decode::AffineTilesRule(121, 48, 1, false, kind, 224 * kMiB, 2, false));
    // Groups-1 one-input GLU prepares from 2 rows; act-order GLU (kGlu2) prepares from 4 rows.
    if (kind == AffineTilesKind::kGlu) {
      EXPECT_TRUE(decode::AffinePreparedRule(121, 48, 1, false, kind, 224 * kMiB, 2));
    } else {
      EXPECT_FALSE(decode::AffinePreparedRule(121, 48, 1, false, kind, 224 * kMiB, 2));
    }
    EXPECT_TRUE(decode::AffinePreparedRule(121, 48, 1, false, kind, 224 * kMiB, 8));
    EXPECT_TRUE(decode::AffinePreparedRule(121, 48, 1, false, kind, 224 * kMiB, 16));
    // Rows 9-15 keep F11-2d's values (not measured end to end): own input.
    for (const std::uint32_t rows : {9U, 12U, 15U})
      EXPECT_FALSE(decode::AffinePreparedRule(121, 48, 1, false, kind, 224 * kMiB, rows));
  }
  // A plain product: the row-blind rule from Llama 3.3 70B's q_proj (32 MiB),
  // F32 below it; the input prepared once at 4 rows from that size.
  EXPECT_TRUE(
      decode::AffineTilesRule(121, 48, 1, false, AffineTilesKind::kPlain, 32 * kMiB, 1, false));
  EXPECT_FALSE(
      decode::AffineTilesRule(121, 48, 1, false, AffineTilesKind::kPlain, 30 * kMiB, 16, false));
  EXPECT_TRUE(decode::AffinePreparedRule(121, 48, 1, false, AffineTilesKind::kPlain, 32 * kMiB, 4));
  EXPECT_FALSE(decode::AffinePreparedRule(121, 48, 1, false, AffineTilesKind::kPlain, 4 * kMiB, 4));
  // XM8b: the groups-1 plain form's own per-row values at rows 1-8 (GB10), and
  // F11-2d's (5 KiB an SM) at 9-16.
  {
    const std::uint64_t sm = 48;
    const auto plain = [&](std::uint64_t kib, std::uint32_t rows) {
      return decode::AffinePreparedRule(121, 48, 1, false, AffineTilesKind::kPlain, kib * 1024 * sm,
                                        rows);
    };
    EXPECT_FALSE(plain(1U << 20, 1));
    EXPECT_TRUE(plain(2389, 2));
    EXPECT_FALSE(plain(2388, 2));
    EXPECT_TRUE(plain(682, 4));
    EXPECT_FALSE(plain(681, 4));
    EXPECT_TRUE(plain(2389, 5));
    EXPECT_FALSE(plain(2388, 5));
    for (const std::uint32_t rows : {6U, 7U, 8U, 9U, 12U, 15U, 16U}) {
      EXPECT_TRUE(plain(5, rows)) << rows;
      EXPECT_FALSE(plain(4, rows)) << rows;
    }
  }
  // XM8b: sm_86 (80 SMs) keeps F11-2d's groups-1 plain values, expanded per
  // row (no end-to-end A/B there): 1433 KiB an SM at rows 1, 3 and 4, 12 at
  // 2, never at 5-8, 3 at 16.
  {
    const std::uint64_t sm = 80;
    const auto plain = [&](std::uint64_t kib, std::uint32_t rows) {
      return decode::AffinePreparedRule(86, 80, 1, false, AffineTilesKind::kPlain, kib * 1024 * sm,
                                        rows);
    };
    for (const std::uint32_t rows : {1U, 3U, 4U}) {
      EXPECT_TRUE(plain(1433, rows)) << rows;
      EXPECT_FALSE(plain(1432, rows)) << rows;
    }
    EXPECT_TRUE(plain(12, 2));
    EXPECT_FALSE(plain(11, 2));
    for (const std::uint32_t rows : {5U, 6U, 7U, 8U}) EXPECT_FALSE(plain(1U << 20, rows)) << rows;
    EXPECT_TRUE(plain(3, 16));
    EXPECT_FALSE(plain(2, 16));
  }
  // XM8b: MLX's forms (groups 2 and 4) keep the input form F11-2d measured at
  // rows 4 and 8 (the larger of both neighbours between), since the per-row
  // re-measurement showed no 1.05x win end to end (Qwen3.8 Flash Next MLX, g32,
  // C4/C8 0.994-0.995 of main with it): groups 4 plain, 5-8 rows from 426 KiB
  // an SM, 4 rows from 170.
  {
    const std::uint64_t sm = 48;
    for (const std::uint32_t rows : {5U, 6U, 7U, 8U}) {
      EXPECT_TRUE(decode::AffinePreparedRule(121, 48, 4, true, AffineTilesKind::kPlain,
                                             426 * 1024 * sm, rows));
      EXPECT_FALSE(decode::AffinePreparedRule(121, 48, 4, true, AffineTilesKind::kPlain,
                                              425 * 1024 * sm, rows));
    }
    EXPECT_TRUE(
        decode::AffinePreparedRule(121, 48, 4, true, AffineTilesKind::kPlain, 170 * 1024 * sm, 4));
    EXPECT_FALSE(
        decode::AffinePreparedRule(121, 48, 4, true, AffineTilesKind::kPlain, 169 * 1024 * sm, 4));
  }
  // F16e-E4B-CT-SPEED: groups = 4, offset = false (symmetric group-32 W4A16) on
  // sm_121 (48 SMs) and sm_86 (80 SMs), including the long-K (K >= 8192) plain rule.
  {
    const std::uint64_t sm = 48;
    // GLU: F32 at 1 row, tiles from 533 KiB/SM at 2 rows and 85 KiB/SM at 4-16 rows.
    EXPECT_FALSE(
        decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kGlu, 224 * kMiB, 1, true));
    EXPECT_TRUE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kGlu, 533 * 1024 * sm,
                                        2, true));
    EXPECT_FALSE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kGlu, 532 * 1024 * sm,
                                         2, true));
    EXPECT_TRUE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kGlu, 85 * 1024 * sm, 4,
                                        true));
    EXPECT_FALSE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kGlu, 84 * 1024 * sm,
                                         4, true));
    // Short-K plain: 682 KiB/SM at 1-2 rows, 128 KiB/SM at 4 rows, 21 at 8 rows, 32 at 16 rows.
    EXPECT_TRUE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kPlain, 128 * 1024 * sm,
                                        4, true, 2560));
    EXPECT_FALSE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kPlain,
                                         127 * 1024 * sm, 4, true, 2560));
    EXPECT_FALSE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kPlain,
                                         266 * 1024 * sm, 2, true, 2560));
    // Long-K plain (K >= 8192): 85 KiB/SM at 1-2 rows (row-blind and by-rows agree at 1 row).
    EXPECT_TRUE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kPlain, 85 * 1024 * sm,
                                        1, true, 10240));
    EXPECT_TRUE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kPlain, 85 * 1024 * sm,
                                        1, false, 10240));
    EXPECT_TRUE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kPlain, 85 * 1024 * sm,
                                        2, true, 10240));
    EXPECT_FALSE(decode::AffineTilesRule(121, 48, 4, false, AffineTilesKind::kPlain, 84 * 1024 * sm,
                                         2, true, 10240));
    // sm_86 (80 SMs): plain 409/256/160/160/25, GLU never/76/51/51/51.
    const std::uint64_t sm86 = 80;
    EXPECT_TRUE(decode::AffineTilesRule(86, 80, 4, false, AffineTilesKind::kPlain,
                                        160 * 1024 * sm86, 4, true));
    EXPECT_FALSE(decode::AffineTilesRule(86, 80, 4, false, AffineTilesKind::kPlain,
                                         159 * 1024 * sm86, 4, true));
    EXPECT_TRUE(decode::AffineTilesRule(86, 80, 4, false, AffineTilesKind::kGlu, 76 * 1024 * sm86,
                                        2, true));
    EXPECT_FALSE(decode::AffineTilesRule(86, 80, 4, false, AffineTilesKind::kGlu, 75 * 1024 * sm86,
                                         2, true));
  }
  // An unmeasured form keeps F32 and each block's own input: zero points at
  // groups of 64, MLX's offset form at groups of 128.
  EXPECT_FALSE(
      decode::AffineTilesRule(121, 48, 2, false, AffineTilesKind::kPlain, 224 * kMiB, 16, true));
  EXPECT_FALSE(
      decode::AffineTilesRule(121, 48, 1, true, AffineTilesKind::kPlain, 224 * kMiB, 16, true));
  EXPECT_FALSE(
      decode::AffinePreparedRule(121, 48, 1, true, AffineTilesKind::kPlain, 224 * kMiB, 4));
  // A device without a table keeps F32 (sm_89, sm_120, sm_90), and no SMs.
  for (const int arch : {89, 120, 90})
    EXPECT_FALSE(decode::AffineTilesRule(arch, 128, 1, false, AffineTilesKind::kPlain, 224 * kMiB,
                                         16, true));
  EXPECT_FALSE(
      decode::AffineTilesRule(121, 0, 1, false, AffineTilesKind::kPlain, 224 * kMiB, 16, true));
}

}  // namespace
