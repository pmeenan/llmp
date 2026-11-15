// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_GGML_MEASURED_RANKS_H_
#define LLMP_KERNELS_GGML_MEASURED_RANKS_H_

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "execution/rank_data.h"

namespace llmp::kernels::ggml {

// llmp.conv1d.direct's measured gate on the GB10 (capabilities.cc
// AcceptsConv1dDirect): the largest receptive field F = (IC/g) · K at or
// below which every timed shape ran within 1.1 times the decomposition's
// GEMMs (docs/experiments/m35-media-ops/README.md: 0.97 at F 224, 4.64 at
// F 240; the rule pre-registered before the run).
inline constexpr std::uint64_t kConv1dDirectField = 224;
// Its second domain: a group's outputs below the GEMM's 16 (one thread an
// output still beats the per-tap products there) up to F 896, the widest
// timed (P6a-1, docs/experiments/m35-p6a-qwen3-tts: the codec's last 96 -> 1
// K 7 convolution at 0.05 of the decomposition, Kokoro's conv_post 0.88).
inline constexpr std::uint64_t kConv1dDirectNarrowField = 896;
// llmp.conv1d.gemm's measured gate on the GB10 (capabilities.cc
// AcceptsConv1dGemm; P6a-1's timing, media_ops_gpu_test): at least this many
// 64 x 128 output tiles, two a streaming multiprocessor. Below it cuBLAS's
// per-tap GEMMs won (Kokoro's text C512 K5 T 200: 16 tiles, 2.31 times the
// decomposition; the codec's pre-convolution, 72 tiles, 1.12; run p6a1-gemm2);
// from 240 tiles up every timed shape ran within 1.0 of it (0.17 to 0.99).
inline constexpr std::uint64_t kConvGemmMinTiles = 96;

// Measured sm_121 F32 qualification (image-tiled-conv quality/cost01):
// group repeated operations by exact W,H,Cin,Cout with batch=1. These are
// evidence entries, not model geometry limits. In particular, rows=W*H*N
// alone must not admit a differently shaped image or batch. Other shapes
// retain direct convolution unless the caller supplies explicit tuning.
constexpr bool IsQualifiedSpatialTiledShape(std::uint64_t w, std::uint64_t h, std::uint64_t cin,
                                            std::uint64_t cout) {
  constexpr std::array<std::array<std::uint64_t, 4>, 13> qualified{{
      {64, 64, 64, 1152},
      {64, 64, 1152, 1152},
      {128, 128, 1152, 1152},
      {256, 256, 576, 576},
      {256, 256, 1152, 576},
      {256, 256, 1152, 1152},
      {512, 512, 288, 288},
      {512, 512, 576, 288},
      {512, 512, 576, 576},
      {1024, 1024, 144, 4},
      {1024, 1024, 144, 144},
      {1024, 1024, 288, 144},
      {1024, 1024, 288, 288},
  }};
  const std::array<std::uint64_t, 4> shape{w, h, cin, cout};
  for (const auto& entry : qualified) {
    if (entry == shape) return true;
  }
  return false;
}

// Coarse fusion rows (execution/rank_data.h FusionRank), each naming the
// report of its measurement (docs/experiments/fusion-ranks/README.md, the
// protocol). A row names its implementation's kernel version;
// tests/unit/fusion_ranks_test.cc fails when a row names an implementation
// or version this backend no longer declares.
//
// llmp.vecq's fused GLU on the GB10 against its decomposition as the
// planner plans it: two products, each by the device rows below (GGML's
// MMVQ in its band, llmp.vecq otherwise), then GGML's SwiGLU. From
// benchmarks/vecq_bench.cc --sweep (docs/experiments/vecq-columns/
// README.md: eight runs, each arm's fastest, every product over prepared
// Q8_1 rows, at K x N 4096 x 4096 and 2560 x 10240). The faster is chosen
// wherever the gap is beyond the sweep's repeat noise: a row holds the
// column counts at which the decomposition was more than 5% faster
// (execution::ClassifyFusionLatency's band) on both shapes, and its times
// are the band's narrowest gap's. Every other encoding and column count
// keeps the fusion (faster, or within 5% on a shape).
//
// The decomposition wins earlier where the GLU's outputs are wide (its n,
// the FFN width): the rows from 8,192 outputs come first, by the same rule
// over four such shapes (K x N 2048 x 8192, 2304 x 9216, 2560 x 10240 and
// 5376 x 21504: "Wide outputs" in the report), and narrower GLUs (a shared
// expert's) keep the rows after them.
inline execution::FusionRank VecQGluRow(format::Encoding encoding, std::uint64_t rows_min,
                                        std::uint64_t rows_max, std::uint64_t fused_ns,
                                        std::uint64_t decomposition_ns,
                                        std::uint64_t outputs_min = 0) {
  return {.device_class = "sm_121",
          .op = ir::Fused(ir::FusedKind::kMatMulGlu),
          .implementation = "llmp.vecq.glu",
          .version = 2,
          .encoding = encoding,
          .layout = format::Layout::kGgmlBlocks,
          .rows_min = rows_min,
          .rows_max = rows_max,
          .outputs_min = outputs_min,
          .fused_ns = fused_ns,
          .decomposition_ns = decomposition_ns,
          .samples = 8,
          .provenance = "docs/experiments/vecq-columns/README.md"};
}
inline std::vector<execution::FusionRank> MeasuredFusionRanks() {
  using format::Encoding;
  constexpr std::uint64_t kWide = 8192;
  return {
      VecQGluRow(Encoding::kQ4_K, 3, 8, 93040, 83370, kWide),
      VecQGluRow(Encoding::kQ5_K, 4, 8, 133920, 107850, kWide),
      VecQGluRow(Encoding::kQ6_K, 3, 8, 148290, 134110, kWide),
      VecQGluRow(Encoding::kQ4_0, 6, 8, 95120, 89980),
      VecQGluRow(Encoding::kQ4_1, 7, 8, 101830, 92560),
      VecQGluRow(Encoding::kQ5_0, 6, 8, 115500, 105280),
      VecQGluRow(Encoding::kQ5_1, 7, 8, 123010, 109050),
      VecQGluRow(Encoding::kQ8_0, 5, 8, 170610, 162000),
      VecQGluRow(Encoding::kQ4_K, 5, 8, 113860, 91090),
      VecQGluRow(Encoding::kQ5_K, 5, 8, 135790, 109810),
      VecQGluRow(Encoding::kQ6_K, 4, 8, 150990, 133610),
      VecQGluRow(Encoding::kIQ2_XXS, 7, 8, 306360, 289170),
      VecQGluRow(Encoding::kIQ3_XXS, 6, 8, 109840, 104140),
      VecQGluRow(Encoding::kIQ4_NL, 6, 8, 97640, 87860),
  };
}

// GGML's MMVQ ahead of llmp.vecq for the GB10's dense products of these
// encodings at these column counts (both its forms: over the F32 input, and
// over Q8_1 rows another product shares): from benchmarks/vecq_bench.cc
// --sweep (docs/experiments/vecq-columns/README.md), each band from the
// first column count at which MMVQ was more than 10% faster on both shapes
// through 8. (Q4_K's single column, MMVQ 20% faster alone, measured slower
// end to end: Gemma 4 31B's C1 decode; docs/experiments/vecq-columns.) Encodings llmp.mmvq.prepared
// does not take (the IQ2/IQ3 types, Q2_K, Q3_K, IQ4_XS, MXFP4) keep llmp.vecq, whose shared
// preparation they would otherwise lose.
inline void AddMmvqRows(std::vector<execution::DeviceMeasuredRank>& out, format::Encoding encoding,
                        std::uint64_t rows_min, std::uint64_t rows_max) {
  for (const std::string_view name : {"ggml.mul_mat.mmvq", "llmp.mmvq.prepared"}) {
    // Retire only the dense F32-input Q8_0 rank: v0.9.0 activation
    // requantization fails existing quality gates. Already-prepared Q8_1
    // products keep their measured rank; no new timing is inferred here.
    if (encoding == format::Encoding::kQ8_0 && name == "ggml.mul_mat.mmvq") continue;
    out.push_back({.device_class = "sm_121",
                   .device_model = "NVIDIA GB10",
                   .arch = 121,
                   .multiprocessors = 48,
                   .op = ir::Primitive(ir::Op::kMatMul),
                   .encoding = encoding,
                   .layout = format::Layout::kGgmlBlocks,
                   .rows_min = rows_min,
                   .rows_max = rows_max,
                   .implementation = std::string(name),
                   .rank = 0,
                   .params = {}});
  }
}
inline std::vector<execution::DeviceMeasuredRank> MeasuredMmvqRanks() {
  std::vector<execution::DeviceMeasuredRank> out;
  AddMmvqRows(out, format::Encoding::kQ4_0, 4, 8);
  AddMmvqRows(out, format::Encoding::kQ4_1, 6, 8);
  AddMmvqRows(out, format::Encoding::kQ5_0, 5, 8);
  AddMmvqRows(out, format::Encoding::kQ5_1, 5, 8);
  AddMmvqRows(out, format::Encoding::kQ8_0, 5, 8);
  AddMmvqRows(out, format::Encoding::kQ4_K, 3, 8);
  AddMmvqRows(out, format::Encoding::kQ5_K, 4, 8);
  AddMmvqRows(out, format::Encoding::kQ6_K, 2, 8);
  AddMmvqRows(out, format::Encoding::kIQ4_NL, 4, 8);
  return out;
}

// The backend owns these measurements; unrelated registries do not inherit them.
inline execution::RankData MeasuredRanks() {
  // The remaining exact NVFP4 row from docs/experiments/decode-ladder-r6.md,
  // then MeasuredMmvqRanks' bands. The historical MXFP8 v2 row is retired:
  // scale-layout-aware v3 changes device loads and has no fresh rank.
  auto data = execution::RankData{{
      {.device_class = "sm_121",
       .device_model = "NVIDIA GB10",
       .arch = 121,
       .multiprocessors = 48,
       .op = ir::Primitive(ir::Op::kGetRows),
       .encoding = format::Encoding::kNvfp4,
       .layout = format::Layout::kRowInterleaved,
       .rows_min = 16,
       .rows_max = 16,
       .k = 160,
       .n = 1048576,
       .implementation = "llmp.nvfp4.get_rows",
       .rank = 0,
       .params = {.tensor_scale = true}},
  }};
  for (auto& row : MeasuredMmvqRanks()) data.records.push_back(std::move(row));
  data.fusions = MeasuredFusionRanks();
  return data;
}
}  // namespace llmp::kernels::ggml
#endif  // LLMP_KERNELS_GGML_MEASURED_RANKS_H_
