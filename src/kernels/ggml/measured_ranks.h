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
#include "execution/registry.h"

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
// llmp.conv1d.gemm's measured gates (capabilities.cc AcceptsConv1dGemm), per
// device architecture: at least min_tiles_per_sm 64 x 128 output tiles an SM,
// a receptive field F = (IC/g) · K of at most max_field, at most
// max_group_outputs output channels a group, and at least min_group_inputs
// input channels a group. A device not listed runs the decomposition (and
// llmp.conv1d.direct where it is admitted). DevThresh
// (docs/experiments/m35-devthresh/README.md, medians of 3 passes of
// media_ops_gpu_test's timing cases): the GEMM runs only where it ran at
// least 1.05 times the speed of the path it replaces (the decomposition,
// or the direct kernel where that is admitted) on every timed shape.
//  - sm_121 (GB10, 48 SMs): any tile count, fields to 896. Every admitted
//    shape to field 896 ran at 0.17 to 0.53 of the decomposition (and 0.82
//    of the direct kernel or less), including the small dense ones below
//    P6a-1's two tiles an SM; from field 1,792 no tile count separates
//    wins from ties (Qwen3-TTS's C768 K7, 5.2 tiles an SM, 1.02; the 7,168
//    field at 5.5, 1.06; Whisper's conv2, 5.0, 0.88), so they keep the
//    decomposition.
//  - sm_86 (RTX 3080 Ti, 80 SMs): any tile count, fields to 896, at most
//    384 outputs and at least 32 inputs a group. cuBLAS's F32 GEMMs beat
//    the implicit GEMM at every field from 1,792 whatever the tiles (1.18
//    to 1.71 of the decomposition, 56 to 304 tiles), and tied it at
//    Whisper's IC 128 OC 1,280 K 3 (0.98 to 1.02); every other field to 896
//    ran at 0.11 to 0.60 of it. At 16 inputs a group (C16 K7) the direct
//    kernel tied it (1.00).
struct ConvGemmGate {
  std::uint32_t arch = 0;
  std::uint64_t min_tiles_per_sm = 0;
  std::uint64_t max_field = 0;
  std::uint64_t max_group_outputs = UINT64_MAX;
  std::uint64_t min_group_inputs = 16;
};
inline constexpr std::array kConvGemmGates{
    ConvGemmGate{.arch = 121, .min_tiles_per_sm = 0, .max_field = 896},
    // P6c-SPEED (spark, media_ops_gpu_test): after 128-thread 8x8 tiling and
    // hoisting integer divmod out of ConvGemmKernel's inner loop:
    //  - <= 256 outputs/group and >= 1 tile/SM beat the decomposition up to F 3840
    //    (e.g. Kokoro C256 K7 0.92x, C128 K11 / C256 K11 ~0.35-0.55x);
    //  - any output width with >= 3 tiles/SM (>= 144 tiles on GB10) beats the
    //    decomposition up to F 7168 (sweep C512 K5 T2000..4800 0.62-0.83x,
    //    whisper conv2 0.73x, qwen3-tts res C768 K7 0.80x, IC1024 OC1536 K7
    //    T656..1312 0.79-0.84x), while low-tile wide shapes (C512 K5 T1024 or
    //    smaller, <= 72 tiles) keep the decomposition.
    ConvGemmGate{.arch = 121, .min_tiles_per_sm = 1, .max_field = 3840, .max_group_outputs = 256},
    ConvGemmGate{.arch = 121, .min_tiles_per_sm = 3, .max_field = 7168},
    ConvGemmGate{.arch = 86,
                 .min_tiles_per_sm = 0,
                 .max_field = 896,
                 .max_group_outputs = 384,
                 .min_group_inputs = 32},
};
inline constexpr ConvGemmGate kDefaultConvGemmGate{
    .arch = 80,
    .min_tiles_per_sm = 0,
    .max_field = 896,
    .max_group_outputs = 384,
    .min_group_inputs = 32,
};
constexpr const ConvGemmGate* ConvGemmGateFor(std::uint32_t arch) {
  for (const auto& gate : kConvGemmGates)
    if (gate.arch == arch) return &gate;
  if (arch >= 120) return &kConvGemmGates[0];
  if (arch >= 80) return &kDefaultConvGemmGate;
  return nullptr;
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
inline execution::FusionRank VecQGluRow(
    format::Encoding encoding, std::uint64_t rows_min, std::uint64_t rows_max,
    std::uint64_t fused_ns, std::uint64_t decomposition_ns, std::uint64_t outputs_min = 0,
    std::string_view device_class = "sm_121",
    std::string_view provenance = "docs/experiments/vecq-columns/README.md") {
  return {.device_class = std::string(device_class),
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
          .provenance = std::string(provenance)};
}
// The same rule on the RTX 3080 Ti (sm_86; DevThresh, docs/experiments/
// m35-devthresh/README.md: llmp_vecq_bench --sweep at the same two shapes),
// for the encodings whose decomposition takes GGML's MMVQ there
// (MeasuredMmvqRanks' sm_86 rows): the decomposition was more than 5%
// faster on both shapes at 2 to 8 columns for every one (fused / decomposed
// 1.10 to 1.36 at the narrowest), so the fusion keeps one column only. The
// times are the narrowest gap's; one sweep, not eight runs.
inline execution::FusionRank VecQGluRowSm86(format::Encoding encoding, std::uint64_t fused_ns,
                                            std::uint64_t decomposition_ns) {
  auto row = VecQGluRow(encoding, 2, 8, fused_ns, decomposition_ns, 0, "sm_86",
                        "docs/experiments/m35-devthresh/README.md");
  row.samples = 1;
  return row;
}
inline std::vector<execution::FusionRank> MeasuredFusionRanks() {
  using format::Encoding;
  constexpr std::uint64_t kWide = 8192;
  return {
      // Wide Q4_K and Q5_K GLU (outputs >= 8192) beat decomposed MMVQ+SwiGLU
      // on GB10 via VecQMmaKernel (Q4_K through 8 rows: 472.68 us vs 475.37 us
      // before SwiGLU on 5120x17408; narrower outputs still split via the
      // general rows below).
      VecQGluRow(Encoding::kQ4_K, 5, 8, 472680, 475370, kWide),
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
      VecQGluRowSm86(Encoding::kQ4_0, 59570, 45290),
      VecQGluRowSm86(Encoding::kQ4_1, 60700, 48720),
      VecQGluRowSm86(Encoding::kQ5_0, 71900, 52910),
      VecQGluRowSm86(Encoding::kQ5_1, 72110, 56430),
      // Q4_K, Q5_K and Q6_K dense GLU on sm_86 now use VecQMmaKernel (variant 16),
      // beating 2x MMVQ + SwiGLU across 2..8 rows; Q8_0 uses unpredicated P=4
      // warp-rows (variant 8), beating 2x MMVQ + SwiGLU through 4 rows.
      VecQGluRow(Encoding::kQ8_0, 5, 8, 71650, 52740, 0, "sm_86",
                 "docs/experiments/m35-devthresh/README.md"),
      VecQGluRowSm86(Encoding::kIQ4_NL, 42420, 31650),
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
// Capability and SM-budget tiers for MeasuredMmvqRanks (never SKU/arch
// whitelists; calibrated via DevThresh, docs/experiments/m35-devthresh/README.md):
//  - Compact tier (1..64 SMs with kInt8Mma; calibrated on GB10, 48 SMs):
//    Q4_0 4..8, Q4_1 6..8, Q5_0/Q5_1/Q8_0 5..8, Q6_K 2..8, IQ4_NL 4..8, plus
//    C4+ (17..32) speculative verify of K-quants on 8-row-chunked prepared MMVQ.
//  - Wide tier (>= 65 SMs with kInt8Mma; calibrated on RTX 3080 Ti, 80 SMs,
//    and inherited by RTX 4080 76 SMs, RTX 3090/4090/5090, and future wide GPUs):
//    Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL 2..8, Q8_0 5..8; Q4_K/Q5_K/Q6_K stay on
//    llmp.vecq.dense (VecQMmaKernel) across 2..8 rows.
struct MmvqTier {
  std::uint32_t min_features = 0;
  std::uint32_t min_multiprocessors = 0;
  std::uint32_t max_multiprocessors = 0;
};
inline constexpr MmvqTier kMmvqCompactTier{
    .min_features = execution::kInt8Mma,
    .min_multiprocessors = 1,
    .max_multiprocessors = 64,
};
inline constexpr MmvqTier kMmvqWideTier{
    .min_features = execution::kInt8Mma,
    .min_multiprocessors = 65,
    .max_multiprocessors = 0,
};
struct MmvqDevice {
  std::string_view device_class, device_model;
  std::uint32_t arch, multiprocessors;
};
inline constexpr MmvqDevice kMmvqGb10{"sm_121", "NVIDIA GB10", 121, 48};
inline void AddMmvqRows(std::vector<execution::DeviceMeasuredRank>& out, format::Encoding encoding,
                        std::uint64_t rows_min, std::uint64_t rows_max,
                        const MmvqTier& tier = kMmvqCompactTier) {
  for (const std::string_view name : {"ggml.mul_mat.mmvq", "llmp.mmvq.prepared"}) {
    // Retire only the dense F32-input Q8_0 rank: v0.9.0 activation
    // requantization fails existing quality gates. Already-prepared Q8_1
    // products keep their measured rank; no new timing is inferred here.
    if (encoding == format::Encoding::kQ8_0 && name == "ggml.mul_mat.mmvq") continue;
    out.push_back({.min_features = tier.min_features,
                   .min_multiprocessors = tier.min_multiprocessors,
                   .max_multiprocessors = tier.max_multiprocessors,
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
  // Q4_K and Q5_K at 2..8 rows use llmp.vecq.dense (VecQMmaKernel on wide shapes).
  AddMmvqRows(out, format::Encoding::kQ6_K, 2, 8);
  // Keep C4+ (17..32) speculative verify of K-quants on compact GPUs on
  // 8-row-chunked dp4a prepared MMVQ; 9..16 rows use single-pass
  // llmp.vecq.dense / llmp.vecq.glu (VecQMmaKernel / VecQMmaQ6KKernel / block r1 w4 p16).
  for (const auto encoding :
       {format::Encoding::kQ4_K, format::Encoding::kQ5_K, format::Encoding::kQ6_K}) {
    out.push_back({.min_features = kMmvqCompactTier.min_features,
                   .min_multiprocessors = kMmvqCompactTier.min_multiprocessors,
                   .max_multiprocessors = kMmvqCompactTier.max_multiprocessors,
                   .op = ir::Primitive(ir::Op::kMatMul),
                   .encoding = encoding,
                   .layout = format::Layout::kGgmlBlocks,
                   .rows_min = 17,
                   .rows_max = 32,
                   .implementation = "llmp.mmvq.prepared",
                   .rank = 0,
                   .params = {}});
  }
  AddMmvqRows(out, format::Encoding::kIQ4_NL, 4, 8);
  // Q4_K, Q5_K and Q6_K on wide GPUs use VecQMmaKernel (variant 16) /
  // unpredicated warp r2 w4 p4 (variant 8) + VecQSiblings, beating
  // llmp.mmvq.prepared across 2..8 rows (Q8_0 beats or matches through 4 rows
  // and hands off at 5..8).
  for (const auto encoding :
       {format::Encoding::kQ4_0, format::Encoding::kQ4_1, format::Encoding::kQ5_0,
        format::Encoding::kQ5_1, format::Encoding::kIQ4_NL})
    AddMmvqRows(out, encoding, 2, 8, kMmvqWideTier);
  AddMmvqRows(out, format::Encoding::kQ8_0, 5, 8, kMmvqWideTier);
  return out;
}

// GGML's routed MMVQ (ggml.mul_mat_id.mmvq, over the F32 input) ahead of
// llmp.vecq.experts for the GB10's selected-expert products of these
// encodings, weight shapes (k x n a product; a stacked gate_up's n is 2F)
// and row counts, end to end: no Q8_1 preparation takes them there
// (planner/fusions.cc RoutedMeasuredIncumbent). Every other routed product
// that numerical evidence grants the preparation keeps llmp.vecq.experts.
// XM7 (docs/experiments/m35-xm7/README.md, prereg-speed-landing.json) + M3.7 W6:
//  - Q4_K 2816 x 1408 (Gemma 4 26B-A4B's gate_up), rows 2-4: at 2..4 rows
//    GGML's MMVQ stays incumbent; at 5..8 rows (C=2 verify, rows=8),
//    llmp.vecq.experts measured +11.38% faster end-to-end on GB10
//    (103.35 -> 115.11 tok/s, w6-mtp-rmax4-ab2) once Q8_0 dense products
//    stopped taking the 2-pass I16/vector path at rows=8.
struct RoutedMmvqCell {
  format::Encoding encoding;
  std::uint64_t k, n, rows_min, rows_max;
};
inline constexpr std::array kRoutedMmvqGb10{
    RoutedMmvqCell{format::Encoding::kQ4_K, 2816, 1408, 2, 4},
};
inline std::vector<execution::DeviceMeasuredRank> MeasuredRoutedMmvqRanks() {
  std::vector<execution::DeviceMeasuredRank> out;
  out.reserve(kRoutedMmvqGb10.size());
  for (const auto& cell : kRoutedMmvqGb10)
    out.push_back({.device_class = std::string(kMmvqGb10.device_class),
                   .device_model = std::string(kMmvqGb10.device_model),
                   .arch = kMmvqGb10.arch,
                   .multiprocessors = kMmvqGb10.multiprocessors,
                   .op = ir::Primitive(ir::Op::kMatMulId),
                   .encoding = cell.encoding,
                   .layout = format::Layout::kGgmlBlocks,
                   .rows_min = cell.rows_min,
                   .rows_max = cell.rows_max,
                   .k = cell.k,
                   .n = cell.n,
                   .implementation = "ggml.mul_mat_id.mmvq",
                   .rank = 0,
                   .params = {}});
  return out;
}

// The backend owns these measurements; unrelated registries do not inherit them.
inline execution::RankData MeasuredRanks() {
  // The remaining exact NVFP4 row from docs/experiments/decode-ladder-r6.md,
  // then MeasuredMmvqRanks' bands and MeasuredRoutedMmvqRanks' cells. The historical MXFP8 v2 row
  // is retired: scale-layout-aware v3 changes device loads and has no fresh rank.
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
  for (auto& row : MeasuredRoutedMmvqRanks()) data.records.push_back(std::move(row));
  data.fusions = MeasuredFusionRanks();
  return data;
}
}  // namespace llmp::kernels::ggml
#endif  // LLMP_KERNELS_GGML_MEASURED_RANKS_H_
