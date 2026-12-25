// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The module's internal launch interface, vendor-free: the arguments every
// template kernel takes, and each decoder's launchers, one per template,
// which the per-encoding units (decode_*.cu) define. products.cc checks a
// product completely before it calls a launcher; a launcher only picks the
// kernel's instantiation and grid and queues it.

#ifndef LLMP_KERNELS_DECODE_LAUNCH_H_
#define LLMP_KERNELS_DECODE_LAUNCH_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <string>

#include "execution/registry.h"
#include "kernels/decode/operand.h"

namespace llmp::kernels::decode {

using Status = std::expected<void, std::string>;
using Stream = void*;  // a cudaStream_t

// The product templates (templates.cuh).
enum class Template : std::uint8_t {
  kVector,                 // decode-shaped: rows <= 16, each weight read once
  kVectorGlu,              // the same over a gate and an up weight, then a GLU
  kMatrix,                 // tiles decoded to shared memory, mma.sync
  kMatrixFma,              // the same tiles, F32 FMA
  kGrouped,                // expert tiles; MMA when supported, otherwise F32 FMA
  kRows,                   // rows gathered by index, decoded to F32
  kVectorI16,              // explicit block32 signed16 activation recipe, caller-owned scratch
  kPrepareI16,             // explicit graph activation, one launch
  kPreparedI16Product,     // explicit sealed product reading raw X and prepared payload
  kPreparedI16ProductGlu,  // fused gate+up+GLU over shared prepared I16 payload
  kDequantGemm,     // prefill: weight slices decoded to F16/BF16, then cuBLAS (F11-2a; GGML NVFP4,
                    // Q35PF)
  kDequantGemmGlu,  // prefill: fused affine gate+up+SwiGLU dense MMA pipe (F12-MLX-SPEED)
  kDequantGemmHcMix,   // prefill: fused affine hc_up + 4-stream HcMixBf16 epilogue (W13B)
  kFp8Gemm,            // declared-W8A8 block FP8 prefill: FP8 input, CUTLASS FP8 MMA (FP8P)
  kFp8GluGemm,         // the same over a GLU's output, quantized as computed (XM4)
  kFp8GemmAdd,         // the same plus a residual in the epilogue (XM4)
  kPrepareFp8Rows,     // kFp8Gemm's input quantization alone, shared by sibling products (XM1)
  kPreparedFp8Gemm,    // kFp8Gemm's GEMM over prepared rows (XM1)
  kRmsNormPrepareFp8,  // rms_norm_mul + prepare_fp8_rows in one launch (FP8-PREFILL)
  kFp4Gemm,            // declared-W4A4 NVFP4 prefill: NVFP4 input, CUTLASS FP4 MMA (NV4P)
  kFp4GluGemm,         // the same over a GLU's output, quantized as computed (NV4P)
  kFp4GemmAdd,         // the same plus a residual in the epilogue (NV4P)
  kFp4GemmRelu2,       // the same with max(d, 0)^2 epilogue (fused.mul_mat_relu2)
  kPrepareFp4Rows,     // kFp4Gemm's input quantization alone, shared by sibling products (NV4P)
  kPreparedFp4Gemm,    // kFp4Gemm's GEMM over prepared rows (NV4P)
  kRmsNormPrepareFp4,  // rms_norm_mul + prepare_fp4_rows in one launch (Q27-NV4-BF16)
  kGroupedGlu,  // kGrouped's pipe over a gate and an up weight, the GLU in its epilogue (Q35FUSE)
  kGroupedCombine,     // kGrouped's pipe with weighted scatter-add combine epilogue (M3.7 W16B)
  kVectorQ8,           // decode-shaped (rows <= 16): block-32 INT8 dp4a over Q1_0 / PQ2_0 weights
                       // (F9b-SPEED)
  kVectorGluQ8,        // fused GLU form of kVectorQ8 (F9b-SPEED)
  kPrepareQ8Rows,      // kVectorQ8's Q8_1 input quantization alone (Q1_0 / PQ2_0 shared siblings)
  kPreparedQ8Product,  // kVectorQ8's Q1_0 / PQ2_0 product over prepared Q8_1 rows
  kVectorMulti,  // decode-shaped: 2-3 sibling 4-bit affine projections sharing one input (e.g. QKV)
  kVectorAdd,    // decode-shaped (rows <= 16): kVector with register + c residual epilogue
  kVectorRelu2,  // decode-shaped (rows <= 16): kVector with register max(out, 0)^2 epilogue
  kCount
};

inline constexpr std::uint32_t kMaxVectorRows = 16;
// The most rows an NVFP4 weight's vector kernels take (either layout) in a
// plan that need not be row-invariant, by the device's measured band (F7c,
// llmp_decode_templates --case nvfp4_dense on the GB10, two sweeps of rows
// 1 to 16 over Llama 4 Scout's and Llama 3.3 70B's linears, K 5120 to
// 28672; docs/experiments/m35-f7c-llama4-nvfp4-speed): one below the
// smallest measured row from which the tiles ran at least 1.05 times as
// fast as the vector kernel with disjoint ranges on every shape of the
// weight's output class and in both sweeps, unmeasured rows keeping the
// vector kernel. The class is the weight's outputs N, which decides the
// band (K does not): from N 5120 (measured N 5120, 8192, 28672) the tiles
// won from 8 rows (6 failed once, on K 8192 N 5120 split; 7 unmeasured);
// below (measured N 1024) only at 16. A device without a measurement keeps
// kMaxVectorRows.
inline constexpr std::uint64_t kNvfp4TilesWideOutputs = 5120;
constexpr std::uint32_t Nvfp4VectorRows(std::uint32_t features, std::uint64_t outputs) {
  if ((features & execution::kBlockScaledMma) == 0U) return kMaxVectorRows;
  return outputs >= kNvfp4TilesWideOutputs ? 7U : 15U;
}
// The matrix templates' input rows: 65,535 tiles of 64 (CUDA's grid y).
inline constexpr std::uint32_t kMaxMatrixRows = 65535U * 64U;
// FITQ GEMV/MMA input rows: 65,535 tiles of 8 (CUDA's grid y).
inline constexpr std::uint32_t kMaxFitqRows = kMaxMatrixRows / 8U;

// The largest pairs-an-expert hint (the step's tokens) at which a grouped
// product's `.rows` declaration (not row-invariant) runs GroupedVectorKernel
// (templates.cuh) over `decoder` at reduction length `k` on the GB10, 0 for none (the tiles):
// Q35-C9's screen (llmp_decode_templates --case grouped_vector), a decoder only where every
// screened shape ran at least 1.05 times the tiles. Unscreened decoders keep the tiles and declare
// no `.rows` grouped form.
constexpr std::uint32_t GroupedVectorRows(DecoderId decoder, std::uint32_t k) {
  // MLX affine routed experts at 1 to 4 decode tokens: compact active-expert
  // GroupedVectorKernel / AffineGroupedVectorKernel avoids 16-row MMA padding
  // for both gate/up and down projections (K >= 64, 64-aligned).
  if (decoder == DecoderId::kAffineSplit && k >= 64U && (k % 64U) == 0U) return 4U;
  // MXFP8 routed experts (both split and scale_atoms) at 1 to 4 decode tokens:
  // warp-per-row F32 vector kernel avoids 16-row BF16 MMA tile padding.
  if (decoder == DecoderId::kMxfp8Split || decoder == DecoderId::kMxfp8Atoms) return 4U;
  // NVFP4 routed experts (both split and scale_atoms) at 1 to 8 decode tokens:
  // dedicated Nvfp4GroupedVectorKernel avoids 16-row MMA padding and early-exits
  // empty experts before touching the Operand table.
  if ((decoder == DecoderId::kNvfp4Split || decoder == DecoderId::kNvfp4Atoms) && k >= 64U &&
      (k % 64U) == 0U)
    return 8U;
  // Block-FP8 (Fp8ScaledSplit) routed experts at 1 to 8 decode tokens:
  // streaming warp-level Fp8GroupedVectorKernel avoids 16-row MMA tile padding
  // and keeps L2 clean via ld.global.cs.v4.u32 loads.
  if (decoder == DecoderId::kFp8ScaledSplit && k >= 64U && (k % 16U) == 0U) return 8U;
  // IQ1_M routed experts at 1 to 4 decode tokens: warp-per-row F32 vector
  // kernel avoids 16-row FMA tile padding (256-value GGML super-blocks).
  if (decoder == DecoderId::kIq1MBlocks && k >= 256U && (k % 256U) == 0U) return 4U;
  // BF16 routed experts at 1 to 4 decode tokens: warp-per-row F32 vector
  // kernel avoids 16-row BF16 MMA tile padding.
  if (decoder == DecoderId::kBf16Dense && k >= 64U && (k % 64U) == 0U) return 4U;
  return 0U;
}

// Whether a grouped product at 64-row tiles (more than 16 pairs an expert
// hinted) runs GroupedPipeKernel, bit for bit TileKernel's sums (Q35PF):
// form 0 the device's choice, 1 the tiles, 2 the pipe.
// Form 0 takes it for the decoders whose grouped prefill was screened
// (decode_templates --case grouped_prefill: affine split, Qwen3.6-35B-A3B's
// MLX experts; AffineSplit exactly, not its F16 form nor act-order experts,
// which RunGrouped keeps on the tiles), on the GB10; the rest
// keep the tiles.
constexpr bool PipeTaken(std::uint8_t form, bool screened_decoder, bool screened_device) {
  return form == 2 || (form == 0 && screened_device && screened_decoder);
}
// GroupedPipeKernel's blocks an expert's 64-pair tiles spread over (grid z):
// four times the mean tiles an expert (pairs / experts / 64), 1 to 32, so an
// expert with up to four times the mean pairs runs in one pass and the blocks
// past an expert's tiles end at once.
constexpr std::uint32_t GroupedPipeSplit(std::uint32_t pairs, std::uint32_t experts) {
  if (experts == 0) return 1;
  const std::uint64_t tiles = ((4ULL * pairs) + (64ULL * experts) - 1) / (64ULL * experts);
  return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(tiles, 1, 32));
}

// Compacted device tile descriptor emitted by PrepareResidentRoute for
// AffineGroupedPipeKernel: one entry per non-empty BM-row tile of an active
// expert group, aligned to 16 bytes for single uint4 read-only cache loads.
struct alignas(16) GroupedTileDesc {
  std::uint32_t group = 0;    // compacted group index in [0, groups)
  std::uint32_t m_start = 0;  // first pair index in [offsets[group], offsets[group + 1])
  std::uint32_t m_count = 0;  // pairs in this tile: min(tile_m, offsets[group + 1] - m_start)
  std::uint32_t pad = 0;
};
static_assert(sizeof(GroupedTileDesc) == 16);

// Exact worst-case number of tiles of height `tile_m` across at most `groups`
// non-empty experts totaling at most `pairs` routed pairs:
//   sum_{c < g} ceil(n_c / B) = g + sum floor((n_c - 1) / B)
//                             <= g + floor((pairs - g) / B)
//                             <= groups + floor((pairs - groups) / B).
constexpr std::uint64_t MaxGroupedTiles(std::uint64_t pairs, std::uint64_t groups,
                                        std::uint32_t tile_m) {
  if (pairs == 0 || groups == 0 || tile_m == 0) return 0;
  const std::uint64_t g = std::min(pairs, groups);
  return g + ((pairs - g) / tile_m);
}

// AffineGroupedPipeKernel tile heights and wide-M (BM=128) selection threshold:
// use BM=128 (2x4 warps, 2-stage 42-44 KiB SMEM, 2 CTAs/SM) once mean pairs per
// group reaches 48, halving weight reads for experts with 65..128 tokens
// (e.g. 512 experts x 40,960 pairs = 80 mean pairs/expert).
inline constexpr std::uint32_t kAffineGroupedPipeBM = 64;
inline constexpr std::uint32_t kAffineGroupedPipeBMWide = 128;
inline constexpr std::uint32_t kAffineGroupedPipeWideMean = 48;

constexpr std::uint32_t AffineGroupedPipeTileM(std::uint64_t pairs, std::uint64_t groups) {
  return (groups != 0 && pairs >= groups * kAffineGroupedPipeWideMean) ? kAffineGroupedPipeBMWide
                                                                       : kAffineGroupedPipeBM;
}

// The decode products' kernel for a weight the tensor-core form takes
// (4-bit affine, F11-2b; affine_tiles.h): kAuto lets the weight's shape
// decide (N, K, the format and the device, never the rows: the
// row-invariant declarations), kAutoRows the shape and the rows (the
// `.rows` declarations, not row-invariant), kTiles takes the tensor-core
// form at any shape and kF32 the F32 vector kernel (tests and benchmarks
// compare them). Every other weight has one vector kernel and ignores it.
enum class VectorPath : std::uint8_t { kAuto, kTiles, kF32, kAutoRows };

// The NVFP4 integer decode products' input encoding (nvfp4_w4a8.h, XM8c):
// int8 per 16-value block (the lossy per-alias opt-in) or the declared-W4A4
// FP4 quantization (llmp.nvfp4.gemm.cutlass's), held as int8 2 · value.
enum class W4A8Input : std::uint8_t { kInt8, kFp4 };

// Everything a template kernel reads; each uses its own fields.
struct Args {
  // The weight (a GLU's gate); kGrouped: only its k and rows, the format's,
  // which each expert's operand must have.
  Operand w;
  Operand w2;                         // a GLU's up weight
  const Operand* experts = nullptr;   // kGrouped: a device array, one per expert
  const Operand* experts2 = nullptr;  // kGroupedGlu: the up weight's, slot for slot
  std::uint32_t first = 0;            // the weight's first output row
  std::uint32_t first2 = 0;           // a GLU's up weight's
  std::uint32_t outputs = 0;          // output rows (N) computed
  std::uint32_t rows = 0;             // input rows: tokens, or kRows' ids
  const float* x = nullptr;
  const void* x_bf16 =
      nullptr;                 // kGrouped/kGroupedGlu (Q35-MLX-PF3): BF16 rows (x_stride elements)
  std::uint64_t x_stride = 0;  // elements (floats, or BF16s when x_bf16 != nullptr)
  float* y = nullptr;
  void* y_bf16 =
      nullptr;  // kGrouped/kGroupedGlu (Q35-MLX-PF3): BF16 output rows (y_stride elements)
  std::uint64_t y_stride = 0;  // elements (floats, or BF16s when y_bf16 != nullptr)
  const float* c = nullptr;    // kVectorAdd: optional F32 residual added in registers (c_stride)
  std::uint64_t c_stride = 0;
  const void* hc_normed = nullptr;  // kDequantGemmHcMix: BF16 xn [4 * outputs, rows]
  bool relu2 = false;               // kVectorRelu2: apply max(out, 0)^2 in registers before store
  // kGrouped: expert e's pairs [offsets[e], offsets[e + 1]), each reading
  // row pair_rows[p] of x into row pair_out[p] (or p) of y; pairs at or
  // past `pairs`, and rows of x or y at or past x_rows or y_rows, are
  // skipped.
  const std::int32_t* offsets = nullptr;
  const std::int32_t* pair_rows = nullptr;
  const std::int32_t* pair_out = nullptr;
  const GroupedTileDesc* tile_descs = nullptr;
  const std::uint32_t* tile_count = nullptr;
  std::uint32_t tile_m = 0;
  std::uint32_t experts_count = 0;
  std::uint32_t pairs = 0;
  std::uint32_t x_rows = 0;
  std::uint32_t y_rows = 0;
  std::uint32_t tile_rows = 0;  // kMatrix and kGrouped: 16 or 64
  // kGrouped: GroupedVectorKernel at `rows` (1 to 4) whatever the decoder's
  // screen (tests and benchmarks only; GroupedProduct::force_vector).
  bool grouped_vector = false;
  // kGrouped at 64-row tiles: GroupedPipeKernel (Q35PF) or TileKernel, by
  // PipeTaken; tests and benchmarks force one (1 the tiles, 2 the pipe).
  std::uint8_t tile_form = 0;
  // kGrouped/kGroupedGlu/kGroupedCombine (Fp8ScaledSplit): native kHwFp8 W8A8
  // Tensor-Core grouped prefill when checkpoint declares FP8 inputs.
  bool fp8_w8a8 = false;
  // kGroupedGlu (Fp8ScaledSplit + fp8_w8a8): fuse inline 128-col E4M3
  // quantization into the epilogue and emit contiguous expert-sorted
  // (a_q, a_sc) directly into `y` (skipping F32 scatter).
  bool fp8_sorted_out = false;
  // kGrouped/kGroupedCombine (Fp8ScaledSplit + fp8_w8a8): `x` already holds
  // contiguous expert-sorted (a_q, a_sc) emitted by `fp8_sorted_out`; skip
  // QuantizeFp8GroupedInputKernel and read row `m` directly without pair_rows.
  bool fp8_sorted_in = false;
  // kRows: the ids, and a flag set when one is outside the weight.
  const std::int32_t* ids = nullptr;
  std::int32_t* bad = nullptr;
  // kVectorGlu and kGroupedGlu: ir::GluKind's value and kSwiGluClamp/kSwiGluSoftcap limits.
  std::uint8_t glu = 0;
  float limit = 0.0f;
  float up_limit = 0.0f;
  // kGroupedGlu (NVFP4 ungated kRelu2): optional per-group F32 scalar scale
  // (length `experts_count`), applied after RowScale and before ReLU^2.
  const float* up_scale = nullptr;
  const float* gate_scale = nullptr;
  // kGroupedCombine: initializes F32 y [outputs, y_rows] with optional
  // combine_shared * sigmoid(combine_shared_gate) (or zero via cudaMemsetAsync),
  // then each sorted pair m maps pair_out[m] -> slot = tok * combine_used + j,
  // scales by combine_weights[slot], and issues coalesced 128 B red.add.f32
  // directly into F32 y.
  const float* combine_weights = nullptr;
  const float* combine_shared = nullptr;
  const float* combine_shared_gate = nullptr;
  std::uint32_t combine_used = 0;
  // kVectorGlu: the up weight's input rows (x_stride apart), or null for x.
  const float* x2 = nullptr;
  // kVector and kVectorGlu: the affine products' path, and a forced split-K
  // of their tensor-core form (1, 2 or 4 warps a tile, where the device's
  // shared memory and K take it; benchmarks only), 0 the device's choice.
  VectorPath vector_path = VectorPath::kAuto;
  std::uint32_t vector_split = 0;
  // kVector and kVectorGlu, the affine tensor-core form: a forced number of
  // blocks that split each tile group's K as one thread-block cluster (1 to
  // kAffineMaxCluster; 1 none; benchmarks only), 0 the device's choice
  // (F11-3: sm_90 on, by the shape's waves of blocks).
  std::uint32_t vector_cluster = 0;
  // kVector and kVectorGlu over affine weights: device scratch of at least
  // AffinePreparedBytes(k, rows, inputs) bytes (16-byte aligned) in which
  // the tensor-core form prepares its input once for all its blocks (F11-2d),
  // or null for each block to prepare it itself (the same values).
  void* prepared = nullptr;
  std::uint64_t prepared_bytes = 0;
  // A forced input form of the tensor-core form (benchmarks only): 0 the
  // device's choice, 1 each block's own, 2 the prepared ring, 3 the prepared
  // input read from global memory, 4 prepared by the ring where it fits and
  // global otherwise, at any size (2 to 4 only with `prepared`).
  std::uint32_t vector_input = 0;
  // XM8b: forced output rows a warp of the tensor-core form (benchmarks and
  // tests only): 0 the device's choice, 16 or 32 (32 only past 8 columns, five
  // or more rows, plain products with the tensor-core form; elsewhere 16).
  std::uint32_t vector_mtile = 0;
  // F12-MLX-SPEED: D-126 gated single-part BF16 input rounding for 4-bit
  // bias-mode BF16 affine vector decode (NumericalChange::kBf16VectorProductInput).
  bool bf16_input_truncation = false;
  // Act-order (D-133) input column orders for fused gather+prepare in
  // AffinePrepareKernel (when non-null, x is in unpermuted source order;
  // gather_scratch is used only if a non-prepared fallback runs).
  const std::uint32_t* order = nullptr;
  const std::uint32_t* order2 = nullptr;
  float* gather_scratch = nullptr;
};

// The affine tensor-core form's prepared input (F11-2d) plus the persistent
// stream-K workspace (partials and per-CTA ready flags): for each input,
// its rows' parts in fragment order (two F16 parts a value),
// then every input's group sums (at most k / 32 a row), then every input's
// row scales (one F32 a row), then persistent partial sums (up to
// kAffinePersistMaxCtas CTAs x 128 floats x rows) and ready flags, each region
// 256-byte aligned. 0 when k is not a multiple of 128 (no tensor-core form).
inline constexpr std::uint32_t kAffinePersistMaxCtas = 128;
constexpr std::uint64_t AffinePreparedAlign(std::uint64_t bytes) {
  return (bytes + 255U) / 256U * 256U;
}
constexpr std::uint64_t AffinePreparedPartsBytes(std::uint64_t k, std::uint64_t rows) {
  return rows * k * 4U;  // two F16 parts a value
}
constexpr std::uint64_t AffinePreparedBytes(std::uint64_t k, std::uint64_t rows,
                                            std::uint64_t inputs) {
  if (k == 0 || k % 128U != 0 || rows == 0 || inputs == 0) return 0;
  return AffinePreparedAlign(inputs * AffinePreparedPartsBytes(k, rows)) +
         AffinePreparedAlign(inputs * rows * (k / 32U) * 4U) +
         AffinePreparedAlign(inputs * rows * 4U) +
         AffinePreparedAlign(static_cast<std::uint64_t>(kAffinePersistMaxCtas) * 128U * rows * 4U) +
         AffinePreparedAlign(static_cast<std::uint64_t>(kAffinePersistMaxCtas) * 4U);
}

// Stream-K partial-sum scratch for AffineVectorKernel: at most
// 2 * kAffineMaxStreamKBlocks partial tile-group slots (64 floats per batch row
// each) plus row scales (at most 2 inputs * rows floats), 256-byte aligned.
inline constexpr std::uint32_t kAffineMaxStreamKBlocks = 256;
constexpr std::uint64_t AffineStreamKPartialsBytes(std::uint64_t rows) {
  return AffinePreparedAlign(2U * std::uint64_t{kAffineMaxStreamKBlocks} * 64U * rows * 4U);
}
constexpr std::uint64_t AffineStreamKBytes(std::uint64_t rows) {
  if (rows == 0) return 0;
  return AffineStreamKPartialsBytes(rows) + AffinePreparedAlign(2U * rows * 4U);
}

// An act-order product's input (D-133): out[t, i] = x[t, order[i]] for i < k,
// t < rows (0 where order[i] >= k), row t of out at out + t * k.
struct GatherColumnsArgs {
  const std::uint32_t* order = nullptr;
  std::uint32_t k = 0;
  const float* x = nullptr;
  std::uint32_t rows = 0;
  std::uint64_t x_stride = 0;
  float* out = nullptr;
};
Status LaunchGatherColumns(const GatherColumnsArgs& args, Stream stream);

// The same over an expert worklist: for each expert e (a block row each) and
// pair p in [offsets[e], offsets[e + 1]), out row p = x row pair_rows[p]
// gathered by experts[e].input_order, and out_rows[p] = p; a pair past
// `pairs`, a row past x_rows or an expert whose operand's K is not k gets
// out_rows[p] = -1 (the product skips it).
struct GatherPairsArgs {
  const Operand* experts = nullptr;
  std::uint32_t experts_count = 0;
  const std::int32_t* offsets = nullptr;
  const std::int32_t* pair_rows = nullptr;
  std::uint32_t pairs = 0;
  std::uint32_t x_rows = 0;
  std::uint32_t k = 0;
  const float* x = nullptr;
  std::uint64_t x_stride = 0;
  float* out = nullptr;
  std::int32_t* out_rows = nullptr;
};
Status LaunchGatherPairs(const GatherPairsArgs& args, Stream stream);

// The prefill dequant GEMM path (F11-2a, kDequantGemm): rows [first, first +
// rows) of a weight (its decoder's values, in stored column order) decoded to
// `out`, K values a row, as F16 (f16) or BF16, each one rounding of the
// decoder's F32 value: AffineSplit (affine weights, F11-2a),
// Nvfp4GgmlBlocks (GGML's block_nvfp4, BF16 only; Q35PF), or
// Q1_0Blocks / Pq2_0Blocks (BF16 in RunDequantGemm, F16/BF16 in LaunchDequantRowsIq1; F9b-SPEED).
struct DequantRowsArgs {
  DecoderId decoder = DecoderId::kAffineSplit;
  Operand w;
  std::uint32_t first = 0;
  std::uint32_t rows = 0;
  void* out = nullptr;
  bool f16 = false;
};
Status LaunchDequantRows(const DequantRowsArgs& args, Stream stream);
Status LaunchDequantRowsIq1(const DequantRowsArgs& args, Stream stream);

// The input's rows rounded to the same element: out[t, i] = x[t, order[i]]
// (x[t, i] without an order; 0 where order[i] >= k), row t at out + t * k.
struct ConvertInputArgs {
  const float* x = nullptr;
  std::uint32_t rows = 0;
  std::uint64_t x_stride = 0;
  std::uint32_t k = 0;
  const std::uint32_t* order = nullptr;
  void* out = nullptr;
  bool f16 = false;
};
Status LaunchConvertInput(const ConvertInputArgs& args, Stream stream);

// An act-order BF16 input permutation: out[t, i] = x[t, order[i]] (0 where
// order[i] >= k), both contiguous BF16 rows of k elements.
struct PermuteBf16InputArgs {
  const void* x = nullptr;
  std::uint32_t rows = 0;
  std::uint32_t k = 0;
  const std::uint32_t* order = nullptr;
  void* out = nullptr;
};
Status LaunchPermuteBf16Input(const PermuteBf16InputArgs& args, Stream stream);

// y[t, j] = sum_i w[j, i] x[t, i] for t < m, j < n, with w and x row-major
// F16 or BF16 (K a row) and y F32 (or y_bf16 BF16 when y is null) with row
// pitch ldy: one cublasGemmEx, CUBLAS_COMPUTE_32F, on `blas` (a cublasHandle_t
// whose stream must be `stream`; dequant_gemm.cc).
struct GemmArgs {
  void* blas = nullptr;
  bool f16 = false;
  std::uint32_t n = 0, m = 0, k = 0;
  const void* w = nullptr;
  const void* x = nullptr;
  float* y = nullptr;
  void* y_bf16 = nullptr;
  std::uint64_t ldy = 0;
};
Status LaunchGemm(const GemmArgs& args, Stream stream);
// LaunchGemm's checks, queueing nothing.
Status CheckGemm(const GemmArgs& args, Stream stream);

// Merged sibling 4-bit affine projections sharing one input x (e.g. Q/K/V/gate or
// QKV/gate/beta/alpha).
inline constexpr std::uint32_t kMaxMultiProjs = 4;
struct MultiArgs {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays) -- device-read kernel argument struct
  Operand w[kMaxMultiProjs];
  // NOLINTNEXTLINE(modernize-avoid-c-arrays) -- device-read kernel argument struct
  std::uint32_t first[kMaxMultiProjs] = {};
  // NOLINTNEXTLINE(modernize-avoid-c-arrays) -- device-read kernel argument struct
  std::uint32_t outputs[kMaxMultiProjs] = {};
  // NOLINTNEXTLINE(modernize-avoid-c-arrays) -- device-read kernel argument struct
  float* y[kMaxMultiProjs] = {};
  // NOLINTNEXTLINE(modernize-avoid-c-arrays) -- device-read kernel argument struct
  std::uint64_t y_stride[kMaxMultiProjs] = {};
  std::uint32_t num_projs = 0;
  std::uint32_t rows = 0;
  const float* x = nullptr;
  std::uint64_t x_stride = 0;
  void* prepared = nullptr;
  std::uint64_t prepared_bytes = 0;
  bool bf16_input_truncation = false;
  bool permuted = false;
  float* gather_scratch = nullptr;
  // Per-projection index into prepared inputs (0..num_orders-1) when permuted
  // projections have distinct input_order pointers (deduplicated by pointer).
  // NOLINTNEXTLINE(modernize-avoid-c-arrays) -- device-read kernel argument struct
  std::uint32_t order_idx[kMaxMultiProjs] = {};
  std::uint32_t num_orders = 1;
};
Status LaunchAffineVectorMulti(const MultiArgs& args, Stream stream);

// Q35-MLX-PF4: fused 4-bit bias-mode BF16 affine dense prefill MMA kernel
// (128x128x64 tiles, cp.async raw codes and optional BF16 input).
bool AffineGroupedPipeFits(const Operand& w);
bool AffineDensePipeFits(const Operand& w);
bool AffineDensePipeF16ZpFits(const Operand& w);
constexpr std::uint64_t FracQ4W4A8ScratchBytes(std::uint64_t k, std::uint64_t rows) {
  if (k == 0U || (k % 256U) != 0U || rows == 0U) return 0U;
  return AffinePreparedAlign(rows * k) + AffinePreparedAlign(rows * (k / 256U) * 4U) +
         AffinePreparedAlign(rows * 4U);
}
bool FracQ4G256W4A8Fits(const Operand& w);
Status LaunchFracQ4G256W4A8(const Args& args, Stream stream);
Status LaunchFracQ4G256W4A8Glu(const Args& args, Stream stream);
std::uint32_t AffineDeviceArch();
std::uint32_t AffineDeviceSms();
// Whether the current device has every execution::DeviceFeature bit in `needs`.
bool AffineDeviceHas(std::uint32_t needs);
// Whether the current device is of the measured integrated profile
// (execution::IntegratedBlockScaledProfile); an unreadable device is not.
bool AffineDeviceIntegratedProfile();
Status LaunchAffineDensePipe(const Args& args, Stream stream);
Status LaunchAffineDensePipeF16Zp(const Args& args, Stream stream);
Status LaunchAffineDensePipeF16ZpGlu(const Args& args, Stream stream);
Status LaunchAffineDensePipeGlu(const Args& args, Stream stream);
Status LaunchAffineDensePipeHcMix(const Args& args, Stream stream);
Status LaunchAffineGroupedVector(const Args& args, bool glu, Stream stream);
bool Nvfp4DensePipeFits(const Operand& w);
Status LaunchNvfp4DensePipe(const Args& args, Stream stream);
Status LaunchIq1DensePipe(const Args& args, Stream stream);
Status LaunchPq2_0DensePipe(const Args& args, Stream stream);
Status LaunchQ1_0QuantizeQ8(const float* x, std::uint32_t rows, std::uint64_t x_stride,
                            std::uint32_t k, void* out, Stream stream);
Status LaunchPq2_0QuantizeQ8(const float* x, std::uint32_t rows, std::uint64_t x_stride,
                             std::uint32_t k, void* out, Stream stream);

using Launcher = Status (*)(const Args& args, Stream stream);

// A decoder's launchers, one per template (indexed by Template); its
// kVectorGlu launcher takes it for both weights.
struct DecoderKernels {
  std::array<Launcher, static_cast<int>(Template::kCount)> by_template{};
};

// Each per-encoding unit's decoders (null for another unit's).
const DecoderKernels* DenseKernels(DecoderId id);     // decode_dense.cu: BF16, F16
const DecoderKernels* Iq1Kernels(DecoderId id);       // decode_iq1.cu: Q1_0, IQ1_M, TQ1_0, TQ2_0
const DecoderKernels* Q8_0Kernels(DecoderId id);      // decode_q8_0.cu: Q8_0, Q8_1, Q8_K
const DecoderKernels* Nvfp4Kernels(DecoderId id);     // decode_nvfp4.cu
const DecoderKernels* Mxfp8Kernels(DecoderId id);     // decode_mxfp8.cu
const DecoderKernels* AffineKernels(DecoderId id);    // decode_affine.cu
const DecoderKernels* Exl3RingKernels(DecoderId id);  // decode_mixed.cu: EXL3 ring-trellis rows
// The GLU of two different decoders, where decode_mixed.cu instantiates
// the pair (null otherwise); a pair of one decoder is in its unit's table.
Launcher MixedGluLauncher(DecoderId gate, DecoderId up);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_LAUNCH_H_
