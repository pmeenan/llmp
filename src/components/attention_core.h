// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Shared attention IR emission and scalar reference core for src/components:
// per-head RMS norm and RoPE, KV cache store and view, per-segment query
// slicing, masked attention (fused or explicit scores, with optional softcap,
// sinks, and sparse bounds), sigmoid output gating, and scalar reference
// evaluation.

#ifndef LLMP_COMPONENTS_ATTENTION_CORE_H_
#define LLMP_COMPONENTS_ATTENTION_CORE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "components/component.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/op.h"

namespace llmp::components::defs {

struct YarnParams {
  float factor = 1.0F;
  std::uint32_t context = 0;
  float beta_fast = 32.0F;
  float beta_slow = 1.0F;
  bool inverse_attn_scale = false;
  // The correction range as computed, not rounded outward (RopeParams::
  // yarn_unrounded; HF's rope_scaling.truncate false).
  bool unrounded = false;
};

ir::RopeParams MakeRopeParams(ir::RopeMode mode, std::uint32_t dims, std::uint32_t offset,
                              std::uint32_t default_context, float base, float freq_scale,
                              const YarnParams& yarn, std::array<std::uint32_t, 4> sections = {},
                              bool inverse = false, float default_beta_fast = 32.0F,
                              float default_beta_slow = 1.0F);

ir::TensorId EmitHeadNorm(ir::Builder& b, ir::TensorId heads, float eps,
                          ir::TensorId norm_weight = {}, bool layer_norm = false);

ir::TensorId EmitHeadNormRope(ir::Builder& b, ir::TensorId heads, float eps,
                              ir::TensorId norm_weight, ir::TensorId positions, ir::TensorId freqs,
                              const ir::RopeParams& rope, bool apply_norm = true,
                              bool layer_norm = false);

ir::TensorId EmitInterleavedHeadSlice(ir::Builder& b, ir::TensorId full, std::uint64_t dim,
                                      std::uint64_t stride_dim, std::uint64_t heads,
                                      std::uint64_t rows, std::uint64_t offset_elems);

ir::TensorId EmitSigmoidOutputGate(ir::Builder& b, ir::TensorId attended, ir::TensorId q_full,
                                   std::uint64_t kd, std::uint64_t vd, std::uint64_t heads,
                                   std::uint64_t rows);

ir::TensorId EmitKvCacheStore(ir::Builder& b, ir::TensorId state, ir::TensorId values,
                              ir::TensorId store_cells, format::Encoding kv_encoding);

// The cache's `read_cells` cells from cell `first_cell` (a chunked ring's
// chunk, StepContext::ReadFirst; 0 otherwise). With `decode_f16`, a
// block-quantized cache's cells decode into a transient F16 tensor first
// (kv_quant.h kKvDecodeF16Name), so the F16 attention kernels read them:
// upstream's need_f16_K/V conversion for its tensor-core kernel.
ir::TensorId EmitKvCacheView(ir::Builder& b, ir::TensorId cache, std::uint64_t dim,
                             std::uint64_t kv_heads, std::uint64_t read_cells,
                             bool direct_3d_f16 = false, std::uint64_t first_cell = 0,
                             bool decode_f16 = false);

ir::TensorId EmitSegmentQueries(ir::Builder& b, ir::TensorId q, std::uint64_t kd,
                                std::uint64_t heads, const SegmentRows& seg,
                                bool elide_single = false, bool rank4_view = false);

ir::TensorId EmitSegmentAttention(ir::Builder& b, ir::TensorId queries, ir::TensorId keys,
                                  ir::TensorId values, ir::TensorId mask, ir::TensorId sinks,
                                  const ir::AttnParams& params, std::uint64_t vd,
                                  std::uint64_t heads, std::uint64_t seg_rows,
                                  bool explicit_scores = false);
// Segment attention with optional relative-position bias (either a precomputed
// rel_table F32 [E, heads, rows], or factored rel_states F32 [Dr, heads, rows]
// with rel_proj F32 [Dr, E] computed on the fly; plus q_pos I32 [rows] and
// cell_pos I32 [cells]) and optional per-row sinks (row_sinks F32 [heads,
// rows]), lowered through ir::FusedKind::kBiasedAttention (fused GPU kernel,
// explicit-scores decomposition for CPU/fallback). At least one of relative
// bias or row_sinks must be valid.
ir::TensorId EmitBiasedSegmentAttention(ir::Builder& b, ir::TensorId queries, ir::TensorId keys,
                                        ir::TensorId values, ir::TensorId mask,
                                        ir::TensorId rel_table, ir::TensorId q_pos,
                                        ir::TensorId cell_pos, ir::TensorId row_sinks, float scale,
                                        std::uint64_t vd, std::uint64_t heads,
                                        std::uint64_t seg_rows, ir::TensorId rel_proj = {});
// Each `dim` values of x (F32 [dim, ...]) scaled to at most an L2 norm of
// `threshold`: x · min(1, threshold / (|x| + 1e-6)) (Inkling 2's L2 clip).
ir::TensorId EmitL2Clip(ir::Builder& b, ir::TensorId x, float threshold);
// F32 [1, 1, rows]: 1 + alpha · log(max((pos + 1) / floor, 1)) of the
// rows' positions (I32 [rows]), in F32 (Inkling 2's log scaling).
ir::TensorId EmitLogScale(ir::Builder& b, ir::TensorId positions, std::uint64_t rows, float floor,
                          float alpha);
void L2ClipRef(std::span<double> values, std::uint64_t dim, double threshold);
double LogScaleRef(std::int64_t position, double floor, double alpha);
// Llama4 / Ministral3 query scaling:
// 1.0 + beta * log(1.0 + floor(max(0, position) / orig_ctx)).
double Llama4QueryScaleRef(std::int64_t position, double beta, std::uint64_t orig_ctx);

ir::TensorId JoinSegmentOutputs(ir::Builder& b, std::span<const ir::TensorId> outputs);
// The orthonormal Hadamard rotation of every `n` consecutive values of `t`
// (a power of two, 64 to 512; the fast transform ggml.mul_mat.fwht), its
// shape kept: llama.cpp's llama_mul_mat_hadamard. A block-quantized KV
// cache stores H·K and H·V and the queries rotate the same way (the scores
// are unchanged, H orthonormal); the attention output rotates back with the
// same H (H = H^T = H^-1). Spreading each head's outlier channels over its
// blocks halves Q4_0's error on outlier-heavy keys (KVQ4-2, gpt-oss K: rel
// RMS 0.130 to 0.072 at D64).
ir::TensorId EmitHadamardRows(ir::Builder& b, StepContext& step, ir::TensorId t, std::uint64_t n);

// Scalar reference helpers.
using RowCodecFn = std::expected<void, std::string> (*)(format::Encoding, std::span<const double>,
                                                        std::span<double>);

std::expected<void, std::string> StoreKvCacheRow(std::vector<double>& cache, std::uint64_t cell,
                                                 std::span<const double> values, std::uint64_t row,
                                                 std::uint64_t kv_heads, std::uint64_t dim,
                                                 format::Encoding kv_encoding,
                                                 RowCodecFn store_row);

void AttendCacheRow(std::span<const double> q_row, std::span<const double> kc,
                    std::span<const double> vc, std::uint64_t read_cells,
                    std::span<const std::uint8_t> visible, std::uint64_t heads,
                    std::uint64_t kv_heads, std::uint64_t kd, std::uint64_t vd, double q_scale,
                    double score_scale, double softcap, std::span<const float> sinks,
                    std::span<double> out_row, std::span<const double> bias = {},
                    std::span<const double> row_sinks = {});

void AttendGatheredCellsRow(
    std::span<const double> q_row,
    std::span<const std::pair<const std::vector<double>*, std::uint64_t>> cells,
    std::uint64_t heads, std::uint64_t dim, double score_scale, std::span<const float> sinks,
    std::span<double> out_row);

// EmitHadamardRows's reference: the natural-order Walsh-Hadamard transform
// scaled by 1/sqrt(n) over each n consecutive values (`values` a multiple of n).
void HadamardRowsRef(std::span<double> values, std::uint64_t n);
void ApplySigmoidOutputGateRef(std::span<double> attended, std::span<const double> qg,
                               std::uint64_t rows, std::uint64_t heads, std::uint64_t kd,
                               std::uint64_t vd);

}  // namespace llmp::components::defs

#endif  // LLMP_COMPONENTS_ATTENTION_CORE_H_
