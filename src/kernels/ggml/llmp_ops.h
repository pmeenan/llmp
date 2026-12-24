// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Llmpalooza's own operations on GGML tensors, for the formats GGML has no type
// for (M3, Qwen3.8 Flash Next's ModelOpt checkpoint; the A/B that chose them
// is docs/experiments/qwen38-native/README.md):
//
//   llmp.mxfp8.mul_mat_vec  y[n, t] = W[n, :] · x[:, t] for up to 8
//                             columns t, W in MXFP8 (E4M3 codes, one E8M0
//                             scale per 32 along k), each 32-element block's
//                             dot product in F32, then scaled, the blocks
//                             summed in F32; memory-bound decode products.
//   llmp.nvfp4.get_rows     rows of a table in ModelOpt NVFP4, each row its
//                             v/2 code bytes (element 2i in the low nibble)
//                             then its v/16 E4M3 scales, times the table's
//                             global F32 scale, as F32 [v, ids]: Qwen3.8's
//                             n-gram embedding lookup.
//   llmp.argmax             I32 [rows]: each F32 row's highest value's
//                             index, the lowest index among equals (the rule
//                             of execution/sampling.h's Greedy). Native mode
//                             ignores NaN; plain host-greedy mode instead
//                             gives 0 when the first value is NaN, matching
//                             the host's max_element. A row of NaN gives 0 (the
//                             index feeds unchecked row lookups, so it is
//                             always in the row). DeepSeek's DSpark drafter
//                             chains its Markov head on it (GGML's argmax
//                             is not in llmpalooza's subset).
//
// and, for Qwen3.8's prefill, fusions of the elementwise work the
// hyper-connections and the MoE output do at four streams' width, each the
// same arithmetic as the GGML nodes it replaces, in the
// same order and with GGML's device flags (-use_fast_math), so that its
// result equals theirs bit for bit (tests/unit/qwen38_ops_test.cc):
//
//   llmp.hc.combine   res[c, k, t] + out[c, t] · (2 · sigmoid(inj[k, t] / hc)):
//                       build_hc_combine's sigmoid, scales, repeat, mul
//                       and add;
//   llmp.hc.norm      rms_norm over each stream's `width` elements, then
//                       times the norm weight, in F32 or rounded to BF16
//                       (the input of the mixer's products);
//   llmp.hc.mix       build_hc_mix's gate and fold: the norm again (each
//                       stream's scale recomputed, as GGML's rms_norm
//                       reduces), times the weight and sigmoid(g), summed
//                       over the streams in order, times 1 / hc;
//   llmp.moe.glu      silu(gate · s_gate[e]) · (up · s_up[e]): the
//                       experts' global scales and SwiGLU;
//   llmp.moe.combine  Σ_i (down_i · s_down[e_i]) · w_i in expert order,
//                       plus shared · sigmoid(shared gate): the routed
//                       experts' weighted sum and the gated shared expert;
//   llmp.bf16         F32 to BF16, rounded to nearest (as GGML converts
//                       cuBLAS operands);
//   llmp.gemm.bf16    y[n, t] = W[k, n] · x[k, t] with BF16 W and x, F32
//                       out, through the lent cuBLAS handle: the call GGML's
//                       cuBLAS product makes for BF16 weights after
//                       converting F32 activations, so one conversion
//                       serves every product of an input.
//
// Those are the fused graph's reference form. Its fast form, the default
// (D-085: speed before bit exactness), adds operations below whose
// arithmetic is not GGML's nodes', each checked against an FP64 reference
// (tests/unit/qwen38_fast_test.cc): the MXFP8 products on tensor cores
// (llmp.mxfp8.*), the hyper-connections' prep and mix (llmp.hc.prep,
// .lo, .mix_bf16), routing (llmp.moe.router), Gated DeltaNet's history
// (llmp.gdn.history, and its conv and gated norm over BF16 rows and into
// MXFP8), and QSA's prep, selection and gate (llmp.qsa.*). Several write
// more than one output into one byte blob, whose layout struct names each
// part's offset; the graph views each part as a tensor of its type.
//
// Each is a GGML_OP_CUSTOM node (ggml_custom_4d) whose function pointer
// names the operation; the function itself is never called (GGML's CPU
// backend never runs these graphs). The builders make the nodes; the plan
// (graph_plan.h) names the implementation from the kind; the checks here
// are what each implementation refuses on the host before anything is
// queued (D-086), and the launchers are in llmp_ops.cu.
//
// Byte tensors are GGML_TYPE_I8: MXFP8 codes [k, n] and scales [k/32, n],
// NVFP4 table rows [v/2 + v/16, rows].

#ifndef LLMP_KERNELS_GGML_LLMP_OPS_H_
#define LLMP_KERNELS_GGML_LLMP_OPS_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

#include "ggml.h"
#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {

enum class LlmpOp : std::uint8_t {
  kNone,
  kMxfp8MulMatVec,
  kMxfp8Siblings,
  kNvfp4Rows,
  kArgmax,
  kHcCombine,
  kPleMix,
  kHcNorm,
  kHcMix,
  kMoeGlu,
  kMoeCombine,
  kBf16,
  kGemmBf16,
  kMoeRoute,
  kMoeQuantize,
  kMoeGemm,
  kMoeGluQuantize,
  kMxfp8MoeQuantize,
  kMxfp8MoeSwizzle,
  kMxfp8MoeGemm,
  kMxfp8MoeUnsort,
  kMxfp8MoeGluQuantize,
  kMxfp8MoeCombineSorted,
  kMxfp8MoeGemv,
  kMoeCombineSorted,
  kMoeGemv,
  kGdnConv,
  kGdnNormGate,
  kMxfp8Quantize,
  kMxfp8Swizzle,
  kMxfp8Gemm,
  kMxfp8GemmAdd,
  kHcPrep,
  kHcLo,
  kHcMixBf16,
  kGemmBf16HcFold,
  kGemmBf16Quant,
  kMoeRouter,
  kGdnHistory,
  kQsaPrep,
  kQsaGateQuantize,
  kQsaPool,
  kQsaTopK,
  kQsaAttn,
  kQuantizeQ8,
  kMmvqPrepared,
  kMmvqMoe,
  kVecQ,
  kDsv4Route,
  kVideoRope,
  kDsv4Combine,
  kDsv4HcMix,
  kDsv4HcPre,
  kDsv4Compress,
  kGdnStep,
  kGdnGates,
  kSinkhorn,
  kDsv4LidTopK,
  kDsv4SparseMask,
  kDsv4WeightedReduce,
  kDsv4QHead,
  kDsv4OutA,
  kDsv4HcNormF16,
  kDsv4F16Copy,
  kQRows,
  kCausalMask,
  kFlashAttnOwners,
  kVisibleTopK,
  kSelectedMask,
  kPrefixOverwrite,
  kRelativeBias,
  kFwht,
  kSwiGluSoftcap,
  kBlockMix,
  kWriteSlots,
  kDualRmsNormConcat,
  kTanhGateMix,
  kDualGateProjTanhMix,
  kL2Clip,
  kLlama4QueryScale,
  kRelu2,
  kClampedRelu2,
  kWideReadNorm,
  kWideWrite,
  kShortConv,
  kGatedShortConv,
  kDynamicConv,
  kBiasedAttn,
  kStatelessAttn,
  kDsaKvStoreFp8Ds,
  kDsaIndexerStoreFp8,
  kDsaIndexerSelectFp8,
  kDsaSparseMqaFp8Ds,
  kGdpRecurrenceF32,
  kSelect,
  kBf16Siblings,
  kFp4IndexScore,
  kRoundedIndexScore,
  kSpatialChannelNorm,
  kGroupNorm,
  kNormRopeSections,
  kSwiGluBf16,
  kGeGluBf16,
  kSwiGluF16,
  kGeGluF16,
  kAttentionMaskPack,
  kRopeTable,
  kQkAttention,
  kLayerNormModulateSplit,
  kGatedResidualSplit,
  kDupUpAdd,
  kRelativeWindowAttn,
  kConv1x1,
  kConv2dStrided,
  kSsmScan,
  kSsmDt,
  kGatedDeltaNetRect,
  kConv1dDirect,
  kConvTranspose1d,
  kConv1dGemm,
  kConvTranspose1dGemm,
  kLstm,
  kInstanceNormAffine,
  kSnakeAlpha,
  kSnakeBeta,
  kWeightNorm,
  kSample,
  kNvfp4Gemm,
  kGdnOwnersConv,
  kGdnOwnersStep,
  kGdnOwnersCommitHist,
  kGdnOwnersCommitStep,
  kGdnChunk,
  kGdnGateProducts,
  kSsmGateNorm,
  kSsmChunk,
  kSsmOwnersConv,
  kSsmOwnersScan,
  kQ16_0Decode,
  kQ16_0Store,
  kMlaKvPrep,
  kIndexerSparseMask,
  kKdaFusedStep,
  kKdaOwnersStep,
  kKdaOwnersCommitStep,
  kSinkhornCorridor,
  kKdaDecayGate,
  kDecisionMask,
};

class LaunchContext;

// One decoded key per CTA within CUDA's non-opt-in shared memory limit.
inline constexpr int kFp4IndexMaxChannels = 48 * 1024 / sizeof(float);
ggml_tensor* Fp4IndexScore(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*);
std::expected<void, KernelFailure> CheckFp4IndexScore(const ggml_tensor*);
std::expected<void, KernelFailure> RunFp4IndexScore(LaunchContext&, ggml_tensor*);

// Explicit rounded-query score with the original Lid native producer.
// Q F32[128,64,T], K F16[128,1,C], W F32[64,T], counts I32[T].
// One packed F32[C,T] output owns every tail: one literal fill launch then
// the original group/R/key-tile launches. No score scratch or extra tensor.
// All C key rows must be backed, even when counts are zero.
ggml_tensor* RoundedIndexScore(ggml_context* context, ggml_tensor* q, ggml_tensor* k,
                               ggml_tensor* w, ggml_tensor* counts);
std::expected<void, KernelFailure> CheckRoundedIndexScore(const ggml_tensor* node);
std::expected<void, KernelFailure> RunRoundedIndexScore(LaunchContext& launch, ggml_tensor* node);

// Exact bit-copy within a clamped row prefix, literal fill outside it.
// Arbitrary whole-element input/count strides; fresh packed disjoint output.
// I32 nonzero predicate; exact byte-copy branches, false/predicate broadcast.
ggml_tensor* Select(ggml_context* context, ggml_tensor* condition, ggml_tensor* yes,
                    ggml_tensor* no);
std::expected<void, KernelFailure> CheckSelect(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSelect(LaunchContext& launch, ggml_tensor* node);

ggml_tensor* PrefixOverwrite(ggml_context* context, ggml_tensor* values, ggml_tensor* counts,
                             std::uint32_t fill_bits);
std::expected<void, KernelFailure> CheckPrefixOverwrite(const ggml_tensor* node);
std::expected<void, KernelFailure> RunPrefixOverwrite(LaunchContext& launch, ggml_tensor* node);

// llmp.relative_bias (ir kRelativeBias): table F32 [E, H, R], q_pos I32 [R],
// cell_pos I32 [C] into packed F32 [C, R, H]: the table's entry at distance
// q_pos[r] - cell_pos[c] where the cell holds a position and the distance is
// in [0, E), else +0. Integer bit copies; arbitrary whole-element operand
// strides (repeated views too); the output disjoint from every operand.
ggml_tensor* RelativeBias(ggml_context* context, ggml_tensor* table, ggml_tensor* q_pos,
                          ggml_tensor* cell_pos);
std::expected<void, KernelFailure> CheckRelativeBias(const ggml_tensor* node);
std::expected<void, KernelFailure> RunRelativeBias(LaunchContext& launch, ggml_tensor* node);

// llmp.fwht (ir kFwht): block-wise normalized Sylvester Walsh-Hadamard transform
// of block_size (power of two in [1, 8192]) along ne[0], with optional 1D F32
// signs [ne[0]] applied before (!signs_after) or after (signs_after).
ggml_tensor* Fwht(ggml_context* context, ggml_tensor* x, ggml_tensor* signs,
                  std::uint32_t block_size, bool signs_after);
std::expected<void, KernelFailure> CheckFwht(const ggml_tensor* node);
std::expected<void, KernelFailure> RunFwht(LaunchContext& launch, ggml_tensor* node);

// llmp.glu.softcap (ir kGlu kSwiGluSoftcap): gate_cap · tanh(gate / gate_cap)
// · sigmoid(gate) · up_cap · tanh(up / up_cap), arbitrary F32 strides into
// packed F32.
ggml_tensor* SwiGluSoftcap(ggml_context* context, ggml_tensor* gate, ggml_tensor* up,
                           float gate_cap, float up_cap);
std::expected<void, KernelFailure> CheckSwiGluSoftcap(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSwiGluSoftcap(LaunchContext& launch, ggml_tensor* node);

// llmp.block.mix (ir kBlockMix): entries F32 [W, N, R] (strided dim 1/2
// allowed), queries F32 [W, Q], optional partial F32 [W, R] into packed F32
// [W, Q, R]: unweighted RMS norm (eps) of each entry, softmax over N of
// q · u / sqrt(W), and Σ_i p_i u_i.
ggml_tensor* BlockMix(ggml_context* context, ggml_tensor* entries, ggml_tensor* queries, float eps,
                      ggml_tensor* partial = nullptr);
std::expected<void, KernelFailure> CheckBlockMix(const ggml_tensor* node);
std::expected<void, KernelFailure> RunBlockMix(LaunchContext& launch, ggml_tensor* node);

// llmp.write.slots (ir kWriteSlots): replace 1..7 slots of F32 [W, S, R] with
// F32 [W, R] values in a single pass (last write wins on duplicate slots).
ggml_tensor* WriteSlots(ggml_context* context, ggml_tensor* r, std::span<ggml_tensor* const> values,
                        std::span<const std::uint8_t> slots);
std::expected<void, KernelFailure> CheckWriteSlots(const ggml_tensor* node);
std::expected<void, KernelFailure> RunWriteSlots(LaunchContext& launch, ggml_tensor* node);

// llmp.dual_rms_norm_concat (ir kDualRmsNormConcat): Concat(RmsNorm(a, eps),
// RmsNorm(b, eps), 0) for F32 [W, R] -> packed F32 [2*W, R] in one pass.
ggml_tensor* DualRmsNormConcat(ggml_context* context, ggml_tensor* a, ggml_tensor* b, float eps);
std::expected<void, KernelFailure> CheckDualRmsNormConcat(const ggml_tensor* node);
std::expected<void, KernelFailure> RunDualRmsNormConcat(LaunchContext& launch, ggml_tensor* node);

// llmp.tanh_gate_mix (ir kTanhGateMix): (x - tanh(f) * x) + tanh(g) * m for
// packed F32 operands of matching shape.
ggml_tensor* TanhGateMix(ggml_context* context, ggml_tensor* x, ggml_tensor* m, ggml_tensor* f,
                         ggml_tensor* g);
std::expected<void, KernelFailure> CheckTanhGateMix(const ggml_tensor* node);
std::expected<void, KernelFailure> RunTanhGateMix(LaunchContext& launch, ggml_tensor* node);

// llmp.dual_gate_proj_tanh_mix (ir kDualGateProjTanhMix): fused
// (x - tanh(forget @ down) * x) + tanh(gain @ down) * m for packed F32 x/m [W, R],
// down [K, R], and packed F32/BF16/F16 forget/gain [K, W] (R in 1..4, K % 8 == 0, K <= 512).
ggml_tensor* DualGateProjTanhMix(ggml_context* context, ggml_tensor* x, ggml_tensor* m,
                                 ggml_tensor* down, ggml_tensor* forget_w, ggml_tensor* gain_w);
std::expected<void, KernelFailure> CheckDualGateProjTanhMix(const ggml_tensor* node);
std::expected<void, KernelFailure> RunDualGateProjTanhMix(LaunchContext& launch, ggml_tensor* node);

// llmp.short_conv (ir kShortConv): causal depthwise short convolution over
// 1..6 equal-row owners' F32 [C, O * n] rows with taps [K, C], optional
// dynamic per-head taps [K, H, O * n], optional post-scale addend [C, O * n]
// (contiguous or strided dim 1), optional residual add, output scale,
// and in-place history updates.
ggml_tensor* ShortConv(ggml_context* context, ggml_tensor* x, ggml_tensor* taps,
                       std::span<ggml_tensor* const> histories, ggml_tensor* coefficients,
                       float scale, std::uint32_t dynamic_heads, bool residual,
                       ggml_tensor* addend = nullptr);
std::expected<void, KernelFailure> CheckShortConv(const ggml_tensor* node);
std::expected<void, KernelFailure> RunShortConv(LaunchContext& launch, ggml_tensor* node);

// llmp.gated_short_conv (ir kGatedShortConv): LFM2 gated causal depthwise short
// convolution over 1..6 equal-row owners' F32 [3 * C, O * n] projected (B, C, x)
// rows with static taps [K, C]. Computes bx = B * x, causal depthwise conv1d
// over [history, bx], and y = C * conv_out. When save_bx is false, updates each
// owner's history [(K - 1) * C, 1] in place and outputs [C, O * n]; when save_bx
// is true (kVerify), leaves histories read-only and outputs [C, O * n, 2] where
// plane 0 is y and plane 1 is bx.
ggml_tensor* GatedShortConv(ggml_context* context, ggml_tensor* bcx, ggml_tensor* taps,
                            std::span<ggml_tensor* const> histories, bool save_bx);
std::expected<void, KernelFailure> CheckGatedShortConv(const ggml_tensor* node);
std::expected<void, KernelFailure> RunGatedShortConv(LaunchContext& launch, ggml_tensor* node);

// llmp.dynamic_conv (ir kDynamicConv): grouped causal dynamic convolution side
// over F32 [W, R] values v, [2*taps*(W/group), R] dynamic coeffs d, and
// [W, taps, 2] base kernel within uniform segments of seg_rows rows.
ggml_tensor* DynamicConv(ggml_context* context, ggml_tensor* v, ggml_tensor* d, ggml_tensor* base,
                         std::uint32_t side, std::uint32_t taps, std::uint32_t group,
                         std::uint32_t seg_rows);
std::expected<void, KernelFailure> CheckDynamicConv(const ggml_tensor* node);
std::expected<void, KernelFailure> RunDynamicConv(LaunchContext& launch, ggml_tensor* node);

// llmp.l2_clip (ir kL2Clip): per-row L2 norm clip along axis 0 for packed F32.
ggml_tensor* L2Clip(ggml_context* context, ggml_tensor* x, float threshold, float eps);
std::expected<void, KernelFailure> CheckL2Clip(const ggml_tensor* node);
std::expected<void, KernelFailure> RunL2Clip(LaunchContext& launch, ggml_tensor* node);

// llmp.log_bucket_query_scale (ir kLlama4QueryScale): per-row query scaling
// q[d, h, r] *= 1 + beta * log1p(floor(pos[r] / orig_ctx)) for packed F32.
ggml_tensor* Llama4QueryScale(ggml_context* context, ggml_tensor* q, ggml_tensor* pos, float beta,
                              std::uint32_t orig_ctx);
std::expected<void, KernelFailure> CheckLlama4QueryScale(const ggml_tensor* node);
std::expected<void, KernelFailure> RunLlama4QueryScale(LaunchContext& launch, ggml_tensor* node);
// Mistral 5 / DeepSeek Sparse Attention (DSA) UE8M0 FP8 KV + indexer ops.
ggml_tensor* DsaKvStoreFp8Ds(ggml_context* context, ggml_tensor* cache, ggml_tensor* k,
                             ggml_tensor* v, ggml_tensor* cells, std::uint32_t head_dim);
std::expected<void, KernelFailure> CheckDsaKvStoreFp8Ds(const ggml_tensor* node);
std::expected<void, KernelFailure> RunDsaKvStoreFp8Ds(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* DsaIndexerStoreFp8(ggml_context* context, ggml_tensor* cache, ggml_tensor* idx_k,
                                ggml_tensor* cells, std::uint32_t index_dim);
std::expected<void, KernelFailure> CheckDsaIndexerStoreFp8(const ggml_tensor* node);
std::expected<void, KernelFailure> RunDsaIndexerStoreFp8(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* DsaIndexerSelectFp8(ggml_context* context, ggml_tensor* idx_q, ggml_tensor* idx_w,
                                 ggml_tensor* idx_cache, ggml_tensor* positions,
                                 std::uint32_t index_dim, std::uint32_t indexer_heads,
                                 std::uint32_t top_k, std::uint32_t read_cells);
std::expected<void, KernelFailure> CheckDsaIndexerSelectFp8(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanDsaIndexerSelectFp8(const LaunchContext& launch,
                                                                    const ggml_tensor* node);
std::expected<void, KernelFailure> RunDsaIndexerSelectFp8(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* DsaSparseMqaFp8Ds(ggml_context* context, ggml_tensor* q, ggml_tensor* kv_cache,
                               ggml_tensor* positions, ggml_tensor* selected_indices,
                               std::uint32_t heads, std::uint32_t head_dim, std::uint32_t top_k,
                               std::uint32_t read_cells);
std::expected<void, KernelFailure> CheckDsaSparseMqaFp8Ds(const ggml_tensor* node);
std::expected<void, KernelFailure> RunDsaSparseMqaFp8Ds(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* GdpRecurrenceF32(ggml_context* context, ggml_tensor* conv_in, ggml_tensor* gate,
                              ggml_tensor* beta, ggml_tensor* state, std::uint32_t k_heads,
                              std::uint32_t v_heads, std::uint32_t k_head_dim,
                              std::uint32_t v_head_dim, std::uint32_t householder, bool grouped);
std::expected<void, KernelFailure> CheckGdpRecurrenceF32(const ggml_tensor* node);
std::expected<void, KernelFailure> RunGdpRecurrenceF32(LaunchContext& launch, ggml_tensor* node);

// llmp.fused_l2_clip: lowering fusion of optional unweighted ggml.rms_norm,
// optional pre-clip ggml.mul (head/row weight), llmp.l2_clip, optional
// post-clip ggml.scale (bias == 0), and optional post-clip per-row ggml.mul
// ([1, 1, rows]) in one register pass with PDL.
inline constexpr std::string_view kFusedL2ClipName = "llmp.fused_l2_clip";

struct FusedL2ClipSpec {
  const ggml_tensor* x = nullptr;
  const ggml_tensor* head_weight = nullptr;
  const ggml_tensor* row_scale = nullptr;
  const ggml_tensor* out = nullptr;
  std::int64_t weight_rows = 0;
  std::int64_t heads = 1;
  float threshold = 0.0F;
  float eps = 0.0F;
  float rms_eps = 0.0F;
  float post_scale = 1.0F;
  bool has_rms_norm = false;
  bool has_post_scale = false;
};

std::expected<FusedL2ClipSpec, KernelFailure> ParseFusedL2Clip(
    std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckFusedL2Clip(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunFusedL2Clip(LaunchContext& launch,
                                                  std::span<ggml_tensor* const> nodes);

// llmp.short_conv_kv_prep: fuses 1 or 2 decode-length llmp.short_conv nodes
// (n <= 32, 1..6 owners, no addend), each with an optional per-head post-op
// (llmp.l2_clip or ggml.rms_norm), and their per-owner GGML_OP_SET_ROWS cache
// stores into one CUDA launch without materializing intermediate buffers.
inline constexpr std::string_view kShortConvKvPrepName = "llmp.short_conv_kv_prep";
inline constexpr std::size_t kShortConvKvPrepMaxSides = 2;
inline constexpr std::size_t kShortConvKvPrepMaxOwners = 6;
inline constexpr std::size_t kShortConvKvPrepMaxNodes =
    kShortConvKvPrepMaxSides * (2 + kShortConvKvPrepMaxOwners);

enum class ShortConvPostKind : std::uint8_t {
  kNone = 0,
  kL2Clip = 1,
  kRmsNorm = 2,
};

struct ShortConvKvPrepSide {
  const ggml_tensor* conv = nullptr;
  const ggml_tensor* post = nullptr;
  const ggml_tensor* x = nullptr;
  const ggml_tensor* taps = nullptr;
  const ggml_tensor* coeffs = nullptr;
  std::array<const ggml_tensor*, kShortConvKvPrepMaxOwners> hists{};
  std::array<const ggml_tensor*, kShortConvKvPrepMaxOwners> caches{};
  std::array<const ggml_tensor*, kShortConvKvPrepMaxOwners> ids{};
  int width = 0;
  int n = 0;
  int owners = 0;
  int kernel = 0;
  int heads = 0;
  int head_dim = 0;
  float scale = 1.0F;
  float post_eps = 0.0F;
  float post_threshold = 0.0F;
  ShortConvPostKind post_kind = ShortConvPostKind::kNone;
  bool dynamic = false;
  bool residual = false;
  bool dst_f32 = false;
  bool ids_i32 = false;
};

struct ShortConvKvPrepSpec {
  int sides = 0;
  std::array<ShortConvKvPrepSide, kShortConvKvPrepMaxSides> side{};
};

std::expected<ShortConvKvPrepSpec, KernelFailure> ParseShortConvKvPrep(
    std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckShortConvKvPrep(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunShortConvKvPrep(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes);

// llmp.relu2 (ir kRelu2): elementwise max(x, 0)^2 for packed F32.
ggml_tensor* Relu2(ggml_context* context, ggml_tensor* x);
std::expected<void, KernelFailure> CheckRelu2(const ggml_tensor* node);
std::expected<void, KernelFailure> RunRelu2(LaunchContext& launch, ggml_tensor* node);

// llmp.clamped_relu2 (ir kClampedRelu2): elementwise max(0, BF16(c * tanh(x / c)))^2 for packed
// F32.
ggml_tensor* ClampedRelu2(ggml_context* context, ggml_tensor* x, float clamp_scale);
std::expected<void, KernelFailure> CheckClampedRelu2(const ggml_tensor* node);
std::expected<void, KernelFailure> RunClampedRelu2(LaunchContext& launch, ggml_tensor* node);

// llmp.wide.read_norm (ir kWideReadNorm): multi-stream wide residual read + RMSNorm
// (with optional simultaneous shortcut read when sc_logit/sc_norm_w != nullptr).
ggml_tensor* WideReadNorm(ggml_context* context, ggml_tensor* residual, ggml_tensor* read_logit,
                          ggml_tensor* norm_w, ggml_tensor* sc_logit, ggml_tensor* sc_norm_w,
                          float eps);
std::expected<void, KernelFailure> CheckWideReadNorm(const ggml_tensor* node);
std::expected<void, KernelFailure> RunWideReadNorm(LaunchContext& launch, ggml_tensor* node);

// llmp.wide.write (ir kWideWrite): multi-stream wide residual write (in-place safe).
ggml_tensor* WideWrite(ggml_context* context, ggml_tensor* residual, ggml_tensor* block_out,
                       ggml_tensor* write_logit, ggml_tensor* retention_logit, float max_forget);
std::expected<void, KernelFailure> CheckWideWrite(const ggml_tensor* node);
std::expected<void, KernelFailure> RunWideWrite(LaunchContext& launch, ggml_tensor* node);

// llmp.attn.biased (ir kBiasedAttention): fused biased segment attention with
// optional relative-position bias (either rel_table F32 [E, H, R], or factored
// rel_states F32 [Dr, H, R] + rel_proj F32 [Dr, E] projected on the fly; plus
// q_pos I32 [R], cell_pos I32 [C]) and optional per-row sinks (row_sinks F32
// [H, R]) into packed F32 [Dv, H, R]. Uses FA2 MMA prefill for F16 K/V/mask at
// R >= 32 and a warp/split-KV online-softmax kernel otherwise.
ggml_tensor* BiasedAttn(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                        ggml_tensor* mask, ggml_tensor* rel_table, ggml_tensor* q_pos,
                        ggml_tensor* cell_pos, ggml_tensor* row_sinks, float scale,
                        ggml_tensor* rel_proj = nullptr);
std::expected<void, KernelFailure> CheckBiasedAttn(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanBiasedAttn(const LaunchContext& launch,
                                                           const ggml_tensor* node);
std::expected<void, KernelFailure> RunBiasedAttn(LaunchContext& launch, ggml_tensor* node);

// llmp.attn.biased.grouped (ir kOwnerBiasedAttention): 2..4 equal-row D=128
// biased attention decode nodes + their dim-1 concat chain in one decode + one
// combine launch, bit-identical to solo llmp.attn.biased decode.
std::expected<void, KernelFailure> CheckOwnerBiasedAttn(std::span<const ggml_tensor* const> nodes);
std::expected<std::uint64_t, KernelFailure> PlanOwnerBiasedAttn(
    const LaunchContext& launch, std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunOwnerBiasedAttn(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes);

// llmp.attn.stateless (ir kStatelessAttention): packed variable-length
// stateless self-attention over Q F32[Kd, H, R], K F32[Kd, Hkv, R],
// V F32[Vd, Hkv, R], and bounds I32[2, R] into packed F32[Vd, H, R].
ggml_tensor* StatelessAttn(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                           ggml_tensor* bounds, float scale, float softcap, std::uint32_t window,
                           bool bidirectional);
std::expected<void, KernelFailure> CheckStatelessAttn(const ggml_tensor* node);
std::expected<void, KernelFailure> RunStatelessAttn(LaunchContext& launch, ggml_tensor* node);

// Exact standalone IR selection/mask primitives. Inputs may have arbitrary
// whole-element strides, including repeated views. The mask launch is duplicate
// safe and does not rely on the IDs' producer or on uniqueness.
ggml_tensor* VisibleTopK(ggml_context* context, ggml_tensor* scores, ggml_tensor* counts,
                         std::int64_t top);
ggml_tensor* SelectedMask(ggml_context* context, ggml_tensor* raw, ggml_tensor* ids,
                          std::int64_t raw_cells, std::int64_t cells);
std::expected<void, KernelFailure> CheckVisibleTopK(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckSelectedMask(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanVisibleTopK(const LaunchContext& launch,
                                                            const ggml_tensor* node);
std::expected<void, KernelFailure> RunVisibleTopK(LaunchContext& launch, ggml_tensor* node);
// llmp.top_k.stable: ir::kTopK (a GGML_OP_TOP_K node of packed F32 rows) by the
// same radix selection with every cell visible, so ties go to the lower
// index (RE-031) and the selection is repeatable; the IDs are written in
// ascending order (kTopK's consumers take the set). k at most 65,536.
std::expected<void, KernelFailure> CheckStableTopK(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanStableTopK(const LaunchContext& launch,
                                                           const ggml_tensor* node);
std::expected<void, KernelFailure> RunStableTopK(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunSelectedMask(LaunchContext& launch, ggml_tensor* node);

// Explicit owner attention only. Fixed layout: Q, mask, four K
// slots, four V slots, the optional sinks (source 10, F4a); inactive slots are null. Cohort2/3 uses
// all active roots; cohort4/8/12 retains four roots per call. Equal-width partial cohorts use
// canonical offset groups of up to four roots on the whole original grid. The planner selects it
// for the fused owner attention where its capability accepts (capabilities.cc).
inline constexpr const char* kFlashAttnOwnersName = "llmp.flash_attn.owner_roots";
ggml_tensor* FlashAttnOwnersNode(ggml_context* context, ggml_tensor* q, ggml_tensor* mask,
                                 const std::array<ggml_tensor*, 4>& k,
                                 const std::array<ggml_tensor*, 4>& v,
                                 std::uint32_t logical_cohort = 4, std::uint32_t owner_count = 4,
                                 std::uint32_t owner_offset = 0, float logit_softcap = 0,
                                 bool bounded_roots = false, ggml_tensor* sinks = nullptr,
                                 float scale = 1.0F);

// F16 or F32 [cells, rows or Pad(rows,32)] causal, local-ring or block mask. Positions is a
// packed I32 vector; first_row selects the independent segment. window=0
// means global causal, otherwise capacity must retain window+whole chunk
// (or the entire context). Padded query/cell rows and invalid positions are
// always -inf. No host-built matrix or scratch is needed.
// The dispatch tag is retained for existing plans. Exact rows also
// serve raw causal/ring masks whose consumers derive query count from ne[1].
enum class CausalMaskRows : std::int32_t { kPad32 = 0, kExact = 1 };
// Block visibility includes later positions in the current contiguous block.
// Its ring must retain window+rows, independently of the target context.
// Frozen: the cells hold only the positions before the segment's first
// row (a drafter's query rows over its target's borrowed cache, which they
// never store): a cell is seen where it holds such a position, causal and
// within the window of the row's.
enum class MaskPolicy : std::int32_t { kCausal = 0, kBlock = 1, kFrozen = 2 };
inline constexpr const char* kCausalMaskName = "llmp.causal.mask";
inline constexpr const char* kCausalMaskElidedName = "llmp.causal.mask.elided";
ggml_tensor* CausalRingMask(ggml_context* context, ggml_tensor* positions, std::int64_t cells,
                            std::int32_t first_row, std::int32_t rows, std::int32_t capacity,
                            std::int32_t window, std::int32_t context_limit,
                            CausalMaskRows row_layout, ggml_type output_type = GGML_TYPE_F16,
                            MaskPolicy policy = MaskPolicy::kCausal);
ggml_tensor* CausalMask(ggml_context* context, ggml_tensor* positions, std::int64_t cells,
                        std::int32_t first_row, std::int32_t rows, std::int32_t capacity,
                        std::int32_t window, std::int32_t context_limit);
bool CausalMaskFits(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckCausalMask(const ggml_tensor* node);
std::expected<void, KernelFailure> RunCausalMask(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunCausalMaskElided(LaunchContext& launch, ggml_tensor* node);

// Structured decision mask (ir::MaskKind::kDecision) from 1D (owner_id, q_id)
// tag pairs: q_tags I32 [2, rows], cell_tags I32 [2, cells] -> F16/F32
// [cells, rows]. When rows >= kDecisionMaskFa2MinRows or cells >=
// kDecisionMaskFa2MinCells, FA2 runs analytically from the 1D tag pairs and
// the 2D mask is elided (0 bytes allocated).
inline constexpr const char* kDecisionMaskName = "llmp.decision.mask";
inline constexpr const char* kDecisionMaskElidedName = "llmp.decision.mask.elided";
inline constexpr std::int64_t kDecisionMaskFa2MinRows = 64;
inline constexpr std::int64_t kDecisionMaskFa2MinCells = 2048;
ggml_tensor* DecisionMask(ggml_context* context, ggml_tensor* q_tags, ggml_tensor* cell_tags,
                          std::int64_t rows, std::int64_t cells,
                          ggml_type output_type = GGML_TYPE_F16);
bool DecisionMaskFits(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckDecisionMask(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckDecisionMaskElided(const ggml_tensor* node);
std::expected<void, KernelFailure> RunDecisionMask(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunDecisionMaskElided(LaunchContext& launch, ggml_tensor* node);

// The operation a GGML_OP_CUSTOM node names, or kNone.
LlmpOp LlmpOpOf(const ggml_tensor* node);
// The norms' epsilon, which their builders store after GGML's custom
// parameters.
float LlmpOpEps(const ggml_tensor* node);
// The routed-expert operations' integer parameters, stored in the same
// place: index 0 to 7.
std::int32_t LlmpOpInt(const ggml_tensor* node, int index);
float LlmpOpFloat(const ggml_tensor* node, int index);

// The most columns a graph's own llmp.mxfp8.mul_mat_vec takes: past them
// a chunk's MXFP8 products run on tensor cores.
inline constexpr std::int64_t kMxfp8VecColumns = 8;
// The most columns the kernel takes: a Qwen3.8 wave's shared products
// join up to four requests' verify rows. Each
// column's arithmetic is the eight-column kernel's.
inline constexpr std::int64_t kMxfp8VecWaveColumns = 16;
// The rows from which llmp.nvfp4.gemm.cutlass runs: kernels/common/
// nvfp4_gemm_band.h Nvfp4GemmMinRows (by the weight's outputs, measured).

// Builders. `codes` I8 [k, n], `x` F32 [k, t]. Scales are row-major I8
// [k / 32, n], or with scale_atoms, a flat I8 plane of SwizzledScaleBytes.
// The layout is independent of the vector launch schedule.
ggml_tensor* Mxfp8MulMatVec(ggml_context* context, ggml_tensor* codes, ggml_tensor* scales,
                            ggml_tensor* x, bool scale_atoms = false);
// `table` I8 [values / 2 + values / 16, rows], `ids` I32 [n], `scale` F32
// [1]: F32 [values, n]. Invalid IDs write zeros, matching the generic
// decode row gather (which also accepts an optional bad-ID flag).
ggml_tensor* Nvfp4Rows(ggml_context* context, ggml_tensor* table, ggml_tensor* ids,
                       ggml_tensor* scale, std::int64_t values);
// llmp.qrows.get_rows: rows of a table in one of GGML's 32-value block
// types (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL) as F32, each value as GGML's
// dequantization gives it (dequantize.cuh; IQ4_NL's kvalues_iq4nl times
// its block's scale): a GGUF checkpoint's n-gram table, whose 160-value
// rows are not the whole 256-value super-blocks GGML's own get_rows
// dequantizes these i-quants in (getrows.cu k_get_rows_kq). `table` [values,
// rows] of such a type (packed), `ids` I32 [n]: F32 [values, n]. Rows of a
// multiple of 32 values, at most 1,024; an id outside the table gives NaN
// rather than a read out of bounds.
ggml_tensor* QRows(ggml_context* context, ggml_tensor* table, ggml_tensor* ids);
// `x` F32 [n, rows], its rows packed but any whole number of floats apart
// (at least n: a view of the first n values of wider rows reads in place):
// I32 [rows]; with `probability`, I32 [2 · rows]: the
// indices, then each row's softmax probability of its highest value (F32
// bits; 0 for a row of NaN), the drafter's confidence that TensorFold's
// adaptive window reads (docs/experiments/tensorfold-techniques/).
// Plain host greedy uses max_element: a NaN in column zero keeps index zero;
// later NaNs never replace a non-NaN incumbent. Draft/verify callers retain
// the original flavor, which ignores every NaN before its reduction.
enum class ArgmaxFlavor : std::int32_t { kNative = 0, kHostGreedy = 1 };
ggml_tensor* Argmax(ggml_context* context, ggml_tensor* x, bool probability = false,
                    ArgmaxFlavor flavor = ArgmaxFlavor::kNative);
// Each row's sampled (or forced) token and scores (IR kSample's kRows kind,
// T6a): `logits` F32 [vocabulary, rows] (packed rows, any whole-float row
// stride), `rows` I32 [kSampleRowWords, rows] (execution/sampling.h's
// PackSampleRow), into I32 [kSampleRecordWords, rows], each row's
// SampleRecord with up to kSampleTopMost top pairs (T6a-3).
inline constexpr std::int64_t kSampleRowWords = 12;
inline constexpr std::int64_t kSampleTopMost = 20;
inline constexpr std::int64_t kSampleRecordWords = 10 + (2 * kSampleTopMost);
ggml_tensor* SampleRows(ggml_context* context, ggml_tensor* logits, ggml_tensor* rows);

// The fusions. `res` F32 [width, hc, t], `out` F32 [width, t], `inject` F32
// [hc, t]: F32 [width, hc, t].
ggml_tensor* HcCombine(ggml_context* context, ggml_tensor* res, ggml_tensor* out,
                       ggml_tensor* inject);
// `x` F32 [width, hc, t], `weight` F32 [width · hc]: [width · hc, t] of
// `type` (F32 or BF16). Positive extents must fit signed byte indexing.
bool HcNormExtents(std::uint64_t width, std::uint64_t streams, std::uint64_t rows);
ggml_tensor* HcNorm(ggml_context* context, ggml_tensor* x, ggml_tensor* weight, float eps,
                    ggml_type type);
// `x` and `weight` as HcNorm's, `gate` F32 [width · hc, t] (before its
// sigmoid): F32 [width, t].
ggml_tensor* HcMix(ggml_context* context, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* gate,
                   float eps);
// `gate` and `up` F32 [n, used, t] (the experts' raw products), `ids` I32
// [used, t] (rows may be strided), `gate_scale` and `up_scale` F32
// [experts]: F32 [n, used, t].
ggml_tensor* MoeGlu(ggml_context* context, ggml_tensor* gate, ggml_tensor* up, ggml_tensor* ids,
                    ggml_tensor* gate_scale, ggml_tensor* up_scale, bool relu2 = false,
                    ggml_type type = GGML_TYPE_F32);
// `down` F32 [width, used, t], `ids` as MoeGlu's, `down_scale` F32
// [experts] (or null: experts without global scales, a GGUF checkpoint's,
// whose sum is GGML's unfused nodes' without the scale's product),
// `weights` F32 [1, used, t] (or null: an unweighted sum), `shared` F32
// [width, t], `shared_gate` F32 [1, t] (before its sigmoid; or null: the
// shared product added as it is): F32 [width, t].
ggml_tensor* MoeCombine(ggml_context* context, ggml_tensor* down, ggml_tensor* ids,
                        ggml_tensor* down_scale, ggml_tensor* weights, ggml_tensor* shared,
                        ggml_tensor* shared_gate);
// `x` F32: BF16 of its shape.
ggml_tensor* ToBf16(ggml_context* context, ggml_tensor* x);
// `weights` BF16 [k, n], `x` BF16 [k, t]: `type` (F32, or BF16 for the fast
// path's hyper-connection gate) [n, t].
ggml_tensor* GemmBf16(ggml_context* context, ggml_tensor* weights, ggml_tensor* x,
                      ggml_type type = GGML_TYPE_F32);
// `weights` block-quantized [k, n], `x` BF16/F16 [k, t] (t > 16): `type`
// (F32, or matching half) [n, t]. Dequantizes `weights` once to transient half
// scratch, then runs cuBLAS.
ggml_tensor* GemmBf16Quant(ggml_context* context, ggml_tensor* weights, ggml_tensor* x,
                           ggml_type type = GGML_TYPE_F32);
bool IsGgmlHalfDequantType(ggml_type type);

// Compact metadata stamped into an affine SelectedNode's op_params when
// lowering folds an affine hc_down / hc_up product into llmp.hc.corridor.tiled.
inline constexpr std::uint32_t kHcAffineWeightTag = 0x48434146U;  // "HCAF"
struct HcAffineWeightMeta {
  std::uint32_t tag = 0;
  std::uint32_t k = 0;
  std::uint32_t n = 0;
  std::uint8_t bits = 0;        // 2, 3, 4, 5, 6, 8
  std::uint8_t scale_elem = 0;  // 1 = F16, 2 = BF16, 3 = F32
  std::uint8_t zero_point = 0;  // 0 = bias mode, 1 = zero-point mode
  std::uint8_t has_bias = 0;    // 1 if biases/zeros part is present
  std::uint32_t group = 0;      // group size (>= 16, k % group == 0)
  std::uint8_t codes_src = 0;   // index in node->src[]
  std::uint8_t scales_src = 0;  // index in node->src[]
  std::uint8_t bias_src = 0;    // index in node->src[] (valid iff has_bias)
  std::uint8_t x_src = 0;       // index in node->src[] for activation input
  std::uint32_t row_bytes = 0;
  std::uint32_t scale_row_bytes = 0;
  std::uint32_t bias_row_bytes = 0;
};
static_assert(sizeof(HcAffineWeightMeta) <= GGML_MAX_OP_PARAMS);
std::optional<HcAffineWeightMeta> TryReadHcAffineWeightMeta(const ggml_tensor* node);
void WriteHcAffineWeightMeta(ggml_tensor* node, const HcAffineWeightMeta& meta);
void ClearHcAffineWeightMeta(ggml_tensor* node);
// The same product, which up to kGemvBf16FastColumns columns (and k at most
// kGemvBf16MaxK) runs llmpalooza's BF16 vector kernel instead of cuBLAS (the
// fast graph's hyper-connection products; other sums' order than cuBLAS's).
// The kernel itself takes up to kGemvBf16Columns.
inline constexpr std::int64_t kGemvBf16Columns = 8;
// The columns up to which GemvBf16 nodes take the vector kernel: one (a
// decode step). At a 3-row verify its down product read x 3 times a block
// and took 4.63 ms a verify against cuBLAS's 3.1 (nsys, spark-b,
// 2026-09-28), so wider nodes run cuBLAS.
inline constexpr std::int64_t kGemvBf16FastColumns = 1;
inline constexpr std::int64_t kGemvBf16MaxK = 20480;
ggml_tensor* GemvBf16(ggml_context* context, ggml_tensor* weights, ggml_tensor* x,
                      ggml_type type = GGML_TYPE_F32);
// Whether a llmp.gemm.bf16 node was built by GemvBf16.
bool IsGemvBf16(const ggml_tensor* node);
// A GemvBf16 node that takes the vector kernel at every width it takes (up
// to kGemvBf16Columns), each column as it is alone: several owners' rows,
// each owner's one row as its lone step computes it (today's Qwen3.8
// waves keep the product per slot).
void SetGemvBf16Wide(ggml_tensor* node);
bool GemvBf16Wide(const ggml_tensor* node);
// Exact existing adaptive dispatch predicate, after CheckGemmBf16. False
// retains cuBLAS fallback, including for ordinary wide-flag callers.
bool UsesGemvBf16Vector(const ggml_tensor* node);
// Actual vector schedule resource bounds, shared by capability and binding.
bool GemvBf16VectorExtents(std::uint64_t k, std::uint64_t columns);
std::expected<void, KernelFailure> CheckGemvBf16Vector(const ggml_tensor* node);

// Split-K factor for GemvBf16SplitKPartKernel (1 when split-K is not used).
inline constexpr int GemvBf16SplitK(int n, int k, int sms) {
  const int vectors = k / 8;
  if (vectors <= 32 * 12 || sms <= 0 || n <= 0 || n >= sms || vectors < 256) {
    return 1;
  }
  return std::min(16, std::min(std::max(1, sms / n), std::max(1, vectors / 64)));
}

// Column template bucket chosen by LaunchGemvBf16As for `t` columns.
inline constexpr int GemvBf16ColsBucket(int t) {
  if (t <= 1) return 1;
  if (t == 2) return 2;
  if (t <= 4) return 4;
  return 8;
}

// 256-byte-aligned pool scratch bytes required by LaunchGemvBf16Cols's
// split-K partial buffer (0 when split-K is not used).
inline constexpr std::uint64_t GemvBf16SplitKScratchBytes(int n, int k, int t, int sms) {
  const int split_k = GemvBf16SplitK(n, k, sms);
  if (split_k <= 1) return 0;
  const std::uint64_t cols = static_cast<std::uint64_t>(GemvBf16ColsBucket(t));
  const std::uint64_t raw_bytes =
      static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(split_k) * cols * sizeof(float);
  return (raw_bytes + 255ULL) & ~std::uint64_t{255};
}

// The host checks: operands bound, typed and shaped as above, packed where
// the kernels read them with vector loads (codes and x rows 16-byte
// aligned), extents within the kernels' 32-bit indexing, and outputs
// disjoint from their operands. The row lookup's ids are not read here:
// the caller builds them within the table (the n-gram hash over the
// offsets and sizes the stored spec's side.ngram holds); the kernel writes NaN for
// an id outside the table rather than read out of bounds.
enum class Mxfp8VecSchedule { kDefault, kRows1Warps4, kRows2Warps4, kRows4Warps4 };
// Both launch helpers round N with signed (N + (warps * rows_per_warp - 1)).
// Admission must reserve only the padding of the concrete launch, including
// the default wide dispatch's N classes. Call after validating the schedule.
constexpr std::uint64_t Mxfp8VecGridPadding(Mxfp8VecSchedule schedule, std::uint64_t columns,
                                            std::uint64_t outputs) {
  switch (schedule) {
    case Mxfp8VecSchedule::kRows1Warps4:
      return (4 * 1) - 1;
    case Mxfp8VecSchedule::kRows2Warps4:
      return (4 * 2) - 1;
    case Mxfp8VecSchedule::kRows4Warps4:
      return (4 * 4) - 1;
    case Mxfp8VecSchedule::kDefault:
      if (columns == 1) return (4 * 1) - 1;
      if (columns <= 4) return (4 * 4) - 1;
      if (columns <= 8) return (4 * 2) - 1;
      if (outputs >= 4096) return (16 * 2) - 1;
      if (outputs >= 256) return (4 * 4) - 1;  // Also 8 * 2 for N >= 2048.
      return (4 * 1) - 1;
  }
  return 0;
}
std::expected<void, KernelFailure> CheckMxfp8MulMatVec(
    const ggml_tensor* node, Mxfp8VecSchedule schedule = Mxfp8VecSchedule::kDefault);
std::expected<void, KernelFailure> CheckNvfp4Rows(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckQRows(const ggml_tensor* node);
// Packed F32 rows of at most 2^31 - 1 values into a packed I32 row of one
// index a row, at most 2^31 - 1 rows.
std::expected<void, KernelFailure> CheckArgmax(const ggml_tensor* node);
// As CheckArgmax's rows (at most 2^30 logits a row), with packed I32
// parameters and a packed record a row.
std::expected<void, KernelFailure> CheckSampleRows(const ggml_tensor* node);
// The fusions' checks: every operand bound, typed and shaped as its
// builder's, packed (the expert ids may have a longer row stride), 16-byte
// aligned where a kernel loads four floats, within 32-bit grids, and the
// output disjoint from every operand. The expert ids are not read here: the
// kernels write NaN for an id outside the scales rather than read out of
// bounds. HC norms repeat GGML's 256/1024-thread RMS reduction according to
// row width; positive dimensions must fit complete signed byte indexing.
inline constexpr int kPleOwnersMax = 4;
struct PleMixLayout {
  std::int64_t width = 0;
  std::int64_t hc = 0;
  std::int64_t rows = 0;
  static constexpr std::uint64_t Align(std::uint64_t b) { return (b + 255) / 256 * 256; }
  static constexpr std::uint64_t residual() { return 0; }
  std::uint64_t normalized() const {
    return Align(static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(hc) *
                 static_cast<std::uint64_t>(rows) * sizeof(float));
  }
  std::uint64_t gate() const {
    return Align(normalized() +
                 (static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(hc) *
                  static_cast<std::uint64_t>(rows) * sizeof(float)));
  }
  std::uint64_t bytes() const {
    return Align(gate() + (static_cast<std::uint64_t>(hc) * static_cast<std::uint64_t>(rows) *
                           sizeof(float)));
  }
};
ggml_tensor* PleMix(ggml_context* context, ggml_tensor* residual, ggml_tensor* key_raw,
                    ggml_tensor* value, ggml_tensor* norm_key, ggml_tensor* norm_query,
                    ggml_tensor* norm_conv, ggml_tensor* conv_w,
                    std::span<ggml_tensor* const> histories, std::int64_t conv, std::int64_t dil,
                    float eps);
std::expected<void, KernelFailure> CheckPleMix(const ggml_tensor* node);
std::expected<void, KernelFailure> RunPleMix(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> CheckHcCombine(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckHcNorm(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckHcNormBf16In(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckHcMix(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckHcMixBf16In(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMoeGlu(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMoeCombine(const ggml_tensor* node);
inline constexpr std::string_view kMoeCombineAddName = "llmp.moe.combine_add";
inline constexpr std::string_view kMoeCombineHcName = "llmp.moe.combine_hc";
inline constexpr std::string_view kMoeCombineHcBf16OutName = "llmp.moe.combine_hc.bf16_out";
inline constexpr std::string_view kMoeCombineHcBf16Name = "llmp.moe.combine_hc.bf16";
inline constexpr std::string_view kMoeCombineHcBf16InName = "llmp.moe.combine_hc.bf16_in";
inline constexpr std::string_view kHcCombineBf16OutName = "llmp.hc.combine.bf16_out";
inline constexpr std::string_view kHcCombineBf16Name = "llmp.hc.combine.bf16";
inline constexpr std::string_view kHcCombineBf16InName = "llmp.hc.combine.bf16_in";
inline constexpr std::string_view kHcNormBf16InName = "llmp.hc.norm.bf16_in";
inline constexpr std::string_view kHcMixBf16InName = "llmp.hc.mix.bf16_in";
inline constexpr std::string_view kMoeCombineHcPrepName = "llmp.moe.combine_hc_prep";
inline constexpr std::string_view kMoeCombineHcPrepBf16OutName =
    "llmp.moe.combine_hc_prep.bf16_out";
inline constexpr std::string_view kMoeCombineHcPrepBf16Name = "llmp.moe.combine_hc_prep.bf16";
inline constexpr std::string_view kMoeCombineHcPrepBf16InName = "llmp.moe.combine_hc_prep.bf16_in";
inline constexpr std::string_view kHcPrepBf16OutName = "llmp.hc.prep.bf16_out";
inline constexpr std::string_view kHcPrepBf16Name = "llmp.hc.prep.bf16";
inline constexpr std::string_view kHcPrepBf16InName = "llmp.hc.prep.bf16_in";
inline constexpr std::string_view kHcCorridorTiledName = "llmp.hc.corridor.tiled";
inline constexpr std::string_view kHcCorridorTiledBf16OutName = "llmp.hc.corridor.tiled.bf16_out";
inline constexpr std::string_view kHcCorridorTiledBf16Name = "llmp.hc.corridor.tiled.bf16";
inline constexpr std::string_view kHcCorridorTiledBf16InName = "llmp.hc.corridor.tiled.bf16_in";
inline constexpr std::string_view kHcCorridorElidedName = "llmp.hc.corridor.elided";
bool MoeCombineAddPairs(const ggml_tensor* combine, const ggml_tensor* add);
std::expected<void, KernelFailure> CheckMoeCombineAdd(const ggml_tensor* combine,
                                                      const ggml_tensor* add);
bool MoeCombineHcPairs(const ggml_tensor* combine, const ggml_tensor* hc);
std::expected<void, KernelFailure> CheckMoeCombineHc(const ggml_tensor* combine,
                                                     const ggml_tensor* hc);
bool HcPrepFastEligible(const ggml_tensor* prep);
const ggml_tensor* HcPrepCombineOutTensor(const ggml_tensor* prep);
std::expected<void, KernelFailure> CheckHcPrepBf16(const ggml_tensor* node, bool bf16_in,
                                                   bool bf16_out);
bool MoeCombineHcPrepPairs(const ggml_tensor* combine, const ggml_tensor* prep);
std::expected<void, KernelFailure> CheckMoeCombineHcPrep(const ggml_tensor* combine,
                                                         const ggml_tensor* prep);
// Sub-chunk wave size B_T (multiple of 128) for L2-resident HC corridor
// strip-mining, computed from queried device L2 cache budget. Returns total_t
// when tiling is unnecessary or weights exceed the L2 budget.
std::int64_t HcCorridorTileRows(std::uint64_t l2_bytes, std::int64_t hw, std::uint64_t w_down_bytes,
                                std::uint64_t w_up_bytes, std::int64_t total_t, bool fused_fold);
std::expected<void, KernelFailure> CheckHcCorridorTiled(std::span<const ggml_tensor* const> nodes,
                                                        bool bf16_in, bool bf16_out);
std::expected<std::uint64_t, KernelFailure> PlanHcCorridorTiled(
    std::span<const ggml_tensor* const> nodes, bool bf16_in, bool bf16_out);
std::expected<void, KernelFailure> CheckBf16(const ggml_tensor* node);
// And the product's: cuBLAS's int extents, and both operands' rows k
// elements apart (packed).
std::expected<void, KernelFailure> CheckGemmBf16(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGemmBf16Quant(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanGemmBf16Quant(const ggml_tensor* node);

// llmp.gated_delta_net.columns: a second implementation of GGML's
// gated_delta_net node (the GGML implementation is ggml.gated_delta_net,
// ops_ext.h), the same arithmetic per value column as upstream's kernel at
// 128-wide heads, with several columns a warp (llmp_fused.cu), for one
// sequence, a scalar gate and no state snapshots. Its checks are GGML's
// (validate_ext.h CheckGatedDeltaNet) and those restrictions;
// GatedDeltaNetColumnsFits says whether the node has that shape (the plan's
// structural choice).
bool GatedDeltaNetColumnsFits(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGatedDeltaNetColumns(const ggml_tensor* node);
// llmp.gated_delta_net.lanes: the same recurrence with each value column
// split over 8 lanes of 16 rows, for prefill (more than
// kGatedDeltaNetLanesTokens tokens; the plan's structural choice): fewer
// shuffles, its F32 sums in another order than upstream's, so not bit for
// bit (NMSE against FP64 as upstream's; tests/unit/qwen38_fused_test.cc).
// Its checks are the columns kernel's, and q, k, v and the state 16-byte
// aligned at 16-byte strides for its vector loads.
inline constexpr std::int64_t kGatedDeltaNetLanesTokens = 16;
bool GatedDeltaNetLanesFits(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGatedDeltaNetLanes(const ggml_tensor* node);
// llmp.gated_delta_net.chunked: the same recurrence in 64-token chunks on
// tensor cores (gdn_chunked.cu: the WY/UT form, the state F32 in the
// accumulators), for prefill of at least kGatedDeltaNetChunkedTokens tokens
// (the plan's structural choice, docs/experiments/m35-gdnp). Not bit for bit:
// every product operand enters as a BF16 pair (hi + lo, three MMAs) and v in
// F32, NMSE about 6e-11 against the FP64 recurrence. Its checks are the
// lanes kernel's (16-byte aligned q, k, v and state); its launch needs
// GatedDeltaNetChunkedSharedBytes of opt-in shared memory a block (every
// build architecture, sm_86 and sm_121, has 99 KB) and refuses otherwise.
inline constexpr std::int64_t kGatedDeltaNetChunkedTokens = 64;
bool GatedDeltaNetChunkedFits(const ggml_tensor* node);
std::size_t GatedDeltaNetChunkedSharedBytes();
std::expected<void, KernelFailure> CheckGatedDeltaNetChunked(const ggml_tensor* node);
// llmp.kda.step and llmp.kda.chunk (kda.cu): vector-gate KDA implementations
// of GGML_OP_GATED_DELTA_NET when g->ne[0] == head_dim. llmp.kda.step keeps
// the F32 state in registers across tokens (decode and short sequences);
// llmp.kda.chunk runs 32-token WY/UT chunks on BF16-pair tensor cores for
// prefill from kKdaChunkTokens tokens.
inline constexpr std::int64_t kKdaChunkTokens = 32;
bool KdaStepFits(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckKdaStep(const ggml_tensor* node);
bool KdaChunkFits(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckKdaChunk(const ggml_tensor* node);
// Direct-state fused KDA recurrence (ir FusedKind::kGdnStep with vector gate
// g[d,h,t,1]): reads state in-place, optionally writes it back when
// write_state is set (op_params[0] == 0), and skips writing dst when
// state_only is set (op_params[1] != 0).
ggml_tensor* KdaFusedStep(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                          ggml_tensor* g, ggml_tensor* beta, ggml_tensor* state, bool write_state,
                          bool state_only);
std::expected<void, KernelFailure> CheckKdaFusedStep(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckKdaFusedChunk(const ggml_tensor* node);
// llmp.gdn.chunk (ir kGdnChunk; gdn_chunked.cu): llmp.gdn.conv folded into
// the chunked recurrence's loads. x F32 or BF16 [channels, t] (the qkv rows
// before the convolution), its history F32 [3 · channels] and weight F32
// [4, channels]; q (channels 0 ..) and k (k_heads · 128 ..) of k_heads key
// heads L2-normed (rms_norm with eps, times l2_scale), v the remaining
// v_heads; value head h reads key head h / (v_heads / k_heads) when
// `grouped`, else h % k_heads; g and beta F32 [1, v_heads, t] and the state
// F32 [128, 128, v_heads]. F32 [128 · v_heads · t + 128 · 128 · v_heads]:
// the attention then the new state, as ggml_gated_delta_net lays them out.
// From kGatedDeltaNetChunkedTokens tokens.
// With a gate (GDNP3), the attention's place holds llmp.gdn.norm_gate of it
// instead: each head's RMS norm (norm eps) times w F32 [128] and sigmoid(z)
// (fn 1) or SiLU(z) (fn 2), z F32 or BF16 [128, v_heads, t] packed.
struct GdnChunkShape {
  std::int64_t k_heads = 0;
  std::int64_t v_heads = 0;
  bool grouped = false;
  float eps = 0.0f;
  float l2_scale = 1.0f;
  std::int32_t gate = 0;
  float norm_eps = 0.0f;
  bool out_bf16 = false;
};
// The fewest rows the gated form is selected for: its screen (GDNP3,
// docs/experiments/m35-gdnp part 4) won with disjoint ranges from 1,024 rows
// on GB10 (512 overlapped).
inline constexpr std::int64_t kGdnChunkGateRows = 1024;
// GDN86 (docs/experiments/m35-gdn86): on sm_86 only the ungated llmp.gdn.chunk
// over F32 rows is selected, from this many rows (1,024 overlapped its
// unfused arm; BF16 rows and the gated form lost at every count).
inline constexpr std::int64_t kGdnChunkSm86Rows = 2048;
struct GdnChunkGate {
  ggml_tensor* z = nullptr;
  ggml_tensor* w = nullptr;
  std::int32_t fn = 0;
  float eps = 0.0f;
  bool out_bf16 = false;
};
ggml_tensor* GdnChunk(ggml_context* context, ggml_tensor* x, ggml_tensor* history,
                      ggml_tensor* weight, ggml_tensor* g, ggml_tensor* beta, ggml_tensor* state,
                      std::int64_t k_heads, bool grouped, float eps, float l2_scale,
                      const GdnChunkGate& gate = {});
GdnChunkShape GdnChunkShapeOf(const ggml_tensor* node);
// llmp.gdn.gate_products (ir kGdnGateProducts; gdn_chunked.cu, GDNP3): a
// Gated DeltaNet layer's alpha and beta products of x F32 [k, t] (weights
// BF16 or F16 [k, heads] each, x rounded to their type) with llmp.gdn.gates'
// epilogue: F32 [heads, t, 2], the decay's log softplus(alpha + dt_bias) · a
// (dt_bias F32 or BF16, a F32 [heads]) then sigmoid(beta).
// The fewest rows llmp.gdn.gate_products is selected for (its screen).
inline constexpr std::int64_t kGdnGateProductsRows = 1024;
// On sm_86 (GDN86): F16 weights only, from this many rows (1,024 lost).
inline constexpr std::int64_t kGdnGateProductsSm86Rows = 2048;
ggml_tensor* GdnGateProducts(ggml_context* context, ggml_tensor* x, ggml_tensor* alpha_w,
                             ggml_tensor* beta_w, ggml_tensor* dt_bias, ggml_tensor* ssm_a);
std::expected<void, KernelFailure> CheckGdnGateProducts(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGdnChunk(const ggml_tensor* node);

// And two more fusions of Qwen3.8's Gated DeltaNet nodes, the same
// arithmetic in the same order:
//   llmp.gdn.conv       the causal convolution over the conv state's
//                         history then the chunk's rows (ssm_conv), its
//                         silu, and the query and key heads' L2 norm
//                         (rms_norm with eps / d, times 1 / sqrt(d)), read
//                         straight from the rows (no transposed copy or
//                         concatenation);
//   llmp.gdn.norm_gate  each head's rms_norm times the norm weight times
//                         sigmoid(z) or SiLU(z), in F32 or rounded to BF16 (the output
//                         projection's input), or (the fast graph's)
//                         quantized to MXFP8 for the tensor-core product
//                         (mxfp8_cutlass.h RowsLayout, as
//                         llmp.mxfp8.quantize quantizes).
// The fast graph's QKV and z rows may be BF16 (its tensor-core products'
// output), and its convolution history is stored by
//   llmp.gdn.history    the chunk's last k - 1 rows transposed into the
//                         conv state's layout, in F32.
// `x` F32 or BF16 [channels, t] (the QKV rows), `history` F32 [(k - 1) ·
// channels] (the conv state: tap j of channel c at c · (k - 1) + j),
// `weight` F32 [k, channels], `qk_channels` the leading channels (query and
// key heads of `head` values) that are normalized: F32 [channels, t].
ggml_tensor* GdnConv(ggml_context* context, ggml_tensor* x, ggml_tensor* history,
                     ggml_tensor* weight, std::int64_t qk_channels, std::int64_t head, float eps,
                     float scale);
// `o` F32 [d, heads, t] (packed), `weight` F32 [d], `z` F32 or BF16 [d ·
// heads, t]: [d · heads, t] of `type` (F32 or BF16), or with I8 the MXFP8
// rows' bytes. Gate selector: 0 sigmoid, 1 SiLU; other values are refused.
ggml_tensor* GdnNormGate(ggml_context* context, ggml_tensor* o, ggml_tensor* weight, ggml_tensor* z,
                         float eps, ggml_type type, std::int32_t gate = 0);
// `x` F32 or BF16 [channels, t], t at least k - 1: F32 [(k - 1) · channels,
// 1]; or, given the old `history` (the conv state, F32 [(k - 1) ·
// channels]), any t: the last k - 1 of its taps followed by the rows (the
// fast graph's decode, whose chunks are shorter than the history).
ggml_tensor* GdnHistory(ggml_context* context, ggml_tensor* x, std::int64_t taps,
                        ggml_tensor* history = nullptr);
// The IR encodes taps as U32. All packed byte extents fit signed GGML
// offsets; the runtime loop uses wide indices outside the original I32 domain.
constexpr bool GdnHistoryShapeFits(std::uint64_t channels, std::uint64_t rows, std::uint64_t taps,
                                   std::uint64_t row_element_bytes, bool with_history) {
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  return channels > 0 && rows > 0 && taps > 0 && taps <= UINT32_MAX &&
         (row_element_bytes == 2 || row_element_bytes == 4) &&
         channels <= max / sizeof(float) / taps && channels <= max / row_element_bytes / rows &&
         (with_history || rows >= taps);
}
constexpr bool GdnHistoryNarrowIndices(std::uint64_t channels, std::uint64_t rows,
                                       std::uint64_t taps) {
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  // Blocks(channels, 256), and the old loop's t+j, both use signed ints.
  return channels <= max - 255 && taps > 0 && taps <= max && rows <= max - (taps - 1);
}
std::uint32_t GdnHistoryTaps(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGdnConv(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGdnNormGate(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGdnHistory(const ggml_tensor* node);
//   llmp.gdn.gates     Two pointwise chains, with the
//                        original F32 rounding: sigmoid(beta) and
//                        softplus(alpha + dt_bias) * ssm_a.
// `alpha`, `beta` F32 [heads, rows], `dt_bias`, `ssm_a` F32 [heads]:
// F32 [heads, rows, 2], gate in the first plane and beta in the second.
// Both planes and their byte strides must fit GGML's signed offset range.
constexpr bool GdnGatesShapeFits(std::uint64_t heads, std::uint64_t rows) {
  constexpr auto max_values =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / (2 * sizeof(float));
  return heads > 0 && heads <= max_values && rows > 0 && rows <= max_values / heads;
}
// Returns nullptr for invalid operand shapes, before GGML allocates metadata.
ggml_tensor* GdnGates(ggml_context* context, ggml_tensor* alpha, ggml_tensor* beta,
                      ggml_tensor* dt_bias, ggml_tensor* ssm_a);
std::expected<void, KernelFailure> CheckGdnGates(const ggml_tensor* node);

// llmp.kda.decay_gate (ir kKdaDecayGate): F32 [D, H, T] out_scale * sigmoid((x + dt_b) *
// (a_scale * a_in)), with broadcast along D and/or T for dt_b and a_in.
ggml_tensor* KdaDecayGate(ggml_context* context, ggml_tensor* x, ggml_tensor* dt_b,
                          ggml_tensor* a_in, float out_scale, float a_scale);
std::expected<void, KernelFailure> CheckKdaDecayGate(const ggml_tensor* node);
std::expected<void, KernelFailure> RunKdaDecayGate(LaunchContext& launch, ggml_tensor* node);
//   llmp.gdn.step      the fast graph's decode form of the gated delta rule
//                        (up to kGatedDeltaNetLanesTokens tokens): the
//                        llmp.gated_delta_net.columns recurrence, the same
//                        arithmetic, but the new state written over `state`
//                        in place, so decode neither writes the state into
//                        the node's output nor copies it back with set_rows
//                        (TensorFold's double-buffered state, taken as an
//                        in-place update: half the state traffic); without
//                        `write_state` (a speculative verify's, whose kept
//                        rows' state the commit writes) the state is read
//                        and not written at all.
// `q`, `k` F32 [128, qk heads, t] and `v` F32 [128, heads, t] (views with
// contiguous rows), `g` and `beta` F32 [1, heads, t], `state` F32 or F16
// [128, 128, heads] (packed, written; an F16 state, components/gdn.cc's
// state_encoding, is widened on load and rounded to nearest once on store,
// the arithmetic F32's): F32 [128, heads, t], the attention output.
ggml_tensor* GdnStep(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                     ggml_tensor* g, ggml_tensor* beta, ggml_tensor* state, bool write_state = true,
                     bool state_only = false, bool grouped = false);
std::expected<void, KernelFailure> CheckGdnStep(const ggml_tensor* node);
// The most owners an owner cohort's node takes (ir::kGdnOwnersMax).
inline constexpr int kGdnOwnersMax = 7;
// An owner cohort's convolutions (ir kGdnOwnersConv): `x` F32 or BF16
// [channels, owners · n] (owner o's rows at o · n), `weight` F32 [4,
// channels], `histories` each an owner's F32 [3 · channels] (written in
// place with its next history): F32 [channels, owners · n], each owner's
// GdnConv. Null past kGdnOwnersMax owners.
ggml_tensor* GdnOwnersConv(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                           std::span<ggml_tensor* const> histories, std::int64_t qk_channels,
                           std::int64_t head, float eps, float scale, bool write = true);
std::expected<void, KernelFailure> CheckGdnOwnersConv(const ggml_tensor* node);
// An owner cohort's recurrences (ir kGdnOwnersStep): `conv` F32 [channels,
// owners · n] (GdnOwnersConv's), `g` and `beta` F32 [1, heads, owners · n],
// `states` each an owner's F32 [128, 128, heads] (or every owner's F16, as
// GdnStep's; written in place): F32 [128, heads, owners · n], each owner's
// GdnStep. Null past kGdnOwnersMax owners.
ggml_tensor* GdnOwnersStep(ggml_context* context, ggml_tensor* conv, ggml_tensor* g,
                           ggml_tensor* beta, std::span<ggml_tensor* const> states,
                           std::int64_t k_heads, bool grouped, bool write = true);
std::expected<void, KernelFailure> CheckGdnOwnersStep(const ggml_tensor* node);
class LaunchContext;
std::expected<void, KernelFailure> RunGdnOwnersConv(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGdnOwnersStep(LaunchContext& launch, ggml_tensor* node);
inline constexpr int kGdnOwnersCommitHistMax = 5;
inline constexpr int kGdnOwnersCommitStepMax = 4;
ggml_tensor* GdnOwnersCommitHist(ggml_context* context, ggml_tensor* positions,
                                 std::span<ggml_tensor* const> pairs, std::int64_t max_rows,
                                 std::int64_t first_owner, std::int64_t taps);
std::expected<void, KernelFailure> CheckGdnOwnersCommitHist(const ggml_tensor* node);
std::expected<void, KernelFailure> RunGdnOwnersCommitHist(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* GdnOwnersCommitStep(ggml_context* context, ggml_tensor* positions,
                                 std::span<ggml_tensor* const> quads, std::int64_t k_heads,
                                 std::int64_t max_rows, std::int64_t first_owner, bool grouped);
std::expected<void, KernelFailure> CheckGdnOwnersCommitStep(const ggml_tensor* node);
std::expected<void, KernelFailure> RunGdnOwnersCommitStep(LaunchContext& launch, ggml_tensor* node);
// Vector-gate KDA owner-cohort recurrence (ir kGdnOwnersStep with g[128, H, owners * n, 1])
// and runtime-keep commit recurrence (ir kGdnOwnersCommitStep with gate[128 * H, max_rows]).
ggml_tensor* KdaOwnersStep(ggml_context* context, ggml_tensor* conv, ggml_tensor* g,
                           ggml_tensor* beta, std::span<ggml_tensor* const> states,
                           std::int64_t k_heads, bool grouped, bool write = true);
std::expected<void, KernelFailure> CheckKdaOwnersStep(const ggml_tensor* node);
std::expected<void, KernelFailure> RunKdaOwnersStep(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* KdaOwnersCommitStep(ggml_context* context, ggml_tensor* positions,
                                 std::span<ggml_tensor* const> quads, std::int64_t k_heads,
                                 std::int64_t max_rows, std::int64_t first_owner, bool grouped);
std::expected<void, KernelFailure> CheckKdaOwnersCommitStep(const ggml_tensor* node);
std::expected<void, KernelFailure> RunKdaOwnersCommitStep(LaunchContext& launch, ggml_tensor* node);
// Fused multi-owner GDN recurrence + gated output RMSNorm (F32, BF16,
// or MXFP8), paired by lowering when llmp.gdn.owners_step feeds llmp.gdn.norm_gate
// exclusively with 1..16 rows per owner.
inline constexpr std::string_view kGdnOwnersStepNormGateName = "llmp.gdn.owners_step_norm_gate";
bool GdnOwnersStepNormGatePairs(const ggml_tensor* step, const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> CheckGdnOwnersStepNormGate(const ggml_tensor* step,
                                                              const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> RunGdnOwnersStepNormGate(LaunchContext& launch,
                                                            ggml_tensor* step,
                                                            ggml_tensor* norm_gate);
// Fused single-owner GDN recurrence + gated output RMSNorm (F32, BF16,
// or MXFP8), paired by lowering when llmp.gdn.step (!state_only) feeds
// llmp.gdn.norm_gate exclusively with 1..16 tokens (e.g. MTP verify or C1 decode).
inline constexpr std::string_view kGdnStepNormGateName = "llmp.gdn.step_norm_gate";
bool GdnStepNormGatePairs(const ggml_tensor* step, const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> CheckGdnStepNormGate(const ggml_tensor* step,
                                                        const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> RunGdnStepNormGate(LaunchContext& launch, ggml_tensor* step,
                                                      ggml_tensor* norm_gate);
// Fused KDA chunked prefill + gated output RMSNorm (F32 or BF16), paired by
// lowering when llmp.kda.fused_chunk (!state_only) feeds llmp.gdn.norm_gate
// exclusively with 128-wide heads from 32 tokens.
inline constexpr std::string_view kKdaChunkNormGateName = "llmp.kda.chunk_norm_gate";
bool KdaChunkNormGatePairs(const ggml_tensor* chunk, const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> CheckKdaChunkNormGate(const ggml_tensor* chunk,
                                                         const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> RunKdaChunkNormGate(LaunchContext& launch, ggml_tensor* chunk,
                                                       ggml_tensor* norm_gate);
// Fused KdaDecayGate + KDA chunked prefill (with optional gated output RMSNorm),
// computing g = out_scale * sigmoid((alpha + dt_b) * (a_scale * a_in)) inline
// during KdaChunkKernel's gc_stage load to elide the F32 [D, H, T] g buffer.
inline constexpr std::string_view kKdaDecayChunkName = "llmp.kda.decay_chunk";
inline constexpr std::string_view kKdaDecayChunkNormGateName = "llmp.kda.decay_chunk_norm_gate";
bool KdaDecayChunkPairs(const ggml_tensor* decay, const ggml_tensor* chunk);
std::expected<void, KernelFailure> CheckKdaDecayChunk(const ggml_tensor* decay,
                                                      const ggml_tensor* chunk);
std::expected<void, KernelFailure> RunKdaDecayChunk(LaunchContext& launch, ggml_tensor* decay,
                                                    ggml_tensor* chunk);
bool KdaDecayChunkNormGatePairs(const ggml_tensor* decay, const ggml_tensor* chunk,
                                const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> CheckKdaDecayChunkNormGate(const ggml_tensor* decay,
                                                              const ggml_tensor* chunk,
                                                              const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> RunKdaDecayChunkNormGate(LaunchContext& launch,
                                                            ggml_tensor* decay, ggml_tensor* chunk,
                                                            ggml_tensor* norm_gate);
// Fused GdnConv + optional KdaDecayGate + KDA chunked prefill (with optional
// gated output RMSNorm), computing the 4-tap causal conv + SiLU (+ Q/K L2 norm)
// directly inside KdaChunkKernel<128> to eliminate the F32 [C, T] conv buffer.
inline constexpr std::string_view kKdaConvDecayChunkName = "llmp.kda.conv_decay_chunk";
inline constexpr std::string_view kKdaConvDecayChunkNormGateName =
    "llmp.kda.conv_decay_chunk_norm_gate";
bool KdaConvChunkPairs(const ggml_tensor* conv, const ggml_tensor* chunk);
std::expected<void, KernelFailure> CheckKdaConvDecayChunk(const ggml_tensor* conv,
                                                          const ggml_tensor* decay,
                                                          const ggml_tensor* chunk);
std::expected<void, KernelFailure> RunKdaConvDecayChunk(LaunchContext& launch, ggml_tensor* conv,
                                                        ggml_tensor* decay, ggml_tensor* chunk);
std::expected<void, KernelFailure> CheckKdaConvDecayChunkNormGate(const ggml_tensor* conv,
                                                                  const ggml_tensor* decay,
                                                                  const ggml_tensor* chunk,
                                                                  const ggml_tensor* norm_gate);
std::expected<void, KernelFailure> RunKdaConvDecayChunkNormGate(LaunchContext& launch,
                                                                ggml_tensor* conv,
                                                                ggml_tensor* decay,
                                                                ggml_tensor* chunk,
                                                                ggml_tensor* norm_gate);
// Fused single-token KdaOwnersStep (n == 1) with inline KdaDecayGate and/or
// inline sigmoid(beta), paired by lowering when g and/or beta are single-consumer
// dead tensors.
inline constexpr std::string_view kKdaOwnersStepFusedName = "llmp.kda.owners_step_fused";
bool KdaOwnersStepDecayPairs(const ggml_tensor* decay, const ggml_tensor* step);
bool KdaOwnersStepBetaSigmoidPairs(const ggml_tensor* beta_sig, const ggml_tensor* step);
std::expected<void, KernelFailure> CheckKdaOwnersStepFused(const ggml_tensor* decay,
                                                           const ggml_tensor* beta_sig,
                                                           const ggml_tensor* step);
std::expected<void, KernelFailure> RunKdaOwnersStepFused(LaunchContext& launch, ggml_tensor* decay,
                                                         ggml_tensor* beta_sig, ggml_tensor* step);
std::expected<void, KernelFailure> RunGdnGates(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGdnStep(LaunchContext& launch, ggml_tensor* node);

// Symmetric 16-bit 128-element block (Q16_0: FP32 scale + 128 I16 codes,
// stored as kQ16_0BlockI16 I16 elements per block along ne[0]) decode to F32
// and cache store.
inline constexpr std::int64_t kQ16_0BlockElements = 128;
inline constexpr std::uint64_t kQ16_0BlockBytes =
    sizeof(float) + (static_cast<std::uint64_t>(kQ16_0BlockElements) * sizeof(std::int16_t));
inline constexpr std::int64_t kQ16_0BlockI16 =
    static_cast<std::int64_t>(kQ16_0BlockBytes / sizeof(std::int16_t));
ggml_tensor* Q16_0Decode(ggml_context* context, ggml_tensor* src);
std::expected<void, KernelFailure> CheckQ16_0Decode(const ggml_tensor* node);
std::expected<void, KernelFailure> RunQ16_0Decode(LaunchContext& launch, ggml_tensor* node);

ggml_tensor* Q16_0Store(ggml_context* context, ggml_tensor* cache, ggml_tensor* src,
                        ggml_tensor* idx);
std::expected<void, KernelFailure> CheckQ16_0Store(const ggml_tensor* node);
std::expected<void, KernelFailure> RunQ16_0Store(LaunchContext& launch, ggml_tensor* node);

// Fused MLA latent KV cache preparation (ir kMlaKvPrep):
// kva F32 [kv_a_width, rows], kv_a_norm F32 [kv_lora_rank], positions I32 [rows],
// followed by 1..4 (cache F16 [kd, cells], store_ids I64/I32 [seg_rows]) pairs.
// Computes RMSNorm(kva[:kv_lora_rank]) * kv_a_norm and optional RoPE(kva[kv_lora_rank:kd])
// and writes F16 cells directly into each owner's cache. Aliases cache_0.
inline constexpr int kMlaKvPrepOwnersMax = 4;
ggml_tensor* MlaKvPrep(ggml_context* context, ggml_tensor* kva, ggml_tensor* kv_a_norm,
                       ggml_tensor* positions, std::span<ggml_tensor* const> owner_pairs, float eps,
                       float rope_base, float freq_scale, float ext_factor, float attn_factor,
                       float corr_lo, float corr_hi, bool neox, bool nope,
                       std::int32_t qk_rope_dim = -1);
std::expected<void, KernelFailure> CheckMlaKvPrep(const ggml_tensor* node);
std::expected<void, KernelFailure> RunMlaKvPrep(LaunchContext& launch, ggml_tensor* node);

// Fused MLA DSA indexer sparse mask expansion (ir kIndexerSparseMask):
// expands best I32 [top_groups, rows] + gmask F16 [read_groups|1, rows] +
// cm_rows F16 [read|1, rows] (+ optional tail_ids I32 [ratio - 1, rows])
// into packed F16 [read, rows].
inline constexpr std::string_view kIndexerSparseMaskName = "llmp.mla.indexer_sparse_mask";
inline constexpr std::int64_t kIndexerSparseMaskMaxGroups = 65536;
inline constexpr std::int64_t kIndexerSparseMaskMaxRatio = 64;
ggml_tensor* IndexerSparseMask(ggml_context* context, ggml_tensor* best, ggml_tensor* gmask,
                               ggml_tensor* cm_rows, ggml_tensor* tail_ids, std::int32_t ratio,
                               std::int32_t read, std::int32_t read_groups);
std::expected<void, KernelFailure> CheckIndexerSparseMask(const ggml_tensor* node);
std::expected<void, KernelFailure> RunIndexerSparseMask(LaunchContext& launch, ggml_tensor* node);

// Mamba2 SSM fusions (ir kSsmGateNorm, kSsmChunk, kSsmOwnersConv, kSsmOwnersScan).
inline constexpr int kSsmOwnersMax = 5;
ggml_tensor* SsmGateNorm(ggml_context* context, ggml_tensor* y, ggml_tensor* z, ggml_tensor* w,
                         std::int64_t groups, float eps, ggml_type out_type = GGML_TYPE_F32);
std::expected<void, KernelFailure> CheckSsmGateNorm(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSsmGateNorm(LaunchContext& launch, ggml_tensor* node);

ggml_tensor* SsmChunk(ggml_context* context, ggml_tensor* xbc, ggml_tensor* history,
                      ggml_tensor* conv_w, ggml_tensor* gate_or_dt_raw, ggml_tensor* dt_or_dt_bias,
                      ggml_tensor* state, ggml_tensor* d_head, ggml_tensor* conv_bias,
                      ggml_tensor* a_head, std::int64_t heads, std::int64_t head_dim,
                      std::int64_t state_size, std::int64_t groups, bool fused_dt = false,
                      bool has_dt_clamp = false, float dt_min = 0.0f, float dt_max = 0.0f);
std::expected<void, KernelFailure> CheckSsmChunk(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSsmChunk(LaunchContext& launch, ggml_tensor* node);

ggml_tensor* SsmOwnersConv(ggml_context* context, ggml_tensor* xbc, ggml_tensor* conv_w,
                           ggml_tensor* conv_bias, std::span<ggml_tensor* const> histories);
std::expected<void, KernelFailure> CheckSsmOwnersConv(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSsmOwnersConv(LaunchContext& launch, ggml_tensor* node);

ggml_tensor* SsmOwnersScan(ggml_context* context, ggml_tensor* conv, ggml_tensor* gate_or_dt_raw,
                           ggml_tensor* dt_or_dt_bias, ggml_tensor* d_head, ggml_tensor* a_head,
                           std::span<ggml_tensor* const> states, std::int64_t heads,
                           std::int64_t head_dim, std::int64_t state_size, std::int64_t groups,
                           bool fused_dt = false, bool has_dt_clamp = false, float dt_min = 0.0f,
                           float dt_max = 0.0f);
std::expected<void, KernelFailure> CheckSsmOwnersScan(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSsmOwnersScan(LaunchContext& launch, ggml_tensor* node);

// llmp.ssm.owners_conv_scan: fused multi-owner 4-tap conv + opt bias + SiLU +
// Mamba2 SSD recurrence + skip connection with in-place history & state update
// when rows_per_owner == 1, state_size == 128, and the intermediate conv output
// has no other reader (paired by lowering only).
inline constexpr std::string_view kSsmOwnersConvScanName = "llmp.ssm.owners_conv_scan";
bool SsmOwnersConvScanPairs(const ggml_tensor* conv, const ggml_tensor* scan);
std::expected<void, KernelFailure> CheckSsmOwnersConvScan(const ggml_tensor* conv,
                                                          const ggml_tensor* scan);
std::expected<void, KernelFailure> RunSsmOwnersConvScan(LaunchContext& launch, ggml_tensor* conv,
                                                        ggml_tensor* scan);

// llmp.rms_norm_mul_f16: the nodes of ggml.rms_norm_mul.fused (norm, mul) and
// the ggml.convert of the mul's F32 rows to F16 (copy) that follows it, one
// launch writing both the mul's F32 rows and the copy's F16 destination with
// each recipe's bits (lowering's EmitSchedule pairs them).
// RmsNormMulF16Pairs is the descriptors' test (lowering, before binding);
// CheckRmsNormMulF16 adds both recipes' bound checks and disjoint F16 rows.
bool RmsNormMulF16Pairs(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* copy);
std::expected<void, KernelFailure> CheckRmsNormMulF16(const ggml_tensor* norm,
                                                      const ggml_tensor* mul,
                                                      const ggml_tensor* copy);
std::expected<void, KernelFailure> RunRmsNormMulF16(LaunchContext& launch, ggml_tensor* norm,
                                                    ggml_tensor* mul, ggml_tensor* copy,
                                                    bool write_mul = true);
inline constexpr std::string_view kRmsNormMulF16Name = "llmp.rms_norm_mul_f16";
inline constexpr std::string_view kRmsNormMulF16ElideName = "llmp.rms_norm_mul_f16.elide";

// Q35-MLX-PF4: llmp.rms_norm_mul_bf16[.elide] and llmp.add_rms_norm_mul_bf16[.elide]:
// pair ggml.rms_norm_mul.fused (+ optional preceding ggml.add) with llmp.bf16
// in one launch, bit-identical to the separate recipes; the .elide variants
// skip writing the dead F32 mul output when llmp.bf16 is its sole reader.
// G4-NV-26B-SPEED: llmp.rms_norm_scale_mul_bf16 fuses ggml.rms_norm + ggml.scale +
// ggml.mul + llmp.bf16 when all F32 intermediates are dead.
bool RmsNormMulBf16Pairs(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckRmsNormMulBf16(const ggml_tensor* norm,
                                                       const ggml_tensor* mul,
                                                       const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunRmsNormMulBf16(LaunchContext& launch, ggml_tensor* norm,
                                                     ggml_tensor* mul, ggml_tensor* bf16,
                                                     bool write_mul);
bool AddRmsNormMulPairs(const ggml_tensor* add, const ggml_tensor* norm, const ggml_tensor* mul);
std::expected<void, KernelFailure> CheckAddRmsNormMul(const ggml_tensor* add,
                                                      const ggml_tensor* norm,
                                                      const ggml_tensor* mul);
std::expected<void, KernelFailure> RunAddRmsNormMul(LaunchContext& launch, ggml_tensor* add,
                                                    ggml_tensor* norm, ggml_tensor* mul);
bool AddRmsNormMulBf16Pairs(const ggml_tensor* add, const ggml_tensor* norm, const ggml_tensor* mul,
                            const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckAddRmsNormMulBf16(const ggml_tensor* add,
                                                          const ggml_tensor* norm,
                                                          const ggml_tensor* mul,
                                                          const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunAddRmsNormMulBf16(LaunchContext& launch, ggml_tensor* add,
                                                        ggml_tensor* norm, ggml_tensor* mul,
                                                        ggml_tensor* bf16, bool write_mul);
bool AddRmsNormMulF16Pairs(const ggml_tensor* add, const ggml_tensor* norm, const ggml_tensor* mul,
                           const ggml_tensor* copy);
std::expected<void, KernelFailure> CheckAddRmsNormMulF16(const ggml_tensor* add,
                                                         const ggml_tensor* norm,
                                                         const ggml_tensor* mul,
                                                         const ggml_tensor* copy);
std::expected<void, KernelFailure> RunAddRmsNormMulF16(LaunchContext& launch, ggml_tensor* add,
                                                       ggml_tensor* norm, ggml_tensor* mul,
                                                       ggml_tensor* copy, bool write_mul);
bool RmsNormMulQ8Pairs(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* q8);
std::expected<void, KernelFailure> CheckRmsNormMulQ8(const ggml_tensor* norm,
                                                     const ggml_tensor* mul, const ggml_tensor* q8);
std::expected<void, KernelFailure> RunRmsNormMulQ8(LaunchContext& launch, ggml_tensor* norm,
                                                   ggml_tensor* mul, ggml_tensor* q8,
                                                   bool write_mul = true);
bool AddRmsNormMulQ8Pairs(const ggml_tensor* add, const ggml_tensor* norm, const ggml_tensor* mul,
                          const ggml_tensor* q8);
std::expected<void, KernelFailure> CheckAddRmsNormMulQ8(const ggml_tensor* add,
                                                        const ggml_tensor* norm,
                                                        const ggml_tensor* mul,
                                                        const ggml_tensor* q8);
std::expected<void, KernelFailure> RunAddRmsNormMulQ8(LaunchContext& launch, ggml_tensor* add,
                                                      ggml_tensor* norm, ggml_tensor* mul,
                                                      ggml_tensor* q8, bool write_mul = true);
inline constexpr std::string_view kRmsNormMulBf16Name = "llmp.rms_norm_mul_bf16";
inline constexpr std::string_view kRmsNormMulBf16ElideName = "llmp.rms_norm_mul_bf16.elide";
inline constexpr std::string_view kRmsNormMulQ8Name = "llmp.rms_norm_mul_q8";
inline constexpr std::string_view kRmsNormMulQ8ElideName = "llmp.rms_norm_mul_q8.elide";
inline constexpr std::string_view kAddRmsNormMulName = "llmp.add_rms_norm_mul";
inline constexpr std::string_view kAddRmsNormMulBf16Name = "llmp.add_rms_norm_mul_bf16";
inline constexpr std::string_view kAddRmsNormMulBf16ElideName = "llmp.add_rms_norm_mul_bf16.elide";
inline constexpr std::string_view kAddRmsNormMulF16Name = "llmp.add_rms_norm_mul_f16";
inline constexpr std::string_view kAddRmsNormMulF16ElideName = "llmp.add_rms_norm_mul_f16.elide";
inline constexpr std::string_view kAddRmsNormMulQ8Name = "llmp.add_rms_norm_mul_q8";
inline constexpr std::string_view kAddRmsNormMulQ8ElideName = "llmp.add_rms_norm_mul_q8.elide";

// llmp.rms_norm_mul_vec256 / llmp.rms_norm_vec256: 256-thread single-pass
// register-cached PDL RMSNorm (+ optional weight mul) for 16-byte-aligned 2-D
// F32 rows of width 1028..8192 (4-float aligned), replacing GGML's 512/1024-
// thread rms_norm_f32 launch with an 8-warp reduction; bit-exact across rows.
bool RmsNormMulVec256Pairs(const ggml_tensor* norm, const ggml_tensor* mul);
std::expected<void, KernelFailure> CheckRmsNormMulVec256(const ggml_tensor* norm,
                                                         const ggml_tensor* mul);
std::expected<void, KernelFailure> RunRmsNormMulVec256(LaunchContext& launch, ggml_tensor* norm,
                                                       ggml_tensor* mul);
bool RmsNormVec256Pairs(const ggml_tensor* norm);
std::expected<void, KernelFailure> CheckRmsNormVec256(const ggml_tensor* norm);
std::expected<void, KernelFailure> RunRmsNormVec256(LaunchContext& launch, ggml_tensor* norm);
inline constexpr std::string_view kRmsNormMulVec256Name = "llmp.rms_norm_mul_vec256";
inline constexpr std::string_view kRmsNormVec256Name = "llmp.rms_norm_vec256";

// llmp.block_mix_rms_norm / .elide / _bf16.elide: pair llmp.block.mix with its
// immediately-following ggml.rms_norm / ggml.rms_norm_mul.fused (and optional
// llmp.bf16) for 1..4 queries in one launch, eliminating intermediate DRAM
// traffic and separate rms_norm launches.
std::optional<int> BlockMixQueryIndex(const ggml_tensor* mix, const ggml_tensor* src);
std::expected<void, KernelFailure> CheckBlockMixRmsNorm(std::span<const ggml_tensor* const> nodes,
                                                        bool emit_mix, bool emit_f32_with_bf16);
std::expected<void, KernelFailure> RunBlockMixRmsNorm(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes,
                                                      bool emit_mix, bool emit_f32_with_bf16);
inline constexpr std::string_view kBlockMixRmsNormName = "llmp.block_mix_rms_norm";
inline constexpr std::string_view kBlockMixRmsNormElideName = "llmp.block_mix_rms_norm.elide";
inline constexpr std::string_view kBlockMixRmsNormBf16ElideName =
    "llmp.block_mix_rms_norm_bf16.elide";

// Q35-MLX-PF4 / t2bk: llmp.sigmoid_mul: pair ggml.unary (sigmoid) + ggml.mul
// (when sigmoid has mul as its sole reader) into one vectorized float4 launch.
// Also accepts a 2D-collapsible row-contiguous F32 view for the sigmoid gate
// (e.g. interleaved [q, gate] output from Q projection), eliminating the
// 100 MB cudaMemcpy2DAsync per full-attention layer.
struct Strided2dF32 {
  std::int64_t row_elems = 0;
  std::int64_t rows = 0;
  std::size_t pitch = 0;
};
struct Strided3dF32 {
  std::int64_t head_dim = 0;
  std::int64_t heads = 0;
  std::int64_t rows = 0;
  std::size_t head_stride = 0;
  std::size_t row_stride = 0;
};
std::optional<Strided2dF32> CollapseStrided2dF32(const ggml_tensor* t);
std::optional<Strided3dF32> MatchStrided3dF32(const ggml_tensor* t);
bool SigmoidMulPairs(const ggml_tensor* sig, const ggml_tensor* mul);
std::expected<void, KernelFailure> CheckSigmoidMul(const ggml_tensor* sig, const ggml_tensor* mul);
std::expected<void, KernelFailure> RunSigmoidMul(LaunchContext& launch, ggml_tensor* sig,
                                                 ggml_tensor* mul);
bool AddSoftplusMulPairs(const ggml_tensor* add, const ggml_tensor* sp, const ggml_tensor* mul);
std::expected<void, KernelFailure> CheckAddSoftplusMul(const ggml_tensor* add,
                                                       const ggml_tensor* sp,
                                                       const ggml_tensor* mul);
std::expected<void, KernelFailure> RunAddSoftplusMul(LaunchContext& launch, ggml_tensor* add,
                                                     ggml_tensor* sp, ggml_tensor* mul);
inline constexpr std::string_view kAddSoftplusMulName = "llmp.add_softplus_mul";
inline constexpr std::string_view kSigmoidMulName = "llmp.sigmoid_mul";
bool SigmoidMulBf16Pairs(const ggml_tensor* sig, const ggml_tensor* mul, const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckSigmoidMulBf16(const ggml_tensor* sig,
                                                       const ggml_tensor* mul,
                                                       const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunSigmoidMulBf16(LaunchContext& launch, ggml_tensor* sig,
                                                     ggml_tensor* mul, ggml_tensor* bf16);
inline constexpr std::string_view kSigmoidMulBf16Name = "llmp.sigmoid_mul_bf16";

bool DualRmsNormConcatBf16Pairs(const ggml_tensor* dual, const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckDualRmsNormConcatBf16(const ggml_tensor* dual,
                                                              const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunDualRmsNormConcatBf16(LaunchContext& launch,
                                                            ggml_tensor* dual, ggml_tensor* bf16);
inline constexpr std::string_view kDualRmsNormConcatBf16Name = "llmp.dual_rms_norm_concat_bf16";

std::expected<void, KernelFailure> CheckBlockMixDualRmsNormConcat(const ggml_tensor* mix,
                                                                  const ggml_tensor* dual,
                                                                  const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunBlockMixDualRmsNormConcat(LaunchContext& launch,
                                                                ggml_tensor* mix, ggml_tensor* dual,
                                                                ggml_tensor* bf16);
inline constexpr std::string_view kBlockMixDualRmsNormConcatName =
    "llmp.block_mix_dual_rms_norm_concat";
inline constexpr std::string_view kBlockMixDualRmsNormConcatBf16Name =
    "llmp.block_mix_dual_rms_norm_concat_bf16";

bool RmsNormScaleMulBf16Pairs(const ggml_tensor* norm, const ggml_tensor* scale,
                              const ggml_tensor* mul, const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckRmsNormScaleMulBf16(const ggml_tensor* norm,
                                                            const ggml_tensor* scale,
                                                            const ggml_tensor* mul,
                                                            const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunRmsNormScaleMulBf16(LaunchContext& launch, ggml_tensor* norm,
                                                          ggml_tensor* scale, ggml_tensor* mul,
                                                          ggml_tensor* bf16);
inline constexpr std::string_view kRmsNormScaleMulBf16Name = "llmp.rms_norm_scale_mul_bf16";

// G4-NV-26B-PF2: multi-way contiguous dim-1 F32 concat (+ optional dead-F32
// llmp.bf16) in one vectorized pass, avoiding quadratic binary concat copies
// across sliding-window attention segments.
bool ConcatRowsPairs(std::span<const ggml_tensor* const> nodes, bool bf16);
std::expected<void, KernelFailure> CheckConcatRows(std::span<const ggml_tensor* const> nodes,
                                                   bool bf16);
std::expected<void, KernelFailure> RunConcatRows(LaunchContext& launch,
                                                 std::span<ggml_tensor* const> nodes, bool bf16);
inline constexpr std::string_view kConcatRowsName = "llmp.concat_rows";
inline constexpr std::string_view kConcatBf16Name = "llmp.concat_bf16";

// G4-NV-26B-PF2: fuse post-norm residual add (ggml.rms_norm_mul_add.fused) with
// the following pre-norm + BF16 conversion (ggml.rms_norm_mul.fused + llmp.bf16,
// dead F32 mul) so the residual sum is normed in registers without re-reading it.
bool NormAddNormBf16Pairs(const ggml_tensor* norm1, const ggml_tensor* mul1,
                          const ggml_tensor* add1, const ggml_tensor* norm2,
                          const ggml_tensor* mul2, const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckNormAddNormBf16(
    const ggml_tensor* norm1, const ggml_tensor* mul1, const ggml_tensor* add1,
    const ggml_tensor* norm2, const ggml_tensor* mul2, const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunNormAddNormBf16(LaunchContext& launch, ggml_tensor* norm1,
                                                      ggml_tensor* mul1, ggml_tensor* add1,
                                                      ggml_tensor* norm2, ggml_tensor* mul2,
                                                      ggml_tensor* bf16);
inline constexpr std::string_view kNormAddNormBf16Name = "llmp.norm_add_norm_bf16";

// Fuse post-norm residual add (ggml.rms_norm_mul_add.fused) + optional 1-element
// F32 scalar mul (layer_scalar) + following pre-norm (ggml.rms_norm_mul.fused)
// with F32 outputs, keeping the residual sum in registers.
bool NormAddNormF32Pairs(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckNormAddNormF32(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunNormAddNormF32(LaunchContext& launch,
                                                     std::span<ggml_tensor* const> nodes);
inline constexpr std::string_view kNormAddNormF32Name = "llmp.norm_add_norm_f32";

// Batched small contiguous BF16->F32 converts (e.g. hoisted norm weight widenings).
inline constexpr std::size_t kBatchBf16ToF32Max = 128;
bool BatchBf16ToF32Entry(const ggml_tensor* copy);
std::expected<void, KernelFailure> CheckBatchBf16ToF32(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunBatchBf16ToF32(LaunchContext& launch,
                                                     std::span<ggml_tensor* const> nodes);
inline constexpr std::string_view kBatchBf16ToF32Name = "llmp.batch_bf16_to_f32";

// Track2-BF16: fuse QK-norm + RoPE (ggml.rms_norm_mul_rope.fused) with the
// trailing scalar query scale (ggml.scale, bias 0) into one 128-thread pass.
inline constexpr std::string_view kGemmBf16SiblingsMmaName = "llmp.gemm.bf16.siblings_mma";
bool CompactSiblingsEligible(const ggml_tensor* n);
std::expected<void, KernelFailure> CheckCompactSiblings(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunCompactSiblings(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes);
inline constexpr std::string_view kSoftcapName = "llmp.scale_tanh_scale";
bool SoftcapPairs(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckSoftcap(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunSoftcap(LaunchContext& launch,
                                              std::span<ggml_tensor* const> nodes);
inline constexpr std::string_view kNormRopeName = "llmp.rms_norm_rope";
inline constexpr std::string_view kNormRopeScaleName = "llmp.rms_norm_rope_scale";
bool NormRopePairs(const ggml_tensor* norm, const ggml_tensor* rope, const ggml_tensor* scale);
std::expected<void, KernelFailure> CheckNormRope(const ggml_tensor* norm, const ggml_tensor* rope,
                                                 const ggml_tensor* scale);
bool GemmaNormRopeScalePairs(const ggml_tensor* norm, const ggml_tensor* mul,
                             const ggml_tensor* rope, const ggml_tensor* scale);
std::expected<void, KernelFailure> CheckGemmaNormRopeScale(const ggml_tensor* norm,
                                                           const ggml_tensor* mul,
                                                           const ggml_tensor* rope,
                                                           const ggml_tensor* scale);
std::expected<void, KernelFailure> RunGemmaNormRopeScale(LaunchContext& launch, ggml_tensor* norm,
                                                         ggml_tensor* mul, ggml_tensor* rope,
                                                         ggml_tensor* scale);
inline constexpr std::string_view kGemmaNormRopeScaleName = "llmp.rms_norm_mul_rope_scale";

// G4-NV-26B-PF2: fuse post-norm residual add (ggml.rms_norm_mul_add.fused) with
// the following router norm+scale+mul+bf16 (ggml.rms_norm + ggml.scale + ggml.mul +
// llmp.bf16) so the residual sum is normed in registers without re-reading it.
bool NormAddNormScaleBf16Pairs(const ggml_tensor* norm1, const ggml_tensor* mul1,
                               const ggml_tensor* add1, const ggml_tensor* norm2,
                               const ggml_tensor* scale2, const ggml_tensor* mul2,
                               const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckNormAddNormScaleBf16(
    const ggml_tensor* norm1, const ggml_tensor* mul1, const ggml_tensor* add1,
    const ggml_tensor* norm2, const ggml_tensor* scale2, const ggml_tensor* mul2,
    const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunNormAddNormScaleBf16(LaunchContext& launch,
                                                           ggml_tensor* norm1, ggml_tensor* mul1,
                                                           ggml_tensor* add1, ggml_tensor* norm2,
                                                           ggml_tensor* scale2, ggml_tensor* mul2,
                                                           ggml_tensor* bf16);
inline constexpr std::string_view kNormAddNormScaleBf16Name = "llmp.norm_add_norm_scale_bf16";

// G4-NV-26B-PF2: fuse parallel-branch post-norms + residual add (+ optional
// scalar mul + optional next-layer pre-norm+bf16) into one register-resident pass.
// Nodes: [dn_norm, dn_mul, rt_norm, rt_mul, rt_add, p_norm, p_mul, p_add] (8),
// + [sc_mul] (9), + [nx_norm, nx_mul, nx_bf16] (12).
bool ParallelPostNormPairs(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckParallelPostNorm(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunParallelPostNorm(LaunchContext& launch,
                                                       std::span<ggml_tensor* const> nodes);
inline constexpr std::string_view kParallelPostNormName = "llmp.parallel_post_norm";

// G4-NV-26B-PF2: fuse post-norm residual add with both the following pre-norm+bf16
// (dense branch) and scaled-norm+bf16 (router) on the same residual sum in one pass.
// Nodes (10): [norm1, mul1, add1, d_norm, d_mul, d_bf16, r_norm, r_scale, r_mul, r_bf16].
bool NormAddDualNormBf16Pairs(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckNormAddDualNormBf16(
    std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunNormAddDualNormBf16(LaunchContext& launch,
                                                          std::span<ggml_tensor* const> nodes);
inline constexpr std::string_view kNormAddDualNormBf16Name = "llmp.norm_add_dual_norm_bf16";

// G4-NV-26B-PF2: fuse pre-MoE ggml.rms_norm_mul.fused into llmp.moe.quantize so
// the normed F32 rows are quantized to NVFP4 in shared memory without a DRAM round-trip.
bool RmsNormMulMoeQuantizePairs(const ggml_tensor* norm, const ggml_tensor* mul,
                                const ggml_tensor* quantize);
std::expected<void, KernelFailure> CheckRmsNormMulMoeQuantize(const ggml_tensor* norm,
                                                              const ggml_tensor* mul,
                                                              const ggml_tensor* quantize);
std::expected<void, KernelFailure> RunRmsNormMulMoeQuantize(LaunchContext& launch,
                                                            ggml_tensor* norm, ggml_tensor* mul,
                                                            ggml_tensor* quantize);
inline constexpr std::string_view kRmsNormMulMoeQuantizeName = "llmp.rms_norm_mul_moe_quantize";

ggml_tensor* SsmScan(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                     ggml_tensor* g, ggml_tensor* beta, ggml_tensor* state, bool mul_a = false);
std::expected<void, KernelFailure> CheckSsmScan(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSsmScan(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* SsmDt(ggml_context* context, ggml_tensor* dt_raw, ggml_tensor* dt_bias,
                   bool has_clamp = false, float dt_min = 0.0f, float dt_max = 0.0f);
std::expected<void, KernelFailure> CheckSsmDt(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSsmDt(LaunchContext& launch, ggml_tensor* node);
// Chunked Tensor Core Mamba2 SSD scan launcher (ssm_chunked.cu): returns true
// when the shape is eligible (tokens >= 64, sk == 128, sv % 64 == 0,
// g_channels == 1) and the chunked kernel was launched.
bool TryLaunchSsmScanChunked(void* stream, const float* q, const float* k, const float* v,
                             const float* g, const float* beta, const float* state_in, float* dst,
                             float* state_out, int heads, int qk_heads, int tokens, int sk, int sv,
                             int g_channels, std::int64_t sq1, std::int64_t sq2, std::int64_t sv1,
                             std::int64_t sv2, std::int64_t sg1, std::int64_t sg2, std::int64_t sb1,
                             std::int64_t sb2);

ggml_tensor* GatedDeltaNetRect(ggml_context* context, ggml_tensor* q, ggml_tensor* k,
                               ggml_tensor* v, ggml_tensor* g, ggml_tensor* beta,
                               ggml_tensor* state);
std::expected<void, KernelFailure> CheckGatedDeltaNetRect(const ggml_tensor* node);
std::expected<void, KernelFailure> RunGatedDeltaNetRect(LaunchContext& launch, ggml_tensor* node);

// The routed experts over the CUTLASS layout (moe_layout.h), for
// Qwen3.8's prefill and decode (llmp_moe.cu; the grouped GEMM is
// CUTLASS's, moe_cutlass.h):
//
//   llmp.moe.route          the routing's ids sorted by expert: offsets,
//                             each slot's row, each row's token and expert
//                             (moe_layout.h RouteLayout), deterministic
//                             (slots in token order within an expert);
//   llmp.moe.quantize       each token's activations quantized once to
//                             NVFP4 as GGML's MMQ quantizes them
//                             (quantize_mmq_nvfp4: a row scale amax / 2688,
//                             E4M3 block scales searched as upstream does),
//                             written to the token's sorted rows
//                             (moe_layout.h QuantLayout);
//   llmp.moe.gemm           CUTLASS's block-scaled grouped GEMM over the
//                             sorted rows, BF16 out;
//   llmp.moe.glu_quantize   each sorted row's gate and up products times
//                             its row scale and the experts' global scales,
//                             SwiGLU (upstream's silu), quantized again for
//                             the down projection;
//   llmp.moe.combine_sorted each token's experts' down products (times
//                             their row and global scales and routing
//                             weights) summed in expert order, plus the
//                             gated shared expert: llmp.moe.combine's
//                             arithmetic over the sorted rows;
//   llmp.moe.gemv           up to 16 tokens' routed products (a graph's
//                             own up to 8, a wave's shared products up to
//                             16: kMoeGemvTokens, kMoeGemvWaveTokens) straight from
//                             the layout, the F32 activations quantized to
//                             8 bits as MMVQ quantizes them, F32 out as
//                             mul_mat_id's (decode's); in its SwiGLU form
//                             (MoeGemvSwiglu) the gate and up rows together,
//                             out llmp.moe.glu's result.
//
// Each writes and reads the layouts moe_layout.h describes; the builders
// store the extents (experts, experts used, tokens, n, k and offsets) in
// the nodes' parameters, and the checks hold every operand to them.
ggml_tensor* MoeRoute(ggml_context* context, ggml_tensor* ids, std::int64_t experts);
ggml_tensor* MoeQuantize(ggml_context* context, ggml_tensor* x, ggml_tensor* route,
                         std::int64_t ffn = 0);
ggml_tensor* MoeGemm(ggml_context* context, ggml_tensor* a, ggml_tensor* route,
                     ggml_tensor* weights, std::int64_t n, std::uint64_t codes_offset,
                     std::uint64_t scales_offset, ggml_tensor* weight_scales = nullptr);
// Activation formula for llmp.moe.glu_quantize and llmp.moe.gemv (SwiGLU /
// softcapped SwiGLU when gate_cap > 0, GELU-tanh GLU, or ungated squared ReLU).
enum class MoeGluKind : std::int32_t { kSwiGlu = 0, kGeGluTanh = 1, kRelu2 = 2 };

// `slot_weights` F32 [1, used, t] (or null): each slot's gate and up
// products times its weight first (input-scaled routing: the activation
// quantizations are scale-invariant per row, so W · (w x) is w · (W x) up to
// rounding).
ggml_tensor* MoeGluQuantize(ggml_context* context, ggml_tensor* d, ggml_tensor* a,
                            ggml_tensor* route, ggml_tensor* gate_scale, ggml_tensor* up_scale,
                            ggml_tensor* slot_weights = nullptr, float gate_cap = 0.0f,
                            float up_cap = 0.0f, MoeGluKind glu_kind = MoeGluKind::kSwiGlu);
// `weights`, `shared` or `shared_gate` null: as MoeCombine's.
ggml_tensor* MoeCombineSorted(ggml_context* context, ggml_tensor* d, ggml_tensor* a,
                              ggml_tensor* route, ggml_tensor* down_scale, ggml_tensor* weights,
                              ggml_tensor* shared, ggml_tensor* shared_gate);
ggml_tensor* MoeGemv(ggml_context* context, ggml_tensor* weights, ggml_tensor* x, ggml_tensor* ids,
                     std::int64_t n, std::int64_t row0, std::int64_t rows,
                     std::uint64_t codes_offset, std::uint64_t scales_offset,
                     ggml_tensor* weight_scales = nullptr, bool split_scales = false,
                     bool prequant_in = false);
// llmp.moe.gemv's GLU form over a block of 2 · f rows (gate rows,
// then up rows): silu(gate · gate_scale[e]) · (up · up_scale[e]) (or
// softcapped SwiGLU when gate_cap > 0, or GELU-tanh GLU when kGeGluTanh),
// F32 [f, used, t]. With `slot_weights` F32 [1, used, t], gate and up are
// each times the slot's weight first (as MoeGluQuantize's).
ggml_tensor* MoeGemvSwiglu(ggml_context* context, ggml_tensor* weights, ggml_tensor* x,
                           ggml_tensor* ids, std::int64_t f, ggml_tensor* gate_scale,
                           ggml_tensor* up_scale, std::uint64_t codes_offset,
                           std::uint64_t scales_offset, ggml_tensor* slot_weights = nullptr,
                           float gate_cap = 0.0f, float up_cap = 0.0f,
                           MoeGluKind glu_kind = MoeGluKind::kSwiGlu, bool prequant_out = false);
// llmp.moe.gemv's ungated squared-ReLU form over f rows with separate codes
// and scale-atom expert arrays: relu(up · up_scale[e])^2, F32 [f, used, t].
ggml_tensor* MoeGemvRelu2(ggml_context* context, ggml_tensor* codes, ggml_tensor* weight_scales,
                          ggml_tensor* x, ggml_tensor* ids, std::int64_t f, ggml_tensor* up_scale,
                          ggml_tensor* slot_weights = nullptr, bool split_scales = false,
                          bool prequant_out = false);
// Whether a llmp.moe.gemv node is the SwiGLU, separate-scales, Relu2, split-scales,
// prequant-out (writes quantized down-proj inputs + expert groups into output),
// or prequant-in (consumes pre-quantized inputs + expert groups directly) form.
bool IsMoeGemvSwiglu(const ggml_tensor* node);
bool IsMoeGemvSeparateScales(const ggml_tensor* node);
bool IsMoeGemvRelu2(const ggml_tensor* node);
bool IsMoeGemvSplitScales(const ggml_tensor* node);
bool IsMoeGemvPreQuantOut(const ggml_tensor* node);
bool IsMoeGemvPreQuantIn(const ggml_tensor* node);
// The most tokens a graph's own llmp.moe.gemv takes (past them, the
// grouped GEMM), and the most the kernel takes: a wave's shared products.
inline constexpr std::int64_t kMoeGemvTokens = 8;
inline constexpr std::int64_t kMoeGemvWaveTokens = 16;
inline constexpr std::int64_t kMoeGemvSparseMaxTokens = 64;
inline constexpr std::int64_t kMoeGemvMaxSlots = 1024;

// Whether NVFP4 MoE stays on expert-major GemvExperts rather than crossing into
// grouped MMA: always up to kMoeGemvTokens, up to kMoeGemvWaveTokens for
// split-scale layouts, and up to kMoeGemvSparseMaxTokens whenever average
// tokens per expert avg_m = (tokens * used) / experts <= 4.0 and total slots
// fit within QuantizeMoeGemvInputsKernel's kMoeGemvMaxSlots table.
constexpr bool MoeGemvEligible(std::int64_t tokens, std::int64_t used, std::int64_t experts,
                               bool split_scales) noexcept {
  if (tokens <= 0 || used <= 0 || used > 64 || tokens * used > kMoeGemvMaxSlots) {
    return false;
  }
  if (tokens <= kMoeGemvTokens) return true;
  if (split_scales && tokens <= kMoeGemvWaveTokens) return true;
  return tokens <= kMoeGemvSparseMaxTokens && experts > 0 && (tokens * used) <= (4 * experts);
}

std::expected<void, KernelFailure> CheckMoeRoute(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMoeQuantize(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMoeGemm(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMoeGluQuantize(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMoeCombineSorted(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMoeGemv(const ggml_tensor* node);

// The launchers (CUDA builds, llmp_ops.cu and llmp_fused.cu): the
// check, then one kernel (or one cuBLAS call) on the context's stream. None
// draws scratch; the product needs the context's cuBLAS handle and writes
// its workspace.
class LaunchContext;
std::expected<void, KernelFailure> RunMxfp8MulMatVec(
    LaunchContext& launch, ggml_tensor* node,
    Mxfp8VecSchedule schedule = Mxfp8VecSchedule::kDefault);
std::expected<void, KernelFailure> RunMxfp8Siblings(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunNvfp4Rows(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunQRows(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunArgmax(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunSampleRows(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunHcCombine(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunHcCombineEx(LaunchContext& launch, ggml_tensor* node,
                                                  bool bf16_in, bool bf16_out = false);
std::expected<void, KernelFailure> RunHcNorm(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunHcNormEx(LaunchContext& launch, ggml_tensor* node,
                                               bool bf16_in);
std::expected<void, KernelFailure> RunHcMix(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunHcMixEx(LaunchContext& launch, ggml_tensor* node,
                                              bool bf16_in);
std::expected<void, KernelFailure> RunMoeGlu(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeCombine(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeCombineAdd(LaunchContext& launch, ggml_tensor* combine,
                                                    ggml_tensor* add);
std::expected<void, KernelFailure> RunMoeCombineHc(LaunchContext& launch, ggml_tensor* combine,
                                                   ggml_tensor* hc);
std::expected<void, KernelFailure> RunMoeCombineHcEx(LaunchContext& launch, ggml_tensor* combine,
                                                     ggml_tensor* hc, bool bf16_in,
                                                     bool bf16_out = false);
std::expected<void, KernelFailure> RunMoeCombineHcPrepEx(LaunchContext& launch,
                                                         ggml_tensor* combine, ggml_tensor* prep,
                                                         bool bf16_in, bool bf16_out);
std::expected<void, KernelFailure> RunHcCorridorTiledEx(LaunchContext& launch,
                                                        std::span<ggml_tensor* const> nodes,
                                                        bool bf16_in, bool bf16_out);
std::expected<void, KernelFailure> RunHcCorridorElided(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunBf16(LaunchContext& launch, ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanGemmBf16(const LaunchContext& launch,
                                                         const ggml_tensor* node);
std::expected<void, KernelFailure> RunGemmBf16(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGemmBf16Quant(LaunchContext& launch, ggml_tensor* node);
std::optional<std::expected<void, KernelFailure>> TryRunBf16CompactMma(LaunchContext& launch,
                                                                       ggml_tensor* node);
std::expected<void, KernelFailure> RunGatedDeltaNetColumns(LaunchContext& launch,
                                                           ggml_tensor* node);
std::expected<void, KernelFailure> RunGatedDeltaNetLanes(LaunchContext& launch, ggml_tensor* node);
enum class GdnClusterPolicy {
  kAuto,  // 2-CTA cluster when kClusters && !gated && 2 * heads <= multiprocessors, else single-CTA
  kDisable,  // force single-CTA path
  kForce,    // force 2-CTA cluster path (rejected if device lacks kClusters)
};
std::expected<void, KernelFailure> RunGatedDeltaNetChunked(
    LaunchContext& launch, ggml_tensor* node,
    GdnClusterPolicy cluster_policy = GdnClusterPolicy::kAuto);
std::expected<void, KernelFailure> RunKdaStep(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunKdaChunk(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunKdaFusedStep(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunKdaFusedChunk(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGdnConv(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGdnChunk(
    LaunchContext& launch, ggml_tensor* node,
    GdnClusterPolicy cluster_policy = GdnClusterPolicy::kAuto);
std::expected<void, KernelFailure> RunGdnGateProducts(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGdnNormGate(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGdnHistory(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeRoute(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeQuantize(LaunchContext& launch, ggml_tensor* node);
// The grouped GEMM draws its arguments and CUTLASS's workspace from the
// pool: PlanMoeGemm's bytes.
std::expected<std::uint64_t, KernelFailure> PlanMoeGemm(const LaunchContext& launch,
                                                        const ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeGemm(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeGluQuantize(LaunchContext& launch, ggml_tensor* node);

// MXFP8 routed-expert grouped GEMM steps (Op::kMatMulId, sm_121a):
// Mxfp8MoeQuantize quantizes F32 [k, 1|used, tokens] into sorted MXFP8 rows;
// Mxfp8MoeSwizzle swizzles split [n*(k/32), experts] scales into atoms;
// Mxfp8MoeGemm runs CUTLASS SM120 block-scaled MXFP8 grouped GEMM -> F32 [n, slots];
// Mxfp8MoeUnsort scatters F32 [n, slots] -> F32 [n, used, tokens].
ggml_tensor* Mxfp8MoeQuantize(ggml_context* context, ggml_tensor* x, ggml_tensor* route);
ggml_tensor* Mxfp8MoeSwizzle(ggml_context* context, ggml_tensor* scales, std::int64_t n,
                             std::int64_t k);
ggml_tensor* Mxfp8MoeGemm(ggml_context* context, ggml_tensor* a, ggml_tensor* route,
                          ggml_tensor* codes, ggml_tensor* scales, std::int64_t n);
ggml_tensor* Mxfp8MoeUnsort(ggml_context* context, ggml_tensor* d, ggml_tensor* route);
ggml_tensor* Mxfp8MoeGluQuantize(ggml_context* context, ggml_tensor* d, ggml_tensor* route,
                                 ggml_tensor* slot_weights = nullptr, float gate_cap = 0.0f,
                                 float up_cap = 0.0f, MoeGluKind glu_kind = MoeGluKind::kSwiGlu);
ggml_tensor* Mxfp8MoeCombineSorted(ggml_context* context, ggml_tensor* d, ggml_tensor* route,
                                   ggml_tensor* weights = nullptr, ggml_tensor* shared = nullptr,
                                   ggml_tensor* shared_gate = nullptr);
std::expected<void, KernelFailure> CheckMxfp8MoeQuantize(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMxfp8MoeSwizzle(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMxfp8MoeGemm(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMxfp8MoeUnsort(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMxfp8MoeGluQuantize(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMxfp8MoeCombineSorted(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanMxfp8MoeGemm(const LaunchContext& launch,
                                                             const ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8MoeQuantize(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8MoeSwizzle(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8MoeGemm(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8MoeUnsort(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8MoeGluQuantize(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8MoeCombineSorted(LaunchContext& launch,
                                                            ggml_tensor* node);

// MXFP8 routed-expert decode GEMV (Op::kMatMulId, tokens <= 16, exact F32):
// expert-major slot deduplication reading split or scale-atom expert scales
// directly in place (zero swizzle, route, quantize, or unsort).
inline constexpr std::int64_t kMxfp8MoeGemvMaxTokens = 16;
ggml_tensor* Mxfp8MoeGemv(ggml_context* context, ggml_tensor* codes, ggml_tensor* scales,
                          ggml_tensor* x, ggml_tensor* ids, std::int64_t n, bool atoms);
ggml_tensor* Mxfp8MoeGemvGlu(ggml_context* context, ggml_tensor* codes, ggml_tensor* scales,
                             ggml_tensor* x, ggml_tensor* ids, std::int64_t f, bool atoms,
                             ggml_tensor* slot_weights = nullptr, float gate_cap = 0.0f,
                             float up_cap = 0.0f, MoeGluKind glu_kind = MoeGluKind::kSwiGlu);
std::expected<void, KernelFailure> CheckMxfp8MoeGemv(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanMxfp8MoeGemv(const LaunchContext& launch,
                                                             const ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8MoeGemv(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeCombineSorted(LaunchContext& launch, ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanMoeGemv(const LaunchContext& launch,
                                                        const ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeGemv(LaunchContext& launch, ggml_tensor* node);

// Qwen3.8's fast path (D-085: speed
// before bit exactness): the MXFP8 products on tensor cores (CUTLASS's
// block-scaled GEMM, mxfp8_cutlass.h), their activations quantized to MXFP8
// as Mia's vLLM quantizes the checkpoint's MXFP8 linears' (the oracle,
// docs/experiments/qwen38-native/README.md):
//
//   llmp.mxfp8.quantize   F32 or BF16 rows [k, t] to MXFP8: each 32-value
//                           block's E8M0 scale 2^ceil(log2(amax / 448)) (so
//                           no value saturates), its values divided by it
//                           and rounded to the nearest E4M3; the codes and
//                           swizzled scales laid out as mxfp8_cutlass.h's
//                           RowsLayout;
//   llmp.mxfp8.swizzle    a weight's E8M0 scales [k / 32, n] (the
//                           artifact's) into the product's swizzled layout
//                           (SwizzledScaleBytes), each chunk: 1/32 of the
//                           weight's bytes;
//   llmp.mxfp8.gemm       y[n, t] = W x from the two, F32 or BF16 out.
//
// `x` F32 or BF16 [k, t], k a multiple of 128, its rows at a 16-byte
// aligned stride: I8 [RowsLayout{k, t}.bytes()].
ggml_tensor* Mxfp8Quantize(ggml_context* context, ggml_tensor* x);
// `scales` I8 [k / 32, n]: I8 [SwizzledScaleBytes(n, k)].
ggml_tensor* Mxfp8Swizzle(ggml_context* context, ggml_tensor* scales);
// `a` the MXFP8 rows of [k, t] (llmp.mxfp8.quantize's, or a fusion's
// ending in the same quantization: RowsLayout's bytes), `codes` I8 [k, n],
// `scales` the weight's flat scale-atom plane (an artifact part or a
// llmp.mxfp8.swizzle node): `type` (F32
// or BF16) [n, t].
ggml_tensor* Mxfp8Gemm(ggml_context* context, ggml_tensor* a, ggml_tensor* codes,
                       ggml_tensor* scales, ggml_type type, std::int64_t t);
ggml_tensor* Mxfp8GemmAdd(ggml_context* context, ggml_tensor* a, ggml_tensor* codes,
                          ggml_tensor* scales, ggml_tensor* residual, std::int64_t t);
// The checks: operands bound, typed and shaped as the builders', packed
// (the quantization's input rows at any 16-byte aligned stride of at least
// a row), 16-byte aligned, within the kernels' 32-bit grids, the output
// disjoint from every operand; the product's operands the nodes of those
// builders with its extents.
std::expected<void, KernelFailure> CheckMxfp8Quantize(const ggml_tensor* node);
bool Relu2Mxfp8QuantizeFits(const ggml_tensor* act, const ggml_tensor* quant);
std::expected<void, KernelFailure> CheckRelu2Mxfp8Quantize(const ggml_tensor* act,
                                                           const ggml_tensor* quant);
std::expected<void, KernelFailure> CheckMxfp8Swizzle(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMxfp8Gemm(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMxfp8GemmAdd(const ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8Quantize(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunRelu2Mxfp8Quantize(LaunchContext& launch, ggml_tensor* act,
                                                         ggml_tensor* quant);
std::expected<void, KernelFailure> RunMxfp8Swizzle(LaunchContext& launch, ggml_tensor* node);
// The product runs on a compute capability 12.1 device only, and draws
// CUTLASS's workspace from the pool: PlanMxfp8Gemm's bytes.
std::expected<std::uint64_t, KernelFailure> PlanMxfp8Gemm(const LaunchContext& launch,
                                                          const ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8Gemm(LaunchContext& launch, ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanMxfp8GemmAdd(const LaunchContext& launch,
                                                             const ggml_tensor* node);
std::expected<void, KernelFailure> RunMxfp8GemmAdd(LaunchContext& launch, ggml_tensor* node);

// A dense NVFP4 product of a checkpoint that declared W4A4 (D-130's
// carve-out; nvfp4_cutlass.h): `x` F32 rows [k, t] (16-byte aligned, at
// a stride of a row or more), the weight's split parts as bytes (`codes`
// k / 2 · n, `scales` its n rows of k / 16 E4M3 scales, `tensor_scale` its
// 4-byte F32 scale): F32 [n, t]. The step quantizes each row to NVFP4 (a
// row scale amax / (6 · 448), each 16 values' E4M3 scale searched as
// GGML's quantize_mmq_nvfp4 does: llmp.moe.quantize's arithmetic) into
// pool scratch, moves split weight scales into the scale atoms CUTLASS
// reads (pool scratch, per call; `atoms`: the weight's scales are stored
// as atoms, format::Layout::kScaleAtoms, and read as they are), then runs
// the block-scaled GEMM with the row's scale times the tensor scale applied
// to its outputs. k a multiple of 64, n of 4.
ggml_tensor* Nvfp4Gemm(ggml_context* context, ggml_tensor* x, ggml_tensor* codes,
                       ggml_tensor* scales, ggml_tensor* tensor_scale, std::int64_t n,
                       bool atoms = false);
std::expected<void, KernelFailure> CheckNvfp4Gemm(const ggml_tensor* node);
// On a compute capability 12.1 device only: the quantized rows and
// the weight's scale atoms and CUTLASS's workspace from the pool,
// PlanNvfp4Gemm's bytes.
std::expected<std::uint64_t, KernelFailure> PlanNvfp4Gemm(const LaunchContext& launch,
                                                          const ggml_tensor* node);
std::expected<void, KernelFailure> RunNvfp4Gemm(LaunchContext& launch, ggml_tensor* node);

// And the fast path's hyper-connections, which read and write the four
// streams once a mix instead of three times (the reference form's
// llmp.hc.combine, llmp.hc.norm and llmp.hc.mix):
//
//   llmp.hc.prep      a token a block: optionally the previous block's
//                       output combined into the streams first (as
//                       llmp.hc.combine), then each stream's rms_norm
//                       times the norm weight, stored in BF16 for the
//                       mixer's products, and, given an inject weight
//                       (BF16 [width · hc, hc]), the next combine's logits
//                       from the normalized streams in F32: a blob of the
//                       new streams, the normalized streams and the logits
//                       (HcPrepLayout);
//   llmp.hc.lo        the mixer's rank-wide activation, silu(lo / hc), in
//                       BF16 for its up product;
//   llmp.hc.mix_bf16  (1 / hc) Σ_k xn_k · sigmoid(g_k) over the BF16
//                       normalized streams and the up product's BF16 logits.
// The vector schedule holds eight streams in registers and one float4 per
// thread (at most 1,024 threads). Other shapes use scalar grid-stride CTAs.
bool HcPrepVectorExtents(std::uint64_t width, std::uint64_t hc, std::uint64_t rows);
bool HcPrepExtents(std::uint64_t width, std::uint64_t hc, std::uint64_t rows, bool combine,
                   bool inject);
struct HcPrepLayout {
  std::int64_t width = 0;
  std::int64_t hc = 0;
  std::int64_t t = 0;
  bool combine = false;  // the blob starts with the combined streams
  bool inject = false;   // and ends with the logits
  static constexpr std::uint64_t Align(std::uint64_t b) { return (b + 255) / 256 * 256; }
  std::uint64_t streams_bytes() const {
    return combine ? (static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(hc) *
                      static_cast<std::uint64_t>(t)) *
                         sizeof(float)
                   : 0;
  }
  static constexpr std::uint64_t streams() { return 0; }
  std::uint64_t normed() const { return Align(streams_bytes()); }
  std::uint64_t logits() const {
    return Align(normed() + ((static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(hc) *
                              static_cast<std::uint64_t>(t)) *
                             2));
  }
  std::uint64_t inverse() const {
    return Align(logits() + (inject ? static_cast<std::uint64_t>(hc) *
                                          static_cast<std::uint64_t>(t) * sizeof(float)
                                    : 0));
  }
  // Generic injection reconstructs unrounded F32 normalized values using
  // these per-stream scales. The blob owns and funds their full lifetime.
  std::uint64_t bytes() const;
};
enum class HcInjectKind : std::int32_t {
  kNone = 0,
  kBf16 = 1,
  kAffine = 2,
  kMxfp8Split = 3,
  kMxfp8Atoms = 4,
  kF16 = 5,
  kQ8_0 = 6,
};
struct HcInjectSpec {
  HcInjectKind kind = HcInjectKind::kNone;
  ggml_tensor* codes = nullptr;   // BF16 [wide, hc] or I8 [row_bytes, hc]
  ggml_tensor* scales = nullptr;  // I8 scales (affine or MXFP8)
  ggml_tensor* aux = nullptr;     // optional I8 biases or zero points (affine)
  std::uint8_t bits = 0;          // 4 or 8 (affine)
  std::uint16_t group = 0;        // 32, 64, or 128 (affine)
  std::uint8_t scale_elem = 0;    // 1=F16, 2=BF16, 3=F32 (affine)
  bool zero_point = false;        // affine zero-point mode
};
// `x` F32 [width, hc, t] (packed), `norm` F32 [width · hc], `inject` BF16
// [width · hc, hc] or null; with `out` F32 [width, t] and `logits` F32 [hc,
// t] (packed rows), the combine first. I8 [HcPrepLayout.bytes()].
ggml_tensor* HcPrep(ggml_context* context, ggml_tensor* x, ggml_tensor* norm, ggml_tensor* inject,
                    ggml_tensor* out, ggml_tensor* logits, float eps, bool xn_f16 = false);
// Same as HcPrep, accepting quantized (kAffine split or kMxfp8 split/atoms)
// or BF16/F16 injection weights.
ggml_tensor* HcPrepQuantized(ggml_context* context, ggml_tensor* x, ggml_tensor* norm,
                             const HcInjectSpec& inject, ggml_tensor* out, ggml_tensor* logits,
                             float eps, bool xn_f16 = false);
// `lo` F32 [rank, t], `hc` the streams: BF16 [rank, t].
ggml_tensor* HcLo(ggml_context* context, ggml_tensor* lo, std::int64_t hc);
// Preserve the IR scale without reconstructing an integer stream count.
ggml_tensor* ScaledSiluBf16(ggml_context* context, ggml_tensor* lo, float scale,
                            ggml_type out_type = GGML_TYPE_BF16);
// Native scalar parameters, vector width, output grid and input byte bounds.
bool HcFoldExtents(std::int64_t width, std::int64_t hc, std::int64_t rows, bool prepared = false);
// `normed` and `gate` BF16 [width · hc, t] (packed rows): F32 [width, t];
// or, with `mxfp8` and/or `bf16`, a blob of that F32 output, optionally its
// MXFP8 quantization (as llmp.mxfp8.quantize's, for the products that read it)
// and/or it rounded to BF16 (HcMixLayout).
struct HcMixLayout {
  std::int64_t width = 0;
  std::int64_t t = 0;
  bool mxfp8 = true;
  bool bf16 = false;
  static constexpr std::uint64_t Align(std::uint64_t b) { return (b + 255) / 256 * 256; }
  static constexpr std::uint64_t mixed() { return 0; }
  std::uint64_t quantized() const {
    return Align(static_cast<std::uint64_t>(width * t) * sizeof(float));
  }
  std::uint64_t quantized_bytes() const;
  std::uint64_t rounded() const { return Align(quantized() + (mxfp8 ? quantized_bytes() : 0)); }
  std::uint64_t bytes() const {
    return rounded() + (bf16 ? static_cast<std::uint64_t>(width * t) * 2 : 0);
  }
};
ggml_tensor* HcMixBf16(ggml_context* context, ggml_tensor* normed, ggml_tensor* gate,
                       std::int64_t hc, bool mxfp8 = false, bool bf16 = false,
                       bool write_f32 = true);
ggml_tensor* GemmBf16HcFold(ggml_context* context, ggml_tensor* w_up, ggml_tensor* lob,
                            ggml_tensor* xn, std::int64_t hc, bool rounded);
std::expected<void, KernelFailure> CheckHcPrep(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckHcPrepSchedule(const ggml_tensor* node, bool vector);
std::expected<void, KernelFailure> CheckHcLo(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckHcMixBf16(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGemmBf16HcFold(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGemmBf16QuantHcFold(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanGemmBf16QuantHcFold(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckGemvBf16HcLo(const ggml_tensor* mm,
                                                     const ggml_tensor* hc_lo);
std::expected<std::uint64_t, KernelFailure> PlanGemvBf16HcLo(const LaunchContext& launch,
                                                             const ggml_tensor* mm,
                                                             const ggml_tensor* hc_lo);
std::expected<void, KernelFailure> RunHcPrep(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunHcPrepEx(LaunchContext& launch, ggml_tensor* node,
                                               bool bf16_in, bool bf16_out);
std::expected<void, KernelFailure> RunHcLo(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunHcMixBf16(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGemmBf16HcFold(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGemmBf16QuantHcFold(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunGemvBf16HcLo(LaunchContext& launch, ggml_tensor* mm,
                                                   ggml_tensor* hc_lo);

// The spatial channel norm (ir FusedKind::kSpatialChannelNorm), as
// llmp.image.spatial_channel_norm: each pixel's channels of `x` F32 [W, H,
// C, 1] (packed) L2-normed with `eps` the norm's floor, times `scale` and
// `gamma` F32 [C], with `silu` SiLU, into F32 of x's shape, disjoint from
// its operands (ops_ext.h SpatialChannelNormF32: up to 1,024 channels a
// tile of pixels a block, its channels in registers; above, a pixel a
// thread).
ggml_tensor* SpatialChannelNorm(ggml_context* context, ggml_tensor* x, ggml_tensor* gamma,
                                float eps, float scale, bool silu);
std::expected<void, KernelFailure> CheckSpatialChannelNorm(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSpatialChannelNorm(LaunchContext& launch, ggml_tensor* node);

ggml_tensor* GroupNorm(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                       ggml_tensor* bias, std::uint32_t groups, float eps, bool silu);
std::expected<void, KernelFailure> CheckGroupNorm(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanGroupNorm(const LaunchContext& launch,
                                                          const ggml_tensor* node);
std::expected<void, KernelFailure> RunGroupNorm(LaunchContext& launch, ggml_tensor* node);

// A head's RMS norm times its weight, then 1 to 3 rotated sections (ir
// FusedKind::kRmsNormMulRopeSections), as llmp.image.rms_norm_mul_rope_sections:
// `x` F32 or BF16 [D, heads, rows, 1] (packed, D even and at most 512),
// `weight` F32 or BF16 [D], section i rotating dims[i] values from the sum
// of the earlier ones by `positions[i]` I32 [rows], NEOX or normal pairs,
// at `base`; the sections cover D. F32 or BF16 (`type`) of x's shape,
// disjoint from its operands (ops_ext.h RmsNormMulRope3d, a block a row).
ggml_tensor* NormRopeSections(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                              std::span<ggml_tensor* const> positions, float eps, float base,
                              bool neox, std::span<const std::uint32_t> dims,
                              ggml_type type = GGML_TYPE_F32);
struct NormRopeSectionsArgs {
  float eps = 0.0f;
  float base = 0.0f;
  bool neox = false;
  std::size_t sections = 0;
  std::array<int, 3> dims{};
  std::array<const ggml_tensor*, 3> positions{};
};
std::expected<NormRopeSectionsArgs, KernelFailure> CheckNormRopeSections(const ggml_tensor* node);
std::expected<void, KernelFailure> RunNormRopeSections(LaunchContext& launch, ggml_tensor* node);

// SwiGLU into BF16 (ir Op::kGlu kSwiGlu recorded in BF16), as
// llmp.image.swiglu_bf16: silu(gate) · up of packed `gate` and `up` of one
// shape and float type (F32 or BF16), into packed BF16 of their shape,
// disjoint from them (ops_ext.h SwiGluToBf16).
ggml_tensor* SwiGluBf16(ggml_context* context, ggml_tensor* gate, ggml_tensor* up);
std::expected<void, KernelFailure> CheckSwiGluBf16(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSwiGluBf16(LaunchContext& launch, ggml_tensor* node);

// GeGLU (GELU-tanh) into BF16 (ir Op::kGlu kGeGluTanh recorded in BF16), as
// llmp.geglu_bf16: gelu_tanh(gate) · up of packed `gate` and `up` of one
// shape and float type (F32 or BF16), into packed BF16 of their shape,
// disjoint from them (ops_ext.h GeGluToBf16).
ggml_tensor* GeGluBf16(ggml_context* context, ggml_tensor* gate, ggml_tensor* up);
std::expected<void, KernelFailure> CheckGeGluBf16(const ggml_tensor* node);
std::expected<void, KernelFailure> RunGeGluBf16(LaunchContext& launch, ggml_tensor* node);

// SwiGLU into F16 (ir Op::kGlu kSwiGlu recorded in F16), as llmp.swiglu_f16:
// silu(gate) · up of packed `gate` and `up` of one shape and float type (F32
// or F16), into packed F16 of their shape, disjoint from them.
ggml_tensor* SwiGluF16(ggml_context* context, ggml_tensor* gate, ggml_tensor* up);
std::expected<void, KernelFailure> CheckSwiGluF16(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSwiGluF16(LaunchContext& launch, ggml_tensor* node);

// GeGLU (GELU-tanh) into F16 (ir Op::kGlu kGeGluTanh recorded in F16), as
// llmp.geglu_f16: gelu_tanh(gate) · up of packed `gate` and `up` of one shape
// and float type (F32 or F16), into packed F16 of their shape, disjoint from
// them.
ggml_tensor* GeGluF16(ggml_context* context, ggml_tensor* gate, ggml_tensor* up);
std::expected<void, KernelFailure> CheckGeGluF16(const ggml_tensor* node);
std::expected<void, KernelFailure> RunGeGluF16(LaunchContext& launch, ggml_tensor* node);

// An attention mask packed once for a step's attentions (ir FusedKind::
// kAttentionMaskPack), as llmp.image.attention_mask_pack: `mask` F32 [C, R,
// 1, N] (elements packed; N planes, an image batch's) into F16 [cells,
// rows, 1, N] (cells a multiple of 256 at least C, rows at least R), each
// plane alike, -inf past the mask, a row the mask leaves
// whole (all zero) marked by -0 at its first element for the attention to
// skip (ops_ext.h's kernels; attention_f32.h QkAttention).
ggml_tensor* AttentionMaskPack(ggml_context* context, ggml_tensor* mask, std::int64_t cells,
                               std::int64_t rows);
std::expected<void, KernelFailure> CheckAttentionMaskPack(const ggml_tensor* node);

// A rotation table (ir FusedKind::kRopeTable), as llmp.image.rope_table:
// F32 [2, D / 2, R], each row's pairs' cos and sin of its sections' angles
// (normal pairs; `dims` the sections' widths, `positions` their I32 [R]).
ggml_tensor* RopeTable(ggml_context* context, std::span<ggml_tensor* const> positions,
                       std::span<const std::uint32_t> dims, float base);
struct RopeTableArgs {
  float base = 0.0f;
  std::size_t sections = 0;
  std::array<int, 3> dims{};
  std::array<const ggml_tensor*, 3> positions{};
};
std::expected<RopeTableArgs, KernelFailure> CheckRopeTable(const ggml_tensor* node);
std::expected<void, KernelFailure> RunRopeTable(LaunchContext& launch, ggml_tensor* node);

// Attention of RMS-normed, table-rotated queries over packed BF16 rows (ir
// FusedKind::kQkAttention), as llmp.image.qk_attention: `q` BF16 [128 · H,
// N · R], `wq` BF16 or F32 [128] (an importer-widened norm scale), `k` and
// `v` BF16 [128 · Hk, N · R] (H a multiple of Hk), `mask` a packed F16
// [cells, >= R, 1, N] (AttentionMaskPack's, cells at least R rounded up to
// 256), `table` F32 [2, 64, N · R] (RopeTable's), into F32 or BF16 (`type`)
// [128 · H, N · R]: N images (the mask's planes), each image's rows its own
// attention under its own plane (attention_f32.cu's row-major BF16 kernel,
// an image a grid z, with the query's norm and rotation in it).
ggml_tensor* QkAttention(ggml_context* context, ggml_tensor* q, ggml_tensor* wq, ggml_tensor* k,
                         ggml_tensor* v, ggml_tensor* mask, ggml_tensor* table, float eps,
                         float scale, ggml_type type);
std::expected<void, KernelFailure> CheckQkAttention(const ggml_tensor* node);

// A layer norm modulated by one of two rows' vectors (ir FusedKind::
// kLayerNormModulateSplit), as llmp.image.layer_norm_modulate_split: each
// row r of packed F32 `x` [C, R] (or each image's of [C, R, N]) layer-normed
// (eps) times 1 + (`a` where r < split, else `b`), packed F32 [C], into
// packed F32 or BF16 (`type`) of x's shape (ops_ext.cu's rows modulation
// kernels).
ggml_tensor* LayerNormModulateSplit(ggml_context* context, ggml_tensor* x, ggml_tensor* a,
                                    ggml_tensor* b, float eps, std::int64_t split, ggml_type type);
std::expected<void, KernelFailure> CheckLayerNormModulateSplit(const ggml_tensor* node);
std::expected<void, KernelFailure> RunLayerNormModulateSplit(LaunchContext& launch,
                                                             ggml_tensor* node);
// A gated residual by one of two rows' gates (ir FusedKind::
// kGatedResidualSplit), as llmp.image.gated_residual_split: packed F32 or
// BF16 `carry` [C, R] (or N images' [C, R, N]) + `branch` (packed F32 or
// BF16 of its shape) · tanh(`a` where row r of its image < split, else
// `b`), into packed F32 of its shape (`type`: or BF16, only joined, below).
ggml_tensor* GatedResidualSplit(ggml_context* context, ggml_tensor* carry, ggml_tensor* branch,
                                ggml_tensor* a, ggml_tensor* b, std::int64_t split,
                                ggml_type type = GGML_TYPE_F32);
std::expected<void, KernelFailure> CheckGatedResidualSplit(const ggml_tensor* node);
std::expected<void, KernelFailure> RunGatedResidualSplit(LaunchContext& launch, ggml_tensor* node);
// The two above joined (ir FusedKind::kGatedResidualModulateSplit), as
// llmp.image.gated_residual_modulate_split: `residual` a GatedResidualSplit
// and `modulated` a LayerNormModulateSplit of it (MarkJoined), split at one
// row, launched as one pass that writes both (ops_ext.cu's residual
// modulation kernels).
void MarkJoined(ggml_tensor* modulated);
bool Joined(const ggml_tensor* residual, const ggml_tensor* modulated);
std::expected<void, KernelFailure> CheckGatedResidualModulateSplit(const ggml_tensor* residual,
                                                                   const ggml_tensor* modulated);
std::expected<void, KernelFailure> RunGatedResidualModulateSplit(LaunchContext& launch,
                                                                 ggml_tensor* residual,
                                                                 ggml_tensor* modulated);
// A shortcut's duplicate-up added (ir FusedKind::kDupUpAdd), as
// llmp.image.dup_up_add: packed F32 `x` [2W, 2H, Co, 1] plus the last
// `factor_t` frame of packed F32 `shortcut` [W, H, Ci, 1], each channel
// repeated Co · factor_t · 4 / Ci times and spread over 2x2 pixels
// (ops_ext.h DupUpAddF32), into packed F32 [2W, 2H, Co, 1] (in place over
// `x` allowed).
ggml_tensor* DupUpAdd(ggml_context* context, ggml_tensor* x, ggml_tensor* shortcut,
                      std::int64_t factor_t);
std::expected<void, KernelFailure> CheckDupUpAdd(const ggml_tensor* node);
std::expected<void, KernelFailure> RunDupUpAdd(LaunchContext& launch, ggml_tensor* node);

// Local causal relative-position self-attention (ir FusedKind::kRelativeWindowAttention),
// as llmp.relative_window_attn: q, k, v [D, T, H], rel [D, R > window, H], all packed F32.
ggml_tensor* RelativeWindowAttn(ggml_context* context, ggml_tensor* q, ggml_tensor* k,
                                ggml_tensor* v, ggml_tensor* rel, std::uint32_t window,
                                float softcap);
std::expected<void, KernelFailure> CheckRelativeWindowAttn(const ggml_tensor* node);
std::expected<void, KernelFailure> RunRelativeWindowAttn(LaunchContext& launch, ggml_tensor* node);
// A 1x1 convolution (ir Op::kConv2d with a 1x1 kernel, no padding), as
// llmp.image.conv1x1: packed F32 `x` [W, H, Ci, 1], `kernel` [1, 1, Ci, Co]
// and `bias` [Co] into packed F32 [W, H, Co, 1]: one cuBLAS F32 product over
// the pixels, then the bias (the lent handle).
ggml_tensor* Conv1x1(ggml_context* context, ggml_tensor* kernel, ggml_tensor* x, ggml_tensor* bias);
std::expected<void, KernelFailure> CheckConv1x1(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanConv1x1(const LaunchContext& launch,
                                                        const ggml_tensor* node);
std::expected<void, KernelFailure> RunConv1x1(LaunchContext& launch, ggml_tensor* node);
// Generic no-workspace spatial convolution fallback. Reads supported F32/BF16
// kernel and bias storage through their original strides, writes packed F32.
ggml_tensor* Conv2dStrided(ggml_context* context, ggml_tensor* kernel, ggml_tensor* x,
                           ggml_tensor* bias, std::int64_t stride, std::int64_t padding,
                           std::int64_t dilation);
std::expected<void, KernelFailure> RunConv2dStrided(LaunchContext& launch, ggml_tensor* node);

// Media's 1-D operations (ir Op::kConv1d, Op::kConvTranspose1d and
// FusedKind::kLstm; media_ops.cu). Activations are packed F32 [T, C, N],
// weights F32, F16 or BF16 read in place through their element strides
// (D-108), the bias optional and of the same encodings; results packed F32.
inline constexpr const char* kConv1dDirectName = "llmp.conv1d.direct";
inline constexpr const char* kConvTranspose1dName = "llmp.conv_transpose_1d";
// The same operations as implicit GEMMs (media_ops.cu): a block a 64-channel
// by 128-position output tile, the reduction over the group's channels times
// the taps staged through shared memory, F32 FMA. The transposed one is
// polyphase: one GEMM an output phase over only the taps that reach it.
inline constexpr const char* kConv1dGemmName = "llmp.conv1d.gemm";
inline constexpr const char* kConvTranspose1dGemmName = "llmp.conv_transpose_1d.gemm";
// The polyphase GEMM's tap table bound: K and the stride at most this.
inline constexpr std::int64_t kConvGemmMaxTaps = 64;
inline constexpr const char* kLstmName = "llmp.lstm";
inline constexpr const char* kInstanceNormAffineName = "llmp.instance_norm_affine";
inline constexpr const char* kSnakeAlphaName = "llmp.snake_alpha";
inline constexpr const char* kSnakeBetaName = "llmp.snake_beta";
inline constexpr const char* kWeightNormName = "llmp.weight_norm";
// A direct 1-D convolution, one thread an output, the group's channels and
// the taps summed in F32: `kernel` [K, IC / g, OC], `x` [T, IC, N].
// `gemm` makes the implicit-GEMM node (kConv1dGemmName) instead.
ggml_tensor* Conv1dDirect(ggml_context* context, ggml_tensor* kernel, ggml_tensor* x,
                          ggml_tensor* bias, std::int64_t stride, std::int64_t padding,
                          std::int64_t dilation, std::int64_t groups, bool gemm = false);
std::expected<void, KernelFailure> CheckConv1dDirect(const ggml_tensor* node);
std::expected<void, KernelFailure> RunConv1dDirect(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> CheckConv1dGemm(const ggml_tensor* node);
std::expected<void, KernelFailure> RunConv1dGemm(LaunchContext& launch, ggml_tensor* node);
// A transposed 1-D convolution as a gather, one thread an output over the
// taps that reach it: `kernel` [K, OC / g, IC], `x` [T, IC, N].
ggml_tensor* ConvTranspose1dDirect(ggml_context* context, ggml_tensor* kernel, ggml_tensor* x,
                                   ggml_tensor* bias, std::int64_t stride, std::int64_t padding,
                                   std::int64_t output_padding, std::int64_t dilation,
                                   std::int64_t groups, bool gemm = false);
std::expected<void, KernelFailure> CheckConvTranspose1d(const ggml_tensor* node);
std::expected<void, KernelFailure> RunConvTranspose1d(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> CheckConvTranspose1dGemm(const ggml_tensor* node);
std::expected<void, KernelFailure> RunConvTranspose1dGemm(LaunchContext& launch, ggml_tensor* node);
// One LSTM direction (ir fused.lstm): `xp` F32 [4H, T, B] (any F32 strides),
// `w_hh` [H, 4H], optional packed F32 `h0` and `c0` [H, B]; packed F32 [H,
// T, B]. One block a sequence, the steps in order (reverse: from the last),
// a warp per gate row's recurrent product; H at most 2,048.
ggml_tensor* Lstm(ggml_context* context, ggml_tensor* xp, ggml_tensor* w_hh, ggml_tensor* h0,
                  ggml_tensor* c0, bool reverse);
std::expected<void, KernelFailure> CheckLstm(const ggml_tensor* node);
std::expected<void, KernelFailure> RunLstm(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* InstanceNormAffine(ggml_context* context, ggml_tensor* x, ggml_tensor* gb, float eps,
                                float gamma_bias);
std::expected<void, KernelFailure> CheckInstanceNormAffine(const ggml_tensor* node);
std::expected<void, KernelFailure> RunInstanceNormAffine(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* SnakeAlpha(ggml_context* context, ggml_tensor* x, ggml_tensor* alpha);
std::expected<void, KernelFailure> CheckSnakeAlpha(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSnakeAlpha(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* SnakeBeta(ggml_context* context, ggml_tensor* x, ggml_tensor* alpha,
                       ggml_tensor* beta);
std::expected<void, KernelFailure> CheckSnakeBeta(const ggml_tensor* node);
std::expected<void, KernelFailure> RunSnakeBeta(LaunchContext& launch, ggml_tensor* node);
ggml_tensor* WeightNorm(ggml_context* context, ggml_tensor* v, ggml_tensor* g);
std::expected<void, KernelFailure> CheckWeightNorm(const ggml_tensor* node);
std::expected<void, KernelFailure> RunWeightNorm(LaunchContext& launch, ggml_tensor* node);

// GemmBf16 with the GB10's pinned cuBLASLt algorithms where its shape has
// one (llmp.gemm.bf16_lt; mul_mat_cublas.cu kGb10LtPins), else GemmBf16's
// cublasGemmEx.
void SetGemmBf16Pinned(ggml_tensor* node);
bool GemmBf16Pinned(const ggml_tensor* node);

// And the fast path's routing:
//
//   llmp.moe.router   a token a warp: the router logits' softmax, the
//                       `used` most probable experts (descending, the lower
//                       index first among equals) and their probabilities
//                       renormalized (their sum clamped below at 2^-14, as
//                       build_moe_ffn clamps it), and the shared expert's gate
//                       logit (the gate row · x): a blob of I32 ids [used,
//                       t], then F32 weights [used, t], then F32 gate logits
//                       [t] (MoeRouterLayout).
struct MoeRouterLayout {
  std::int64_t used = 0;
  std::int64_t t = 0;
  static constexpr std::uint64_t ids() { return 0; }
  std::uint64_t weights() const { return static_cast<std::uint64_t>(used * t) * 4; }
  std::uint64_t gate() const { return static_cast<std::uint64_t>(2 * used * t) * 4; }
  std::int64_t ints() const { return (2 * used * t) + t; }
};
// `logits` F32 [experts, t], `x` F32 [width, t], `gate_row` BF16 [width]
// (the ModelOpt checkpoint's) or F32 [width] (a GGUF checkpoint's): I32
// [MoeRouterLayout.ints()].
ggml_tensor* MoeRouter(ggml_context* context, ggml_tensor* logits, ggml_tensor* x,
                       ggml_tensor* gate_row, std::int64_t used);
std::expected<void, KernelFailure> CheckMoeRouter(const ggml_tensor* node);
std::expected<void, KernelFailure> RunMoeRouter(LaunchContext& launch, ggml_tensor* node);

// And QSA's attention inputs and output:
//
//   llmp.qsa.prep            a head of a token a warp: its rms_norm times
//                              the norm weight, then the interleaved mrope
//                              (NEOX pairs (i, i + 32) of the first 64
//                              dimensions, theta = pos · theta_scale^i, pos
//                              the token's position in pair i's IMROPE
//                              section, as GGML's rope_multi computes it),
//                              packed [d, heads, t];
//   llmp.qsa.gate_quantize   the attention's output times sigmoid of its
//                              gate (the second half of each head's query
//                              projection), quantized to MXFP8 for the output
//                              projection (RowsLayout).
// `x` F32 [.., t] whose heads of d values sit `stride` values apart from
// its row's start, `weight` F32 [d], `positions` I32 [4 · t] (section-major):
// F32 [d, heads, t]. d a multiple of 32, at most 512; 64 rotated
// dimensions.
// `sections`: the rotation's IMROPE sections, a byte each (PackedSections),
// whose pair takes its section's positions (the i-th t of the four); 0
// rotates every pair at the first section's.
ggml_tensor* QsaPrep(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                     ggml_tensor* positions, std::int64_t d, std::int64_t heads,
                     std::int64_t stride, float eps, float theta_scale, std::uint32_t sections = 0);
// A rotation's four IMROPE sections in a byte each (section i at bits
// 8i), or nullopt when one exceeds a byte.
std::optional<std::uint32_t> PackedSections(const std::array<std::uint32_t, 4>& sections);
// Streaming recipes carry every supported scalar explicitly. step is the
// source head stride for prep and the block ratio for pool; all indices are
// bounded I32, and byte/row offsets use 64 bits. No temporary allocation.
struct QsaStreamingParams {
  float eps = 0.0F;
  float theta_scale = 1.0F;
  float frequency_scale = 1.0F;
  float attention = 1.0F;
  std::uint32_t dims = 0;
  std::uint32_t offset = 0;
  std::uint32_t step = 0;
  // Prep: the rotation's IMROPE sections (PackedSections), each pair at its
  // section's positions; 0 every pair at the first's. Pool: 0 (its block
  // rotates at the block's first cell).
  std::uint32_t sections = 0;
};
QsaStreamingParams QsaStreamingParamsOf(const ggml_tensor* node);
bool QsaStreaming(const ggml_tensor* node);
bool QsaPoolBlockPositionsWindowed(const ggml_tensor* node);
bool QsaStreamingScalars(const QsaStreamingParams& p, std::uint64_t d);
ggml_tensor* QsaPrepStreaming(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                              ggml_tensor* positions, std::int64_t d, std::int64_t heads,
                              const QsaStreamingParams& params);
ggml_tensor* QsaPoolStreaming(ggml_context* context, ggml_tensor* raw, ggml_tensor* blocks,
                              ggml_tensor* weight, ggml_tensor* positions,
                              ggml_tensor* block_positions, const QsaStreamingParams& params,
                              bool block_positions_windowed = true);
std::expected<void, KernelFailure> CheckQsaPrepSchedule(const ggml_tensor* node, bool streaming);
std::expected<void, KernelFailure> CheckQsaPoolSchedule(const ggml_tensor* node, bool streaming);
std::expected<void, KernelFailure> RunQsaPrepStreaming(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunQsaPoolStreaming(LaunchContext& launch, ggml_tensor* node);
// `attn` F32 [d · heads, t] (packed), `q_full` F32 [2 · d · heads, t] (each
// head's query then its gate): I8 [RowsLayout{d · heads, t}.bytes()].
ggml_tensor* QsaGateQuantize(ggml_context* context, ggml_tensor* attn, ggml_tensor* q_full,
                             std::int64_t d);
std::expected<void, KernelFailure> CheckQsaPrep(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckQsaGateQuantize(const ggml_tensor* node);
std::expected<void, KernelFailure> RunQsaPrep(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunQsaGateQuantize(LaunchContext& launch, ggml_tensor* node);

// And QSA at any depth (qsa_sparse.cu),
// which never builds a tensor of every cell by every row:
//
//   llmp.qsa.pool   the indexer's block keys, cached: for each block of
//                     `ratio` cells that the chunk completes (all of its
//                     cells at or before the chunk's last position, not
//                     before its first), its raw keys summed in order and
//                     scaled by 1 / ratio, then llmp.qsa.prep's norm and
//                     rotation at the block's first position, rounded to
//                     BF16 and written in place into the state's block keys
//                     (a warp a block). Its output is a marker the
//                     selection reads, so it runs first.
//   llmp.qsa.topk   build_qsa_top_k's selection as a list of cells: each
//                     complete block's score is its heads' relu scores
//                     (the query rounded to BF16 times the block key, F32
//                     sums; a tensor-core product past kQsaTopKVecRows
//                     rows) summed in head order; the token's own
//                     incomplete block is always kept (build_qsa_top_k's
//                     1e9 bias) and later cells are never visible. The
//                     `width` best visible cells are kept, the lower cell
//                     first among equals (where GGML's top_k keeps any, RE-031),
//                     deterministically at any depth: a byte-wise radix
//                     select for the width-th largest order-preserving key
//                     within tiles of kQsaTopKTile blocks, the tiles'
//                     candidates then selected again (TensorFold #93's
//                     technique). Out: each token's kept cells in
//                     ascending order, then -1 to the row's end.
//   llmp.qsa.attn   attention over those cells alone: a warp a token's
//                     KV head (its query heads as one tensor-core tile) and
//                     a share of its cells, which it gathers 16 at a time
//                     (K and V double-buffered), with the online softmax;
//                     shares of one token combined in order. F16 products
//                     with F32 sums and softmax, the query scaled before it
//                     is rounded, as GGML's MMA flash attention computes.
//
// `raw` F32 [d, cells] (the raw key cache, as its set_rows node),
// `blocks` BF16 [d, cells / ratio] (the block keys, written in place),
// `weight` F32 [d], `positions` I32 [t] (logical cache offsets),
// `block_positions` I32 [4 · block_count] (per-axis rotary positions of each
// block's first cell, section-major): I32 [1]. d a multiple of 32, at most
// 512, 64 rotated dimensions.
ggml_tensor* QsaPool(ggml_context* context, ggml_tensor* raw, ggml_tensor* blocks,
                     ggml_tensor* weight, ggml_tensor* positions, ggml_tensor* block_positions,
                     std::int64_t ratio, float eps, float theta_scale, std::uint32_t sections = 0,
                     bool block_positions_windowed = true);
// `q` F32 [d, heads, t] (indexer queries), `blocks` BF16
// [d, at least n_blocks] (the block keys), `positions` as the pool's,
// `pool` its llmp.qsa.pool node: I32 [QsaTopKRow(width), t]. Draws scratch
// (PlanQsaTopK). At most kQsaTopKMaxTiles tiles.
inline constexpr std::int64_t kQsaTopKVecRows = 16;
inline constexpr std::int64_t kQsaTopKTile = 8192;
// (Tiles to 262,144 cells at a ratio of 4, Qwen3.8's configured maximum.)
inline constexpr std::int64_t kQsaTopKMaxTiles = 8;
// The candidates the second selection holds: 256 threads, 32 each.
inline constexpr std::int64_t kQsaTopKCandidates = 8192;
inline constexpr std::int64_t kQsaIndexDim = 128;
inline constexpr std::int64_t kQsaIndexHeads = 4;
inline constexpr std::int64_t kQsaAttnHead = 256;
// A token's row of kept cells: the width rounded up to whole 16-cell
// gathers.
constexpr std::int64_t QsaTopKRow(std::int64_t width) { return (width + 15) / 16 * 16; }
// The selection's scratch: each token's block keys (U32 [n_blocks, t]), the
// queries in BF16 ([d, heads, t]), and past one tile each tile's candidates
// (U32 key and block pairs, `candidates` a tile) and their counts.
struct QsaTopKLayout {
  std::int64_t t = 0;
  std::int64_t n_blocks = 0;
  std::int64_t width = 0;
  std::int64_t ratio = 0;
  std::int64_t d = kQsaIndexDim;
  std::int64_t heads = kQsaIndexHeads;
  // Selection has a bounded tile/candidate array and a CUDA grid-y per row.
  // Conversion uses grid-x; input byte addressing and generic loop counters
  // must also fit. These are algorithm/launch bounds, not model dimensions.
  bool valid() const {
    constexpr std::int64_t max_grid_values = std::int64_t{INT32_MAX} * 256;
    return t >= 1 && t <= 65535 && n_blocks >= 1 && n_blocks <= kQsaTopKTile * kQsaTopKMaxTiles &&
           ratio >= 1 && ratio <= 32 && width >= 1 && width <= n_blocks * ratio && d >= 1 &&
           d <= INT32_MAX && heads >= 1 && heads <= INT32_MAX && d <= max_grid_values / heads / t &&
           tiles() * candidates() <= kQsaTopKCandidates;
  }
  bool legacy_scores() const { return d == kQsaIndexDim && heads == kQsaIndexHeads; }
  static constexpr std::uint64_t Align(std::uint64_t b) { return (b + 255) / 256 * 256; }
  std::int64_t tiles() const { return (n_blocks + kQsaTopKTile - 1) / kQsaTopKTile; }
  // A tile keeps at most every block with a kept cell: whole blocks but the
  // token's own and the last one kept in part.
  std::int64_t candidates() const { return ((width + ratio - 1) / ratio) + 2; }
  static constexpr std::uint64_t keys() { return 0; }
  std::uint64_t query() const {
    return Align(static_cast<std::uint64_t>(t) * static_cast<std::uint64_t>(n_blocks) * 4);
  }
  std::uint64_t pairs() const {
    return query() + Align(static_cast<std::uint64_t>(t * d * heads) * 2);
  }
  std::uint64_t counts() const {
    return pairs() +
           Align(tiles() > 1 ? static_cast<std::uint64_t>(t * tiles() * candidates()) * 8 : 0);
  }
  std::uint64_t bytes() const {
    return counts() + Align(tiles() > 1 ? static_cast<std::uint64_t>(t * tiles()) * 4 : 0);
  }
};
// The attention's shares of a token's KV head: enough warps for a decode
// step or a verify, each at least 4 gathers; one past about 96 tokens.
constexpr std::int64_t QsaAttnShares(std::int64_t t, std::int64_t kv_heads, std::int64_t row) {
  if (t <= 0 || kv_heads <= 0) return 1;
  const std::int64_t gathers = row / 16;
  const std::int64_t items = t * kv_heads;
  const std::int64_t wanted = (192 + items - 1) / items;
  const std::int64_t most = (gathers + 3) / 4;
  const std::int64_t shares = wanted < most ? wanted : most;
  return shares < 1 ? 1 : shares;
}
// A share's partial result: each query head's running max and sum, then its
// unnormalized output (F32).
constexpr std::uint64_t QsaAttnPartial(std::int64_t group, std::int64_t d = kQsaAttnHead) {
  return static_cast<std::uint64_t>(group) * (2 + static_cast<std::uint64_t>(d)) * 4;
}
ggml_tensor* QsaTopK(ggml_context* context, ggml_tensor* q, ggml_tensor* blocks,
                     ggml_tensor* positions, ggml_tensor* pool, std::int64_t n_blocks,
                     std::int64_t width, std::int64_t ratio);
// `q` F32 [d, heads, t] (llmp.qsa.prep's), `k` and `v` F16 or Q8_0 [d ·
// kv_heads, cells] (the caches, as their set_rows nodes, with equal
// row strides), `cells` a llmp.qsa.topk node: F32 [d · heads, t].
// Any checked positive head width d (d % 32 == 0 when K/V are Q8_0) and
// positive integral GQA ratio (heads % kv_heads == 0). Draws scratch past
// one share per token's head (PlanQsaAttn).
ggml_tensor* QsaAttn(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                     ggml_tensor* cells, float scale);
inline constexpr std::string_view kQsaOwnersPoolStoreName = "llmp.qsa.owners_pool_store";
inline constexpr std::size_t kQsaOwnersPoolStoreMax = 16;
std::expected<void, KernelFailure> CheckQsaPool(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckQsaOwnersPoolStore(
    std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckQsaTopK(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckQsaAttn(const ggml_tensor* node);
// Scratch bytes: the keys of every token's blocks, and past one tile the
// tiles' candidates; the attention's shares' partial results.
std::uint64_t PlanQsaTopK(const ggml_tensor* node);
std::uint64_t PlanQsaAttn(const ggml_tensor* node);
std::expected<void, KernelFailure> RunQsaPool(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunQsaOwnersPoolStore(LaunchContext& launch,
                                                         std::span<ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunQsaTopK(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunQsaAttn(LaunchContext& launch, ggml_tensor* node);

// DeepSeek V4's fast decode plan (the owner's policy, 2026-09-28: speed
// before bit-exactness; the DeepSeek fused plan), llmpalooza's own
// kernels (llmp.q8_1 and llmp.vecq in vecq.cu, which every GGML-encoded
// family's decode uses; the rest in dsv4_fast.cu), none of them GGML's
// arithmetic bit for bit:
//
//   llmp.q8_1         F32 rows quantized once to GGML's Q8_1 blocks
//                       (quantize_row_q8_1_cuda), each row padded to 512
//                       values, for every product that reads them;
//   llmp.vecq         a quantized vector product over Q8_1 activations,
//                       up to kVecQTokens tokens: dense (each weight row
//                       read once for every token), or routed experts
//                       (ids), each distinct expert of the chunk read once
//                       for every token that selected it; with gate weights
//                       its SwiGLU (clamped) in the same kernel. Under one
//                       launch configuration a token's sums take the same
//                       arithmetic however many tokens share the read; the
//                       default configuration follows the token count, so
//                       a verify's rows need not equal their one-row
//                       steps' bit for bit (D-092's exact mode does);
//   llmp.dsv4.route   the routing: sqrt(softplus(logits)), the top
//                       experts by it plus the bias (or the hash layers'
//                       table's), their weights normalized and scaled: I32
//                       [2 · used, tokens], the ids then the weights' bits;
//   llmp.dsv4.combine the routed experts' weighted sum plus the shared
//                       expert's output;
//   llmp.dsv4.hc_mix  the hyper-connection mixes' partial sums (each
//                       stream group's dot products with the mixing
//                       weights, and its sum of squares), over chunks of
//                       the flattened streams;
//   llmp.dsv4.hc_pre  the mixes, pre and post weights and the Sinkhorn
//                       combination, the streams' weighted sum and its
//                       RMSNorm times the layer's norm weight: F32
//                       [(width + tail) · tokens], the normed rows packed,
//                       then each token's post, comb and funded pre scratch.
//                       HcFullLayout defines the tail; the legacy four-stream
//                       schedule retains its original 32-float pitch.
//
// `q8` of a vecq node is a llmp.q8_1 node. Routed products read `ids`
// (I32 [used, tokens], rows may be strided, as a llmp.dsv4.route node's
// first columns); an id is not checked on the device against the experts
// (the routing and the hash table's check bound it, as for mul_mat_id).
// The fast plan's chunks take vecq to kVecQTokens rows; a wave of several
// sequences' rows (a joined wave) to kVecQMaxTokens, routed
// products to 128 (token, slot) pairs.
inline constexpr std::int64_t kVecQTokens = 8;
inline constexpr std::int64_t kVecQMaxTokens = 16;
inline constexpr std::int64_t kVecQMaxRoutedTokens = 32;
inline constexpr std::int64_t kDsv4HcChunks = 256;
inline constexpr std::int64_t kDsv4HcChunkThreads = 64;  // a hc_mix block's threads
enum class VecQGlu : std::int32_t {
  kNone = 0,
  kSwiglu = 1,
  kSwigluClamp = 2,
  kGeGlu = 3,
  kSwiGluOai = 4,
};
// `x` F32 [k, rows, planes]: I8, the Q8_1 blocks of rows · planes rows.
ggml_tensor* QuantizeQ8(ggml_context* context, ggml_tensor* x);
// Dense: `weights` [k, n], `q8` of [k, tokens]: F32 [n, tokens]. Grouped
// (`weights` [k, n, groups] and no ids, `per_slot`): matrix g over row g of
// `q8` of [k, groups, tokens]: F32 [n, groups, tokens]. Routed:
// `weights` [k, n, experts] at their stride, `ids` I32 [used, tokens]; `q8`
// of [k, tokens] (each token's row serves its slots) or, with `per_slot`,
// of [k, used, tokens]: F32 [n, used, tokens]. `gate` (optional): weights of
// `weights`' type, shape and strides; the result is glu(gate · x + g_bias,
// weights · x + w_bias). `w_bias` / `g_bias` (optional, routed only): F32
// [n, experts] packed per-expert biases.
// kGeGlu uses the pinned GELU-tanh and requires a zero clamp limit.
// kSwiGluOai uses alpha = 1.702 and positive finite clamp limit.
// Callers opt into it; ordinary products plus split GeGLU remain the fallback.
ggml_tensor* VecQ(ggml_context* context, ggml_tensor* weights, ggml_tensor* q8, ggml_tensor* ids,
                  std::int64_t tokens, bool per_slot, ggml_tensor* gate = nullptr,
                  VecQGlu glu = VecQGlu::kNone, float limit = 0.0f, ggml_tensor* w_bias = nullptr,
                  ggml_tensor* g_bias = nullptr);
// A vecq node takes the configuration a one-token product of its shape
// takes (its rows, warps and reduction), whatever its tokens: each token's
// sums then equal a one-token step's bit for bit (a wave of one-row steps). A dense product without
// a GLU computes four tokens a pass, reading each weight block once for them; routed and GLU
// products one token a pass, their weights read again from cache.
void SetVecQOneToken(ggml_tensor* node);
bool VecQOneToken(const ggml_tensor* node);
// Same routing arithmetic with explicit per-row IDs. Output planes are
// packed I32 IDs[used,T], then F32 weights[used,T], rather than Dsv4Route's
// interleaved rows.
ggml_tensor* RouteSelectedIds(ggml_context* context, ggml_tensor* logits, ggml_tensor* ids,
                              std::int64_t used, bool norm, float clamp, float scale);

// Biased sqrt-softplus top-k with packed IDs/weights planes, at most eight rows.
ggml_tensor* RouteBiasedTopK(ggml_context* context, ggml_tensor* logits, ggml_tensor* bias,
                             std::int64_t used, bool norm, float scale);
ggml_tensor* RouteSigmoidTopK(ggml_context* context, ggml_tensor* logits, ggml_tensor* bias,
                              std::int64_t used, bool norm, float scale, std::int64_t n_group = 0,
                              std::int64_t topk_group = 0);
ggml_tensor* VideoRope(ggml_context* context, ggml_tensor* x, ggml_tensor* positions,
                       std::int64_t dims, std::int64_t sec0, std::int64_t sec1, std::int64_t sec2,
                       float base, float scale);

// `logits` F32 [experts, tokens]; `bias` F32 [experts] or null; `table`
// I32 [used, vocab] and `tokens` I32 [tokens], or both null.
ggml_tensor* Dsv4Route(ggml_context* context, ggml_tensor* logits, ggml_tensor* bias,
                       ggml_tensor* table, ggml_tensor* tokens, std::int64_t used, bool norm,
                       float clamp, float scale);
// `down` F32 [n, used, tokens], `route` a llmp.dsv4.route node, `shared`
// F32 [n, tokens]: F32 [n, tokens].
// Same ordered-FMA combine with independently packed F32 [used, tokens] weights.
// No ID lookup: down's slot order is already the selected expert order.
ggml_tensor* CombineSelectedWeights(ggml_context* context, ggml_tensor* down, ggml_tensor* weights,
                                    ggml_tensor* shared);
ggml_tensor* Dsv4Combine(ggml_context* context, ggml_tensor* down, ggml_tensor* route,
                         ggml_tensor* shared);
// `x` F32 [width, hc, tokens] packed, `fn` [width · hc, mixes] of a type
// Dsv4HcMixWeightType takes: F32 [mixes + 1, chunks, tokens]. HcFullLayout
// selects the unchanged legacy chunk schedule or one generic partial. Each
// weight is widened to F32 exactly within its selected reduction schedule.
ggml_tensor* Dsv4HcMix(ggml_context* context, ggml_tensor* x, ggml_tensor* fn);
// The mixing weights' types llmp.dsv4.hc_mix reads: F32, F16 and BF16.
bool Dsv4HcMixWeightType(ggml_type type);
// `partials` a llmp.dsv4.hc_mix node over `x`; `scale` F32 [3], `base`
// F32 [(2 + hc) · hc], `norm` F32 [width].
ggml_tensor* Dsv4HcPre(ggml_context* context, ggml_tensor* partials, ggml_tensor* x,
                       ggml_tensor* scale, ggml_tensor* base, ggml_tensor* norm, float rms_eps,
                       float hc_eps, std::uint32_t iterations);
inline constexpr std::int64_t kDsv4HcTail = 32;  // historical four-stream tail
// Both launch schedules share this checked, output-funded physical contract.
// Generic tails contain post[hc], comb[hc*hc], then pre[hc] scratch.
struct HcFullLayout {
  std::uint64_t width = 0, streams = 0, rows = 0, mixes = 0, chunks = 0, tail = 0;
  std::uint64_t output_bytes = 0, partial_bytes = 0, root_bytes = 0;
  bool legacy_mix = false;
};
std::optional<HcFullLayout> HcFullShape(std::uint64_t width, std::uint64_t hc, std::uint64_t rows);
bool HcFullLegacyPre(const HcFullLayout& layout, std::uint32_t iterations);
// llmp.dsv4.compress: a compressor's blocks before their norm, as
// deepseek4.cpp's build_overlap_compressed_kv_from_state (overlap) or
// build_hca_compressed_kv_from_state computes them from the state ring and
// the chunk's rows: each block's `ratio` (overlap: twice `ratio`, the
// previous block's first half and this one's second) rows named by
// `read_idxs`, softmax-weighted by their scores per channel and summed.
// `state_kv` and `state_score` F32 [c, S], `kv` and `score` F32 [c, tokens]
// (rows may be strided): row s < S of the source is the state's, S + i the
// chunk's row i, and with overlap S + tokens a zero row whose score is
// -inf. c is the head (overlap: twice the head). F32 [head, 1, blocks]; a
// block whose rows' scores are all -inf gives zeros.
ggml_tensor* Dsv4Compress(ggml_context* context, ggml_tensor* state_kv, ggml_tensor* state_score,
                          ggml_tensor* kv, ggml_tensor* score, ggml_tensor* read_idxs,
                          std::int64_t ratio, bool overlap);

// Ordinary GGML dense MMVQ over a separately funded shared Q8_1 producer.
// The original F32 input remains an explicit dependency and retains its
// metadata/lifetime. Consumer selection and row-footprint checks stay original.
ggml_tensor* MmvqPrepared(ggml_context* context, ggml_tensor* weights, ggml_tensor* q8,
                          ggml_tensor* input);
std::expected<ggml_tensor, KernelFailure> MmvqPreparedOriginal(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMmvqPrepared(const ggml_tensor* node);
std::expected<void, KernelFailure> RunMmvqPrepared(LaunchContext& launch, ggml_tensor* node);

// Routed MMVQ / mul_mat_vec_q_moe with fused gate+GLU and/or per-expert F32
// bias (F4c). `weights` [k, n, experts], `x` F32 [k, tokens] (GLU) or
// [k, b1, tokens] (Add), `ids` I32 [used, tokens], optional `gate`, `w_bias`
// [n, experts], `g_bias` [n, experts]. `glu_op` is ggml_glu_op when `gate` is
// non-null, else -1.
struct MmvqMoeUnpacked {
  ggml_tensor original{};  // synthetic GGML_OP_MUL_MAT_ID descriptor for CheckMulMatIdQ / Plan
  ggml_tensor x3d{};       // 3D [k, b1, tokens] view of x
  const ggml_tensor* gate = nullptr;
  const ggml_tensor* w_bias = nullptr;
  const ggml_tensor* g_bias = nullptr;
  int glu_op = -1;
  float glu_limit = 0.0f;
};
ggml_tensor* MmvqMoe(ggml_context* context, ggml_tensor* weights, ggml_tensor* x, ggml_tensor* ids,
                     ggml_tensor* gate, ggml_tensor* w_bias, ggml_tensor* g_bias, int glu_op,
                     float glu_limit);
std::expected<MmvqMoeUnpacked, KernelFailure> MmvqMoeOriginal(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckMmvqMoe(const ggml_tensor* node);
std::expected<void, KernelFailure> RunMmvqMoe(LaunchContext& launch, ggml_tensor* node);

std::expected<void, KernelFailure> CheckQuantizeQ8(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckVecQ(const ggml_tensor* node);
inline constexpr std::string_view kVecQGluQ8Name = "llmp.vecq.glu_q8";
bool VecQGluQ8Pairs(const ggml_tensor* vecq, const ggml_tensor* q8);
std::expected<void, KernelFailure> CheckVecQGluQ8(const ggml_tensor* vecq, const ggml_tensor* q8);
inline constexpr std::string_view kVecQSiblingsName = "llmp.vecq.siblings";
inline constexpr int kVecQSiblingsMax = 3;
bool VecQSiblingsEligible(const ggml_tensor* node);
bool VecQSiblingsCompatible(const ggml_tensor* a, const ggml_tensor* b);
std::expected<void, KernelFailure> CheckVecQSiblings(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckDsv4Route(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckVideoRope(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckDsv4Combine(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckDsv4HcMix(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckDsv4HcPre(const ggml_tensor* node);
// The read indices are not checked on the host: an index outside the
// source reads as the zero row (a score of -inf), never out of bounds.
std::expected<void, KernelFailure> CheckDsv4Compress(const ggml_tensor* node);
// The Q8_1 blocks a llmp.q8_1 node of `k` values by `rows` rows takes.
std::int64_t Q8Bytes(std::int64_t k, std::int64_t rows);
// Whether llmp.vecq has a kernel for a weight type.
bool VecQType(ggml_type type);

// DeepSeek V4's sparse attention at depth (the fast plan over a ring
// window, the spec's attention window; dsv4_sparse.cu), deterministic,
// so a run repeats bit for bit (RE-031):
//
//   llmp.dsv4.lid_topk     the lightning indexer and its selection: each
//                            row's scores over the compressed rows it sees
//                            (its visible count), Σ_h w[h] · relu(q_h · k)
//                            on tensor cores (q rounded to F16 as GGML's
//                            WMMA indexer rounds it, F32 sums), and the
//                            `top` best of them, ties to the lower row,
//                            listed in ascending order and padded with -1
//                            (all it sees when that is fewer). Rows share
//                            each key read four at a time (a verify's rows
//                            one pass); their scores go to pool scratch of
//                            at most kDsv4LidScratch bytes, the rows taken
//                            in groups that fit it.
//   llmp.dsv4.sparse_mask  the attention mask of a compressed layer over
//                            [window cells | compressed rows]: the window's
//                            mask copied (-inf past it to the compressed
//                            rows' start), then 0 at the rows the indexer
//                            selected (CSA: build_top_k_mask's result) or
//                            at the rows each row sees (HCA), -inf
//                            elsewhere; the concatenation's result, in one
//                            pass, with no host-built compressed mask.
inline constexpr std::int64_t kDsv4LidScratch = std::int64_t{128} << 20;
// And its attention: a flash_attn_ext node marked here (op_params[5] = 1,
// a slot GGML leaves free) takes the MMA kernel's sparse gather of its
// unmasked cells (ops_ext.h FlashAttnMma) whenever its n_kv_max cells are
// at most half of K's, not only past upstream's 4,096 cells; the cells
// gathered are the mask's either way.
inline constexpr int kFlashAttnSparseParam = 5;
// Dispatch-local only: a copied node records the explicit launch choice.
// Builders never set it; primitive/reference launches always clear it.
inline constexpr int kFlashAttnWideSparseParam = 6;
// Patch 0026 (fattn-common.cuh): 1 when the mask is proved to be a causal (or
// causal-window) mask over non-wrapped linear cells with no bidirectional
// spans, so a chunk of R rows over C cells hides at least R*(R-1)/2 pairs at
// the upper right. Builders leave it 0; lowering sets it only when the mask
// producer proves that bound. (Words 7-8 are kDsv4HcaFirstParam/TagParam.)
inline constexpr int kFlashAttnCausalMaskParam = 9;
inline void SetFlashAttnSparseAny(ggml_tensor* node) { node->op_params[kFlashAttnSparseParam] = 1; }
inline void SetFlashAttnCausalMask(ggml_tensor* node) {
  node->op_params[kFlashAttnCausalMaskParam] = 1;
}
inline bool FlashAttnCausalMask(const ggml_tensor* node) {
  return node != nullptr && node->op_params[kFlashAttnCausalMaskParam] == 1;
}
// `q` F32 [128, 64, rows] (rows and heads 8-byte aligned), `k` F16 [128,
// n_kv] (the indexer's cache, rows 16-byte aligned), `w` F32 [64, rows],
// `visible` I32 [rows]: I32 [top, rows].
ggml_tensor* Dsv4LidTopK(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* w,
                         ggml_tensor* visible, std::int64_t top);
// `window` F16 [w, rows] (packed rows), and either `top` a
// llmp.dsv4.lid_topk node or `visible` I32 [rows]; `cells` (at least w)
// the compressed rows' start: F16 [cells + n_kv, rows, 1, 1].
ggml_tensor* Dsv4SparseMask(ggml_context* context, ggml_tensor* window, ggml_tensor* top,
                            ggml_tensor* visible, std::int64_t cells, std::int64_t n_kv);
// The checks: operands bound, typed and shaped as above, within the
// kernels' 32-bit extents, the output disjoint from every operand. The
// visible counts are clamped to [0, n_kv] on the device; the selection's
// entries are rows below n_kv or -1, which the mask kernel also bounds.
std::expected<void, KernelFailure> CheckDsv4LidTopK(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckDsv4SparseMask(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanDsv4LidTopK(const LaunchContext& launch,
                                                            const ggml_tensor* node);
std::expected<void, KernelFailure> RunDsv4LidTopK(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunDsv4SparseMask(LaunchContext& launch, ggml_tensor* node);

std::expected<void, KernelFailure> RunQuantizeQ8(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunVecQ(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunVecQGluQ8(LaunchContext& launch, ggml_tensor* vecq,
                                                ggml_tensor* q8);
std::expected<void, KernelFailure> RunVecQSiblings(LaunchContext& launch,
                                                   std::span<ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunDsv4Route(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunVideoRope(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunDsv4Combine(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunDsv4HcMix(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunDsv4HcPre(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunDsv4Compress(LaunchContext& launch, ggml_tensor* node);

// Generic post-plan fusions for F32/F16 transformer blocks (paired by lowering):
// - llmp.layer_norm_affine: ggml.norm -> ggml.mul(w) -> ggml.add(b) in one pass.
// - llmp.add_bias_gelu_erf: ggml.add(x, bias) -> ggml.gelu_erf in one pass.
// - llmp.mul_mat_cublas_bias: ggml.mul_mat.cublas(F16 W, F32 X) + ggml.add(bias)
//   via cuBLASLt CUBLASLT_EPILOGUE_BIAS (with SM121 TMA heuristic) or fallback.
// - llmp.add_vec4: vectorized float4 elementwise add for packed same-shape F32 tensors.
inline constexpr std::string_view kLayerNormAffineName = "llmp.layer_norm_affine";
inline constexpr std::string_view kAddBiasGeluErfName = "llmp.add_bias_gelu_erf";
inline constexpr std::string_view kMulMatCublasBiasName = "llmp.mul_mat_cublas_bias";
inline constexpr std::string_view kAddVec4Name = "llmp.add_vec4";
inline constexpr std::string_view kBiasGeluMulMatBiasName = "llmp.bias_gelu_mul_mat_bias";
inline constexpr std::string_view kCopy3dF16Name = "llmp.copy3d_f16";
inline constexpr std::string_view kMulMatTransposedWName = "llmp.mul_mat_transposed_w";
inline constexpr std::string_view kTransposeAddTransposeName = "llmp.transpose_add_transpose";
inline constexpr std::string_view kMlpGeluF16Name = "llmp.mlp_gelu_f16";
inline constexpr std::string_view kMulMatF16VecBiasName = "llmp.mul_mat_f16_vec_bias";
inline constexpr std::string_view kAddLayerNormAffineName = "llmp.add_layer_norm_affine";
inline constexpr std::string_view kQkvCublasF16Name = "llmp.qkv_cublas_f16";
inline constexpr std::string_view kClampBf16Name = "llmp.clamp_bf16";
inline constexpr std::string_view kAddBf16Name = "llmp.add_bf16";
inline constexpr std::string_view kMulAddName = "llmp.mul_add";
inline constexpr std::string_view kConcatSwiGluBf16Name = "llmp.concat_swiglu_bf16";
inline constexpr std::string_view kConcatVec4Name = "llmp.concat_vec4";
inline constexpr std::string_view kLnModShiftName = "llmp.ln_mod_shift";
inline constexpr std::string_view kMulAddLnModShiftName = "llmp.mul_add_ln_mod_shift";
inline constexpr std::string_view kClampRmsNormName = "llmp.clamp_rms_norm";
inline constexpr std::string_view kGluClampBf16Name = "llmp.glu_clamp_bf16";
inline constexpr std::string_view kRope2dName = "llmp.rope_2d";
inline constexpr std::string_view kQkvBiasRopeName = "llmp.qkv_bias_rope";

bool LayerNormAffinePairs(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* add);
std::expected<void, KernelFailure> CheckLayerNormAffine(const ggml_tensor* norm,
                                                        const ggml_tensor* mul,
                                                        const ggml_tensor* add);
std::expected<void, KernelFailure> RunLayerNormAffine(LaunchContext& launch, ggml_tensor* norm,
                                                      ggml_tensor* mul, ggml_tensor* add);

bool AddLayerNormAffinePairs(const ggml_tensor* res_add, const ggml_tensor* norm,
                             const ggml_tensor* mul, const ggml_tensor* add);
std::expected<void, KernelFailure> CheckAddLayerNormAffine(const ggml_tensor* res_add,
                                                           const ggml_tensor* norm,
                                                           const ggml_tensor* mul,
                                                           const ggml_tensor* add);
std::expected<void, KernelFailure> RunAddLayerNormAffine(LaunchContext& launch,
                                                         ggml_tensor* res_add, ggml_tensor* norm,
                                                         ggml_tensor* mul, ggml_tensor* add);

bool QkvCublasF16Pairs(const ggml_tensor* q_mm, const ggml_tensor* q_add, const ggml_tensor* k_mm,
                       const ggml_tensor* v_mm, const ggml_tensor* v_add);
std::expected<void, KernelFailure> CheckQkvCublasF16(
    const ggml_tensor* q_mm, const ggml_tensor* q_add, const ggml_tensor* k_mm,
    const ggml_tensor* v_mm, const ggml_tensor* v_add, const ggml_tensor* k_cpy = nullptr,
    const ggml_tensor* v_cpy = nullptr, const ggml_tensor* ln_res = nullptr,
    const ggml_tensor* ln_norm = nullptr, const ggml_tensor* ln_mul = nullptr,
    const ggml_tensor* ln_add = nullptr);
std::expected<void, KernelFailure> RunQkvCublasF16(
    LaunchContext& launch, ggml_tensor* q_mm, ggml_tensor* q_add, ggml_tensor* k_mm,
    ggml_tensor* v_mm, ggml_tensor* v_add, ggml_tensor* k_cpy = nullptr,
    ggml_tensor* v_cpy = nullptr, ggml_tensor* ln_res = nullptr, ggml_tensor* ln_norm = nullptr,
    ggml_tensor* ln_mul = nullptr, ggml_tensor* ln_add = nullptr);

bool AddBiasGeluErfPairs(const ggml_tensor* add, const ggml_tensor* gelu);
std::expected<void, KernelFailure> CheckAddBiasGeluErf(const ggml_tensor* add,
                                                       const ggml_tensor* gelu);
std::expected<void, KernelFailure> RunAddBiasGeluErf(LaunchContext& launch, ggml_tensor* add,
                                                     ggml_tensor* gelu);

bool MulMatCublasBiasPairs(const ggml_tensor* mm, const ggml_tensor* add);
std::expected<void, KernelFailure> CheckMulMatCublasBias(const ggml_tensor* mm,
                                                         const ggml_tensor* add,
                                                         const ggml_tensor* cont = nullptr);
std::expected<void, KernelFailure> RunMulMatCublasBias(LaunchContext& launch, ggml_tensor* mm,
                                                       ggml_tensor* add,
                                                       ggml_tensor* cont = nullptr);

bool AddVec4Pairs(const ggml_tensor* add);
std::expected<void, KernelFailure> CheckAddVec4(const ggml_tensor* add);
std::expected<void, KernelFailure> RunAddVec4(LaunchContext& launch, ggml_tensor* add);

bool BiasGeluMulMatBiasPairs(const ggml_tensor* add1, const ggml_tensor* gelu,
                             const ggml_tensor* mm, const ggml_tensor* add2);
std::expected<void, KernelFailure> CheckBiasGeluMulMatBias(const ggml_tensor* add1,
                                                           const ggml_tensor* gelu,
                                                           const ggml_tensor* mm,
                                                           const ggml_tensor* add2);
std::expected<void, KernelFailure> RunBiasGeluMulMatBias(LaunchContext& launch, ggml_tensor* add1,
                                                         ggml_tensor* gelu, ggml_tensor* mm,
                                                         ggml_tensor* add2);

bool Copy3dF16Pairs(const ggml_tensor* cont, const ggml_tensor* cpy);
std::expected<void, KernelFailure> CheckCopy3dF16(const ggml_tensor* cont, const ggml_tensor* cpy);
std::expected<void, KernelFailure> RunCopy3dF16(LaunchContext& launch, ggml_tensor* cont,
                                                ggml_tensor* cpy);

bool MulMatTransposedWPairs(const ggml_tensor* cont, const ggml_tensor* mul);
std::expected<void, KernelFailure> CheckMulMatTransposedW(const ggml_tensor* cont,
                                                          const ggml_tensor* mul);
std::expected<void, KernelFailure> RunMulMatTransposedW(LaunchContext& launch, ggml_tensor* cont,
                                                        ggml_tensor* mul);

bool TransposeAddTransposePairs(const ggml_tensor* t1, const ggml_tensor* add,
                                const ggml_tensor* t2);
std::expected<void, KernelFailure> CheckTransposeAddTranspose(const ggml_tensor* t1,
                                                              const ggml_tensor* add,
                                                              const ggml_tensor* t2);
std::expected<void, KernelFailure> RunTransposeAddTranspose(LaunchContext& launch, ggml_tensor* t1,
                                                            ggml_tensor* add, ggml_tensor* t2);

bool MlpGeluF16Pairs(const ggml_tensor* fc1, const ggml_tensor* add1, const ggml_tensor* gelu,
                     const ggml_tensor* fc2, const ggml_tensor* add2);
std::expected<void, KernelFailure> CheckMlpGeluF16(const ggml_tensor* fc1, const ggml_tensor* add1,
                                                   const ggml_tensor* gelu, const ggml_tensor* fc2,
                                                   const ggml_tensor* add2,
                                                   const ggml_tensor* ln_res = nullptr,
                                                   const ggml_tensor* ln_norm = nullptr,
                                                   const ggml_tensor* ln_mul = nullptr,
                                                   const ggml_tensor* ln_add = nullptr);
std::expected<void, KernelFailure> RunMlpGeluF16(
    LaunchContext& launch, ggml_tensor* fc1, ggml_tensor* add1, ggml_tensor* gelu, ggml_tensor* fc2,
    ggml_tensor* add2, ggml_tensor* ln_res = nullptr, ggml_tensor* ln_norm = nullptr,
    ggml_tensor* ln_mul = nullptr, ggml_tensor* ln_add = nullptr);

bool MulMatF16VecBiasPairs(const ggml_tensor* mm, const ggml_tensor* add);
std::expected<void, KernelFailure> CheckMulMatF16VecBias(const ggml_tensor* mm,
                                                         const ggml_tensor* add);
std::expected<void, KernelFailure> RunMulMatF16VecBias(LaunchContext& launch, ggml_tensor* mm,
                                                       ggml_tensor* add);

bool ClampBf16Pairs(const ggml_tensor* clamp, const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckClampBf16(const ggml_tensor* clamp,
                                                  const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunClampBf16(LaunchContext& launch, ggml_tensor* clamp,
                                                ggml_tensor* bf16);
bool AddBf16Pairs(const ggml_tensor* add, const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckAddBf16(const ggml_tensor* add, const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunAddBf16(LaunchContext& launch, ggml_tensor* add,
                                              ggml_tensor* bf16);
bool MulAddPairs(const ggml_tensor* mul, const ggml_tensor* add);
std::expected<void, KernelFailure> CheckMulAdd(const ggml_tensor* mul, const ggml_tensor* add);
std::expected<void, KernelFailure> RunMulAdd(LaunchContext& launch, ggml_tensor* mul,
                                             ggml_tensor* add);
bool ConcatSwiGluBf16Pairs(const ggml_tensor* glu, const ggml_tensor* cat, const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckConcatSwiGluBf16(const ggml_tensor* glu,
                                                         const ggml_tensor* cat,
                                                         const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunConcatSwiGluBf16(LaunchContext& launch, ggml_tensor* glu,
                                                       ggml_tensor* cat, ggml_tensor* bf16);
bool ConcatVec4Eligible(const ggml_tensor* cat);
std::expected<void, KernelFailure> CheckConcatVec4(const ggml_tensor* cat);
std::expected<void, KernelFailure> RunConcatVec4(LaunchContext& launch, ggml_tensor* cat);
bool LnModShiftPairs(const ggml_tensor* ln, const ggml_tensor* shift_add,
                     const ggml_tensor* bf16 = nullptr);
std::expected<void, KernelFailure> CheckLnModShift(const ggml_tensor* ln,
                                                   const ggml_tensor* shift_add,
                                                   const ggml_tensor* bf16 = nullptr);
std::expected<void, KernelFailure> RunLnModShift(LaunchContext& launch, ggml_tensor* ln,
                                                 ggml_tensor* shift_add,
                                                 ggml_tensor* bf16 = nullptr);
bool MulAddLnModShiftPairs(const ggml_tensor* mul, const ggml_tensor* res_add,
                           const ggml_tensor* ln, const ggml_tensor* shift_add,
                           const ggml_tensor* bf16 = nullptr);
std::expected<void, KernelFailure> CheckMulAddLnModShift(const ggml_tensor* mul,
                                                         const ggml_tensor* res_add,
                                                         const ggml_tensor* ln,
                                                         const ggml_tensor* shift_add,
                                                         const ggml_tensor* bf16 = nullptr);
std::expected<void, KernelFailure> RunMulAddLnModShift(LaunchContext& launch, ggml_tensor* mul,
                                                       ggml_tensor* res_add, ggml_tensor* ln,
                                                       ggml_tensor* shift_add,
                                                       ggml_tensor* bf16 = nullptr);

bool ClampRmsNormPairs(const ggml_tensor* clamp, const ggml_tensor* norm,
                       const ggml_tensor* mul = nullptr);
std::expected<void, KernelFailure> CheckClampRmsNorm(const ggml_tensor* clamp,
                                                     const ggml_tensor* norm,
                                                     const ggml_tensor* mul = nullptr);
std::expected<void, KernelFailure> RunClampRmsNorm(LaunchContext& launch, ggml_tensor* clamp,
                                                   ggml_tensor* norm, ggml_tensor* mul = nullptr);

bool GluClampBf16Pairs(const ggml_tensor* gate_clamp, const ggml_tensor* up_clamp,
                       const ggml_tensor* glu, const ggml_tensor* out_clamp,
                       const ggml_tensor* bf16);
std::expected<void, KernelFailure> CheckGluClampBf16(const ggml_tensor* gate_clamp,
                                                     const ggml_tensor* up_clamp,
                                                     const ggml_tensor* glu,
                                                     const ggml_tensor* out_clamp,
                                                     const ggml_tensor* bf16);
std::expected<void, KernelFailure> RunGluClampBf16(LaunchContext& launch, ggml_tensor* gate_clamp,
                                                   ggml_tensor* up_clamp, ggml_tensor* glu,
                                                   ggml_tensor* out_clamp, ggml_tensor* bf16);

bool RopeNdPairs(std::span<const ggml_tensor* const> ropes, const ggml_tensor* cont = nullptr,
                 const ggml_tensor* lead = nullptr);
std::expected<void, KernelFailure> CheckRopeNd(std::span<const ggml_tensor* const> ropes,
                                               const ggml_tensor* cont = nullptr,
                                               const ggml_tensor* lead = nullptr);
std::expected<void, KernelFailure> RunRopeNd(LaunchContext& launch,
                                             std::span<ggml_tensor* const> ropes,
                                             ggml_tensor* cont = nullptr,
                                             ggml_tensor* lead = nullptr);
bool Rope2dPairs(const ggml_tensor* r1, const ggml_tensor* r2, const ggml_tensor* cont = nullptr);
std::expected<void, KernelFailure> CheckRope2d(const ggml_tensor* r1, const ggml_tensor* r2,
                                               const ggml_tensor* cont = nullptr);
std::expected<void, KernelFailure> RunRope2d(LaunchContext& launch, ggml_tensor* r1,
                                             ggml_tensor* r2, ggml_tensor* cont = nullptr);

// Fused Q/K optional 1D bias + optional F16->F32 convert + single-axis RoPE
// paired with optional V 1D bias add in one launch (llmp.qkv_bias_rope).
struct QkvBiasRopeNodes {
  const ggml_tensor* q_rope = nullptr;
  const ggml_tensor* q_conv = nullptr;
  const ggml_tensor* q_add = nullptr;
  const ggml_tensor* q_in = nullptr;
  const ggml_tensor* q_bias = nullptr;
  const ggml_tensor* k_rope = nullptr;
  const ggml_tensor* k_conv = nullptr;
  const ggml_tensor* k_add = nullptr;
  const ggml_tensor* k_in = nullptr;
  const ggml_tensor* k_bias = nullptr;
  const ggml_tensor* v_add = nullptr;
  const ggml_tensor* v_in = nullptr;
  const ggml_tensor* v_bias = nullptr;
};
std::optional<QkvBiasRopeNodes> ParseQkvBiasRope(std::span<const ggml_tensor* const> nodes);
bool QkvBiasRopePairs(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> CheckQkvBiasRope(std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> RunQkvBiasRope(LaunchContext& launch,
                                                  std::span<ggml_tensor* const> nodes);

// Horizontal sibling BF16/F16 multi-projection fusion (Track 2CH): 2..8
// projections sharing one F32 input packed into one 256-byte-aligned F32 blob.
inline constexpr int kBf16SiblingsMax = 8;

struct Bf16SiblingsLayout {
  std::array<std::int64_t, kBf16SiblingsMax> n{};
  std::int64_t rows = 0;
  int count = 0;

  static constexpr std::uint64_t Align(std::uint64_t bytes) {
    return (bytes + 255U) & ~std::uint64_t{255U};
  }
  std::uint64_t offset(int index) const {
    std::uint64_t off = 0;
    for (int i = 0; i < index; ++i) {
      off += Align(static_cast<std::uint64_t>(n[static_cast<std::size_t>(i)]) *
                   static_cast<std::uint64_t>(rows) * sizeof(float));
    }
    return off;
  }
  std::uint64_t bytes() const { return offset(count); }
};

ggml_tensor* Bf16Siblings(ggml_context* context, std::span<ggml_tensor* const> weights,
                          ggml_tensor* input);
std::expected<void, KernelFailure> CheckBf16Siblings(const ggml_tensor* node);

// Horizontal sibling MXFP8 multi-projection fusion (Track 2DF): 2..5
// projections sharing one F32 input packed into one 256-byte-aligned F32 blob
// (2 * 5 + 1 = 11 <= GGML_MAX_SRC).
inline constexpr int kMxfp8SiblingsMax = 5;

struct Mxfp8SiblingsLayout {
  std::array<std::int64_t, kMxfp8SiblingsMax> n{};
  std::int64_t rows = 0;
  int count = 0;

  static constexpr std::uint64_t Align(std::uint64_t bytes) {
    return (bytes + 255U) & ~std::uint64_t{255U};
  }
  std::uint64_t offset(int index) const {
    std::uint64_t off = 0;
    for (int i = 0; i < index; ++i) {
      off += Align(static_cast<std::uint64_t>(n[static_cast<std::size_t>(i)]) *
                   static_cast<std::uint64_t>(rows) * sizeof(float));
    }
    return off;
  }
  std::uint64_t bytes() const { return offset(count); }
};

ggml_tensor* Mxfp8Siblings(ggml_context* context, std::span<ggml_tensor* const> codes,
                           std::span<ggml_tensor* const> scales, ggml_tensor* input,
                           std::uint32_t atoms_mask);
std::expected<void, KernelFailure> CheckMxfp8Siblings(const ggml_tensor* node);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_LLMP_OPS_H_
