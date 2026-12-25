// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/llmp_ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <span>
#include <utility>

#include "cutlass/version.h"
#include "ggml.h"
#include "kernels/ggml/hc_norm.h"
#include "kernels/ggml/moe_layout.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/nvfp4_cutlass.h"
#include "kernels/ggml/outa.h"
#include "kernels/ggml/qhead.h"
#include "kernels/ggml/rounded_index_score.h"
#include "kernels/ggml/set_rows_group.h"
#include "kernels/ggml/sinkhorn.h"
#include "kernels/ggml/sinkhorn_corridor.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"
#include "kernels/ggml/weighted_reduce.h"

namespace llmp::kernels::ggml {

// The CUTLASS layout's scale swizzle (moe_cutlass.h SfOffset), which the
// checks here, the conversions and the importer's artifacts (modelopt_qwen38.py)
// all write out by hand, is CUTLASS's SM1xx block-scaled layout, written
// against 4.7.1, 4.8.1 and reviewed unchanged in 4.9.0, the source lock's
// `cutlass`: another CUTLASS is reviewed against it before the lock moves.
// (Every profile compiles this, the CPU-only one too, whose receipt lists
// the component.)
static_assert(CUTLASS_MAJOR == 4 && CUTLASS_MINOR == 9 && CUTLASS_PATCH == 0,
              "the CUTLASS expert layout was reviewed against CUTLASS 4.9.0");

namespace {

ggml_tensor* WithInts(ggml_tensor* node, std::initializer_list<std::int64_t> values);
bool Positions(const ggml_tensor* positions, std::int64_t t);

// GGML's layout of a custom node's op_params (ggml-impl.h
// ggml_custom_op_params), which ggml_custom_4d fills.
struct LlmpCustomParams {
  ggml_custom_op_t fun;
  int n_tasks;
  void* userdata;
};

using detail::Aligned;
using detail::AlignedEverywhere;
using detail::AllCurrent;
using detail::AllSane;
using detail::AnyEmpty;
using detail::Bound;
using detail::Disjoint;
using detail::IsF32;
using detail::kInt32Max;
using detail::Packed;
using detail::Rejected;

// A llmpalooza node's function, never called, and its operation's name: the
// userdata points at one of these distinct objects (distinct addresses,
// unlike functions a linker may fold).
void LlmpCustomTag(ggml_tensor* /*dst*/, int /*ith*/, int /*nth*/, void* /*userdata*/) {}
constinit std::array kTagMxfp8MulMatVec = std::to_array("llmp.mxfp8.mul_mat_vec");
constinit std::array kTagNvfp4Rows = std::to_array("llmp.nvfp4.get_rows");
constinit std::array kTagQRows = std::to_array("llmp.qrows.get_rows");
constinit std::array kTagArgmax = std::to_array("llmp.argmax");
constinit std::array kTagSample = std::to_array("llmp.sample");
constinit std::array kTagHcCombine = std::to_array("llmp.hc.combine");
constinit std::array kTagPleMix = std::to_array("llmp.ple.mix");
constinit std::array kTagHcNorm = std::to_array("llmp.hc.norm");
constinit std::array kTagHcMix = std::to_array("llmp.hc.mix");
constinit std::array kTagMoeGlu = std::to_array("llmp.moe.glu");
constinit std::array kTagMoeCombine = std::to_array("llmp.moe.combine");
constinit std::array kTagBf16 = std::to_array("llmp.bf16");
constinit std::array kTagGemmBf16 = std::to_array("llmp.gemm.bf16");
constinit std::array kTagMoeRoute = std::to_array("llmp.moe.route");
constinit std::array kTagMoeQuantize = std::to_array("llmp.moe.quantize");
constinit std::array kTagMoeGemm = std::to_array("llmp.moe.gemm");
constinit std::array kTagMoeGluQuantize = std::to_array("llmp.moe.glu_quantize");
constinit std::array kTagMxfp8MoeQuantize = std::to_array("llmp.mxfp8.moe.quantize");
constinit std::array kTagMxfp8MoeSwizzle = std::to_array("llmp.mxfp8.moe.swizzle");
constinit std::array kTagMxfp8MoeGemm = std::to_array("llmp.mxfp8.moe.gemm");
constinit std::array kTagMxfp8MoeUnsort = std::to_array("llmp.mxfp8.moe.unsort");
constinit std::array kTagMxfp8MoeGluQuantize = std::to_array("llmp.mxfp8.moe.glu_quantize");
constinit std::array kTagMxfp8MoeCombineSorted = std::to_array("llmp.mxfp8.moe.combine_sorted");
constinit std::array kTagMxfp8MoeGemv = std::to_array("llmp.mxfp8.moe.gemv");
constinit std::array kTagMoeCombineSorted = std::to_array("llmp.moe.combine_sorted");
constinit std::array kTagMoeGemv = std::to_array("llmp.moe.gemv");
constinit std::array kTagGdnConv = std::to_array("llmp.gdn.conv");
constinit std::array kTagGdnChunk = std::to_array("llmp.gdn.chunk");
constinit std::array kTagGdnGateProducts = std::to_array("llmp.gdn.gate_products");
constinit std::array kTagGdnNormGate = std::to_array("llmp.gdn.norm_gate");
constinit std::array kTagKdaDecayGate = std::to_array("llmp.kda.decay_gate");
constinit std::array kTagMxfp8Quantize = std::to_array("llmp.mxfp8.quantize");
constinit std::array kTagMxfp8Swizzle = std::to_array("llmp.mxfp8.swizzle");
constinit std::array kTagMxfp8Gemm = std::to_array("llmp.mxfp8.gemm");
constinit std::array kTagMxfp8GemmAdd = std::to_array("llmp.mxfp8.gemm_add");
constinit std::array kTagNvfp4Gemm = std::to_array("llmp.nvfp4.gemm");
constinit std::array kTagHcPrep = std::to_array("llmp.hc.prep");
constinit std::array kTagHcLo = std::to_array("llmp.hc.lo");
constinit std::array kTagHcMixBf16 = std::to_array("llmp.hc.mix_bf16");
constinit std::array kTagGemmBf16HcFold = std::to_array("llmp.gemm.bf16.hc_fold");
constinit std::array kTagGemmBf16Quant = std::to_array("llmp.gemm.bf16_q");
constinit std::array kTagMoeRouter = std::to_array("llmp.moe.router");
constinit std::array kTagGdnHistory = std::to_array("llmp.gdn.history");
constinit std::array kTagQsaPrepStreaming = std::to_array("llmp.qsa.prep.streaming");
constinit std::array kTagQsaPoolStreaming = std::to_array("llmp.qsa.pool.streaming");
constinit std::array kTagQsaPoolStreamingFull = std::to_array("llmp.qsa.pool.streaming.full");
constinit std::array kTagQsaPrep = std::to_array("llmp.qsa.prep");
constinit std::array kTagQsaGateQuantize = std::to_array("llmp.qsa.gate_quantize");
constinit std::array kTagQsaPool = std::to_array("llmp.qsa.pool");
constinit std::array kTagQsaTopK = std::to_array("llmp.qsa.topk");
constinit std::array kTagQsaAttn = std::to_array("llmp.qsa.attn");
constinit std::array kTagMmvqPrepared = std::to_array("llmp.mmvq.prepared");
constinit std::array kTagMmvqMoe = std::to_array("llmp.mmvq.moe");
constinit std::array kTagQuantizeQ8 = std::to_array("llmp.q8_1");
constinit std::array kTagVecQ = std::to_array("llmp.vecq");
constinit std::array kTagSpatialChannelNorm = std::to_array("llmp.image.spatial_channel_norm");
constinit std::array kTagGroupNorm = std::to_array("llmp.image.group_norm");
constinit std::array kTagRelativeWindowAttn = std::to_array("llmp.relative_window_attn");
constinit std::array kTagNormRopeSections = std::to_array("llmp.image.rms_norm_mul_rope_sections");
constinit std::array kTagSwiGluBf16 = std::to_array("llmp.image.swiglu_bf16");
constinit std::array kTagGeGluBf16 = std::to_array("llmp.geglu_bf16");
constinit std::array kTagSwiGluF16 = std::to_array("llmp.swiglu_f16");
constinit std::array kTagGeGluF16 = std::to_array("llmp.geglu_f16");
constinit std::array kTagAttentionMaskPack = std::to_array("llmp.image.attention_mask_pack");
constinit std::array kTagRopeTable = std::to_array("llmp.image.rope_table");
constinit std::array kTagQkAttention = std::to_array("llmp.image.qk_attention");
constinit std::array kTagLayerNormModulateSplit =
    std::to_array("llmp.image.layer_norm_modulate_split");
constinit std::array kTagGatedResidualSplit = std::to_array("llmp.image.gated_residual_split");
constinit std::array kTagDupUpAdd = std::to_array("llmp.image.dup_up_add");
constinit std::array kTagConv1x1 = std::to_array("llmp.image.conv1x1");
constinit std::array kTagConv2dStrided = std::to_array("llmp.image.conv2d.strided");
constinit std::array kTagConv1dDirect = std::to_array("llmp.conv1d.direct");
constinit std::array kTagConvTranspose1d = std::to_array("llmp.conv_transpose_1d");
constinit std::array kTagConv1dGemm = std::to_array("llmp.conv1d.gemm");
constinit std::array kTagConvTranspose1dGemm = std::to_array("llmp.conv_transpose_1d.gemm");
constinit std::array kTagLstm = std::to_array("llmp.lstm");
constinit std::array kTagInstanceNormAffine = std::to_array("llmp.instance_norm_affine");
constinit std::array kTagSnakeAlpha = std::to_array("llmp.snake_alpha");
constinit std::array kTagSnakeBeta = std::to_array("llmp.snake_beta");
constinit std::array kTagWeightNorm = std::to_array("llmp.weight_norm");
constinit std::array kTagDsv4Route = std::to_array("llmp.moe.sigmoid_route");
constinit std::array kTagVideoRope = std::to_array("llmp.rope.video_multi");
constinit std::array kTagDsv4Combine = std::to_array("llmp.moe.ordered_combine");
constinit std::array kTagDsv4WeightedReduce = std::to_array("llmp.moe.weighted_reduce");
constinit std::array kTagDsv4QHead = std::to_array("llmp.mqa.qhead");
constinit std::array kTagDsv4OutA = std::to_array("llmp.mqa.outa_prefill");
constinit std::array kTagDsv4HcNormF16 = std::to_array("llmp.hc.norm_f16");
constinit std::array kTagDsv4F16Copy = std::to_array("llmp.convert.f16_copy");
constinit std::array kTagDsv4HcMix = std::to_array("llmp.hc.sinkhorn_mix");
constinit std::array kTagDsv4HcPre = std::to_array("llmp.hc.weighted_pre");
constinit std::array kTagDsv4Compress = std::to_array("llmp.mqa.compress");
constinit std::array kTagGdnStep = std::to_array("llmp.gdn.step");
constinit std::array kTagSinkhorn = std::to_array("llmp.hc.sinkhorn");
constinit std::array kTagBf16Siblings = std::to_array("llmp.bf16_siblings");
constinit std::array kTagMxfp8Siblings = std::to_array("llmp.mxfp8_siblings");
constinit std::array kTagGdnGates = std::to_array("llmp.gdn.gates");
constinit std::array kTagGdnOwnersConv = std::to_array("llmp.gdn.owners_conv");
constinit std::array kTagQ16_0Decode = std::to_array("llmp.q16_0.decode");
constinit std::array kTagQ16_0Store = std::to_array("llmp.q16_0.store");
constinit std::array kTagGdnOwnersStep = std::to_array("llmp.gdn.owners_step");
constinit std::array kTagGdnOwnersCommitHist = std::to_array("llmp.gdn.owners_commit_hist");
constinit std::array kTagGdnOwnersCommitStep = std::to_array("llmp.gdn.owners_commit_step");
constinit std::array kTagVisibleTopK = std::to_array("llmp.visible_top_k");
constinit std::array kTagSelectedMask = std::to_array("llmp.selected_mask");
constinit std::array kTagSelect = std::to_array("llmp.select");
constinit std::array kTagPrefixOverwrite = std::to_array("llmp.prefix_overwrite");
constinit std::array kTagRelativeBias = std::to_array("llmp.relative_bias");
constinit std::array kTagFwht = std::to_array("llmp.fwht");
constinit std::array kTagSwiGluSoftcap = std::to_array("llmp.glu.softcap");
constinit std::array kTagBlockMix = std::to_array("llmp.block.mix");
constinit std::array kTagWriteSlots = std::to_array("llmp.write.slots");
constinit std::array kTagDualRmsNormConcat = std::to_array("llmp.dual_rms_norm_concat");
constinit std::array kTagTanhGateMix = std::to_array("llmp.tanh_gate_mix");
constinit std::array kTagDualGateProjTanhMix = std::to_array("llmp.dual_gate_proj_tanh_mix");
constinit std::array kTagL2Clip = std::to_array("llmp.l2_clip");
constinit std::array kTagLlama4QueryScale = std::to_array("llmp.log_bucket_query_scale");
constinit std::array kTagDsaKvStoreFp8Ds = std::to_array("llmp.dsa.kv_store_fp8_ds");
constinit std::array kTagDsaIndexerStoreFp8 = std::to_array("llmp.dsa.indexer_store_fp8");
constinit std::array kTagDsaIndexerSelectFp8 = std::to_array("llmp.dsa.indexer_select_fp8");
constinit std::array kTagDsaSparseMqaFp8Ds = std::to_array("llmp.dsa.sparse_mqa_fp8_ds");
constinit std::array kTagGdpRecurrenceF32 = std::to_array("llmp.gdp.recurrence_f32");
constinit std::array kTagRelu2 = std::to_array("llmp.relu2");
constinit std::array kTagClampedRelu2 = std::to_array("llmp.clamped_relu2");
constinit std::array kTagWideReadNorm = std::to_array("llmp.wide.read_norm");
constinit std::array kTagWideWrite = std::to_array("llmp.wide.write");
constinit std::array kTagShortConv = std::to_array("llmp.short_conv");
constinit std::array kTagGatedShortConv = std::to_array("llmp.gated_short_conv");
constinit std::array kTagDynamicConv = std::to_array("llmp.dynamic_conv");
constinit std::array kTagBiasedAttn = std::to_array("llmp.attn.biased");
constinit std::array kTagStatelessAttn = std::to_array("llmp.attn.stateless");
constinit std::array kTagFp4IndexScore = std::to_array("llmp.fp4_index_score");
constinit std::array kTagRoundedIndexScore = std::to_array("llmp.rounded_index_score");
constinit std::array kTagDsv4LidTopK = std::to_array("llmp.mqa.lid_topk");
constinit std::array kTagCausalMask = std::to_array("llmp.causal.mask");
constinit std::array kTagDecisionMask = std::to_array("llmp.decision.mask");
constinit std::array kTagFlashAttnOwners = std::to_array("llmp.flash_attn.owner_roots");
constinit std::array kTagSsmScan = std::to_array("llmp.ssm.scan");
constinit std::array kTagSsmDt = std::to_array("llmp.ssm.dt");
constinit std::array kTagSsmGateNorm = std::to_array("llmp.ssm.gate_norm");
constinit std::array kTagSsmChunk = std::to_array("llmp.ssm.chunk");
constinit std::array kTagSsmOwnersConv = std::to_array("llmp.ssm.owners_conv");
constinit std::array kTagSsmOwnersScan = std::to_array("llmp.ssm.owners_scan");
constinit std::array kTagGdnRect = std::to_array("llmp.gdn.rect");
constinit std::array kTagDsv4SparseMask = std::to_array("llmp.mqa.sparse_mask");
constinit std::array kTagMlaKvPrep = std::to_array("llmp.mla.kv_prep");
constinit std::array kTagIndexerSparseMask = std::to_array("llmp.mla.indexer_sparse_mask");
constinit std::array kTagKdaFusedStep = std::to_array("llmp.kda.fused_step");
constinit std::array kTagKdaOwnersStep = std::to_array("llmp.kda.owners_step");
constinit std::array kTagKdaOwnersCommitStep = std::to_array("llmp.kda.owners_commit_step");
constinit std::array kTagSinkhornCorridor = std::to_array("llmp.hc.sinkhorn_corridor");

// Where a norm's epsilon sits in op_params: after GGML's custom parameters.
constexpr std::size_t kEpsOffset = 32;
static_assert(sizeof(LlmpCustomParams) <= kEpsOffset);
static_assert(kEpsOffset + (8 * sizeof(std::int32_t)) <= GGML_MAX_OP_PARAMS);

bool IsBytes(const ggml_tensor* t) { return t != nullptr && t->type == GGML_TYPE_I8; }

bool Matrix2d(const ggml_tensor* t) { return t->ne[2] == 1 && t->ne[3] == 1; }

// MXFP8 weights: codes I8 [k, n] and scales I8 [k / 32, n], both packed,
// codes 16-byte aligned for the kernels' vector loads.
std::expected<void, KernelFailure> CheckMxfp8Weights(const ggml_tensor* codes,
                                                     const ggml_tensor* scales, bool atoms) {
  if (!IsBytes(codes) || !IsBytes(scales) || !Bound(codes) || !Bound(scales)) {
    return Rejected("MXFP8 weights are bound I8 codes and scales");
  }
  if (AnyEmpty({codes, scales}) || !AllSane({codes, scales}) || !Matrix2d(codes) ||
      !Matrix2d(scales)) {
    return Rejected("MXFP8 weights are non-empty matrices");
  }
  const std::int64_t k = codes->ne[0];
  const std::int64_t n = codes->ne[1];
  if (std::cmp_greater(n, kInt32Max) || std::cmp_greater(k, kInt32Max))
    return Rejected("MXFP8 weights beyond the kernels' 32-bit extents");
  if (k % 32 != 0 ||
      (atoms ? (k % 128 != 0 ||
                std::cmp_not_equal(scales->ne[0],
                                   mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(n),
                                                             static_cast<std::uint64_t>(k))) ||
                scales->ne[1] != 1)
             : (scales->ne[0] != k / 32 || scales->ne[1] != n))) {
    return Rejected("MXFP8 weights: k a multiple of 32, one scale per 32 codes a row");
  }
  if (!Packed(codes) || !Packed(scales) || !Aligned(codes, 16)) {
    return Rejected("MXFP8 weights packed, the codes 16-byte aligned");
  }
  return {};
}

std::expected<void, KernelFailure> CheckCustom(const ggml_tensor* node, LlmpOp op, int arguments) {
  if (node == nullptr || LlmpOpOf(node) != op || !Bound(node)) {
    return Rejected("not a bound node of this operation");
  }
  for (int i = 0; i < arguments; ++i) {
    if (!Bound(node->src[i])) {
      return Rejected("an unbound operand");
    }
  }
  if (arguments < GGML_MAX_SRC && node->src[arguments] != nullptr) {
    return Rejected("more operands than the operation takes");
  }
  return {};
}

ggml_tensor* Custom(ggml_context* context, ggml_type type, std::array<std::int64_t, 4> ne,
                    std::initializer_list<ggml_tensor*> args, char* name) {
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  std::size_t n = 0;
  for (ggml_tensor* a : args) {
    list[n++] = a;
  }
  return ggml_custom_4d(context, type, ne[0], ne[1], ne[2], ne[3], list.data(), static_cast<int>(n),
                        &LlmpCustomTag, 1, name);
}

// Custom's over the present (non-null) arguments only: an operation's
// optional operands left out, their absence in its parameters.
ggml_tensor* CustomPresent(ggml_context* context, ggml_type type, std::array<std::int64_t, 4> ne,
                           std::initializer_list<ggml_tensor*> args, char* name) {
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  std::size_t n = 0;
  for (ggml_tensor* a : args) {
    if (a != nullptr) list[n++] = a;
  }
  return ggml_custom_4d(context, type, ne[0], ne[1], ne[2], ne[3], list.data(), static_cast<int>(n),
                        &LlmpCustomTag, 1, name);
}

}  // namespace

LlmpOp LlmpOpOf(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CUSTOM) {
    return LlmpOp::kNone;
  }
  LlmpCustomParams params{};
  static_assert(sizeof(params) <= sizeof(node->op_params));
  std::memcpy(&params, node->op_params, sizeof(params));
  if (params.fun != &LlmpCustomTag) {
    return LlmpOp::kNone;
  }
  if (params.userdata == kTagMxfp8MulMatVec.data()) {
    return LlmpOp::kMxfp8MulMatVec;
  }
  if (params.userdata == kTagNvfp4Rows.data()) {
    return LlmpOp::kNvfp4Rows;
  }
  if (params.userdata == kTagQRows.data()) {
    return LlmpOp::kQRows;
  }
  if (params.userdata == kTagArgmax.data()) {
    return LlmpOp::kArgmax;
  }
  if (params.userdata == kTagSample.data()) {
    return LlmpOp::kSample;
  }
  const auto fused = std::to_array<std::pair<const char*, LlmpOp>>({
      {kTagQsaPrepStreaming.data(), LlmpOp::kQsaPrep},
      {kTagQsaPoolStreaming.data(), LlmpOp::kQsaPool},
      {kTagQsaPoolStreamingFull.data(), LlmpOp::kQsaPool},
      {kTagDupUpAdd.data(), LlmpOp::kDupUpAdd},
      {kTagRelativeWindowAttn.data(), LlmpOp::kRelativeWindowAttn},
      {kTagConv1x1.data(), LlmpOp::kConv1x1},
      {kTagConv2dStrided.data(), LlmpOp::kConv2dStrided},
      {kTagConv1dDirect.data(), LlmpOp::kConv1dDirect},
      {kTagConvTranspose1d.data(), LlmpOp::kConvTranspose1d},
      {kTagConv1dGemm.data(), LlmpOp::kConv1dGemm},
      {kTagConvTranspose1dGemm.data(), LlmpOp::kConvTranspose1dGemm},
      {kTagLstm.data(), LlmpOp::kLstm},
      {kTagInstanceNormAffine.data(), LlmpOp::kInstanceNormAffine},
      {kTagSnakeAlpha.data(), LlmpOp::kSnakeAlpha},
      {kTagSnakeBeta.data(), LlmpOp::kSnakeBeta},
      {kTagWeightNorm.data(), LlmpOp::kWeightNorm},
      {kTagLayerNormModulateSplit.data(), LlmpOp::kLayerNormModulateSplit},
      {kTagGatedResidualSplit.data(), LlmpOp::kGatedResidualSplit},
      {kTagAttentionMaskPack.data(), LlmpOp::kAttentionMaskPack},
      {kTagRopeTable.data(), LlmpOp::kRopeTable},
      {kTagQkAttention.data(), LlmpOp::kQkAttention},
      {kTagSpatialChannelNorm.data(), LlmpOp::kSpatialChannelNorm},
      {kTagGroupNorm.data(), LlmpOp::kGroupNorm},
      {kTagNormRopeSections.data(), LlmpOp::kNormRopeSections},
      {kTagSwiGluBf16.data(), LlmpOp::kSwiGluBf16},
      {kTagGeGluBf16.data(), LlmpOp::kGeGluBf16},
      {kTagSwiGluF16.data(), LlmpOp::kSwiGluF16},
      {kTagGeGluF16.data(), LlmpOp::kGeGluF16},
      {kTagDsv4F16Copy.data(), LlmpOp::kDsv4F16Copy},
      {kTagDsv4HcNormF16.data(), LlmpOp::kDsv4HcNormF16},
      {kTagDsv4WeightedReduce.data(), LlmpOp::kDsv4WeightedReduce},
      {kTagDsv4QHead.data(), LlmpOp::kDsv4QHead},
      {kTagDsv4OutA.data(), LlmpOp::kDsv4OutA},
      {kTagGdnStep.data(), LlmpOp::kGdnStep},
      {kTagKdaFusedStep.data(), LlmpOp::kKdaFusedStep},
      {kTagSsmScan.data(), LlmpOp::kSsmScan},
      {kTagSsmDt.data(), LlmpOp::kSsmDt},
      {kTagSsmGateNorm.data(), LlmpOp::kSsmGateNorm},
      {kTagSsmChunk.data(), LlmpOp::kSsmChunk},
      {kTagSsmOwnersConv.data(), LlmpOp::kSsmOwnersConv},
      {kTagSsmOwnersScan.data(), LlmpOp::kSsmOwnersScan},
      {kTagGdnRect.data(), LlmpOp::kGatedDeltaNetRect},
      {kTagGdnGates.data(), LlmpOp::kGdnGates},
      {kTagGdnOwnersConv.data(), LlmpOp::kGdnOwnersConv},
      {kTagGdnOwnersStep.data(), LlmpOp::kGdnOwnersStep},
      {kTagKdaOwnersStep.data(), LlmpOp::kKdaOwnersStep},
      {kTagGdnOwnersCommitHist.data(), LlmpOp::kGdnOwnersCommitHist},
      {kTagGdnOwnersCommitStep.data(), LlmpOp::kGdnOwnersCommitStep},
      {kTagKdaOwnersCommitStep.data(), LlmpOp::kKdaOwnersCommitStep},
      {kTagQ16_0Decode.data(), LlmpOp::kQ16_0Decode},
      {kTagQ16_0Store.data(), LlmpOp::kQ16_0Store},
      {kTagMlaKvPrep.data(), LlmpOp::kMlaKvPrep},
      {kTagIndexerSparseMask.data(), LlmpOp::kIndexerSparseMask},
      {kTagSinkhornCorridor.data(), LlmpOp::kSinkhornCorridor},
      {kTagGdnChunk.data(), LlmpOp::kGdnChunk},
      {kTagGdnGateProducts.data(), LlmpOp::kGdnGateProducts},
      {kTagSinkhorn.data(), LlmpOp::kSinkhorn},
      {kTagVisibleTopK.data(), LlmpOp::kVisibleTopK},
      {kTagSelectedMask.data(), LlmpOp::kSelectedMask},
      {kTagPrefixOverwrite.data(), LlmpOp::kPrefixOverwrite},
      {kTagRelativeBias.data(), LlmpOp::kRelativeBias},
      {kTagFwht.data(), LlmpOp::kFwht},
      {kTagSwiGluSoftcap.data(), LlmpOp::kSwiGluSoftcap},
      {kTagBlockMix.data(), LlmpOp::kBlockMix},
      {kTagWriteSlots.data(), LlmpOp::kWriteSlots},
      {kTagDualRmsNormConcat.data(), LlmpOp::kDualRmsNormConcat},
      {kTagTanhGateMix.data(), LlmpOp::kTanhGateMix},
      {kTagDualGateProjTanhMix.data(), LlmpOp::kDualGateProjTanhMix},
      {kTagL2Clip.data(), LlmpOp::kL2Clip},
      {kTagLlama4QueryScale.data(), LlmpOp::kLlama4QueryScale},
      {kTagDsaKvStoreFp8Ds.data(), LlmpOp::kDsaKvStoreFp8Ds},
      {kTagDsaIndexerStoreFp8.data(), LlmpOp::kDsaIndexerStoreFp8},
      {kTagDsaIndexerSelectFp8.data(), LlmpOp::kDsaIndexerSelectFp8},
      {kTagDsaSparseMqaFp8Ds.data(), LlmpOp::kDsaSparseMqaFp8Ds},
      {kTagGdpRecurrenceF32.data(), LlmpOp::kGdpRecurrenceF32},
      {kTagRelu2.data(), LlmpOp::kRelu2},
      {kTagClampedRelu2.data(), LlmpOp::kClampedRelu2},
      {kTagWideReadNorm.data(), LlmpOp::kWideReadNorm},
      {kTagWideWrite.data(), LlmpOp::kWideWrite},
      {kTagShortConv.data(), LlmpOp::kShortConv},
      {kTagGatedShortConv.data(), LlmpOp::kGatedShortConv},
      {kTagDynamicConv.data(), LlmpOp::kDynamicConv},
      {kTagBiasedAttn.data(), LlmpOp::kBiasedAttn},
      {kTagStatelessAttn.data(), LlmpOp::kStatelessAttn},
      {kTagSelect.data(), LlmpOp::kSelect},
      {kTagBf16Siblings.data(), LlmpOp::kBf16Siblings},
      {kTagMxfp8Siblings.data(), LlmpOp::kMxfp8Siblings},
      {kTagFp4IndexScore.data(), LlmpOp::kFp4IndexScore},
      {kTagRoundedIndexScore.data(), LlmpOp::kRoundedIndexScore},
      {kTagDsv4LidTopK.data(), LlmpOp::kDsv4LidTopK},
      {kTagDsv4SparseMask.data(), LlmpOp::kDsv4SparseMask},
      {kTagCausalMask.data(), LlmpOp::kCausalMask},
      {kTagDecisionMask.data(), LlmpOp::kDecisionMask},
      {kTagFlashAttnOwners.data(), LlmpOp::kFlashAttnOwners},
      {kTagQsaPool.data(), LlmpOp::kQsaPool},
      {kTagQsaTopK.data(), LlmpOp::kQsaTopK},
      {kTagQsaAttn.data(), LlmpOp::kQsaAttn},
      {kTagQsaPrep.data(), LlmpOp::kQsaPrep},
      {kTagQsaGateQuantize.data(), LlmpOp::kQsaGateQuantize},
      {kTagGdnHistory.data(), LlmpOp::kGdnHistory},
      {kTagMoeRouter.data(), LlmpOp::kMoeRouter},
      {kTagHcPrep.data(), LlmpOp::kHcPrep},
      {kTagHcLo.data(), LlmpOp::kHcLo},
      {kTagHcMixBf16.data(), LlmpOp::kHcMixBf16},
      {kTagGemmBf16HcFold.data(), LlmpOp::kGemmBf16HcFold},
      {kTagGemmBf16Quant.data(), LlmpOp::kGemmBf16Quant},
      {kTagMxfp8Quantize.data(), LlmpOp::kMxfp8Quantize},
      {kTagMxfp8Swizzle.data(), LlmpOp::kMxfp8Swizzle},
      {kTagMxfp8Gemm.data(), LlmpOp::kMxfp8Gemm},
      {kTagMxfp8GemmAdd.data(), LlmpOp::kMxfp8GemmAdd},
      {kTagNvfp4Gemm.data(), LlmpOp::kNvfp4Gemm},
      {kTagDsv4Compress.data(), LlmpOp::kDsv4Compress},
      {kTagQuantizeQ8.data(), LlmpOp::kQuantizeQ8},
      {kTagMmvqPrepared.data(), LlmpOp::kMmvqPrepared},
      {kTagMmvqMoe.data(), LlmpOp::kMmvqMoe},
      {kTagVecQ.data(), LlmpOp::kVecQ},
      {kTagDsv4Route.data(), LlmpOp::kDsv4Route},
      {kTagVideoRope.data(), LlmpOp::kVideoRope},
      {kTagDsv4Combine.data(), LlmpOp::kDsv4Combine},
      {kTagDsv4HcMix.data(), LlmpOp::kDsv4HcMix},
      {kTagDsv4HcPre.data(), LlmpOp::kDsv4HcPre},
      {kTagGdnConv.data(), LlmpOp::kGdnConv},
      {kTagGdnNormGate.data(), LlmpOp::kGdnNormGate},
      {kTagKdaDecayGate.data(), LlmpOp::kKdaDecayGate},
      {kTagHcCombine.data(), LlmpOp::kHcCombine},
      {kTagPleMix.data(), LlmpOp::kPleMix},
      {kTagHcNorm.data(), LlmpOp::kHcNorm},
      {kTagHcMix.data(), LlmpOp::kHcMix},
      {kTagMoeGlu.data(), LlmpOp::kMoeGlu},
      {kTagMoeCombine.data(), LlmpOp::kMoeCombine},
      {kTagBf16.data(), LlmpOp::kBf16},
      {kTagGemmBf16.data(), LlmpOp::kGemmBf16},
      {kTagMoeRoute.data(), LlmpOp::kMoeRoute},
      {kTagMoeQuantize.data(), LlmpOp::kMoeQuantize},
      {kTagMoeGemm.data(), LlmpOp::kMoeGemm},
      {kTagMoeGluQuantize.data(), LlmpOp::kMoeGluQuantize},
      {kTagMxfp8MoeQuantize.data(), LlmpOp::kMxfp8MoeQuantize},
      {kTagMxfp8MoeSwizzle.data(), LlmpOp::kMxfp8MoeSwizzle},
      {kTagMxfp8MoeGemm.data(), LlmpOp::kMxfp8MoeGemm},
      {kTagMxfp8MoeUnsort.data(), LlmpOp::kMxfp8MoeUnsort},
      {kTagMxfp8MoeGluQuantize.data(), LlmpOp::kMxfp8MoeGluQuantize},
      {kTagMxfp8MoeCombineSorted.data(), LlmpOp::kMxfp8MoeCombineSorted},
      {kTagMxfp8MoeGemv.data(), LlmpOp::kMxfp8MoeGemv},
      {kTagMoeCombineSorted.data(), LlmpOp::kMoeCombineSorted},
      {kTagMoeGemv.data(), LlmpOp::kMoeGemv},
  });
  for (const auto& [tag, op] : fused) {
    if (params.userdata == tag) {
      return op;
    }
  }
  return LlmpOp::kNone;
}

float LlmpOpEps(const ggml_tensor* node) {
  float eps = 0.0f;
  std::memcpy(&eps, reinterpret_cast<const char*>(node->op_params) + kEpsOffset, sizeof(eps));
  return eps;
}

float LlmpOpFloat(const ggml_tensor* node, int index) {
  float value = 0.0f;
  if (index < 0 || index >= 8) {
    return 0.0f;
  }
  std::memcpy(&value,
              reinterpret_cast<const char*>(node->op_params) + kEpsOffset +
                  (static_cast<std::size_t>(index) * sizeof(value)),
              sizeof(value));
  return value;
}

std::int32_t LlmpOpInt(const ggml_tensor* node, int index) {
  std::int32_t value = 0;
  if (node == nullptr || index < 0 || index >= 8) {
    return 0;
  }
  std::memcpy(&value,
              reinterpret_cast<const char*>(node->op_params) + kEpsOffset +
                  (static_cast<std::size_t>(index) * sizeof(value)),
              sizeof(value));
  return value;
}

ggml_tensor* Argmax(ggml_context* context, ggml_tensor* x, bool probability, ArgmaxFlavor flavor) {
  ggml_tensor* node = Custom(context, GGML_TYPE_I32, {(probability ? 2 : 1) * x->ne[1], 1, 1, 1},
                             {x}, kTagArgmax.data());
  // LlmpOpInt(node, 0): whether the probabilities follow.
  const std::int32_t flag = probability ? 1 : 0;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &flag, sizeof(flag));
  const auto mode = static_cast<std::int32_t>(flavor);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(mode), &mode,
              sizeof(mode));
  return node;
}

std::expected<void, KernelFailure> CheckArgmax(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kArgmax, 1); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const auto probability = LlmpOpInt(node, 0);
  const auto flavor = LlmpOpInt(node, 1);
  if ((probability != 0 && probability != 1) ||
      (flavor != static_cast<std::int32_t>(ArgmaxFlavor::kNative) &&
       flavor != static_cast<std::int32_t>(ArgmaxFlavor::kHostGreedy))) {
    return Rejected("known argmax flavor and probability flag");
  }
  const std::int64_t per_row = LlmpOpInt(node, 0) == 1 ? 2 : 1;
  if (!IsF32(x) || node->type != GGML_TYPE_I32 || AnyEmpty({x, node}) || !AllSane({x, node}) ||
      !Matrix2d(x) || node->ne[0] != per_row * x->ne[1] || ggml_nrows(node) != 1) {
    return Rejected("F32 rows into one I32 index a row (and its probability)");
  }
  // The rows may be a strided view (each row packed, rows a whole number of
  // floats apart and not overlapping): the head's first `vocabulary` logits
  // of padded rows, read in place.
  if (x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 ||
      x->nb[1] < static_cast<std::size_t>(x->ne[0]) * sizeof(float) || !Packed(node) ||
      !Aligned(x, 4) || !Aligned(node, 4) ||
      // A block a row (grid x takes 2^31 - 1); the row offset is 64-bit and
      // the probability's (rows + row) unsigned.
      std::cmp_greater(x->ne[0], kInt32Max) || std::cmp_greater(x->ne[1], kInt32Max)) {
    return Rejected("packed rows of floats, packed output, within the kernel's grid");
  }
  if (!AllCurrent({node, x}) || !Disjoint(node, x, false)) {
    return Rejected("a stale view, or an output overlapping its operand");
  }
  return {};
}

ggml_tensor* SampleRows(ggml_context* context, ggml_tensor* logits, ggml_tensor* rows) {
  return Custom(context, GGML_TYPE_I32, {kSampleRecordWords, logits->ne[1], 1, 1}, {logits, rows},
                kTagSample.data());
}

std::expected<void, KernelFailure> CheckSampleRows(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSample, 2); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* rows = node->src[1];
  if (!IsF32(x) || rows->type != GGML_TYPE_I32 || node->type != GGML_TYPE_I32 ||
      AnyEmpty({x, rows, node}) || !AllSane({x, rows, node}) || !Matrix2d(x) || !Matrix2d(rows) ||
      !Matrix2d(node) || rows->ne[0] != kSampleRowWords || rows->ne[1] != x->ne[1] ||
      node->ne[0] != kSampleRecordWords || node->ne[1] != x->ne[1]) {
    return Rejected("F32 rows and I32 [12, rows] parameters into an I32 [50, rows] record");
  }
  // As the argmax's: the rows may be a strided view of a padded head's.
  if (x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 ||
      x->nb[1] < static_cast<std::size_t>(x->ne[0]) * sizeof(float) || !Packed(node) ||
      !Packed(rows) || !Aligned(x, 4) || !Aligned(rows, 4) || !Aligned(node, 4) ||
      // The kernel's 32-bit indices: at most 2^30 logits a row.
      std::cmp_greater(x->ne[0], std::int64_t{1} << 30) || std::cmp_greater(x->ne[1], kInt32Max)) {
    return Rejected("packed rows of floats (at most 2^30), packed parameters and record");
  }
  if (!AllCurrent({node, x, rows}) || !Disjoint(node, x, false) || !Disjoint(node, rows, false)) {
    return Rejected("a stale view, or an output overlapping its operands");
  }
  return {};
}

ggml_tensor* Mxfp8MulMatVec(ggml_context* context, ggml_tensor* codes, ggml_tensor* scales,
                            ggml_tensor* x, bool scale_atoms) {
  return WithInts(Custom(context, GGML_TYPE_F32, {codes->ne[1], x->ne[1], 1, 1}, {codes, scales, x},
                         kTagMxfp8MulMatVec.data()),
                  {scale_atoms ? 1 : 0});
}

ggml_tensor* Nvfp4Rows(ggml_context* context, ggml_tensor* table, ggml_tensor* ids,
                       ggml_tensor* scale, std::int64_t values) {
  return Custom(context, GGML_TYPE_F32, {values, ids->ne[0], 1, 1}, {table, ids, scale},
                kTagNvfp4Rows.data());
}

namespace {

// Whether llmp.qrows.get_rows takes a table of `type`.
bool QRowsType(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_IQ4_NL:
      return true;
    default:
      return false;
  }
}

}  // namespace

ggml_tensor* QRows(ggml_context* context, ggml_tensor* table, ggml_tensor* ids) {
  return Custom(context, GGML_TYPE_F32, {table->ne[0], ids->ne[0], 1, 1}, {table, ids},
                kTagQRows.data());
}

ggml_tensor* HcCombine(ggml_context* context, ggml_tensor* res, ggml_tensor* out,
                       ggml_tensor* inject) {
  return Custom(context, GGML_TYPE_F32, {res->ne[0], res->ne[1], res->ne[2], 1}, {res, out, inject},
                kTagHcCombine.data());
}

namespace {

ggml_tensor* WithEps(ggml_tensor* node, float eps) {
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &eps, sizeof(eps));
  return node;
}

// Integer parameters 0.. (at most 8), each within int32 (the builders'
// callers pass the model's extents; a value that does not fit is stored as
// -1, which every check refuses).
ggml_tensor* WithInts(ggml_tensor* node, std::initializer_list<std::int64_t> values) {
  std::size_t at = kEpsOffset;
  for (const std::int64_t v : values) {
    const std::int32_t stored =
        v >= 0 && std::cmp_less_equal(v, kInt32Max) ? static_cast<std::int32_t>(v) : -1;
    std::memcpy(reinterpret_cast<char*>(node->op_params) + at, &stored, sizeof(stored));
    at += sizeof(stored);
  }
  return node;
}

}  // namespace

bool HcNormExtents(std::uint64_t width, std::uint64_t streams, std::uint64_t rows) {
  constexpr auto limit = static_cast<std::uint64_t>(INT64_MAX) / sizeof(float);
  return width > 0 && streams > 0 && rows > 0 && width <= limit / streams &&
         width * streams <= limit / rows;
}

ggml_tensor* HcNorm(ggml_context* context, ggml_tensor* x, ggml_tensor* weight, float eps,
                    ggml_type type) {
  if (!x || !weight ||
      !HcNormExtents(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                     static_cast<std::uint64_t>(x->ne[2])))
    return nullptr;
  return WithEps(
      Custom(context, type, {x->ne[0] * x->ne[1], x->ne[2], 1, 1}, {x, weight}, kTagHcNorm.data()),
      eps);
}

ggml_tensor* HcMix(ggml_context* context, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* gate,
                   float eps) {
  if (!x || !weight || !gate ||
      !HcNormExtents(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                     static_cast<std::uint64_t>(x->ne[2])))
    return nullptr;
  return WithEps(Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[2], 1, 1}, {x, weight, gate},
                        kTagHcMix.data()),
                 eps);
}

ggml_tensor* MoeGlu(ggml_context* context, ggml_tensor* gate, ggml_tensor* up, ggml_tensor* ids,
                    ggml_tensor* gate_scale, ggml_tensor* up_scale, bool relu2, ggml_type type) {
  return WithInts(Custom(context, type, {gate->ne[0], gate->ne[1], gate->ne[2], 1},
                         {gate, up, ids, gate_scale, up_scale}, kTagMoeGlu.data()),
                  {relu2 ? 1 : 0});
}

ggml_tensor* MoeCombine(ggml_context* context, ggml_tensor* down, ggml_tensor* ids,
                        ggml_tensor* down_scale, ggml_tensor* weights, ggml_tensor* shared,
                        ggml_tensor* shared_gate) {
  if (weights == nullptr || shared == nullptr || shared_gate == nullptr) {
    // Unweighted (LlmpOpInt 1), ungated (2) or shared-less (3): those slots
    // left out too.
    return WithInts(
        CustomPresent(context, GGML_TYPE_F32, {down->ne[0], down->ne[2], 1, 1},
                      {down, ids, down_scale, weights, shared, shared_gate}, kTagMoeCombine.data()),
        {down_scale == nullptr ? 1 : 0, weights == nullptr ? 1 : 0, shared_gate == nullptr ? 1 : 0,
         shared == nullptr ? 1 : 0});
  }
  if (down_scale == nullptr) {
    // Unscaled (LlmpOpInt(node, 0) == 1): the scale's slot left out.
    return WithInts(Custom(context, GGML_TYPE_F32, {down->ne[0], down->ne[2], 1, 1},
                           {down, ids, weights, shared, shared_gate}, kTagMoeCombine.data()),
                    {1});
  }
  return Custom(context, GGML_TYPE_F32, {down->ne[0], down->ne[2], 1, 1},
                {down, ids, down_scale, weights, shared, shared_gate}, kTagMoeCombine.data());
}

ggml_tensor* ToBf16(ggml_context* context, ggml_tensor* x) {
  return Custom(context, GGML_TYPE_BF16, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}, {x},
                kTagBf16.data());
}

ggml_tensor* GemmBf16(ggml_context* context, ggml_tensor* weights, ggml_tensor* x, ggml_type type) {
  return Custom(context, type, {weights->ne[1], x->ne[1], 1, 1}, {weights, x}, kTagGemmBf16.data());
}

ggml_tensor* GemmBf16Quant(ggml_context* context, ggml_tensor* weights, ggml_tensor* x,
                           ggml_type type) {
  return Custom(context, type, {weights->ne[1], x->ne[1], 1, 1}, {weights, x},
                kTagGemmBf16Quant.data());
}

bool IsGgmlHalfDequantType(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q1_0:
    case GGML_TYPE_Q2_0:
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ1_S:
    case GGML_TYPE_IQ1_M:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_MXFP4:
      return true;
    default:
      return false;
  }
}

std::optional<HcAffineWeightMeta> TryReadHcAffineWeightMeta(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CUSTOM) return std::nullopt;
  HcAffineWeightMeta meta{};
  std::memcpy(&meta, node->op_params, sizeof(meta));
  if (meta.tag != kHcAffineWeightTag) return std::nullopt;
  if (meta.k == 0 || meta.n == 0 || (meta.k % 16U) != 0 || meta.group < 16U ||
      (meta.group % 16U) != 0 || (meta.k % meta.group) != 0) {
    return std::nullopt;
  }
  const bool bits_ok = meta.bits == 2U || meta.bits == 3U || meta.bits == 4U || meta.bits == 5U ||
                       meta.bits == 6U || meta.bits == 8U;
  const bool scale_ok = meta.scale_elem >= 1U && meta.scale_elem <= 3U;
  if (!bits_ok || !scale_ok || meta.codes_src >= GGML_MAX_SRC || meta.scales_src >= GGML_MAX_SRC ||
      meta.x_src >= GGML_MAX_SRC || (meta.has_bias != 0 && meta.bias_src >= GGML_MAX_SRC)) {
    return std::nullopt;
  }
  return meta;
}

void WriteHcAffineWeightMeta(ggml_tensor* node, const HcAffineWeightMeta& meta) {
  std::memset(node->op_params, 0, sizeof(node->op_params));
  std::memcpy(node->op_params, &meta, sizeof(meta));
}

void ClearHcAffineWeightMeta(ggml_tensor* node) {
  std::memset(node->op_params, 0, sizeof(node->op_params));
}

ggml_tensor* GemvBf16(ggml_context* context, ggml_tensor* weights, ggml_tensor* x, ggml_type type) {
  return WithInts(GemmBf16(context, weights, x, type), {1});
}

bool IsGemvBf16(const ggml_tensor* node) {
  return LlmpOpOf(node) == LlmpOp::kGemmBf16 &&
         (LlmpOpInt(node, 0) == 1 || LlmpOpInt(node, 0) == 2);
}

void SetGemvBf16Wide(ggml_tensor* node) { WithInts(node, {2}); }

void SetGemmBf16Pinned(ggml_tensor* node) { WithInts(node, {3}); }

bool GemmBf16Pinned(const ggml_tensor* node) {
  return LlmpOpOf(node) == LlmpOp::kGemmBf16 && LlmpOpInt(node, 0) == 3;
}

bool GemvBf16Wide(const ggml_tensor* node) {
  return LlmpOpOf(node) == LlmpOp::kGemmBf16 && LlmpOpInt(node, 0) == 2;
}

bool GemvBf16VectorExtents(std::uint64_t k, std::uint64_t columns) {
  return k > 0 && k % 8 == 0 && k <= static_cast<std::uint64_t>(kGemvBf16MaxK) && columns > 0 &&
         columns <= static_cast<std::uint64_t>(kGemvBf16Columns);
}

bool UsesGemvBf16Vector(const ggml_tensor* node) {
  if (!IsGemvBf16(node) || node->src[0] == nullptr || node->src[1] == nullptr) return false;
  const auto columns = node->src[1]->ne[1];
  return (columns <= kGemvBf16FastColumns || GemvBf16Wide(node)) &&
         GemvBf16VectorExtents(static_cast<std::uint64_t>(node->src[0]->ne[0]),
                               static_cast<std::uint64_t>(columns));
}

ggml_tensor* GdnConv(ggml_context* context, ggml_tensor* x, ggml_tensor* history,
                     ggml_tensor* weight, std::int64_t qk_channels, std::int64_t head, float eps,
                     float scale) {
  ggml_tensor* node = WithInts(Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], 1, 1},
                                      {x, history, weight}, kTagGdnConv.data()),
                               {qk_channels, head});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 8, &eps, sizeof(eps));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 12, &scale, sizeof(scale));
  return node;
}

ggml_tensor* GdnChunk(ggml_context* context, ggml_tensor* x, ggml_tensor* history,
                      ggml_tensor* weight, ggml_tensor* g, ggml_tensor* beta, ggml_tensor* state,
                      std::int64_t k_heads, bool grouped, float eps, float l2_scale,
                      const GdnChunkGate& gate) {
  const std::int64_t v_heads = g->ne[1];
  const std::int64_t t = x->ne[1];
  const bool out_bf16 = gate.z != nullptr && gate.fn != 0 && gate.out_bf16;
  const std::array<std::int64_t, 4> ne{
      ((out_bf16 ? 64 : 128) * v_heads * t) + (std::int64_t{128} * 128 * v_heads), 1, 1, 1};
  ggml_tensor* node =
      gate.z != nullptr
          ? Custom(context, GGML_TYPE_F32, ne, {x, history, weight, g, beta, state, gate.z, gate.w},
                   kTagGdnChunk.data())
          : Custom(context, GGML_TYPE_F32, ne, {x, history, weight, g, beta, state},
                   kTagGdnChunk.data());
  node = WithInts(node, {k_heads, grouped ? 1 : 0});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 8, &eps, sizeof(eps));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 12, &l2_scale,
              sizeof(l2_scale));
  const std::int32_t fn = gate.z != nullptr ? gate.fn : 0;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 16, &fn, sizeof(fn));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 20, &gate.eps,
              sizeof(gate.eps));
  const std::int32_t bf16_flag = out_bf16 ? 1 : 0;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 24, &bf16_flag,
              sizeof(bf16_flag));
  return node;
}

ggml_tensor* GdnGateProducts(ggml_context* context, ggml_tensor* x, ggml_tensor* alpha_w,
                             ggml_tensor* beta_w, ggml_tensor* dt_bias, ggml_tensor* ssm_a) {
  return Custom(context, GGML_TYPE_F32, {alpha_w->ne[1], x->ne[1], 2, 1},
                {x, alpha_w, beta_w, dt_bias, ssm_a}, kTagGdnGateProducts.data());
}

std::expected<void, KernelFailure> CheckGdnGateProducts(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGdnGateProducts, 5); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* wa = node->src[1];
  const ggml_tensor* wb = node->src[2];
  const ggml_tensor* dt = node->src[3];
  const ggml_tensor* a = node->src[4];
  if (!AllSane({node, x, wa, wb, dt, a}) || AnyEmpty({node, x, wa, wb, dt, a})) {
    return Rejected("measurable operands and output");
  }
  const std::int64_t k = x->ne[0];
  const std::int64_t t = x->ne[1];
  const std::int64_t heads = wa->ne[1];
  const auto shaped = [](const ggml_tensor* t, std::int64_t a, std::int64_t b, std::int64_t c) {
    return t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1;
  };
  const bool valid_w = wa->type == GGML_TYPE_BF16 || wa->type == GGML_TYPE_F16 ||
                       (wa->type == GGML_TYPE_F32 && t <= 16);
  if (!IsF32(x) || !valid_w || wb->type != wa->type || (!IsF32(dt) && dt->type != GGML_TYPE_BF16) ||
      !IsF32(a) || !IsF32(node) || k % 128 != 0 || heads <= 0 || heads % 4 != 0 || heads > 64 ||
      std::cmp_greater(k, kInt32Max) || std::cmp_greater(t, kInt32Max / 2) || x->ne[2] != 1 ||
      x->ne[3] != 1 || !shaped(wa, k, heads, 1) || !shaped(wb, k, heads, 1) ||
      ggml_nelements(dt) != heads || ggml_nelements(a) != heads || !shaped(node, heads, t, 2)) {
    return Rejected(
        "llmp.gdn.gate_products takes F32 rows [k, t] (k a multiple of 128), BF16, F16, or "
        "decode (t <= 16) F32 alpha and beta weights [k, heads] (heads a multiple of 4, at most "
        "64), dt_bias and a [heads]");
  }
  if (x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || !Aligned(x, 16) ||
      !ggml_is_contiguous(wa) || !ggml_is_contiguous(wb) || !Aligned(wa, 16) || !Aligned(wb, 16) ||
      !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || !ggml_is_contiguous(node) ||
      !Aligned(dt, ggml_type_size(dt->type)) || !Aligned(a, sizeof(float)) ||
      !Aligned(node, sizeof(float))) {
    return Rejected("llmp.gdn.gate_products needs 16-byte rows and packed weights and gates");
  }
  return {};
}

GdnChunkShape GdnChunkShapeOf(const ggml_tensor* node) {
  return GdnChunkShape{.k_heads = LlmpOpInt(node, 0),
                       .v_heads = node->src[3] != nullptr ? node->src[3]->ne[1] : 0,
                       .grouped = LlmpOpInt(node, 1) == 1,
                       .eps = LlmpOpFloat(node, 2),
                       .l2_scale = LlmpOpFloat(node, 3),
                       .gate = LlmpOpInt(node, 4),
                       .norm_eps = LlmpOpFloat(node, 5),
                       .out_bf16 = LlmpOpInt(node, 6) == 1};
}

ggml_tensor* GdnNormGate(ggml_context* context, ggml_tensor* o, ggml_tensor* weight, ggml_tensor* z,
                         float eps, ggml_type type, std::int32_t gate) {
  const std::int64_t k = o->ne[0] * o->ne[1];
  const std::int64_t t = o->ne[2];
  const std::array<std::int64_t, 4> ne =
      type == GGML_TYPE_I8
          ? std::array<std::int64_t, 4>{static_cast<std::int64_t>(
                                            mxfp8::RowsLayout{.k = static_cast<std::uint64_t>(k),
                                                              .rows = static_cast<std::uint64_t>(t)}
                                                .bytes()),
                                        1, 1, 1}
          : std::array<std::int64_t, 4>{k, t, 1, 1};
  auto* node = WithEps(Custom(context, type, ne, {o, weight, z}, kTagGdnNormGate.data()), eps);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(float), &gate,
              sizeof(gate));
  return node;
}

namespace {
bool GdnHistoryOperands(const ggml_tensor* x, std::uint64_t taps, const ggml_tensor* history) {
  if (!x || (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16 && x->type != GGML_TYPE_F16) ||
      x->ne[0] <= 0 || x->ne[1] <= 0 || x->ne[2] != 1 || x->ne[3] != 1 ||
      !GdnHistoryShapeFits(static_cast<std::uint64_t>(x->ne[0]),
                           static_cast<std::uint64_t>(x->ne[1]), taps, ggml_type_size(x->type),
                           history != nullptr))
    return false;
  if (!history) return true;
  const auto elements = taps * static_cast<std::uint64_t>(x->ne[0]);
  std::uint64_t count = 1;
  for (const auto dim : history->ne) {
    if (dim <= 0 || static_cast<std::uint64_t>(dim) > elements / count) return false;
    count *= static_cast<std::uint64_t>(dim);
  }
  return IsF32(history) && count == elements;
}

// Allocation capacities are the lowerer's proof. A view additionally has to
// remain contained in every current parent, not merely point at its address.
bool GdnHistoryBacked(const ggml_tensor* tensor) {
  for (const auto* t = tensor; t; t = t->view_src) {
    const auto extent = detail::Extent(t);
    if (!Bound(t) || !extent) return false;
    if (t->view_src) {
      const auto parent = detail::Extent(t->view_src);
      const auto base = reinterpret_cast<std::uintptr_t>(t->view_src->data);
      if (!Bound(t->view_src) || !parent || t->view_offs > *parent ||
          *extent > *parent - t->view_offs || base > UINT64_MAX - t->view_offs ||
          reinterpret_cast<std::uintptr_t>(t->data) != base + t->view_offs)
        return false;
    }
  }
  return true;
}
}  // namespace

std::uint32_t GdnHistoryTaps(const ggml_tensor* node) {
  std::uint32_t taps = 0;
  std::memcpy(&taps, reinterpret_cast<const char*>(node->op_params) + kEpsOffset, sizeof(taps));
  return taps;
}

ggml_tensor* GdnHistory(ggml_context* context, ggml_tensor* x, std::int64_t taps,
                        ggml_tensor* history) {
  if (taps <= 0 || !GdnHistoryOperands(x, static_cast<std::uint64_t>(taps), history))
    return nullptr;
  const auto count = static_cast<std::int64_t>(static_cast<std::uint64_t>(taps) *
                                               static_cast<std::uint64_t>(x->ne[0]));
  auto* node =
      history
          ? Custom(context, GGML_TYPE_F32, {count, 1, 1, 1}, {x, history}, kTagGdnHistory.data())
          : Custom(context, GGML_TYPE_F32, {count, 1, 1, 1}, {x}, kTagGdnHistory.data());
  const auto encoded = static_cast<std::uint32_t>(taps);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &encoded, sizeof(encoded));
  return node;
}

namespace {

bool GdnGatesOperands(const ggml_tensor* alpha, const ggml_tensor* beta, const ggml_tensor* dt_bias,
                      const ggml_tensor* ssm_a) {
  if (!IsF32(alpha) || !IsF32(beta) || !IsF32(dt_bias) || !IsF32(ssm_a) || alpha->ne[0] <= 0 ||
      alpha->ne[1] <= 0 ||
      !GdnGatesShapeFits(static_cast<std::uint64_t>(alpha->ne[0]),
                         static_cast<std::uint64_t>(alpha->ne[1])))
    return false;
  const auto heads = alpha->ne[0];
  const auto rows = alpha->ne[1];
  const auto shaped = [](const ggml_tensor* t, std::int64_t h, std::int64_t r) {
    return t->ne[0] == h && t->ne[1] == r && t->ne[2] == 1 && t->ne[3] == 1;
  };
  return shaped(alpha, heads, rows) && shaped(beta, heads, rows) && shaped(dt_bias, heads, 1) &&
         shaped(ssm_a, heads, 1);
}

}  // namespace

ggml_tensor* GdnGates(ggml_context* context, ggml_tensor* alpha, ggml_tensor* beta,
                      ggml_tensor* dt_bias, ggml_tensor* ssm_a) {
  if (!GdnGatesOperands(alpha, beta, dt_bias, ssm_a)) return nullptr;
  return Custom(context, GGML_TYPE_F32, {alpha->ne[0], alpha->ne[1], 2, 1},
                {alpha, beta, dt_bias, ssm_a}, kTagGdnGates.data());
}

ggml_tensor* KdaDecayGate(ggml_context* context, ggml_tensor* x, ggml_tensor* dt_b,
                          ggml_tensor* a_in, float out_scale, float a_scale) {
  if (!context || !x || !dt_b || !a_in || !IsF32(x) || !IsF32(dt_b) || !IsF32(a_in) ||
      x->ne[0] <= 0 || x->ne[1] <= 0 || x->ne[2] <= 0 || x->ne[3] != 1 ||
      !std::isfinite(out_scale) || !std::isfinite(a_scale)) {
    return nullptr;
  }
  const auto d = x->ne[0];
  const auto h = x->ne[1];
  const auto t = x->ne[2];
  const auto ud = static_cast<std::uint64_t>(d);
  const auto uh = static_cast<std::uint64_t>(h);
  const auto ut = static_cast<std::uint64_t>(t);
  const auto limit = static_cast<std::uint64_t>(kInt32Max);
  if (ud > limit || uh > limit || ut > limit || dt_b->ne[1] != h || dt_b->ne[3] != 1 ||
      (dt_b->ne[0] != d && dt_b->ne[0] != 1) || (dt_b->ne[2] != t && dt_b->ne[2] != 1) ||
      a_in->ne[1] != h || a_in->ne[3] != 1 || (a_in->ne[0] != 1 && a_in->ne[0] != d) ||
      (a_in->ne[2] != 1 && a_in->ne[2] != t) || ud > limit / uh || (ud * uh) > limit / ut) {
    return nullptr;
  }
  ggml_tensor* node =
      Custom(context, GGML_TYPE_F32, {d, h, t, 1}, {x, dt_b, a_in}, kTagKdaDecayGate.data());
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &out_scale, sizeof(out_scale));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(out_scale), &a_scale,
              sizeof(a_scale));
  return node;
}

ggml_tensor* GdnStep(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                     ggml_tensor* g, ggml_tensor* beta, ggml_tensor* state, bool write_state,
                     bool state_only, bool grouped) {
  return WithInts(Custom(context, GGML_TYPE_F32, {v->ne[0], v->ne[1], v->ne[2], 1},
                         {q, k, v, g, beta, state}, kTagGdnStep.data()),
                  {write_state ? 0 : 1, (write_state && state_only) ? 1 : 0, grouped ? 1 : 0});
}

ggml_tensor* KdaFusedStep(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                          ggml_tensor* g, ggml_tensor* beta, ggml_tensor* state, bool write_state,
                          bool state_only) {
  return WithInts(Custom(context, GGML_TYPE_F32, {v->ne[0], v->ne[1], v->ne[2], 1},
                         {q, k, v, g, beta, state}, kTagKdaFusedStep.data()),
                  {write_state ? 0 : 1, (write_state && state_only) ? 1 : 0});
}

ggml_tensor* Q16_0Decode(ggml_context* context, ggml_tensor* src) {
  if (src == nullptr || src->type != GGML_TYPE_I16 || src->ne[0] <= 0 ||
      src->ne[0] % kQ16_0BlockI16 != 0) {
    return nullptr;
  }
  const std::int64_t ne0 = (src->ne[0] / kQ16_0BlockI16) * kQ16_0BlockElements;
  return Custom(context, GGML_TYPE_F32, {ne0, src->ne[1], src->ne[2], src->ne[3]}, {src},
                kTagQ16_0Decode.data());
}

ggml_tensor* Q16_0Store(ggml_context* context, ggml_tensor* cache, ggml_tensor* src,
                        ggml_tensor* idx) {
  if (cache == nullptr || src == nullptr || idx == nullptr) return nullptr;
  ggml_tensor* t =
      Custom(context, cache->type, {cache->ne[0], cache->ne[1], cache->ne[2], cache->ne[3]},
             {cache, src, idx}, kTagQ16_0Store.data());
  t->view_src = cache;
  t->view_offs = 0;
  return t;
}

ggml_tensor* MlaKvPrep(ggml_context* context, ggml_tensor* kva, ggml_tensor* kv_a_norm,
                       ggml_tensor* positions, std::span<ggml_tensor* const> owner_pairs, float eps,
                       float rope_base, float freq_scale, float ext_factor, float attn_factor,
                       float corr_lo, float corr_hi, bool neox, bool nope,
                       std::int32_t qk_rope_dim) {
  if (kva == nullptr || kv_a_norm == nullptr || positions == nullptr || owner_pairs.size() < 2 ||
      owner_pairs.size() % 2 != 0 || owner_pairs.size() / 2 > kMlaKvPrepOwnersMax) {
    return nullptr;
  }
  for (ggml_tensor* p : owner_pairs) {
    if (p == nullptr) return nullptr;
  }
  const std::int32_t rope_bits =
      qk_rope_dim >= 0 ? qk_rope_dim
                       : static_cast<std::int32_t>(owner_pairs[0]->ne[0] - kv_a_norm->ne[0]);
  if (rope_bits < 0 || rope_bits > 0xFFFF) return nullptr;
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  std::size_t n = 0;
  list[n++] = kva;
  list[n++] = kv_a_norm;
  list[n++] = positions;
  for (ggml_tensor* p : owner_pairs) list[n++] = p;
  ggml_tensor* t = ggml_custom_4d(context, GGML_TYPE_F32, 1, 1, 1, 1, list.data(),
                                  static_cast<int>(n), &LlmpCustomTag, 1, kTagMlaKvPrep.data());
  if (t == nullptr) return nullptr;
  const auto put_f32 = [&](int index, float v) {
    std::memcpy(reinterpret_cast<char*>(t->op_params) + kEpsOffset +
                    (static_cast<std::size_t>(index) * sizeof(v)),
                &v, sizeof(v));
  };
  const auto put_i32 = [&](int index, std::int32_t v) {
    std::memcpy(reinterpret_cast<char*>(t->op_params) + kEpsOffset +
                    (static_cast<std::size_t>(index) * sizeof(v)),
                &v, sizeof(v));
  };
  const int owners = static_cast<int>(owner_pairs.size() / 2);
  const std::int32_t flags = (neox ? 1 : 0) | (nope ? 2 : 0) | (owners << 8) | (rope_bits << 16);
  put_f32(0, eps);
  put_f32(1, rope_base);
  put_f32(2, freq_scale);
  put_f32(3, ext_factor);
  put_f32(4, attn_factor);
  put_f32(5, corr_lo);
  put_f32(6, corr_hi);
  put_i32(7, flags);
  return t;
}

ggml_tensor* IndexerSparseMask(ggml_context* context, ggml_tensor* best, ggml_tensor* gmask,
                               ggml_tensor* cm_rows, ggml_tensor* tail_ids, std::int32_t ratio,
                               std::int32_t read, std::int32_t read_groups) {
  if (best == nullptr || gmask == nullptr || cm_rows == nullptr || ratio <= 0 || read <= 0 ||
      read_groups <= 0 || best->ne[1] <= 0) {
    return nullptr;
  }
  std::array<ggml_tensor*, 4> list{best, gmask, cm_rows, tail_ids};
  const int n = tail_ids != nullptr ? 4 : 3;
  ggml_tensor* t = ggml_custom_4d(context, GGML_TYPE_F16, read, best->ne[1], 1, 1, list.data(), n,
                                  &LlmpCustomTag, 1, kTagIndexerSparseMask.data());
  if (t == nullptr) return nullptr;
  const auto put_i32 = [&](int index, std::int32_t v) {
    std::memcpy(reinterpret_cast<char*>(t->op_params) + kEpsOffset +
                    (static_cast<std::size_t>(index) * sizeof(v)),
                &v, sizeof(v));
  };
  put_i32(0, ratio);
  put_i32(1, read);
  put_i32(2, read_groups);
  put_i32(3, tail_ids != nullptr ? 1 : 0);
  return t;
}

namespace {
// Custom's over a fixed head of operands and then `rest`.
ggml_tensor* CustomWith(ggml_context* context, ggml_type type, std::array<std::int64_t, 4> ne,
                        std::initializer_list<ggml_tensor*> head,
                        std::span<ggml_tensor* const> rest, char* name) {
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  std::size_t n = 0;
  for (ggml_tensor* a : head) list[n++] = a;
  for (ggml_tensor* a : rest) list[n++] = a;
  return ggml_custom_4d(context, type, ne[0], ne[1], ne[2], ne[3], list.data(), static_cast<int>(n),
                        &LlmpCustomTag, 1, name);
}
static_assert(4 + kGdnOwnersMax <= GGML_MAX_SRC);
}  // namespace

ggml_tensor* GdnOwnersConv(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                           std::span<ggml_tensor* const> histories, std::int64_t qk_channels,
                           std::int64_t head, float eps, float scale, bool write) {
  if (histories.empty() || histories.size() > static_cast<std::size_t>(kGdnOwnersMax)) {
    return nullptr;
  }
  ggml_tensor* node = WithInts(
      CustomWith(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], 1, 1}, {x, weight}, histories,
                 kTagGdnOwnersConv.data()),
      {qk_channels, head, 0, 0, static_cast<std::int64_t>(histories.size()), write ? 1 : 0});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 8, &eps, sizeof(eps));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 12, &scale, sizeof(scale));
  return node;
}

namespace {
ggml_tensor* OwnersStepNode(ggml_context* context, ggml_tensor* conv, ggml_tensor* g,
                            ggml_tensor* beta, std::span<ggml_tensor* const> states,
                            std::int64_t k_heads, bool grouped, bool write, char* tag) {
  if (states.empty() || states.size() > static_cast<std::size_t>(kGdnOwnersMax)) {
    return nullptr;
  }
  return WithInts(
      CustomWith(context, GGML_TYPE_F32, {128, g->ne[1], conv->ne[1], 1}, {conv, g, beta}, states,
                 tag),
      {static_cast<std::int64_t>(states.size()), k_heads, grouped ? 1 : 0, write ? 1 : 0});
}

ggml_tensor* OwnersCommitStepNode(ggml_context* context, ggml_tensor* positions,
                                  std::span<ggml_tensor* const> quads, std::int64_t k_heads,
                                  std::int64_t max_rows, std::int64_t first_owner, bool grouped,
                                  char* tag) {
  if (quads.empty() || quads.size() % 4 != 0 ||
      quads.size() / 4 > static_cast<std::size_t>(kGdnOwnersCommitStepMax)) {
    return nullptr;
  }
  const auto owners = static_cast<std::size_t>(quads.size() / 4);
  ggml_tensor* gb = ggml_new_tensor_1d(context, GGML_TYPE_F32, 1);
  if (gb == nullptr) return nullptr;
  std::array<ggml_tensor*, 1 + (2 * kGdnOwnersCommitStepMax)> tail{};
  for (std::size_t o = 0; o < owners; ++o) {
    tail[o] = quads[4 * o];                     // state_o
    tail[owners + o] = quads[(4 * o) + 1];      // conv_o
    gb->src[2 * o] = quads[(4 * o) + 2];        // gate_o
    gb->src[(2 * o) + 1] = quads[(4 * o) + 3];  // beta_o
  }
  tail[2 * owners] = gb;
  return WithInts(
      CustomWith(context, GGML_TYPE_F32, {1, 1, 1, 1}, {positions},
                 std::span(tail).first((2 * owners) + 1), tag),
      {static_cast<std::int64_t>(owners), k_heads, max_rows, first_owner, grouped ? 1 : 0});
}
}  // namespace

ggml_tensor* GdnOwnersStep(ggml_context* context, ggml_tensor* conv, ggml_tensor* g,
                           ggml_tensor* beta, std::span<ggml_tensor* const> states,
                           std::int64_t k_heads, bool grouped, bool write) {
  return OwnersStepNode(context, conv, g, beta, states, k_heads, grouped, write,
                        kTagGdnOwnersStep.data());
}

ggml_tensor* KdaOwnersStep(ggml_context* context, ggml_tensor* conv, ggml_tensor* g,
                           ggml_tensor* beta, std::span<ggml_tensor* const> states,
                           std::int64_t k_heads, bool grouped, bool write) {
  return OwnersStepNode(context, conv, g, beta, states, k_heads, grouped, write,
                        kTagKdaOwnersStep.data());
}

ggml_tensor* GdnOwnersCommitHist(ggml_context* context, ggml_tensor* positions,
                                 std::span<ggml_tensor* const> pairs, std::int64_t max_rows,
                                 std::int64_t first_owner, std::int64_t taps) {
  if (pairs.empty() || pairs.size() % 2 != 0 ||
      pairs.size() / 2 > static_cast<std::size_t>(kGdnOwnersCommitHistMax)) {
    return nullptr;
  }
  const auto owners = static_cast<std::int64_t>(pairs.size() / 2);
  return WithInts(CustomWith(context, GGML_TYPE_F32, {1, 1, 1, 1}, {positions}, pairs,
                             kTagGdnOwnersCommitHist.data()),
                  {owners, max_rows, first_owner, taps});
}

static_assert(2 + (2 * kGdnOwnersCommitStepMax) <= GGML_MAX_SRC);
static_assert(2 * kGdnOwnersCommitStepMax <= GGML_MAX_SRC);

ggml_tensor* GdnOwnersCommitStep(ggml_context* context, ggml_tensor* positions,
                                 std::span<ggml_tensor* const> quads, std::int64_t k_heads,
                                 std::int64_t max_rows, std::int64_t first_owner, bool grouped) {
  return OwnersCommitStepNode(context, positions, quads, k_heads, max_rows, first_owner, grouped,
                              kTagGdnOwnersCommitStep.data());
}

ggml_tensor* KdaOwnersCommitStep(ggml_context* context, ggml_tensor* positions,
                                 std::span<ggml_tensor* const> quads, std::int64_t k_heads,
                                 std::int64_t max_rows, std::int64_t first_owner, bool grouped) {
  return OwnersCommitStepNode(context, positions, quads, k_heads, max_rows, first_owner, grouped,
                              kTagKdaOwnersCommitStep.data());
}

ggml_tensor* SsmScan(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                     ggml_tensor* g, ggml_tensor* beta, ggml_tensor* state, bool mul_a) {
  const std::int64_t sk = q->ne[0];
  const std::int64_t sv = v->ne[0];
  const std::int64_t hv = v->ne[1];
  const std::int64_t nt = v->ne[2];
  const std::int64_t b = v->ne[3];
  const std::int64_t total = (sv * hv * nt * b) + (sk * sv * hv * b);
  return WithInts(Custom(context, GGML_TYPE_F32, {total, 1, 1, 1}, {q, k, v, g, beta, state},
                         kTagSsmScan.data()),
                  {mul_a ? 1 : 0});
}

ggml_tensor* SsmDt(ggml_context* context, ggml_tensor* dt_raw, ggml_tensor* dt_bias, bool has_clamp,
                   float dt_min, float dt_max) {
  ggml_tensor* node = WithInts(Custom(context, GGML_TYPE_F32, {dt_raw->ne[0], dt_raw->ne[1], 1, 1},
                                      {dt_raw, dt_bias}, kTagSsmDt.data()),
                               {has_clamp ? 1 : 0});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 4, &dt_min, sizeof(dt_min));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 8, &dt_max, sizeof(dt_max));
  return node;
}

ggml_tensor* SsmGateNorm(ggml_context* context, ggml_tensor* y, ggml_tensor* z, ggml_tensor* w,
                         std::int64_t groups, float eps, ggml_type out_type) {
  ggml_tensor* node = WithInts(
      Custom(context, out_type, {y->ne[0], y->ne[1], 1, 1}, {y, z, w}, kTagSsmGateNorm.data()),
      {groups, 0});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 4, &eps, sizeof(eps));
  return node;
}

ggml_tensor* SsmChunk(ggml_context* context, ggml_tensor* xbc, ggml_tensor* history,
                      ggml_tensor* conv_w, ggml_tensor* gate_or_dt_raw, ggml_tensor* dt_or_dt_bias,
                      ggml_tensor* state, ggml_tensor* d_head, ggml_tensor* conv_bias,
                      ggml_tensor* a_head, std::int64_t heads, std::int64_t head_dim,
                      std::int64_t state_size, std::int64_t groups, bool fused_dt,
                      bool has_dt_clamp, float dt_min, float dt_max) {
  const std::int64_t nt = xbc->ne[1];
  const std::int64_t total = (head_dim * heads * nt) + (state_size * head_dim * heads);
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  std::size_t n = 0;
  list[n++] = xbc;
  list[n++] = history;
  list[n++] = conv_w;
  list[n++] = gate_or_dt_raw;
  list[n++] = dt_or_dt_bias;
  list[n++] = state;
  list[n++] = d_head;
  if (fused_dt) list[n++] = a_head;
  if (conv_bias != nullptr) list[n++] = conv_bias;
  ggml_tensor* node = ggml_custom_4d(context, GGML_TYPE_F32, total, 1, 1, 1, list.data(),
                                     static_cast<int>(n), &LlmpCustomTag, 1, kTagSsmChunk.data());
  const std::int64_t flags =
      (conv_bias != nullptr ? 1 : 0) | (fused_dt ? 2 : 0) | (has_dt_clamp ? 4 : 0);
  WithInts(node, {heads, head_dim, state_size, groups, flags});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 20, &dt_min, sizeof(dt_min));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 24, &dt_max, sizeof(dt_max));
  return node;
}

ggml_tensor* SsmOwnersConv(ggml_context* context, ggml_tensor* xbc, ggml_tensor* conv_w,
                           ggml_tensor* conv_bias, std::span<ggml_tensor* const> histories) {
  if (histories.empty() || histories.size() > static_cast<std::size_t>(kSsmOwnersMax)) {
    return nullptr;
  }
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  std::size_t n = 0;
  list[n++] = xbc;
  list[n++] = conv_w;
  for (ggml_tensor* h : histories) list[n++] = h;
  if (conv_bias != nullptr) list[n++] = conv_bias;
  ggml_tensor* node =
      ggml_custom_4d(context, GGML_TYPE_F32, xbc->ne[0], xbc->ne[1], 1, 1, list.data(),
                     static_cast<int>(n), &LlmpCustomTag, 1, kTagSsmOwnersConv.data());
  return WithInts(node,
                  {static_cast<std::int64_t>(histories.size()), conv_bias != nullptr ? 1 : 0});
}

ggml_tensor* SsmOwnersScan(ggml_context* context, ggml_tensor* conv, ggml_tensor* gate_or_dt_raw,
                           ggml_tensor* dt_or_dt_bias, ggml_tensor* d_head, ggml_tensor* a_head,
                           std::span<ggml_tensor* const> states, std::int64_t heads,
                           std::int64_t head_dim, std::int64_t state_size, std::int64_t groups,
                           bool fused_dt, bool has_dt_clamp, float dt_min, float dt_max) {
  if (states.empty() || states.size() > static_cast<std::size_t>(kSsmOwnersMax)) {
    return nullptr;
  }
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  std::size_t n = 0;
  list[n++] = conv;
  list[n++] = gate_or_dt_raw;
  list[n++] = dt_or_dt_bias;
  list[n++] = d_head;
  for (ggml_tensor* s : states) list[n++] = s;
  if (fused_dt) list[n++] = a_head;
  ggml_tensor* node =
      ggml_custom_4d(context, GGML_TYPE_F32, head_dim, heads, conv->ne[1], 1, list.data(),
                     static_cast<int>(n), &LlmpCustomTag, 1, kTagSsmOwnersScan.data());
  const std::int64_t flags = (fused_dt ? 1 : 0) | (has_dt_clamp ? 2 : 0);
  WithInts(node,
           {static_cast<std::int64_t>(states.size()), heads, head_dim, state_size, groups, flags});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 24, &dt_min, sizeof(dt_min));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 28, &dt_max, sizeof(dt_max));
  return node;
}

ggml_tensor* GatedDeltaNetRect(ggml_context* context, ggml_tensor* q, ggml_tensor* k,
                               ggml_tensor* v, ggml_tensor* g, ggml_tensor* beta,
                               ggml_tensor* state) {
  const std::int64_t sk = q->ne[0];
  const std::int64_t sv = v->ne[0];
  const std::int64_t hv = v->ne[1];
  const std::int64_t nt = v->ne[2];
  const std::int64_t b = v->ne[3];
  const std::int64_t total = (sv * hv * nt * b) + (sk * sv * hv * b);
  return Custom(context, GGML_TYPE_F32, {total, 1, 1, 1}, {q, k, v, g, beta, state},
                kTagGdnRect.data());
}

namespace {

// A route node's extents: experts, experts used, tokens (its parameters).
struct RouteExtents {
  std::int64_t experts = 0;
  std::int64_t used = 0;
  std::int64_t tokens = 0;
  std::int64_t slots() const { return used * tokens; }
  moe::RouteLayout layout() const {
    return {.experts = experts,
            .slots = slots(),
            .chunks = (tokens + moe::kRouteChunk - 1) / moe::kRouteChunk};
  }
  moe::QuantLayout quant(std::int64_t k) const {
    return {.k = static_cast<std::uint64_t>(k),
            .slots = static_cast<std::uint64_t>(slots()),
            .experts = static_cast<std::uint64_t>(experts)};
  }
};

RouteExtents ExtentsOf(const ggml_tensor* route) {
  return {
      .experts = LlmpOpInt(route, 0), .used = LlmpOpInt(route, 1), .tokens = LlmpOpInt(route, 2)};
}

std::int64_t QuantBytes(const RouteExtents& r, std::int64_t k) {
  return static_cast<std::int64_t>(r.quant(k).bytes());
}

}  // namespace

ggml_tensor* MoeRoute(ggml_context* context, ggml_tensor* ids, std::int64_t experts) {
  const RouteExtents r{.experts = experts, .used = ids->ne[0], .tokens = ids->ne[1]};
  return WithInts(
      Custom(context, GGML_TYPE_I32, {r.layout().ints(), 1, 1, 1}, {ids}, kTagMoeRoute.data()),
      {r.experts, r.used, r.tokens});
}

ggml_tensor* MoeQuantize(ggml_context* context, ggml_tensor* x, ggml_tensor* route,
                         std::int64_t ffn) {
  const RouteExtents r = ExtentsOf(route);
  const std::int64_t k = x->ne[0];
  return WithInts(Custom(context, GGML_TYPE_I8, {QuantBytes(r, k), 1, 1, 1}, {x, route},
                         kTagMoeQuantize.data()),
                  {r.experts, r.used, r.tokens, k, ffn});
}

ggml_tensor* MoeGemm(ggml_context* context, ggml_tensor* a, ggml_tensor* route,
                     ggml_tensor* weights, std::int64_t n, std::uint64_t codes_offset,
                     std::uint64_t scales_offset, ggml_tensor* weight_scales) {
  const RouteExtents r = ExtentsOf(route);
  const std::int64_t k = LlmpOpInt(a, 3);
  return WithInts(CustomPresent(context, GGML_TYPE_BF16, {n, r.slots(), 1, 1},
                                {a, route, weights, weight_scales}, kTagMoeGemm.data()),
                  {r.experts, r.used, r.tokens, k, n, static_cast<std::int64_t>(codes_offset),
                   static_cast<std::int64_t>(scales_offset)});
}

ggml_tensor* MoeGluQuantize(ggml_context* context, ggml_tensor* d, ggml_tensor* a,
                            ggml_tensor* route, ggml_tensor* gate_scale, ggml_tensor* up_scale,
                            ggml_tensor* slot_weights, float gate_cap, float up_cap,
                            MoeGluKind glu_kind) {
  const RouteExtents r = ExtentsOf(route);
  const std::int64_t f = glu_kind == MoeGluKind::kRelu2 ? d->ne[0] : d->ne[0] / 2;
  ggml_tensor* node = WithInts(
      CustomPresent(context, GGML_TYPE_I8, {QuantBytes(r, f), 1, 1, 1},
                    {d, a, route, gate_scale, up_scale, slot_weights}, kTagMoeGluQuantize.data()),
      {r.experts, r.used, r.tokens, f});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (4 * sizeof(float)),
              &gate_cap, sizeof(gate_cap));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (5 * sizeof(float)), &up_cap,
              sizeof(up_cap));
  const auto kind = static_cast<std::int32_t>(glu_kind);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (6 * sizeof(std::int32_t)),
              &kind, sizeof(kind));
  return node;
}

ggml_tensor* Mxfp8MoeQuantize(ggml_context* context, ggml_tensor* x, ggml_tensor* route) {
  const RouteExtents r = ExtentsOf(route);
  const std::int64_t k = x->ne[0];
  const mxfp8::GroupedRowsLayout q{.k = static_cast<std::uint64_t>(k),
                                   .slots = static_cast<std::uint64_t>(r.slots()),
                                   .experts = static_cast<std::uint64_t>(r.experts)};
  return WithInts(Custom(context, GGML_TYPE_I8, {static_cast<std::int64_t>(q.bytes()), 1, 1, 1},
                         {x, route}, kTagMxfp8MoeQuantize.data()),
                  {r.experts, r.used, r.tokens, k});
}

ggml_tensor* Mxfp8MoeSwizzle(ggml_context* context, ggml_tensor* scales, std::int64_t n,
                             std::int64_t k) {
  const auto per_expert = static_cast<std::int64_t>(
      mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)));
  return WithInts(Custom(context, GGML_TYPE_I8, {per_expert, scales->ne[1], 1, 1}, {scales},
                         kTagMxfp8MoeSwizzle.data()),
                  {n, k});
}

ggml_tensor* Mxfp8MoeGemm(ggml_context* context, ggml_tensor* a, ggml_tensor* route,
                          ggml_tensor* codes, ggml_tensor* scales, std::int64_t n) {
  const RouteExtents r = ExtentsOf(route);
  const std::int64_t k = LlmpOpInt(a, 3);
  return WithInts(Custom(context, GGML_TYPE_F32, {n, r.slots(), 1, 1}, {a, route, codes, scales},
                         kTagMxfp8MoeGemm.data()),
                  {r.experts, r.used, r.tokens, k, n});
}

ggml_tensor* Mxfp8MoeUnsort(ggml_context* context, ggml_tensor* d, ggml_tensor* route) {
  const RouteExtents r = ExtentsOf(route);
  return WithInts(Custom(context, GGML_TYPE_F32, {d->ne[0], r.used, r.tokens, 1}, {d, route},
                         kTagMxfp8MoeUnsort.data()),
                  {r.experts, r.used, r.tokens});
}

ggml_tensor* Mxfp8MoeGluQuantize(ggml_context* context, ggml_tensor* d, ggml_tensor* route,
                                 ggml_tensor* slot_weights, float gate_cap, float up_cap,
                                 MoeGluKind glu_kind) {
  const RouteExtents r = ExtentsOf(route);
  const std::int64_t f = glu_kind == MoeGluKind::kRelu2 ? d->ne[0] : d->ne[0] / 2;
  const mxfp8::GroupedRowsLayout q{.k = static_cast<std::uint64_t>(f),
                                   .slots = static_cast<std::uint64_t>(r.slots()),
                                   .experts = static_cast<std::uint64_t>(r.experts)};
  ggml_tensor* node =
      WithInts(CustomPresent(context, GGML_TYPE_I8, {static_cast<std::int64_t>(q.bytes()), 1, 1, 1},
                             {d, route, slot_weights}, kTagMxfp8MoeGluQuantize.data()),
               {r.experts, r.used, r.tokens, f});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (4 * sizeof(float)),
              &gate_cap, sizeof(gate_cap));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (5 * sizeof(float)), &up_cap,
              sizeof(up_cap));
  const auto kind = static_cast<std::int32_t>(glu_kind);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (6 * sizeof(std::int32_t)),
              &kind, sizeof(kind));
  const std::int32_t weighted = slot_weights != nullptr ? 1 : 0;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (7 * sizeof(std::int32_t)),
              &weighted, sizeof(weighted));
  return node;
}

ggml_tensor* Mxfp8MoeCombineSorted(ggml_context* context, ggml_tensor* d, ggml_tensor* route,
                                   ggml_tensor* weights, ggml_tensor* shared,
                                   ggml_tensor* shared_gate) {
  const RouteExtents r = ExtentsOf(route);
  return WithInts(
      CustomPresent(context, GGML_TYPE_F32, {d->ne[0], r.tokens, 1, 1},
                    {d, route, weights, shared, shared_gate}, kTagMxfp8MoeCombineSorted.data()),
      {r.experts, r.used, r.tokens, weights == nullptr ? 1 : 0, shared_gate == nullptr ? 1 : 0,
       shared == nullptr ? 1 : 0});
}

ggml_tensor* Mxfp8MoeGemv(ggml_context* context, ggml_tensor* codes, ggml_tensor* scales,
                          ggml_tensor* x, ggml_tensor* ids, std::int64_t n, bool atoms) {
  return WithInts(Custom(context, GGML_TYPE_F32, {n, ids->ne[0], ids->ne[1], 1},
                         {codes, scales, x, ids}, kTagMxfp8MoeGemv.data()),
                  {atoms ? 1 : 0});
}

ggml_tensor* Mxfp8MoeGemvGlu(ggml_context* context, ggml_tensor* codes, ggml_tensor* scales,
                             ggml_tensor* x, ggml_tensor* ids, std::int64_t f, bool atoms,
                             ggml_tensor* slot_weights, float gate_cap, float up_cap,
                             MoeGluKind glu_kind) {
  const std::int64_t glu_mode = 1 + static_cast<std::int64_t>(glu_kind);
  ggml_tensor* node =
      WithInts(CustomPresent(context, GGML_TYPE_F32, {f, ids->ne[0], ids->ne[1], 1},
                             {codes, scales, x, ids, slot_weights}, kTagMxfp8MoeGemv.data()),
               {atoms ? 1 : 0, glu_mode});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (2 * sizeof(float)),
              &gate_cap, sizeof(gate_cap));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (3 * sizeof(float)), &up_cap,
              sizeof(up_cap));
  const std::int32_t weighted = slot_weights != nullptr ? 1 : 0;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (4 * sizeof(std::int32_t)),
              &weighted, sizeof(weighted));
  return node;
}

ggml_tensor* MoeCombineSorted(ggml_context* context, ggml_tensor* d, ggml_tensor* a,
                              ggml_tensor* route, ggml_tensor* down_scale, ggml_tensor* weights,
                              ggml_tensor* shared, ggml_tensor* shared_gate) {
  const RouteExtents r = ExtentsOf(route);
  // Unweighted (LlmpOpInt 3), ungated (4) or shared-less (5): those slots
  // left out.
  return WithInts(CustomPresent(context, GGML_TYPE_F32, {d->ne[0], r.tokens, 1, 1},
                                {d, a, route, down_scale, weights, shared, shared_gate},
                                kTagMoeCombineSorted.data()),
                  {r.experts, r.used, r.tokens, weights == nullptr ? 1 : 0,
                   shared_gate == nullptr ? 1 : 0, shared == nullptr ? 1 : 0});
}

ggml_tensor* MoeGemv(ggml_context* context, ggml_tensor* weights, ggml_tensor* x, ggml_tensor* ids,
                     std::int64_t n, std::int64_t row0, std::int64_t rows,
                     std::uint64_t codes_offset, std::uint64_t scales_offset,
                     ggml_tensor* weight_scales, bool split_scales, bool prequant_in) {
  if (weight_scales != nullptr) {
    const std::int64_t flags = 1 | (split_scales ? 8 : 0) | (prequant_in ? 32 : 0);
    ggml_tensor* node = WithInts(Custom(context, GGML_TYPE_F32, {n, ids->ne[0], ids->ne[1], 1},
                                        {weights, weight_scales, x, ids}, kTagMoeGemv.data()),
                                 {row0, rows, static_cast<std::int64_t>(codes_offset),
                                  static_cast<std::int64_t>(scales_offset), 0, 0, 0, flags});
    return node;
  }
  const std::int64_t flags = prequant_in ? 32 : 0;
  return WithInts(Custom(context, GGML_TYPE_F32, {n, ids->ne[0], ids->ne[1], 1}, {weights, x, ids},
                         kTagMoeGemv.data()),
                  {row0, rows, static_cast<std::int64_t>(codes_offset),
                   static_cast<std::int64_t>(scales_offset), 0, 0, 0, flags});
}

ggml_tensor* MoeGemvSwiglu(ggml_context* context, ggml_tensor* weights, ggml_tensor* x,
                           ggml_tensor* ids, std::int64_t f, ggml_tensor* gate_scale,
                           ggml_tensor* up_scale, std::uint64_t codes_offset,
                           std::uint64_t scales_offset, ggml_tensor* slot_weights, float gate_cap,
                           float up_cap, MoeGluKind glu_kind, bool prequant_out) {
  const std::int64_t flags = prequant_out ? 16 : 0;
  ggml_tensor* node = WithInts(
      CustomPresent(context, GGML_TYPE_F32, {f, ids->ne[0], ids->ne[1], 1},
                    {weights, x, ids, gate_scale, up_scale, slot_weights}, kTagMoeGemv.data()),
      {0, 2 * f, static_cast<std::int64_t>(codes_offset), static_cast<std::int64_t>(scales_offset),
       0, 0, 0, flags});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (4 * sizeof(float)),
              &gate_cap, sizeof(gate_cap));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (5 * sizeof(float)), &up_cap,
              sizeof(up_cap));
  const auto kind = static_cast<std::int32_t>(glu_kind);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + (6 * sizeof(std::int32_t)),
              &kind, sizeof(kind));
  return node;
}

ggml_tensor* MoeGemvRelu2(ggml_context* context, ggml_tensor* codes, ggml_tensor* weight_scales,
                          ggml_tensor* x, ggml_tensor* ids, std::int64_t f, ggml_tensor* up_scale,
                          ggml_tensor* slot_weights, bool split_scales, bool prequant_out) {
  const std::int64_t flags =
      3 | (slot_weights != nullptr ? 4 : 0) | (split_scales ? 8 : 0) | (prequant_out ? 16 : 0);
  return WithInts(
      CustomPresent(context, GGML_TYPE_F32, {f, ids->ne[0], ids->ne[1], 1},
                    {codes, weight_scales, x, ids, up_scale, slot_weights}, kTagMoeGemv.data()),
      {0, f, 0, 0, 0, 0, static_cast<std::int64_t>(MoeGluKind::kRelu2), flags});
}

bool IsMoeGemvSeparateScales(const ggml_tensor* node) {
  return node != nullptr && (LlmpOpInt(node, 7) & 1) != 0;
}

bool IsMoeGemvRelu2(const ggml_tensor* node) {
  return node != nullptr && (LlmpOpInt(node, 7) & 2) != 0;
}

bool IsMoeGemvSplitScales(const ggml_tensor* node) {
  return node != nullptr && (LlmpOpInt(node, 7) & 8) != 0;
}

bool IsMoeGemvPreQuantOut(const ggml_tensor* node) {
  return node != nullptr && (LlmpOpInt(node, 7) & 16) != 0;
}

bool IsMoeGemvPreQuantIn(const ggml_tensor* node) {
  return node != nullptr && (LlmpOpInt(node, 7) & 32) != 0;
}

bool IsMoeGemvSwiglu(const ggml_tensor* node) {
  return node != nullptr && !IsMoeGemvSeparateScales(node) && node->src[3] != nullptr;
}

std::expected<void, KernelFailure> CheckMxfp8MulMatVec(const ggml_tensor* node,
                                                       Mxfp8VecSchedule schedule) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8MulMatVec, 3); !checked) {
    return checked;
  }
  const ggml_tensor* codes = node->src[0];
  const ggml_tensor* scales = node->src[1];
  const ggml_tensor* x = node->src[2];
  if (LlmpOpInt(node, 0) != 0 && LlmpOpInt(node, 0) != 1)
    return Rejected("unknown MXFP8 scale layout");
  if (auto checked = CheckMxfp8Weights(codes, scales, LlmpOpInt(node, 0) == 1); !checked) {
    return checked;
  }
  if (!IsF32(x) || !IsF32(node) || AnyEmpty({x, node}) || !AllSane({x, node}) || !Matrix2d(x) ||
      !Matrix2d(node)) {
    return Rejected("F32 activations and output, matrices");
  }
  const std::int64_t t = x->ne[1];
  switch (schedule) {
    case Mxfp8VecSchedule::kDefault:
      break;
    case Mxfp8VecSchedule::kRows1Warps4:
    case Mxfp8VecSchedule::kRows2Warps4:
    case Mxfp8VecSchedule::kRows4Warps4:
      if (t > kMxfp8VecColumns) return Rejected("the named narrow schedule takes up to 8 columns");
      break;
    default:
      return Rejected("unknown MXFP8 vector schedule");
  }
  if (x->ne[0] != codes->ne[0] || node->ne[0] != codes->ne[1] || node->ne[1] != t ||
      t > kMxfp8VecWaveColumns) {
    return Rejected("y[n, t] = W[n, k] x[k, t] for at most 16 columns");
  }
  // The checked matrices above have positive extents.
  const auto grid_padding = Mxfp8VecGridPadding(schedule, static_cast<std::uint64_t>(t),
                                                static_cast<std::uint64_t>(codes->ne[1]));
  // The kernel reads x in 16-byte vectors along each column.
  // Grid rounding uses signed int and the concrete schedule's rows per block.
  if (x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || !Aligned(x, 16) || !Packed(node) ||
      !Aligned(node, sizeof(float)) || std::cmp_greater(x->nb[1] / sizeof(float), kInt32Max) ||
      std::cmp_greater(codes->ne[1], kInt32Max - grid_padding)) {
    return Rejected("x columns 16-byte aligned at 16-byte strides, and a packed, aligned output");
  }
  if (!AllCurrent({node, codes, scales, x}) || !Disjoint(node, codes, false) ||
      !Disjoint(node, scales, false) || !Disjoint(node, x, false)) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}

std::expected<void, KernelFailure> CheckNvfp4Rows(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kNvfp4Rows, 3); !checked) {
    return checked;
  }
  const ggml_tensor* table = node->src[0];
  const ggml_tensor* ids = node->src[1];
  const ggml_tensor* scale = node->src[2];
  const std::int64_t values = node->ne[0];
  if (!IsBytes(table) || ids->type != GGML_TYPE_I32 || !IsF32(scale) || !IsF32(node)) {
    return Rejected("an I8 table, I32 ids and an F32 scale into F32");
  }
  if (AnyEmpty({table, ids, scale, node}) || !AllSane({table, ids, scale, node}) ||
      !Matrix2d(table) || !Matrix2d(node) || ggml_nelements(scale) != 1 || ggml_nrows(ids) != 1) {
    return Rejected("a table of rows, one row of ids, one scale");
  }
  if (values % 16 != 0 || values > (1LL << 20) || table->ne[0] != (values / 2) + (values / 16) ||
      node->ne[1] != ids->ne[0]) {
    return Rejected("rows of a multiple of 16 values (at most 2^20): codes then scales");
  }
  if (!Packed(table) || !Packed(ids) || !Packed(node) || !Aligned(ids, 4) || !Aligned(scale, 4) ||
      !Aligned(node, 4) || std::cmp_greater(table->ne[1], kInt32Max) ||
      std::cmp_greater(ids->ne[0], 65535 * 1024LL)) {
    return Rejected("packed operands within the kernel's grid");
  }
  if (!AllCurrent({node, table, ids, scale}) || !Disjoint(node, table, false) ||
      !Disjoint(node, ids, false) || !Disjoint(node, scale, false)) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}

std::expected<void, KernelFailure> CheckQRows(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQRows, 2); !checked) {
    return checked;
  }
  const ggml_tensor* table = node->src[0];
  const ggml_tensor* ids = node->src[1];
  const std::int64_t values = node->ne[0];
  if (!QRowsType(table->type) || ids->type != GGML_TYPE_I32 || !IsF32(node)) {
    return Rejected("a table of a 32-value block type and I32 ids into F32");
  }
  if (AnyEmpty({table, ids, node}) || !AllSane({table, ids, node}) || !Matrix2d(table) ||
      !Matrix2d(node) || ggml_nrows(ids) != 1) {
    return Rejected("a table of rows and one row of ids");
  }
  if (values % 32 != 0 || values > 1024 || table->ne[0] != values || node->ne[1] != ids->ne[0]) {
    return Rejected("rows of a multiple of 32 values (at most 1,024), one a row id");
  }
  // Blocks read their scale as a half, or Q4_1's and Q5_1's as a half2.
  const std::uint64_t block_align =
      table->type == GGML_TYPE_Q4_1 || table->type == GGML_TYPE_Q5_1 ? 4 : 2;
  if (!Packed(table) || !Packed(ids) || !Packed(node) || !Aligned(table, block_align) ||
      !Aligned(ids, 4) || !Aligned(node, 4) || std::cmp_greater(table->ne[1], kInt32Max) ||
      std::cmp_greater(ids->ne[0], 65535 * 1024LL)) {
    return Rejected("packed operands within the kernel's grid");
  }
  if (!AllCurrent({node, table, ids}) || !Disjoint(node, table, false) ||
      !Disjoint(node, ids, false)) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}

namespace {

bool Shaped(const ggml_tensor* t, std::int64_t n0, std::int64_t n1, std::int64_t n2) {
  return t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == 1;
}

// Bound, sane, non-empty, packed operands and an output disjoint from each,
// every view current.
std::expected<void, KernelFailure> CheckDense(const ggml_tensor* node,
                                              std::initializer_list<const ggml_tensor*> packed,
                                              const ggml_tensor* strided = nullptr) {
  if (!Packed(node) || AnyEmpty({node}) || !AllSane({node}) || !AllCurrent({node})) {
    return Rejected("a packed, non-empty output");
  }
  for (const ggml_tensor* t : packed) {
    if (!Packed(t) || AnyEmpty({t}) || !AllSane({t}) || !AllCurrent({t}) ||
        !Disjoint(node, t, false)) {
      return Rejected("packed, non-empty operands, current views, disjoint from the output");
    }
  }
  if (strided != nullptr && (AnyEmpty({strided}) || !AllSane({strided}) || !AllCurrent({strided}) ||
                             !Disjoint(node, strided, false))) {
    return Rejected("the expert ids are measurable, current and disjoint from the output");
  }
  return {};
}

// Expert ids: I32 [used, t] with packed elements and a row stride of whole
// ids at least a row long.
bool ExpertIds(const ggml_tensor* ids, std::int64_t used, std::int64_t t) {
  return ids->type == GGML_TYPE_I32 && Shaped(ids, used, t, 1) &&
         ids->nb[0] == sizeof(std::int32_t) && ids->nb[1] % sizeof(std::int32_t) == 0 &&
         ids->nb[1] >= static_cast<std::size_t>(used) * sizeof(std::int32_t) &&
         ids->nb[1] / sizeof(std::int32_t) <= kInt32Max && Aligned(ids, sizeof(std::int32_t));
}

bool Vector(const ggml_tensor* t, std::int64_t n) { return IsF32(t) && Shaped(t, n, 1, 1); }

}  // namespace

namespace {
bool SinkhornOperands(const ggml_tensor* mixes, const ggml_tensor* scale, const ggml_tensor* base,
                      const SinkhornParams& p) {
  if (!IsF32(mixes) || !IsF32(scale) || !IsF32(base) || mixes->ne[0] <= 0 || mixes->ne[1] <= 0 ||
      scale->ne[0] <= 0 || !Shaped(mixes, mixes->ne[0], mixes->ne[1], 1) ||
      !Shaped(scale, scale->ne[0], 1, 1) || !Shaped(base, mixes->ne[0], 1, 1))
    return false;
  return SinkhornShape(static_cast<std::uint64_t>(mixes->ne[0]),
                       static_cast<std::uint64_t>(mixes->ne[1]),
                       static_cast<std::uint64_t>(scale->ne[0]), p)
      .has_value();
}
// Check containment before Current's pointer arithmetic. A graph tensor
// has no backend buffer: the planner separately proves/funds root storage.
bool SinkhornBacking(const ggml_tensor* t) {
  for (; t != nullptr; t = t->view_src) {
    const auto extent = detail::Extent(t);
    if (!Bound(t) || !extent) return false;
    if (t->view_src != nullptr) {
      const auto parent = detail::Extent(t->view_src);
      const auto address = reinterpret_cast<std::uintptr_t>(t->view_src->data);
      if (!Bound(t->view_src) || !parent || t->view_offs > *parent ||
          *extent > *parent - t->view_offs || address > UINT64_MAX - t->view_offs ||
          reinterpret_cast<std::uintptr_t>(t->data) != address + t->view_offs)
        return false;
    }
  }
  return true;
}
}  // namespace

ggml_tensor* Sinkhorn(ggml_context* context, ggml_tensor* mixes, ggml_tensor* scale,
                      ggml_tensor* base, const SinkhornParams& p) {
  if (!SinkhornOperands(mixes, scale, base, p)) return nullptr;
  auto* node = Custom(context, GGML_TYPE_F32, {p.streams, p.streams, mixes->ne[1], 1},
                      {mixes, scale, base}, kTagSinkhorn.data());
  static_assert(kEpsOffset + sizeof(p) <= GGML_MAX_OP_PARAMS);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &p, sizeof(p));
  return node;
}
SinkhornParams SinkhornParamsOf(const ggml_tensor* node) {
  SinkhornParams p{};
  std::memcpy(&p, reinterpret_cast<const char*>(node->op_params) + kEpsOffset, sizeof(p));
  return p;
}
std::expected<void, KernelFailure> CheckSinkhorn(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSinkhorn, 3); !checked) return checked;
  const auto p = SinkhornParamsOf(node);
  if (!SinkhornOperands(node->src[0], node->src[1], node->src[2], p) || !IsF32(node) ||
      !Shaped(node, p.streams, p.streams, node->src[0]->ne[1]))
    return Rejected("Sinkhorn positive U32 parameters and checked F32 matrix extents");
  for (const auto* t :
       std::array<const ggml_tensor*, 4>{node, node->src[0], node->src[1], node->src[2]})
    if (!Aligned(t, sizeof(float)) || !SinkhornBacking(t))
      return Rejected("Sinkhorn operands need aligned, current, contained backing");
  return CheckDense(node, {node->src[0], node->src[1], node->src[2]});
}

ggml_tensor* PleMix(ggml_context* context, ggml_tensor* residual, ggml_tensor* key_raw,
                    ggml_tensor* value, ggml_tensor* norm_key, ggml_tensor* norm_query,
                    ggml_tensor* norm_conv, ggml_tensor* conv_w,
                    std::span<ggml_tensor* const> histories, std::int64_t conv, std::int64_t dil,
                    float eps) {
  static_assert(7 + kPleOwnersMax < GGML_MAX_SRC);
  if (!residual || !key_raw || !value || !norm_key || !norm_query || !norm_conv || !conv_w ||
      histories.empty() || histories.size() > static_cast<std::size_t>(kPleOwnersMax) || conv < 2 ||
      dil < 1 || !std::isfinite(eps) || eps <= 0.0F)
    return nullptr;
  const std::int64_t width = residual->ne[0];
  const std::int64_t hc = residual->ne[1];
  const std::int64_t rows = residual->ne[2];
  const auto owners = static_cast<std::int64_t>(histories.size());
  if (width <= 0 || hc < 2 || rows <= 0 || rows % owners != 0 || residual->ne[3] != 1)
    return nullptr;
  const PleMixLayout layout{.width = width, .hc = hc, .rows = rows};
  const std::uint64_t total_bytes = layout.bytes();
  if (total_bytes == 0 || total_bytes > static_cast<std::uint64_t>(INT64_MAX)) return nullptr;
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  list[0] = residual;
  list[1] = key_raw;
  list[2] = value;
  list[3] = norm_key;
  list[4] = norm_query;
  list[5] = norm_conv;
  list[6] = conv_w;
  for (std::size_t o = 0; o < histories.size(); ++o) {
    if (!histories[o]) return nullptr;
    list[7 + o] = histories[o];
  }
  ggml_tensor* node = ggml_custom_4d(context, GGML_TYPE_I8, static_cast<std::int64_t>(total_bytes),
                                     1, 1, 1, list.data(), static_cast<int>(7 + histories.size()),
                                     &LlmpCustomTag, 1, kTagPleMix.data());
  WithInts(node, {width, hc, rows, conv, dil, owners, 0});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 24, &eps, sizeof(eps));
  return node;
}

std::expected<void, KernelFailure> CheckPleMix(const ggml_tensor* node) {
  if (!node) return Rejected("a PLE mix node");
  const std::int64_t width = LlmpOpInt(node, 0);
  const std::int64_t hc = LlmpOpInt(node, 1);
  const std::int64_t rows = LlmpOpInt(node, 2);
  const std::int64_t conv = LlmpOpInt(node, 3);
  const std::int64_t dil = LlmpOpInt(node, 4);
  const std::int64_t owners = LlmpOpInt(node, 5);
  const float eps = LlmpOpFloat(node, 6);
  if (owners < 1 || owners > kPleOwnersMax ||
      !CheckCustom(node, LlmpOp::kPleMix, static_cast<int>(7 + owners))) {
    return Rejected("a bound PLE mix node with 1 to 4 owner histories");
  }
  if (width <= 0 || width > INT32_MAX || hc < 2 || hc > INT32_MAX || rows <= 0 ||
      rows > INT32_MAX || rows % owners != 0 || conv < 2 || conv > 16 || dil < 1 || dil > 16 ||
      !std::isfinite(eps) || eps <= 0.0F)
    return Rejected("valid PLE mix dimensions, taps >= 2, dilation and positive eps");
  const std::int64_t hw = width * hc;
  const std::int64_t hist = (conv - 1) * dil;
  const ggml_tensor* res = node->src[0];
  const ggml_tensor* key = node->src[1];
  const ggml_tensor* val = node->src[2];
  const ggml_tensor* nk = node->src[3];
  const ggml_tensor* nq = node->src[4];
  const ggml_tensor* nc = node->src[5];
  const ggml_tensor* cw = node->src[6];
  if (!IsF32(res) || !Shaped(res, width, hc, rows) || !IsF32(key) || !Shaped(key, hw, rows, 1) ||
      !IsF32(val) || !Shaped(val, width, rows, 1) || !Vector(nk, hw) || !Vector(nq, hw) ||
      !Vector(nc, hw) || !IsF32(cw) || !Shaped(cw, conv, hw, 1))
    return Rejected("packed F32 PLE mix operands matching [W, hc, T]");
  const PleMixLayout layout{.width = width, .hc = hc, .rows = rows};
  if (node->type != GGML_TYPE_I8 ||
      !Shaped(node, static_cast<std::int64_t>(layout.bytes()), 1, 1) || !Aligned(node, 256))
    return Rejected("a 256-byte aligned I8 blob for PLE mix");
  if (auto checked = CheckDense(node, {res, key, val, nk, nq, nc, cw}); !checked) return checked;
  for (std::int64_t o = 0; o < owners; ++o) {
    const ggml_tensor* h = node->src[7 + o];
    if (!IsF32(h) || !Shaped(h, hist * hw, 1, 1) || !Packed(h) || !Aligned(h, 4))
      return Rejected("packed F32 PLE history state per owner");
    if (auto checked = CheckDense(node, {h}); !checked) return checked;
    for (std::int64_t p = 0; p < o; ++p) {
      if (node->src[7 + p]->data == h->data || !Disjoint(node->src[7 + p], h, false))
        return Rejected("distinct PLE history buffers across owners");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckHcCombine(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kHcCombine, 3); !checked) {
    return checked;
  }
  const ggml_tensor* res = node->src[0];
  const ggml_tensor* out = node->src[1];
  const ggml_tensor* inject = node->src[2];
  const std::int64_t width = res->ne[0];
  const std::int64_t hc = res->ne[1];
  const std::int64_t t = res->ne[2];
  if (!IsF32(node) || !IsF32(res) || !IsF32(out) || !IsF32(inject) || res->ne[3] != 1 ||
      !Shaped(node, width, hc, t) || !Shaped(out, width, t, 1) || !Shaped(inject, hc, t, 1)) {
    return Rejected("F32 streams [width, hc, t], an output [width, t] and weights [hc, t]");
  }
  if (width % 4 != 0 || !Aligned(node, 16) || !Aligned(res, 16) || !Aligned(out, 16) ||
      !Aligned(inject, sizeof(float)) || std::cmp_greater(ggml_nelements(node) / 4, kInt32Max)) {
    return Rejected("rows of whole float4s, 16-byte aligned, within the kernel's grid");
  }
  return CheckDense(node, {res, out, inject});
}

namespace {

// The norms' streams: x F32 [width, hc, t] and its weight F32 [width · hc],
// with positive extents and complete signed byte indexing.
std::expected<void, KernelFailure> CheckNormOperands(const ggml_tensor* node, const ggml_tensor* x,
                                                     const ggml_tensor* weight) {
  const std::int64_t width = x->ne[0];
  const std::int64_t hc = x->ne[1];
  const float eps = LlmpOpEps(node);
  if (!HcNormExtents(static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(hc),
                     static_cast<std::uint64_t>(x->ne[2]))) {
    return Rejected("positive HC extents within signed byte indexing");
  }
  if (!IsF32(x) || x->ne[3] != 1 || !Vector(weight, width * hc)) {
    return Rejected("F32 streams [width, hc, t] and an F32 weight [width · hc]");
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return Rejected("a finite nonnegative epsilon");
  }
  if (!Aligned(x, sizeof(float)) || !Aligned(weight, sizeof(float))) {
    return Rejected("aligned F32 operands");
  }
  return {};
}

}  // namespace

std::expected<void, KernelFailure> CheckHcNorm(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kHcNorm, 2); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weight = node->src[1];
  if (auto checked = CheckNormOperands(node, x, weight); !checked) {
    return checked;
  }
  if ((node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_BF16) ||
      !Shaped(node, x->ne[0] * x->ne[1], x->ne[2], 1) ||
      !Aligned(node, ggml_type_size(node->type))) {
    return Rejected("an aligned F32 or BF16 output [width · hc, t]");
  }
  return CheckDense(node, {x, weight});
}

std::expected<void, KernelFailure> CheckHcNormBf16In(const ggml_tensor* node) {
  if (auto checked = CheckHcNorm(node); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weight = node->src[1];
  const std::size_t out_align = node->type == GGML_TYPE_BF16 ? 8U : 16U;
  if ((x->ne[0] % 4) != 0 || x->ne[1] > 8 || x->ne[2] > std::numeric_limits<std::int32_t>::max() ||
      !Aligned(x, 8U) || !Aligned(weight, 16U) || !Aligned(node, out_align)) {
    return Rejected(
        "bf16_in HcNorm requires width%4==0, hc<=8, t<=INT32_MAX, and 8/16-byte aligned buffers");
  }
  return {};
}

ggml_tensor* SpatialChannelNorm(ggml_context* context, ggml_tensor* x, ggml_tensor* gamma,
                                float eps, float scale, bool silu) {
  ggml_tensor* node = Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]},
                             {x, gamma}, kTagSpatialChannelNorm.data());
  const std::array<float, 2> reals{eps, scale};
  const std::int32_t flag = silu ? 1 : 0;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, reals.data(), sizeof(reals));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(reals), &flag,
              sizeof(flag));
  return node;
}

ggml_tensor* GroupNorm(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                       ggml_tensor* bias, std::uint32_t groups, float eps, bool silu) {
  ggml_tensor* node = Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]},
                             {x, weight, bias}, kTagGroupNorm.data());
  const auto g = static_cast<std::int32_t>(groups);
  const std::int32_t flag = silu ? 1 : 0;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &g, sizeof(g));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(g), &eps, sizeof(eps));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(g) + sizeof(eps),
              &flag, sizeof(flag));
  return node;
}

ggml_tensor* NormRopeSections(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                              std::span<ggml_tensor* const> positions, float eps, float base,
                              bool neox, std::span<const std::uint32_t> dims, ggml_type type) {
  std::array<ggml_tensor*, GGML_MAX_SRC> args{};
  args[0] = x;
  args[1] = weight;
  const std::size_t sections = std::min({positions.size(), dims.size(), std::size_t{3}});
  for (std::size_t i = 0; i < sections; ++i) args[2 + i] = positions[i];
  ggml_tensor* node = ggml_custom_4d(context, type, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                                     args.data(), static_cast<int>(2 + sections), &LlmpCustomTag, 1,
                                     kTagNormRopeSections.data());
  const std::array<float, 2> reals{eps, base};
  std::array<std::int32_t, 5> ints{neox ? 1 : 0, static_cast<std::int32_t>(sections)};
  for (std::size_t i = 0; i < sections; ++i) ints[2 + i] = static_cast<std::int32_t>(dims[i]);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, reals.data(), sizeof(reals));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(reals), ints.data(),
              sizeof(ints));
  return node;
}

std::expected<NormRopeSectionsArgs, KernelFailure> CheckNormRopeSections(const ggml_tensor* node) {
  const std::int32_t sections = node != nullptr ? LlmpOpInt(node, 3) : 0;
  if (sections < 1 || sections > 3) {
    return Rejected("one to three rotated sections");
  }
  if (auto checked = CheckCustom(node, LlmpOp::kNormRopeSections, 2 + sections); !checked) {
    return std::unexpected(checked.error());
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weight = node->src[1];
  NormRopeSectionsArgs args{.eps = LlmpOpFloat(node, 0),
                            .base = LlmpOpFloat(node, 1),
                            .neox = LlmpOpInt(node, 2) == 1,
                            .sections = static_cast<std::size_t>(sections)};
  // RmsNormMulRope3dKernel: a block a row, a warp's lanes over a head's
  // values, a pair a thread of 256 for the head's angles (D at most 512).
  const std::int64_t dim = x->ne[0];
  const std::int64_t heads = x->ne[1];
  const std::int64_t rows = x->ne[2];
  std::int64_t covered = 0;
  for (std::int32_t i = 0; i < sections; ++i) {
    const std::int32_t d = LlmpOpInt(node, 4 + i);
    args.dims.at(static_cast<std::size_t>(i)) = d;
    covered += d;
    const ggml_tensor* pos = node->src[2 + i];
    if (d <= 0 || d % 2 != 0 || pos->type != GGML_TYPE_I32 || !Shaped(pos, rows, 1, 1) ||
        !Aligned(pos, sizeof(std::int32_t))) {
      return Rejected("even section widths, each with I32 positions [rows]");
    }
    args.positions.at(static_cast<std::size_t>(i)) = pos;
  }
  const auto float_type = [](const ggml_tensor* t) {
    return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16;
  };
  if (!float_type(x) || !float_type(node) || !ggml_are_same_shape(node, x) || x->ne[3] != 1 ||
      dim <= 0 || dim % 2 != 0 || dim > 512 || covered != dim || heads <= 0 || heads > 65535 ||
      rows <= 0 || rows > 65535 ||
      (weight->type != GGML_TYPE_F32 && weight->type != GGML_TYPE_BF16) ||
      !Shaped(weight, dim, 1, 1) || LlmpOpInt(node, 2) < 0 || LlmpOpInt(node, 2) > 1 ||
      !std::isfinite(args.eps) || !(args.eps >= 0.0f) || !std::isfinite(args.base) ||
      !(args.base > 0.0f) || !Aligned(x, ggml_type_size(x->type)) ||
      !Aligned(node, ggml_type_size(node->type)) ||
      !Aligned(weight, ggml_type_size(weight->type))) {
    return Rejected(
        "F32 or BF16 heads [D <= 512 even, heads, rows, 1] whose sections cover D, an F32 or BF16 "
        "[D] weight, a finite eps and positive base, into F32 or BF16");
  }
  std::expected<void, KernelFailure> dense;
  if (sections == 1) {
    dense = CheckDense(node, {x, weight, node->src[2]});
  } else if (sections == 2) {
    dense = CheckDense(node, {x, weight, node->src[2], node->src[3]});
  } else {
    dense = CheckDense(node, {x, weight, node->src[2], node->src[3], node->src[4]});
  }
  if (!dense) {
    return std::unexpected(dense.error());
  }
  return args;
}

ggml_tensor* AttentionMaskPack(ggml_context* context, ggml_tensor* mask, std::int64_t cells,
                               std::int64_t rows) {
  return Custom(context, GGML_TYPE_F16, {cells, rows, 1, mask->ne[3]}, {mask},
                kTagAttentionMaskPack.data());
}

std::expected<void, KernelFailure> CheckAttentionMaskPack(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kAttentionMaskPack, 1); !checked) return checked;
  const ggml_tensor* mask = node->src[0];
  // A block a packed row of a plane (one each image's: [C, R, 1, N]), 256
  // threads over its columns.
  if (!IsF32(mask) || node->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] < 1 ||
      mask->ne[3] > 65535 || node->ne[2] != 1 || node->ne[3] != mask->ne[3] ||
      mask->nb[3] % sizeof(float) != 0 || node->ne[0] < mask->ne[0] || node->ne[0] % 256 != 0 ||
      node->ne[1] < mask->ne[1] || mask->ne[0] <= 0 || mask->ne[1] <= 0 ||
      node->ne[1] > 65535LL * 1024 || std::cmp_greater(node->ne[0], kInt32Max) ||
      mask->nb[0] != sizeof(float) || !Aligned(mask, sizeof(float)) || !Aligned(node, 16)) {
    return Rejected("an F32 [C, R, 1, N] mask into F16 [a multiple of 256 >= C, >= R, 1, N]");
  }
  if (!Packed(node) || AnyEmpty({node, mask}) || !AllSane({node, mask}) ||
      !AllCurrent({node, mask}) || !Disjoint(node, mask, false))
    return Rejected("a packed result disjoint from its current mask");
  return {};
}

ggml_tensor* RopeTable(ggml_context* context, std::span<ggml_tensor* const> positions,
                       std::span<const std::uint32_t> dims, float base) {
  std::array<ggml_tensor*, GGML_MAX_SRC> args{};
  const std::size_t sections = std::min({positions.size(), dims.size(), std::size_t{3}});
  std::int64_t width = 0;
  for (std::size_t i = 0; i < sections; ++i) {
    args[i] = positions[i];
    width += static_cast<std::int64_t>(dims[i]);
  }
  ggml_tensor* node =
      ggml_custom_4d(context, GGML_TYPE_F32, 2, width / 2, positions[0]->ne[0], 1, args.data(),
                     static_cast<int>(sections), &LlmpCustomTag, 1, kTagRopeTable.data());
  std::array<std::int32_t, 4> ints{static_cast<std::int32_t>(sections)};
  for (std::size_t i = 0; i < sections; ++i) ints[1 + i] = static_cast<std::int32_t>(dims[i]);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &base, sizeof(base));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(base), ints.data(),
              sizeof(ints));
  return node;
}

std::expected<RopeTableArgs, KernelFailure> CheckRopeTable(const ggml_tensor* node) {
  const std::int32_t sections = node != nullptr ? LlmpOpInt(node, 1) : 0;
  if (sections < 1 || sections > 3) return Rejected("one to three rotated sections");
  if (auto checked = CheckCustom(node, LlmpOp::kRopeTable, sections); !checked)
    return std::unexpected(checked.error());
  RopeTableArgs args{.base = LlmpOpFloat(node, 0), .sections = static_cast<std::size_t>(sections)};
  const std::int64_t rows = node->ne[2];
  std::int64_t width = 0;
  for (std::int32_t i = 0; i < sections; ++i) {
    const std::int32_t d = LlmpOpInt(node, 2 + i);
    const ggml_tensor* pos = node->src[i];
    if (d <= 0 || d % 2 != 0 || pos->type != GGML_TYPE_I32 || !Shaped(pos, rows, 1, 1) ||
        !Aligned(pos, sizeof(std::int32_t)))
      return Rejected("even section widths, each with I32 positions [rows]");
    args.dims.at(static_cast<std::size_t>(i)) = d;
    args.positions.at(static_cast<std::size_t>(i)) = pos;
    width += d;
  }
  if (!IsF32(node) || node->ne[0] != 2 || node->ne[1] * 2 != width || width > 512 ||
      node->ne[3] != 1 || rows <= 0 || std::cmp_greater(rows, kInt32Max) ||
      !std::isfinite(args.base) || !(args.base > 0.0f) || !Aligned(node, 8))
    return Rejected("an F32 [2, D / 2, R] table of D at most 512 and a positive base");
  std::expected<void, KernelFailure> dense;
  if (sections == 1) {
    dense = CheckDense(node, {node->src[0]});
  } else if (sections == 2) {
    dense = CheckDense(node, {node->src[0], node->src[1]});
  } else {
    dense = CheckDense(node, {node->src[0], node->src[1], node->src[2]});
  }
  if (!dense) return std::unexpected(dense.error());
  return args;
}

ggml_tensor* QkAttention(ggml_context* context, ggml_tensor* q, ggml_tensor* wq, ggml_tensor* k,
                         ggml_tensor* v, ggml_tensor* mask, ggml_tensor* table, float eps,
                         float scale, ggml_type type) {
  ggml_tensor* node = Custom(context, type, {q->ne[0], q->ne[1], 1, 1}, {q, wq, k, v, mask, table},
                             kTagQkAttention.data());
  const std::array<float, 2> reals{eps, scale};
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, reals.data(), sizeof(reals));
  return node;
}

std::expected<void, KernelFailure> CheckQkAttention(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQkAttention, 6); !checked) return checked;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* wq = node->src[1];
  const ggml_tensor* k = node->src[2];
  const ggml_tensor* v = node->src[3];
  const ggml_tensor* mask = node->src[4];
  const ggml_tensor* table = node->src[5];
  // Several images: the mask's planes (N), each image's R rows the
  // query's rows [N · R] over them.
  const std::int64_t total = q->ne[1];
  const std::int64_t images = mask->ne[3];
  const std::int64_t rows = images > 0 ? total / images : 0;
  const auto bf16 = [](const ggml_tensor* t) { return t->type == GGML_TYPE_BF16; };
  // FlashForwardBf16RowMajorKernel: D 128, a block of 128 query rows a
  // head (and image), its keys in tiles of 64 the mask's columns cover.
  const bool wide_weight = IsF32(wq);
  if (!bf16(q) || (!bf16(wq) && !wide_weight) || !bf16(k) || !bf16(v) ||
      mask->type != GGML_TYPE_F16 || !IsF32(table) ||
      (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_BF16) || q->ne[0] % 128 != 0 ||
      k->ne[0] % 128 != 0 || !ggml_are_same_shape(k, v) || k->ne[1] != total || q->ne[2] != 1 ||
      q->ne[3] != 1 || k->ne[2] != 1 || k->ne[3] != 1 || (q->ne[0] / 128) % (k->ne[0] / 128) != 0 ||
      q->ne[0] / 128 > 65535 || !Shaped(wq, 128, 1, 1) || !Shaped(table, 2, 64, total) ||
      images < 1 || images > 65535 || total % images != 0 ||
      mask->ne[0] < ((rows + 255) / 256) * 256 || mask->ne[1] < rows || mask->ne[2] != 1 ||
      !ggml_are_same_shape(node, q) || rows <= 0 || std::cmp_greater(total, kInt32Max) ||
      !std::isfinite(LlmpOpFloat(node, 0)) || !(LlmpOpFloat(node, 0) >= 0.0f) ||
      !std::isfinite(LlmpOpFloat(node, 1)) || !Aligned(q, 16) || !Aligned(k, 16) ||
      !Aligned(v, 16) || !Aligned(wq, wide_weight ? 8 : 4) || !Aligned(mask, 16) ||
      !Aligned(table, 8) || !Aligned(node, 16))
    return Rejected(
        "BF16 q [128 H, N R], k and v [128 Hk, N R], a BF16 or F32 [128] weight, a packed F16 "
        "mask [cells, >= R, 1, N] and an F32 [2, 64, N R] table into F32 or BF16 [128 H, N R]");
  return CheckDense(node, {q, wq, k, v, mask, table});
}

ggml_tensor* LayerNormModulateSplit(ggml_context* context, ggml_tensor* x, ggml_tensor* a,
                                    ggml_tensor* b, float eps, std::int64_t split, ggml_type type) {
  ggml_tensor* node = Custom(context, type, {x->ne[0], x->ne[1], x->ne[2], 1}, {x, a, b},
                             kTagLayerNormModulateSplit.data());
  const auto at = static_cast<std::int32_t>(split);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &eps, sizeof(eps));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(eps), &at, sizeof(at));
  return node;
}

namespace {
// `joined`: the joined pass's, whose norm reads its sum (F32 or BF16) from
// registers.
std::expected<void, KernelFailure> CheckModulateOperands(const ggml_tensor* node, bool joined) {
  if (auto checked = CheckCustom(node, LlmpOp::kLayerNormModulateSplit, 3); !checked)
    return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* a = node->src[1];
  const ggml_tensor* b = node->src[2];
  // Rows [C, R] or several images' [C, R, N], each image's split alike.
  const std::int64_t cols = x->ne[0];
  const std::int64_t rows = x->ne[1];
  const std::int64_t images = x->ne[2];
  const std::int32_t split = LlmpOpInt(node, 1);
  const float eps = LlmpOpFloat(node, 0);
  // A row a block of 256 threads; up to 8192 values cached in shared memory.
  if ((!IsF32(x) && (!joined || x->type != GGML_TYPE_BF16)) || !Vector(a, cols) ||
      !Vector(b, cols) || (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_BF16) ||
      images <= 0 || x->ne[3] != 1 || !ggml_are_same_shape(node, x) || cols <= 0 || cols > 65536 ||
      rows <= 0 || std::cmp_greater(rows * images, kInt32Max) || split < 0 || split > rows ||
      !std::isfinite(eps) || !(eps >= 0.0f) || !Aligned(x, IsF32(x) ? 4 : 2) || !Aligned(a, 4) ||
      !Aligned(b, 4) || !Aligned(node, 4))
    return Rejected("F32 rows [C, R, N], two F32 [C] vectors split within R, into F32 or BF16");
  return CheckDense(node, {x, a, b});
}
}  // namespace

std::expected<void, KernelFailure> CheckLayerNormModulateSplit(const ggml_tensor* node) {
  return CheckModulateOperands(node, false);
}

ggml_tensor* GatedResidualSplit(ggml_context* context, ggml_tensor* carry, ggml_tensor* branch,
                                ggml_tensor* a, ggml_tensor* b, std::int64_t split,
                                ggml_type type) {
  ggml_tensor* node = Custom(context, type, {carry->ne[0], carry->ne[1], carry->ne[2], 1},
                             {carry, branch, a, b}, kTagGatedResidualSplit.data());
  const auto at = static_cast<std::int32_t>(split);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 4, &at, sizeof(at));
  return node;
}

namespace {
// A gated residual's operands: F32 or BF16 carry and branch, F32 gates, an
// F32 sum (`bf16_sum`: or BF16, the joined pass's), in place over a carry
// of its type only.
std::expected<void, KernelFailure> CheckGatedOperands(const ggml_tensor* node, bool bf16_sum) {
  if (auto checked = CheckCustom(node, LlmpOp::kGatedResidualSplit, 4); !checked) return checked;
  const ggml_tensor* carry = node->src[0];
  const ggml_tensor* branch = node->src[1];
  const ggml_tensor* a = node->src[2];
  const ggml_tensor* b = node->src[3];
  // Rows [C, R] or several images' [C, R, N], each image's split alike.
  const std::int64_t cols = carry->ne[0];
  const std::int64_t rows = carry->ne[1];
  const std::int64_t images = carry->ne[2];
  const std::int32_t split = LlmpOpInt(node, 1);
  const auto float_type = [](const ggml_tensor* t) {
    return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16;
  };
  if (!float_type(carry) || !float_type(branch) ||
      (!IsF32(node) && (!bf16_sum || node->type != GGML_TYPE_BF16)) || !Vector(a, cols) ||
      !Vector(b, cols) || !ggml_are_same_shape(carry, branch) ||
      !ggml_are_same_shape(node, carry) || images <= 0 || carry->ne[3] != 1 || cols <= 0 ||
      rows <= 0 || std::cmp_greater(cols * rows * images, kInt32Max) || split < 0 || split > rows ||
      !Aligned(carry, 2) || !Aligned(branch, 2) || !Aligned(a, 4) || !Aligned(b, 4) ||
      !Aligned(node, 2))
    return Rejected("F32 or BF16 rows [C, R, N] and branch, two F32 [C] gates into F32");
  if (!Packed(node) || AnyEmpty({node, carry, branch, a, b}) ||
      !AllSane({node, carry, branch, a, b}) || !AllCurrent({node, carry, branch, a, b}) ||
      !Disjoint(node, carry, carry->type == node->type) || !Disjoint(node, branch, false) ||
      !Disjoint(node, a, false) || !Disjoint(node, b, false) || !Packed(carry) || !Packed(branch))
    return Rejected("packed operands, the result disjoint from all but a carry of its type");
  return {};
}
}  // namespace

std::expected<void, KernelFailure> CheckGatedResidualSplit(const ggml_tensor* node) {
  return CheckGatedOperands(node, false);
}

void MarkJoined(ggml_tensor* modulated) {
  const std::int32_t joined = 1;
  std::memcpy(reinterpret_cast<char*>(modulated->op_params) + kEpsOffset + 8, &joined,
              sizeof(joined));
}

bool Joined(const ggml_tensor* residual, const ggml_tensor* modulated) {
  return residual != nullptr && modulated != nullptr &&
         LlmpOpOf(residual) == LlmpOp::kGatedResidualSplit &&
         LlmpOpOf(modulated) == LlmpOp::kLayerNormModulateSplit && LlmpOpInt(modulated, 2) == 1 &&
         modulated->src[0] == residual;
}

std::expected<void, KernelFailure> CheckGatedResidualModulateSplit(const ggml_tensor* residual,
                                                                   const ggml_tensor* modulated) {
  if (!Joined(residual, modulated))
    return Rejected("a gated residual and the modulation of it marked joined");
  if (auto checked = CheckGatedOperands(residual, true); !checked) return checked;
  if (auto checked = CheckModulateOperands(modulated, true); !checked) return checked;
  // A BF16 sum: the norm reads it from registers or shared memory (at most
  // 8192 columns), never rounded back.
  if (residual->type == GGML_TYPE_BF16 && residual->ne[0] > 8192)
    return Rejected("a BF16 sum of at most 8192 columns");
  // One split; the modulation written apart from every operand the pass
  // still reads (the residual's own sum it reads back from registers or
  // shared memory, never from its output).
  if (LlmpOpInt(residual, 1) != LlmpOpInt(modulated, 1) || !Packed(modulated) ||
      !Disjoint(modulated, residual, false) || !Disjoint(modulated, residual->src[0], false) ||
      !Disjoint(modulated, residual->src[1], false) ||
      !Disjoint(modulated, residual->src[2], false) ||
      !Disjoint(modulated, residual->src[3], false))
    return Rejected("one split, the modulation apart from the residual and its operands");
  if (!Disjoint(residual, modulated->src[1], false) ||
      !Disjoint(residual, modulated->src[2], false))
    return Rejected("residual output overlaps live modulation vectors");
  return {};
}

ggml_tensor* DupUpAdd(ggml_context* context, ggml_tensor* x, ggml_tensor* shortcut,
                      std::int64_t factor_t) {
  ggml_tensor* node = Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]},
                             {x, shortcut}, kTagDupUpAdd.data());
  const auto ft = static_cast<std::int32_t>(factor_t);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &ft, sizeof(ft));
  return node;
}

std::expected<void, KernelFailure> CheckDupUpAdd(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDupUpAdd, 2); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* sc = node->src[1];
  const std::int32_t ft = LlmpOpInt(node, 0);
  // DupUpAddF32Kernel: an output element a thread over int extents; the
  // virtual channels (Co · ft · 4) a whole number of each input channel's
  // repeats.
  if (!IsF32(x) || !IsF32(sc) || !IsF32(node) || !ggml_are_same_shape(node, x) || x->ne[3] != 1 ||
      sc->ne[3] != 1 || ft < 1 || ft > 2 || sc->ne[0] <= 0 || sc->ne[1] <= 0 || sc->ne[2] <= 0 ||
      x->ne[0] != 2 * sc->ne[0] || x->ne[1] != 2 * sc->ne[1] || x->ne[2] <= 0 ||
      (x->ne[2] * ft * 4) % sc->ne[2] != 0 || std::cmp_greater(ggml_nelements(node), kInt32Max) ||
      !Aligned(x, 4) || !Aligned(sc, 4) || !Aligned(node, 4))
    return Rejected("F32 [2W, 2H, Co, 1] and a shortcut [W, H, Ci, 1] whose repeats divide");
  // In place over x (an element read and written by one thread), never
  // over the shortcut.
  if (!Packed(node) || !Packed(x) || !Packed(sc) || AnyEmpty({node, x, sc}) ||
      !AllSane({node, x, sc}) || !AllCurrent({node, x, sc}) || !Disjoint(node, x, true) ||
      !Disjoint(node, sc, false))
    return Rejected("packed operands, the result disjoint from the shortcut");
  return {};
}

ggml_tensor* RelativeWindowAttn(ggml_context* context, ggml_tensor* q, ggml_tensor* k,
                                ggml_tensor* v, ggml_tensor* rel, std::uint32_t window,
                                float softcap) {
  ggml_tensor* node = Custom(context, GGML_TYPE_F32, {q->ne[0], q->ne[1], q->ne[2], q->ne[3]},
                             {q, k, v, rel}, kTagRelativeWindowAttn.data());
  const auto win = static_cast<std::int32_t>(window);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &win, sizeof(win));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + sizeof(win), &softcap,
              sizeof(softcap));
  return node;
}

std::expected<void, KernelFailure> CheckRelativeWindowAttn(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kRelativeWindowAttn, 4); !checked) return checked;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* rel = node->src[3];
  const std::int32_t window = LlmpOpInt(node, 0);
  const float softcap = LlmpOpFloat(node, 1);
  if (!IsF32(q) || !IsF32(k) || !IsF32(v) || !IsF32(rel) || !IsF32(node) ||
      !ggml_are_same_shape(node, q) || !ggml_are_same_shape(k, q) || !ggml_are_same_shape(v, q) ||
      q->ne[0] <= 0 || q->ne[1] <= 0 || q->ne[2] <= 0 || q->ne[3] != 1 || rel->ne[0] != q->ne[0] ||
      rel->ne[1] <= window || rel->ne[2] != q->ne[2] || rel->ne[3] != 1 || window < 1 ||
      !std::isfinite(softcap) || softcap < 0.0f || std::cmp_greater(q->ne[0], kInt32Max) ||
      std::cmp_greater(q->ne[1], kInt32Max) || std::cmp_greater(q->ne[2], kInt32Max) ||
      std::cmp_greater(rel->ne[1], kInt32Max) || !Aligned(q, 4) || !Aligned(k, 4) ||
      !Aligned(v, 4) || !Aligned(rel, 4) || !Aligned(node, 4))
    return Rejected("F32 [D, T, H, 1] Q/K/V and [D, R > window, H, 1] rel with positive window");
  if (!Packed(node) || !Packed(q) || !Packed(k) || !Packed(v) || !Packed(rel) ||
      AnyEmpty({node, q, k, v, rel}) || !AllSane({node, q, k, v, rel}) ||
      !AllCurrent({node, q, k, v, rel}) || !Disjoint(node, q, false) || !Disjoint(node, k, false) ||
      !Disjoint(node, v, false) || !Disjoint(node, rel, false))
    return Rejected("packed operands disjoint from output");
  return {};
}

ggml_tensor* Conv1x1(ggml_context* context, ggml_tensor* kernel, ggml_tensor* x,
                     ggml_tensor* bias) {
  return Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], kernel->ne[3], x->ne[3]},
                {kernel, x, bias}, kTagConv1x1.data());
}

ggml_tensor* Conv2dStrided(ggml_context* context, ggml_tensor* kernel, ggml_tensor* x,
                           ggml_tensor* bias, std::int64_t stride, std::int64_t padding,
                           std::int64_t dilation) {
  if (kernel == nullptr || x == nullptr || stride <= 0 || padding < 0 || dilation <= 0 ||
      kernel->ne[0] <= 0 || kernel->ne[1] <= 0 || x->ne[0] <= 0 || x->ne[1] <= 0)
    return nullptr;
  const auto output_extent = [stride, padding, dilation](std::int64_t input,
                                                         std::int64_t kernel_size) {
    std::int64_t padded = 0;
    std::int64_t effective = 0;
    if (__builtin_mul_overflow(padding, std::int64_t{2}, &padded) ||
        __builtin_add_overflow(input, padded, &padded) ||
        __builtin_mul_overflow(kernel_size - 1, dilation, &effective) ||
        __builtin_add_overflow(effective, std::int64_t{1}, &effective) || padded < effective)
      return std::int64_t{0};
    return ((padded - effective) / stride) + 1;
  };
  const auto ow = output_extent(x->ne[0], kernel->ne[0]);
  const auto oh = output_extent(x->ne[1], kernel->ne[1]);
  if (ow <= 0 || oh <= 0) return nullptr;
  return WithInts(Custom(context, GGML_TYPE_F32, {ow, oh, kernel->ne[3], x->ne[3]},
                         {kernel, x, bias}, kTagConv2dStrided.data()),
                  {stride, padding, dilation});
}

namespace {
bool PackedConv(const ggml_tensor* tensor) {
  if (tensor == nullptr || (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_BF16))
    return false;
  std::uint64_t stride = ggml_type_size(tensor->type);
  for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
    if (tensor->ne[axis] <= 0 || tensor->nb[axis] != stride ||
        __builtin_mul_overflow(stride, static_cast<std::uint64_t>(tensor->ne[axis]), &stride))
      return false;
  }
  return true;
}

bool WithinRoot(const ggml_tensor* tensor) {
  if (tensor == nullptr || !Bound(tensor) || !AllSane({tensor})) return false;
  const ggml_tensor* slow = tensor;
  const ggml_tensor* fast = tensor;
  do {
    slow = slow->view_src;
    fast = fast != nullptr && fast->view_src != nullptr ? fast->view_src->view_src : nullptr;
    if (slow != nullptr && slow == fast) return false;
  } while (slow != nullptr && fast != nullptr);
  const ggml_tensor* root = tensor;
  for (const ggml_tensor* view = tensor; view->view_src != nullptr; view = view->view_src) {
    const auto parent_begin = reinterpret_cast<std::uintptr_t>(view->view_src->data);
    std::uintptr_t expected = 0;
    if (view->view_src->data == nullptr ||
        __builtin_add_overflow(parent_begin, static_cast<std::uintptr_t>(view->view_offs),
                               &expected) ||
        expected != reinterpret_cast<std::uintptr_t>(view->data))
      return false;
    root = view->view_src;
  }
  const auto tensor_size = detail::Extent(tensor);
  const auto root_size = detail::Extent(root);
  if (!tensor_size || !root_size) return false;
  const auto begin = reinterpret_cast<std::uintptr_t>(tensor->data);
  const auto root_begin = reinterpret_cast<std::uintptr_t>(root->data);
  std::uintptr_t end = 0;
  std::uintptr_t root_end = 0;
  return !__builtin_add_overflow(begin, static_cast<std::uintptr_t>(*tensor_size), &end) &&
         !__builtin_add_overflow(root_begin, static_cast<std::uintptr_t>(*root_size), &root_end) &&
         begin >= root_begin && end <= root_end;
}

const ggml_tensor* RootOf(const ggml_tensor* tensor) {
  while (tensor->view_src != nullptr) tensor = tensor->view_src;
  return tensor;
}
}  // namespace

std::expected<void, KernelFailure> CheckConv2dStrided(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kConv2dStrided, 3); !checked) return checked;
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const ggml_tensor* bias = node->src[2];
  const auto stride = LlmpOpInt(node, 0);
  const auto padding = LlmpOpInt(node, 1);
  const auto dilation = LlmpOpInt(node, 2);
  const bool w_f32 = w->type == GGML_TYPE_F32;
  const bool w_bf16 = w->type == GGML_TYPE_BF16;
  const bool b_f32 = bias->type == GGML_TYPE_F32;
  const bool b_bf16 = bias->type == GGML_TYPE_BF16;
  if ((!w_f32 && !w_bf16) || (!b_f32 && !b_bf16) || !IsF32(x) || !IsF32(node) || stride <= 0 ||
      padding < 0 || dilation <= 0 ||
      !std::ranges::all_of(
          w->ne, [](auto v) { return v > 0; }) ||
      !std::ranges::all_of(
          x->ne, [](auto v) { return v > 0; }) ||
      x->ne[2] != w->ne[2] || bias->ne[0] != w->ne[3] || bias->ne[1] != 1 || bias->ne[2] != 1 ||
      bias->ne[3] != 1 || node->ne[2] != w->ne[3] || node->ne[3] != x->ne[3])
    return Rejected("spatial fallback needs F32 activations and F32/BF16 strided weights and bias");
  const auto output_extent = [stride, padding, dilation](std::int64_t input,
                                                         std::int64_t kernel_size) {
    std::int64_t padded = 0;
    std::int64_t effective = 0;
    if (__builtin_mul_overflow(static_cast<std::int64_t>(padding), std::int64_t{2}, &padded) ||
        __builtin_add_overflow(input, padded, &padded) ||
        __builtin_mul_overflow(kernel_size - 1, static_cast<std::int64_t>(dilation), &effective) ||
        __builtin_add_overflow(effective, std::int64_t{1}, &effective) || padded < effective)
      return std::int64_t{0};
    return ((padded - effective) / stride) + 1;
  };
  const auto ow = output_extent(x->ne[0], w->ne[0]);
  const auto oh = output_extent(x->ne[1], w->ne[1]);
  const auto output_count = detail::Product({node->ne[0], node->ne[1], node->ne[2], node->ne[3]});
  std::int64_t max_x = 0;
  std::int64_t max_y = 0;
  std::int64_t kernel_x = 0;
  std::int64_t kernel_y = 0;
  if (ow == 0 || oh == 0 || node->ne[0] != ow || node->ne[1] != oh || !output_count ||
      *output_count > static_cast<std::uint64_t>(kInt32Max) ||
      __builtin_mul_overflow(ow - 1, static_cast<std::int64_t>(stride), &max_x) ||
      __builtin_mul_overflow(oh - 1, static_cast<std::int64_t>(stride), &max_y) ||
      __builtin_mul_overflow(w->ne[0] - 1, static_cast<std::int64_t>(dilation), &kernel_x) ||
      __builtin_mul_overflow(w->ne[1] - 1, static_cast<std::int64_t>(dilation), &kernel_y) ||
      __builtin_add_overflow(max_x, kernel_x, &max_x) ||
      __builtin_add_overflow(max_y, kernel_y, &max_y) ||
      std::ranges::any_of(w->ne, [](auto v) { return std::cmp_greater(v, kInt32Max); }) ||
      std::ranges::any_of(x->ne, [](auto v) { return std::cmp_greater(v, kInt32Max); }) ||
      !WithinRoot(w) || !WithinRoot(x) || !WithinRoot(bias) || !WithinRoot(node) ||
      !PackedConv(x) || !PackedConv(bias) || !PackedConv(node) || !detail::ElementStrides(w) ||
      w->nb[0] != ggml_type_size(w->type) || !Aligned(w, ggml_type_size(w->type)) ||
      !Aligned(x, 4) || !Aligned(bias, ggml_type_size(bias->type)) || !Aligned(node, 4) ||
      !Disjoint(node, RootOf(w), false) || !Disjoint(node, x, false) ||
      !Disjoint(node, RootOf(bias), false) || std::cmp_greater(ggml_nelements(node), kInt32Max) ||
      ggml_nbytes(node) > kInt32Max - 256)
    return Rejected("spatial fallback geometry, source view, alignment or output bounds differ");
  return {};
}

// ---------------------------------------------------------------- media (I1)

namespace {
bool MediaWeight(const ggml_tensor* t) {
  return t != nullptr &&
         (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) &&
         Bound(t) && AllSane({t}) && !AnyEmpty({t}) && detail::ElementStrides(t) &&
         Aligned(t, ggml_type_size(t->type)) && detail::Current(t) &&
         detail::Span(t) <= static_cast<std::uint64_t>(kInt32Max);
}
bool MediaF32(const ggml_tensor* t) {
  return IsF32(t) && Bound(t) && AllSane({t}) && !AnyEmpty({t}) && Packed(t) && Aligned(t, 4) &&
         detail::Current(t) && std::cmp_less_equal(ggml_nelements(t), kInt32Max);
}
bool Int32Extents(const ggml_tensor* t) {
  return std::ranges::all_of(t->ne,
                             [](auto v) { return v > 0 && std::cmp_less_equal(v, kInt32Max); });
}
// Shared by both convolutions: the bias (absent, or a vector per output
// channel), the activation and output packed F32, the result disjoint.
std::expected<void, KernelFailure> CheckMediaConv(const ggml_tensor* node, int arguments,
                                                  std::int64_t out_channels) {
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const ggml_tensor* bias = arguments > 2 ? node->src[2] : nullptr;
  if (!MediaWeight(w) || !MediaF32(x) || !MediaF32(node) || !Int32Extents(w) || !Int32Extents(x) ||
      !Int32Extents(node) || x->ne[3] != 1 || node->ne[3] != 1 || w->ne[3] != 1 ||
      node->ne[1] != out_channels || node->ne[2] != x->ne[2])
    return Rejected("a 1-D convolution over packed F32 [T, C, N] with F32/F16/BF16 weights");
  if (bias != nullptr && (!MediaWeight(bias) || bias->ne[0] != out_channels || bias->ne[1] != 1 ||
                          bias->ne[2] != 1 || bias->ne[3] != 1))
    return Rejected("a 1-D convolution's bias is a vector per output channel");
  if (!Disjoint(node, RootOf(w), false) || !Disjoint(node, x, false) ||
      (bias != nullptr && !Disjoint(node, RootOf(bias), false)))
    return Rejected("a 1-D convolution's result overlaps an operand");
  return {};
}
}  // namespace

ggml_tensor* Conv1dDirect(ggml_context* context, ggml_tensor* kernel, ggml_tensor* x,
                          ggml_tensor* bias, std::int64_t stride, std::int64_t padding,
                          std::int64_t dilation, std::int64_t groups, bool gemm) {
  char* tag = gemm ? kTagConv1dGemm.data() : kTagConv1dDirect.data();
  if (kernel == nullptr || x == nullptr || stride <= 0 || padding < 0 || dilation <= 0 ||
      groups <= 0 || kernel->ne[0] <= 0)
    return nullptr;
  std::int64_t span = 0;
  std::int64_t padded = 0;
  if (__builtin_mul_overflow(kernel->ne[0] - 1, dilation, &span) ||
      __builtin_add_overflow(span, std::int64_t{1}, &span) ||
      __builtin_mul_overflow(padding, std::int64_t{2}, &padded) ||
      __builtin_add_overflow(padded, x->ne[0], &padded) || padded < span)
    return nullptr;
  ggml_tensor* node =
      bias != nullptr
          ? Custom(context, GGML_TYPE_F32,
                   {((padded - span) / stride) + 1, kernel->ne[2], x->ne[2], 1}, {kernel, x, bias},
                   tag)
          : Custom(context, GGML_TYPE_F32,
                   {((padded - span) / stride) + 1, kernel->ne[2], x->ne[2], 1}, {kernel, x}, tag);
  return WithInts(node, {stride, padding, dilation, groups});
}

namespace {
std::expected<void, KernelFailure> CheckConv1dAs(const ggml_tensor* node, LlmpOp op) {
  const int arguments = node != nullptr && node->src[2] != nullptr ? 3 : 2;
  if (auto checked = CheckCustom(node, op, arguments); !checked) return checked;
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const std::int64_t stride = LlmpOpInt(node, 0);
  const std::int64_t padding = LlmpOpInt(node, 1);
  const std::int64_t dilation = LlmpOpInt(node, 2);
  const std::int64_t groups = LlmpOpInt(node, 3);
  if (stride <= 0 || padding < 0 || dilation <= 0 || groups <= 0)
    return Rejected("a 1-D convolution's stride, padding, dilation and groups");
  if (auto checked = CheckMediaConv(node, arguments, w->ne[2]); !checked) return checked;
  if (x->ne[1] % groups != 0 || w->ne[2] % groups != 0 || w->ne[1] * groups != x->ne[1])
    return Rejected("a 1-D convolution's groups divide its channels");
  constexpr auto kMax = static_cast<std::int64_t>(kInt32Max);
  std::int64_t span = 0;
  std::int64_t padded = 0;
  if (__builtin_mul_overflow(w->ne[0] - 1, dilation, &span) || span >= kMax ||
      __builtin_add_overflow(x->ne[0], 2 * padding, &padded) || padded > kMax ||
      padded < span + 1 || node->ne[0] != ((padded - span - 1) / stride) + 1 ||
      (node->ne[0] - 1) > (kMax - span) / stride)
    return Rejected("a 1-D convolution's output length or index range differ");
  return {};
}
}  // namespace

std::expected<void, KernelFailure> CheckConv1dDirect(const ggml_tensor* node) {
  return CheckConv1dAs(node, LlmpOp::kConv1dDirect);
}
std::expected<void, KernelFailure> CheckConv1dGemm(const ggml_tensor* node) {
  if (auto checked = CheckConv1dAs(node, LlmpOp::kConv1dGemm); !checked) return checked;
  // The launch grid is (time tiles, ceil(ocg / 64), n * groups); y and z cap at 65535.
  const std::int64_t groups = LlmpOpInt(node, 3);
  if (node->src[1]->ne[2] > 65535 / groups || ((node->src[0]->ne[2] / groups) + 63) / 64 > 65535)
    return Rejected(
        "a GEMM 1-D convolution's batch times groups or output-channel tiles past the grid limit");
  return {};
}

ggml_tensor* ConvTranspose1dDirect(ggml_context* context, ggml_tensor* kernel, ggml_tensor* x,
                                   ggml_tensor* bias, std::int64_t stride, std::int64_t padding,
                                   std::int64_t output_padding, std::int64_t dilation,
                                   std::int64_t groups, bool gemm) {
  char* tag = gemm ? kTagConvTranspose1dGemm.data() : kTagConvTranspose1d.data();
  if (kernel == nullptr || x == nullptr || stride <= 0 || padding < 0 || output_padding < 0 ||
      dilation <= 0 || groups <= 0 || kernel->ne[0] <= 0 || x->ne[0] <= 0)
    return nullptr;
  std::int64_t full = 0;
  std::int64_t taps = 0;
  if (__builtin_mul_overflow(x->ne[0] - 1, stride, &full) ||
      __builtin_mul_overflow(kernel->ne[0] - 1, dilation, &taps) ||
      __builtin_add_overflow(full, taps + output_padding + 1, &full) || full <= 2 * padding)
    return nullptr;
  const std::int64_t oc = kernel->ne[1] * groups;
  ggml_tensor* node = bias != nullptr
                          ? Custom(context, GGML_TYPE_F32, {full - (2 * padding), oc, x->ne[2], 1},
                                   {kernel, x, bias}, tag)
                          : Custom(context, GGML_TYPE_F32, {full - (2 * padding), oc, x->ne[2], 1},
                                   {kernel, x}, tag);
  return WithInts(node, {stride, padding, output_padding, dilation, groups});
}

namespace {
std::expected<void, KernelFailure> CheckConvTranspose1dAs(const ggml_tensor* node, LlmpOp op) {
  const int arguments = node != nullptr && node->src[2] != nullptr ? 3 : 2;
  if (auto checked = CheckCustom(node, op, arguments); !checked) return checked;
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const std::int64_t stride = LlmpOpInt(node, 0);
  const std::int64_t padding = LlmpOpInt(node, 1);
  const std::int64_t output_padding = LlmpOpInt(node, 2);
  const std::int64_t dilation = LlmpOpInt(node, 3);
  const std::int64_t groups = LlmpOpInt(node, 4);
  if (stride <= 0 || padding < 0 || output_padding < 0 || dilation <= 0 || groups <= 0 ||
      output_padding >= std::max(stride, dilation))
    return Rejected("a transposed 1-D convolution's stride, paddings, dilation and groups");
  if (std::cmp_greater(w->ne[1] * groups, kInt32Max))
    return Rejected("a transposed 1-D convolution's output channels");
  if (auto checked = CheckMediaConv(node, arguments, w->ne[1] * groups); !checked) return checked;
  if (w->ne[2] != x->ne[1] || x->ne[1] % groups != 0)
    return Rejected("a transposed 1-D convolution's groups divide its input channels");
  std::int64_t full = 0;
  std::int64_t taps = 0;
  if (__builtin_mul_overflow(x->ne[0] - 1, stride, &full) ||
      __builtin_mul_overflow(w->ne[0] - 1, dilation, &taps) ||
      __builtin_add_overflow(full, taps + output_padding + 1, &full) ||
      std::cmp_greater(full, kInt32Max) || node->ne[0] != full - (2 * padding))
    return Rejected("a transposed 1-D convolution's output length differs");
  return {};
}
}  // namespace

std::expected<void, KernelFailure> CheckConvTranspose1d(const ggml_tensor* node) {
  return CheckConvTranspose1dAs(node, LlmpOp::kConvTranspose1d);
}
std::expected<void, KernelFailure> CheckConvTranspose1dGemm(const ggml_tensor* node) {
  if (auto checked = CheckConvTranspose1dAs(node, LlmpOp::kConvTranspose1dGemm); !checked)
    return checked;
  if (node->src[0]->ne[0] > kConvGemmMaxTaps || LlmpOpInt(node, 0) > kConvGemmMaxTaps)
    return Rejected("a polyphase transposed 1-D convolution's taps or stride past its table");
  // The launch grid is (time tiles, ceil(ocg / 64), n * groups * stride); y and z cap at 65535.
  const std::int64_t groups = LlmpOpInt(node, 4);
  const std::int64_t stride = LlmpOpInt(node, 0);
  if (node->src[1]->ne[2] > 65535 / (groups * stride) || (node->src[0]->ne[1] + 63) / 64 > 65535)
    return Rejected(
        "a polyphase transposed 1-D convolution's batch times groups times stride or "
        "output-channel tiles past the grid limit");
  return {};
}

ggml_tensor* Lstm(ggml_context* context, ggml_tensor* xp, ggml_tensor* w_hh, ggml_tensor* h0,
                  ggml_tensor* c0, bool reverse) {
  if (xp == nullptr || w_hh == nullptr || (h0 == nullptr) != (c0 == nullptr)) return nullptr;
  ggml_tensor* node = h0 != nullptr
                          ? Custom(context, GGML_TYPE_F32, {w_hh->ne[0], xp->ne[1], xp->ne[2], 1},
                                   {xp, w_hh, h0, c0}, kTagLstm.data())
                          : Custom(context, GGML_TYPE_F32, {w_hh->ne[0], xp->ne[1], xp->ne[2], 1},
                                   {xp, w_hh}, kTagLstm.data());
  return WithInts(node, {reverse ? 1 : 0});
}

std::expected<void, KernelFailure> CheckLstm(const ggml_tensor* node) {
  const int arguments = node != nullptr && node->src[2] != nullptr ? 4 : 2;
  if (auto checked = CheckCustom(node, LlmpOp::kLstm, arguments); !checked) return checked;
  const ggml_tensor* xp = node->src[0];
  const ggml_tensor* w = node->src[1];
  const std::int64_t h = w->ne[0];
  const std::int32_t reverse = LlmpOpInt(node, 0);
  if (reverse != 0 && reverse != 1) return Rejected("an LSTM's direction");
  if (!IsF32(xp) || !Bound(xp) || !AllSane({xp}) || AnyEmpty({xp}) || xp->nb[0] != 4 ||
      !detail::ElementStrides(xp) || !Aligned(xp, 4) || !detail::Current(xp) ||
      detail::Span(xp) > static_cast<std::uint64_t>(kInt32Max) || !MediaWeight(w) ||
      !MediaF32(node) || h <= 0 || h > 2048 || w->ne[1] != 4 * h || w->ne[2] != 1 ||
      w->ne[3] != 1 || xp->ne[0] != 4 * h || xp->ne[3] != 1 || node->ne[0] != h ||
      node->ne[1] != xp->ne[1] || node->ne[2] != xp->ne[2] || node->ne[3] != 1 || xp->ne[2] > 65535)
    return Rejected("an LSTM over F32 [4H, T, B] gates and an [H, 4H] recurrence, H <= 2048");
  for (int i = 2; i < arguments; ++i) {
    const ggml_tensor* s = node->src[i];
    if (!MediaF32(s) || s->ne[0] != h || s->ne[1] != xp->ne[2] || s->ne[2] != 1 || s->ne[3] != 1 ||
        !Disjoint(node, s, false))
      return Rejected("an LSTM's initial states are packed F32 [H, B]");
  }
  if (!Disjoint(node, RootOf(xp), false) || !Disjoint(node, RootOf(w), false))
    return Rejected("an LSTM's result overlaps an operand");
  return {};
}

ggml_tensor* InstanceNormAffine(ggml_context* context, ggml_tensor* x, ggml_tensor* gb, float eps,
                                float gamma_bias) {
  if (x == nullptr || gb == nullptr) return nullptr;
  ggml_tensor* node = Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]},
                             {x, gb}, kTagInstanceNormAffine.data());
  std::int32_t eps_bits = 0;
  std::int32_t bias_bits = 0;
  std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
  std::memcpy(&bias_bits, &gamma_bias, sizeof(bias_bits));
  return WithInts(node, {eps_bits, bias_bits});
}

std::expected<void, KernelFailure> CheckInstanceNormAffine(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kInstanceNormAffine, 2); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* gb = node->src[1];
  float eps = 0.0f;
  float gamma_bias = 0.0f;
  const std::int32_t eps_bits = LlmpOpInt(node, 0);
  const std::int32_t bias_bits = LlmpOpInt(node, 1);
  std::memcpy(&eps, &eps_bits, sizeof(eps));
  std::memcpy(&gamma_bias, &bias_bits, sizeof(gamma_bias));
  if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(gamma_bias))
    return Rejected("instance_norm_affine parameters must be finite");
  if (!MediaF32(x) || !MediaF32(gb) || !MediaF32(node) || x->ne[0] <= 0 || x->ne[1] != 1 ||
      x->ne[2] <= 0 || gb->ne[0] != 2 * x->ne[2] || gb->ne[1] != 1 || gb->ne[2] != 1 ||
      gb->ne[3] != 1 || node->ne[0] != x->ne[0] || node->ne[1] != x->ne[1] ||
      node->ne[2] != x->ne[2] || node->ne[3] != x->ne[3] || x->ne[2] * x->ne[3] > 65535 ||
      !Disjoint(node, x, false) || !Disjoint(node, gb, false))
    return Rejected("instance_norm_affine requires packed F32 [T, 1, C, N] and [2C, 1]");
  return {};
}

ggml_tensor* SnakeAlpha(ggml_context* context, ggml_tensor* x, ggml_tensor* alpha) {
  if (x == nullptr || alpha == nullptr) return nullptr;
  return Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}, {x, alpha},
                kTagSnakeAlpha.data());
}

std::expected<void, KernelFailure> CheckSnakeAlpha(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSnakeAlpha, 2); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* alpha = node->src[1];
  if (!MediaF32(x) || !MediaF32(alpha) || !MediaF32(node) || alpha->ne[0] != 1 ||
      alpha->ne[1] != 1 || alpha->ne[2] != x->ne[2] || alpha->ne[3] != 1 ||
      node->ne[0] != x->ne[0] || node->ne[1] != x->ne[1] || node->ne[2] != x->ne[2] ||
      node->ne[3] != x->ne[3] || x->ne[2] * x->ne[3] > 65535 || !Disjoint(node, x, false) ||
      !Disjoint(node, alpha, false))
    return Rejected("snake_alpha requires packed F32 [W, H, C, N] and [1, 1, C, 1]");
  return {};
}

ggml_tensor* SnakeBeta(ggml_context* context, ggml_tensor* x, ggml_tensor* alpha,
                       ggml_tensor* beta) {
  if (x == nullptr || alpha == nullptr || beta == nullptr) return nullptr;
  return Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}, {x, alpha, beta},
                kTagSnakeBeta.data());
}

std::expected<void, KernelFailure> CheckSnakeBeta(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSnakeBeta, 3); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* alpha = node->src[1];
  const ggml_tensor* beta = node->src[2];
  if (!MediaF32(x) || !MediaF32(alpha) || !MediaF32(beta) || !MediaF32(node) || alpha->ne[0] != 1 ||
      alpha->ne[1] != 1 || alpha->ne[2] != x->ne[2] || alpha->ne[3] != 1 || beta->ne[0] != 1 ||
      beta->ne[1] != 1 || beta->ne[2] != x->ne[2] || beta->ne[3] != 1 || node->ne[0] != x->ne[0] ||
      node->ne[1] != x->ne[1] || node->ne[2] != x->ne[2] || node->ne[3] != x->ne[3] ||
      x->ne[2] * x->ne[3] > 65535 || !Disjoint(node, x, false) || !Disjoint(node, alpha, false) ||
      !Disjoint(node, beta, false))
    return Rejected("snake_beta requires packed F32 [W, H, C, N], [1, 1, C, 1], and [1, 1, C, 1]");
  return {};
}

ggml_tensor* WeightNorm(ggml_context* context, ggml_tensor* v, ggml_tensor* g) {
  if (v == nullptr || g == nullptr) return nullptr;
  return Custom(context, GGML_TYPE_F32, {v->ne[0], v->ne[1], 1, 1}, {v, g}, kTagWeightNorm.data());
}

std::expected<void, KernelFailure> CheckWeightNorm(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kWeightNorm, 2); !checked) return checked;
  const ggml_tensor* v = node->src[0];
  const ggml_tensor* g = node->src[1];
  if (!MediaF32(v) || !MediaF32(g) || !MediaF32(node) || v->ne[0] <= 0 || v->ne[1] <= 0 ||
      v->ne[2] != 1 || v->ne[3] != 1 || g->ne[0] != 1 || g->ne[1] != v->ne[1] || g->ne[2] != 1 ||
      g->ne[3] != 1 || node->ne[0] != v->ne[0] || node->ne[1] != v->ne[1] || node->ne[2] != 1 ||
      node->ne[3] != 1 || v->ne[1] > 65535 || !Disjoint(node, v, false) ||
      !Disjoint(node, g, false))
    return Rejected("weight_norm requires packed F32 [inner, outer] and [1, outer]");
  return {};
}

std::expected<void, KernelFailure> CheckConv1x1(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kConv1x1, 3); !checked) return checked;
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const ggml_tensor* bias = node->src[2];
  // cublasGemmEx's int m (pixels), n (Co) and k (Ci); the bias kernel's
  // int channel index over an int64 element grid.
  const std::int64_t pixels = x->ne[0] * x->ne[1];
  const bool w_ok = w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_BF16;
  const bool b_ok = bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_BF16;
  if (!w_ok || !IsF32(x) || !b_ok || !IsF32(node) || w->ne[0] != 1 || w->ne[1] != 1 ||
      w->ne[2] != x->ne[2] || x->ne[3] != 1 || ggml_nelements(bias) != w->ne[3] ||
      node->ne[0] != x->ne[0] || node->ne[1] != x->ne[1] || node->ne[2] != w->ne[3] ||
      node->ne[3] != 1 || pixels <= 0 || std::cmp_greater(pixels, kInt32Max) || x->ne[2] <= 0 ||
      std::cmp_greater(x->ne[2], kInt32Max) || w->ne[3] <= 0 ||
      std::cmp_greater(w->ne[3], kInt32Max) || !Aligned(w, ggml_type_size(w->type)) ||
      !Aligned(x, 4) || !Aligned(bias, ggml_type_size(bias->type)) || !Aligned(node, 4))
    return Rejected("F32 [W, H, Ci, 1], an F32/BF16 [1, 1, Ci, Co] kernel and [Co] bias");
  return CheckDense(node, {w, x, bias});
}

namespace {
std::expected<void, KernelFailure> CheckGluBf16Operands(const ggml_tensor* node, LlmpOp op) {
  if (auto checked = CheckCustom(node, op, 2); !checked) {
    return checked;
  }
  const ggml_tensor* gate = node->src[0];
  const ggml_tensor* up = node->src[1];
  // GluToBf16Kernel's flat element grid: pairs of an int64 count, a
  // 256-thread block each.
  if ((gate->type != GGML_TYPE_F32 && gate->type != GGML_TYPE_BF16) || up->type != gate->type ||
      node->type != GGML_TYPE_BF16 || !ggml_are_same_shape(gate, up) ||
      !ggml_are_same_shape(node, gate) || ggml_nelements(node) <= 0 ||
      std::cmp_greater((ggml_nelements(node) + 511) / 512, kInt32Max) ||
      !Aligned(gate, ggml_type_size(gate->type)) || !Aligned(up, ggml_type_size(up->type)) ||
      !Aligned(node, 2)) {
    return Rejected("F32 or BF16 gate and up of one shape into BF16 of it");
  }
  return CheckDense(node, {gate, up});
}
}  // namespace

ggml_tensor* SwiGluBf16(ggml_context* context, ggml_tensor* gate, ggml_tensor* up) {
  return Custom(context, GGML_TYPE_BF16, {gate->ne[0], gate->ne[1], gate->ne[2], gate->ne[3]},
                {gate, up}, kTagSwiGluBf16.data());
}

std::expected<void, KernelFailure> CheckSwiGluBf16(const ggml_tensor* node) {
  return CheckGluBf16Operands(node, LlmpOp::kSwiGluBf16);
}

ggml_tensor* GeGluBf16(ggml_context* context, ggml_tensor* gate, ggml_tensor* up) {
  return Custom(context, GGML_TYPE_BF16, {gate->ne[0], gate->ne[1], gate->ne[2], gate->ne[3]},
                {gate, up}, kTagGeGluBf16.data());
}

std::expected<void, KernelFailure> CheckGeGluBf16(const ggml_tensor* node) {
  return CheckGluBf16Operands(node, LlmpOp::kGeGluBf16);
}

namespace {
std::expected<void, KernelFailure> CheckGluF16Operands(const ggml_tensor* node, LlmpOp op) {
  if (auto checked = CheckCustom(node, op, 2); !checked) {
    return checked;
  }
  const ggml_tensor* gate = node->src[0];
  const ggml_tensor* up = node->src[1];
  if ((gate->type != GGML_TYPE_F32 && gate->type != GGML_TYPE_F16) || up->type != gate->type ||
      node->type != GGML_TYPE_F16 || !ggml_are_same_shape(gate, up) ||
      !ggml_are_same_shape(node, gate) || ggml_nelements(node) <= 0 ||
      std::cmp_greater((ggml_nelements(node) + 511) / 512, kInt32Max) ||
      !Aligned(gate, ggml_type_size(gate->type)) || !Aligned(up, ggml_type_size(up->type)) ||
      !Aligned(node, 2)) {
    return Rejected("F32 or F16 gate and up of one shape into F16 of it");
  }
  return CheckDense(node, {gate, up});
}
}  // namespace

ggml_tensor* SwiGluF16(ggml_context* context, ggml_tensor* gate, ggml_tensor* up) {
  return Custom(context, GGML_TYPE_F16, {gate->ne[0], gate->ne[1], gate->ne[2], gate->ne[3]},
                {gate, up}, kTagSwiGluF16.data());
}

std::expected<void, KernelFailure> CheckSwiGluF16(const ggml_tensor* node) {
  return CheckGluF16Operands(node, LlmpOp::kSwiGluF16);
}

ggml_tensor* GeGluF16(ggml_context* context, ggml_tensor* gate, ggml_tensor* up) {
  return Custom(context, GGML_TYPE_F16, {gate->ne[0], gate->ne[1], gate->ne[2], gate->ne[3]},
                {gate, up}, kTagGeGluF16.data());
}

std::expected<void, KernelFailure> CheckGeGluF16(const ggml_tensor* node) {
  return CheckGluF16Operands(node, LlmpOp::kGeGluF16);
}

std::expected<void, KernelFailure> CheckSpatialChannelNorm(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSpatialChannelNorm, 2); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* gamma = node->src[1];
  const float eps = LlmpOpFloat(node, 0);
  const float scale = LlmpOpFloat(node, 1);
  const std::int32_t silu = LlmpOpInt(node, 2);
  // A thread a pixel over a 1-D grid of 256-thread blocks; the channel
  // count an int.
  const std::int64_t pixels = x->ne[0] * x->ne[1];
  if (!IsF32(x) || !IsF32(node) || !ggml_are_same_shape(node, x) || x->ne[3] != 1 ||
      !Vector(gamma, x->ne[2]) || pixels <= 0 || std::cmp_greater(x->ne[2], kInt32Max) ||
      std::cmp_greater((pixels + 255) / 256, kInt32Max) || !std::isfinite(eps) || eps < 1e-18f ||
      eps > 1e18f || !std::isfinite(scale) || (silu != 0 && silu != 1) ||
      !Aligned(x, sizeof(float)) || !Aligned(gamma, sizeof(float)) ||
      !Aligned(node, sizeof(float))) {
    return Rejected("F32 [W, H, C, 1], an F32 [C] gamma, an eps of 1e-18 to 1e18, a finite scale");
  }
  return CheckDense(node, {x, gamma});
}

std::expected<void, KernelFailure> CheckGroupNorm(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGroupNorm, 3); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weight = node->src[1];
  const ggml_tensor* bias = node->src[2];
  const std::int32_t groups = LlmpOpInt(node, 0);
  const float eps = LlmpOpFloat(node, 1);
  const std::int32_t silu = LlmpOpInt(node, 2);
  const std::int64_t plane = x->ne[0] * x->ne[1];
  if (!IsF32(x) || !IsF32(node) || !ggml_are_same_shape(node, x) || !Vector(weight, x->ne[2]) ||
      !Vector(bias, x->ne[2]) || groups <= 0 || x->ne[2] <= 0 ||
      std::cmp_greater(x->ne[2], kInt32Max) || (x->ne[2] % groups) != 0 || x->ne[3] <= 0 ||
      plane <= 0 || std::cmp_greater(static_cast<std::int64_t>(groups) * x->ne[3], 65535) ||
      !std::isfinite(eps) || eps < 0.0f || (silu != 0 && silu != 1) || !Aligned(x, sizeof(float)) ||
      !Aligned(weight, sizeof(float)) || !Aligned(bias, sizeof(float)) ||
      !Aligned(node, sizeof(float))) {
    return Rejected(
        "F32 [W, H, C, N] with C divisible by positive groups, F32 [C] affine, finite eps >= 0");
  }
  return CheckDense(node, {x, weight, bias});
}

std::expected<void, KernelFailure> CheckHcMix(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kHcMix, 3); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weight = node->src[1];
  const ggml_tensor* gate = node->src[2];
  if (auto checked = CheckNormOperands(node, x, weight); !checked) {
    return checked;
  }
  if (!IsF32(gate) || !Shaped(gate, x->ne[0] * x->ne[1], x->ne[2], 1) || !IsF32(node) ||
      !Shaped(node, x->ne[0], x->ne[2], 1) || !Aligned(gate, sizeof(float)) ||
      !Aligned(node, sizeof(float))) {
    return Rejected("an F32 gate [width · hc, t] and an aligned F32 output [width, t]");
  }
  return CheckDense(node, {x, weight, gate});
}

std::expected<void, KernelFailure> CheckHcMixBf16In(const ggml_tensor* node) {
  if (auto checked = CheckHcMix(node); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weight = node->src[1];
  const ggml_tensor* gate = node->src[2];
  if ((x->ne[0] % 4) != 0 || x->ne[1] > 8 || x->ne[2] > 65535 || !Aligned(x, 8U) ||
      !Aligned(weight, 16U) || !Aligned(gate, 16U) || !Aligned(node, 16U)) {
    return Rejected(
        "bf16_in HcMix requires width%4==0, hc<=8, t<=65535, and 8/16-byte aligned buffers");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMoeGlu(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMoeGlu, 5); !checked) {
    return checked;
  }
  const ggml_tensor* gate = node->src[0];
  const ggml_tensor* up = node->src[1];
  const ggml_tensor* ids = node->src[2];
  const ggml_tensor* gate_scale = node->src[3];
  const ggml_tensor* up_scale = node->src[4];
  const std::int64_t n = gate->ne[0];
  const std::int64_t used = gate->ne[1];
  const std::int64_t t = gate->ne[2];
  const std::int64_t experts = gate_scale->ne[0];
  const bool relu2 = LlmpOpInt(node, 0) == 1;
  const bool bf16_out = relu2 && node->type == GGML_TYPE_BF16;
  if ((!bf16_out && !IsF32(node)) || !IsF32(gate) || !IsF32(up) || gate->ne[3] != 1 ||
      !Shaped(up, n, used, t) || !Shaped(node, n, used, t) || !ExpertIds(ids, used, t) ||
      !Vector(gate_scale, experts) || !Vector(up_scale, experts) ||
      std::cmp_greater(experts, kInt32Max)) {
    return Rejected("F32 products [n, used, t], I32 ids [used, t] and F32 scales [experts]");
  }
  if (n % 4 != 0 || !Aligned(node, bf16_out ? 8 : 16) || !Aligned(gate, 16) || !Aligned(up, 16) ||
      !Aligned(gate_scale, sizeof(float)) || !Aligned(up_scale, sizeof(float)) ||
      std::cmp_greater(ggml_nelements(node) / 4, kInt32Max)) {
    return Rejected("rows of whole float4s, 16-byte aligned, within the kernel's grid");
  }
  return CheckDense(node, {gate, up, gate_scale, up_scale}, ids);
}

std::expected<void, KernelFailure> CheckMoeCombine(const ggml_tensor* node) {
  // Unscaled (a GGUF checkpoint's experts), unweighted (input-scaled
  // routing's unit weights), ungated (a shared expert without a gate) or
  // shared-less: those slots left out.
  const bool unscaled = node != nullptr && LlmpOpInt(node, 0) == 1;
  const bool unweighted = node != nullptr && LlmpOpInt(node, 1) == 1;
  const bool ungated = node != nullptr && LlmpOpInt(node, 2) == 1;
  const bool noshared = node != nullptr && LlmpOpInt(node, 3) == 1;
  if (noshared && !ungated) {
    return Rejected("a shared expert gate requires a shared expert");
  }
  const int count =
      6 - (unscaled ? 1 : 0) - (unweighted ? 1 : 0) - (ungated ? 1 : 0) - (noshared ? 1 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kMoeCombine, count); !checked) {
    return checked;
  }
  int at = 2;
  const ggml_tensor* down = node->src[0];
  const ggml_tensor* ids = node->src[1];
  const ggml_tensor* down_scale = unscaled ? nullptr : node->src[at++];
  const ggml_tensor* weights = unweighted ? nullptr : node->src[at++];
  const ggml_tensor* shared = noshared ? nullptr : node->src[at++];
  const ggml_tensor* shared_gate = ungated ? nullptr : node->src[at];
  const std::int64_t width = down->ne[0];
  const std::int64_t used = down->ne[1];
  const std::int64_t t = down->ne[2];
  if (down_scale != nullptr &&
      (!Vector(down_scale, down_scale->ne[0]) || std::cmp_greater(down_scale->ne[0], kInt32Max) ||
       !Aligned(down_scale, sizeof(float)))) {
    return Rejected("aligned F32 scales [experts]");
  }
  const bool bf16_down = down->type == GGML_TYPE_BF16;
  if (!IsF32(node) || (!bf16_down && !IsF32(down)) || down->ne[3] != 1 ||
      !ExpertIds(ids, used, t) ||
      (weights != nullptr && (!IsF32(weights) || !Shaped(weights, 1, used, t))) ||
      (shared != nullptr && (!IsF32(shared) || !Shaped(shared, width, t, 1))) ||
      (shared_gate != nullptr && (!IsF32(shared_gate) || !Shaped(shared_gate, 1, t, 1))) ||
      !Shaped(node, width, t, 1)) {
    return Rejected(
        "F32/BF16 products [width, used, t], ids [used, t], weights [1, used, t], optional shared "
        "product [width, t] and its gate [1, t]");
  }
  if (width % 4 != 0 || !Aligned(node, 16) || !Aligned(down, bf16_down ? 8 : 16) ||
      (shared != nullptr && !Aligned(shared, 16)) ||
      (weights != nullptr && !Aligned(weights, sizeof(float))) ||
      (shared_gate != nullptr && !Aligned(shared_gate, sizeof(float))) ||
      std::cmp_greater(ggml_nelements(node) / 4, kInt32Max)) {
    return Rejected("rows of whole float4s, 16-byte aligned (8-byte for BF16 down), within grid");
  }
  if (auto dense = CheckDense(node, {down}, ids); !dense) {
    return dense;
  }
  for (const ggml_tensor* optional : {down_scale, weights, shared, shared_gate}) {
    if (optional == nullptr) continue;
    if (auto dense = CheckDense(node, {optional}); !dense) {
      return dense;
    }
  }
  return {};
}

namespace {

const ggml_tensor* RootStorage(const ggml_tensor* t) {
  while (t != nullptr && t->view_src != nullptr) t = t->view_src;
  return t;
}

std::expected<void, KernelFailure> CheckMoeCombineProducer(const ggml_tensor* combine) {
  if (combine == nullptr) return Rejected("missing MoE combine producer");
  const auto op = LlmpOpOf(combine);
  if (op == LlmpOp::kMoeCombine) return CheckMoeCombine(combine);
  if (op == LlmpOp::kDsv4Combine && LlmpOpInt(combine, 0) == 1) {
    if (auto checked = CheckDsv4Combine(combine); !checked) return checked;
    if (std::cmp_greater(ggml_nelements(combine) / 4, kInt32Max)) {
      return Rejected("MoE combine fusion requires combine output within 1D float4 grid");
    }
    return {};
  }
  if (op == LlmpOp::kDsv4WeightedReduce) {
    if (auto checked = CheckDsv4OrderedReduce(combine); !checked) return checked;
    const ggml_tensor* down = combine->src[0];
    if (down == nullptr || down->ne[0] % 4 != 0 || !Aligned(down, 16) || !Aligned(combine, 16) ||
        std::cmp_greater(down->ne[1], kInt32Max) ||
        std::cmp_greater(ggml_nelements(combine) / 4, kInt32Max)) {
      return Rejected("MoE combine fusion requires float4-aligned weighted reduce");
    }
    return {};
  }
  return Rejected(
      "MoE combine fusion requires kMoeCombine, CombineSelectedWeights, or "
      "Dsv4OrderedReduce");
}

}  // namespace

std::expected<void, KernelFailure> CheckMoeCombineAdd(const ggml_tensor* combine,
                                                      const ggml_tensor* add) {
  if (auto checked = CheckMoeCombineProducer(combine); !checked) return checked;
  if (add == nullptr || add->op != GGML_OP_ADD || add->src[0] == nullptr ||
      add->src[1] == nullptr) {
    return Rejected("llmp.moe.combine_add requires a GGML_OP_ADD consumer");
  }
  const auto is_combine_input = [&](const ggml_tensor* s) {
    return RootStorage(s) == combine && s->view_offs == 0 && ggml_are_same_shape(s, combine) &&
           IsF32(s) && Packed(s);
  };
  const bool s0_is_combine = is_combine_input(add->src[0]);
  const bool s1_is_combine = is_combine_input(add->src[1]);
  if (s0_is_combine == s1_is_combine) {
    return Rejected("llmp.moe.combine_add requires exactly one operand from combine");
  }
  const ggml_tensor* residual = s0_is_combine ? add->src[1] : add->src[0];
  if (!IsF32(add) || !Packed(add) || !Aligned(add, 16) || !ggml_are_same_shape(add, combine) ||
      !IsF32(residual) || !Packed(residual) || !Aligned(residual, 16) ||
      !ggml_are_same_shape(residual, combine)) {
    return Rejected("llmp.moe.combine_add requires packed 16-byte aligned F32 residual and output");
  }
  if (!Bound(add) || !Bound(residual) || !AllCurrent({add, residual}) ||
      !AllSane({add, residual}) || !Disjoint(add, residual, true)) {
    return Rejected(
        "llmp.moe.combine_add requires bound, current, non-partially-overlapping F32 "
        "residual and output");
  }
  for (const ggml_tensor* src : combine->src) {
    if (src != nullptr && !Disjoint(add, src, false)) {
      return Rejected("llmp.moe.combine_add output overlaps a combine input");
    }
  }
  return {};
}

bool MoeCombineAddPairs(const ggml_tensor* combine, const ggml_tensor* add) {
  return CheckMoeCombineAdd(combine, add).has_value();
}

std::expected<void, KernelFailure> CheckMoeCombineHc(const ggml_tensor* combine,
                                                     const ggml_tensor* hc) {
  if (auto checked = CheckMoeCombineProducer(combine); !checked) return checked;
  if (auto checked = CheckHcCombine(hc); !checked) return checked;
  const ggml_tensor* hc_out = hc->src[1];
  if (hc_out == nullptr || RootStorage(hc_out) != combine || hc_out->view_offs != 0 ||
      !IsF32(hc_out) || !Packed(hc_out) || ggml_nelements(hc_out) != ggml_nelements(combine) ||
      hc->ne[0] != combine->ne[0] || hc->ne[2] != combine->ne[1]) {
    return Rejected("llmp.moe.combine_hc requires HcCombine reading combine output");
  }
  for (const ggml_tensor* src : combine->src) {
    if (src != nullptr && !Disjoint(hc, src, false)) {
      return Rejected("llmp.moe.combine_hc output overlaps a combine input");
    }
  }
  return {};
}

bool MoeCombineHcPairs(const ggml_tensor* combine, const ggml_tensor* hc) {
  return CheckMoeCombineHc(combine, hc).has_value();
}

std::expected<void, KernelFailure> CheckBf16(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kBf16, 1); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  if (!IsF32(x) || node->type != GGML_TYPE_BF16 || !ggml_are_same_shape(node, x) ||
      !Aligned(x, sizeof(float)) || !Aligned(node, 2) ||
      std::cmp_greater(ggml_nelements(node), kInt32Max)) {
    return Rejected("F32 into an aligned BF16 tensor of its shape, within the kernel's grid");
  }
  return CheckDense(node, {x});
}

namespace {

// A route node's extents, each positive and within the kernels' grids.
bool SaneExtents(const RouteExtents& r) {
  return r.experts > 0 && r.experts <= 4096 && r.used > 0 && r.used <= 64 && r.tokens > 0 &&
         std::cmp_less_equal(r.layout().ints(), kInt32Max) &&
         std::cmp_less_equal(r.slots(), kInt32Max / 4);
}

bool IsRoute(const ggml_tensor* route, const RouteExtents& want) {
  if (LlmpOpOf(route) != LlmpOp::kMoeRoute || !Bound(route) || !Packed(route) ||
      !Aligned(route, sizeof(std::int32_t)) || !AllCurrent({route})) {
    return false;
  }
  const RouteExtents r = ExtentsOf(route);
  return r.experts == want.experts && r.used == want.used && r.tokens == want.tokens &&
         route->type == GGML_TYPE_I32 && Shaped(route, r.layout().ints(), 1, 1);
}

// A quantization of k-wide rows over the route's slots, laid out by that
// route node itself (its rows and scale blocks are where that route put
// them; another route of the same extents may sort differently).
bool IsQuantized(const ggml_tensor* a, const ggml_tensor* route, const RouteExtents& r,
                 std::int64_t k) {
  const LlmpOp op = LlmpOpOf(a);
  const ggml_tensor* laid_out_by = nullptr;
  if (op == LlmpOp::kMoeQuantize) {
    laid_out_by = a->src[1];
  } else if (op == LlmpOp::kMoeGluQuantize) {
    laid_out_by = a->src[2];
  }
  return laid_out_by != nullptr && laid_out_by == route && Bound(a) && a->type == GGML_TYPE_I8 &&
         Packed(a) && Aligned(a, 16) && AllCurrent({a}) && LlmpOpInt(a, 0) == r.experts &&
         LlmpOpInt(a, 1) == r.used && LlmpOpInt(a, 2) == r.tokens && LlmpOpInt(a, 3) == k &&
         Shaped(a, QuantBytes(r, k), 1, 1);
}

// Expert weights in the CUTLASS layout: I8 [stride, experts], the stride
// whole 16 bytes; `rows` rows of k at the offsets fit each slot.
bool ExpertSlots(const ggml_tensor* w, std::int64_t experts, std::int64_t rows, std::int64_t k,
                 std::int64_t codes, std::int64_t scales) {
  if (w->type != GGML_TYPE_I8 || !Bound(w) || !Shaped(w, w->ne[0], experts, 1) || !Packed(w) ||
      !Aligned(w, 16) || w->ne[0] % 16 != 0 || AnyEmpty({w}) || !AllSane({w}) || !AllCurrent({w})) {
    return false;
  }
  const std::int64_t stride = w->ne[0];
  return rows > 0 && rows % moe::kScaleRows == 0 && k > 0 && k % 64 == 0 && codes >= 0 &&
         scales >= 0 && codes % 16 == 0 && scales % 16 == 0 && codes + (rows * (k / 2)) <= stride &&
         scales + (rows * (k / 16)) <= stride;
}

// Separate codes and scale-atom expert arrays: I8 [bytes, experts] with
// expert stride nb[1] a multiple of 16 bytes.
bool SeparateExpertSlots(const ggml_tensor* codes_t, const ggml_tensor* scales_t,
                         std::int64_t experts, std::int64_t rows, std::int64_t k,
                         std::int64_t codes_off, std::int64_t scales_off,
                         bool split_scales = false) {
  if (codes_t == nullptr || scales_t == nullptr || codes_t->type != GGML_TYPE_I8 ||
      scales_t->type != GGML_TYPE_I8 || !Bound(codes_t) || !Bound(scales_t) ||
      codes_t->ne[1] != experts || codes_t->ne[2] != 1 || codes_t->ne[3] != 1 ||
      scales_t->ne[1] != experts || scales_t->ne[2] != 1 || scales_t->ne[3] != 1 ||
      codes_t->nb[0] != 1 || scales_t->nb[0] != 1 || codes_t->nb[1] % 16 != 0 ||
      scales_t->nb[1] % 16 != 0 || !Aligned(codes_t, 16) || !Aligned(scales_t, 16) ||
      AnyEmpty({codes_t, scales_t}) || !AllSane({codes_t, scales_t}) ||
      !AllCurrent({codes_t, scales_t})) {
    return false;
  }
  if (rows <= 0 || k <= 0) {
    return false;
  }
  const std::int64_t scale_rows =
      split_scales
          ? rows
          : static_cast<std::int64_t>(
                ((static_cast<std::uint64_t>(rows) + moe::kScaleRows - 1) / moe::kScaleRows) *
                moe::kScaleRows);
  const std::int64_t codes_need = codes_off + (rows * (k / 2));
  const std::int64_t scales_need = scales_off + (scale_rows * (k / 16));
  return k % 64 == 0 && codes_off >= 0 && scales_off >= 0 && codes_off % 16 == 0 &&
         scales_off % 16 == 0 && codes_t->ne[0] >= codes_need &&
         std::cmp_greater_equal(codes_t->nb[1], codes_need) && scales_t->ne[0] >= scales_need &&
         std::cmp_greater_equal(scales_t->nb[1], scales_need);
}

}  // namespace

std::expected<void, KernelFailure> CheckMoeRoute(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMoeRoute, 1); !checked) {
    return checked;
  }
  const RouteExtents r = ExtentsOf(node);
  const ggml_tensor* ids = node->src[0];
  if (!SaneExtents(r) || !ExpertIds(ids, r.used, r.tokens) || node->type != GGML_TYPE_I32 ||
      !Shaped(node, r.layout().ints(), 1, 1) || !Aligned(node, sizeof(std::int32_t))) {
    return Rejected("I32 expert ids [used, t] into the routing's layout of their extents");
  }
  return CheckDense(node, {}, ids);
}

std::expected<void, KernelFailure> CheckMoeQuantize(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMoeQuantize, 2); !checked) {
    return checked;
  }
  const RouteExtents r = ExtentsOf(node);
  const ggml_tensor* x = node->src[0];
  const std::int64_t k = LlmpOpInt(node, 3);
  if (!SaneExtents(r) || !IsRoute(node->src[1], r) || !IsF32(x) || !Shaped(x, k, r.tokens, 1) ||
      k % 64 != 0 || k <= 0 || k > 16384 || !Aligned(x, 16) || node->type != GGML_TYPE_I8 ||
      !Shaped(node, QuantBytes(r, k), 1, 1) || !Aligned(node, 16)) {
    return Rejected("F32 activations [k, t], k a multiple of 64, into the route's quantized rows");
  }
  return CheckDense(node, {x, node->src[1]});
}

std::expected<void, KernelFailure> CheckMoeGemm(const ggml_tensor* node) {
  const bool sep_scales = node != nullptr && node->src[3] != nullptr;
  if (auto checked = CheckCustom(node, LlmpOp::kMoeGemm, sep_scales ? 4 : 3); !checked) {
    return checked;
  }
  const RouteExtents r = ExtentsOf(node);
  const std::int64_t k = LlmpOpInt(node, 3);
  const std::int64_t n = LlmpOpInt(node, 4);
  const std::int64_t codes = LlmpOpInt(node, 5);
  const std::int64_t scales = LlmpOpInt(node, 6);
  const bool weights_ok =
      sep_scales ? SeparateExpertSlots(node->src[2], node->src[3], r.experts, n, k, codes, scales)
                 : ExpertSlots(node->src[2], r.experts, n, k, codes, scales);
  if (!SaneExtents(r) || !IsRoute(node->src[1], r) ||
      !IsQuantized(node->src[0], node->src[1], r, k) || !weights_ok ||
      node->type != GGML_TYPE_BF16 || !Shaped(node, n, r.slots(), 1) || !Aligned(node, 16)) {
    return Rejected(
        "quantized rows of the route's slots, expert weights in the CUTLASS layout, and a BF16 "
        "output [n, slots]");
  }
  if (!sep_scales) {
    return CheckDense(node, {node->src[0], node->src[1], node->src[2]});
  }
  if (auto dense = CheckDense(node, {node->src[0], node->src[1]}); !dense) {
    return dense;
  }
  if (!Disjoint(node, node->src[2], false) || !Disjoint(node, node->src[3], false)) {
    return Rejected("output overlaps expert codes or scales");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMoeGluQuantize(const ggml_tensor* node) {
  // With a sixth operand, the slots' weights [1, used, t] scale each row's
  // gate and up products (input-scaled routing).
  const bool weighted = node != nullptr && node->src[5] != nullptr;
  if (auto checked = CheckCustom(node, LlmpOp::kMoeGluQuantize, weighted ? 6 : 5); !checked) {
    return checked;
  }
  const RouteExtents r = ExtentsOf(node);
  const ggml_tensor* d = node->src[0];
  const ggml_tensor* a = node->src[1];
  const std::int64_t f = LlmpOpInt(node, 3);
  // The kernel stages a row's f activations in dynamic shared memory, within
  // the default 48 KiB beside its 32 warp maxima (no attribute is raised).
  constexpr std::int64_t kMostF = ((48LL * 1024) - (32LL * 4)) / 4 / 64 * 64;
  const float gate_cap = LlmpOpFloat(node, 4);
  const float up_cap = LlmpOpFloat(node, 5);
  const std::int32_t glu_kind = LlmpOpInt(node, 6);
  const bool is_relu2 = glu_kind == static_cast<std::int32_t>(MoeGluKind::kRelu2);
  const bool valid_glu =
      glu_kind == static_cast<std::int32_t>(MoeGluKind::kSwiGlu) ||
      ((glu_kind == static_cast<std::int32_t>(MoeGluKind::kGeGluTanh) || is_relu2) &&
       gate_cap == 0.0f && up_cap == 0.0f);
  const bool valid_caps =
      (gate_cap == 0.0f && up_cap == 0.0f) ||
      (std::isfinite(gate_cap) && gate_cap > 0.0f && std::isfinite(up_cap) && up_cap > 0.0f);
  const std::int64_t d_width = is_relu2 ? f : 2 * f;
  if (!valid_glu || !valid_caps || !SaneExtents(r) || !IsRoute(node->src[2], r) || f <= 0 ||
      f % 64 != 0 || f > kMostF || d->type != GGML_TYPE_BF16 || !Shaped(d, d_width, r.slots(), 1) ||
      !Aligned(d, 16) || LlmpOpOf(a) != LlmpOp::kMoeQuantize ||
      !IsQuantized(a, node->src[2], r, LlmpOpInt(a, 3)) || !Vector(node->src[3], r.experts) ||
      !Vector(node->src[4], r.experts) || !Aligned(node->src[3], sizeof(float)) ||
      !Aligned(node->src[4], sizeof(float)) || node->type != GGML_TYPE_I8 ||
      !Shaped(node, QuantBytes(r, f), 1, 1) || !Aligned(node, 16)) {
    return Rejected(
        "BF16 gate/up products, their input's quantization, F32 scales "
        "[experts], into the route's quantized rows of f");
  }
  if (!weighted) {
    return CheckDense(node, {d, a, node->src[2], node->src[3], node->src[4]});
  }
  const ggml_tensor* w = node->src[5];
  if (!IsF32(w) || !Shaped(w, 1, r.used, r.tokens) || !Aligned(w, sizeof(float))) {
    return Rejected("F32 slot weights [1, used, t]");
  }
  return CheckDense(node, {d, a, node->src[2], node->src[3], node->src[4], w});
}

std::expected<void, KernelFailure> CheckMoeCombineSorted(const ggml_tensor* node) {
  // Unweighted (input-scaled routing's unit weights), ungated (a shared
  // expert without a gate) or shared-less: those slots left out.
  const bool unweighted = node != nullptr && LlmpOpInt(node, 3) == 1;
  const bool ungated = node != nullptr && LlmpOpInt(node, 4) == 1;
  const bool noshared = node != nullptr && LlmpOpInt(node, 5) == 1;
  if (noshared && !ungated) {
    return Rejected("a shared expert gate requires a shared expert");
  }
  if (auto checked = CheckCustom(node, LlmpOp::kMoeCombineSorted,
                                 7 - (unweighted ? 1 : 0) - (ungated ? 1 : 0) - (noshared ? 1 : 0));
      !checked) {
    return checked;
  }
  const RouteExtents r = ExtentsOf(node);
  const ggml_tensor* d = node->src[0];
  const ggml_tensor* a = node->src[1];
  int at = 4;
  const ggml_tensor* weights = unweighted ? nullptr : node->src[at++];
  const ggml_tensor* shared = noshared ? nullptr : node->src[at++];
  const ggml_tensor* shared_gate = ungated ? nullptr : node->src[at];
  const std::int64_t width = d->ne[0];
  if (!SaneExtents(r) || !IsRoute(node->src[2], r) || width <= 0 || width % 4 != 0 ||
      d->type != GGML_TYPE_BF16 || !Shaped(d, width, r.slots(), 1) || !Aligned(d, 16) ||
      LlmpOpOf(a) != LlmpOp::kMoeGluQuantize || !IsQuantized(a, node->src[2], r, LlmpOpInt(a, 3)) ||
      !Vector(node->src[3], r.experts) || !Aligned(node->src[3], sizeof(float)) ||
      (weights != nullptr && (!IsF32(weights) || !Shaped(weights, 1, r.used, r.tokens) ||
                              !Aligned(weights, sizeof(float)))) ||
      (shared != nullptr &&
       (!IsF32(shared) || !Shaped(shared, width, r.tokens, 1) || !Aligned(shared, 16))) ||
      (shared_gate != nullptr && (!IsF32(shared_gate) || !Shaped(shared_gate, 1, r.tokens, 1) ||
                                  !Aligned(shared_gate, sizeof(float)))) ||
      !IsF32(node) || !Shaped(node, width, r.tokens, 1) || !Aligned(node, 16) ||
      std::cmp_greater(ggml_nelements(node) / 4, kInt32Max)) {
    return Rejected(
        "BF16 down products [w, slots], their input's quantization, F32 scales [experts], "
        "weights [1, used, t], optional shared product [w, t] and its gate [1, t]");
  }
  if (auto dense = CheckDense(node, {d, a, node->src[2], node->src[3]}); !dense) {
    return dense;
  }
  for (const ggml_tensor* optional : {weights, shared, shared_gate}) {
    if (optional == nullptr) continue;
    if (auto dense = CheckDense(node, {optional}); !dense) {
      return dense;
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckMxfp8MoeQuantize(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8MoeQuantize, 2); !checked) return checked;
  const RouteExtents r = ExtentsOf(node);
  const ggml_tensor* x = node->src[0];
  const std::int64_t k = LlmpOpInt(node, 3);
  const mxfp8::GroupedRowsLayout q{.k = static_cast<std::uint64_t>(k),
                                   .slots = static_cast<std::uint64_t>(r.slots()),
                                   .experts = static_cast<std::uint64_t>(r.experts)};
  if (!SaneExtents(r) || !IsRoute(node->src[1], r) || !IsF32(x) || k <= 0 || k % 128 != 0 ||
      x->ne[0] != k || (x->ne[1] != 1 && x->ne[1] != r.used) || x->ne[2] != r.tokens ||
      x->ne[3] != 1 || !Aligned(x, 16) || node->type != GGML_TYPE_I8 ||
      !Shaped(node, static_cast<std::int64_t>(q.bytes()), 1, 1) || !Aligned(node, 16)) {
    return Rejected("F32 [k, 1|used, tokens] (k % 128 == 0) into MXFP8 sorted rows");
  }
  return CheckDense(node, {x, node->src[1]});
}

std::expected<void, KernelFailure> CheckMxfp8MoeSwizzle(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8MoeSwizzle, 1); !checked) return checked;
  const ggml_tensor* scales = node->src[0];
  const std::int64_t n = LlmpOpInt(node, 0);
  const std::int64_t k = LlmpOpInt(node, 1);
  if (n <= 0 || k <= 0 || k % 128 != 0 || !IsBytes(scales) || scales->ne[1] <= 0 ||
      scales->ne[2] != 1 || scales->ne[3] != 1 || scales->ne[0] < n * (k / 32) ||
      scales->nb[0] != 1 || std::cmp_less(scales->nb[1], scales->ne[0]) ||
      node->type != GGML_TYPE_I8 || !Packed(node) || !Aligned(node, 16) ||
      !Shaped(node,
              static_cast<std::int64_t>(mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(n),
                                                                  static_cast<std::uint64_t>(k))),
              scales->ne[1], 1)) {
    return Rejected("MXFP8 split expert scales [n*(k/32), experts] into swizzled scale atoms");
  }
  if (AnyEmpty({node, scales}) || !AllSane({node, scales}) || !AllCurrent({node, scales}) ||
      !Disjoint(node, scales, false)) {
    return Rejected("empty, stale, or overlapping MXFP8 expert scale swizzle");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMxfp8MoeGemm(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8MoeGemm, 4); !checked) return checked;
  const RouteExtents r = ExtentsOf(node);
  const std::int64_t k = LlmpOpInt(node, 3);
  const std::int64_t n = LlmpOpInt(node, 4);
  const ggml_tensor* a = node->src[0];
  const ggml_tensor* route = node->src[1];
  const ggml_tensor* codes = node->src[2];
  const ggml_tensor* scales = node->src[3];
  const mxfp8::GroupedRowsLayout q{.k = static_cast<std::uint64_t>(k),
                                   .slots = static_cast<std::uint64_t>(r.slots()),
                                   .experts = static_cast<std::uint64_t>(r.experts)};
  const auto swizzled_bytes = static_cast<std::int64_t>(
      mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)));
  if (!SaneExtents(r) || !IsRoute(route, r) || k <= 0 || k % 128 != 0 || n <= 0 || n % 4 != 0 ||
      (LlmpOpOf(a) != LlmpOp::kMxfp8MoeQuantize && LlmpOpOf(a) != LlmpOp::kMxfp8MoeGluQuantize) ||
      a->src[1] != route || !IsBytes(a) || !Packed(a) || !Aligned(a, 16) ||
      !Shaped(a, static_cast<std::int64_t>(q.bytes()), 1, 1) || !IsBytes(codes) ||
      codes->ne[0] < n * k || codes->ne[1] != r.experts || codes->ne[2] != 1 || codes->ne[3] != 1 ||
      codes->nb[0] != 1 || codes->nb[1] % 16 != 0 || std::cmp_less(codes->nb[1], n * k) ||
      !Aligned(codes, 16) || !IsBytes(scales) || scales->ne[0] < swizzled_bytes ||
      scales->ne[1] != r.experts || scales->ne[2] != 1 || scales->ne[3] != 1 ||
      scales->nb[0] != 1 || scales->nb[1] % 16 != 0 ||
      std::cmp_less(scales->nb[1], swizzled_bytes) || !Aligned(scales, 16) || !IsF32(node) ||
      !Packed(node) || !Aligned(node, 16) || !Shaped(node, n, r.slots(), 1)) {
    return Rejected(
        "MXFP8 quantized rows, route, expert codes/swizzled scales, and F32 [n, slots]");
  }
  if (AnyEmpty({node, a, route, codes, scales}) || !AllSane({node, a, route, codes, scales}) ||
      !AllCurrent({node, a, route, codes, scales}) || !Disjoint(node, a, false) ||
      !Disjoint(node, route, false) || !Disjoint(node, codes, false) ||
      !Disjoint(node, scales, false)) {
    return Rejected("empty, stale, or overlapping MXFP8 grouped GEMM");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMxfp8MoeUnsort(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8MoeUnsort, 2); !checked) return checked;
  const RouteExtents r = ExtentsOf(node);
  const ggml_tensor* d = node->src[0];
  const ggml_tensor* route = node->src[1];
  if (!SaneExtents(r) || !IsRoute(route, r) || !IsF32(d) || !Packed(d) || !Aligned(d, 16) ||
      d->ne[0] <= 0 || d->ne[0] % 4 != 0 || !Shaped(d, d->ne[0], r.slots(), 1) || !IsF32(node) ||
      !Packed(node) || !Aligned(node, 16) || !Shaped(node, d->ne[0], r.used, r.tokens)) {
    return Rejected("F32 sorted [n, slots] and route into F32 [n, used, tokens]");
  }
  return CheckDense(node, {d, route});
}

std::expected<void, KernelFailure> CheckMxfp8MoeGluQuantize(const ggml_tensor* node) {
  const bool weighted = node != nullptr && LlmpOpInt(node, 7) != 0;
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8MoeGluQuantize, weighted ? 3 : 2); !checked) {
    return checked;
  }
  const RouteExtents r = ExtentsOf(node);
  const std::int64_t f = LlmpOpInt(node, 3);
  const float gate_cap = LlmpOpFloat(node, 4);
  const float up_cap = LlmpOpFloat(node, 5);
  const int glu_kind = LlmpOpInt(node, 6);
  const bool relu2 = glu_kind == static_cast<int>(MoeGluKind::kRelu2);
  const bool geglu = glu_kind == static_cast<int>(MoeGluKind::kGeGluTanh);
  const bool swiglu = glu_kind == static_cast<int>(MoeGluKind::kSwiGlu);
  if (!swiglu && !geglu && !relu2) {
    return Rejected("unknown MXFP8 GLU kind");
  }
  if ((gate_cap != 0.0f || up_cap != 0.0f) &&
      (!swiglu || !std::isfinite(gate_cap) || !(gate_cap > 0.0f) || !std::isfinite(up_cap) ||
       !(up_cap > 0.0f))) {
    return Rejected("MXFP8 GLU softcap requires SwiGLU with finite positive gate and up caps");
  }
  const ggml_tensor* d = node->src[0];
  const ggml_tensor* route = node->src[1];
  const ggml_tensor* slot_weights = weighted ? node->src[2] : nullptr;
  const std::int64_t in_rows = relu2 ? f : 2 * f;
  const mxfp8::GroupedRowsLayout q{.k = static_cast<std::uint64_t>(f),
                                   .slots = static_cast<std::uint64_t>(r.slots()),
                                   .experts = static_cast<std::uint64_t>(r.experts)};
  if (!SaneExtents(r) || !IsRoute(route, r) || f <= 0 || f % 128 != 0 || !IsF32(d) || !Packed(d) ||
      !Aligned(d, 16) || !Shaped(d, in_rows, r.slots(), 1) || node->type != GGML_TYPE_I8 ||
      !Packed(node) || !Aligned(node, 16) ||
      !Shaped(node, static_cast<std::int64_t>(q.bytes()), 1, 1) ||
      (slot_weights != nullptr &&
       (!IsF32(slot_weights) || !Packed(slot_weights) || !Aligned(slot_weights, sizeof(float)) ||
        !Shaped(slot_weights, 1, r.used, r.tokens)))) {
    return Rejected("F32 sorted [2f|f, slots] and route into MXFP8 quantized sorted rows");
  }
  if (slot_weights != nullptr) {
    return CheckDense(node, {d, route, slot_weights});
  }
  return CheckDense(node, {d, route});
}

std::expected<void, KernelFailure> CheckMxfp8MoeCombineSorted(const ggml_tensor* node) {
  const bool unweighted = node != nullptr && LlmpOpInt(node, 3) == 1;
  const bool ungated = node != nullptr && LlmpOpInt(node, 4) == 1;
  const bool noshared = node != nullptr && LlmpOpInt(node, 5) == 1;
  if (noshared && !ungated) {
    return Rejected("a shared expert gate requires a shared expert");
  }
  const int count = 5 - (unweighted ? 1 : 0) - (ungated ? 1 : 0) - (noshared ? 1 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8MoeCombineSorted, count); !checked) {
    return checked;
  }
  const RouteExtents r = ExtentsOf(node);
  const ggml_tensor* d = node->src[0];
  const ggml_tensor* route = node->src[1];
  int at = 2;
  const ggml_tensor* weights = unweighted ? nullptr : node->src[at++];
  const ggml_tensor* shared = noshared ? nullptr : node->src[at++];
  const ggml_tensor* shared_gate = ungated ? nullptr : node->src[at];
  const std::int64_t width = d->ne[0];
  if (!SaneExtents(r) || !IsRoute(route, r) || !IsF32(d) || !Packed(d) || !Aligned(d, 16) ||
      width <= 0 || width % 4 != 0 || !Shaped(d, width, r.slots(), 1) || !IsF32(node) ||
      !Packed(node) || !Aligned(node, 16) || !Shaped(node, width, r.tokens, 1) ||
      std::cmp_greater(ggml_nelements(node) / 4, kInt32Max) ||
      (weights != nullptr && (!IsF32(weights) || !Shaped(weights, 1, r.used, r.tokens) ||
                              !Aligned(weights, sizeof(float)))) ||
      (shared != nullptr &&
       (!IsF32(shared) || !Shaped(shared, width, r.tokens, 1) || !Aligned(shared, 16))) ||
      (shared_gate != nullptr && (!IsF32(shared_gate) || !Shaped(shared_gate, 1, r.tokens, 1) ||
                                  !Aligned(shared_gate, sizeof(float))))) {
    return Rejected(
        "F32 sorted [width, slots], route, optional weights, shared and shared gate into F32 "
        "[width, tokens]");
  }
  if (auto dense = CheckDense(node, {d, route}); !dense) return dense;
  for (const ggml_tensor* optional : {weights, shared, shared_gate}) {
    if (optional == nullptr) continue;
    if (auto dense = CheckDense(node, {optional}); !dense) return dense;
  }
  return {};
}

std::expected<void, KernelFailure> CheckMxfp8MoeGemv(const ggml_tensor* node) {
  const int atoms_flag = node != nullptr ? LlmpOpInt(node, 0) : -1;
  const int glu_mode = node != nullptr ? LlmpOpInt(node, 1) : -1;
  const bool weighted = node != nullptr && LlmpOpInt(node, 4) != 0;
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8MoeGemv, weighted ? 5 : 4); !checked) {
    return checked;
  }
  if (atoms_flag != 0 && atoms_flag != 1) {
    return Rejected("MXFP8 expert GEMV expects an atoms flag of 0 or 1");
  }
  if (glu_mode < 0 || glu_mode > 3 || (glu_mode == 0 && weighted)) {
    return Rejected("MXFP8 expert GEMV expects a valid GLU mode");
  }
  const float gate_cap = LlmpOpFloat(node, 2);
  const float up_cap = LlmpOpFloat(node, 3);
  if ((gate_cap != 0.0f || up_cap != 0.0f) &&
      (glu_mode != 1 || !std::isfinite(gate_cap) || !(gate_cap > 0.0f) || !std::isfinite(up_cap) ||
       !(up_cap > 0.0f))) {
    return Rejected("MXFP8 expert GEMV softcap requires SwiGLU with finite positive caps");
  }
  const bool atoms = atoms_flag == 1;
  const bool gated_glu = glu_mode == 1 || glu_mode == 2;
  const ggml_tensor* codes = node->src[0];
  const ggml_tensor* scales = node->src[1];
  const ggml_tensor* x = node->src[2];
  const ggml_tensor* ids = node->src[3];
  const ggml_tensor* slot_weights = weighted ? node->src[4] : nullptr;
  const std::int64_t k = x->ne[0];
  const std::int64_t n = node->ne[0];
  const std::int64_t weight_rows = gated_glu ? 2 * n : n;
  const std::int64_t experts = codes->ne[1];
  const std::int64_t used = ids->ne[0];
  const std::int64_t tokens = ids->ne[1];
  if (k <= 0 || k % 32 != 0 || (atoms && k % 128 != 0) || std::cmp_greater(k, kInt32Max) ||
      n <= 0 || std::cmp_greater(weight_rows, kInt32Max) || experts <= 0 ||
      std::cmp_greater(experts, kInt32Max) || used <= 0 || tokens <= 0 ||
      tokens > kMxfp8MoeGemvMaxTokens ||
      std::cmp_greater(used,
                       (tokens > 1 ? 1024ULL : 65535ULL) / static_cast<std::uint64_t>(tokens))) {
    return Rejected("MXFP8 expert GEMV extents out of range");
  }
  const std::int64_t req_codes = weight_rows * k;
  const std::int64_t req_scales =
      atoms ? static_cast<std::int64_t>(mxfp8::SwizzledScaleBytes(
                  static_cast<std::uint64_t>(weight_rows), static_cast<std::uint64_t>(k)))
            : weight_rows * (k / 32);
  if (!IsBytes(codes) || codes->ne[0] < req_codes || codes->ne[2] != 1 || codes->ne[3] != 1 ||
      codes->nb[0] != 1 || codes->nb[1] % 16 != 0 || std::cmp_less(codes->nb[1], req_codes) ||
      !Aligned(codes, 16) || !IsBytes(scales) || scales->ne[0] < req_scales ||
      scales->ne[1] != experts || scales->ne[2] != 1 || scales->ne[3] != 1 || scales->nb[0] != 1 ||
      std::cmp_less(scales->nb[1], req_scales) || !IsF32(x) ||
      (x->ne[1] != 1 && x->ne[1] != used) || x->ne[2] != tokens || x->ne[3] != 1 || !Packed(x) ||
      !Aligned(x, 16) || ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
      ids->nb[0] != 4 || ids->nb[1] % 4 != 0 || std::cmp_less(ids->nb[1] / 4, used) ||
      std::cmp_greater(ids->nb[1] / 4, kInt32Max) || !Aligned(ids, 4) || !IsF32(node) ||
      !Packed(node) || !Aligned(node, 4) || !Shaped(node, n, used, tokens) ||
      (slot_weights != nullptr &&
       (!IsF32(slot_weights) || !Packed(slot_weights) || !Aligned(slot_weights, sizeof(float)) ||
        !Shaped(slot_weights, 1, used, tokens)))) {
    return Rejected(
        "MXFP8 expert GEMV requires I8 expert codes/scales, packed F32 x, I32 ids, and F32 output");
  }
  if (AnyEmpty({node, codes, scales, x, ids}) || !AllSane({node, codes, scales, x, ids}) ||
      !AllCurrent({node, codes, scales, x, ids}) || !Disjoint(node, codes, false) ||
      !Disjoint(node, scales, false) || !Disjoint(node, x, false) || !Disjoint(node, ids, false) ||
      (slot_weights != nullptr &&
       (AnyEmpty({slot_weights}) || !AllSane({slot_weights}) || !AllCurrent({slot_weights}) ||
        !Disjoint(node, slot_weights, false)))) {
    return Rejected("empty, stale, or overlapping MXFP8 expert GEMV");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMoeGemv(const ggml_tensor* node) {
  const bool sep_scales = IsMoeGemvSeparateScales(node);
  if (sep_scales) {
    const bool relu2 = IsMoeGemvRelu2(node);
    const bool weighted = relu2 && (LlmpOpInt(node, 7) & 4) != 0;
    int expected_src = 4;
    if (relu2) {
      expected_src = weighted ? 6 : 5;
    }
    if (auto checked = CheckCustom(node, LlmpOp::kMoeGemv, expected_src); !checked) {
      return checked;
    }
    const ggml_tensor* codes = node->src[0];
    const ggml_tensor* scales = node->src[1];
    const ggml_tensor* x = node->src[2];
    const ggml_tensor* ids = node->src[3];
    const std::int64_t n = node->ne[0];
    const std::int64_t used = ids->ne[0];
    const std::int64_t t = ids->ne[1];
    const std::int64_t k = x->ne[0];
    const std::int64_t row0 = LlmpOpInt(node, 0);
    const std::int64_t rows = LlmpOpInt(node, 1);
    const bool split_scales = IsMoeGemvSplitScales(node);
    if (!SeparateExpertSlots(codes, scales, codes->ne[1], rows, k, LlmpOpInt(node, 2),
                             LlmpOpInt(node, 3), split_scales) ||
        row0 < 0 || n <= 0 || row0 + n > rows || !ExpertIds(ids, used, t) ||
        t > kMoeGemvSparseMaxTokens || used > 64 || t * used > kMoeGemvMaxSlots || !IsF32(x) ||
        (x->ne[1] != 1 && x->ne[1] != used) || x->ne[2] != t || x->ne[3] != 1 || !Aligned(x, 16) ||
        !IsF32(node) || !Shaped(node, n, used, t) || !Aligned(node, sizeof(float)) ||
        std::cmp_greater(codes->ne[1], kInt32Max)) {
      return Rejected(
          "separate expert codes/scales in CUTLASS layout, F32 activations [k, 1 or used, t] "
          "and ids, into F32 [n, used, t]");
    }
    if (!Disjoint(node, codes, false) || !Disjoint(node, scales, false)) {
      return Rejected("output overlaps expert codes or scales");
    }
    if (!relu2) {
      if (IsMoeGemvPreQuantOut(node) ||
          (IsMoeGemvPreQuantIn(node) && (x->ne[1] != used || k < 32 || (k % 16) != 0))) {
        return Rejected("invalid prequant flags on separate-scales MoeGemv");
      }
      return CheckDense(node, {x}, ids);
    }
    if (IsMoeGemvPreQuantIn(node) ||
        (IsMoeGemvPreQuantOut(node) && (n < 32 || (n % 16) != 0 || !Aligned(node, 16)))) {
      return Rejected("invalid prequant flags on Relu2 MoeGemv");
    }
    const ggml_tensor* up_scale = node->src[4];
    if (LlmpOpInt(node, 6) != static_cast<std::int32_t>(MoeGluKind::kRelu2) || row0 != 0 ||
        rows != n || !Vector(up_scale, codes->ne[1]) || !Aligned(up_scale, sizeof(float))) {
      return Rejected("the Relu2 form: f up rows and F32 up_scale [experts]");
    }
    if (!weighted) {
      return CheckDense(node, {x, up_scale}, ids);
    }
    const ggml_tensor* slot_weights = node->src[5];
    if (!IsF32(slot_weights) || !Shaped(slot_weights, 1, used, t) ||
        !Aligned(slot_weights, sizeof(float))) {
      return Rejected("F32 slot weights [1, used, t]");
    }
    return CheckDense(node, {x, up_scale, slot_weights}, ids);
  }
  const bool swiglu = IsMoeGemvSwiglu(node);
  // The SwiGLU form's sixth operand: the slots' weights [1, used, t],
  // scaling each slot's gate and up products (input-scaled routing).
  const bool weighted = swiglu && node->src[5] != nullptr;
  int expected_src = 3;
  if (swiglu) {
    expected_src = weighted ? 6 : 5;
  }
  if (auto checked = CheckCustom(node, LlmpOp::kMoeGemv, expected_src); !checked) {
    return checked;
  }
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const ggml_tensor* ids = node->src[2];
  const std::int64_t n = node->ne[0];
  const std::int64_t used = ids->ne[0];
  const std::int64_t t = ids->ne[1];
  const std::int64_t k = x->ne[0];
  const std::int64_t row0 = LlmpOpInt(node, 0);
  const std::int64_t rows = LlmpOpInt(node, 1);
  if (!ExpertSlots(w, w->ne[1], rows, k, LlmpOpInt(node, 2), LlmpOpInt(node, 3)) || row0 < 0 ||
      n <= 0 || row0 + n > rows || !ExpertIds(ids, used, t) || t > kMoeGemvSparseMaxTokens ||
      used > 64 || t * used > kMoeGemvMaxSlots || !IsF32(x) ||
      (x->ne[1] != 1 && x->ne[1] != used) || x->ne[2] != t || x->ne[3] != 1 || !Aligned(x, 16) ||
      !IsF32(node) || !Shaped(node, n, used, t) || !Aligned(node, sizeof(float)) ||
      std::cmp_greater(w->ne[1], kInt32Max)) {
    return Rejected(
        "expert weights in the CUTLASS layout, F32 activations [k, 1 or used, t] for at most 16 "
        "tokens and their ids, into F32 [n, used, t]");
  }
  if (!swiglu) {
    if (IsMoeGemvPreQuantOut(node) ||
        (IsMoeGemvPreQuantIn(node) && (x->ne[1] != used || k < 32 || (k % 16) != 0))) {
      return Rejected("invalid prequant flags on MoeGemv");
    }
    return CheckDense(node, {w, x}, ids);
  }
  if (IsMoeGemvPreQuantIn(node) ||
      (IsMoeGemvPreQuantOut(node) && (n < 32 || (n % 16) != 0 || !Aligned(node, 16)))) {
    return Rejected("invalid prequant flags on SwiGLU MoeGemv");
  }
  const ggml_tensor* gate_scale = node->src[3];
  const ggml_tensor* up_scale = node->src[4];
  const float gate_cap = LlmpOpFloat(node, 4);
  const float up_cap = LlmpOpFloat(node, 5);
  const std::int32_t glu_kind = LlmpOpInt(node, 6);
  const bool valid_glu = glu_kind == static_cast<std::int32_t>(MoeGluKind::kSwiGlu) ||
                         (glu_kind == static_cast<std::int32_t>(MoeGluKind::kGeGluTanh) &&
                          gate_cap == 0.0f && up_cap == 0.0f);
  const bool valid_caps =
      (gate_cap == 0.0f && up_cap == 0.0f) ||
      (std::isfinite(gate_cap) && gate_cap > 0.0f && std::isfinite(up_cap) && up_cap > 0.0f);
  if (!valid_glu || !valid_caps || row0 != 0 || rows != 2 * n || !Vector(gate_scale, w->ne[1]) ||
      !Vector(up_scale, w->ne[1]) || !Aligned(gate_scale, sizeof(float)) ||
      !Aligned(up_scale, sizeof(float))) {
    return Rejected("the SwiGLU form: gate rows then as many up rows, F32 scales [experts]");
  }
  if (!weighted) {
    return CheckDense(node, {w, x, gate_scale, up_scale}, ids);
  }
  const ggml_tensor* slot_weights = node->src[5];
  if (!IsF32(slot_weights) || !Shaped(slot_weights, 1, used, t) ||
      !Aligned(slot_weights, sizeof(float))) {
    return Rejected("F32 slot weights [1, used, t]");
  }
  return CheckDense(node, {w, x, gate_scale, up_scale, slot_weights}, ids);
}

std::expected<void, KernelFailure> CheckGdnConv(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGdnConv, 3); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* history = node->src[1];
  const ggml_tensor* weight = node->src[2];
  const std::int64_t channels = x->ne[0];
  const std::int64_t t = x->ne[1];
  const std::int64_t qk = LlmpOpInt(node, 0);
  const std::int64_t head = LlmpOpInt(node, 1);
  const float eps = LlmpOpFloat(node, 2);
  const float scale = LlmpOpFloat(node, 3);
  if ((!IsF32(x) && x->type != GGML_TYPE_BF16 && x->type != GGML_TYPE_F16) ||
      !Shaped(x, channels, t, 1) || !IsF32(weight) || !Shaped(weight, 4, channels, 1) ||
      !IsF32(history) || ggml_nelements(history) != 3 * channels || !IsF32(node) ||
      !Shaped(node, channels, t, 1)) {
    return Rejected(
        "F32, BF16 or F16 rows [channels, t], a 4-tap weight [4, channels] and a history of 3");
  }
  if (head != 128 || qk < 0 || qk % head != 0 || qk > channels || channels % head != 0 ||
      t > 65535 || std::cmp_greater(ggml_nelements(node), kInt32Max) || !std::isfinite(eps) ||
      eps < 0.0f || !std::isfinite(scale)) {
    return Rejected("heads of 128 channels, normalized heads leading, within the kernel's grid");
  }
  for (const ggml_tensor* tensor : {x, history, weight, node}) {
    if (!Aligned(tensor, ggml_type_size(tensor->type))) {
      return Rejected("aligned operands");
    }
  }
  return CheckDense(node, {x, history, weight});
}

std::expected<void, KernelFailure> CheckGdnHistory(const ggml_tensor* node) {
  const bool with_history = node != nullptr && node->src[1] != nullptr;
  if (auto checked = CheckCustom(node, LlmpOp::kGdnHistory, with_history ? 2 : 1); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const auto taps = GdnHistoryTaps(node);
  const auto* history = node->src[1];
  if (!GdnHistoryOperands(x, taps, history) || !IsF32(node) ||
      !Shaped(node,
              static_cast<std::int64_t>(std::uint64_t{taps} * static_cast<std::uint64_t>(x->ne[0])),
              1, 1)) {
    return Rejected(
        "representable F32/BF16/F16 rows and U32 taps, with old history for short chunks");
  }
  for (const auto* tensor : {node, x, history}) {
    if (!tensor) continue;
    if (!GdnHistoryBacked(tensor) || !Aligned(tensor, ggml_type_size(tensor->type)))
      return Rejected("aligned, current and contained history operands");
  }
  return history ? CheckDense(node, {x, history}) : CheckDense(node, {x});
}

std::expected<void, KernelFailure> CheckKdaDecayGate(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kKdaDecayGate, 3); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* dt_b = node->src[1];
  const ggml_tensor* a_in = node->src[2];
  const float out_scale = LlmpOpFloat(node, 0);
  const float a_scale = LlmpOpFloat(node, 1);
  if (!IsF32(node) || !IsF32(x) || !IsF32(dt_b) || !IsF32(a_in) || x->ne[0] <= 0 || x->ne[1] <= 0 ||
      x->ne[2] <= 0 || x->ne[3] != 1 || !Shaped(node, x->ne[0], x->ne[1], x->ne[2]) ||
      !std::isfinite(out_scale) || !std::isfinite(a_scale)) {
    return Rejected("llmp.kda.decay_gate expects finite scales and F32 [D, H, T] operands");
  }
  const std::int64_t d = x->ne[0];
  const std::int64_t h = x->ne[1];
  const std::int64_t t = x->ne[2];
  const auto ud = static_cast<std::uint64_t>(d);
  const auto uh = static_cast<std::uint64_t>(h);
  const auto ut = static_cast<std::uint64_t>(t);
  const auto limit = static_cast<std::uint64_t>(kInt32Max);
  if (ud > limit || uh > limit || ut > limit || ud > limit / uh || (ud * uh) > limit / ut ||
      dt_b->ne[1] != h || dt_b->ne[3] != 1 || (dt_b->ne[0] != d && dt_b->ne[0] != 1) ||
      (dt_b->ne[2] != t && dt_b->ne[2] != 1) || a_in->ne[1] != h || a_in->ne[3] != 1 ||
      (a_in->ne[0] != 1 && a_in->ne[0] != d) || (a_in->ne[2] != 1 && a_in->ne[2] != t)) {
    return Rejected("llmp.kda.decay_gate broadcast dimensions or extent invalid");
  }
  for (const ggml_tensor* tensor : {x, dt_b, a_in, node}) {
    if (!Aligned(tensor, sizeof(float))) {
      return Rejected("llmp.kda.decay_gate aligned operands");
    }
  }
  return CheckDense(node, {x, dt_b, a_in});
}

std::expected<void, KernelFailure> CheckGdnNormGate(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGdnNormGate, 3); !checked) {
    return checked;
  }
  const ggml_tensor* o = node->src[0];
  const ggml_tensor* weight = node->src[1];
  const ggml_tensor* z = node->src[2];
  const std::int64_t d = o->ne[0];
  const std::int64_t heads = o->ne[1];
  const std::int64_t t = o->ne[2];
  const float eps = LlmpOpEps(node);
  const bool quantized = node->type == GGML_TYPE_I8;
  const mxfp8::RowsLayout rows{.k = static_cast<std::uint64_t>(d * heads),
                               .rows = static_cast<std::uint64_t>(t)};
  const auto gate = LlmpOpInt(node, 1);
  if ((gate != 0 && gate != 1) || !IsF32(o) || d != 128 || o->ne[3] != 1 || !Vector(weight, d) ||
      (!IsF32(z) && z->type != GGML_TYPE_BF16) || !Shaped(z, d * heads, t, 1) ||
      (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_BF16 && node->type != GGML_TYPE_F16 &&
       !quantized) ||
      (quantized ? !Shaped(node, static_cast<std::int64_t>(rows.bytes()), 1, 1)
                 : !Shaped(node, d * heads, t, 1)) ||
      !std::isfinite(eps) || eps < 0.0f || std::cmp_greater(heads * t, kInt32Max)) {
    return Rejected(
        "F32 heads [128, heads, t], a weight [128] and an F32 or BF16 gate [128 · heads, t]");
  }
  for (const ggml_tensor* tensor : {o, weight, z}) {
    if (!Aligned(tensor, ggml_type_size(tensor->type))) {
      return Rejected("aligned operands");
    }
  }
  if (!Aligned(node, quantized ? 16 : ggml_type_size(node->type))) {
    return Rejected("an aligned output");
  }
  return CheckDense(node, {o, weight, z});
}

std::expected<void, KernelFailure> CheckGdnGates(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGdnGates, 4); !checked) {
    return checked;
  }
  const ggml_tensor* alpha = node->src[0];
  const ggml_tensor* beta = node->src[1];
  const ggml_tensor* dt_bias = node->src[2];
  const ggml_tensor* ssm_a = node->src[3];
  if (!GdnGatesOperands(alpha, beta, dt_bias, ssm_a) || !IsF32(node) ||
      !Shaped(node, alpha->ne[0], alpha->ne[1], 2)) {
    return Rejected(
        "representable F32 alpha/beta [heads, rows], dt_bias/ssm_a [heads], "
        "output [heads, rows, 2]");
  }
  // Check arbitrary bound strides before Packed/ggml_is_contiguous multiplies them.
  if (!AllSane({node, alpha, beta, dt_bias, ssm_a})) {
    return Rejected("measurable operands and output");
  }
  for (const ggml_tensor* tensor : {node, alpha, beta, dt_bias, ssm_a}) {
    if (!Aligned(tensor, sizeof(float))) {
      return Rejected("aligned F32 operands and output");
    }
  }
  return CheckDense(node, {alpha, beta, dt_bias, ssm_a});
}

std::expected<void, KernelFailure> CheckGdnStep(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGdnStep, 6); !checked) {
    return checked;
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* g = node->src[3];
  const ggml_tensor* beta = node->src[4];
  const ggml_tensor* state = node->src[5];
  for (const ggml_tensor* tensor : {q, k, v, g, beta}) {
    if (!IsF32(tensor)) {
      return Rejected("llmp.gdn.step takes F32 operands");
    }
  }
  // The state F32, F16, or Q16_0 (stored as I16 [130, 128, heads]).
  if (state == nullptr || (state->type != GGML_TYPE_F32 && state->type != GGML_TYPE_F16 &&
                           state->type != GGML_TYPE_I16)) {
    return Rejected("llmp.gdn.step takes an F32, F16, or Q16_0 state");
  }
  if (!IsF32(node) || AnyEmpty({node, q, k, v, g, beta, state}) ||
      !AllSane({node, q, k, v, g, beta, state}) || !AllCurrent({q, k, v})) {
    return Rejected("llmp.gdn.step on an empty, unmeasurable or stale tensor");
  }
  constexpr std::int64_t kS = 128;
  const std::int64_t state_ne0 = state->type == GGML_TYPE_I16 ? kQ16_0BlockI16 : kS;
  const std::int64_t heads = v->ne[1];
  const std::int64_t tokens = v->ne[2];
  if (v->ne[0] != kS || v->ne[3] != 1 || !ggml_are_same_shape(q, k) || q->ne[0] != kS ||
      q->ne[2] != tokens || q->ne[3] != 1 || q->ne[1] <= 0 || heads % q->ne[1] != 0 ||
      !Shaped(g, 1, heads, tokens) || !Shaped(beta, 1, heads, tokens) ||
      !Shaped(state, state_ne0, kS, heads) || !Shaped(node, kS, heads, tokens) || tokens < 1 ||
      tokens > kGatedDeltaNetLanesTokens || heads > 65535) {
    return Rejected(
        "llmp.gdn.step takes one sequence of 128-wide heads, a scalar gate and at most 16 "
        "tokens");
  }
  if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(v) || !ggml_are_same_stride(q, k) ||
      !detail::ElementStrides(q) || !detail::ElementStrides(v) ||
      std::cmp_greater(q->nb[2] / sizeof(float), kInt32Max) ||
      std::cmp_greater(v->nb[2] / sizeof(float), kInt32Max)) {
    return Rejected("llmp.gdn.step needs contiguous rows of q, k and v");
  }
  for (const ggml_tensor* tensor : {q, k, v, g, beta, node}) {
    if (!Aligned(tensor, sizeof(float))) {
      return Rejected("llmp.gdn.step operands at misaligned addresses");
    }
  }
  const std::size_t state_align =
      state->type == GGML_TYPE_I16 ? sizeof(float) : ggml_type_size(state->type);
  if (!Aligned(state, state_align)) {
    return Rejected("llmp.gdn.step's state at a misaligned address");
  }
  // The state is written in place: nothing else it reads may share its
  // bytes, nor the output.
  for (const ggml_tensor* tensor : {q, k, v, g, beta}) {
    if (!Disjoint(state, tensor, /*in_place=*/false) || !Disjoint(node, tensor, false)) {
      return Rejected("llmp.gdn.step's state and output overlap an operand");
    }
  }
  return CheckDense(node, {g, beta, state});
}

namespace {
// An owner cohort's in-place states: each packed F32 of `elements`, aligned,
// current, disjoint from every other and from each of `reads` and the node.
std::expected<void, KernelFailure> CheckOwnerStates(const ggml_tensor* node, std::size_t first,
                                                    std::size_t count,
                                                    std::initializer_list<const ggml_tensor*> reads,
                                                    std::int64_t elements, bool f16 = false) {
  const auto states = [&](std::size_t i) -> const ggml_tensor* { return node->src[first + i]; };
  // F32, or (`f16`) every owner's F16 or Q16_0 (I16): a recurrent state.
  const ggml_type type = states(0) != nullptr ? states(0)->type : GGML_TYPE_COUNT;
  if (type != GGML_TYPE_F32 && (!f16 || (type != GGML_TYPE_F16 && type != GGML_TYPE_I16))) {
    return Rejected("F32 owner states (or F16/Q16_0 recurrent states)");
  }
  const std::int64_t expected_elements =
      type == GGML_TYPE_I16 ? (elements / kQ16_0BlockElements) * kQ16_0BlockI16 : elements;
  const std::size_t align = type == GGML_TYPE_I16 ? sizeof(float) : ggml_type_size(type);
  for (std::size_t i = 0; i < count; ++i) {
    const ggml_tensor* s = states(i);
    if (s == nullptr || s->type != type || ggml_nelements(s) != expected_elements || !Packed(s) ||
        AnyEmpty({s}) || !AllSane({s}) || !AllCurrent({s}) || !Aligned(s, align)) {
      return Rejected("packed, current, aligned owner states of one type and the cohort's size");
    }
    if (!Disjoint(node, s, false)) return Rejected("an owner state overlaps the output");
    for (const ggml_tensor* r : reads) {
      if (!Disjoint(s, r, false)) return Rejected("an owner state overlaps an operand");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (!Disjoint(s, states(j), false)) return Rejected("two owners' states overlap");
    }
  }
  return {};
}

// The owner count a cohort node records, within kGdnOwnersMax, and its
// operands: `fixed` then one state an owner.
std::optional<int> OwnersOf(const ggml_tensor* node, LlmpOp op, int index, int fixed) {
  if (node == nullptr || LlmpOpOf(node) != op) return std::nullopt;
  const int owners = LlmpOpInt(node, index);
  if (owners < 1 || owners > kGdnOwnersMax || !CheckCustom(node, op, fixed + owners)) {
    return std::nullopt;
  }
  return owners;
}
}  // namespace

std::expected<void, KernelFailure> CheckGdnOwnersConv(const ggml_tensor* node) {
  const auto owners = OwnersOf(node, LlmpOp::kGdnOwnersConv, 4, 2);
  if (!owners) return Rejected("llmp.gdn.owners_conv: one history for each of 1 to 7 owners");
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weight = node->src[1];
  const std::int64_t channels = x->ne[0];
  const std::int64_t total = x->ne[1];
  const std::int64_t qk = LlmpOpInt(node, 0);
  const std::int64_t head = LlmpOpInt(node, 1);
  const float eps = LlmpOpFloat(node, 2);
  const float scale = LlmpOpFloat(node, 3);
  const std::int32_t write = LlmpOpInt(node, 5);
  if ((write != 0 && write != 1) ||
      (!IsF32(x) && x->type != GGML_TYPE_BF16 && x->type != GGML_TYPE_F16) ||
      !Shaped(x, channels, total, 1) || total % *owners != 0 || !IsF32(weight) ||
      !Shaped(weight, 4, channels, 1) || !IsF32(node) || !Shaped(node, channels, total, 1)) {
    return Rejected(
        "F32, BF16 or F16 rows [channels, owners · n] and a 4-tap weight [4, channels]");
  }
  if (head != 128 || qk < 0 || qk % head != 0 || qk > channels || channels % head != 0 ||
      std::cmp_greater(ggml_nelements(node), kInt32Max) || !std::isfinite(eps) || eps < 0.0f ||
      !std::isfinite(scale)) {
    return Rejected("heads of 128 channels, normalized heads leading, within the kernel's grid");
  }
  for (const ggml_tensor* tensor : {x, weight, node}) {
    if (!Aligned(tensor, ggml_type_size(tensor->type))) return Rejected("aligned operands");
  }
  if (auto dense = CheckDense(node, {x, weight}); !dense) return dense;
  return CheckOwnerStates(node, 2, static_cast<std::size_t>(*owners), {x, weight}, 3 * channels);
}

namespace {
std::expected<void, KernelFailure> CheckOwnersStepImpl(const ggml_tensor* node, LlmpOp expected_op,
                                                       std::int64_t g_dim, bool f16_state) {
  const auto owners = OwnersOf(node, expected_op, 0, 3);
  if (!owners) return Rejected("owners_step: one state for each of 1 to 7 owners");
  constexpr std::int64_t kS = 128;
  const ggml_tensor* conv = node->src[0];
  const ggml_tensor* g = node->src[1];
  const ggml_tensor* beta = node->src[2];
  const std::int64_t k_heads = LlmpOpInt(node, 1);
  const std::int64_t grouped = LlmpOpInt(node, 2);
  const std::int32_t write = LlmpOpInt(node, 3);
  const std::int64_t heads = g->ne[1];
  const std::int64_t total = conv->ne[1];
  if ((write != 0 && write != 1) || !IsF32(conv) || !IsF32(g) || !IsF32(beta) || !IsF32(node) ||
      k_heads <= 0 || (grouped != 0 && grouped != 1) || heads <= 0 || heads > 65535 ||
      heads % k_heads != 0 || !Shaped(conv, ((2 * k_heads) + heads) * kS, total, 1) ||
      total % *owners != 0 || total / *owners > kGatedDeltaNetLanesTokens ||
      !Shaped(g, g_dim, heads, total) || !Shaped(beta, 1, heads, total) ||
      !Shaped(node, kS, heads, total) || std::cmp_greater(ggml_nelements(conv), kInt32Max)) {
    return Rejected(
        "owners_step takes F32 q, k and v channels of 128-wide heads and at most 16 tokens an "
        "owner");
  }
  for (const ggml_tensor* tensor : {conv, g, beta, node}) {
    if (!Aligned(tensor, sizeof(float))) return Rejected("aligned operands");
  }
  if (auto dense = CheckDense(node, {conv, g, beta}); !dense) return dense;
  return CheckOwnerStates(node, 3, static_cast<std::size_t>(*owners), {conv, g, beta},
                          kS * kS * heads, f16_state);
}

std::expected<void, KernelFailure> CheckOwnersCommitStepImpl(const ggml_tensor* node,
                                                             LlmpOp expected_op,
                                                             std::int64_t gate_width_mult,
                                                             bool allow_half_state) {
  if (node == nullptr || LlmpOpOf(node) != expected_op || !Bound(node)) {
    return Rejected("owners_commit_step: wrong op");
  }
  constexpr std::int64_t kS = 128;
  const int owners = LlmpOpInt(node, 0);
  const int k_heads = LlmpOpInt(node, 1);
  const int max_rows = LlmpOpInt(node, 2);
  const int first_owner = LlmpOpInt(node, 3);
  const int grouped = LlmpOpInt(node, 4);
  if (owners < 1 || owners > kGdnOwnersCommitStepMax || k_heads <= 0 || max_rows < 1 ||
      max_rows > kGatedDeltaNetLanesTokens || first_owner < 0 || (grouped != 0 && grouped != 1)) {
    return Rejected("owners_commit_step: 1 to 4 owners with 1..16 max_rows");
  }
  const int gb_slot = 1 + (2 * owners);
  for (int i = 0; i < gb_slot; ++i) {
    if (!Bound(node->src[i])) {
      return Rejected("owners_commit_step: unbound operand");
    }
  }
  const ggml_tensor* gb = node->src[gb_slot];
  if (gb == nullptr || gb->op != GGML_OP_NONE ||
      (gb_slot + 1 < GGML_MAX_SRC && node->src[gb_slot + 1] != nullptr)) {
    return Rejected("owners_commit_step: invalid gate/beta bundle");
  }
  for (int i = 0; i < 2 * owners; ++i) {
    if (!Bound(gb->src[i])) {
      return Rejected("owners_commit_step: unbound gate/beta operand");
    }
  }
  if (2 * owners < GGML_MAX_SRC && gb->src[2 * owners] != nullptr) {
    return Rejected("owners_commit_step: extra gate/beta operands");
  }
  const ggml_tensor* pos = node->src[0];
  if (pos->type != GGML_TYPE_I32 || pos->ne[0] < std::int64_t{first_owner + owners} * max_rows ||
      pos->ne[1] != 1 || pos->ne[2] != 1 || pos->ne[3] != 1 || !ggml_is_contiguous(pos) ||
      !Aligned(pos, sizeof(std::int32_t))) {
    return Rejected("owners_commit_step: contiguous I32 positions");
  }
  const ggml_tensor* lead_state = node->src[1];
  const ggml_type st_type = lead_state->type;
  if (st_type != GGML_TYPE_F32 &&
      (!allow_half_state || (st_type != GGML_TYPE_F16 && st_type != GGML_TYPE_I16))) {
    return Rejected(allow_half_state ? "owners_commit_step: F32, F16 or Q16_0 state"
                                     : "owners_commit_step: F32 state");
  }
  const std::size_t st_align = st_type == GGML_TYPE_I16 ? sizeof(float) : ggml_type_size(st_type);
  const std::int64_t heads = gb->src[1]->ne[0];
  if (heads <= 0 || heads > 65535 || heads % k_heads != 0) {
    return Rejected("owners_commit_step: valid head counts");
  }
  const std::int64_t channels = ((2 * k_heads) + heads) * kS;
  const std::int64_t want_state_elems =
      st_type == GGML_TYPE_I16 ? (kS * heads * kQ16_0BlockI16) : (kS * kS * heads);
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* st = node->src[1 + o];
    const ggml_tensor* conv = node->src[1 + owners + o];
    const ggml_tensor* g = gb->src[2 * o];
    const ggml_tensor* b = gb->src[(2 * o) + 1];
    if (st->type != st_type || !ggml_is_contiguous(st) || ggml_nelements(st) != want_state_elems ||
        !Aligned(st, st_align) || !IsF32(conv) || !IsF32(g) || !IsF32(b) ||
        !ggml_is_contiguous(conv) || !ggml_is_contiguous(g) || !ggml_is_contiguous(b) ||
        !Aligned(conv, sizeof(float)) || !Aligned(g, sizeof(float)) || !Aligned(b, sizeof(float)) ||
        !Shaped(conv, channels, max_rows, 1) || !Shaped(g, gate_width_mult * heads, max_rows, 1) ||
        !Shaped(b, heads, max_rows, 1)) {
      return Rejected("owners_commit_step: matching state, conv, gate and beta");
    }
  }
  return {};
}
}  // namespace

std::expected<void, KernelFailure> CheckGdnOwnersStep(const ggml_tensor* node) {
  return CheckOwnersStepImpl(node, LlmpOp::kGdnOwnersStep, /*g_dim=*/1, /*f16_state=*/true);
}

std::expected<void, KernelFailure> CheckKdaOwnersStep(const ggml_tensor* node) {
  return CheckOwnersStepImpl(node, LlmpOp::kKdaOwnersStep, /*g_dim=*/128, /*f16_state=*/false);
}

std::expected<void, KernelFailure> CheckGdnOwnersCommitHist(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kGdnOwnersCommitHist) {
    return Rejected("llmp.gdn.owners_commit_hist: wrong op");
  }
  const int owners = LlmpOpInt(node, 0);
  const int max_rows = LlmpOpInt(node, 1);
  const int first_owner = LlmpOpInt(node, 2);
  const int taps = LlmpOpInt(node, 3);
  if (owners < 1 || owners > kGdnOwnersCommitHistMax || max_rows < 1 || first_owner < 0 ||
      taps < 1 || taps > 16 || !CheckCustom(node, LlmpOp::kGdnOwnersCommitHist, 1 + (2 * owners))) {
    return Rejected("llmp.gdn.owners_commit_hist: 1 to 5 owners with 1 to 16 taps");
  }
  const ggml_tensor* pos = node->src[0];
  if (pos->type != GGML_TYPE_I32 || pos->ne[0] < std::int64_t{first_owner + owners} * max_rows ||
      pos->ne[1] != 1 || pos->ne[2] != 1 || pos->ne[3] != 1 || !ggml_is_contiguous(pos) ||
      !Aligned(pos, sizeof(std::int32_t))) {
    return Rejected("llmp.gdn.owners_commit_hist: contiguous I32 positions");
  }
  const std::int64_t channels = node->src[2]->ne[0];
  if (channels <= 0 || channels % 128 != 0) {
    return Rejected("llmp.gdn.owners_commit_hist: channels divisible by 128");
  }
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* h = node->src[1 + (2 * o)];
    const ggml_tensor* qkv = node->src[2 + (2 * o)];
    if (!IsF32(h) || !IsF32(qkv) || !ggml_is_contiguous(h) || !ggml_is_contiguous(qkv) ||
        ggml_nelements(h) != channels * taps || !Shaped(qkv, channels, max_rows, 1) ||
        !Aligned(h, sizeof(float)) || !Aligned(qkv, sizeof(float))) {
      return Rejected("llmp.gdn.owners_commit_hist: aligned F32 history and qkv");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckGdnOwnersCommitStep(const ggml_tensor* node) {
  return CheckOwnersCommitStepImpl(node, LlmpOp::kGdnOwnersCommitStep, /*gate_width_mult=*/1,
                                   /*allow_half_state=*/true);
}

std::expected<void, KernelFailure> CheckKdaOwnersCommitStep(const ggml_tensor* node) {
  return CheckOwnersCommitStepImpl(node, LlmpOp::kKdaOwnersCommitStep, /*gate_width_mult=*/128,
                                   /*allow_half_state=*/false);
}

bool GdnOwnersStepNormGatePairs(const ggml_tensor* step, const ggml_tensor* norm_gate) {
  if (step == nullptr || norm_gate == nullptr || LlmpOpOf(step) != LlmpOp::kGdnOwnersStep ||
      LlmpOpOf(norm_gate) != LlmpOp::kGdnNormGate || norm_gate->src[0] != step) {
    return false;
  }
  const std::int32_t owners = LlmpOpInt(step, 0);
  if (owners <= 0 || owners > kGdnOwnersMax) return false;
  const ggml_tensor* conv = step->src[0];
  if (conv == nullptr || conv->ne[1] <= 0 || conv->ne[1] % owners != 0 ||
      conv->ne[1] / owners > kGatedDeltaNetLanesTokens) {
    return false;
  }
  return true;
}

std::expected<void, KernelFailure> CheckGdnOwnersStepNormGate(const ggml_tensor* step,
                                                              const ggml_tensor* norm_gate) {
  if (auto checked = CheckGdnOwnersStep(step); !checked) return checked;
  if (auto checked = CheckGdnNormGate(norm_gate); !checked) return checked;
  if (!GdnOwnersStepNormGatePairs(step, norm_gate)) {
    return Rejected(
        "llmp.gdn.owners_step_norm_gate requires paired 1..16-row/owner owners_step and norm_gate");
  }
  const int owners = static_cast<int>(LlmpOpInt(step, 0));
  const ggml_tensor* conv = step->src[0];
  const ggml_tensor* g = step->src[1];
  const ggml_tensor* beta = step->src[2];
  const ggml_tensor* weight = norm_gate->src[1];
  const ggml_tensor* z = norm_gate->src[2];
  if (!Disjoint(norm_gate, conv, false) || !Disjoint(norm_gate, g, false) ||
      !Disjoint(norm_gate, beta, false)) {
    return Rejected("llmp.gdn.owners_step_norm_gate output overlaps step operand");
  }
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* st = step->src[3 + o];
    if (!Disjoint(norm_gate, st, false) || !Disjoint(st, weight, false) ||
        !Disjoint(st, z, false)) {
      return Rejected("llmp.gdn.owners_step_norm_gate state overlaps norm_gate operand");
    }
  }
  return {};
}

bool GdnStepNormGatePairs(const ggml_tensor* step, const ggml_tensor* norm_gate) {
  if (step == nullptr || norm_gate == nullptr || LlmpOpOf(step) != LlmpOp::kGdnStep ||
      LlmpOpOf(norm_gate) != LlmpOp::kGdnNormGate || norm_gate->src[0] != step) {
    return false;
  }
  const bool write = LlmpOpInt(step, 0) != 1;
  const bool state_only = write && LlmpOpInt(step, 1) == 1;
  if (state_only) return false;
  const ggml_tensor* v = step->src[2];
  if (v == nullptr || v->ne[2] < 1 || v->ne[2] > kGatedDeltaNetLanesTokens) return false;
  return true;
}

std::expected<void, KernelFailure> CheckGdnStepNormGate(const ggml_tensor* step,
                                                        const ggml_tensor* norm_gate) {
  if (auto checked = CheckGdnStep(step); !checked) return checked;
  if (auto checked = CheckGdnNormGate(norm_gate); !checked) return checked;
  if (!GdnStepNormGatePairs(step, norm_gate)) {
    return Rejected(
        "llmp.gdn.step_norm_gate requires paired non-state-only gdn.step and norm_gate");
  }
  const ggml_tensor* q = step->src[0];
  const ggml_tensor* k = step->src[1];
  const ggml_tensor* v = step->src[2];
  const ggml_tensor* g = step->src[3];
  const ggml_tensor* beta = step->src[4];
  const ggml_tensor* st = step->src[5];
  const ggml_tensor* weight = norm_gate->src[1];
  const ggml_tensor* z = norm_gate->src[2];
  for (const ggml_tensor* t : {q, k, v, g, beta, st}) {
    if (!Disjoint(norm_gate, t, false)) {
      return Rejected("llmp.gdn.step_norm_gate output overlaps step operand");
    }
  }
  if (!Disjoint(st, weight, false) || !Disjoint(st, z, false)) {
    return Rejected("llmp.gdn.step_norm_gate state overlaps norm_gate operand");
  }
  return {};
}

bool KdaChunkNormGatePairs(const ggml_tensor* chunk, const ggml_tensor* norm_gate) {
  if (chunk == nullptr || norm_gate == nullptr || LlmpOpOf(chunk) != LlmpOp::kKdaFusedStep ||
      LlmpOpOf(norm_gate) != LlmpOp::kGdnNormGate || norm_gate->src[0] != chunk) {
    return false;
  }
  if (norm_gate->type != GGML_TYPE_F32 && norm_gate->type != GGML_TYPE_BF16 &&
      norm_gate->type != GGML_TYPE_F16 && norm_gate->type != GGML_TYPE_I8) {
    return false;
  }
  const bool write = LlmpOpInt(chunk, 0) != 1;
  const bool state_only = write && LlmpOpInt(chunk, 1) == 1;
  if (state_only) return false;
  const ggml_tensor* v = chunk->src[2];
  if (norm_gate->type == GGML_TYPE_I8 && (v == nullptr || v->ne[3] != 1)) return false;
  return v != nullptr && v->ne[0] == 128 && v->ne[2] >= kKdaChunkTokens;
}

std::expected<void, KernelFailure> CheckKdaChunkNormGate(const ggml_tensor* chunk,
                                                         const ggml_tensor* norm_gate) {
  if (auto checked = CheckKdaFusedChunk(chunk); !checked) return checked;
  if (auto checked = CheckGdnNormGate(norm_gate); !checked) return checked;
  if (!KdaChunkNormGatePairs(chunk, norm_gate)) {
    return Rejected(
        "llmp.kda.chunk_norm_gate requires paired non-state-only kda.fused_chunk (d=128) and "
        "F32/BF16/F16/I8 norm_gate");
  }
  const ggml_tensor* q = chunk->src[0];
  const ggml_tensor* k = chunk->src[1];
  const ggml_tensor* v = chunk->src[2];
  const ggml_tensor* g = chunk->src[3];
  const ggml_tensor* beta = chunk->src[4];
  const ggml_tensor* st = chunk->src[5];
  const ggml_tensor* weight = norm_gate->src[1];
  const ggml_tensor* z = norm_gate->src[2];
  for (const ggml_tensor* t : {q, k, v, g, beta, st}) {
    if (!Disjoint(norm_gate, t, false)) {
      return Rejected("llmp.kda.chunk_norm_gate output overlaps chunk operand");
    }
  }
  if (!Disjoint(st, weight, false) || !Disjoint(st, z, false)) {
    return Rejected("llmp.kda.chunk_norm_gate state overlaps norm_gate operand");
  }
  return {};
}

bool KdaDecayChunkPairs(const ggml_tensor* decay, const ggml_tensor* chunk) {
  if (decay == nullptr || chunk == nullptr || LlmpOpOf(decay) != LlmpOp::kKdaDecayGate ||
      chunk->src[3] != decay) {
    return false;
  }
  const bool is_fused = LlmpOpOf(chunk) == LlmpOp::kKdaFusedStep;
  const bool is_plain = chunk->op == GGML_OP_GATED_DELTA_NET && KdaChunkFits(chunk);
  if (!is_fused && !is_plain) return false;
  const ggml_tensor* v = chunk->src[2];
  return v != nullptr && (v->ne[0] == 64 || v->ne[0] == 128) && v->ne[2] >= kKdaChunkTokens &&
         v->ne[3] == 1;
}

std::expected<void, KernelFailure> CheckKdaDecayChunk(const ggml_tensor* decay,
                                                      const ggml_tensor* chunk) {
  if (auto checked = CheckKdaDecayGate(decay); !checked) return checked;
  if (chunk == nullptr) {
    return Rejected("llmp.kda.decay_chunk requires non-null chunk");
  }
  const bool is_fused = LlmpOpOf(chunk) == LlmpOp::kKdaFusedStep;
  if (is_fused) {
    if (auto checked = CheckKdaFusedChunk(chunk); !checked) return checked;
  } else {
    if (auto checked = CheckKdaChunk(chunk); !checked) return checked;
  }
  if (!KdaDecayChunkPairs(decay, chunk)) {
    return Rejected(
        "llmp.kda.decay_chunk requires paired kda.decay_gate feeding a 64/128-wide kda chunk");
  }
  const ggml_tensor* alpha = decay->src[0];
  const ggml_tensor* dt_b = decay->src[1];
  const ggml_tensor* a_in = decay->src[2];
  if (!AlignedEverywhere(alpha, 16) || (dt_b->ne[0] != 1 && !AlignedEverywhere(dt_b, 16)) ||
      (a_in->ne[0] != 1 && !AlignedEverywhere(a_in, 16))) {
    return Rejected(
        "llmp.kda.decay_chunk requires 16-byte aligned alpha and non-broadcast dt_b/a_in");
  }
  const ggml_tensor* st = chunk->src[5];
  for (const ggml_tensor* t : {alpha, dt_b, a_in}) {
    if (!Disjoint(chunk, t, false) || !Disjoint(st, t, false)) {
      return Rejected("llmp.kda.decay_chunk output or state overlaps decay_gate operand");
    }
  }
  return {};
}

bool KdaDecayChunkNormGatePairs(const ggml_tensor* decay, const ggml_tensor* chunk,
                                const ggml_tensor* norm_gate) {
  return KdaDecayChunkPairs(decay, chunk) && KdaChunkNormGatePairs(chunk, norm_gate);
}

std::expected<void, KernelFailure> CheckKdaDecayChunkNormGate(const ggml_tensor* decay,
                                                              const ggml_tensor* chunk,
                                                              const ggml_tensor* norm_gate) {
  if (auto checked = CheckKdaDecayChunk(decay, chunk); !checked) return checked;
  if (auto checked = CheckKdaChunkNormGate(chunk, norm_gate); !checked) return checked;
  for (const ggml_tensor* t : {decay->src[0], decay->src[1], decay->src[2]}) {
    if (!Disjoint(norm_gate, t, false)) {
      return Rejected("llmp.kda.decay_chunk_norm_gate output overlaps decay_gate operand");
    }
  }
  return {};
}

bool KdaConvChunkPairs(const ggml_tensor* conv, const ggml_tensor* chunk) {
  if (conv == nullptr || chunk == nullptr || LlmpOpOf(conv) != LlmpOp::kGdnConv) {
    return false;
  }
  const bool is_fused = LlmpOpOf(chunk) == LlmpOp::kKdaFusedStep;
  const bool is_plain = chunk->op == GGML_OP_GATED_DELTA_NET && KdaChunkFits(chunk);
  if (!is_fused && !is_plain) return false;
  const ggml_tensor* q = chunk->src[0];
  const ggml_tensor* k = chunk->src[1];
  const ggml_tensor* v = chunk->src[2];
  if (q == nullptr || k == nullptr || v == nullptr) return false;
  if (v->ne[0] != 128 || v->ne[2] < kKdaChunkTokens || v->ne[3] != 1 || q->ne[3] != 1 ||
      k->ne[3] != 1) {
    return false;
  }
  const std::int64_t hk = q->ne[1];
  const std::int64_t hv = v->ne[1];
  const std::int64_t t = v->ne[2];
  const std::int64_t ch = conv->ne[0];
  const std::int64_t qk_channels = LlmpOpInt(conv, 0);
  const std::int64_t head = LlmpOpInt(conv, 1);
  if (head != 128 || hk <= 0 || hv <= 0 || qk_channels != 2 * hk * 128 || conv->ne[1] != t ||
      ch < (2 * hk + hv) * 128) {
    return false;
  }
  if (q->view_src != conv || k->view_src != conv || v->view_src != conv || !IsF32(q) || !IsF32(k) ||
      !IsF32(v)) {
    return false;
  }
  const auto check_nb = [ch](const ggml_tensor* u) {
    return u->nb[0] == sizeof(float) && u->nb[1] == 128 * sizeof(float) &&
           u->nb[2] == static_cast<std::size_t>(ch) * sizeof(float);
  };
  if (!check_nb(q) || !check_nb(k) || !check_nb(v)) return false;
  if (q->view_offs != 0 || k->view_offs != static_cast<std::size_t>(hk * 128) * sizeof(float) ||
      v->view_offs != static_cast<std::size_t>(2 * hk * 128) * sizeof(float)) {
    return false;
  }
  return q->ne[0] == 128 && q->ne[2] == t && k->ne[0] == 128 && k->ne[1] == hk && k->ne[2] == t;
}

namespace {

std::expected<void, KernelFailure> CheckKdaConvDecayChunkImpl(const ggml_tensor* conv,
                                                              const ggml_tensor* decay,
                                                              const ggml_tensor* chunk,
                                                              bool check_chunk_out) {
  if (auto checked = CheckGdnConv(conv); !checked) return checked;
  if (chunk == nullptr) {
    return Rejected("llmp.kda.conv_decay_chunk requires non-null chunk");
  }
  if (decay != nullptr) {
    if (auto checked = CheckKdaDecayChunk(decay, chunk); !checked) return checked;
  } else {
    const bool is_fused = LlmpOpOf(chunk) == LlmpOp::kKdaFusedStep;
    if (is_fused) {
      if (auto checked = CheckKdaFusedChunk(chunk); !checked) return checked;
    } else {
      if (auto checked = CheckKdaChunk(chunk); !checked) return checked;
    }
  }
  if (!KdaConvChunkPairs(conv, chunk)) {
    return Rejected(
        "llmp.kda.conv_decay_chunk requires paired gdn.conv feeding a 128-wide kda chunk");
  }
  const ggml_tensor* x = conv->src[0];
  const std::size_t elem_bytes = ggml_type_size(x->type);
  if (!AlignedEverywhere(x, 4 * elem_bytes)) {
    return Rejected("llmp.kda.conv_decay_chunk requires 4-element-aligned conv input");
  }
  const ggml_tensor* st = chunk->src[5];
  for (const ggml_tensor* t : {conv->src[0], conv->src[1], conv->src[2]}) {
    if ((check_chunk_out && !Disjoint(chunk, t, false)) || !Disjoint(st, t, false)) {
      return Rejected("llmp.kda.conv_decay_chunk output or state overlaps conv operand");
    }
  }
  return {};
}

}  // namespace

std::expected<void, KernelFailure> CheckKdaConvDecayChunk(const ggml_tensor* conv,
                                                          const ggml_tensor* decay,
                                                          const ggml_tensor* chunk) {
  return CheckKdaConvDecayChunkImpl(conv, decay, chunk, /*check_chunk_out=*/true);
}

std::expected<void, KernelFailure> CheckKdaConvDecayChunkNormGate(const ggml_tensor* conv,
                                                                  const ggml_tensor* decay,
                                                                  const ggml_tensor* chunk,
                                                                  const ggml_tensor* norm_gate) {
  if (auto checked = CheckKdaConvDecayChunkImpl(conv, decay, chunk, /*check_chunk_out=*/false);
      !checked) {
    return checked;
  }
  if (auto checked = CheckGdnNormGate(norm_gate); !checked) return checked;
  if (!KdaChunkNormGatePairs(chunk, norm_gate)) {
    return Rejected(
        "llmp.kda.conv_decay_chunk_norm_gate requires paired non-state-only kda.fused_chunk "
        "(d=128) and F32/BF16/F16/I8 norm_gate");
  }
  const ggml_tensor* st = chunk->src[5];
  if (!Disjoint(norm_gate, chunk->src[4], false) || !Disjoint(norm_gate, st, false) ||
      !Disjoint(st, norm_gate->src[1], false) || !Disjoint(st, norm_gate->src[2], false)) {
    return Rejected("llmp.kda.conv_decay_chunk_norm_gate output/state overlaps operand");
  }
  for (const ggml_tensor* t : {conv->src[0], conv->src[1], conv->src[2]}) {
    if (!Disjoint(norm_gate, t, false)) {
      return Rejected("llmp.kda.conv_decay_chunk_norm_gate output overlaps conv operand");
    }
  }
  if (decay != nullptr) {
    for (const ggml_tensor* t : {decay->src[0], decay->src[1], decay->src[2]}) {
      if (!Disjoint(norm_gate, t, false)) {
        return Rejected("llmp.kda.conv_decay_chunk_norm_gate output overlaps decay_gate operand");
      }
    }
  } else if (!Disjoint(norm_gate, chunk->src[3], false)) {
    return Rejected("llmp.kda.conv_decay_chunk_norm_gate output overlaps gate operand");
  }
  return {};
}

bool KdaOwnersStepDecayPairs(const ggml_tensor* decay, const ggml_tensor* step) {
  if (decay == nullptr || step == nullptr || LlmpOpOf(decay) != LlmpOp::kKdaDecayGate ||
      LlmpOpOf(step) != LlmpOp::kKdaOwnersStep) {
    return false;
  }
  const int owners = LlmpOpInt(step, 0);
  const ggml_tensor* conv = step->src[0];
  const ggml_tensor* g = step->src[1];
  if (owners < 1 || conv == nullptr || g == nullptr || conv->ne[1] != owners) return false;
  const bool feeds_g =
      g == decay || (g->view_src == decay && g->view_offs == 0 && ggml_is_contiguous(g) &&
                     ggml_nelements(g) == ggml_nelements(decay));
  return feeds_g && decay->ne[0] == 128 && decay->ne[1] == g->ne[1] && decay->ne[2] == owners;
}

bool KdaOwnersStepBetaSigmoidPairs(const ggml_tensor* beta_sig, const ggml_tensor* step) {
  if (beta_sig == nullptr || step == nullptr || beta_sig->op != GGML_OP_UNARY ||
      ggml_get_unary_op(beta_sig) != GGML_UNARY_OP_SIGMOID ||
      LlmpOpOf(step) != LlmpOp::kKdaOwnersStep) {
    return false;
  }
  const ggml_tensor* beta_raw = beta_sig->src[0];
  if (beta_raw == nullptr || !IsF32(beta_sig) || !IsF32(beta_raw) ||
      !ggml_is_contiguous(beta_sig) || !ggml_is_contiguous(beta_raw) ||
      ggml_nelements(beta_raw) != ggml_nelements(beta_sig)) {
    return false;
  }
  const int owners = LlmpOpInt(step, 0);
  const ggml_tensor* conv = step->src[0];
  const ggml_tensor* beta = step->src[2];
  if (owners < 1 || conv == nullptr || beta == nullptr || conv->ne[1] != owners) return false;
  const bool feeds_beta = beta == beta_sig || (beta->view_src == beta_sig && beta->view_offs == 0 &&
                                               ggml_is_contiguous(beta) &&
                                               ggml_nelements(beta) == ggml_nelements(beta_sig));
  return feeds_beta;
}

std::expected<void, KernelFailure> CheckKdaOwnersStepFused(const ggml_tensor* decay,
                                                           const ggml_tensor* beta_sig,
                                                           const ggml_tensor* step) {
  if (decay == nullptr && beta_sig == nullptr) {
    return Rejected("llmp.kda.owners_step_fused requires decay_gate and/or sigmoid(beta)");
  }
  if (auto checked = CheckKdaOwnersStep(step); !checked) return checked;
  const int owners = LlmpOpInt(step, 0);
  if (decay != nullptr) {
    if (auto checked = CheckKdaDecayGate(decay); !checked) return checked;
    if (!KdaOwnersStepDecayPairs(decay, step)) {
      return Rejected(
          "llmp.kda.owners_step_fused requires paired kda.decay_gate feeding single-token "
          "owners_step");
    }
    for (const ggml_tensor* t : {decay->src[0], decay->src[1], decay->src[2]}) {
      if (!Disjoint(step, t, false)) {
        return Rejected("llmp.kda.owners_step_fused output overlaps decay_gate operand");
      }
      for (int o = 0; o < owners; ++o) {
        if (!Disjoint(step->src[3 + o], t, false)) {
          return Rejected("llmp.kda.owners_step_fused state overlaps decay_gate operand");
        }
      }
    }
  }
  if (beta_sig != nullptr) {
    if (!KdaOwnersStepBetaSigmoidPairs(beta_sig, step)) {
      return Rejected(
          "llmp.kda.owners_step_fused requires paired contiguous F32 sigmoid feeding single-token "
          "owners_step");
    }
    const ggml_tensor* beta_raw = beta_sig->src[0];
    if (AnyEmpty({beta_sig, beta_raw}) || !AllSane({beta_sig, beta_raw}) ||
        !AllCurrent({beta_raw}) || !Aligned(beta_raw, sizeof(float))) {
      return Rejected("llmp.kda.owners_step_fused beta_raw must be backed and aligned");
    }
    if (!Disjoint(step, beta_raw, false)) {
      return Rejected("llmp.kda.owners_step_fused output overlaps beta_raw");
    }
    for (int o = 0; o < owners; ++o) {
      if (!Disjoint(step->src[3 + o], beta_raw, false)) {
        return Rejected("llmp.kda.owners_step_fused state overlaps beta_raw");
      }
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckQ16_0Decode(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQ16_0Decode, 1); !checked) return checked;
  const ggml_tensor* src = node->src[0];
  if (src == nullptr || src->type != GGML_TYPE_I16 || !IsF32(node) || AnyEmpty({node, src}) ||
      !AllSane({node, src}) || !AllCurrent({src})) {
    return Rejected("llmp.q16_0.decode takes packed I16 Q16_0 blocks into packed F32");
  }
  if (src->ne[0] % kQ16_0BlockI16 != 0 ||
      node->ne[0] != (src->ne[0] / kQ16_0BlockI16) * kQ16_0BlockElements ||
      node->ne[1] != src->ne[1] || node->ne[2] != src->ne[2] || node->ne[3] != src->ne[3] ||
      std::cmp_greater(ggml_nelements(node) / kQ16_0BlockElements, kInt32Max) || !Packed(src) ||
      !Packed(node) || !Aligned(src, sizeof(float)) || !Aligned(node, sizeof(float)) ||
      !Disjoint(node, src, false)) {
    return Rejected("llmp.q16_0.decode shape, alignment, or overlap violation");
  }
  return {};
}

std::expected<void, KernelFailure> CheckQ16_0Store(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQ16_0Store, 3); !checked) return checked;
  const ggml_tensor* cache = node->src[0];
  const ggml_tensor* src = node->src[1];
  const ggml_tensor* idx = node->src[2];
  if (cache == nullptr || src == nullptr || idx == nullptr || cache->type != GGML_TYPE_I16 ||
      !IsF32(src) || (idx->type != GGML_TYPE_I32 && idx->type != GGML_TYPE_I64) ||
      AnyEmpty({node, cache, src, idx}) || !AllSane({node, cache, src, idx}) ||
      !AllCurrent({cache, src, idx})) {
    return Rejected("llmp.q16_0.store takes Q16_0 I16 cache, F32 src, and I32/I64 indices");
  }
  if (cache->ne[0] % kQ16_0BlockI16 != 0 ||
      src->ne[0] != (cache->ne[0] / kQ16_0BlockI16) * kQ16_0BlockElements ||
      cache->ne[2] != src->ne[2] || cache->ne[3] != src->ne[3] || src->ne[1] != idx->ne[0] ||
      src->ne[2] % idx->ne[1] != 0 || src->ne[3] % idx->ne[2] != 0 || idx->ne[3] != 1 ||
      std::cmp_greater(src->ne[0] / kQ16_0BlockElements, kInt32Max) || src->ne[1] > 65535 ||
      src->ne[2] * src->ne[3] > 65535 || !Packed(cache) || !Packed(src) || !Packed(idx) ||
      !Aligned(cache, sizeof(float)) || !Aligned(src, sizeof(float)) ||
      !Aligned(idx, ggml_type_size(idx->type)) || !Disjoint(cache, src, false) ||
      !Disjoint(cache, idx, false)) {
    return Rejected("llmp.q16_0.store shape, alignment, or overlap violation");
  }
  return {};
}

std::expected<void, KernelFailure> CheckIndexerSparseMask(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kIndexerSparseMask || !Bound(node)) {
    return Rejected("llmp.mla.indexer_sparse_mask: not a bound node of this operation");
  }
  const std::int32_t ratio = LlmpOpInt(node, 0);
  const std::int32_t read = LlmpOpInt(node, 1);
  const std::int32_t read_groups = LlmpOpInt(node, 2);
  const std::int32_t select_tail = LlmpOpInt(node, 3);
  if (ratio <= 0 || ratio > kIndexerSparseMaskMaxRatio || read <= 0 || read_groups <= 0 ||
      read_groups > kIndexerSparseMaskMaxGroups || (select_tail != 0 && select_tail != 1) ||
      (select_tail != 0 && ratio < 2)) {
    return Rejected("llmp.mla.indexer_sparse_mask: invalid parameters");
  }
  const int nsrc = select_tail != 0 ? 4 : 3;
  if (auto checked = CheckCustom(node, LlmpOp::kIndexerSparseMask, nsrc); !checked) {
    return checked;
  }
  const ggml_tensor* best = node->src[0];
  const ggml_tensor* gmask = node->src[1];
  const ggml_tensor* cm_rows = node->src[2];
  const ggml_tensor* tail_ids = select_tail != 0 ? node->src[3] : nullptr;
  if (AnyEmpty({best, gmask, cm_rows, node}) || !AllSane({best, gmask, cm_rows, node}) ||
      !AllCurrent({best, gmask, cm_rows, node}) ||
      (tail_ids != nullptr &&
       (AnyEmpty({tail_ids}) || !AllSane({tail_ids}) || !AllCurrent({tail_ids})))) {
    return Rejected("llmp.mla.indexer_sparse_mask: invalid tensor state");
  }
  if (best->type != GGML_TYPE_I32 || gmask->type != GGML_TYPE_F16 ||
      cm_rows->type != GGML_TYPE_F16 || node->type != GGML_TYPE_F16 ||
      (tail_ids != nullptr && tail_ids->type != GGML_TYPE_I32)) {
    return Rejected("llmp.mla.indexer_sparse_mask: unexpected tensor types");
  }
  const std::int64_t top_groups = best->ne[0];
  const std::int64_t rows = best->ne[1];
  if (top_groups <= 0 || rows <= 0 || std::cmp_greater(rows, kInt32Max) || best->ne[2] != 1 ||
      best->ne[3] != 1 || (gmask->ne[0] != read_groups && gmask->ne[0] != 1) ||
      gmask->ne[1] != rows || gmask->ne[2] != 1 || gmask->ne[3] != 1 ||
      (cm_rows->ne[0] != read && cm_rows->ne[0] != 1) || cm_rows->ne[1] != rows ||
      cm_rows->ne[2] != 1 || cm_rows->ne[3] != 1 || node->ne[0] != read || node->ne[1] != rows ||
      node->ne[2] != 1 || node->ne[3] != 1) {
    return Rejected("llmp.mla.indexer_sparse_mask: shape mismatch");
  }
  if (tail_ids != nullptr && (tail_ids->ne[0] != ratio - 1 || tail_ids->ne[1] != rows ||
                              tail_ids->ne[2] != 1 || tail_ids->ne[3] != 1)) {
    return Rejected("llmp.mla.indexer_sparse_mask: tail_ids shape mismatch");
  }
  const auto check_row_contig = [](const ggml_tensor* t, std::size_t elem_bytes) {
    return t->nb[0] == elem_bytes && t->nb[1] >= static_cast<std::size_t>(t->ne[0]) * elem_bytes &&
           t->nb[1] % elem_bytes == 0 && Aligned(t, elem_bytes);
  };
  if (!Packed(node) || !Aligned(node, sizeof(std::uint16_t)) ||
      !check_row_contig(best, sizeof(std::int32_t)) ||
      !check_row_contig(gmask, sizeof(std::uint16_t)) ||
      !check_row_contig(cm_rows, sizeof(std::uint16_t)) ||
      (tail_ids != nullptr && !check_row_contig(tail_ids, sizeof(std::int32_t)))) {
    return Rejected("llmp.mla.indexer_sparse_mask: alignment or stride mismatch");
  }
  if (!Disjoint(node, best, false) || !Disjoint(node, gmask, false) ||
      !Disjoint(node, cm_rows, false) ||
      (tail_ids != nullptr && !Disjoint(node, tail_ids, false))) {
    return Rejected("llmp.mla.indexer_sparse_mask: output must be disjoint from inputs");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMlaKvPrep(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kMlaKvPrep || !Bound(node)) {
    return Rejected("llmp.mla.kv_prep: not a bound node of this operation");
  }
  const std::int32_t flags = LlmpOpInt(node, 7);
  const int owners = (flags >> 8) & 0xFF;
  const int mode_bits = flags & 3;
  const int qk_rope_flag = (flags >> 16) & 0xFFFF;
  if (owners < 1 || owners > kMlaKvPrepOwnersMax ||
      flags != ((owners << 8) | mode_bits | (qk_rope_flag << 16))) {
    return Rejected("llmp.mla.kv_prep: invalid flags or owner count");
  }
  if (auto checked = CheckCustom(node, LlmpOp::kMlaKvPrep, 3 + (2 * owners)); !checked) {
    return checked;
  }
  const ggml_tensor* kva = node->src[0];
  const ggml_tensor* norm = node->src[1];
  const ggml_tensor* pos = node->src[2];
  const float eps = LlmpOpFloat(node, 0);
  const float rope_base = LlmpOpFloat(node, 1);
  const float freq_scale = LlmpOpFloat(node, 2);
  const float ext_factor = LlmpOpFloat(node, 3);
  const float attn_factor = LlmpOpFloat(node, 4);
  const float corr_lo = LlmpOpFloat(node, 5);
  const float corr_hi = LlmpOpFloat(node, 6);
  if (!(eps > 0.0f) || !std::isfinite(eps) || !(rope_base > 0.0f) || !std::isfinite(rope_base) ||
      !(freq_scale > 0.0f) || !std::isfinite(freq_scale) || !std::isfinite(ext_factor) ||
      ext_factor < 0.0f || !(attn_factor > 0.0f) || !std::isfinite(attn_factor) ||
      !std::isfinite(corr_lo) || !std::isfinite(corr_hi)) {
    return Rejected("llmp.mla.kv_prep: invalid norm or RoPE parameters");
  }
  if (!IsF32(kva) || !IsF32(norm) || pos->type != GGML_TYPE_I32 ||
      AnyEmpty({kva, norm, pos, node}) || !AllSane({kva, norm, pos, node}) ||
      !AllCurrent({kva, norm, pos, node})) {
    return Rejected("llmp.mla.kv_prep: F32 kva/norm and I32 positions required");
  }
  const std::int64_t kv_lora = norm->ne[0];
  const std::int64_t rows = kva->ne[1];
  const ggml_tensor* cache0 = node->src[3];
  const ggml_type cache_type = cache0->type;
  if (cache_type != GGML_TYPE_F16 && cache_type != GGML_TYPE_I8) {
    return Rejected("llmp.mla.kv_prep: F16 or split-precision E4M3 (I8) cache required");
  }
  const bool is_fp8 = cache_type == GGML_TYPE_I8;
  const std::int64_t qk_rope = static_cast<std::int64_t>(qk_rope_flag);
  const std::int64_t kd = kv_lora + qk_rope;
  const std::int64_t expected_cache_ne0 =
      is_fp8 ? static_cast<std::int64_t>(((static_cast<std::uint64_t>(kv_lora) +
                                           (2 * static_cast<std::uint64_t>(qk_rope)) +
                                           (4 * (static_cast<std::uint64_t>(kv_lora) / 128)) + 15) /
                                          16) *
                                         16)
             : kd;
  if (kv_lora <= 0 || qk_rope < 0 || (qk_rope % 2) != 0 ||
      (is_fp8 && (kv_lora % 128 != 0 || qk_rope % 8 != 0)) || kva->ne[0] < kd || rows <= 0 ||
      std::cmp_greater(rows, kInt32Max) || kva->ne[2] != 1 || kva->ne[3] != 1 || norm->ne[1] != 1 ||
      norm->ne[2] != 1 || norm->ne[3] != 1 || pos->ne[0] != rows || pos->ne[1] != 1 ||
      pos->ne[2] != 1 || pos->ne[3] != 1) {
    return Rejected("llmp.mla.kv_prep: invalid kva, norm, or positions shape");
  }
  if (kva->nb[0] != sizeof(float) || kva->nb[1] < static_cast<std::size_t>(kva->ne[0]) * 4 ||
      kva->nb[1] % sizeof(float) != 0 || !Packed(norm) || !Packed(pos) ||
      !Aligned(kva, sizeof(float)) || !Aligned(norm, sizeof(float)) ||
      !Aligned(pos, sizeof(std::int32_t))) {
    return Rejected("llmp.mla.kv_prep: unaligned or non-contiguous kva/norm/pos");
  }
  const std::size_t elem_bytes = ggml_type_size(cache_type);
  const std::size_t row_align = is_fp8 ? 16 : elem_bytes;
  std::int64_t total_owner_rows = 0;
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* cache = node->src[3 + (2 * o)];
    const ggml_tensor* ids = node->src[4 + (2 * o)];
    if (cache->type != cache_type || (ids->type != GGML_TYPE_I64 && ids->type != GGML_TYPE_I32) ||
        AnyEmpty({cache, ids}) || !AllSane({cache, ids}) || !AllCurrent({cache, ids})) {
      return Rejected(
          "llmp.mla.kv_prep: matching F16/E4M3 cache and I64/I32 store indices required");
    }
    if (cache->ne[0] != expected_cache_ne0 || cache->ne[2] != 1 || cache->ne[3] != 1 ||
        ids->ne[0] <= 0 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
      return Rejected("llmp.mla.kv_prep: invalid owner cache or store index shape");
    }
    if (cache->nb[0] != elem_bytes ||
        cache->nb[1] < static_cast<std::size_t>(expected_cache_ne0) * elem_bytes ||
        cache->nb[1] % row_align != 0 || !Aligned(cache, row_align) || !Packed(ids) ||
        !Aligned(ids, ggml_type_size(ids->type))) {
      return Rejected("llmp.mla.kv_prep: unaligned owner cache or store indices");
    }
    if (!Disjoint(cache, kva, false) || !Disjoint(cache, norm, false) ||
        !Disjoint(cache, pos, false) || !Disjoint(cache, ids, false)) {
      return Rejected("llmp.mla.kv_prep: cache overlaps input operand");
    }
    total_owner_rows += ids->ne[0];
  }
  if (total_owner_rows != rows) {
    return Rejected("llmp.mla.kv_prep: owner store rows must sum to kva rows");
  }
  return {};
}

namespace {

std::expected<void, KernelFailure> CheckScanNode(const ggml_tensor* node, LlmpOp op,
                                                 std::string_view name,
                                                 bool allow_packed_state = false) {
  if (auto checked = CheckCustom(node, op, 6); !checked) {
    return checked;
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* g = node->src[3];
  const ggml_tensor* beta = node->src[4];
  const ggml_tensor* state = node->src[5];
  for (const ggml_tensor* tensor : {q, k, v, g, beta}) {
    if (!IsF32(tensor)) {
      return Rejected(std::string(name) + " takes F32 operands");
    }
  }
  const bool state_ok =
      IsF32(state) ||
      (allow_packed_state && (state->type == GGML_TYPE_F16 || state->type == GGML_TYPE_I16));
  if (!state_ok) {
    return Rejected(std::string(name) + " invalid state type");
  }
  if (!IsF32(node) || AnyEmpty({node, q, k, v, g, beta, state}) ||
      !AllSane({node, q, k, v, g, beta, state}) || !AllCurrent({q, k, v, g, beta, state, node})) {
    return Rejected(std::string(name) + " on an empty, unmeasurable or stale tensor");
  }
  const std::int64_t sk = q->ne[0];
  const std::int64_t sv = v->ne[0];
  const std::int64_t heads = v->ne[1];
  const std::int64_t tokens = v->ne[2];
  const std::int64_t b = v->ne[3];
  constexpr std::int64_t kMaxGridY = 65535;
  constexpr std::int64_t kColsPerBlock = 16;
  if (sk < 1 || sk > 512 || sv < 1 || sv > kMaxGridY * kColsPerBlock || heads < 1 ||
      std::cmp_greater(heads, kInt32Max) || tokens < 1 || std::cmp_greater(tokens, kInt32Max) ||
      b != 1 || q->ne[3] != 1) {
    return Rejected(std::string(name) + " extents outside kernel bounds");
  }
  if (state->type == GGML_TYPE_I16 && sk != kQ16_0BlockElements) {
    return Rejected(std::string(name) + " Q16_0 state requires sk == 128");
  }
  const std::int64_t expected_state_ne0 = state->type == GGML_TYPE_I16 ? kQ16_0BlockI16 : sk;
  const bool mul_a = op == LlmpOp::kSsmScan && LlmpOpInt(node, 0) != 0;
  const bool g_shape_ok =
      mul_a ? (g->ne[0] == 1 && g->ne[1] == heads && g->ne[2] == 1 && g->ne[3] == 1)
            : ((g->ne[0] == 1 || g->ne[0] == sk) && g->ne[1] == heads && g->ne[2] == tokens &&
               g->ne[3] == b);
  if (!ggml_are_same_shape(q, k) || q->ne[2] != tokens || q->ne[1] <= 0 || heads % q->ne[1] != 0 ||
      !g_shape_ok || beta->ne[0] != 1 || beta->ne[1] != heads || beta->ne[2] != tokens ||
      beta->ne[3] != b || state->ne[0] != expected_state_ne0 || state->ne[1] != sv ||
      state->ne[2] != heads || state->ne[3] != b) {
    return Rejected(std::string(name) + " shape mismatch");
  }
  const std::int64_t total = (sv * heads * tokens * b) + (sk * sv * heads * b);
  if (node->ne[0] != total || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1) {
    return Rejected(std::string(name) + " output buffer size mismatch");
  }
  if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(v) || !ggml_is_contiguous_rows(g) ||
      !ggml_is_contiguous_rows(beta) || !ggml_are_same_stride(q, k) || !detail::ElementStrides(q) ||
      !detail::ElementStrides(v) || !detail::ElementStrides(g) || !detail::ElementStrides(beta)) {
    return Rejected(std::string(name) + " strides mismatch");
  }
  for (const ggml_tensor* tensor : {q, k, v, g, beta, node}) {
    if (!Aligned(tensor, sizeof(float))) {
      return Rejected(std::string(name) + " operands at misaligned addresses");
    }
  }
  const std::size_t state_align =
      state->type == GGML_TYPE_F16 ? sizeof(std::uint16_t) : sizeof(float);
  if (!Aligned(state, state_align)) {
    return Rejected(std::string(name) + " state at misaligned address");
  }
  for (const ggml_tensor* tensor : {q, k, v, g, beta, state}) {
    if (!Disjoint(node, tensor, false)) {
      return Rejected(std::string(name) + " output overlaps an operand");
    }
  }
  return CheckDense(node, {state});
}

}  // namespace

std::expected<void, KernelFailure> CheckSsmScan(const ggml_tensor* node) {
  return CheckScanNode(node, LlmpOp::kSsmScan, "llmp.ssm.scan", /*allow_packed_state=*/true);
}

std::expected<void, KernelFailure> CheckSsmDt(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSsmDt, 2); !checked) {
    return checked;
  }
  const ggml_tensor* dt_raw = node->src[0];
  const ggml_tensor* dt_bias = node->src[1];
  const std::int32_t has_clamp = LlmpOpInt(node, 0);
  float dt_min = 0.0f;
  float dt_max = 0.0f;
  std::memcpy(&dt_min, reinterpret_cast<const char*>(node->op_params) + kEpsOffset + 4,
              sizeof(dt_min));
  std::memcpy(&dt_max, reinterpret_cast<const char*>(node->op_params) + kEpsOffset + 8,
              sizeof(dt_max));
  if (!IsF32(node) || !IsF32(dt_raw) || !IsF32(dt_bias) || !Packed(node) || !Packed(dt_bias)) {
    return Rejected("llmp.ssm.dt requires F32 dt_raw, packed F32 dt_bias and dst");
  }
  if ((has_clamp != 0 && has_clamp != 1) ||
      (has_clamp != 0 &&
       (!std::isfinite(dt_min) || !std::isfinite(dt_max) || !(dt_min <= dt_max)))) {
    return Rejected("llmp.ssm.dt invalid clamp parameters");
  }
  const std::int64_t heads = dt_raw->ne[0];
  const std::int64_t rows = dt_raw->ne[1];
  if (heads <= 0 || rows <= 0 || std::cmp_greater(heads, kInt32Max) ||
      std::cmp_greater(rows, kInt32Max) || dt_raw->ne[2] != 1 || dt_raw->ne[3] != 1 ||
      dt_bias->ne[0] != heads || dt_bias->ne[1] != 1 || dt_bias->ne[2] != 1 ||
      dt_bias->ne[3] != 1 || node->ne[0] != heads || node->ne[1] != rows || node->ne[2] != 1 ||
      node->ne[3] != 1) {
    return Rejected("llmp.ssm.dt shape mismatch");
  }
  if (dt_raw->nb[0] != sizeof(float) || dt_raw->nb[1] < static_cast<std::size_t>(heads) * 4U ||
      dt_raw->nb[1] % sizeof(float) != 0) {
    return Rejected("llmp.ssm.dt invalid dt_raw strides");
  }
  for (const ggml_tensor* tensor : {dt_raw, dt_bias, node}) {
    if (!Bound(tensor) || !Aligned(tensor, sizeof(float))) {
      return Rejected("llmp.ssm.dt requires bound 4B-aligned operands");
    }
  }
  if (!Disjoint(node, dt_raw, false) || !Disjoint(node, dt_bias, false)) {
    return Rejected("llmp.ssm.dt destination must not alias inputs");
  }
  return CheckDense(node, {dt_bias}, dt_raw);
}

std::expected<void, KernelFailure> CheckSsmGateNorm(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSsmGateNorm, 3); !checked) {
    return checked;
  }
  const ggml_tensor* y = node->src[0];
  const ggml_tensor* z = node->src[1];
  const ggml_tensor* w = node->src[2];
  const std::int32_t groups = LlmpOpInt(node, 0);
  float eps = 0.0f;
  std::memcpy(&eps, reinterpret_cast<const char*>(node->op_params) + kEpsOffset + 4, sizeof(eps));
  if ((!IsF32(node) && node->type != GGML_TYPE_BF16) || !IsF32(y) || !IsF32(z) || !IsF32(w) ||
      !Packed(node) || !Packed(y) || !Packed(w)) {
    return Rejected("llmp.ssm.gate_norm requires packed F32 y, w, F32 z, and packed F32/BF16 dst");
  }
  if (groups <= 0 || !(eps >= 0.0f) || !std::isfinite(eps) || y->ne[0] <= 0 || y->ne[1] <= 0 ||
      y->ne[2] != 1 || y->ne[3] != 1 || y->ne[0] % groups != 0 || z->ne[0] != y->ne[0] ||
      z->ne[1] != y->ne[1] || z->ne[2] != 1 || z->ne[3] != 1 || w->ne[0] != y->ne[0] ||
      w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || node->ne[0] != y->ne[0] ||
      node->ne[1] != y->ne[1] || node->ne[2] != 1 || node->ne[3] != 1) {
    return Rejected("llmp.ssm.gate_norm shape or parameter mismatch");
  }
  if (z->nb[0] != sizeof(float) || z->nb[1] < static_cast<std::size_t>(y->ne[0]) * sizeof(float) ||
      z->nb[1] % sizeof(float) != 0) {
    return Rejected("llmp.ssm.gate_norm requires contiguous-inner F32 z");
  }
  if (!Bound(node) || !Bound(y) || !Bound(z) || !Bound(w)) {
    return Rejected("llmp.ssm.gate_norm requires bound operands");
  }
  if (!Disjoint(node, y, false) || !Disjoint(node, z, false) || !Disjoint(node, w, false)) {
    return Rejected("llmp.ssm.gate_norm destination must not alias inputs");
  }
  return {};
}

std::expected<void, KernelFailure> CheckSsmChunk(const ggml_tensor* node) {
  const std::int32_t heads = LlmpOpInt(node, 0);
  const std::int32_t head_dim = LlmpOpInt(node, 1);
  const std::int32_t state_size = LlmpOpInt(node, 2);
  const std::int32_t groups = LlmpOpInt(node, 3);
  const std::int32_t flags = LlmpOpInt(node, 4);
  const bool has_bias = (flags & 1) != 0;
  const bool fused_dt = (flags & 2) != 0;
  const bool has_dt_clamp = (flags & 4) != 0;
  const int nsrc = 7 + (fused_dt ? 1 : 0) + (has_bias ? 1 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kSsmChunk, nsrc); !checked) {
    return checked;
  }
  if (has_dt_clamp && !fused_dt) {
    return Rejected("llmp.ssm.chunk has_dt_clamp requires fused_dt");
  }
  if (has_dt_clamp) {
    float dt_min = 0.0f;
    float dt_max = 0.0f;
    std::memcpy(&dt_min, reinterpret_cast<const char*>(node->op_params) + kEpsOffset + 20,
                sizeof(dt_min));
    std::memcpy(&dt_max, reinterpret_cast<const char*>(node->op_params) + kEpsOffset + 24,
                sizeof(dt_max));
    if (!(dt_min <= dt_max)) {
      return Rejected("llmp.ssm.chunk dt_min above dt_max");
    }
  }
  const ggml_tensor* xbc = node->src[0];
  const ggml_tensor* hist = node->src[1];
  const ggml_tensor* conv_w = node->src[2];
  const ggml_tensor* s3 = node->src[3];
  const ggml_tensor* s4 = node->src[4];
  const ggml_tensor* state = node->src[5];
  const ggml_tensor* d_head = node->src[6];
  const ggml_tensor* a_head = fused_dt ? node->src[7] : nullptr;
  const ggml_tensor* conv_bias = has_bias ? node->src[7 + (fused_dt ? 1 : 0)] : nullptr;
  if (heads <= 0 || head_dim <= 0 || head_dim % 64 != 0 || state_size != 128 || groups <= 0 ||
      heads % groups != 0) {
    return Rejected(
        "llmp.ssm.chunk requires state_size 128, head_dim % 64 == 0, heads % groups == 0");
  }
  const std::int64_t d_inner = static_cast<std::int64_t>(heads) * head_dim;
  const std::int64_t conv_ch = d_inner + (2 * static_cast<std::int64_t>(groups) * state_size);
  const std::int64_t nt = xbc->ne[1];
  const bool state_type_ok =
      state->type == GGML_TYPE_F32 || state->type == GGML_TYPE_F16 || state->type == GGML_TYPE_I16;
  const std::int64_t expected_state_ne0 =
      state->type == GGML_TYPE_I16 ? kQ16_0BlockI16 : state_size;
  if (nt < 64 || xbc->ne[0] != conv_ch || xbc->ne[2] != 1 || xbc->ne[3] != 1 ||
      conv_w->ne[0] != 4 || conv_w->ne[1] != conv_ch || conv_w->ne[2] != 1 || conv_w->ne[3] != 1 ||
      ggml_nelements(hist) != 3 * conv_ch || state->ne[0] != expected_state_ne0 ||
      state->ne[1] != head_dim || state->ne[2] != heads || state->ne[3] != 1 ||
      d_head->ne[0] != heads || d_head->ne[1] != 1 ||
      (conv_bias != nullptr && (conv_bias->ne[0] != conv_ch || conv_bias->ne[1] != 1))) {
    return Rejected("llmp.ssm.chunk shape mismatch");
  }
  if (fused_dt) {
    if (s3->ne[0] != heads || s3->ne[1] != nt || s3->ne[2] != 1 || s3->ne[3] != 1 ||
        s4->ne[0] != heads || s4->ne[1] != 1 || a_head->ne[0] != heads || a_head->ne[1] != 1) {
      return Rejected("llmp.ssm.chunk fused_dt shape mismatch");
    }
  } else {
    if (s3->ne[0] != 1 || s3->ne[1] != heads || s3->ne[2] != nt || s3->ne[3] != 1 ||
        s4->ne[0] != 1 || s4->ne[1] != heads || s4->ne[2] != nt || s4->ne[3] != 1) {
      return Rejected("llmp.ssm.chunk gate/dt shape mismatch");
    }
  }
  if (!IsF32(node) || !IsF32(xbc) || !IsF32(hist) || !IsF32(conv_w) || !IsF32(s3) || !IsF32(s4) ||
      !state_type_ok || !IsF32(d_head) ||
      (a_head != nullptr && (!IsF32(a_head) || !Packed(a_head))) ||
      (conv_bias != nullptr && (!IsF32(conv_bias) || !Packed(conv_bias))) || !Packed(node) ||
      !Packed(hist) || !Packed(conv_w) || !Packed(state) || !Packed(d_head) ||
      (fused_dt && !Packed(s4))) {
    return Rejected("llmp.ssm.chunk requires F32 operands (and F32/F16/Q16_0 state)");
  }
  if (xbc->nb[0] != sizeof(float) ||
      xbc->nb[1] < static_cast<std::size_t>(conv_ch) * sizeof(float) ||
      xbc->nb[1] % sizeof(float) != 0) {
    return Rejected("llmp.ssm.chunk invalid xbc strides");
  }
  if (fused_dt) {
    if (s3->nb[0] != sizeof(float) || s3->nb[1] < static_cast<std::size_t>(heads) * sizeof(float) ||
        s3->nb[1] % sizeof(float) != 0) {
      return Rejected("llmp.ssm.chunk invalid dt_raw strides");
    }
  } else {
    if (s3->nb[0] != sizeof(float) || s3->nb[1] % sizeof(float) != 0 ||
        s3->nb[2] % sizeof(float) != 0 || s4->nb[0] != sizeof(float) ||
        s4->nb[1] % sizeof(float) != 0 || s4->nb[2] % sizeof(float) != 0) {
      return Rejected("llmp.ssm.chunk invalid gate/dt strides");
    }
  }
  const std::int64_t total = (d_inner * nt) + (static_cast<std::int64_t>(state_size) * d_inner);
  if (node->ne[0] != total || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1) {
    return Rejected("llmp.ssm.chunk output shape mismatch");
  }
  for (int i = 0; i < nsrc; ++i) {
    if (!Bound(node->src[i]) || !Disjoint(node, node->src[i], false)) {
      return Rejected("llmp.ssm.chunk operands must be bound and disjoint from dst");
    }
  }
  if (!Bound(node)) return Rejected("llmp.ssm.chunk dst must be bound");
  const std::size_t state_align = state->type == GGML_TYPE_F32 ? 8 : 4;
  if (!Aligned(conv_w, 16) || !Aligned(state, state_align) || !Aligned(node, 8)) {
    return Rejected("llmp.ssm.chunk requires 16B-aligned conv_w and aligned state/dst");
  }
  return {};
}

std::expected<void, KernelFailure> CheckSsmOwnersConv(const ggml_tensor* node) {
  const std::int32_t owners = LlmpOpInt(node, 0);
  const std::int32_t has_bias = LlmpOpInt(node, 1);
  if (owners <= 0 || owners > kSsmOwnersMax) {
    return Rejected("llmp.ssm.owners_conv owners out of range");
  }
  const int nsrc = 2 + owners + (has_bias != 0 ? 1 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kSsmOwnersConv, nsrc); !checked) {
    return checked;
  }
  const ggml_tensor* xbc = node->src[0];
  const ggml_tensor* conv_w = node->src[1];
  const ggml_tensor* conv_bias = has_bias != 0 ? node->src[2 + owners] : nullptr;
  const std::int64_t conv_ch = xbc->ne[0];
  const std::int64_t tot = xbc->ne[1];
  if (!IsF32(node) || !IsF32(xbc) || !IsF32(conv_w) || !Packed(node) || !Packed(conv_w) ||
      (conv_bias != nullptr && (!IsF32(conv_bias) || !Packed(conv_bias)))) {
    return Rejected("llmp.ssm.owners_conv requires F32 operands");
  }
  if (conv_ch <= 0 || tot <= 0 || tot % owners != 0 || xbc->ne[2] != 1 || xbc->ne[3] != 1 ||
      conv_w->ne[0] != 4 || conv_w->ne[1] != conv_ch || conv_w->ne[2] != 1 || conv_w->ne[3] != 1 ||
      node->ne[0] != conv_ch || node->ne[1] != tot || node->ne[2] != 1 || node->ne[3] != 1 ||
      (conv_bias != nullptr && (conv_bias->ne[0] != conv_ch || conv_bias->ne[1] != 1))) {
    return Rejected("llmp.ssm.owners_conv shape mismatch");
  }
  if (xbc->nb[0] != sizeof(float) ||
      xbc->nb[1] < static_cast<std::size_t>(conv_ch) * sizeof(float) ||
      xbc->nb[1] % sizeof(float) != 0) {
    return Rejected("llmp.ssm.owners_conv invalid xbc strides");
  }
  if (!Bound(node) || !Bound(xbc) || !Bound(conv_w) || !Disjoint(node, xbc, false) ||
      !Disjoint(node, conv_w, false) ||
      (conv_bias != nullptr && (!Bound(conv_bias) || !Disjoint(node, conv_bias, false)))) {
    return Rejected("llmp.ssm.owners_conv operands must be bound and disjoint");
  }
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* h = node->src[2 + o];
    if (!IsF32(h) || !Packed(h) || !Bound(h) || ggml_nelements(h) != 3 * conv_ch ||
        !Disjoint(node, h, false) || !Disjoint(xbc, h, false)) {
      return Rejected("llmp.ssm.owners_conv invalid history");
    }
    for (int p = 0; p < o; ++p) {
      if (!Disjoint(h, node->src[2 + p], false)) {
        return Rejected("llmp.ssm.owners_conv histories must be disjoint");
      }
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckSsmOwnersScan(const ggml_tensor* node) {
  const std::int32_t owners = LlmpOpInt(node, 0);
  const std::int32_t heads = LlmpOpInt(node, 1);
  const std::int32_t head_dim = LlmpOpInt(node, 2);
  const std::int32_t state_size = LlmpOpInt(node, 3);
  const std::int32_t groups = LlmpOpInt(node, 4);
  const std::int32_t flags = LlmpOpInt(node, 5);
  const bool fused_dt = (flags & 1) != 0;
  const bool has_dt_clamp = (flags & 2) != 0;
  if (owners <= 0 || owners > kSsmOwnersMax || heads <= 0 || head_dim <= 0 || state_size <= 0 ||
      groups <= 0 || heads % groups != 0) {
    return Rejected("llmp.ssm.owners_scan invalid parameters");
  }
  if (has_dt_clamp && !fused_dt) {
    return Rejected("llmp.ssm.owners_scan has_dt_clamp requires fused_dt");
  }
  if (has_dt_clamp) {
    float dt_min = 0.0f;
    float dt_max = 0.0f;
    std::memcpy(&dt_min, reinterpret_cast<const char*>(node->op_params) + kEpsOffset + 24,
                sizeof(dt_min));
    std::memcpy(&dt_max, reinterpret_cast<const char*>(node->op_params) + kEpsOffset + 28,
                sizeof(dt_max));
    if (!(dt_min <= dt_max)) {
      return Rejected("llmp.ssm.owners_scan dt_min above dt_max");
    }
  }
  const int nsrc = 4 + owners + (fused_dt ? 1 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kSsmOwnersScan, nsrc); !checked) {
    return checked;
  }
  const ggml_tensor* conv = node->src[0];
  const ggml_tensor* s1 = node->src[1];
  const ggml_tensor* s2 = node->src[2];
  const ggml_tensor* d_head = node->src[3];
  const ggml_tensor* a_head = fused_dt ? node->src[4 + owners] : nullptr;
  const std::int64_t d_inner = static_cast<std::int64_t>(heads) * head_dim;
  const std::int64_t conv_ch = d_inner + (2 * static_cast<std::int64_t>(groups) * state_size);
  const std::int64_t tot = conv->ne[1];
  if (!IsF32(node) || !IsF32(conv) || !IsF32(s1) || !IsF32(s2) || !IsF32(d_head) ||
      (a_head != nullptr && (!IsF32(a_head) || !Packed(a_head))) || !Packed(node) ||
      !Packed(conv) || !Packed(d_head) || (fused_dt && !Packed(s2))) {
    return Rejected("llmp.ssm.owners_scan requires F32 operands");
  }
  if (conv->ne[0] != conv_ch || tot <= 0 || tot % owners != 0 || conv->ne[2] != 1 ||
      conv->ne[3] != 1 || d_head->ne[0] != heads || d_head->ne[1] != 1 || node->ne[0] != head_dim ||
      node->ne[1] != heads || node->ne[2] != tot || node->ne[3] != 1) {
    return Rejected("llmp.ssm.owners_scan shape mismatch");
  }
  if (fused_dt) {
    if (s1->ne[0] != heads || s1->ne[1] != tot || s1->ne[2] != 1 || s1->ne[3] != 1 ||
        s2->ne[0] != heads || s2->ne[1] != 1 || a_head->ne[0] != heads || a_head->ne[1] != 1) {
      return Rejected("llmp.ssm.owners_scan fused_dt shape mismatch");
    }
    if (s1->nb[0] != sizeof(float) || s1->nb[1] < static_cast<std::size_t>(heads) * sizeof(float) ||
        s1->nb[1] % sizeof(float) != 0) {
      return Rejected("llmp.ssm.owners_scan invalid dt_raw strides");
    }
  } else {
    if (s1->ne[0] != 1 || s1->ne[1] != heads || s1->ne[2] != tot || s1->ne[3] != 1 ||
        s2->ne[0] != 1 || s2->ne[1] != heads || s2->ne[2] != tot || s2->ne[3] != 1) {
      return Rejected("llmp.ssm.owners_scan gate/dt shape mismatch");
    }
    if (s1->nb[0] != sizeof(float) || s1->nb[1] % sizeof(float) != 0 ||
        s1->nb[2] % sizeof(float) != 0 || s2->nb[0] != sizeof(float) ||
        s2->nb[1] % sizeof(float) != 0 || s2->nb[2] % sizeof(float) != 0) {
      return Rejected("llmp.ssm.owners_scan invalid gate/dt strides");
    }
  }
  if (!Bound(node) || !Bound(conv) || !Bound(s1) || !Bound(s2) || !Bound(d_head) ||
      !Disjoint(node, conv, false) || !Disjoint(node, s1, false) || !Disjoint(node, s2, false) ||
      !Disjoint(node, d_head, false) ||
      (a_head != nullptr && (!Bound(a_head) || !Disjoint(node, a_head, false)))) {
    return Rejected("llmp.ssm.owners_scan operands must be bound and disjoint");
  }
  const std::int64_t state_elems = static_cast<std::int64_t>(state_size) * d_inner;
  const ggml_type lead_type = node->src[4]->type;
  const bool lead_type_ok = lead_type == GGML_TYPE_F32 || lead_type == GGML_TYPE_F16 ||
                            (state_size == kQ16_0BlockElements && lead_type == GGML_TYPE_I16);
  if (!lead_type_ok) {
    return Rejected("llmp.ssm.owners_scan invalid state type");
  }
  const std::int64_t expected_elems = lead_type == GGML_TYPE_I16
                                          ? (state_elems / kQ16_0BlockElements) * kQ16_0BlockI16
                                          : state_elems;
  const std::size_t state_align = lead_type == GGML_TYPE_F16 ? 2 : 4;
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* s = node->src[4 + o];
    if (s->type != lead_type || !Packed(s) || !Bound(s) || !Aligned(s, state_align) ||
        ggml_nelements(s) != expected_elems || !Disjoint(node, s, false) ||
        !Disjoint(conv, s, false)) {
      return Rejected("llmp.ssm.owners_scan invalid state");
    }
    for (int p = 0; p < o; ++p) {
      if (!Disjoint(s, node->src[4 + p], false)) {
        return Rejected("llmp.ssm.owners_scan states must be disjoint");
      }
    }
  }
  return {};
}

bool SsmOwnersConvScanPairs(const ggml_tensor* conv, const ggml_tensor* scan) {
  if (conv == nullptr || scan == nullptr || LlmpOpOf(conv) != LlmpOp::kSsmOwnersConv ||
      LlmpOpOf(scan) != LlmpOp::kSsmOwnersScan || scan->src[0] != conv) {
    return false;
  }
  const std::int32_t conv_owners = LlmpOpInt(conv, 0);
  const std::int32_t scan_owners = LlmpOpInt(scan, 0);
  const std::int32_t heads = LlmpOpInt(scan, 1);
  const std::int32_t head_dim = LlmpOpInt(scan, 2);
  const std::int32_t state_size = LlmpOpInt(scan, 3);
  const std::int32_t groups = LlmpOpInt(scan, 4);
  if (conv_owners <= 0 || conv_owners > kSsmOwnersMax || conv_owners != scan_owners) {
    return false;
  }
  if (conv->ne[1] != conv_owners || state_size != 128 || groups <= 0 || groups > 64 || heads <= 0 ||
      head_dim <= 0 || heads % groups != 0 ||
      (static_cast<std::int64_t>(heads) * head_dim) % 4 != 0) {
    return false;
  }
  return true;
}

std::expected<void, KernelFailure> CheckSsmOwnersConvScan(const ggml_tensor* conv,
                                                          const ggml_tensor* scan) {
  if (auto checked = CheckSsmOwnersConv(conv); !checked) return checked;
  if (auto checked = CheckSsmOwnersScan(scan); !checked) return checked;
  if (!SsmOwnersConvScanPairs(conv, scan)) {
    return Rejected("llmp.ssm.owners_conv_scan requires paired 1-row/owner sk=128 conv and scan");
  }
  const int owners = static_cast<int>(LlmpOpInt(conv, 0));
  const bool has_bias = LlmpOpInt(conv, 1) != 0;
  const bool fused_dt = (LlmpOpInt(scan, 5) & 1) != 0;
  const ggml_tensor* xbc = conv->src[0];
  const ggml_tensor* conv_w = conv->src[1];
  const ggml_tensor* conv_bias = has_bias ? conv->src[2 + owners] : nullptr;
  const ggml_tensor* s1 = scan->src[1];
  const ggml_tensor* s2 = scan->src[2];
  const ggml_tensor* d_head = scan->src[3];
  const ggml_tensor* a_head = fused_dt ? scan->src[4 + owners] : nullptr;
  if (!Disjoint(scan, xbc, false) || !Disjoint(scan, conv_w, false) ||
      (conv_bias != nullptr && !Disjoint(scan, conv_bias, false))) {
    return Rejected("llmp.ssm.owners_conv_scan output overlaps conv operand");
  }
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* h = conv->src[2 + o];
    const ggml_tensor* st = scan->src[4 + o];
    if (!Disjoint(scan, h, false) || !Disjoint(h, s1, false) || !Disjoint(h, s2, false) ||
        !Disjoint(h, d_head, false) || (a_head != nullptr && !Disjoint(h, a_head, false)) ||
        !Disjoint(st, xbc, false) || !Disjoint(st, conv_w, false) ||
        (conv_bias != nullptr && !Disjoint(st, conv_bias, false))) {
      return Rejected("llmp.ssm.owners_conv_scan state/history overlaps operand");
    }
    for (int p = 0; p < owners; ++p) {
      if (!Disjoint(h, scan->src[4 + p], false)) {
        return Rejected("llmp.ssm.owners_conv_scan history overlaps state");
      }
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckGatedDeltaNetRect(const ggml_tensor* node) {
  return CheckScanNode(node, LlmpOp::kGatedDeltaNetRect, "llmp.gdn.rect");
}

std::expected<void, KernelFailure> CheckGdnChunk(const ggml_tensor* node) {
  const std::int32_t gate = LlmpOpInt(node, 4);
  if (auto checked = CheckCustom(node, LlmpOp::kGdnChunk, gate != 0 ? 8 : 6); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* history = node->src[1];
  const ggml_tensor* weight = node->src[2];
  const ggml_tensor* g = node->src[3];
  const ggml_tensor* beta = node->src[4];
  const ggml_tensor* state = node->src[5];
  if ((!IsF32(x) && x->type != GGML_TYPE_BF16) || !IsF32(history) || !IsF32(weight) || !IsF32(g) ||
      !IsF32(beta) || !IsF32(state) || !IsF32(node) ||
      AnyEmpty({node, x, history, weight, g, beta, state}) ||
      !AllSane({node, x, history, weight, g, beta, state})) {
    return Rejected("llmp.gdn.chunk takes F32 or BF16 rows and F32 operands");
  }
  constexpr std::int64_t kS = 128;
  const GdnChunkShape shape = GdnChunkShapeOf(node);
  const std::int64_t channels = x->ne[0];
  const std::int64_t t = x->ne[1];
  const std::int64_t hk = shape.k_heads;
  const std::int64_t hv = shape.v_heads;
  const std::int32_t grouped = LlmpOpInt(node, 1);
  const std::int32_t out_bf16 = LlmpOpInt(node, 6);
  const std::int64_t attn_floats = (out_bf16 != 0 ? (kS / 2) : kS) * hv * t;
  if (hk <= 0 || hv <= 0 || hv % hk != 0 || hv > 65535 || (grouped != 0 && grouped != 1) ||
      (out_bf16 != 0 && (out_bf16 != 1 || gate == 0)) || channels != ((2 * hk) + hv) * kS ||
      std::cmp_greater(channels, kInt32Max / 4) || t < kGatedDeltaNetChunkedTokens ||
      std::cmp_greater(t * kS * hv, kInt32Max) || !Shaped(x, channels, t, 1) ||
      !Shaped(weight, 4, channels, 1) || ggml_nelements(history) != 3 * channels ||
      !Shaped(g, 1, hv, t) || !Shaped(beta, 1, hv, t) || !Shaped(state, kS, kS, hv) ||
      ggml_nelements(node) != attn_floats + (kS * kS * hv) || !std::isfinite(shape.eps) ||
      shape.eps < 0.0f || !std::isfinite(shape.l2_scale)) {
    return Rejected(
        "llmp.gdn.chunk takes one sequence of at least 64 rows of 128-wide key and value heads, "
        "a 4-tap convolution and a scalar gate");
  }
  if (!ggml_is_contiguous(x) || !ggml_is_contiguous(history) || !ggml_is_contiguous(weight) ||
      !ggml_is_contiguous(state) || !ggml_is_contiguous(node) || !ggml_are_same_stride(g, beta) ||
      !detail::ElementStrides(g) || g->nb[0] != sizeof(float) ||
      std::cmp_greater(g->nb[2] / sizeof(float), kInt32Max)) {
    return Rejected("llmp.gdn.chunk needs packed rows, history, weight and state");
  }
  if (!Aligned(x, x->type == GGML_TYPE_BF16 ? 8 : 16) || !Aligned(weight, 16) ||
      !Aligned(state, 8) || !Aligned(history, sizeof(float)) || !Aligned(g, sizeof(float)) ||
      !Aligned(beta, sizeof(float)) || !Aligned(node, 16)) {
    return Rejected("llmp.gdn.chunk operands at misaligned addresses");
  }
  if (gate != 0) {
    // The gated output norm in the attention's place: z [128, v_heads, t]
    // packed, F32 or BF16, and an F32 norm weight [128].
    const ggml_tensor* z = node->src[6];
    const ggml_tensor* w = node->src[7];
    const float norm_eps = LlmpOpFloat(node, 5);
    if ((gate != 1 && gate != 2) || (!IsF32(z) && z->type != GGML_TYPE_BF16) || !IsF32(w) ||
        AnyEmpty({z, w}) || !AllSane({z, w}) || ggml_nelements(z) != kS * hv * t ||
        z->ne[0] != kS || ggml_nelements(w) != kS || !ggml_is_contiguous(z) ||
        !ggml_is_contiguous(w) || !Aligned(z, z->type == GGML_TYPE_BF16 ? 8 : 16) ||
        !Aligned(w, 16) || !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return Rejected(
          "llmp.gdn.chunk's gated norm takes packed F32 or BF16 gates of the attention's shape, "
          "an F32 weight of a head and a finite eps");
    }
  }
  return {};
}

bool GatedDeltaNetColumnsFits(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_GATED_DELTA_NET) {
    return false;
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* g = node->src[3];
  return q != nullptr && v != nullptr && g != nullptr && v->ne[0] == 128 && v->ne[3] == 1 &&
         q->ne[3] == 1 && g->ne[0] == 1 && node->op_params[0] == 1;
}

std::expected<void, KernelFailure> CheckGatedDeltaNetColumns(const ggml_tensor* node) {
  if (auto checked = CheckGatedDeltaNet(node); !checked) {
    return checked;
  }
  if (!GatedDeltaNetColumnsFits(node) || std::cmp_greater(node->src[2]->ne[2], kInt32Max) ||
      std::cmp_greater(node->src[2]->ne[1], 65535)) {
    return Rejected(
        "llmp.gated_delta_net.columns takes one sequence of 128-wide heads, a scalar gate "
        "and no snapshots");
  }
  return {};
}

bool GatedDeltaNetLanesFits(const ggml_tensor* node) {
  return GatedDeltaNetColumnsFits(node) && node->src[2]->ne[2] > kGatedDeltaNetLanesTokens;
}

std::expected<void, KernelFailure> CheckGatedDeltaNetLanes(const ggml_tensor* node) {
  if (auto checked = CheckGatedDeltaNetColumns(node); !checked) {
    return checked;
  }
  for (const ggml_tensor* t : std::initializer_list<const ggml_tensor*>{
           node->src[0], node->src[1], node->src[2], node->src[5], node}) {
    if (!AlignedEverywhere(t, 16)) {
      return Rejected(
          "llmp.gated_delta_net.lanes loads q, k, v and the state and stores the new state as "
          "float4s");
    }
  }
  return {};
}

bool GatedDeltaNetChunkedFits(const ggml_tensor* node) {
  return GatedDeltaNetColumnsFits(node) && node->src[2]->ne[2] >= kGatedDeltaNetChunkedTokens;
}

std::expected<void, KernelFailure> CheckGatedDeltaNetChunked(const ggml_tensor* node) {
  return CheckGatedDeltaNetLanes(node);
}

bool KdaStepFits(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_GATED_DELTA_NET) {
    return false;
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* g = node->src[3];
  if (q == nullptr || v == nullptr || g == nullptr || node->op_params[0] != 1) {
    return false;
  }
  const std::int64_t s = v->ne[0];
  return (s == 32 || s == 64 || s == 128) && g->ne[0] == s;
}

std::expected<void, KernelFailure> CheckKdaStep(const ggml_tensor* node) {
  if (auto checked = CheckGatedDeltaNet(node); !checked) {
    return checked;
  }
  if (!KdaStepFits(node) || std::cmp_greater(node->src[2]->ne[2], kInt32Max) ||
      std::cmp_greater(node->src[2]->ne[1], 65535)) {
    return Rejected(
        "llmp.kda.step takes 32-, 64-, or 128-wide heads, a vector gate g[d,h,t,b] and no "
        "snapshots");
  }
  return {};
}

bool KdaChunkFits(const ggml_tensor* node) {
  if (!KdaStepFits(node)) return false;
  const std::int64_t s = node->src[2]->ne[0];
  return (s == 64 || s == 128) && node->src[2]->ne[2] >= kKdaChunkTokens;
}

std::expected<void, KernelFailure> CheckKdaChunk(const ggml_tensor* node) {
  if (auto checked = CheckKdaStep(node); !checked) {
    return checked;
  }
  const std::int64_t s = node->src[2]->ne[0];
  if (s != 64 && s != 128) {
    return Rejected("llmp.kda.chunk takes 64- or 128-wide heads");
  }
  for (const ggml_tensor* t : std::initializer_list<const ggml_tensor*>{
           node->src[0], node->src[1], node->src[2], node->src[3], node->src[5], node}) {
    if (!AlignedEverywhere(t, 16)) {
      return Rejected(
          "llmp.kda.chunk requires 16-byte aligned q, k, v, g, state and output operands");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckKdaFusedStep(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kKdaFusedStep, 6); !checked) {
    return checked;
  }
  const std::int32_t write_flag = LlmpOpInt(node, 0);
  const std::int32_t state_only_flag = LlmpOpInt(node, 1);
  if ((write_flag != 0 && write_flag != 1) || (state_only_flag != 0 && state_only_flag != 1) ||
      (write_flag != 0 && state_only_flag != 0)) {
    return Rejected("llmp.kda.fused_step invalid write/state_only parameters");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* g = node->src[3];
  const ggml_tensor* beta = node->src[4];
  const ggml_tensor* state = node->src[5];
  for (const ggml_tensor* tensor : {q, k, v, g, beta, state}) {
    if (!IsF32(tensor)) {
      return Rejected("llmp.kda.fused_step takes F32 operands");
    }
  }
  if (!IsF32(node) || AnyEmpty({node, q, k, v, g, beta, state}) ||
      !AllSane({node, q, k, v, g, beta, state}) || !AllCurrent({q, k, v, g, beta, state})) {
    return Rejected("llmp.kda.fused_step on an empty, unmeasurable or stale tensor");
  }
  const std::int64_t s = v->ne[0];
  const std::int64_t heads = v->ne[1];
  const std::int64_t tokens = v->ne[2];
  if ((s != 32 && s != 64 && s != 128) || v->ne[3] != 1 || !ggml_are_same_shape(q, k) ||
      q->ne[0] != s || q->ne[2] != tokens || q->ne[3] != 1 || q->ne[1] <= 0 ||
      heads % q->ne[1] != 0 || !Shaped(g, s, heads, tokens) || !Shaped(beta, 1, heads, tokens) ||
      !Shaped(state, s, s, heads) || !Shaped(node, s, heads, tokens) || tokens < 1 ||
      std::cmp_greater(tokens, kInt32Max) || heads > 65535) {
    return Rejected(
        "llmp.kda.fused_step takes one sequence of 32-, 64-, or 128-wide heads and a vector gate "
        "g[d,h,t,1]");
  }
  if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(v) || !ggml_are_same_stride(q, k) ||
      !detail::ElementStrides(q) || !detail::ElementStrides(v) ||
      std::cmp_greater(q->nb[2] / sizeof(float), kInt32Max) ||
      std::cmp_greater(v->nb[2] / sizeof(float), kInt32Max)) {
    return Rejected("llmp.kda.fused_step needs contiguous rows of q, k and v");
  }
  for (const ggml_tensor* tensor : {q, k, v, g, beta, state, node}) {
    if (!Aligned(tensor, sizeof(float))) {
      return Rejected("llmp.kda.fused_step operands at misaligned addresses");
    }
  }
  for (const ggml_tensor* tensor : {q, k, v, g, beta}) {
    if (!Disjoint(state, tensor, /*in_place=*/false) || !Disjoint(node, tensor, false)) {
      return Rejected("llmp.kda.fused_step state and output must not overlap inputs");
    }
  }
  if (!Disjoint(node, state, /*in_place=*/false)) {
    return Rejected("llmp.kda.fused_step output must not overlap state");
  }
  return CheckDense(node, {g, beta, state});
}

std::expected<void, KernelFailure> CheckKdaFusedChunk(const ggml_tensor* node) {
  if (auto checked = CheckKdaFusedStep(node); !checked) {
    return checked;
  }
  const std::int64_t s = node->src[2]->ne[0];
  if ((s != 64 && s != 128) || node->src[2]->ne[2] < kKdaChunkTokens) {
    return Rejected("llmp.kda.fused_chunk takes 64- or 128-wide heads from 32 tokens");
  }
  for (const ggml_tensor* t : std::initializer_list<const ggml_tensor*>{
           node->src[0], node->src[1], node->src[2], node->src[3], node->src[5], node}) {
    if (!AlignedEverywhere(t, 16)) {
      return Rejected(
          "llmp.kda.fused_chunk requires 16-byte aligned q, k, v, g, state and output operands");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckGemmBf16(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGemmBf16, 2); !checked) {
    return checked;
  }
  const ggml_tensor* weights = node->src[0];
  const ggml_tensor* x = node->src[1];
  const std::int64_t k = weights->ne[0];
  const std::int64_t n = weights->ne[1];
  const std::int64_t t = x->ne[1];
  const bool half_ok = (weights->type == GGML_TYPE_BF16 && x->type == GGML_TYPE_BF16 &&
                        (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_BF16)) ||
                       (weights->type == GGML_TYPE_F16 && x->type == GGML_TYPE_F16 &&
                        (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16));
  if (!half_ok || !Shaped(weights, k, n, 1) || !Shaped(x, k, t, 1) || !Shaped(node, n, t, 1)) {
    return Rejected(
        "BF16/F16 weights [k, n] and activations [k, t] into F32 or matching half [n, t]");
  }
  if (std::cmp_greater(k, kInt32Max) || std::cmp_greater(n, kInt32Max) ||
      std::cmp_greater(t, kInt32Max) || !Aligned(weights, 16) || !Aligned(x, 16) ||
      !Aligned(node, 16)) {
    return Rejected("cuBLAS's int extents and 16-byte aligned operands");
  }
  return CheckDense(node, {weights, x});
}

std::expected<void, KernelFailure> CheckGemmBf16Quant(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGemmBf16Quant, 2); !checked) {
    return checked;
  }
  const ggml_tensor* weights = node->src[0];
  const ggml_tensor* x = node->src[1];
  if (weights == nullptr || x == nullptr || !IsGgmlHalfDequantType(weights->type)) {
    return Rejected("quantized BF16/F16 product requires supported block-quantized weights");
  }
  const std::int64_t k = weights->ne[0];
  const std::int64_t n = weights->ne[1];
  const std::int64_t t = x->ne[1];
  const ggml_type half_type = x->type;
  const bool half_ok =
      (half_type == GGML_TYPE_BF16 &&
       (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_BF16)) ||
      (half_type == GGML_TYPE_F16 && (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16));
  if (!half_ok || k <= 0 || n <= 0 || t <= 16 || !Shaped(weights, k, n, 1) || !Shaped(x, k, t, 1) ||
      !Shaped(node, n, t, 1) || !ggml_is_contiguous(weights) ||
      (k % ggml_blck_size(weights->type)) != 0) {
    return Rejected(
        "quantized BF16/F16 product requires contiguous 2D weights [k, n] and half x [k, t>16]");
  }
  if (std::cmp_greater(k, kInt32Max) || std::cmp_greater(n, kInt32Max) ||
      std::cmp_greater(t, kInt32Max) || !Aligned(x, 16) || !Aligned(node, 16)) {
    return Rejected("cuBLAS's int extents and 16-byte aligned activation/output operands");
  }
  return CheckDense(node, {weights, x});
}

std::expected<std::uint64_t, KernelFailure> PlanGemmBf16Quant(const ggml_tensor* node) {
  if (auto checked = CheckGemmBf16Quant(node); !checked) {
    return std::unexpected(checked.error());
  }
  const std::uint64_t bytes = static_cast<std::uint64_t>(node->src[0]->ne[0]) *
                              static_cast<std::uint64_t>(node->src[0]->ne[1]) * 2U;
  return (bytes + 255U) & ~std::uint64_t{255};
}

std::expected<void, KernelFailure> CheckGemvBf16Vector(const ggml_tensor* node) {
  if (auto checked = CheckGemmBf16(node); !checked) return checked;
  if (!GemvBf16Wide(node) || !UsesGemvBf16Vector(node) || node->src[0]->op != GGML_OP_NONE ||
      node->src[0]->view_src != nullptr)
    return Rejected("a concrete row-invariant BF16 vector recipe with an unchanged weight leaf");
  return {};
}

ggml_tensor* Mxfp8Quantize(ggml_context* context, ggml_tensor* x) {
  const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(x->ne[0]),
                                 .rows = static_cast<std::uint64_t>(x->ne[1])};
  return WithInts(
      Custom(context, GGML_TYPE_I8, {static_cast<std::int64_t>(layout.bytes()), 1, 1, 1}, {x},
             kTagMxfp8Quantize.data()),
      {x->ne[0], x->ne[1]});
}

ggml_tensor* Mxfp8Swizzle(ggml_context* context, ggml_tensor* scales) {
  const std::int64_t n = scales->ne[1];
  const std::int64_t k = scales->ne[0] * static_cast<std::int64_t>(mxfp8::kBlock);
  return WithInts(Custom(context, GGML_TYPE_I8,
                         {static_cast<std::int64_t>(mxfp8::SwizzledScaleBytes(
                              static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k))),
                          1, 1, 1},
                         {scales}, kTagMxfp8Swizzle.data()),
                  {n, k});
}

ggml_tensor* Mxfp8Gemm(ggml_context* context, ggml_tensor* a, ggml_tensor* codes,
                       ggml_tensor* scales, ggml_type type, std::int64_t t) {
  const std::int64_t k = codes->ne[0];
  const std::int64_t n = codes->ne[1];
  return WithInts(Custom(context, type, {n, t, 1, 1}, {a, codes, scales}, kTagMxfp8Gemm.data()),
                  {k, n, t});
}

ggml_tensor* Mxfp8GemmAdd(ggml_context* context, ggml_tensor* a, ggml_tensor* codes,
                          ggml_tensor* scales, ggml_tensor* residual, std::int64_t t) {
  const std::int64_t k = codes->ne[0];
  const std::int64_t n = codes->ne[1];
  return WithInts(Custom(context, GGML_TYPE_F32, {n, t, 1, 1}, {a, codes, scales, residual},
                         kTagMxfp8GemmAdd.data()),
                  {k, n, t});
}

namespace {

// Extents the MXFP8 operations take: k a multiple of 128 (whole scale atoms
// along k), each within the kernels' 32-bit grids.
bool Mxfp8Extents(std::int64_t k, std::int64_t rows) {
  return k > 0 && k % 128 == 0 && k <= (1 << 20) && rows > 0 &&
         std::cmp_less_equal(mxfp8::PaddedRows(static_cast<std::uint64_t>(rows)), kInt32Max) &&
         std::cmp_less_equal(
             mxfp8::PaddedRows(static_cast<std::uint64_t>(rows)) * static_cast<std::uint64_t>(k),
             kInt32Max * std::uint64_t{32});
}

}  // namespace

std::expected<void, KernelFailure> CheckMxfp8Quantize(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8Quantize, 1); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const std::int64_t k = LlmpOpInt(node, 0);
  const std::int64_t t = LlmpOpInt(node, 1);
  const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(k),
                                 .rows = static_cast<std::uint64_t>(t)};
  if (!Mxfp8Extents(k, t) || (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) ||
      !Shaped(x, k, t, 1) || x->nb[0] != ggml_type_size(x->type) || x->nb[1] % 16 != 0 ||
      x->nb[1] < ggml_row_size(x->type, k) || !Aligned(x, 16) || AnyEmpty({x}) || !AllSane({x}) ||
      !AllCurrent({x})) {
    return Rejected(
        "F32 or BF16 rows [k, t], k a multiple of 128, at a 16-byte aligned stride of a row or "
        "more");
  }
  if (node->type != GGML_TYPE_I8 ||
      !Shaped(node, static_cast<std::int64_t>(layout.bytes()), 1, 1) || !Aligned(node, 16) ||
      !Disjoint(node, x, false)) {
    return Rejected("an aligned I8 output of the quantized rows' layout, disjoint from x");
  }
  return CheckDense(node, {});
}

bool Relu2Mxfp8QuantizeFits(const ggml_tensor* act, const ggml_tensor* quant) {
  if (act == nullptr || quant == nullptr || act->view_src != nullptr ||
      quant->view_src != nullptr) {
    return false;
  }
  const LlmpOp act_op = LlmpOpOf(act);
  if ((act_op != LlmpOp::kRelu2 && act_op != LlmpOp::kClampedRelu2) ||
      LlmpOpOf(quant) != LlmpOp::kMxfp8Quantize || quant->src[0] != act || act->src[0] == nullptr) {
    return false;
  }
  if (act_op == LlmpOp::kClampedRelu2) {
    const float cs = LlmpOpFloat(act, 0);
    if (!std::isfinite(cs) || cs < 0.0F) return false;
  }
  const ggml_tensor* x = act->src[0];
  bool x_aligned16 = false;
  if (x->data != nullptr) {
    x_aligned16 = Aligned(x, 16);
  } else {
    std::size_t total_offs = 0;
    for (const ggml_tensor* cur = x; cur != nullptr && cur->view_src != nullptr;
         cur = cur->view_src) {
      total_offs += cur->view_offs;
    }
    x_aligned16 = (total_offs % 16U) == 0U;
  }
  if (!x_aligned16) return false;
  const std::int64_t k = LlmpOpInt(quant, 0);
  const std::int64_t t = LlmpOpInt(quant, 1);
  const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(k),
                                 .rows = static_cast<std::uint64_t>(t)};
  return Mxfp8Extents(k, t) && x->type == GGML_TYPE_F32 && act->type == GGML_TYPE_F32 &&
         quant->type == GGML_TYPE_I8 && Shaped(x, k, t, 1) && Shaped(act, k, t, 1) &&
         Shaped(quant, static_cast<std::int64_t>(layout.bytes()), 1, 1) &&
         x->nb[0] == sizeof(float) && (x->nb[1] % 16U) == 0U &&
         x->nb[1] >= ggml_row_size(GGML_TYPE_F32, k) && ggml_is_contiguous(x) &&
         ggml_is_contiguous(act);
}

std::expected<void, KernelFailure> CheckRelu2Mxfp8Quantize(const ggml_tensor* act,
                                                           const ggml_tensor* quant) {
  if (!Relu2Mxfp8QuantizeFits(act, quant)) {
    return Rejected("not a contiguous F32 relu2/clamped_relu2 feeding llmp.mxfp8.quantize");
  }
  if (LlmpOpOf(act) == LlmpOp::kClampedRelu2) {
    if (auto checked = CheckClampedRelu2(act); !checked) return checked;
  } else {
    if (auto checked = CheckRelu2(act); !checked) return checked;
  }
  if (auto checked = CheckMxfp8Quantize(quant); !checked) return checked;
  const ggml_tensor* x = act->src[0];
  if (!Aligned(x, 16) || !Disjoint(quant, x, false)) {
    return Rejected("relu2.mxfp8_quantize input must be 16-byte aligned and disjoint from output");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMxfp8Swizzle(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8Swizzle, 1); !checked) {
    return checked;
  }
  const ggml_tensor* scales = node->src[0];
  const std::int64_t n = LlmpOpInt(node, 0);
  const std::int64_t k = LlmpOpInt(node, 1);
  if (!Mxfp8Extents(k, n) || !IsBytes(scales) ||
      !Shaped(scales, k / static_cast<std::int64_t>(mxfp8::kBlock), n, 1) ||
      node->type != GGML_TYPE_I8 ||
      !Shaped(node,
              static_cast<std::int64_t>(mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(n),
                                                                  static_cast<std::uint64_t>(k))),
              1, 1) ||
      !Aligned(node, 16)) {
    return Rejected("I8 scales [k / 32, n] into the product's swizzled layout");
  }
  return CheckDense(node, {scales});
}

std::expected<void, KernelFailure> CheckMxfp8Gemm(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8Gemm, 3); !checked) {
    return checked;
  }
  const ggml_tensor* a = node->src[0];
  const ggml_tensor* codes = node->src[1];
  const ggml_tensor* scales = node->src[2];
  const std::int64_t k = LlmpOpInt(node, 0);
  const std::int64_t n = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  // The activations: a quantization of [k, t] (llmp.mxfp8.quantize's, or
  // a fusion's that ends in one), I8 bytes of the rows' layout.
  const mxfp8::RowsLayout rows{.k = static_cast<std::uint64_t>(k),
                               .rows = static_cast<std::uint64_t>(t)};
  if (!Mxfp8Extents(k, t) || !Mxfp8Extents(k, n) || !IsBytes(a) ||
      !Shaped(a, static_cast<std::int64_t>(rows.bytes()), 1, 1) ||
      (LlmpOpOf(a) == LlmpOp::kMxfp8Quantize && (LlmpOpInt(a, 0) != k || LlmpOpInt(a, 1) != t)) ||
      !IsBytes(scales) ||
      !Shaped(scales,
              static_cast<std::int64_t>(mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(n),
                                                                  static_cast<std::uint64_t>(k))),
              1, 1) ||
      (LlmpOpOf(scales) == LlmpOp::kMxfp8Swizzle &&
       (LlmpOpInt(scales, 0) != n || LlmpOpInt(scales, 1) != k)) ||
      !Aligned(a, 16) || !Aligned(scales, 16)) {
    return Rejected("the quantized activations [k, t] and the weight's swizzled scales [n, k]");
  }
  if (!IsBytes(codes) || !Shaped(codes, k, n, 1) || !Aligned(codes, 16)) {
    return Rejected("the weight's I8 codes [k, n], 16-byte aligned");
  }
  const std::size_t element = ggml_type_size(node->type);
  if ((node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_BF16) || !Shaped(node, n, t, 1) ||
      (static_cast<std::uint64_t>(n) * element) % 16 != 0 || !Aligned(node, 16)) {
    return Rejected("an F32 or BF16 output [n, t], its rows whole 16 bytes, 16-byte aligned");
  }
  return CheckDense(node, {a, codes, scales});
}

std::expected<void, KernelFailure> CheckMxfp8GemmAdd(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8GemmAdd, 4); !checked) {
    return checked;
  }
  const ggml_tensor* a = node->src[0];
  const ggml_tensor* codes = node->src[1];
  const ggml_tensor* scales = node->src[2];
  const ggml_tensor* residual = node->src[3];
  const std::int64_t k = LlmpOpInt(node, 0);
  const std::int64_t n = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  const mxfp8::RowsLayout rows{.k = static_cast<std::uint64_t>(k),
                               .rows = static_cast<std::uint64_t>(t)};
  if (!Mxfp8Extents(k, t) || !Mxfp8Extents(k, n) || !IsBytes(a) ||
      !Shaped(a, static_cast<std::int64_t>(rows.bytes()), 1, 1) ||
      (LlmpOpOf(a) == LlmpOp::kMxfp8Quantize && (LlmpOpInt(a, 0) != k || LlmpOpInt(a, 1) != t)) ||
      !IsBytes(scales) ||
      !Shaped(scales,
              static_cast<std::int64_t>(mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(n),
                                                                  static_cast<std::uint64_t>(k))),
              1, 1) ||
      (LlmpOpOf(scales) == LlmpOp::kMxfp8Swizzle &&
       (LlmpOpInt(scales, 0) != n || LlmpOpInt(scales, 1) != k)) ||
      !Aligned(a, 16) || !Aligned(scales, 16)) {
    return Rejected("the quantized activations [k, t] and the weight's swizzled scales [n, k]");
  }
  if (!IsBytes(codes) || !Shaped(codes, k, n, 1) || !Aligned(codes, 16)) {
    return Rejected("the weight's I8 codes [k, n], 16-byte aligned");
  }
  if (!IsF32(residual) || !Shaped(residual, n, t, 1) || !Aligned(residual, 16)) {
    return Rejected("an F32 residual [n, t], 16-byte aligned");
  }
  if (!IsF32(node) || !Shaped(node, n, t, 1) || (static_cast<std::uint64_t>(n) * 4U) % 16 != 0 ||
      !Aligned(node, 16)) {
    return Rejected("an F32 output [n, t], its rows whole 16 bytes, 16-byte aligned");
  }
  return CheckDense(node, {a, codes, scales, residual});
}

ggml_tensor* Nvfp4Gemm(ggml_context* context, ggml_tensor* x, ggml_tensor* codes,
                       ggml_tensor* scales, ggml_tensor* tensor_scale, std::int64_t n, bool atoms) {
  const std::int64_t k = x->ne[0];
  const std::int64_t t = x->ne[1];
  return WithInts(Custom(context, GGML_TYPE_F32, {n, t, 1, 1}, {x, codes, scales, tensor_scale},
                         kTagNvfp4Gemm.data()),
                  {k, n, t, atoms ? 1 : 0});
}

std::expected<void, KernelFailure> CheckNvfp4Gemm(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kNvfp4Gemm, 4); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* codes = node->src[1];
  const ggml_tensor* scales = node->src[2];
  const ggml_tensor* tensor_scale = node->src[3];
  const std::int64_t k = LlmpOpInt(node, 0);
  const std::int64_t n = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  // Whole 64-value atom columns along k, whole 16-byte output rows, every
  // extent within CUTLASS's 32-bit problem and the quantization's grid.
  const auto padded = [](std::int64_t rows) {
    return nvfp4::PaddedRows(static_cast<std::uint64_t>(rows));
  };
  // The scale move's grid takes a 128-row group of the weight a block row
  // (CUDA's grid y: 65,535 groups).
  if (k <= 0 || k % 64 != 0 || k > (1 << 20) || n <= 0 || n % 4 != 0 || t <= 0 ||
      padded(n) / nvfp4::kAtomRows > 65535U || std::cmp_greater(padded(n), kInt32Max) ||
      std::cmp_greater(padded(t), kInt32Max) ||
      padded(n) * static_cast<std::uint64_t>(k) > kInt32Max * std::uint64_t{16} ||
      padded(t) * static_cast<std::uint64_t>(k) > kInt32Max * std::uint64_t{16}) {
    return Rejected(
        "k a multiple of 64, n of 4 (65,535 groups of 128), within the kernels' 32-bit extents");
  }
  if (x->type != GGML_TYPE_F32 || !Shaped(x, k, t, 1) || x->nb[0] != sizeof(float) ||
      x->nb[1] % 16 != 0 || x->nb[1] < ggml_row_size(x->type, k) || !Aligned(x, 16) ||
      AnyEmpty({x}) || !AllSane({x}) || !AllCurrent({x}) || !Disjoint(node, x, false)) {
    return Rejected("F32 rows [k, t] at a 16-byte aligned stride of a row or more");
  }
  const auto un = static_cast<std::uint64_t>(n);
  const auto uk = static_cast<std::uint64_t>(k);
  // Split scales (n rows), or scale atoms (whole 128-row atoms, CUTLASS's
  // SFB as stored: no per-call move).
  const std::int64_t atoms = LlmpOpInt(node, 3);
  const std::uint64_t scale_rows = atoms != 0 ? padded(n) : un;
  if ((atoms != 0 && atoms != 1) || !IsBytes(codes) || ggml_nbytes(codes) != un * (uk / 2) ||
      !Aligned(codes, 16) || !IsBytes(scales) ||
      ggml_nbytes(scales) != scale_rows * (uk / nvfp4::kBlock) ||
      !Aligned(scales, atoms != 0 ? 128 : 4) || ggml_nbytes(tensor_scale) != sizeof(float) ||
      !Aligned(tensor_scale, 4)) {
    return Rejected("the weight's NVFP4 codes, split or atom block scales and F32 tensor scale");
  }
  if (!Shaped(node, n, t, 1) || !Aligned(node, 16)) {
    return Rejected("an F32 output [n, t], 16-byte aligned");
  }
  return CheckDense(node, {codes, scales, tensor_scale});
}

bool HcPrepVectorExtents(std::uint64_t width, std::uint64_t hc, std::uint64_t rows) {
  return width > 0 && width % 4 == 0 && width / 4 <= 1024 && hc > 0 && hc <= 8 && rows > 0 &&
         rows <= INT32_MAX;
}

bool HcPrepExtents(std::uint64_t width, std::uint64_t hc, std::uint64_t rows, bool combine,
                   bool inject) {
  constexpr auto max = static_cast<std::uint64_t>(INT64_MAX);
  if (!HcNormExtents(width, hc, rows)) return false;
  const auto count = width * hc * rows;
  // The inject matrix and all aligned blob sections must fit signed bytes.
  if (inject && width * hc > max / 2 / hc) return false;
  std::uint64_t total = combine ? count * 4 : 0;
  const auto append = [&](std::uint64_t bytes) {
    if (total > max - 255) return false;
    total = HcPrepLayout::Align(total);
    if (bytes > max - total) return false;
    total += bytes;
    return true;
  };
  if (!append(count * 2) || !append(inject ? hc * rows * 4 : 0)) return false;
  return !inject || HcPrepVectorExtents(width, hc, rows) || append(hc * rows * 4);
}

std::uint64_t HcPrepLayout::bytes() const {
  if (!HcPrepExtents(static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(hc),
                     static_cast<std::uint64_t>(t), combine, inject))
    return UINT64_MAX;
  const auto tail =
      inject ? static_cast<std::uint64_t>(hc) * static_cast<std::uint64_t>(t) * sizeof(float) : 0;
  return inject &&
                 !HcPrepVectorExtents(static_cast<std::uint64_t>(width),
                                      static_cast<std::uint64_t>(hc), static_cast<std::uint64_t>(t))
             ? inverse() + tail
             : logits() + tail;
}

ggml_tensor* HcPrep(ggml_context* context, ggml_tensor* x, ggml_tensor* norm, ggml_tensor* inject,
                    ggml_tensor* out, ggml_tensor* logits, float eps, bool xn_f16) {
  HcInjectSpec spec{};
  if (inject != nullptr) {
    spec.kind = inject->type == GGML_TYPE_F16
                    ? HcInjectKind::kF16
                    : (inject->type == GGML_TYPE_Q8_0 ? HcInjectKind::kQ8_0 : HcInjectKind::kBf16);
    spec.codes = inject;
  }
  return HcPrepQuantized(context, x, norm, spec, out, logits, eps, xn_f16);
}

ggml_tensor* HcPrepQuantized(ggml_context* context, ggml_tensor* x, ggml_tensor* norm,
                             const HcInjectSpec& inject, ggml_tensor* out, ggml_tensor* logits,
                             float eps, bool xn_f16) {
  const bool has_inject = inject.kind != HcInjectKind::kNone;
  if (!x || !norm || (out == nullptr) != (logits == nullptr) ||
      !HcPrepExtents(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                     static_cast<std::uint64_t>(x->ne[2]), out != nullptr, has_inject) ||
      !std::isfinite(eps) || eps < 0.0F)
    return nullptr;
  const HcPrepLayout layout{.width = x->ne[0],
                            .hc = x->ne[1],
                            .t = x->ne[2],
                            .combine = out != nullptr,
                            .inject = has_inject};
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  std::size_t n = 0;
  list[n++] = x;
  list[n++] = norm;
  std::int32_t affine_flags = 0;
  if (inject.kind == HcInjectKind::kBf16 || inject.kind == HcInjectKind::kF16 ||
      inject.kind == HcInjectKind::kQ8_0) {
    if (!inject.codes) return nullptr;
    list[n++] = inject.codes;
  } else if (inject.kind == HcInjectKind::kAffine) {
    if (!inject.codes || !inject.scales) return nullptr;
    list[n++] = inject.codes;
    list[n++] = inject.scales;
    const bool has_aux = inject.aux != nullptr;
    if (has_aux) list[n++] = inject.aux;
    affine_flags = static_cast<std::int32_t>(inject.bits) |
                   (static_cast<std::int32_t>(inject.group) << 8) |
                   (static_cast<std::int32_t>(inject.scale_elem & 3U) << 20) |
                   (inject.zero_point ? (1 << 22) : 0) | (has_aux ? (1 << 23) : 0);
  } else if (inject.kind == HcInjectKind::kMxfp8Split || inject.kind == HcInjectKind::kMxfp8Atoms) {
    if (!inject.codes || !inject.scales) return nullptr;
    list[n++] = inject.codes;
    list[n++] = inject.scales;
  } else if (inject.kind != HcInjectKind::kNone) {
    return nullptr;
  }
  if (xn_f16) affine_flags |= (1 << 24);
  if (out != nullptr) {
    list[n++] = out;
    list[n++] = logits;
  }
  ggml_tensor* node =
      ggml_custom_4d(context, GGML_TYPE_I8, static_cast<std::int64_t>(layout.bytes()), 1, 1, 1,
                     list.data(), static_cast<int>(n), &LlmpCustomTag, 1, kTagHcPrep.data());
  WithInts(node, {layout.width, layout.hc, layout.t, layout.combine ? 1 : 0, layout.inject ? 1 : 0,
                  0, static_cast<std::int64_t>(inject.kind), affine_flags});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 20, &eps, sizeof(eps));
  return node;
}

ggml_tensor* HcLo(ggml_context* context, ggml_tensor* lo, std::int64_t hc) {
  if (hc <= 0) return nullptr;
  return ScaledSiluBf16(context, lo, 1.0f / static_cast<float>(hc));
}

ggml_tensor* ScaledSiluBf16(ggml_context* context, ggml_tensor* lo, float scale,
                            ggml_type out_type) {
  if (!IsF32(lo) || (out_type != GGML_TYPE_BF16 && out_type != GGML_TYPE_F16) || lo->ne[0] <= 0 ||
      lo->ne[1] <= 0 || lo->ne[2] != 1 || lo->ne[3] != 1 || lo->ne[0] > INT32_MAX / lo->ne[1] ||
      !std::isfinite(scale))
    return nullptr;
  return WithEps(Custom(context, out_type, {lo->ne[0], lo->ne[1], 1, 1}, {lo}, kTagHcLo.data()),
                 scale);
}

std::uint64_t HcMixLayout::quantized_bytes() const {
  return mxfp8::RowsLayout{.k = static_cast<std::uint64_t>(width),
                           .rows = static_cast<std::uint64_t>(t)}
      .bytes();
}

bool HcFoldExtents(std::int64_t width, std::int64_t hc, std::int64_t rows, bool prepared) {
  return width > 0 && width <= INT32_MAX && width % 8 == 0 && hc > 0 && hc <= INT32_MAX &&
         rows > 0 && rows <= INT32_MAX && width / 8 <= INT32_MAX / rows &&
         width * hc <= INT64_MAX / 2 / rows && (!prepared || Mxfp8Extents(width, rows));
}

ggml_tensor* HcMixBf16(ggml_context* context, ggml_tensor* normed, ggml_tensor* gate,
                       std::int64_t hc, bool mxfp8, bool bf16, bool write_f32) {
  if (!normed || !gate || hc <= 0 || normed->ne[0] % hc != 0 ||
      !HcFoldExtents(normed->ne[0] / hc, hc, normed->ne[1], mxfp8))
    return nullptr;
  const std::int64_t width = normed->ne[0] / hc;
  const std::int64_t t = normed->ne[1];
  if (!mxfp8 && !bf16) {
    if (!write_f32) return nullptr;
    return WithInts(
        Custom(context, GGML_TYPE_F32, {width, t, 1, 1}, {normed, gate}, kTagHcMixBf16.data()),
        {hc, width, t, 0, 0, 0});
  }
  const HcMixLayout layout{.width = width, .t = t, .mxfp8 = mxfp8, .bf16 = bf16};
  return WithInts(
      Custom(context, GGML_TYPE_I8, {static_cast<std::int64_t>(layout.bytes()), 1, 1, 1},
             {normed, gate}, kTagHcMixBf16.data()),
      {hc, width, t, mxfp8 ? 1 : 0, bf16 ? 1 : 0, write_f32 ? 0 : 1});
}

ggml_tensor* GemmBf16HcFold(ggml_context* context, ggml_tensor* w_up, ggml_tensor* lob,
                            ggml_tensor* xn, std::int64_t hc, bool rounded) {
  if (!w_up || !lob || !xn || hc != 4 || w_up->ne[1] <= 0 || w_up->ne[1] % hc != 0 ||
      w_up->ne[0] <= 0 || lob->ne[1] <= 0) {
    return nullptr;
  }
  const std::int64_t width = w_up->ne[1] / hc;
  const std::int64_t t = lob->ne[1];
  const ggml_type out_type =
      rounded ? (lob->type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_BF16) : GGML_TYPE_F32;
  return WithInts(
      Custom(context, out_type, {width, t, 1, 1}, {w_up, lob, xn}, kTagGemmBf16HcFold.data()),
      {hc, width, t, rounded ? 1 : 0});
}

namespace {

HcPrepLayout HcPrepLayoutOf(const ggml_tensor* node) {
  return {.width = node && node->src[0] ? node->src[0]->ne[0] : 0,
          .hc = node && node->src[0] ? node->src[0]->ne[1] : 0,
          .t = node && node->src[0] ? node->src[0]->ne[2] : 0,
          .combine = LlmpOpInt(node, 3) == 1,
          .inject = LlmpOpInt(node, 4) == 1};
}

// Packed rows [n0, n1] of `type`, 16-byte aligned: views of a blob too.
bool Rows(const ggml_tensor* t, ggml_type type, std::int64_t n0, std::int64_t n1) {
  return t != nullptr && t->type == type && Shaped(t, n0, n1, 1) && Packed(t) && Aligned(t, 16) &&
         !AnyEmpty({t}) && AllSane({t}) && AllCurrent({t});
}

}  // namespace

std::expected<void, KernelFailure> CheckHcPrep(const ggml_tensor* node) {
  if (!node) return Rejected("an HC preparation node");
  const HcPrepLayout l = HcPrepLayoutOf(node);
  const auto raw_kind = static_cast<HcInjectKind>(LlmpOpInt(node, 6));
  const HcInjectKind inject_kind =
      l.inject ? (raw_kind == HcInjectKind::kNone ? HcInjectKind::kBf16 : raw_kind)
               : HcInjectKind::kNone;
  const std::int32_t affine_flags = static_cast<std::int32_t>(LlmpOpInt(node, 7));
  const bool affine_has_aux = (affine_flags & (1 << 23)) != 0;
  int inject_arity = 0;
  if (inject_kind == HcInjectKind::kBf16 || inject_kind == HcInjectKind::kF16 ||
      inject_kind == HcInjectKind::kQ8_0) {
    inject_arity = 1;
  } else if (inject_kind == HcInjectKind::kAffine) {
    inject_arity = affine_has_aux ? 3 : 2;
  } else if (inject_kind == HcInjectKind::kMxfp8Split || inject_kind == HcInjectKind::kMxfp8Atoms) {
    inject_arity = 2;
  } else if (inject_kind != HcInjectKind::kNone) {
    return Rejected("unknown HC injection weight kind");
  }
  const int arity = 2 + inject_arity + (l.combine ? 2 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kHcPrep, arity); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* norm = node->src[1];
  const ggml_tensor* out = l.combine ? node->src[2 + inject_arity] : nullptr;
  const ggml_tensor* logits = l.combine ? node->src[3 + inject_arity] : nullptr;
  const float eps = LlmpOpFloat(node, 5);
  if (!HcPrepExtents(static_cast<std::uint64_t>(l.width), static_cast<std::uint64_t>(l.hc),
                     static_cast<std::uint64_t>(l.t), l.combine, l.inject) ||
      (LlmpOpInt(node, 3) != 0 && !l.combine) || (LlmpOpInt(node, 4) != 0 && !l.inject) ||
      !std::isfinite(eps) || eps < 0.0F)
    return Rejected("positive HC extents within signed storage and finite nonnegative epsilon");
  const std::int64_t wide = l.width * l.hc;
  const bool vector =
      HcPrepVectorExtents(static_cast<std::uint64_t>(l.width), static_cast<std::uint64_t>(l.hc),
                          static_cast<std::uint64_t>(l.t));
  const std::size_t alignment = vector ? 16 : 4;
  if (!IsF32(x) || !Shaped(x, l.width, l.hc, l.t) || !Aligned(x, alignment) ||
      !Vector(norm, wide) || !Aligned(norm, alignment) ||
      (out && (!IsF32(out) || !Shaped(out, l.width, l.t, 1) || !Aligned(out, alignment))) ||
      (logits && (!IsF32(logits) || !Shaped(logits, l.hc, l.t, 1) || !Aligned(logits, 4))))
    return Rejected("packed F32 streams, norm, output and logits");
  if (inject_kind == HcInjectKind::kBf16 || inject_kind == HcInjectKind::kF16) {
    const ggml_tensor* inject = node->src[2];
    const ggml_type want = inject_kind == HcInjectKind::kF16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    if (inject->type != want || !Shaped(inject, wide, l.hc, 1) || !Aligned(inject, vector ? 16 : 2))
      return Rejected("BF16/F16 injection matrix");
    if (auto checked = CheckDense(node, {inject}); !checked) return checked;
  } else if (inject_kind == HcInjectKind::kQ8_0) {
    const ggml_tensor* inject = node->src[2];
    if (inject->type != GGML_TYPE_Q8_0 || !Shaped(inject, wide, l.hc, 1) ||
        !ggml_is_contiguous(inject) || (wide % 32) != 0)
      return Rejected("Q8_0 injection matrix");
    if (auto checked = CheckDense(node, {inject}); !checked) return checked;
  } else if (inject_kind == HcInjectKind::kAffine) {
    const int bits = affine_flags & 0xFF;
    const int group = (affine_flags >> 8) & 0xFF;
    const int scale_elem = (affine_flags >> 20) & 3;
    const bool zero_point = (affine_flags & (1 << 22)) != 0;
    if ((bits != 4 && bits != 8) || (group != 32 && group != 64 && group != 128) ||
        (scale_elem < 1 || scale_elem > 3) || wide % group != 0)
      return Rejected("supported affine injection parameters");
    const std::int64_t code_row = (wide * bits) / 8;
    const std::int64_t groups = wide / group;
    const std::int64_t elem_bytes = scale_elem == 3 ? 4 : 2;
    const std::int64_t scale_row = groups * elem_bytes;
    const ggml_tensor* codes = node->src[2];
    const ggml_tensor* scales = node->src[3];
    const std::size_t elem_align = static_cast<std::size_t>(elem_bytes);
    if (!IsBytes(codes) || !Shaped(codes, code_row, l.hc, 1) || !Packed(codes) ||
        !Aligned(codes, vector ? (bits == 4 ? 2U : 4U) : 1U) || !IsBytes(scales) ||
        !Shaped(scales, scale_row, l.hc, 1) || !Packed(scales) || !Aligned(scales, elem_align))
      return Rejected("packed affine injection codes and scales");
    if (auto checked = CheckDense(node, {codes, scales}); !checked) return checked;
    if (affine_has_aux) {
      const ggml_tensor* aux = node->src[4];
      const std::int64_t aux_row = zero_point ? ((groups * bits) + 7) / 8 : scale_row;
      if (!IsBytes(aux) || !Shaped(aux, aux_row, l.hc, 1) || !Packed(aux) ||
          !Aligned(aux, zero_point ? 1U : elem_align))
        return Rejected("packed affine injection biases or zero points");
      if (auto checked = CheckDense(node, {aux}); !checked) return checked;
    }
  } else if (inject_kind == HcInjectKind::kMxfp8Split || inject_kind == HcInjectKind::kMxfp8Atoms) {
    const ggml_tensor* codes = node->src[2];
    const ggml_tensor* scales = node->src[3];
    if (auto checked = CheckMxfp8Weights(codes, scales, inject_kind == HcInjectKind::kMxfp8Atoms);
        !checked)
      return checked;
    if (codes->ne[0] != wide || codes->ne[1] != l.hc)
      return Rejected("MXFP8 injection matrix matching [width * hc, hc]");
    if (auto checked = CheckDense(node, {codes, scales}); !checked) return checked;
  }
  if (vector &&
      (LlmpOpInt(node, 0) != l.width || LlmpOpInt(node, 1) != l.hc || LlmpOpInt(node, 2) != l.t))
    return Rejected("vector schedule dimensions matching the source");
  if (node->type != GGML_TYPE_I8 || !Shaped(node, static_cast<std::int64_t>(l.bytes()), 1, 1) ||
      !Aligned(node, 256))
    return Rejected("a 256-byte aligned I8 blob including all intermediate scales");
  if (auto checked = CheckDense(node, {x, norm}); !checked) return checked;
  for (const auto* operand : {out, logits}) {
    if (operand) {
      if (auto checked = CheckDense(node, {operand}); !checked) return checked;
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckHcPrepSchedule(const ggml_tensor* node, bool vector) {
  if (auto checked = CheckHcPrep(node); !checked) return checked;
  const auto l = HcPrepLayoutOf(node);
  if (HcPrepVectorExtents(static_cast<std::uint64_t>(l.width), static_cast<std::uint64_t>(l.hc),
                          static_cast<std::uint64_t>(l.t)) != vector)
    return Rejected("the selected HC preparation schedule's concrete geometry");
  return {};
}

std::expected<void, KernelFailure> CheckHcLo(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kHcLo, 1); !checked) {
    return checked;
  }
  const ggml_tensor* lo = node->src[0];
  const float scale = LlmpOpEps(node);
  if (!AllSane({lo, node}) || !IsF32(lo) || lo->ne[2] != 1 || lo->ne[3] != 1 ||
      (node->type != GGML_TYPE_BF16 && node->type != GGML_TYPE_F16) ||
      !ggml_are_same_shape(node, lo) || !std::isfinite(scale) || lo->ne[0] <= 0 || lo->ne[1] <= 0 ||
      lo->ne[0] > INT32_MAX / lo->ne[1] || !Aligned(lo, sizeof(float)) || !Aligned(node, 2)) {
    return Rejected("bounded F32 [rank, t] into BF16/F16 of its shape, with a finite scale");
  }
  return CheckDense(node, {lo});
}

std::expected<void, KernelFailure> CheckHcMixBf16(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kHcMixBf16, 2); !checked) {
    return checked;
  }
  const ggml_tensor* normed = node->src[0];
  const ggml_tensor* gate = node->src[1];
  const std::int64_t hc = LlmpOpInt(node, 0);
  const std::int64_t width = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  const std::int64_t raw_mxfp8 = LlmpOpInt(node, 3);
  const std::int64_t raw_bf16 = LlmpOpInt(node, 4);
  const std::int64_t raw_skip_f32 = LlmpOpInt(node, 5);
  const bool mxfp8 = raw_mxfp8 == 1;
  const bool bf16 = raw_bf16 == 1;
  const bool skip_f32 = raw_skip_f32 == 1;
  const bool blob = mxfp8 || bf16;
  const HcMixLayout layout{.width = width, .t = t, .mxfp8 = mxfp8, .bf16 = bf16};
  const ggml_type half_type = normed->type;
  if (!HcFoldExtents(width, hc, t, mxfp8) || (raw_mxfp8 != 0 && !mxfp8) ||
      (raw_bf16 != 0 && !bf16) || (raw_skip_f32 != 0 && !skip_f32) || (!blob && skip_f32) ||
      (half_type != GGML_TYPE_BF16 && half_type != GGML_TYPE_F16) ||
      !Rows(normed, half_type, width * hc, t) || !Rows(gate, half_type, width * hc, t) ||
      !Aligned(node, blob ? 256 : 16) || std::cmp_greater(width * t / 8, kInt32Max)) {
    return Rejected(
        "BF16/F16 normalized streams and logits [width · hc, t], width whole 8 values (128 for the "
        "quantization)");
  }
  if (blob ? node->type != GGML_TYPE_I8 ||
                 !Shaped(node, static_cast<std::int64_t>(layout.bytes()), 1, 1)
           : !IsF32(node) || !Shaped(node, width, t, 1)) {
    return Rejected("an F32 output [width, t], or the blob of its layout");
  }
  return CheckDense(node, {normed, gate});
}

std::expected<void, KernelFailure> CheckGemmBf16HcFold(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGemmBf16HcFold, 3); !checked) {
    return checked;
  }
  const ggml_tensor* w_up = node->src[0];
  const ggml_tensor* lob = node->src[1];
  const ggml_tensor* xn = node->src[2];
  const std::int64_t hc = LlmpOpInt(node, 0);
  const std::int64_t width = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  const std::int64_t raw_rounded = LlmpOpInt(node, 3);
  const bool rounded = raw_rounded == 1;
  if (hc != 4 || width <= 0 || width % 32 != 0 || t <= 0 || (raw_rounded != 0 && !rounded) ||
      w_up == nullptr || lob == nullptr || xn == nullptr) {
    return Rejected("4-stream BF16 hc_up + hc_fold with width multiple of 32");
  }
  const std::int64_t k = w_up->ne[0];
  const std::int64_t n = width * hc;
  const ggml_type half_type = w_up->type;
  if (k <= 0 || k % 32 != 0 || (half_type != GGML_TYPE_BF16 && half_type != GGML_TYPE_F16) ||
      !Rows(w_up, half_type, k, n) || !Rows(lob, half_type, k, t) || !Rows(xn, half_type, n, t)) {
    return Rejected(
        "BF16/F16 packed 16B-aligned w_up [K, 4*W], lob [K, T], xn [4*W, T] with K%32==0");
  }
  const ggml_type want_type = rounded ? half_type : GGML_TYPE_F32;
  if (node->type != want_type || !Shaped(node, width, t, 1) || !Aligned(node, rounded ? 8 : 16)) {
    return Rejected("packed BF16/F16/F32 output [W, T]");
  }
  return CheckDense(node, {w_up, lob, xn});
}

std::expected<void, KernelFailure> CheckGemmBf16QuantHcFold(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGemmBf16HcFold, 3); !checked) {
    return checked;
  }
  const ggml_tensor* w_up = node->src[0];
  const ggml_tensor* lob = node->src[1];
  const ggml_tensor* xn = node->src[2];
  const std::int64_t hc = LlmpOpInt(node, 0);
  const std::int64_t width = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  const std::int64_t raw_rounded = LlmpOpInt(node, 3);
  const bool rounded = raw_rounded == 1;
  if (hc != 4 || width <= 0 || width % 32 != 0 || t <= 16 || (raw_rounded != 0 && !rounded) ||
      w_up == nullptr || lob == nullptr || xn == nullptr || !IsGgmlHalfDequantType(w_up->type)) {
    return Rejected("4-stream quantized hc_up + hc_fold requires t>16 and width%32==0");
  }
  const std::int64_t k = w_up->ne[0];
  const std::int64_t n = width * hc;
  const ggml_type half_type = lob->type;
  if (k <= 0 || k % 32 != 0 || (k % ggml_blck_size(w_up->type)) != 0 || !Shaped(w_up, k, n, 1) ||
      !ggml_is_contiguous(w_up) || (half_type != GGML_TYPE_BF16 && half_type != GGML_TYPE_F16) ||
      !Rows(lob, half_type, k, t) || !Rows(xn, half_type, n, t)) {
    return Rejected("quantized w_up [K, 4*W] and half lob/xn with K%32==0");
  }
  const ggml_type want_type = rounded ? half_type : GGML_TYPE_F32;
  if (node->type != want_type || !Shaped(node, width, t, 1) || !Aligned(node, rounded ? 8 : 16)) {
    return Rejected("packed BF16/F16/F32 output [W, T]");
  }
  return CheckDense(node, {w_up, lob, xn});
}

std::expected<std::uint64_t, KernelFailure> PlanGemmBf16QuantHcFold(const ggml_tensor* node) {
  if (auto checked = CheckGemmBf16QuantHcFold(node); !checked) {
    return std::unexpected(checked.error());
  }
  const std::uint64_t bytes = static_cast<std::uint64_t>(node->src[0]->ne[0]) *
                              static_cast<std::uint64_t>(node->src[0]->ne[1]) * 2U;
  return (bytes + 255U) & ~std::uint64_t{255};
}

std::expected<void, KernelFailure> CheckGemvBf16HcLo(const ggml_tensor* mm,
                                                     const ggml_tensor* hc_lo) {
  if (auto checked = CheckGemmBf16(mm); !checked) return checked;
  if (auto checked = CheckHcLo(hc_lo); !checked) return checked;
  if (!UsesGemvBf16Vector(mm) || mm->type != GGML_TYPE_F32 || hc_lo->src[0] != mm ||
      hc_lo->type != mm->src[0]->type) {
    return Rejected("vector F32 GemvBf16/F16 feeding matching llmp.hc.lo");
  }
  return CheckDense(hc_lo, {mm->src[0], mm->src[1]});
}

QsaStreamingParams QsaStreamingParamsOf(const ggml_tensor* node) {
  QsaStreamingParams p;
  static_assert(sizeof(p) == 32 && kEpsOffset + sizeof(p) <= GGML_MAX_OP_PARAMS);
  std::memcpy(&p, reinterpret_cast<const char*>(node->op_params) + kEpsOffset, sizeof(p));
  return p;
}

bool QsaStreaming(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CUSTOM) return false;
  LlmpCustomParams p{};
  std::memcpy(&p, node->op_params, sizeof(p));
  return p.fun == &LlmpCustomTag &&
         (p.userdata == kTagQsaPrepStreaming.data() || p.userdata == kTagQsaPoolStreaming.data() ||
          p.userdata == kTagQsaPoolStreamingFull.data());
}

bool QsaPoolBlockPositionsWindowed(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CUSTOM) return false;
  if (QsaStreaming(node)) {
    LlmpCustomParams p{};
    std::memcpy(&p, node->op_params, sizeof(p));
    return p.userdata == kTagQsaPoolStreaming.data();
  }
  return LlmpOpInt(node, 6) != 0;
}

bool QsaStreamingScalars(const QsaStreamingParams& p, std::uint64_t d) {
  return d > 0 && d <= INT32_MAX && p.dims > 0 && p.dims % 2 == 0 && p.offset % 2 == 0 &&
         p.offset <= d && p.dims <= d - p.offset && p.step > 0 && p.step <= INT32_MAX &&
         std::isfinite(p.eps) && p.eps >= 0.0F && std::isfinite(p.theta_scale) &&
         p.theta_scale > 0.0F && std::isfinite(p.frequency_scale) && p.frequency_scale > 0.0F &&
         std::isfinite(p.attention) && p.attention > 0.0F;
}

ggml_tensor* QsaPrepStreaming(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                              ggml_tensor* positions, std::int64_t d, std::int64_t heads,
                              const QsaStreamingParams& params) {
  auto* node = Custom(context, GGML_TYPE_F32, {d, heads, x->ne[1], 1}, {x, weight, positions},
                      kTagQsaPrepStreaming.data());
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &params, sizeof(params));
  return node;
}

ggml_tensor* QsaPoolStreaming(ggml_context* context, ggml_tensor* raw, ggml_tensor* blocks,
                              ggml_tensor* weight, ggml_tensor* positions,
                              ggml_tensor* block_positions, const QsaStreamingParams& params,
                              bool block_positions_windowed) {
  auto* node = Custom(
      context, GGML_TYPE_I32, {1, 1, 1, 1}, {raw, blocks, weight, positions, block_positions},
      block_positions_windowed ? kTagQsaPoolStreaming.data() : kTagQsaPoolStreamingFull.data());
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &params, sizeof(params));
  return node;
}

std::expected<void, KernelFailure> CheckQsaPrepSchedule(const ggml_tensor* node, bool streaming) {
  if (QsaStreaming(node) != streaming) return Rejected("the selected QSA prep schedule");
  return CheckQsaPrep(node);
}
std::expected<void, KernelFailure> CheckQsaPoolSchedule(const ggml_tensor* node, bool streaming) {
  if (QsaStreaming(node) != streaming) return Rejected("the selected QSA pool schedule");
  return CheckQsaPool(node);
}

ggml_tensor* QsaPrep(ggml_context* context, ggml_tensor* x, ggml_tensor* weight,
                     ggml_tensor* positions, std::int64_t d, std::int64_t heads,
                     std::int64_t stride, float eps, float theta_scale, std::uint32_t sections) {
  ggml_tensor* node = WithInts(Custom(context, GGML_TYPE_F32, {d, heads, x->ne[1], 1},
                                      {x, weight, positions}, kTagQsaPrep.data()),
                               {d, heads, stride, x->ne[1]});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 16, &eps, sizeof(eps));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 20, &theta_scale,
              sizeof(theta_scale));
  static_assert(kEpsOffset + 28 <= GGML_MAX_OP_PARAMS);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 24, &sections,
              sizeof(sections));
  return node;
}

std::optional<std::uint32_t> PackedSections(const std::array<std::uint32_t, 4>& sections) {
  std::uint32_t packed = 0;
  for (std::size_t i = 0; i < sections.size(); ++i) {
    if (sections.at(i) > 255) return std::nullopt;
    packed |= sections.at(i) << (8 * i);
  }
  return packed;
}

ggml_tensor* QsaGateQuantize(ggml_context* context, ggml_tensor* attn, ggml_tensor* q_full,
                             std::int64_t d) {
  const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(attn->ne[0]),
                                 .rows = static_cast<std::uint64_t>(attn->ne[1])};
  return WithInts(
      Custom(context, GGML_TYPE_I8, {static_cast<std::int64_t>(layout.bytes()), 1, 1, 1},
             {attn, q_full}, kTagQsaGateQuantize.data()),
      {d, attn->ne[0] / d, attn->ne[1]});
}

std::expected<void, KernelFailure> CheckQsaPrep(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQsaPrep, 3); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weight = node->src[1];
  const ggml_tensor* positions = node->src[2];
  const bool streaming = QsaStreaming(node);
  const auto p = QsaStreamingParamsOf(node);
  const std::int64_t d = streaming ? node->ne[0] : LlmpOpInt(node, 0);
  const std::int64_t heads = streaming ? node->ne[1] : LlmpOpInt(node, 1);
  const std::int64_t stride = streaming ? p.step : LlmpOpInt(node, 2);
  const std::int64_t t = streaming ? node->ne[2] : LlmpOpInt(node, 3);
  const float eps = LlmpOpFloat(node, 4);
  const float theta_scale = LlmpOpFloat(node, 5);
  if ((streaming ? !QsaStreamingScalars(p, static_cast<std::uint64_t>(d))
                 : d < 64 || d % 32 != 0 || d > 512 || !std::isfinite(eps) || eps < 0.0F ||
                       !std::isfinite(theta_scale)) ||
      heads <= 0 || heads > INT32_MAX || stride < d || stride > INT32_MAX || t <= 0 ||
      t > INT32_MAX / heads) {
    return Rejected("heads of 64 to 512 values (whole warps) at least a head apart");
  }
  if (!IsF32(x) || x->ne[1] != t || x->ne[2] != 1 || x->ne[3] != 1 || !Packed(x) ||
      x->ne[0] < ((heads - 1) * stride) + d || !Aligned(x, sizeof(float)) || !Vector(weight, d) ||
      !Positions(positions, t) || !IsF32(node) || !Shaped(node, d, heads, t) ||
      !Aligned(weight, 4) || !Aligned(positions, 4) || !Aligned(node, 4)) {
    return Rejected(
        "F32 rows [n, t] holding the heads, a weight [d], I32 positions, into [d, "
        "heads, t]");
  }
  if (streaming) {
    for (const auto* tensor : {node, x, weight, positions})
      if (!WithinRoot(tensor) || !SinkhornBacking(tensor))
        return Rejected("QSA prep needs current views contained in every parent");
  }
  return CheckDense(node, {x, weight, positions});
}

std::expected<void, KernelFailure> CheckQsaGateQuantize(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQsaGateQuantize, 2); !checked) {
    return checked;
  }
  const ggml_tensor* attn = node->src[0];
  const ggml_tensor* q_full = node->src[1];
  const std::int64_t d = LlmpOpInt(node, 0);
  const std::int64_t heads = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(d * heads),
                                 .rows = static_cast<std::uint64_t>(t)};
  if (d <= 0 || d % 32 != 0 || heads <= 0 || !Mxfp8Extents(d * heads, t) || !IsF32(attn) ||
      !Shaped(attn, d * heads, t, 1) || !IsF32(q_full) || !Shaped(q_full, 2 * d * heads, t, 1) ||
      !Aligned(attn, 16) || !Aligned(q_full, 16) || node->type != GGML_TYPE_I8 ||
      !Shaped(node, static_cast<std::int64_t>(layout.bytes()), 1, 1) || !Aligned(node, 16)) {
    return Rejected(
        "F32 attention [d · heads, t] and query rows [2 · d · heads, t] into MXFP8 rows");
  }
  return CheckDense(node, {attn, q_full});
}

ggml_tensor* QsaPool(ggml_context* context, ggml_tensor* raw, ggml_tensor* blocks,
                     ggml_tensor* weight, ggml_tensor* positions, ggml_tensor* block_positions,
                     std::int64_t ratio, float eps, float theta_scale, std::uint32_t sections,
                     bool block_positions_windowed) {
  ggml_tensor* node =
      WithInts(Custom(context, GGML_TYPE_I32, {1, 1, 1, 1},
                      {raw, blocks, weight, positions, block_positions}, kTagQsaPool.data()),
               {raw->ne[0], ratio, positions->ne[0]});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 12, &eps, sizeof(eps));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 16, &theta_scale,
              sizeof(theta_scale));
  const std::int32_t windowed = block_positions_windowed ? 1 : 0;
  static_assert(kEpsOffset + 28 <= GGML_MAX_OP_PARAMS);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 20, &sections,
              sizeof(sections));
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 24, &windowed,
              sizeof(windowed));
  return node;
}

ggml_tensor* QsaTopK(ggml_context* context, ggml_tensor* q, ggml_tensor* blocks,
                     ggml_tensor* positions, ggml_tensor* pool, std::int64_t n_blocks,
                     std::int64_t width, std::int64_t ratio) {
  const std::int64_t t = q->ne[2];
  return WithInts(Custom(context, GGML_TYPE_I32, {QsaTopKRow(width), t, 1, 1},
                         {q, blocks, positions, pool}, kTagQsaTopK.data()),
                  {n_blocks, width, ratio, t});
}

ggml_tensor* QsaAttn(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                     ggml_tensor* cells, float scale) {
  const std::int64_t d = q->ne[0];
  const std::int64_t heads = q->ne[1];
  const std::int64_t t = q->ne[2];
  ggml_tensor* node = WithInts(
      Custom(context, GGML_TYPE_F32, {d * heads, t, 1, 1}, {q, k, v, cells}, kTagQsaAttn.data()),
      {heads, d > 0 ? k->ne[0] / d : 0, t, cells->ne[0]});
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 16, &scale, sizeof(scale));
  return node;
}

namespace {

// The prep's and block-positions' four-section rotary positions: I32 [4 · n], packed.
bool Positions(const ggml_tensor* positions, std::int64_t t) {
  return positions->type == GGML_TYPE_I32 && Shaped(positions, 4 * t, 1, 1) && Packed(positions) &&
         Aligned(positions, 4);
}

// The selection's and pool's logical cache positions: I32 [t], packed.
bool LogicalPositions(const ggml_tensor* positions, std::int64_t t) {
  return positions->type == GGML_TYPE_I32 && Shaped(positions, t, 1, 1) && Packed(positions) &&
         Aligned(positions, 4);
}

// A BF16 table of `d`-value rows, packed.
bool Bf16Rows(const ggml_tensor* t, std::int64_t d) {
  return t->type == GGML_TYPE_BF16 && t->ne[0] == d && t->ne[2] == 1 && t->ne[3] == 1 &&
         Packed(t) && Aligned(t, 16);
}

}  // namespace

std::expected<void, KernelFailure> CheckQsaPool(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQsaPool, 5); !checked) {
    return checked;
  }
  const ggml_tensor* raw = node->src[0];
  const ggml_tensor* blocks = node->src[1];
  const ggml_tensor* weight = node->src[2];
  const ggml_tensor* positions = node->src[3];
  const ggml_tensor* block_positions = node->src[4];
  const bool streaming = QsaStreaming(node);
  const auto p = QsaStreamingParamsOf(node);
  const std::int64_t d = streaming ? raw->ne[0] : LlmpOpInt(node, 0);
  const std::int64_t ratio = streaming ? p.step : LlmpOpInt(node, 1);
  const std::int64_t t = streaming ? positions->ne[0] : LlmpOpInt(node, 2);
  const float eps = LlmpOpFloat(node, 3);
  const float theta_scale = LlmpOpFloat(node, 4);
  if ((streaming ? !QsaStreamingScalars(p, static_cast<std::uint64_t>(d))
                 : d < 64 || d % 32 != 0 || d > 512 || ratio < 1 || ratio > 32 ||
                       !std::isfinite(eps) || eps < 0.0F || !std::isfinite(theta_scale)) ||
      t < 1 || t > INT32_MAX) {
    return Rejected("keys of 64 to 512 values (whole warps), blocks of 1 to 32 cells");
  }
  const std::int64_t step_blocks = (t + ratio - 1) / ratio;
  const std::int64_t block_pos_count = block_positions->ne[0] / 4;
  if (!IsF32(raw) || raw->ne[0] != d || raw->ne[2] != 1 || raw->ne[3] != 1 || !Packed(raw) ||
      !Aligned(raw, 4) ||
      (streaming ? blocks->type != GGML_TYPE_BF16 || blocks->ne[0] != d || blocks->ne[2] != 1 ||
                       blocks->ne[3] != 1 || !Packed(blocks) || !Aligned(blocks, 2)
                 : !Bf16Rows(blocks, d)) ||
      blocks->ne[1] < raw->ne[1] / ratio || !Vector(weight, d) || (streaming && !Packed(weight)) ||
      !Aligned(weight, 4) || !LogicalPositions(positions, t) || block_pos_count < step_blocks ||
      std::cmp_greater(block_pos_count, kInt32Max) ||
      !Positions(block_positions, block_pos_count) || node->type != GGML_TYPE_I32 ||
      !Shaped(node, 1, 1, 1)) {
    return Rejected(
        "F32 raw keys [d, cells], BF16 block keys [d, cells / ratio], an F32 weight [d], "
        "I32 logical positions [t] and I32 block positions [4 · step_blocks], into an I32 marker");
  }
  if (std::cmp_greater(raw->ne[1], kInt32Max) || std::cmp_greater(blocks->ne[1], kInt32Max)) {
    return Rejected("caches within the kernel's 32-bit cells");
  }
  if (streaming) {
    for (const auto* tensor : {node, raw, blocks, weight, positions, block_positions})
      if (!WithinRoot(tensor) || !SinkhornBacking(tensor))
        return Rejected("QSA pool needs current views contained in every parent");
  }
  if (AnyEmpty({node, raw, blocks, weight, positions, block_positions}) ||
      !AllSane({node, raw, blocks, weight, positions, block_positions}) ||
      !AllCurrent({node, raw, blocks, weight, positions, block_positions})) {
    return Rejected("llmp.qsa.pool on an empty, unmeasurable or stale tensor");
  }
  // The block keys are written in place: nothing the kernel reads shares
  // their bytes, and the marker is apart from everything.
  for (const ggml_tensor* tensor : {raw, weight, positions, block_positions}) {
    if (!Disjoint(blocks, tensor, false) || !Disjoint(node, tensor, false)) {
      return Rejected("llmp.qsa.pool's block keys or marker overlap an operand");
    }
  }
  if (!Disjoint(node, blocks, false)) {
    return Rejected("llmp.qsa.pool's marker overlaps the block keys");
  }
  return {};
}

std::expected<void, KernelFailure> CheckQsaOwnersPoolStore(
    std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() < 4 || (nodes.size() & 1U) != 0U) {
    return Rejected("llmp.qsa.owners_pool_store needs 2..16 store/pool pairs");
  }
  const std::size_t n = nodes.size() / 2;
  if (n < 2 || n > kQsaOwnersPoolStoreMax) {
    return Rejected("llmp.qsa.owners_pool_store supports 2..16 owners");
  }
  const auto stores = nodes.first(n);
  const auto pools = nodes.subspan(n, n);
  if (auto checked = CheckSetRowsGroup(stores); !checked) return checked;
  if (auto checked = CheckQsaPoolSchedule(pools[0], false); !checked) return checked;
  const int d = LlmpOpInt(pools[0], 0);
  const int ratio = LlmpOpInt(pools[0], 1);
  const float eps = LlmpOpFloat(pools[0], 3);
  const float theta_scale = LlmpOpFloat(pools[0], 4);
  const int sections = LlmpOpInt(pools[0], 5);
  const ggml_tensor* weight0 = pools[0]->src[2];
  for (std::size_t i = 0; i < n; ++i) {
    const ggml_tensor* st = stores[i];
    const ggml_tensor* pl = pools[i];
    if (i > 0) {
      if (auto checked = CheckQsaPoolSchedule(pl, false); !checked) return checked;
    }
    const int t = LlmpOpInt(pl, 2);
    if (LlmpOpInt(pl, 0) != d || LlmpOpInt(pl, 1) != ratio || t < 1 || t > ratio ||
        LlmpOpFloat(pl, 3) != eps || LlmpOpFloat(pl, 4) != theta_scale ||
        LlmpOpInt(pl, 5) != sections || pl->src[2]->data != weight0->data) {
      return Rejected(
          "llmp.qsa.owners_pool_store requires matching QsaPool parameters (1 <= t <= ratio) and "
          "weight");
    }
    const ggml_tensor* values = st->src[0];
    const ggml_tensor* ids = st->src[1];
    const std::size_t id_bytes =
        ids->type == GGML_TYPE_I32 ? sizeof(std::int32_t) : sizeof(std::int64_t);
    if (st->type != GGML_TYPE_F32 || values->type != GGML_TYPE_F32 || values->ne[0] != d ||
        values->ne[1] != t || values->ne[2] != 1 || values->ne[3] != 1 ||
        values->nb[0] != sizeof(float) || (values->nb[1] % sizeof(float)) != 0 || ids->ne[0] != t ||
        ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        (ids->type != GGML_TYPE_I64 && ids->type != GGML_TYPE_I32) || ids->nb[0] != id_bytes) {
      return Rejected("llmp.qsa.owners_pool_store requires matching F32 raw-key stores");
    }
    const ggml_tensor* raw = pl->src[0];
    if (raw->data != st->data || raw->nb[1] != st->nb[1]) {
      return Rejected("llmp.qsa.owners_pool_store requires each pool to read its paired store");
    }
  }
  for (std::size_t a = 0; a < n; ++a) {
    const ggml_tensor* out_raw_a = stores[a];
    const ggml_tensor* out_blk_a = pools[a]->src[1];
    // pools[a] itself is an unwritten 4-byte dummy ordering token placed at a
    // shared sentinel offset past `positions` via Inside(t, held, ...), so all
    // owners' pools[a]->data alias by design and are never written.
    for (std::size_t b = a + 1; b < n; ++b) {
      if (!Disjoint(out_blk_a, pools[b]->src[1], false) || !Disjoint(out_blk_a, stores[b], false) ||
          !Disjoint(out_raw_a, pools[b]->src[1], false) || !Disjoint(out_raw_a, stores[b], false)) {
        return Rejected("llmp.qsa.owners_pool_store outputs overlap across owners");
      }
    }
    for (std::size_t b = 0; b < n; ++b) {
      for (const ggml_tensor* in_t : {stores[b]->src[0], stores[b]->src[1], pools[b]->src[2],
                                      pools[b]->src[3], pools[b]->src[4]}) {
        if (!Disjoint(out_raw_a, in_t, false) || !Disjoint(out_blk_a, in_t, false)) {
          return Rejected("llmp.qsa.owners_pool_store output overlaps an input");
        }
      }
    }
  }
  return {};
}

std::uint64_t PlanQsaTopK(const ggml_tensor* node) {
  const QsaTopKLayout layout{.t = LlmpOpInt(node, 3),
                             .n_blocks = LlmpOpInt(node, 0),
                             .width = LlmpOpInt(node, 1),
                             .ratio = LlmpOpInt(node, 2),
                             .d = node->src[0]->ne[0],
                             .heads = node->src[0]->ne[1]};
  return layout.valid() ? layout.bytes() : 0;
}

std::expected<void, KernelFailure> CheckQsaTopK(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQsaTopK, 4); !checked) {
    return checked;
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* blocks = node->src[1];
  const ggml_tensor* positions = node->src[2];
  const ggml_tensor* pool = node->src[3];
  const std::int64_t n_blocks = LlmpOpInt(node, 0);
  const std::int64_t width = LlmpOpInt(node, 1);
  const std::int64_t ratio = LlmpOpInt(node, 2);
  const std::int64_t t = LlmpOpInt(node, 3);
  const QsaTopKLayout layout{.t = t,
                             .n_blocks = n_blocks,
                             .width = width,
                             .ratio = ratio,
                             .d = q->ne[0],
                             .heads = q->ne[1]};
  if (!layout.valid()) {
    return Rejected(
        "at most 8 tiles of 8,192 blocks, a width within the blocks' cells, at most 65,535 "
        "tokens");
  }
  for (const auto* tensor : {node, q, blocks, positions}) {
    if (!WithinRoot(tensor)) return Rejected("QSA selection requires current contained views");
  }
  const bool native_pool =
      LlmpOpOf(pool) == LlmpOp::kQsaPool && pool->src[1] == blocks && pool->src[3] == positions;
  // SET_ROWS is a view of the actual destination. The ordinary store was
  // scheduled and its typed indices authenticated by Lower; its result is an
  // ordering dependency, not data read by the TopK kernel.
  const bool indexed_store =
      pool != nullptr && pool->op == GGML_OP_SET_ROWS && pool->src[2] == blocks &&
      pool->view_src == blocks && pool->view_offs == 0 && pool->data == blocks->data &&
      pool->type == blocks->type &&
      std::equal(std::begin(pool->ne), std::end(pool->ne), std::begin(blocks->ne)) &&
      std::equal(std::begin(pool->nb), std::end(pool->nb), std::begin(blocks->nb)) &&
      CheckSetRowsExt(pool).has_value() && pool->src[0]->ne[1] == n_blocks &&
      pool->src[0]->type == GGML_TYPE_BF16 && pool->src[1]->type == GGML_TYPE_I64;
  if (!IsF32(q) || !Shaped(q, layout.d, layout.heads, t) || !Packed(q) || !Aligned(q, 16) ||
      !Bf16Rows(blocks, layout.d) || blocks->ne[1] < n_blocks || !LogicalPositions(positions, t) ||
      (!native_pool && !indexed_store) || node->type != GGML_TYPE_I32 ||
      !Shaped(node, QsaTopKRow(width), t, 1) || !Packed(node) || !Aligned(node, 16)) {
    return Rejected(
        "F32 queries [d, heads, t], BF16 block keys with their actual pool/store update and "
        "typed positions, into I32 cells [row, t]");
  }
  if (AnyEmpty({node, q, blocks, positions}) || !AllSane({node, q, blocks, positions}) ||
      !AllCurrent({node, q, blocks, positions})) {
    return Rejected("llmp.qsa.topk on an empty, unmeasurable or stale tensor");
  }
  for (const ggml_tensor* tensor : {q, blocks, positions, pool}) {
    if (!Disjoint(node, tensor, false)) {
      return Rejected("llmp.qsa.topk's cells overlap an operand");
    }
  }
  return {};
}

std::uint64_t PlanQsaAttn(const ggml_tensor* node) {
  const std::int64_t d = (node != nullptr && node->src[0] != nullptr) ? node->src[0]->ne[0] : 0;
  const std::int64_t heads = LlmpOpInt(node, 0);
  const std::int64_t kv_heads = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  const std::int64_t row = LlmpOpInt(node, 3);
  if (d < 1 || kv_heads < 1 || heads < 1 || heads % kv_heads != 0 || t < 1 || row < 16) {
    return 0;
  }
  const std::int64_t shares = QsaAttnShares(t, kv_heads, row);
  if (shares <= 1) {
    return 0;
  }
  std::uint64_t prod = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(kv_heads),
                             &prod) ||
      __builtin_mul_overflow(prod, static_cast<std::uint64_t>(shares), &prod) ||
      __builtin_mul_overflow(prod, QsaAttnPartial(heads / kv_heads, d), &prod) ||
      prod > std::numeric_limits<std::uint64_t>::max() - 255) {
    return 0;
  }
  return QsaTopKLayout::Align(prod);
}

std::expected<void, KernelFailure> CheckQsaAttn(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQsaAttn, 4); !checked) {
    return checked;
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* cells = node->src[3];
  const std::int64_t heads = LlmpOpInt(node, 0);
  const std::int64_t kv_heads = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  const std::int64_t row = LlmpOpInt(node, 3);
  const float scale = LlmpOpFloat(node, 4);
  const std::int64_t d = q->ne[0];
  if (d < 1 || std::cmp_greater(d, kInt32Max) || heads < 1 || kv_heads < 1 ||
      heads % kv_heads != 0 || t < 1 || row < 16 || row % 16 != 0 || !std::isfinite(scale)) {
    return Rejected("invalid QSA attention dimensions or non-finite scale");
  }
  if (k->type == GGML_TYPE_Q8_0 && d % 32 != 0) {
    return Rejected("Q8_0 KV cache head width must be a multiple of 32");
  }
  const std::int64_t shares = QsaAttnShares(t, kv_heads, row);
  std::int64_t check_prod = 0;
  if (__builtin_mul_overflow(d, heads, &check_prod) || std::cmp_greater(check_prod, kInt32Max) ||
      __builtin_mul_overflow(d, kv_heads, &check_prod) || std::cmp_greater(check_prod, kInt32Max) ||
      __builtin_mul_overflow(t, heads, &check_prod) || std::cmp_greater(check_prod, kInt32Max) ||
      __builtin_mul_overflow(t, kv_heads, &check_prod) ||
      __builtin_mul_overflow(check_prod, shares, &check_prod) ||
      std::cmp_greater(check_prod, kInt32Max) || __builtin_mul_overflow(t, heads, &check_prod) ||
      __builtin_mul_overflow(check_prod, shares, &check_prod) ||
      std::cmp_greater(check_prod, kInt32Max)) {
    return Rejected("QSA attention dimensions exceed grid or 32-bit limits");
  }
  if (shares > 1 && PlanQsaAttn(node) == 0) {
    return Rejected("QSA attention partial scratch overflow");
  }
  const bool legacy_mma = d == kQsaAttnHead && heads / kv_heads <= 16;
  if (!IsF32(q) || !Shaped(q, d, heads, t) || !Packed(q) || !Aligned(q, legacy_mma ? 16 : 4)) {
    return Rejected("F32 queries [d, heads, t], packed and aligned");
  }
  const bool q8 = k->type == GGML_TYPE_Q8_0;
  const bool fp8 = k->type == GGML_TYPE_I8;
  const std::size_t unit = ggml_type_size(k->type);
  const std::size_t row_bytes = ggml_row_size(k->type, d * kv_heads);
  const std::size_t align = fp8 ? (legacy_mma ? 8 : 1) : (!q8 && legacy_mma ? 16 : 2);
  for (const ggml_tensor* cache : {k, v}) {
    if (cache->type != k->type ||
        (cache->type != GGML_TYPE_F16 && cache->type != GGML_TYPE_Q8_0 &&
         cache->type != GGML_TYPE_I8) ||
        cache->ne[0] != d * kv_heads || cache->ne[1] < 1 || cache->ne[2] != 1 ||
        cache->ne[3] != 1 || cache->nb[0] != unit || cache->nb[1] < row_bytes ||
        cache->nb[1] % align != 0 || !Aligned(cache, align) ||
        std::cmp_greater(cache->ne[1], kInt32Max)) {
      return Rejected("F16, Q8_0 or E4M3 (I8) caches [d · kv heads, cells], rows aligned");
    }
  }
  if (k->nb[1] != v->nb[1]) {
    return Rejected("key and value caches with equal row strides");
  }
  if (k->ne[1] != v->ne[1] || cells->type != GGML_TYPE_I32 || !Shaped(cells, row, t, 1) ||
      !Packed(cells) || !Aligned(cells, 16) || !IsF32(node) || !Shaped(node, d * heads, t, 1) ||
      !Packed(node) || !Aligned(node, legacy_mma ? 8 : 4)) {
    return Rejected("I32 cells [row, t] into an F32 output [d · heads, t]");
  }
  if (AnyEmpty({node, q, k, v, cells}) || !AllSane({node, q, k, v, cells}) ||
      !AllCurrent({node, q, k, v, cells})) {
    return Rejected("llmp.qsa.attn on an empty, unmeasurable or stale tensor");
  }
  if (!Disjoint(node, k, false) || !Disjoint(node, v, false)) {
    return Rejected("llmp.qsa.attn's output overlaps a cache");
  }
  return CheckDense(node, {q, cells});
}

ggml_tensor* MoeRouter(ggml_context* context, ggml_tensor* logits, ggml_tensor* x,
                       ggml_tensor* gate_row, std::int64_t used) {
  const MoeRouterLayout layout{.used = used, .t = logits->ne[1]};
  return WithInts(Custom(context, GGML_TYPE_I32, {layout.ints(), 1, 1, 1}, {logits, x, gate_row},
                         kTagMoeRouter.data()),
                  {logits->ne[0], used, logits->ne[1], x->ne[0]});
}

std::expected<void, KernelFailure> CheckMoeRouter(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMoeRouter, 3); !checked) {
    return checked;
  }
  const std::int64_t experts = LlmpOpInt(node, 0);
  const std::int64_t used = LlmpOpInt(node, 1);
  const std::int64_t t = LlmpOpInt(node, 2);
  const std::int64_t width = LlmpOpInt(node, 3);
  const MoeRouterLayout layout{.used = used, .t = t};
  const ggml_tensor* logits = node->src[0];
  const ggml_tensor* x = node->src[1];
  const ggml_tensor* gate_row = node->src[2];
  if (experts <= 0 || experts % 32 != 0 || experts > 1024 || used <= 0 || used > 32 ||
      used > experts || t <= 0 || width <= 0 || width % 4 != 0 ||
      std::cmp_greater(layout.ints(), kInt32Max)) {
    return Rejected("32 to 1,024 experts (whole warps), at most 32 used, whole float4 rows");
  }
  // The gate row's four values a load: 8 bytes in BF16, 16 in F32.
  const bool bf16_gate = gate_row->type == GGML_TYPE_BF16;
  if (!IsF32(logits) || !Shaped(logits, experts, t, 1) || !IsF32(x) || !Shaped(x, width, t, 1) ||
      (!bf16_gate && !IsF32(gate_row)) || ggml_nelements(gate_row) != width || !Aligned(x, 16) ||
      !Aligned(gate_row, bf16_gate ? 8 : 16) || !Aligned(logits, sizeof(float)) ||
      node->type != GGML_TYPE_I32 || !Shaped(node, layout.ints(), 1, 1) || !Aligned(node, 16)) {
    return Rejected(
        "F32 logits [experts, t] and x [width, t], a BF16 or F32 gate row [width], into the "
        "routing's I32 blob");
  }
  return CheckDense(node, {logits, x, gate_row});
}

// ------------------------------------------------ DeepSeek V4's fast plan

namespace {

constexpr std::int64_t kQ8Block = 32;        // QK8_1
constexpr std::int64_t kQ8BlockBytes = 36;   // sizeof(block_q8_1)
constexpr std::int64_t kQ8RowPadding = 512;  // MATRIX_ROW_PADDING

std::int64_t Q8Padded(std::int64_t k) {
  return (k + kQ8RowPadding - 1) / kQ8RowPadding * kQ8RowPadding;
}

ggml_tensor* WithFloat(ggml_tensor* node, int index, float value) {
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset +
                  (static_cast<std::size_t>(index) * sizeof(value)),
              &value, sizeof(value));
  return node;
}

ggml_tensor* WithInt(ggml_tensor* node, int index, std::int32_t value) {
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset +
                  (static_cast<std::size_t>(index) * sizeof(value)),
              &value, sizeof(value));
  return node;
}

// A quantized weight tensor llmp.vecq reads: rows packed, experts (or
// groups) at a stride of whole blocks.
bool VecQWeights(const ggml_tensor* w) {
  if (w == nullptr || !VecQType(w->type) || !Bound(w) || AnyEmpty({w}) || !AllSane({w}) ||
      !AllCurrent({w}) || w->ne[3] != 1) {
    return false;
  }
  const auto type_size = static_cast<std::uint64_t>(ggml_type_size(w->type));
  const std::int64_t block = ggml_blck_size(w->type);
  return w->ne[0] % block == 0 && w->nb[0] == type_size &&
         w->nb[1] == ggml_row_size(w->type, w->ne[0]) && w->nb[2] % type_size == 0 &&
         w->nb[2] >= w->nb[1] * static_cast<std::uint64_t>(w->ne[1]) &&
         std::cmp_less_equal(w->nb[2] / type_size, kInt32Max) &&
         std::cmp_less_equal(w->ne[1] * (w->ne[0] / block), kInt32Max) &&
         // The kernel's block offsets (expert · stride + row · row stride)
         // are 32-bit.
         std::cmp_less_equal(static_cast<std::uint64_t>(w->ne[2]) * (w->nb[2] / type_size),
                             kInt32Max) &&
         Aligned(w, 4);
}

}  // namespace

bool VecQType(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_MXFP4:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ3_XXS:
    // Qwen3.8's GGUF quantizations' (the kernel's generic per-token path).
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_IQ4_XS:
      return true;
    default:
      return false;
  }
}

std::int64_t Q8Bytes(std::int64_t k, std::int64_t rows) {
  return Q8Padded(k) / kQ8Block * kQ8BlockBytes * rows;
}

ggml_tensor* QuantizeQ8(ggml_context* context, ggml_tensor* x) {
  const std::int64_t rows = x->ne[1] * x->ne[2];
  return WithInts(
      Custom(context, GGML_TYPE_I8, {Q8Bytes(x->ne[0], rows), 1, 1, 1}, {x}, kTagQuantizeQ8.data()),
      {x->ne[0], rows});
}

ggml_tensor* MmvqPrepared(ggml_context* context, ggml_tensor* weights, ggml_tensor* q8,
                          ggml_tensor* input) {
  return Custom(context, GGML_TYPE_F32, {weights->ne[1], input->ne[1], 1, 1}, {weights, q8, input},
                kTagMmvqPrepared.data());
}

ggml_tensor* MmvqMoe(ggml_context* context, ggml_tensor* weights, ggml_tensor* x, ggml_tensor* ids,
                     ggml_tensor* gate, ggml_tensor* w_bias, ggml_tensor* g_bias, int glu_op,
                     float glu_limit) {
  const std::int64_t n = weights->ne[1];
  const std::int64_t used = ids->ne[0];
  const std::int64_t tokens = ids->ne[1];
  const std::int64_t flags =
      (gate != nullptr ? 1 : 0) | (w_bias != nullptr ? 2 : 0) | (g_bias != nullptr ? 4 : 0);
  ggml_tensor* node = CustomPresent(context, GGML_TYPE_F32, {n, used, tokens, 1},
                                    {weights, x, ids, gate, w_bias, g_bias}, kTagMmvqMoe.data());
  WithInts(node, {flags, glu_op});
  return WithFloat(node, 2, glu_limit);
}

ggml_tensor* VecQ(ggml_context* context, ggml_tensor* weights, ggml_tensor* q8, ggml_tensor* ids,
                  std::int64_t tokens, bool per_slot, ggml_tensor* gate, VecQGlu glu, float limit,
                  ggml_tensor* w_bias, ggml_tensor* g_bias) {
  const std::int64_t n = weights->ne[1];
  const std::int64_t groups = weights->ne[2];
  ggml_tensor* node = nullptr;
  const std::int64_t bias_flags = (w_bias != nullptr ? 1 : 0) | (g_bias != nullptr ? 2 : 0);
  if (ids != nullptr) {
    node = CustomPresent(context, GGML_TYPE_F32, {n, ids->ne[0], tokens, 1},
                         {weights, q8, ids, gate, w_bias, g_bias}, kTagVecQ.data());
  } else if (groups > 1) {
    node = Custom(context, GGML_TYPE_F32, {n, groups, tokens, 1}, {weights, q8, gate},
                  kTagVecQ.data());
  } else {
    node = Custom(context, GGML_TYPE_F32, {n, tokens, 1, 1}, {weights, q8, gate}, kTagVecQ.data());
  }
  WithInts(node, {tokens, per_slot ? 1 : 0, static_cast<std::int64_t>(glu), 0, 0, bias_flags});
  return WithFloat(node, 3, limit);
}

namespace {
constexpr int kVecQOneTokenParam = 4;  // after tokens, per_slot, glu and the limit
}  // namespace

void SetVecQOneToken(ggml_tensor* node) {
  const std::int32_t one = 1;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset +
                  (static_cast<std::size_t>(kVecQOneTokenParam) * sizeof(one)),
              &one, sizeof(one));
}

bool VecQOneToken(const ggml_tensor* node) { return LlmpOpInt(node, kVecQOneTokenParam) == 1; }

ggml_tensor* Dsv4Route(ggml_context* context, ggml_tensor* logits, ggml_tensor* bias,
                       ggml_tensor* table, ggml_tensor* tokens, std::int64_t used, bool norm,
                       float clamp, float scale) {
  ggml_tensor* node = table != nullptr
                          ? Custom(context, GGML_TYPE_I32, {2 * used, logits->ne[1], 1, 1},
                                   {logits, table, tokens}, kTagDsv4Route.data())
                          : Custom(context, GGML_TYPE_I32, {2 * used, logits->ne[1], 1, 1},
                                   {logits, bias}, kTagDsv4Route.data());
  WithInts(node, {used, norm ? 1 : 0});
  WithFloat(node, 2, clamp);
  return WithFloat(node, 3, scale);
}

ggml_tensor* RouteSelectedIds(ggml_context* context, ggml_tensor* logits, ggml_tensor* ids,
                              std::int64_t used, bool norm, float clamp, float scale) {
  auto* node = Custom(context, GGML_TYPE_I32, {2 * used, logits->ne[1], 1, 1}, {logits, ids},
                      kTagDsv4Route.data());
  WithInts(node, {used, norm ? 1 : 0, 0, 0, 1});
  WithFloat(node, 2, clamp);
  return WithFloat(node, 3, scale);
}

ggml_tensor* RouteBiasedTopK(ggml_context* context, ggml_tensor* logits, ggml_tensor* bias,
                             std::int64_t used, bool norm, float scale) {
  auto* node = Custom(context, GGML_TYPE_I32, {2 * used, logits->ne[1], 1, 1}, {logits, bias},
                      kTagDsv4Route.data());
  WithInts(node, {used, norm ? 1 : 0, 0, 0, 2});
  WithFloat(node, 2, 0x1p-14F);
  return WithFloat(node, 3, scale);
}

ggml_tensor* RouteSigmoidTopK(ggml_context* context, ggml_tensor* logits, ggml_tensor* bias,
                              std::int64_t used, bool norm, float scale, std::int64_t n_group,
                              std::int64_t topk_group) {
  auto* node = bias != nullptr ? Custom(context, GGML_TYPE_I32, {2 * used, logits->ne[1], 1, 1},
                                        {logits, bias}, kTagDsv4Route.data())
                               : Custom(context, GGML_TYPE_I32, {2 * used, logits->ne[1], 1, 1},
                                        {logits}, kTagDsv4Route.data());
  const std::int64_t mode_packed = 3 | ((n_group & 0xFF) << 8) | ((topk_group & 0xFF) << 16);
  WithInts(node, {used, norm ? 1 : 0, 0, 0, mode_packed});
  WithFloat(node, 2, 0x1p-14F);
  return WithFloat(node, 3, scale);
}

ggml_tensor* VideoRope(ggml_context* context, ggml_tensor* x, ggml_tensor* positions,
                       std::int64_t dims, std::int64_t sec0, std::int64_t sec1, std::int64_t sec2,
                       float base, float scale) {
  auto* node = Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]},
                      {x, positions}, kTagVideoRope.data());
  WithInts(node, {dims, sec0, sec1, sec2});
  WithFloat(node, 4, base);
  return WithFloat(node, 5, scale);
}

ggml_tensor* Dsv4Combine(ggml_context* context, ggml_tensor* down, ggml_tensor* route,
                         ggml_tensor* shared) {
  return Custom(context, GGML_TYPE_F32, {down->ne[0], down->ne[2], 1, 1}, {down, route, shared},
                kTagDsv4Combine.data());
}

ggml_tensor* CombineSelectedWeights(ggml_context* context, ggml_tensor* down, ggml_tensor* weights,
                                    ggml_tensor* shared) {
  return WithInts(Custom(context, GGML_TYPE_F32, {down->ne[0], down->ne[2], 1, 1},
                         {down, weights, shared}, kTagDsv4Combine.data()),
                  {1});
}

ggml_tensor* Dsv4OrderedReduce(ggml_context* context, ggml_tensor* down, ggml_tensor* weights) {
  if (!Dsv4WeightedReduceFits(down, weights)) return nullptr;
  return Custom(context, GGML_TYPE_F32, {down->ne[0], down->ne[2], 1, 1}, {down, weights},
                kTagDsv4WeightedReduce.data());
}

ggml_tensor* Dsv4QHead(ggml_context* context, ggml_tensor* x, ggml_tensor* positions,
                       const Dsv4QHeadParams& params, ggml_type type) {
  // Q-head uses the complete space after GGML's custom header, including
  // the eight bytes left unused by the common 32-byte payload accessor.
  constexpr auto offset = GGML_MAX_OP_PARAMS - sizeof(Dsv4QHeadParams);
  static_assert(sizeof(Dsv4QHeadParams) == 40 && sizeof(LlmpCustomParams) <= offset);
  if (!Dsv4QHeadFits(x, positions, params) ||
      (type != GGML_TYPE_F32 &&
       (type != GGML_TYPE_F16 ||
        !Dsv4QHeadLegacy(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                         static_cast<std::uint64_t>(x->ne[2]), params))))
    return nullptr;
  Dsv4QHeadParams resolved = params;
  if (resolved.offset == UINT32_MAX) {
    resolved.offset = static_cast<std::uint32_t>(x->ne[0]) - resolved.dims;
  }
  ggml_tensor* node = Custom(context, type, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]},
                             {x, positions}, kTagDsv4QHead.data());
  std::memcpy(reinterpret_cast<char*>(node->op_params) + offset, &resolved, sizeof(resolved));
  return node;
}

Dsv4QHeadParams Dsv4QHeadParamsOf(const ggml_tensor* node) {
  constexpr auto offset = GGML_MAX_OP_PARAMS - sizeof(Dsv4QHeadParams);
  static_assert(sizeof(LlmpCustomParams) <= offset);
  Dsv4QHeadParams params{};
  std::memcpy(&params, reinterpret_cast<const char*>(node->op_params) + offset, sizeof(params));
  return params;
}

ggml_tensor* Dsv4F16Copy(ggml_context* context, ggml_tensor* x) {
  return Custom(context, GGML_TYPE_F16, {x->ne[0], x->ne[1], 1, 1}, {x}, kTagDsv4F16Copy.data());
}

ggml_tensor* Dsv4HcNormF16(ggml_context* context, ggml_tensor* flat, float eps, ggml_type type) {
  return WithEps(
      Custom(context, type, {flat->ne[0], flat->ne[1], 1, 1}, {flat}, kTagDsv4HcNormF16.data()),
      eps);
}

ggml_tensor* Dsv4OutA(ggml_context* context, ggml_tensor* weights, ggml_tensor* heads,
                      ggml_tensor* positions, const Dsv4OutAParams& params) {
  constexpr auto offset = GGML_MAX_OP_PARAMS - sizeof(Dsv4OutAParams);
  static_assert(sizeof(Dsv4OutAParams) == 36 && sizeof(LlmpCustomParams) <= offset);
  if (!Dsv4OutAFits(weights, heads, positions, params)) return nullptr;
  Dsv4OutAParams resolved = params;
  if (resolved.offset == UINT32_MAX) {
    resolved.offset = static_cast<std::uint32_t>(heads->ne[0]) - resolved.dims;
  }
  const std::int64_t out_cols = weights->ne[1] * weights->ne[2];
  ggml_tensor* node = Custom(context, GGML_TYPE_F32, {out_cols, Dsv4OutARows(heads->ne[2]), 1, 1},
                             {weights, heads, positions}, kTagDsv4OutA.data());
  std::memcpy(reinterpret_cast<char*>(node->op_params) + offset, &resolved, sizeof(resolved));
  return node;
}

Dsv4OutAParams Dsv4OutAParamsOf(const ggml_tensor* node) {
  constexpr auto offset = GGML_MAX_OP_PARAMS - sizeof(Dsv4OutAParams);
  static_assert(sizeof(LlmpCustomParams) <= offset);
  Dsv4OutAParams params{};
  std::memcpy(&params, reinterpret_cast<const char*>(node->op_params) + offset, sizeof(params));
  return params;
}

bool Dsv4HcMixWeightType(ggml_type type) {
  return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

std::optional<HcFullLayout> HcFullShape(std::uint64_t width, std::uint64_t hc, std::uint64_t rows) {
  // Leave room for both 256-byte alignments before adding physical regions.
  constexpr std::uint64_t max = (INT64_MAX - 511) / sizeof(float);
  if (width == 0 || hc == 0 || hc > UINT32_MAX || rows == 0 || hc > max / (hc + 2) ||
      width > max / hc)
    return std::nullopt;
  const auto mixes = hc * (hc + 2);
  const auto flat = width * hc;
  if (flat > max / rows) return std::nullopt;
  const bool legacy = hc == 4 && width % 256 == 0 && flat <= INT32_MAX && rows <= 65535;
  const std::uint64_t chunks = legacy ? kDsv4HcChunks : 1;
  const std::uint64_t tail = hc == 4 ? kDsv4HcTail : mixes;
  if (width > max - tail || width + tail > max / rows || mixes + 1 > max / chunks ||
      (mixes + 1) * chunks > max / rows)
    return std::nullopt;
  const auto output = (width + tail) * rows;
  const auto partial = (mixes + 1) * chunks * rows;
  if (output > max - partial) return std::nullopt;
  const auto round = [](std::uint64_t bytes) { return (bytes + 255) / 256 * 256; };
  return HcFullLayout{.width = width,
                      .streams = hc,
                      .rows = rows,
                      .mixes = mixes,
                      .chunks = chunks,
                      .tail = tail,
                      .output_bytes = output * 4,
                      .partial_bytes = partial * 4,
                      .root_bytes = round(output * 4) + round(partial * 4),
                      .legacy_mix = legacy};
}
bool HcFullLegacyPre(const HcFullLayout& l, std::uint32_t iterations) {
  return l.legacy_mix && l.width <= 8192 && iterations >= 1 && iterations <= 100;
}

ggml_tensor* Dsv4HcMix(ggml_context* context, ggml_tensor* x, ggml_tensor* fn) {
  if (!x || !fn) return nullptr;
  const auto l =
      HcFullShape(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                  static_cast<std::uint64_t>(x->ne[2]));
  if (!l || !Dsv4HcMixWeightType(fn->type) ||
      l->width * l->streams > (INT64_MAX / ggml_type_size(fn->type)) / l->mixes ||
      !Shaped(x, x->ne[0], x->ne[1], x->ne[2]) ||
      !Shaped(fn, static_cast<std::int64_t>(l->width * l->streams),
              static_cast<std::int64_t>(l->mixes), 1))
    return nullptr;
  return Custom(
      context, GGML_TYPE_F32,
      {static_cast<std::int64_t>(l->mixes + 1), static_cast<std::int64_t>(l->chunks), x->ne[2], 1},
      {x, fn}, kTagDsv4HcMix.data());
}

ggml_tensor* Dsv4HcPre(ggml_context* context, ggml_tensor* partials, ggml_tensor* x,
                       ggml_tensor* scale, ggml_tensor* base, ggml_tensor* norm, float rms_eps,
                       float hc_eps, std::uint32_t iterations) {
  if (!partials || !x || !scale || !base || !norm || iterations == 0 || !std::isfinite(rms_eps) ||
      rms_eps < 0 || !std::isfinite(hc_eps) || hc_eps < 0)
    return nullptr;
  const auto l =
      HcFullShape(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                  static_cast<std::uint64_t>(x->ne[2]));
  if (!l) return nullptr;
  ggml_tensor* node =
      Custom(context, GGML_TYPE_F32, {static_cast<std::int64_t>(l->output_bytes / 4), 1, 1, 1},
             {partials, x, scale, base, norm}, kTagDsv4HcPre.data());
  WithFloat(node, 0, rms_eps);
  WithFloat(node, 1, hc_eps);
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset + 8, &iterations,
              sizeof(iterations));
  return node;
}

ggml_tensor* Dsv4Compress(ggml_context* context, ggml_tensor* state_kv, ggml_tensor* state_score,
                          ggml_tensor* kv, ggml_tensor* score, ggml_tensor* read_idxs,
                          std::int64_t ratio, bool overlap) {
  const std::int64_t head = overlap ? state_kv->ne[0] / 2 : state_kv->ne[0];
  const std::int64_t per_block = overlap ? 2 * ratio : ratio;
  return WithInts(Custom(context, GGML_TYPE_F32, {head, 1, read_idxs->ne[0] / per_block, 1},
                         {state_kv, state_score, kv, score, read_idxs}, kTagDsv4Compress.data()),
                  {ratio, overlap ? 1 : 0});
}

std::expected<void, KernelFailure> CheckDsv4Compress(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsv4Compress, 5); !checked) {
    return checked;
  }
  const ggml_tensor* skv = node->src[0];
  const ggml_tensor* ssc = node->src[1];
  const ggml_tensor* kv = node->src[2];
  const ggml_tensor* score = node->src[3];
  const ggml_tensor* read = node->src[4];
  const std::int64_t ratio = LlmpOpInt(node, 0);
  const std::int64_t overlap = LlmpOpInt(node, 1);
  const std::int64_t channels = skv->ne[0];
  const std::int64_t head = overlap != 0 ? channels / 2 : channels;
  const std::int64_t per_block = overlap != 0 ? 2 * ratio : ratio;
  const auto rows = [&](const ggml_tensor* t) {
    return IsF32(t) && t->ne[0] == channels && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0 && Aligned(t, 4) &&
           AllSane({t}) && !AnyEmpty({t}) && AllCurrent({t}) && Disjoint(node, t, false) &&
           std::cmp_less_equal(t->nb[1] / sizeof(float) * static_cast<std::uint64_t>(t->ne[1]),
                               kInt32Max);
  };
  if (ratio < 1 || ratio > 1024 || (overlap != 0 && overlap != 1) || channels % 2 != 0 ||
      head > 65535LL * 64 || !rows(skv) || !rows(ssc) || !rows(kv) || !rows(score) ||
      ssc->ne[1] != skv->ne[1] || score->ne[1] != kv->ne[1] || read->type != GGML_TYPE_I32 ||
      !Packed(read) || !Bound(read) || read->ne[0] % per_block != 0 ||
      !Shaped(read, read->ne[0], 1, 1) || !IsF32(node) || !Packed(node) ||
      !Shaped(node, head, 1, read->ne[0] / per_block) || read->ne[0] / per_block > 65535 ||
      !Disjoint(node, read, false) || !AllCurrent({node})) {
    return Rejected(
        "a compressor's state and rows F32 [channels, rows], its read indices I32, "
        "into F32 [head, 1, blocks]");
  }
  return {};
}

std::expected<void, KernelFailure> CheckQuantizeQ8(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kQuantizeQ8, 1); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const std::int64_t k = LlmpOpInt(node, 0);
  const std::int64_t rows = LlmpOpInt(node, 1);
  if (!IsF32(x) || !IsBytes(node) || x->ne[3] != 1 || k != x->ne[0] ||
      rows != x->ne[1] * x->ne[2] || k % kQ8Block != 0 || !Shaped(node, Q8Bytes(k, rows), 1, 1)) {
    return Rejected("F32 rows of a multiple of 32 values into their Q8_1 blocks");
  }
  const auto bytes = detail::Extent(node);
  if (!Packed(node) || !bytes || std::cmp_not_equal(*bytes, Q8Bytes(k, rows)))
    return Rejected("the Q8_1 producer writes its complete packed padded byte span");
  if (x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0 ||
      !Aligned(x, 4) || !Aligned(node, 4) || x->ne[1] > 65535 || x->ne[2] > 65535 ||
      std::cmp_greater(k, kInt32Max)) {
    return Rejected("rows of packed floats within the quantizer's grid");
  }
  if (AnyEmpty({x}) || !AllSane({x}) || !AllCurrent({x, node}) || !Disjoint(node, x, false)) {
    return Rejected("a current, measurable input disjoint from the output");
  }
  return {};
}

std::expected<ggml_tensor, KernelFailure> MmvqPreparedOriginal(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kMmvqPrepared, 3); !checked)
    return std::unexpected(checked.error());
  const auto* w = node->src[0];
  const auto* q8 = node->src[1];
  const auto* x = node->src[2];
  // Bound the exact producer input before any size multiplication in the
  // shared quantizer's checks. Descriptor refusal must not overflow first.
  if (q8->src[0] != x || x->type != GGML_TYPE_F32 || x->ne[0] < 1 || x->ne[0] > INT32_MAX - 511 ||
      x->ne[0] % 32 != 0 || x->ne[1] < 1 || x->ne[1] > 32 || x->ne[2] != 1 || x->ne[3] != 1)
    return Rejected(
        "ordinary prepared MMVQ requires its bounded exact one-to-32-column producer input");
  for (int i = 3; i < GGML_MAX_SRC; ++i)
    if (node->src[i] != nullptr) return Rejected("ordinary prepared MMVQ has extra sources");
  for (int i = 1; i < GGML_MAX_SRC; ++i)
    if (q8->src[i] != nullptr) return Rejected("shared preparation has extra sources");
  if (auto checked = CheckQuantizeQ8(q8); !checked) return std::unexpected(checked.error());
  for (int i = 0; i < 8; ++i)
    if (LlmpOpInt(node, i) != 0 || (i >= 2 && LlmpOpInt(q8, i) != 0))
      return Rejected("ordinary prepared MMVQ rejects reserved parameters");
  const bool type =
      w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K ||
      w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_1 ||
      w->type == GGML_TYPE_Q5_0 || w->type == GGML_TYPE_Q5_1 || w->type == GGML_TYPE_IQ4_NL;
  if (!type || w->op != GGML_OP_NONE || w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1 ||
      !Packed(w) || w->ne[0] != x->ne[0] || q8->src[0] != x || !Packed(x) || x->ne[1] < 1 ||
      x->ne[1] > 32 || x->ne[2] != 1 || x->ne[3] != 1 || !Disjoint(node, q8, false) ||
      !Disjoint(q8, w, false))
    return Rejected(
        "ordinary prepared MMVQ requires immutable dense weights and exact one-to-32-column "
        "input");
  for (const auto* source : w->src)
    if (source != nullptr) return Rejected("ordinary prepared MMVQ weight has producer sources");
  // Include the original launcher's readable final-row padding in the q8
  // alias proof. CheckMulMatQ separately authenticates its binder marker.
  const auto extent = detail::Extent(w);
  const auto padded = Q8Padded(w->ne[0]);
  const auto tail = static_cast<std::uint64_t>(ggml_row_size(w->type, padded - w->ne[0]));
  const auto wa = reinterpret_cast<std::uintptr_t>(w->data);
  if (!extent || *extent > UINT64_MAX - tail || wa > UINT64_MAX - (*extent + tail))
    return Rejected("ordinary prepared MMVQ weight tail is not measurable");
  for (const auto* writable : {q8, node}) {
    const auto bytes = detail::Extent(writable);
    const auto address = reinterpret_cast<std::uintptr_t>(writable->data);
    if (!bytes || (wa + *extent + tail > address && address + *bytes > wa))
      return Rejected("ordinary prepared MMVQ writable bytes alias readable weight padding");
  }
  auto original = *node;
  original.op = GGML_OP_MUL_MAT;
  std::memset(original.op_params, 0, sizeof(original.op_params));
  std::ranges::fill(original.src, nullptr);
  original.src[0] = node->src[0];
  original.src[1] = node->src[2];
  if (auto checked = CheckMulMatQ(&original); !checked) return std::unexpected(checked.error());
  return original;
}

std::expected<void, KernelFailure> CheckMmvqPrepared(const ggml_tensor* node) {
  auto original = MmvqPreparedOriginal(node);
  if (!original) return std::unexpected(original.error());
  return {};
}

std::expected<MmvqMoeUnpacked, KernelFailure> MmvqMoeOriginal(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kMmvqMoe || !Bound(node)) {
    return Rejected("not a bound llmp.mmvq.moe node");
  }
  const std::int64_t flags = LlmpOpInt(node, 0);
  const std::int64_t glu_op = LlmpOpInt(node, 1);
  const float glu_limit = LlmpOpFloat(node, 2);
  if (flags < 1 || flags > 7) {
    return Rejected("llmp.mmvq.moe requires gate and/or bias fusion");
  }
  const bool has_gate = (flags & 1) != 0;
  const bool has_w_bias = (flags & 2) != 0;
  const bool has_g_bias = (flags & 4) != 0;
  if (has_g_bias && !has_gate) {
    return Rejected("llmp.mmvq.moe gate bias requires gate weights");
  }
  for (int i = 3; i < 8; ++i) {
    if (LlmpOpInt(node, i) != 0) return Rejected("llmp.mmvq.moe rejects reserved parameters");
  }
  const int expected_srcs = 3 + (has_gate ? 1 : 0) + (has_w_bias ? 1 : 0) + (has_g_bias ? 1 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kMmvqMoe, expected_srcs); !checked) {
    return std::unexpected(checked.error());
  }
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const ggml_tensor* ids = node->src[2];
  int next_src = 3;
  const ggml_tensor* gate = has_gate ? node->src[next_src++] : nullptr;
  const ggml_tensor* w_bias = has_w_bias ? node->src[next_src++] : nullptr;
  const ggml_tensor* g_bias = has_g_bias ? node->src[next_src++] : nullptr;
  if (!ggml_is_quantized(w->type) || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
      !IsF32(node) || !Packed(node) || !Aligned(node, 4)) {
    return Rejected("llmp.mmvq.moe requires quantized weights, F32 input/output, I32 ids");
  }
  if (has_gate) {
    if (gate->type != w->type || !ggml_are_same_shape(gate, w) || !ggml_are_same_stride(gate, w) ||
        !Bound(gate) || !AllCurrent({gate}) || !AllSane({gate}) || !Disjoint(node, gate, false)) {
      return Rejected("llmp.mmvq.moe gate weights must match up weights and be disjoint from dst");
    }
    switch (static_cast<ggml_glu_op>(glu_op)) {
      case GGML_GLU_OP_SWIGLU:
      case GGML_GLU_OP_GEGLU:
        if (glu_limit != 0.0f) return Rejected("SwiGLU/GeGLU require zero clamp limit");
        break;
      case GGML_GLU_OP_SWIGLU_CLAMP:
        if (!std::isfinite(glu_limit) || glu_limit <= 0.0f) {
          return Rejected("clamped SwiGLU requires positive finite limit");
        }
        break;
      case GGML_GLU_OP_SWIGLU_OAI:
        // Upstream mul_mat_vec_q(_moe) hardcodes alpha=1.702 and limit=7.0 for SWIGLU_OAI.
        if (glu_limit != 7.0f) {
          return Rejected("upstream MMVQ SWIGLU_OAI requires limit 7.0");
        }
        break;
      default:
        return Rejected("unsupported GLU op in llmp.mmvq.moe");
    }
  } else if (glu_op != -1 || glu_limit != 0.0f) {
    return Rejected("llmp.mmvq.moe without gate requires glu_op=-1 and limit=0");
  }
  const std::int64_t n = w->ne[1];
  const std::int64_t experts = w->ne[2];
  const auto check_bias = [&](const ggml_tensor* bias) -> std::expected<void, KernelFailure> {
    if (bias == nullptr) return {};
    if (!IsF32(bias) || !Bound(bias) || !Shaped(bias, n, experts, 1) || !Packed(bias) ||
        !Aligned(bias, 4) || !AllCurrent({bias}) || !AllSane({bias}) ||
        !Disjoint(node, bias, false)) {
      return Rejected("llmp.mmvq.moe bias must be packed F32 [n, experts] disjoint from dst");
    }
    return {};
  };
  if (auto ok = check_bias(w_bias); !ok) return std::unexpected(ok.error());
  if (auto ok = check_bias(g_bias); !ok) return std::unexpected(ok.error());

  // Build 3D [k, b1, tokens] view of x for CheckMulMatIdQ and ggml_cuda_mul_mat_vec_q.
  MmvqMoeUnpacked out;
  out.x3d = *x;
  if (has_gate) {
    if (x->ne[0] != w->ne[0] || x->ne[1] != ids->ne[1] || x->ne[2] != 1 || x->ne[3] != 1 ||
        !Packed(x)) {
      return Rejected("llmp.mmvq.moe GLU input must be packed F32 [k, tokens]");
    }
    out.x3d.ne[0] = x->ne[0];
    out.x3d.ne[1] = 1;
    out.x3d.ne[2] = x->ne[1];
    out.x3d.ne[3] = 1;
    out.x3d.nb[0] = sizeof(float);
    out.x3d.nb[1] = static_cast<std::size_t>(x->ne[0]) * sizeof(float);
    out.x3d.nb[2] = out.x3d.nb[1];
    out.x3d.nb[3] = out.x3d.nb[2] * static_cast<std::size_t>(x->ne[1]);
  }
  out.original = *node;
  out.original.op = GGML_OP_MUL_MAT_ID;
  std::memset(out.original.op_params, 0, sizeof(out.original.op_params));
  std::ranges::fill(out.original.src, nullptr);
  out.original.src[0] = node->src[0];
  out.original.src[1] = &out.x3d;
  out.original.src[2] = node->src[2];
  if (auto checked = CheckMulMatIdQ(&out.original); !checked) {
    return std::unexpected(checked.error());
  }
  // Clear self-pointer to out.x3d before returning by value; callers rebind &unpacked.x3d.
  out.original.src[1] = nullptr;
  out.gate = gate;
  out.w_bias = w_bias;
  out.g_bias = g_bias;
  out.glu_op = static_cast<int>(glu_op);
  out.glu_limit = glu_limit;
  return out;
}

std::expected<void, KernelFailure> CheckMmvqMoe(const ggml_tensor* node) {
  auto unpacked = MmvqMoeOriginal(node);
  if (!unpacked) return std::unexpected(unpacked.error());
  return {};
}

std::expected<void, KernelFailure> CheckVecQ(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kVecQ || !Bound(node)) {
    return Rejected("not a bound llmp.vecq node");
  }
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* q8 = node->src[1];
  const bool routed = node->src[2] != nullptr && node->src[2]->type == GGML_TYPE_I32;
  const ggml_tensor* ids = routed ? node->src[2] : nullptr;
  const std::int64_t tokens = LlmpOpInt(node, 0);
  const std::int64_t per_slot = LlmpOpInt(node, 1);
  const std::int64_t glu = LlmpOpInt(node, 2);
  const std::int64_t one_token = LlmpOpInt(node, 4);
  const std::int64_t bias_flags = LlmpOpInt(node, 5);
  if (!VecQWeights(w) || q8 == nullptr || LlmpOpOf(q8) != LlmpOp::kQuantizeQ8 || !Bound(q8) ||
      !IsF32(node)) {
    return Rejected("quantized weights llmp.vecq reads, and a llmp.q8_1 input");
  }
  const std::int64_t max_tokens = routed ? kVecQMaxRoutedTokens : kVecQMaxTokens;
  if (tokens < 1 || tokens > max_tokens || (per_slot != 0 && per_slot != 1) || glu < 0 || glu > 4 ||
      (one_token != 0 && one_token != 1) || bias_flags < 0 || bias_flags > 3) {
    return Rejected("1 to 16 (32 routed) tokens, valid GLU and bias flags");
  }
  if (!routed && bias_flags != 0) {
    return Rejected("llmp.vecq biases are supported for routed experts only");
  }
  const ggml_tensor* gate = nullptr;
  const ggml_tensor* w_bias = nullptr;
  const ggml_tensor* g_bias = nullptr;
  if (routed) {
    int next_src = 3;
    if (glu != 0) gate = node->src[next_src++];
    if ((bias_flags & 1) != 0) w_bias = node->src[next_src++];
    if ((bias_flags & 2) != 0) g_bias = node->src[next_src++];
    if (next_src < GGML_MAX_SRC && node->src[next_src] != nullptr) {
      return Rejected("llmp.vecq routed node has extra sources");
    }
  } else {
    gate = node->src[2];
  }
  if ((glu != 0) != (gate != nullptr)) {
    return Rejected("1 to 16 tokens, and gate weights exactly with a GLU");
  }
  if ((bias_flags & 1) != 0 && w_bias == nullptr) {
    return Rejected("llmp.vecq missing w_bias source");
  }
  if ((bias_flags & 2) != 0 && (g_bias == nullptr || gate == nullptr)) {
    return Rejected("llmp.vecq g_bias requires gate weights");
  }
  if (glu == static_cast<std::int64_t>(VecQGlu::kGeGlu) && LlmpOpFloat(node, 3) != 0.0f) {
    return Rejected("GeGLU uses GELU-tanh without a clamp limit");
  }
  if (glu == static_cast<std::int64_t>(VecQGlu::kSwiGluOai) &&
      (!std::isfinite(LlmpOpFloat(node, 3)) || LlmpOpFloat(node, 3) <= 0.0f)) {
    return Rejected("SwiGLU OAI requires a positive finite clamp limit");
  }
  if (gate != nullptr && (!VecQWeights(gate) || gate->type != w->type ||
                          !ggml_are_same_shape(gate, w) || !ggml_are_same_stride(gate, w))) {
    return Rejected("gate weights of the weights' type, shape and strides");
  }
  const std::int64_t k = w->ne[0];
  const std::int64_t n = w->ne[1];
  const auto check_bias = [&](const ggml_tensor* bias) -> std::expected<void, KernelFailure> {
    if (bias == nullptr) return {};
    if (!IsF32(bias) || !Bound(bias) || !Shaped(bias, n, w->ne[2], 1) || !Packed(bias) ||
        !Aligned(bias, 4) || !AllCurrent({bias}) || !AllSane({bias}) ||
        !Disjoint(node, bias, false)) {
      return Rejected("llmp.vecq bias must be packed F32 [n, experts] disjoint from dst");
    }
    return {};
  };
  if (auto ok = check_bias(w_bias); !ok) return ok;
  if (auto ok = check_bias(g_bias); !ok) return ok;
  std::int64_t used = 1;
  if (routed) {
    used = ids->ne[0];
    if (ids->ne[1] != tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(std::int32_t) || ids->nb[1] % sizeof(std::int32_t) != 0 || used < 1 ||
        used * tokens > 256 || !Aligned(ids, 4) || AnyEmpty({ids}) || !AllSane({ids}) ||
        !AllCurrent({ids}) || !Disjoint(node, ids, false) || !Shaped(node, n, used, tokens)) {
      return Rejected("ids I32 [used, tokens] and an output [n, used, tokens]");
    }
  } else if (w->ne[2] == 1) {
    if (per_slot != 0 || !Shaped(node, n, tokens, 1)) {
      return Rejected("dense weights [k, n] into [n, tokens]");
    }
  } else {
    // Grouped: matrix g over each token's input row g. The kernel packs a
    // (token, slot) pair's slot in 8 bits.
    used = w->ne[2];
    if (per_slot != 1 || gate != nullptr || used > 256 || !Shaped(node, n, used, tokens)) {
      return Rejected(
          "grouped weights [k, n, groups] over [k, groups, tokens] into [n, groups, "
          "tokens]");
    }
  }
  const std::int64_t rows = per_slot != 0 ? used * tokens : tokens;
  if (LlmpOpInt(q8, 0) != k || LlmpOpInt(q8, 1) != rows) {
    return Rejected("the Q8_1 input's rows are the product's");
  }
  if (!Packed(node) || !Aligned(node, 4) || !AllCurrent({node, q8}) || !Disjoint(node, w, false) ||
      !Disjoint(node, q8, false) || (gate != nullptr && !Disjoint(node, gate, false)) ||
      std::cmp_greater(n, kInt32Max) || std::cmp_greater(k, kInt32Max) ||
      // The kernel's destination offsets (token, slot, row) are int.
      std::cmp_greater(static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(used) *
                           static_cast<std::uint64_t>(tokens),
                       kInt32Max)) {
    return Rejected("a packed output disjoint from its operands, within the kernel's grid");
  }
  return {};
}

std::expected<void, KernelFailure> CheckVecQGluQ8(const ggml_tensor* vecq, const ggml_tensor* q8) {
  if (auto checked = CheckVecQ(vecq); !checked) return checked;
  if (auto checked = CheckQuantizeQ8(q8); !checked) return checked;
  if (q8->src[0] != vecq) {
    return Rejected("llmp.vecq.glu_q8 requires llmp.q8_1 reading the vecq GLU output");
  }
  if (LlmpOpInt(vecq, 2) == 0) {
    return Rejected("llmp.vecq.glu_q8 requires a vecq GLU node");
  }
  const ggml_tensor* w = vecq->src[0];
  if (w == nullptr || w->ne[1] <= 0 || w->ne[1] % 32 != 0) {
    return Rejected("llmp.vecq.glu_q8 requires output rows a positive multiple of 32");
  }
  // Keep dense GB10 Tensor-Core MMA (VecQMmaKernel) for wide Q4_K/Q5_K GLU at
  // T >= 1 (when passes <= 6, i.e. 6 x 2048-element 128-lane passes: 232.3 GB/s
  // vs 205.2 GB/s for scalar VecQGluQ8Kernel) and Q6_K at T >= 2, and keep
  // high-CTA dense VecQKernel when nrows < 4096 (at 32 rows/CTA, < 128 CTAs
  // under-populates GB10's 48 SMs). A one-token node's rows (SetVecQOneToken)
  // take what one token takes.
  const bool routed = vecq->src[2] != nullptr && vecq->src[2]->type == GGML_TYPE_I32;
  const int tokens = VecQOneToken(vecq) ? 1 : LlmpOpInt(vecq, 0);
  if (!routed && w->ne[2] == 1 && w->ne[1] < 4096) {
    return Rejected("narrow dense GLU keeps high-CTA VecQKernel");
  }
  const bool no_bias = LlmpOpInt(vecq, 5) == 0;
  const std::int64_t k_passes = (((w->ne[0] / 256) * 16) + (128 - 1)) / 128;
  if (!routed && w->ne[2] == 1 && no_bias && w->ne[1] >= 4096 && k_passes <= 6 &&
      (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K)) {
    return Rejected("wide dense Q4_K/Q5_K GLU keeps VecQMmaKernel");
  }
  if (!routed && w->ne[2] == 1 && tokens >= 2 && w->ne[1] >= 4096 && w->type == GGML_TYPE_Q6_K) {
    return Rejected("wide multi-token dense Q6_K GLU keeps VecQMmaKernel");
  }
  for (const ggml_tensor* src : vecq->src) {
    if (src != nullptr && !Disjoint(q8, src, false)) {
      return Rejected("llmp.vecq.glu_q8 Q8_1 output overlaps a vecq input");
    }
  }
  return {};
}

bool VecQGluQ8Pairs(const ggml_tensor* vecq, const ggml_tensor* q8) {
  return CheckVecQGluQ8(vecq, q8).has_value();
}

bool VecQSiblingsEligible(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kVecQ) return false;
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* q8 = node->src[1];
  if (w == nullptr || q8 == nullptr || node->src[2] != nullptr) return false;
  if (LlmpOpInt(node, 1) != 0 || LlmpOpInt(node, 2) != 0 || LlmpOpInt(node, 5) != 0) return false;
  const int tokens = LlmpOpInt(node, 0);
  if (tokens < 1 || tokens > kVecQMaxTokens) return false;
  if (!VecQType(w->type) || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[1] <= 0 || w->ne[1] >= 65536) {
    return false;
  }
  // Keep dense GB10 Tensor-Core MMA (VecQMmaKernel) for wide multi-token
  // K-quants. A one-token node's rows (SetVecQOneToken) join as one token's
  // do, so a row-invariant plan's siblings take the decode step's kernel.
  if (tokens >= 2 && !VecQOneToken(node) &&
      ((w->type == GGML_TYPE_Q4_K && w->ne[1] >= 8192) ||
       (w->type == GGML_TYPE_Q5_K && w->ne[1] >= 4096) ||
       (w->type == GGML_TYPE_Q6_K && w->ne[1] >= 32768))) {
    return false;
  }
  return true;
}

bool CompactSiblingsEligible(const ggml_tensor* n) {
  if (!n || LlmpOpOf(n) != LlmpOp::kGemmBf16 || !n->src[0] || !n->src[1] || GemmBf16Pinned(n) ||
      UsesGemvBf16Vector(n))
    return false;
  const auto* x = n->src[1];
  return x->type == GGML_TYPE_BF16 && n->src[0]->type == GGML_TYPE_BF16 && x->ne[1] >= 9 &&
         x->ne[1] <= 64 && x->ne[0] % 128 == 0 && n->ne[0] % 32 == 0;
}
std::expected<void, KernelFailure> CheckCompactSiblings(std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() < 2 || nodes.size() > 4) return Rejected("requires two to four BF16 products");
  for (const auto* n : nodes) {
    if (!CompactSiblingsEligible(n) || n->src[1] != nodes.front()->src[1] ||
        n->type != nodes.front()->type)
      return Rejected("incompatible BF16 siblings");
    if (auto r = CheckGemmBf16(n); !r) return r;
  }
  for (std::size_t i = 0; i < nodes.size(); ++i)
    for (std::size_t j = 0; j < nodes.size(); ++j) {
      if (i != j &&
          (!Disjoint(nodes[i], nodes[j], false) || !Disjoint(nodes[i], nodes[j]->src[0], false)))
        return Rejected("BF16 sibling destination overlaps a peer");
    }
  return {};
}

bool VecQSiblingsCompatible(const ggml_tensor* a, const ggml_tensor* b) {
  if (!VecQSiblingsEligible(a) || !VecQSiblingsEligible(b)) return false;
  if (a == b || a->src[1] != b->src[1]) return false;
  if (LlmpOpInt(a, 0) != LlmpOpInt(b, 0)) return false;
  if (a->src[0]->ne[0] != b->src[0]->ne[0]) return false;
  return true;
}

std::expected<void, KernelFailure> CheckVecQSiblings(std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() < 2 || nodes.size() > static_cast<std::size_t>(kVecQSiblingsMax)) {
    return Rejected("llmp.vecq.siblings requires 2 to 3 sibling vecq nodes");
  }
  const ggml_tensor* lead = nodes[0];
  if (!VecQSiblingsEligible(lead)) {
    return Rejected("llmp.vecq.siblings lead node is not an eligible dense vecq");
  }
  if (auto checked = CheckVecQ(lead); !checked) return checked;
  std::int64_t total_blocks = (lead->src[0]->ne[1] + 1) / 2;
  for (std::size_t s = 1; s < nodes.size(); ++s) {
    if (!VecQSiblingsCompatible(lead, nodes[s])) {
      return Rejected("llmp.vecq.siblings sibling is incompatible with lead");
    }
    if (auto checked = CheckVecQ(nodes[s]); !checked) return checked;
    total_blocks += (nodes[s]->src[0]->ne[1] + 1) / 2;
  }
  if (total_blocks <= 0 || std::cmp_greater(total_blocks, kInt32Max)) {
    return Rejected("llmp.vecq.siblings grid exceeds 32-bit block count");
  }
  for (std::size_t a = 0; a < nodes.size(); ++a) {
    for (std::size_t b = a + 1; b < nodes.size(); ++b) {
      if (!Disjoint(nodes[a], nodes[b], false) || !Disjoint(nodes[a], nodes[b]->src[0], false) ||
          !Disjoint(nodes[b], nodes[a]->src[0], false)) {
        return Rejected("llmp.vecq.siblings outputs overlap each other or sibling weights");
      }
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckDsv4Route(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kDsv4Route || !Bound(node)) {
    return Rejected("not a bound llmp.moe.sigmoid_route node");
  }
  const ggml_tensor* logits = node->src[0];
  const auto experts = logits == nullptr ? 0 : logits->ne[0];
  const bool hashed = node->src[2] != nullptr;
  const std::int64_t used = LlmpOpInt(node, 0);
  const std::int64_t tokens = logits == nullptr ? 0 : logits->ne[1];
  if (!IsF32(logits) || !Bound(logits) || (experts < 1 || experts > 1024) || logits->ne[2] != 1 ||
      logits->ne[3] != 1 || !Packed(logits) || tokens < 1 || tokens > 65535 || used < 1 ||
      used > std::min<std::int64_t>(32, experts) || node->type != GGML_TYPE_I32 ||
      !Shaped(node, 2 * used, tokens, 1) || !Packed(node)) {
    return Rejected("F32 logits [1..1024, tokens] into I32 [2 · used, tokens], at most 32 used");
  }
  const auto mode_raw = LlmpOpInt(node, 4);
  const auto mode = mode_raw & 0xFF;
  const auto n_group = (mode_raw >> 8) & 0xFF;
  const auto topk_group = (mode_raw >> 16) & 0xFF;
  if ((mode != 3 && mode_raw != mode) || (mode != 0 && mode != 1 && mode != 2 && mode != 3))
    return Rejected("an unknown route addressing mode");
  if (mode == 3) {
    const auto* bias = node->src[1];
    if (hashed || !Aligned(logits, 4) || !Aligned(node, 4) ||
        (LlmpOpInt(node, 1) != 0 && LlmpOpInt(node, 1) != 1) || LlmpOpFloat(node, 2) != 0x1p-14F ||
        !std::isfinite(LlmpOpFloat(node, 3)) || LlmpOpFloat(node, 3) <= 0.0F)
      return Rejected("packed sigmoid routing with positive finite scale");
    if (n_group > 1 && (n_group > 32 || experts % n_group != 0 || experts / n_group < 2 ||
                        topk_group < 1 || topk_group > n_group))
      return Rejected("sigmoid route group-limited parameters out of range");
    if (bias != nullptr) {
      const bool bias_ok =
          Vector(bias, experts) || (IsF32(bias) && Shaped(bias, experts, tokens, 1));
      if (!bias_ok || !Bound(bias) || !Packed(bias) || !Aligned(bias, 4) ||
          !Disjoint(node, bias, false) || !AllCurrent({node, bias}) || !AllSane({bias}))
        return Rejected("sigmoid route bias must be packed F32 [experts] or [experts, tokens]");
    }
    for (std::size_t i = 2; i < GGML_MAX_SRC; ++i)
      if (node->src[i] != nullptr) return Rejected("unexpected sigmoid route operand");
  } else if (mode == 2) {
    const auto* bias = node->src[1];
    if (hashed || !Vector(bias, experts) || !Bound(bias) || !Packed(bias) ||
        tokens > kVecQMaxTokens || !Aligned(logits, 4) || !Aligned(bias, 4) || !Aligned(node, 4) ||
        !Disjoint(node, bias, false) || !AllCurrent({node, bias}) || !AllSane({bias}) ||
        (LlmpOpInt(node, 1) != 0 && LlmpOpInt(node, 1) != 1) || LlmpOpFloat(node, 2) != 0x1p-14F ||
        !std::isfinite(LlmpOpFloat(node, 3)) || LlmpOpFloat(node, 3) <= 0.0F)
      return Rejected("packed biased routing, rows 1..16 and positive finite scale");
    for (std::size_t i = 2; i < GGML_MAX_SRC; ++i)
      if (node->src[i] != nullptr) return Rejected("unexpected biased route operand");
  } else if (mode == 1) {
    const auto* ids = node->src[1];
    if (hashed || ids == nullptr || ids->type != GGML_TYPE_I32 || !Bound(ids) ||
        !Aligned(logits, 4) || !Aligned(ids, 4) || !Aligned(node, 4) || !Packed(ids) ||
        !Shaped(ids, used, tokens, 1) || !Disjoint(node, ids, false) || !AllCurrent({node, ids}) ||
        !AllSane({ids}) || (LlmpOpInt(node, 1) != 0 && LlmpOpInt(node, 1) != 1) ||
        !std::isfinite(LlmpOpFloat(node, 2)) || LlmpOpFloat(node, 2) < 0.0F ||
        !std::isfinite(LlmpOpFloat(node, 3)))
      return Rejected("packed selected IDs [used,tokens] and finite route parameters");
    for (std::size_t i = 2; i < GGML_MAX_SRC; ++i)
      if (node->src[i] != nullptr) return Rejected("unexpected selected-ID route operand");
  } else {
    // Mode 0 (the interleaved output): the same parameter bounds as mode 1.
    if ((LlmpOpInt(node, 1) != 0 && LlmpOpInt(node, 1) != 1) ||
        !std::isfinite(LlmpOpFloat(node, 2)) || LlmpOpFloat(node, 2) < 0.0F ||
        !std::isfinite(LlmpOpFloat(node, 3)) || !Aligned(logits, 4) || !Aligned(node, 4))
      return Rejected("a 0/1 normalization, a finite non-negative clamp and a finite scale");
    for (std::size_t i = 3; i < GGML_MAX_SRC; ++i)
      if (node->src[i] != nullptr) return Rejected("unexpected route operand");
    if (hashed) {
      const ggml_tensor* table = node->src[1];
      const ggml_tensor* ids = node->src[2];
      // The kernel clamps each token ID into the table's rows (RouteKernel),
      // which bounds the table's rows by int.
      if (table == nullptr || table->type != GGML_TYPE_I32 || !Bound(table) || !Packed(table) ||
          table->ne[0] != used || table->ne[1] < 1 || table->ne[2] != 1 || table->ne[3] != 1 ||
          ids->type != GGML_TYPE_I32 || !Bound(ids) || !Packed(ids) || !Shaped(ids, tokens, 1, 1) ||
          !Aligned(table, 4) || !Aligned(ids, 4) || !Disjoint(node, table, false) ||
          !Disjoint(node, ids, false) || !AllCurrent({table, ids}) || !AllSane({table, ids}) ||
          std::cmp_greater(
              static_cast<std::uint64_t>(table->ne[0]) * static_cast<std::uint64_t>(table->ne[1]),
              kInt32Max)) {
        return Rejected("a hash table I32 [used, vocab] and the tokens I32 [tokens]");
      }
    } else if (!Vector(node->src[1], experts) || !Bound(node->src[1]) || !Packed(node->src[1]) ||
               !Aligned(node->src[1], 4) || !Disjoint(node, node->src[1], false) ||
               !AllCurrent({node->src[1]}) || !AllSane({node->src[1]})) {
      return Rejected("a bias F32 [256]");
    }
  }
  if (!AllCurrent({node, logits}) || !Disjoint(node, logits, false) || AnyEmpty({logits}) ||
      !AllSane({logits, node})) {
    return Rejected("current operands disjoint from the output");
  }
  return {};
}

std::expected<void, KernelFailure> CheckVideoRope(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kVideoRope || !Bound(node)) {
    return Rejected("not a bound llmp.rope.video_multi node");
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* pos = node->src[1];
  if (x == nullptr || pos == nullptr || !IsF32(x) || !IsF32(node) || pos->type != GGML_TYPE_I32 ||
      !Bound(x) || !Bound(pos) || !Packed(x) || !Packed(pos) || !Packed(node) ||
      !Shaped(node, x->ne[0], x->ne[1], x->ne[2]) || x->ne[3] != 1 || node->ne[3] != 1 ||
      pos->ne[0] != 4 * x->ne[2] || pos->ne[1] != 1 || pos->ne[2] != 1 || pos->ne[3] != 1 ||
      !Aligned(x, 4) || !Aligned(pos, 4) || !Aligned(node, 4) || !Disjoint(node, x, false) ||
      !Disjoint(node, pos, false) || !AllCurrent({node, x, pos}) || !AllSane({node, x, pos})) {
    return Rejected("packed F32 [head_dim, heads, rows] and I32 [4*rows] positions");
  }
  std::uint64_t total_elems = 0;
  if (x->ne[0] <= 0 || x->ne[1] <= 0 || x->ne[2] <= 0 ||
      __builtin_mul_overflow(static_cast<std::uint64_t>(x->ne[0]),
                             static_cast<std::uint64_t>(x->ne[1]), &total_elems) ||
      __builtin_mul_overflow(total_elems, static_cast<std::uint64_t>(x->ne[2]), &total_elems) ||
      total_elems > static_cast<std::uint64_t>(INT32_MAX) - 255U) {
    return Rejected("video_rope element count exceeds 32-bit kernel launch bound");
  }
  const std::int64_t dims = LlmpOpInt(node, 0);
  const std::int64_t sec0 = LlmpOpInt(node, 1);
  const std::int64_t sec1 = LlmpOpInt(node, 2);
  const std::int64_t sec2 = LlmpOpInt(node, 3);
  const float base = LlmpOpFloat(node, 4);
  const float scale = LlmpOpFloat(node, 5);
  if (dims <= 0 || dims % 2 != 0 || dims > x->ne[0] || sec0 < 0 || sec1 < 0 || sec2 < 0 ||
      (sec1 != sec2 && sec1 != sec2 + 1) || (sec0 + sec1 + sec2) * 2 != dims ||
      !std::isfinite(base) || !(base > 0.0F) || !std::isfinite(scale) || !(scale > 0.0F)) {
    return Rejected("video_rope dims, sections, base or scale out of range");
  }
  for (std::size_t i = 2; i < GGML_MAX_SRC; ++i)
    if (node->src[i] != nullptr) return Rejected("unexpected video_rope operand");
  return {};
}

std::expected<void, KernelFailure> CheckDsv4Combine(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsv4Combine, 3); !checked) {
    return checked;
  }
  const ggml_tensor* down = node->src[0];
  const ggml_tensor* route = node->src[1];
  const ggml_tensor* shared = node->src[2];
  const std::int64_t n = down->ne[0];
  const std::int64_t used = down->ne[1];
  const std::int64_t tokens = down->ne[2];
  const auto mode = LlmpOpInt(node, 0);
  if (mode == 1) {
    // Bound products before kernel int/grid arithmetic, then check complete
    // current backing, packed pitches and all output/input disjointness.
    if (!IsF32(down) || !Shaped(down, n, used, tokens) || n <= 0 || n > INT32_MAX - 1024 ||
        used < 1 || used > 32 || tokens < 1 || tokens > 65535 || n % 4 != 0 || !IsF32(route) ||
        !Shaped(route, used, tokens, 1) || !Aligned(route, 4) || !IsF32(shared) ||
        !Shaped(shared, n, tokens, 1) || !IsF32(node) || !Shaped(node, n, tokens, 1) ||
        !Aligned(down, 16) || !Aligned(shared, 16) || !Aligned(node, 16))
      return Rejected(
          "packed F32 down [n, used, tokens], weights and shared; used<=32, rows<=65535");
    return CheckDense(node, {down, route, shared});
  }
  if (mode != 0) return Rejected("a known expert combination weight layout");
  if (!IsF32(down) || LlmpOpOf(route) != LlmpOp::kDsv4Route || LlmpOpInt(route, 4) != 0 ||
      LlmpOpInt(route, 0) != used || !Shaped(route, 2 * used, tokens, 1) || !IsF32(shared) ||
      !Shaped(shared, n, tokens, 1) || !IsF32(node) || !Shaped(node, n, tokens, 1) || n % 4 != 0 ||
      !Aligned(down, 16) || !Aligned(shared, 16) || !Aligned(node, 16) || tokens > 65535) {
    return Rejected("down F32 [n, used, tokens], its routing, shared F32 [n, tokens]");
  }
  return CheckDense(node, {down, route, shared});
}

std::expected<void, KernelFailure> CheckDsv4HcMix(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsv4HcMix, 2); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* fn = node->src[1];
  const auto l =
      HcFullShape(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                  static_cast<std::uint64_t>(x->ne[2]));
  if (!l || !IsF32(x) || !Dsv4HcMixWeightType(fn->type) || !IsF32(node) ||
      l->width * l->streams > (INT64_MAX / ggml_type_size(fn->type)) / l->mixes ||
      !Shaped(x, x->ne[0], x->ne[1], x->ne[2]) ||
      !Shaped(fn, static_cast<std::int64_t>(l->width * l->streams),
              static_cast<std::int64_t>(l->mixes), 1) ||
      !Shaped(node, static_cast<std::int64_t>(l->mixes + 1), static_cast<std::int64_t>(l->chunks),
              static_cast<std::int64_t>(l->rows)) ||
      !Aligned(x, 4) || !Aligned(fn, ggml_type_size(fn->type)) || !Aligned(node, 4))
    return Rejected("checked packed HC streams and F32/F16/BF16 mixing weights");
  for (const auto* t : {node, x, fn})
    if (!SinkhornBacking(t)) return Rejected("current HC backing and contained views");
  return CheckDense(node, {x, fn});
}

std::expected<void, KernelFailure> CheckDsv4HcPre(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsv4HcPre, 5); !checked) return checked;
  const ggml_tensor* partials = node->src[0];
  const ggml_tensor* x = node->src[1];
  const auto l =
      HcFullShape(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                  static_cast<std::uint64_t>(x->ne[2]));
  const auto iterations = static_cast<std::uint32_t>(LlmpOpInt(node, 2));
  if (!l || LlmpOpOf(partials) != LlmpOp::kDsv4HcMix || partials->src[0] != x ||
      !CheckDsv4HcMix(partials) || !IsF32(node) || !Vector(node->src[2], 3) ||
      !Vector(node->src[3], static_cast<std::int64_t>(l->mixes)) ||
      !Vector(node->src[4], x->ne[0]) ||
      !Shaped(node, static_cast<std::int64_t>(l->output_bytes / 4), 1, 1) || iterations == 0 ||
      !std::isfinite(LlmpOpFloat(node, 0)) || LlmpOpFloat(node, 0) < 0 ||
      !std::isfinite(LlmpOpFloat(node, 1)) || LlmpOpFloat(node, 1) < 0)
    return Rejected("a checked HC mix with positive iterations, scales, bases and norm weight");
  for (const auto* t : std::array<const ggml_tensor*, 6>{node, partials, x, node->src[2],
                                                         node->src[3], node->src[4]})
    if (!Aligned(t, 4) || !SinkhornBacking(t))
      return Rejected("aligned current HC backing and contained views");
  return CheckDense(node, {partials, x, node->src[2], node->src[3], node->src[4]});
}

// ---------------------------------------------------------------- Gemma 4 attention masks

ggml_tensor* FlashAttnOwnersNode(ggml_context* context, ggml_tensor* q, ggml_tensor* mask,
                                 const std::array<ggml_tensor*, 4>& k,
                                 const std::array<ggml_tensor*, 4>& v, std::uint32_t logical_cohort,
                                 std::uint32_t owner_count, std::uint32_t owner_offset,
                                 float logit_softcap, bool bounded_roots, ggml_tensor* sinks,
                                 float scale) {
  static_assert(GGML_MAX_SRC == 12);
  // q, mask, k0..k3, v0..v3 and the optional sinks (source 10). The factory
  // takes nine arguments here; the last V and the sinks are installed
  // directly after it, as real dependencies of the node.
  const auto vd = v[0] != nullptr ? v[0]->ne[0] : q->ne[0];
  auto* node =
      Custom(context, GGML_TYPE_F32, {vd, q->ne[2], q->ne[1], owner_count},
             {q, mask, k[0], k[1], k[2], k[3], v[0], v[1], v[2]}, kTagFlashAttnOwners.data());
  node->src[9] = v[3];
  node->src[10] = sinks;
  // The softcap is an F32 operation parameter, including fractional values.
  WithInts(node, {static_cast<std::int32_t>(logical_cohort),
                  owner_count == 4 ? 0 : static_cast<std::int32_t>(owner_count),
                  static_cast<std::int32_t>(owner_offset), 0, bounded_roots ? 1 : 0});
  // The score scale in slot 5, left zero (read as 1) at scale 1 so the
  // qualified recipe's parameter check still sees its unscaled form.
  if (scale != 1.0F) WithFloat(node, 5, scale);
  return WithFloat(node, 3, logit_softcap);
}

ggml_tensor* CausalRingMask(ggml_context* context, ggml_tensor* positions, std::int64_t cells,
                            std::int32_t first_row, std::int32_t rows, std::int32_t capacity,
                            std::int32_t window, std::int32_t context_limit,
                            CausalMaskRows row_layout, ggml_type output_type, MaskPolicy policy) {
  const auto output_rows = row_layout == CausalMaskRows::kExact
                               ? std::int64_t{rows}
                               : (std::int64_t{rows} + 31) / 32 * 32;
  return WithInts(
      Custom(context, output_type, {cells, output_rows, 1, 1}, {positions}, kTagCausalMask.data()),
      {first_row, rows, capacity, window, context_limit, static_cast<std::int32_t>(row_layout),
       static_cast<std::int32_t>(policy), 0});
}

ggml_tensor* CausalMask(ggml_context* context, ggml_tensor* positions, std::int64_t cells,
                        std::int32_t first_row, std::int32_t rows, std::int32_t capacity,
                        std::int32_t window, std::int32_t context_limit) {
  return CausalRingMask(context, positions, cells, first_row, rows, capacity, window, context_limit,
                        CausalMaskRows::kPad32);
}

bool CausalMaskFits(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kCausalMask || node->src[0] == nullptr ||
      std::ranges::any_of(std::span(node->src).subspan(1),
                          [](const auto* parent) { return parent != nullptr; }))
    return false;
  if ((node->type != GGML_TYPE_F16 && node->type != GGML_TYPE_F32) ||
      LlmpOpInt(node, 6) < static_cast<std::int32_t>(MaskPolicy::kCausal) ||
      LlmpOpInt(node, 6) > static_cast<std::int32_t>(MaskPolicy::kFrozen) ||
      LlmpOpInt(node, 7) != 0)
    return false;
  constexpr std::int64_t max = std::numeric_limits<std::int32_t>::max();
  const std::int64_t element_bytes = node->type == GGML_TYPE_F16 ? 2 : 4;
  const auto* positions = node->src[0];
  const std::int64_t first = LlmpOpInt(node, 0);
  const std::int64_t rows = LlmpOpInt(node, 1);
  const std::int64_t capacity = LlmpOpInt(node, 2);
  const std::int64_t window = LlmpOpInt(node, 3);
  const std::int64_t limit = LlmpOpInt(node, 4);
  const std::int64_t layout = LlmpOpInt(node, 5);
  // Refuse public descriptor endpoints before padding, shape products,
  // GGML byte calculations or the kernel's integer narrowing.
  if ((layout != 0 && layout != 1) || first < 0 || rows < 1 || rows > max - 31 || capacity < 1 ||
      capacity % 256 != 0 || limit < 1 || window < 0 || node->ne[0] < 1 ||
      node->ne[0] > max / element_bytes || node->ne[0] % 256 != 0 || node->ne[0] > capacity ||
      node->ne[1] < 1 || node->ne[1] > max / element_bytes || node->ne[2] != 1 ||
      node->ne[3] != 1 || positions->ne[0] < 1 || positions->ne[0] > max / 4 ||
      positions->ne[1] != 1 || positions->ne[2] != 1 || positions->ne[3] != 1 ||
      first > positions->ne[0] || rows > positions->ne[0] - first ||
      node->ne[0] > max / element_bytes / node->ne[1])
    return false;
  const std::int64_t output_rows = layout == 1 ? rows : (rows + 31) / 32 * 32;
  const bool block = LlmpOpInt(node, 6) == static_cast<std::int32_t>(MaskPolicy::kBlock);
  if (block && ((window != 0 && (node->ne[0] != capacity || capacity < window + rows)) ||
                (window == 0 && capacity < rows)))
    return false;
  const std::int64_t retained = std::min(limit, window + rows);
  return (window == 0 || capacity >= retained) && positions->type == GGML_TYPE_I32 &&
         Shaped(node, node->ne[0], output_rows, 1) && !AnyEmpty({node, positions}) &&
         AllSane({node, positions}) && Packed(positions) && Packed(node);
}

std::expected<void, KernelFailure> CheckCausalMask(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kCausalMask, 1); !checked) return checked;
  if (!CausalMaskFits(node) || !AllCurrent({node, node->src[0]}) ||
      !Aligned(node, node->type == GGML_TYPE_F16 ? 2 : 4) || !Aligned(node->src[0], 4) ||
      !Disjoint(node, node->src[0], false))
    return Rejected("packed F16/F32 causal/ring mask from current disjoint I32 positions");
  return {};
}

ggml_tensor* DecisionMask(ggml_context* context, ggml_tensor* q_tags, ggml_tensor* cell_tags,
                          std::int64_t rows, std::int64_t cells, ggml_type output_type) {
  return Custom(context, output_type, {cells, rows, 1, 1}, {q_tags, cell_tags},
                kTagDecisionMask.data());
}

bool DecisionMaskFits(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kDecisionMask || node->src[0] == nullptr ||
      node->src[1] == nullptr ||
      std::ranges::any_of(std::span(node->src).subspan(2),
                          [](const auto* parent) { return parent != nullptr; }))
    return false;
  if (node->type != GGML_TYPE_F16 && node->type != GGML_TYPE_F32) return false;
  constexpr std::int64_t max = std::numeric_limits<std::int32_t>::max();
  const auto* q_tags = node->src[0];
  const auto* c_tags = node->src[1];
  const std::int64_t elem = node->type == GGML_TYPE_F16 ? 2 : 4;
  if (q_tags->type != GGML_TYPE_I32 || c_tags->type != GGML_TYPE_I32 || q_tags->ne[0] != 2 ||
      c_tags->ne[0] != 2 || q_tags->ne[1] < 1 || c_tags->ne[1] < 1 || q_tags->ne[2] != 1 ||
      q_tags->ne[3] != 1 || c_tags->ne[2] != 1 || c_tags->ne[3] != 1 || q_tags->ne[1] > max / 8 ||
      c_tags->ne[1] > max / 8 || node->ne[0] != c_tags->ne[1] || node->ne[1] < q_tags->ne[1] ||
      node->ne[1] > max || node->ne[2] != 1 || node->ne[3] != 1 || node->ne[0] > max / elem)
    return false;
  return !AnyEmpty({q_tags, c_tags}) && AllSane({node, q_tags, c_tags}) && Packed(q_tags) &&
         Packed(c_tags) && Packed(node);
}

std::expected<void, KernelFailure> CheckDecisionMask(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDecisionMask, 2); !checked) return checked;
  if (!DecisionMaskFits(node) || !AllCurrent({node, node->src[0], node->src[1]}) ||
      !Aligned(node, node->type == GGML_TYPE_F16 ? 2 : 4) || !Aligned(node->src[0], 4) ||
      !Aligned(node->src[1], 4) || !Disjoint(node, node->src[0], false) ||
      !Disjoint(node, node->src[1], false))
    return Rejected("packed F16/F32 decision mask from current disjoint I32 [2, n] tag pairs");
  return {};
}

std::expected<void, KernelFailure> CheckDecisionMaskElided(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kDecisionMask) {
    return Rejected("elided decision mask node expected");
  }
  if (!DecisionMaskFits(node) || !Bound(node->src[0]) || !Bound(node->src[1]) ||
      !AllCurrent({node->src[0], node->src[1]}) || !Aligned(node->src[0], 4) ||
      !Aligned(node->src[1], 4))
    return Rejected("elided decision mask needs current bound I32 [2, n] tag pairs");
  return {};
}

// ---------------------------------------------------------------- DeepSeek V4's sparse attention

ggml_tensor* Dsv4LidTopK(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* w,
                         ggml_tensor* visible, std::int64_t top) {
  return Custom(context, GGML_TYPE_I32, {top, q->ne[2], 1, 1}, {q, k, w, visible},
                kTagDsv4LidTopK.data());
}

ggml_tensor* Dsv4SparseMask(ggml_context* context, ggml_tensor* window, ggml_tensor* top,
                            ggml_tensor* visible, std::int64_t cells, std::int64_t n_kv) {
  return WithInts(Custom(context, GGML_TYPE_F16, {cells + n_kv, window->ne[1], 1, 1},
                         {window, top != nullptr ? top : visible}, kTagDsv4SparseMask.data()),
                  {cells, top != nullptr ? 0 : 1});
}

std::expected<void, KernelFailure> CheckDsv4LidTopK(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsv4LidTopK, 4); !checked) {
    return checked;
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* w = node->src[2];
  const ggml_tensor* visible = node->src[3];
  const std::int64_t rows = q->ne[2];
  const std::int64_t n_kv = k->ne[1];
  const std::int64_t top = node->ne[0];
  std::initializer_list<const ggml_tensor*> operands = {node, q, k, w, visible};
  if (AnyEmpty(operands) || !AllSane(operands) || !AllCurrent(operands)) {
    return Rejected("the indexer's selection on an empty, unmeasurable or stale tensor");
  }
  // The kernels' layout: 128-wide query heads, 64 of them; F16 keys with
  // packed rows; the weights and visible counts packed per row.
  if (!IsF32(q) || q->ne[0] != 128 || q->ne[1] != 64 || q->ne[3] != 1 || q->nb[0] != 4 ||
      q->nb[1] % 8 != 0 || q->nb[2] % 8 != 0 || !Aligned(q, 8) || k->type != GGML_TYPE_F16 ||
      k->ne[0] != 128 || k->ne[2] != 1 || k->ne[3] != 1 || k->nb[0] != 2 || k->nb[1] % 16 != 0 ||
      !Aligned(k, 16) || !IsF32(w) || !Shaped(w, 64, rows, 1) || w->nb[0] != 4 ||
      visible->type != GGML_TYPE_I32 || !Packed(visible) || !Shaped(visible, rows, 1, 1) ||
      node->type != GGML_TYPE_I32 || !Packed(node) || !Shaped(node, top, rows, 1) || top < 1 ||
      top > 65536) {
    return Rejected(
        "queries F32 [128, 64, rows], the indexer's F16 keys [128, n_kv], weights F32 [64, rows] "
        "and visible counts I32 [rows], into I32 [top, rows]");
  }
  // 32-bit strides and extents in the kernels; the score scratch's rows.
  if (std::cmp_greater(q->nb[2] / 4 * static_cast<std::uint64_t>(rows), kInt32Max) ||
      std::cmp_greater(k->nb[1] / 2 * static_cast<std::uint64_t>(n_kv), kInt32Max) ||
      std::cmp_greater(w->nb[1] / 4 * static_cast<std::uint64_t>(rows), kInt32Max) ||
      rows > std::int64_t{65535} * 4 || std::cmp_greater(n_kv, kInt32Max / 4) ||
      std::cmp_greater(static_cast<std::uint64_t>(top) * static_cast<std::uint64_t>(rows),
                       kInt32Max)) {
    return Rejected("the indexer's selection beyond the kernels' 32-bit extents");
  }
  for (const ggml_tensor* t : {q, k, w, visible}) {
    if (!Disjoint(node, t, false)) {
      return Rejected("an output overlapping an operand");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckDsv4SparseMask(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsv4SparseMask, 2); !checked) {
    return checked;
  }
  const ggml_tensor* window = node->src[0];
  const ggml_tensor* rows_of = node->src[1];
  const std::int64_t rows = node->ne[1];
  const std::int64_t cells = LlmpOpInt(node, 0);
  const std::int64_t by_count = LlmpOpInt(node, 1);
  std::initializer_list<const ggml_tensor*> operands = {node, window, rows_of};
  if (AnyEmpty(operands) || !AllSane(operands) || !AllCurrent(operands)) {
    return Rejected("a sparse mask of an empty, unmeasurable or stale tensor");
  }
  const bool selection = by_count == 0 && LlmpOpOf(rows_of) == LlmpOp::kDsv4LidTopK &&
                         rows_of->ne[1] == rows && Packed(rows_of);
  const bool counts = by_count == 1 && rows_of->type == GGML_TYPE_I32 && Packed(rows_of) &&
                      Shaped(rows_of, rows, 1, 1);
  if (window->type != GGML_TYPE_F16 || window->nb[0] != 2 || window->ne[1] != rows ||
      window->ne[2] != 1 || window->ne[3] != 1 || (!selection && !counts) ||
      cells < window->ne[0] || node->type != GGML_TYPE_F16 || !Packed(node) ||
      node->ne[0] <= cells || node->ne[2] != 1 || node->ne[3] != 1 ||
      std::cmp_greater(node->ne[0], kInt32Max) ||
      node->ne[0] > std::int64_t{65535} * 4096 ||  // the kernel's grid: 4,096 columns a block
      std::cmp_greater(window->nb[1] / 2 * static_cast<std::uint64_t>(rows), kInt32Max) ||
      std::cmp_greater(static_cast<std::uint64_t>(node->ne[0]) * static_cast<std::uint64_t>(rows),
                       kInt32Max)) {
    return Rejected(
        "a window mask F16 [w, rows] and a llmp.mqa.lid_topk selection or visible counts I32 "
        "[rows], into F16 [cells + n_kv, rows], cells at least w");
  }
  for (const ggml_tensor* t : {window, rows_of}) {
    if (!Disjoint(node, t, false)) {
      return Rejected("an output overlapping an operand");
    }
  }
  return {};
}

ggml_tensor* Fp4IndexScore(ggml_context* c, ggml_tensor* q, ggml_tensor* k, ggml_tensor* w,
                           ggml_tensor* m) {
  return Custom(c, GGML_TYPE_F32, {k->ne[2], q->ne[2], 1, q->ne[3]}, {q, k, w, m},
                kTagFp4IndexScore.data());
}
std::expected<void, KernelFailure> CheckFp4IndexScore(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kFp4IndexScore, 4); !checked) return checked;
  const auto *q = node->src[0], *k = node->src[1], *w = node->src[2], *m = node->src[3];
  const std::initializer_list<const ggml_tensor*> all{q, k, w, m, node};
  if (AnyEmpty(all) || !AllSane(all) || !AllCurrent(all) || q->type != GGML_TYPE_F32 ||
      k->type != GGML_TYPE_F16 || w->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
      !Aligned(node, sizeof(float)) || !ggml_is_contiguous(node) || q->ne[0] % 32 ||
      q->ne[0] > kFp4IndexMaxChannels || k->ne[0] != q->ne[0] || k->ne[1] != 1 ||
      k->ne[3] != q->ne[3] || w->ne[0] != q->ne[1] || w->ne[1] != q->ne[2] || w->ne[2] != 1 ||
      w->ne[3] != q->ne[3] || node->ne[0] != k->ne[2] || node->ne[1] != q->ne[2] ||
      node->ne[2] != 1 || node->ne[3] != q->ne[3])
    return Rejected("FP4 index operands");
  if (m->type == GGML_TYPE_I32) {
    if (q->ne[3] != 1 || m->ne[0] != q->ne[2] || ggml_nelements(m) != q->ne[2])
      return Rejected("FP4 visible counts");
  } else if (m->type != GGML_TYPE_F16 || m->ne[0] != k->ne[2] || m->ne[1] != q->ne[2] ||
             m->ne[2] != 1 || q->ne[3] % m->ne[3])
    return Rejected("FP4 index mask");
  for (auto* t : {q, k, w, m}) {
    const auto unit = ggml_type_size(t->type);
    if (t->nb[0] != unit || !Aligned(t, unit) || t->nb[1] % unit || t->nb[2] % unit ||
        t->nb[3] % unit || !Disjoint(node, t, false))
      return Rejected("FP4 index alignment or overlap");
  }
  return {};
}
ggml_tensor* RoundedIndexScore(ggml_context* context, ggml_tensor* q, ggml_tensor* k,
                               ggml_tensor* w, ggml_tensor* counts) {
  return Custom(context, GGML_TYPE_F32, {k->ne[2], q->ne[2], 1, 1}, {q, k, w, counts},
                kTagRoundedIndexScore.data());
}

std::expected<void, KernelFailure> CheckRoundedIndexScore(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kRoundedIndexScore, 4); !checked) return checked;
  const std::array<const ggml_tensor*, 5> tensors{node->src[0], node->src[1], node->src[2],
                                                  node->src[3], node};
  const std::initializer_list<const ggml_tensor*> operands{tensors[0], tensors[1], tensors[2],
                                                           tensors[3], tensors[4]};
  if (AnyEmpty(operands) || !AllSane(operands) || !AllCurrent(operands))
    return Rejected("rounded index scores on an empty, unmeasurable or stale tensor");
  constexpr std::array types{GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I32,
                             GGML_TYPE_F32};
  std::array<ScoreOperand, 5> metadata{};
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto* t = tensors[i];
    if (t->type != types[i]) return Rejected("rounded index score operand encodings");
    for (std::size_t d = 0; d < 4; ++d) {
      metadata[i].ne[d] = static_cast<std::uint64_t>(t->ne[d]);
      metadata[i].nb[d] = t->nb[d];
    }
    metadata[i].offset = reinterpret_cast<std::uintptr_t>(t->data);
  }
  if (!RoundedIndexScoreFits(metadata))
    return Rejected("rounded index score dimensions, pitches, alignment or launch bounds");
  for (const auto* input : {tensors[0], tensors[1], tensors[2], tensors[3]})
    if (!Disjoint(node, input, false)) return Rejected("rounded index score overlaps an input");
  return {};
}

ggml_tensor* Select(ggml_context* context, ggml_tensor* condition, ggml_tensor* yes,
                    ggml_tensor* no) {
  return Custom(context, yes->type, {yes->ne[0], yes->ne[1], yes->ne[2], yes->ne[3]},
                {condition, yes, no}, kTagSelect.data());
}

std::expected<void, KernelFailure> CheckSelect(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSelect, 3); !checked) return checked;
  const auto* condition = node->src[0];
  const auto* yes = node->src[1];
  const auto* no = node->src[2];
  if (AnyEmpty({node, condition, yes, no}) || !AllSane({node, condition, yes, no}) ||
      !AllCurrent({node, condition, yes, no}) || condition->type != GGML_TYPE_I32 ||
      yes->type != no->type || node->type != yes->type || ggml_blck_size(node->type) != 1 ||
      !Packed(node) || ggml_nelements(node) > INT32_MAX || !Aligned(condition, 4))
    return Rejected("select requires bounded current dense scalar branches and I32 predicate");
  const auto unit = ggml_type_size(node->type);
  if (unit != 1 && unit != 2 && unit != 4 && unit != 8)
    return Rejected("select requires 1, 2, 4 or 8 byte scalar elements");
  for (std::size_t axis = 0; axis < 4; ++axis) {
    if (node->ne[axis] != yes->ne[axis] || yes->ne[axis] % no->ne[axis] ||
        yes->ne[axis] % condition->ne[axis] || condition->nb[axis] % 4)
      return Rejected("select branches/predicate do not broadcast over the exact true shape");
  }
  for (const auto* input : {condition, yes, no})
    if (!Disjoint(node, input, false)) return Rejected("select output overlaps an input");
  return {};
}

ggml_tensor* PrefixOverwrite(ggml_context* context, ggml_tensor* values, ggml_tensor* counts,
                             std::uint32_t fill_bits) {
  ggml_tensor* node = Custom(context, GGML_TYPE_F32, {values->ne[0], values->ne[1], 1, 1},
                             {values, counts}, kTagPrefixOverwrite.data());
  // This slot is a raw F32 representation, not a nonnegative dimension.
  std::memcpy(reinterpret_cast<char*>(node->op_params) + kEpsOffset, &fill_bits, sizeof(fill_bits));
  return node;
}

std::expected<void, KernelFailure> CheckPrefixOverwrite(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kPrefixOverwrite, 2); !checked) return checked;
  const ggml_tensor* values = node->src[0];
  const ggml_tensor* counts = node->src[1];
  if (AnyEmpty({node, values, counts}) || !AllSane({node, values, counts}) ||
      !AllCurrent({node, values, counts}))
    return Rejected("empty, unmeasurable or stale prefix overwrite");
  const auto cells = values->ne[0];
  const auto rows = values->ne[1];
  if (!IsF32(values) || !Shaped(values, cells, rows, 1) || counts->type != GGML_TYPE_I32 ||
      !Shaped(counts, rows, 1, 1) || !IsF32(node) || !Packed(node) ||
      !Shaped(node, cells, rows, 1) || cells > INT32_MAX ||
      rows > std::int64_t{INT32_MAX} / cells || !Aligned(values, 4) || values->nb[0] % 4 ||
      values->nb[1] % 4 || !Aligned(counts, 4) || counts->nb[0] % 4 || !Aligned(node, 4))
    return Rejected("F32 [C,T], I32 [T] into packed F32 [C,T], bounded I32 elements");
  if (!Disjoint(node, values, false) || !Disjoint(node, counts, false))
    return Rejected("a prefix overwrite output overlapping an operand");
  return {};
}

ggml_tensor* RelativeBias(ggml_context* context, ggml_tensor* table, ggml_tensor* q_pos,
                          ggml_tensor* cell_pos) {
  return Custom(context, GGML_TYPE_F32, {cell_pos->ne[0], table->ne[2], table->ne[1], 1},
                {table, q_pos, cell_pos}, kTagRelativeBias.data());
}

std::expected<void, KernelFailure> CheckRelativeBias(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kRelativeBias, 3); !checked) return checked;
  const ggml_tensor* table = node->src[0];
  const ggml_tensor* q_pos = node->src[1];
  const ggml_tensor* cell_pos = node->src[2];
  if (AnyEmpty({node, table, q_pos, cell_pos}) || !AllSane({node, table, q_pos, cell_pos}) ||
      !AllCurrent({node, table, q_pos, cell_pos}))
    return Rejected("empty, unmeasurable or stale relative bias");
  const auto distances = table->ne[0];
  const auto heads = table->ne[1];
  const auto rows = table->ne[2];
  const auto cells = cell_pos->ne[0];
  if (!IsF32(table) || !Shaped(table, distances, heads, rows) || q_pos->type != GGML_TYPE_I32 ||
      !Shaped(q_pos, rows, 1, 1) || cell_pos->type != GGML_TYPE_I32 ||
      !Shaped(cell_pos, cells, 1, 1) || !IsF32(node) || !Packed(node) ||
      !Shaped(node, cells, rows, heads) || distances > INT32_MAX || cells > INT32_MAX ||
      rows > INT32_MAX / cells || heads > INT32_MAX / (cells * rows) || !Aligned(table, 4) ||
      table->nb[0] % 4 || table->nb[1] % 4 || table->nb[2] % 4 || !Aligned(q_pos, 4) ||
      q_pos->nb[0] % 4 || !Aligned(cell_pos, 4) || cell_pos->nb[0] % 4 || !Aligned(node, 4))
    return Rejected("F32 [E,H,R], I32 [R], I32 [C] into packed F32 [C,R,H], bounded I32 elements");
  for (const auto* input : {table, q_pos, cell_pos})
    if (!Disjoint(node, input, false)) return Rejected("a relative bias overlapping an operand");
  return {};
}

ggml_tensor* Fwht(ggml_context* context, ggml_tensor* x, ggml_tensor* signs,
                  std::uint32_t block_size, bool signs_after) {
  ggml_tensor* node = signs != nullptr
                          ? Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]},
                                   {x, signs}, kTagFwht.data())
                          : Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]},
                                   {x}, kTagFwht.data());
  WithInt(node, 0, static_cast<std::int32_t>(block_size));
  return WithInt(node, 1, signs_after ? 1 : 0);
}

std::expected<void, KernelFailure> CheckFwht(const ggml_tensor* node) {
  const int src_count = (node != nullptr && node->src[1] != nullptr) ? 2 : 1;
  if (auto checked = CheckCustom(node, LlmpOp::kFwht, src_count); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* signs = src_count == 2 ? node->src[1] : nullptr;
  if (signs != nullptr) {
    if (AnyEmpty({node, x, signs}) || !AllSane({node, x, signs}) || !AllCurrent({node, x, signs}))
      return Rejected("empty, unmeasurable or stale fwht");
  } else {
    if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllCurrent({node, x}))
      return Rejected("empty, unmeasurable or stale fwht");
  }
  const std::int32_t block_i = LlmpOpInt(node, 0);
  const std::int32_t after_i = LlmpOpInt(node, 1);
  if (block_i < 1 || block_i > 8192 || !std::has_single_bit(static_cast<std::uint32_t>(block_i)) ||
      (after_i != 0 && after_i != 1)) {
    return Rejected("fwht block_size must be a power of two in [1, 8192]");
  }
  const auto block = static_cast<std::int64_t>(block_i);
  if ((x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16) || !Packed(x) || !IsF32(node) ||
      !Packed(node) || x->ne[0] % block != 0 || x->ne[0] != node->ne[0] ||
      x->ne[1] != node->ne[1] || x->ne[2] != node->ne[2] || x->ne[3] != node->ne[3] ||
      !Aligned(x, x->type == GGML_TYPE_F32 ? 4 : 2) || !Aligned(node, 4)) {
    return Rejected("fwht requires contiguous F32/F16 input and matching packed F32 output");
  }
  const std::int64_t chunks = ggml_nelements(node) / block;
  if (chunks <= 0 || chunks > INT32_MAX || x->ne[0] / block > INT32_MAX) {
    return Rejected("fwht chunk count exceeds launch bounds");
  }
  if (!Disjoint(node, x, false)) return Rejected("fwht output overlapping input");
  if (signs != nullptr) {
    if (!IsF32(signs) || !Packed(signs) || !Shaped(signs, x->ne[0], 1, 1) || !Aligned(signs, 4)) {
      return Rejected("fwht signs must be packed 1D F32 [ne0]");
    }
    if (!Disjoint(node, signs, false)) return Rejected("fwht output overlapping signs");
  }
  return {};
}

ggml_tensor* SwiGluSoftcap(ggml_context* context, ggml_tensor* gate, ggml_tensor* up,
                           float gate_cap, float up_cap) {
  auto* node = Custom(context, GGML_TYPE_F32, {gate->ne[0], gate->ne[1], gate->ne[2], gate->ne[3]},
                      {gate, up}, kTagSwiGluSoftcap.data());
  WithFloat(node, 0, gate_cap);
  return WithFloat(node, 1, up_cap);
}

std::expected<void, KernelFailure> CheckSwiGluSoftcap(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSwiGluSoftcap, 2); !checked) return checked;
  const ggml_tensor* gate = node->src[0];
  const ggml_tensor* up = node->src[1];
  const float gate_cap = LlmpOpFloat(node, 0);
  const float up_cap = LlmpOpFloat(node, 1);
  if (AnyEmpty({node, gate, up}) || !AllSane({node, gate, up}) || !AllCurrent({node, gate, up}))
    return Rejected("empty, unmeasurable or stale softcapped GLU");
  if (!IsF32(gate) || !IsF32(up) || !IsF32(node) || !Packed(node) || !Aligned(gate, 4) ||
      !Aligned(up, 4) || !Aligned(node, 4) || !std::isfinite(gate_cap) || gate_cap <= 0.0F ||
      !std::isfinite(up_cap) || up_cap <= 0.0F)
    return Rejected("F32 gate and up into packed F32 with positive finite softcaps");
  for (int d = 0; d < 4; ++d) {
    if (gate->ne[d] != up->ne[d] || gate->ne[d] != node->ne[d] || gate->nb[d] % 4 != 0 ||
        up->nb[d] % 4 != 0 || (d < 3 && gate->ne[d] > INT32_MAX))
      return Rejected("matching F32 shapes and 4-byte strides for softcapped GLU");
  }
  const auto elements = ggml_nelements(node);
  if (elements <= 0 || elements > static_cast<std::int64_t>(INT32_MAX) * 256)
    return Rejected("softcapped GLU element count outside grid bounds");
  if (!Disjoint(node, gate, false) || !Disjoint(node, up, false))
    return Rejected("softcapped GLU output overlaps an operand");
  return {};
}

ggml_tensor* BlockMix(ggml_context* context, ggml_tensor* entries, ggml_tensor* queries, float eps,
                      ggml_tensor* partial) {
  auto* node =
      partial != nullptr
          ? Custom(context, GGML_TYPE_F32, {entries->ne[0], queries->ne[1], entries->ne[2], 1},
                   {entries, queries, partial}, kTagBlockMix.data())
          : Custom(context, GGML_TYPE_F32, {entries->ne[0], queries->ne[1], entries->ne[2], 1},
                   {entries, queries}, kTagBlockMix.data());
  return WithFloat(node, 0, eps);
}

std::expected<void, KernelFailure> CheckBlockMix(const ggml_tensor* node) {
  const bool has_partial = node != nullptr && node->src[2] != nullptr;
  if (auto checked = CheckCustom(node, LlmpOp::kBlockMix, has_partial ? 3 : 2); !checked)
    return checked;
  const ggml_tensor* entries = node->src[0];
  const ggml_tensor* queries = node->src[1];
  const ggml_tensor* partial = has_partial ? node->src[2] : nullptr;
  const float eps = LlmpOpFloat(node, 0);
  if (AnyEmpty({node, entries, queries}) || !AllSane({node, entries, queries}) ||
      !AllCurrent({node, entries, queries}) ||
      (partial != nullptr &&
       (AnyEmpty({partial}) || !AllSane({partial}) || !AllCurrent({partial}))))
    return Rejected("empty, unmeasurable or stale block mix");
  const auto w = entries->ne[0];
  const auto n = entries->ne[1];
  const auto total_n = n + (partial != nullptr ? 1 : 0);
  const auto rows = entries->ne[2];
  const auto q = queries->ne[1];
  if (!IsF32(entries) || !IsF32(queries) || !IsF32(node) || entries->nb[0] != sizeof(float) ||
      entries->nb[1] % sizeof(float) != 0 || entries->nb[2] % sizeof(float) != 0 ||
      entries->nb[1] < static_cast<std::size_t>(w) * sizeof(float) || !Packed(queries) ||
      !Packed(node) || !Aligned(entries, 4) || !Aligned(queries, 4) || !Aligned(node, 4) ||
      entries->ne[3] != 1 || !Shaped(queries, w, q, 1) || !Shaped(node, w, q, rows) || w < 1 ||
      w > INT32_MAX || n < 1 || total_n > 16 || q < 1 || q > 4 || rows < 1 || rows > 65535 ||
      !std::isfinite(eps) || eps <= 0.0F ||
      (partial != nullptr && (!IsF32(partial) || !Packed(partial) || !Aligned(partial, 4) ||
                              !Shaped(partial, w, rows, 1))))
    return Rejected("F32 entries [W, 1..16, 1..65535], queries [W, 1..4] and optional partial");
  if (!Disjoint(node, entries, false) || !Disjoint(node, queries, false) ||
      (partial != nullptr && !Disjoint(node, partial, false)))
    return Rejected("block mix output overlaps an operand");
  return {};
}

ggml_tensor* WriteSlots(ggml_context* context, ggml_tensor* r, std::span<ggml_tensor* const> values,
                        std::span<const std::uint8_t> slots) {
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  list[0] = r;
  const std::size_t count = std::min<std::size_t>(values.size(), 7);
  for (std::size_t k = 0; k < count; ++k) list[1 + k] = values[k];
  auto* node =
      ggml_custom_4d(context, GGML_TYPE_F32, r->ne[0], r->ne[1], r->ne[2], 1, list.data(),
                     static_cast<int>(1 + count), &LlmpCustomTag, 1, kTagWriteSlots.data());
  std::array<std::int32_t, 8> ints{};
  ints[0] = static_cast<std::int32_t>(count);
  for (std::size_t k = 0; k < count && k < slots.size(); ++k) {
    ints[1 + k] = static_cast<std::int32_t>(slots[k]);
  }
  return WithInts(node, {ints[0], ints[1], ints[2], ints[3], ints[4], ints[5], ints[6], ints[7]});
}

std::expected<void, KernelFailure> CheckWriteSlots(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kWriteSlots || !Bound(node)) {
    return Rejected("not a bound write_slots node");
  }
  const int count = LlmpOpInt(node, 0);
  if (count < 1 || count > 7) return Rejected("write_slots count must be 1..7");
  if (auto checked = CheckCustom(node, LlmpOp::kWriteSlots, 1 + count); !checked) return checked;
  const ggml_tensor* r = node->src[0];
  if (AnyEmpty({node, r}) || !AllSane({node, r}) || !AllCurrent({node, r})) {
    return Rejected("empty, unmeasurable or stale write_slots");
  }
  const auto w = r->ne[0];
  const auto streams = r->ne[1];
  const auto rows = r->ne[2];
  if (!IsF32(r) || !IsF32(node) || !Packed(r) || !Packed(node) || !Aligned(r, 4) ||
      !Aligned(node, 4) || r->ne[3] != 1 || !Shaped(node, w, streams, rows) || w < 1 ||
      w > INT32_MAX || streams < 1 || streams > 64 || rows < 1 || rows > 65535) {
    return Rejected("F32 packed streams [W, 1..64, R]");
  }
  if (!Disjoint(node, r, /*in_place=*/true)) return Rejected("write_slots output overlaps streams");
  for (int k = 0; k < count; ++k) {
    const int s = LlmpOpInt(node, 1 + k);
    const ggml_tensor* v = node->src[1 + k];
    if (s < 0 || s >= streams || AnyEmpty({v}) || !AllSane({v}) || !AllCurrent({v}) || !IsF32(v) ||
        !Packed(v) || !Aligned(v, 4) || !Shaped(v, w, rows, 1)) {
      return Rejected("write_slots value must be packed F32 [W, R] at a valid slot");
    }
    if (!Disjoint(node, v, false)) return Rejected("write_slots output overlaps a value");
  }
  return {};
}

ggml_tensor* DualRmsNormConcat(ggml_context* context, ggml_tensor* a, ggml_tensor* b, float eps) {
  auto* node = Custom(context, GGML_TYPE_F32, {a->ne[0] * 2, a->ne[1], 1, 1}, {a, b},
                      kTagDualRmsNormConcat.data());
  return WithFloat(node, 0, eps);
}

std::expected<void, KernelFailure> CheckDualRmsNormConcat(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDualRmsNormConcat, 2); !checked) return checked;
  const ggml_tensor* a = node->src[0];
  const ggml_tensor* b = node->src[1];
  const float eps = LlmpOpFloat(node, 0);
  if (AnyEmpty({node, a, b}) || !AllSane({node, a, b}) || !AllCurrent({node, a, b})) {
    return Rejected("empty, unmeasurable or stale dual_rms_norm_concat");
  }
  const auto w = a->ne[0];
  const auto rows = a->ne[1];
  if (!IsF32(a) || !IsF32(b) || !IsF32(node) || !Packed(a) || !Packed(b) || !Packed(node) ||
      !Aligned(a, 4) || !Aligned(b, 4) || !Aligned(node, 4) || !Shaped(a, w, rows, 1) ||
      !Shaped(b, w, rows, 1) || !Shaped(node, 2 * w, rows, 1) || w < 1 || w > INT32_MAX / 2 ||
      rows < 1 || rows > 65535 || !std::isfinite(eps) || eps <= 0.0F) {
    return Rejected("packed F32 [W, 1..65535] inputs and finite positive eps");
  }
  if (!Disjoint(node, a, false) || !Disjoint(node, b, false)) {
    return Rejected("dual_rms_norm_concat output overlaps an operand");
  }
  return {};
}

ggml_tensor* TanhGateMix(ggml_context* context, ggml_tensor* x, ggml_tensor* m, ggml_tensor* f,
                         ggml_tensor* g) {
  return Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}, {x, m, f, g},
                kTagTanhGateMix.data());
}

std::expected<void, KernelFailure> CheckTanhGateMix(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kTanhGateMix, 4); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* m = node->src[1];
  const ggml_tensor* f = node->src[2];
  const ggml_tensor* g = node->src[3];
  if (AnyEmpty({node, x, m, f, g}) || !AllSane({node, x, m, f, g}) ||
      !AllCurrent({node, x, m, f, g})) {
    return Rejected("empty, unmeasurable or stale tanh_gate_mix");
  }
  if (!IsF32(node) || !Packed(node) || !Aligned(node, 4)) {
    return Rejected("packed F32 output");
  }
  for (const ggml_tensor* s : {x, m, f, g}) {
    if (!IsF32(s) || !Packed(s) || !Aligned(s, 4) || s->ne[0] != node->ne[0] ||
        s->ne[1] != node->ne[1] || s->ne[2] != node->ne[2] || s->ne[3] != node->ne[3]) {
      return Rejected("matching packed F32 operands");
    }
    if (!Disjoint(node, s, false)) return Rejected("tanh_gate_mix output overlaps an operand");
  }
  return {};
}

ggml_tensor* DualGateProjTanhMix(ggml_context* context, ggml_tensor* x, ggml_tensor* m,
                                 ggml_tensor* down, ggml_tensor* forget_w, ggml_tensor* gain_w) {
  return Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], 1, 1}, {x, m, down, forget_w, gain_w},
                kTagDualGateProjTanhMix.data());
}

std::expected<void, KernelFailure> CheckDualGateProjTanhMix(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDualGateProjTanhMix, 5); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* m = node->src[1];
  const ggml_tensor* down = node->src[2];
  const ggml_tensor* forget_w = node->src[3];
  const ggml_tensor* gain_w = node->src[4];
  if (AnyEmpty({node, x, m, down, forget_w, gain_w}) ||
      !AllSane({node, x, m, down, forget_w, gain_w}) ||
      !AllCurrent({node, x, m, down, forget_w, gain_w})) {
    return Rejected("empty, unmeasurable or stale dual_gate_proj_tanh_mix");
  }
  const std::int64_t width = x->ne[0];
  const std::int64_t rows = x->ne[1];
  const std::int64_t k = down->ne[0];
  const bool weight_type_ok = forget_w->type == GGML_TYPE_BF16 || forget_w->type == GGML_TYPE_F16 ||
                              forget_w->type == GGML_TYPE_F32;
  if (!IsF32(node) || !IsF32(x) || !IsF32(m) || !IsF32(down) || !weight_type_ok ||
      gain_w->type != forget_w->type || !Shaped(node, width, rows, 1) ||
      !Shaped(x, width, rows, 1) || !Shaped(m, width, rows, 1) || !Shaped(down, k, rows, 1) ||
      !Shaped(forget_w, k, width, 1) || !Shaped(gain_w, k, width, 1) || rows < 1 || rows > 65535 ||
      k < 8 || k > 512 || (k % 8) != 0 || std::cmp_greater(width, kInt32Max)) {
    return Rejected(
        "dual_gate_proj_tanh_mix requires F32 x/m [W, R], down [K, R] (R in 1..65535, K%8==0, "
        "8<=K<=512), and matching BF16/F16/F32 forget/gain [K, W]");
  }
  if (!Packed(node) || !Packed(x) || !Packed(m) || !Packed(down) || !Packed(forget_w) ||
      !Packed(gain_w) || !Aligned(node, 4) || !Aligned(x, 4) || !Aligned(m, 4) ||
      !Aligned(down, 4) || !Aligned(forget_w, 16) || !Aligned(gain_w, 16)) {
    return Rejected("dual_gate_proj_tanh_mix requires packed aligned operands (weights 16B)");
  }
  for (const ggml_tensor* s : {x, m, down, forget_w, gain_w}) {
    if (!Disjoint(node, s, false)) {
      return Rejected("dual_gate_proj_tanh_mix output overlaps an operand");
    }
  }
  return {};
}

ggml_tensor* L2Clip(ggml_context* context, ggml_tensor* x, float threshold, float eps) {
  auto* node = Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}, {x},
                      kTagL2Clip.data());
  WithFloat(node, 0, threshold);
  return WithFloat(node, 1, eps);
}

std::expected<void, KernelFailure> CheckL2Clip(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kL2Clip, 1); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const float threshold = LlmpOpFloat(node, 0);
  const float eps = LlmpOpFloat(node, 1);
  if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllCurrent({node, x})) {
    return Rejected("empty, unmeasurable or stale l2_clip");
  }
  if (!IsF32(x) || !IsF32(node) || !Packed(x) || !Packed(node) || !Aligned(x, 4) ||
      !Aligned(node, 4) || x->ne[0] < 1 || x->ne[0] > INT32_MAX || x->ne[0] != node->ne[0] ||
      x->ne[1] != node->ne[1] || x->ne[2] != node->ne[2] || x->ne[3] != node->ne[3] ||
      !std::isfinite(threshold) || !(threshold > 0.0F) || !std::isfinite(eps) || eps < 0.0F) {
    return Rejected("packed F32 input and positive threshold / non-negative eps");
  }
  if (!Disjoint(node, x, false)) return Rejected("l2_clip output overlaps input");
  return {};
}

ggml_tensor* Llama4QueryScale(ggml_context* context, ggml_tensor* q, ggml_tensor* pos, float beta,
                              std::uint32_t orig_ctx) {
  auto* node = Custom(context, GGML_TYPE_F32, {q->ne[0], q->ne[1], q->ne[2], q->ne[3]}, {q, pos},
                      kTagLlama4QueryScale.data());
  WithFloat(node, 0, beta);
  return WithInt(node, 1, static_cast<std::int32_t>(orig_ctx));
}

std::expected<void, KernelFailure> CheckLlama4QueryScale(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kLlama4QueryScale, 2); !checked) return checked;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* pos = node->src[1];
  const float beta = LlmpOpFloat(node, 0);
  const std::int32_t orig_ctx = LlmpOpInt(node, 1);
  if (AnyEmpty({node, q, pos}) || !AllSane({node, q, pos}) || !AllCurrent({node, q, pos})) {
    return Rejected("empty, unmeasurable or stale llama4_query_scale");
  }
  if (!IsF32(q) || !IsF32(node) || pos->type != GGML_TYPE_I32 || !Packed(q) || !Packed(pos) ||
      !Packed(node) || !Aligned(q, 4) || !Aligned(pos, 4) || !Aligned(node, 4) || q->ne[0] < 1 ||
      q->ne[1] < 1 || q->ne[2] < 1 || q->ne[2] > INT32_MAX || q->ne[3] != 1 ||
      pos->ne[0] != q->ne[2] || pos->ne[1] != 1 || pos->ne[2] != 1 || pos->ne[3] != 1 ||
      q->ne[0] != node->ne[0] || q->ne[1] != node->ne[1] || q->ne[2] != node->ne[2] ||
      q->ne[3] != node->ne[3] || !std::isfinite(beta) || beta < 0.0F || orig_ctx <= 0) {
    return Rejected("packed F32 q [D, H, R], I32 pos [R], finite beta >= 0, orig_ctx > 0");
  }
  if (!Disjoint(node, q, false) || !Disjoint(node, pos, false)) {
    return Rejected("llama4_query_scale output overlaps an input");
  }
  return {};
}

ggml_tensor* DsaKvStoreFp8Ds(ggml_context* context, ggml_tensor* cache, ggml_tensor* k,
                             ggml_tensor* v, ggml_tensor* cells, std::uint32_t head_dim) {
  auto* node = Custom(context, GGML_TYPE_F32, {1, 1, 1, 1}, {cache, k, v, cells},
                      kTagDsaKvStoreFp8Ds.data());
  return WithInt(node, 0, static_cast<std::int32_t>(head_dim));
}

std::expected<void, KernelFailure> CheckDsaKvStoreFp8Ds(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsaKvStoreFp8Ds, 4); !checked) return checked;
  const ggml_tensor* cache = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* cells = node->src[3];
  const std::int32_t hd = LlmpOpInt(node, 0);
  if (hd <= 0 || (hd % 128) != 0 || hd > 512 || AnyEmpty({node, cache, k, v, cells}) ||
      !AllSane({node, cache, k, v, cells}) || !IsF32(node) || ggml_nelements(node) != 1 ||
      cache->type != GGML_TYPE_I8 || !IsF32(k) || !IsF32(v) || cells->type != GGML_TYPE_I64 ||
      !Packed(cache) ||
      (cache->data != nullptr && (reinterpret_cast<std::uintptr_t>(cache->data) % 4U) != 0U) ||
      !Packed(k) || !Packed(v) || !Packed(cells) || k->ne[0] != hd || v->ne[0] != hd ||
      k->ne[1] != v->ne[1] || cells->ne[0] != k->ne[1] ||
      cache->ne[0] != (2LL * hd) + (8LL * (hd / 128))) {
    return Rejected("dsa_kv_store_fp8_ds operand shape or type mismatch");
  }
  return {};
}

ggml_tensor* DsaIndexerStoreFp8(ggml_context* context, ggml_tensor* cache, ggml_tensor* idx_k,
                                ggml_tensor* cells, std::uint32_t index_dim) {
  auto* node = Custom(context, GGML_TYPE_F32, {1, 1, 1, 1}, {cache, idx_k, cells},
                      kTagDsaIndexerStoreFp8.data());
  return WithInt(node, 0, static_cast<std::int32_t>(index_dim));
}

std::expected<void, KernelFailure> CheckDsaIndexerStoreFp8(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsaIndexerStoreFp8, 3); !checked) return checked;
  const ggml_tensor* cache = node->src[0];
  const ggml_tensor* idx_k = node->src[1];
  const ggml_tensor* cells = node->src[2];
  const std::int32_t idim = LlmpOpInt(node, 0);
  if (idim <= 0 || (idim % 128) != 0 || AnyEmpty({node, cache, idx_k, cells}) ||
      !AllSane({node, cache, idx_k, cells}) || !IsF32(node) || ggml_nelements(node) != 1 ||
      cache->type != GGML_TYPE_I8 || !IsF32(idx_k) || cells->type != GGML_TYPE_I64 ||
      !Packed(cache) ||
      (cache->data != nullptr && (reinterpret_cast<std::uintptr_t>(cache->data) % 4U) != 0U) ||
      !Packed(idx_k) || !Packed(cells) || idx_k->ne[0] != idim || cells->ne[0] != idx_k->ne[1] ||
      cache->ne[0] != idim + 4LL) {
    return Rejected("dsa_indexer_store_fp8 operand shape or type mismatch");
  }
  return {};
}

ggml_tensor* DsaIndexerSelectFp8(ggml_context* context, ggml_tensor* idx_q, ggml_tensor* idx_w,
                                 ggml_tensor* idx_cache, ggml_tensor* positions,
                                 std::uint32_t index_dim, std::uint32_t indexer_heads,
                                 std::uint32_t top_k, std::uint32_t read_cells) {
  auto* node = Custom(context, GGML_TYPE_I32, {top_k, idx_q->ne[2], 1, 1},
                      {idx_q, idx_w, idx_cache, positions}, kTagDsaIndexerSelectFp8.data());
  WithInt(node, 0, static_cast<std::int32_t>(index_dim));
  WithInt(node, 1, static_cast<std::int32_t>(indexer_heads));
  WithInt(node, 2, static_cast<std::int32_t>(top_k));
  return WithInt(node, 3, static_cast<std::int32_t>(read_cells));
}

std::expected<void, KernelFailure> CheckDsaIndexerSelectFp8(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDsaIndexerSelectFp8, 4); !checked) return checked;
  const ggml_tensor* iq = node->src[0];
  const ggml_tensor* iw = node->src[1];
  const ggml_tensor* cache = node->src[2];
  const ggml_tensor* pos = node->src[3];
  const std::int32_t idim = LlmpOpInt(node, 0);
  const std::int32_t ih = LlmpOpInt(node, 1);
  const std::int32_t top_k = LlmpOpInt(node, 2);
  const std::int32_t read_cells = LlmpOpInt(node, 3);
  if (idim <= 0 || (idim % 128) != 0 || ih <= 0 || top_k <= 0 || read_cells <= 0 ||
      AnyEmpty({node, iq, iw, cache, pos}) || !AllSane({node, iq, iw, cache, pos}) || !IsF32(iq) ||
      !IsF32(iw) || cache->type != GGML_TYPE_I8 || pos->type != GGML_TYPE_I32 ||
      node->type != GGML_TYPE_I32 || !Packed(cache) ||
      (cache->data != nullptr && (reinterpret_cast<std::uintptr_t>(cache->data) % 4U) != 0U) ||
      !Packed(iq) || !Packed(iw) || !Packed(pos) || !Packed(node) ||
      static_cast<std::int64_t>(read_cells) > cache->ne[1] || iq->ne[0] != idim ||
      iq->ne[1] != ih || iw->ne[0] != ih || iw->ne[1] != iq->ne[2] || pos->ne[0] != iq->ne[2] ||
      cache->ne[0] != idim + 4LL || node->ne[0] != top_k || node->ne[1] != iq->ne[2]) {
    return Rejected("dsa_indexer_select_fp8 operand shape or type mismatch");
  }
  return {};
}

ggml_tensor* DsaSparseMqaFp8Ds(ggml_context* context, ggml_tensor* q, ggml_tensor* kv_cache,
                               ggml_tensor* positions, ggml_tensor* selected_indices,
                               std::uint32_t heads, std::uint32_t head_dim, std::uint32_t top_k,
                               std::uint32_t read_cells) {
  ggml_tensor* node = nullptr;
  if (selected_indices != nullptr) {
    node = Custom(context, GGML_TYPE_F32, {head_dim, heads, q->ne[2], 1},
                  {q, kv_cache, positions, selected_indices}, kTagDsaSparseMqaFp8Ds.data());
  } else {
    node = Custom(context, GGML_TYPE_F32, {head_dim, heads, q->ne[2], 1}, {q, kv_cache, positions},
                  kTagDsaSparseMqaFp8Ds.data());
  }
  WithInt(node, 0, static_cast<std::int32_t>(heads));
  WithInt(node, 1, static_cast<std::int32_t>(head_dim));
  WithInt(node, 2, static_cast<std::int32_t>(top_k));
  return WithInt(node, 3, static_cast<std::int32_t>(read_cells));
}

std::expected<void, KernelFailure> CheckDsaSparseMqaFp8Ds(const ggml_tensor* node) {
  const int nsrc = (node->src[3] != nullptr) ? 4 : 3;
  if (auto checked = CheckCustom(node, LlmpOp::kDsaSparseMqaFp8Ds, nsrc); !checked) return checked;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* cache = node->src[1];
  const ggml_tensor* pos = node->src[2];
  const std::int32_t heads = LlmpOpInt(node, 0);
  const std::int32_t hd = LlmpOpInt(node, 1);
  const std::int32_t top_k = LlmpOpInt(node, 2);
  const std::int32_t read_cells = LlmpOpInt(node, 3);
  if (heads <= 0 || hd <= 0 || (hd % 128) != 0 || hd > 512 || read_cells <= 0 ||
      AnyEmpty({node, q, cache, pos}) || !AllSane({node, q, cache, pos}) || !IsF32(q) ||
      !IsF32(node) || cache->type != GGML_TYPE_I8 || pos->type != GGML_TYPE_I32 || !Packed(cache) ||
      (cache->data != nullptr && (reinterpret_cast<std::uintptr_t>(cache->data) % 4U) != 0U) ||
      !Packed(q) || !Packed(pos) || !Packed(node) ||
      static_cast<std::int64_t>(read_cells) > cache->ne[1] || q->ne[0] != hd || q->ne[1] != heads ||
      pos->ne[0] != q->ne[2] || cache->ne[0] != (2LL * hd) + (8LL * (hd / 128)) ||
      node->ne[0] != hd || node->ne[1] != heads || node->ne[2] != q->ne[2]) {
    return Rejected("dsa_sparse_mqa_fp8_ds operand shape or type mismatch");
  }
  if (nsrc == 4) {
    const ggml_tensor* sel = node->src[3];
    if (top_k <= 0 || sel->type != GGML_TYPE_I32 || !Packed(sel) || sel->ne[0] != top_k ||
        sel->ne[1] != q->ne[2]) {
      return Rejected("dsa_sparse_mqa_fp8_ds selected_indices mismatch");
    }
  }
  return {};
}

ggml_tensor* GdpRecurrenceF32(ggml_context* context, ggml_tensor* conv_in, ggml_tensor* gate,
                              ggml_tensor* beta, ggml_tensor* state, std::uint32_t k_heads,
                              std::uint32_t v_heads, std::uint32_t k_head_dim,
                              std::uint32_t v_head_dim, std::uint32_t householder, bool grouped) {
  const std::int64_t rows = conv_in->ne[1];
  const std::int64_t out_elems = (static_cast<std::int64_t>(v_head_dim) * v_heads * rows) +
                                 (static_cast<std::int64_t>(k_head_dim) * v_head_dim * v_heads);
  auto* node = Custom(context, GGML_TYPE_F32, {out_elems, 1, 1, 1}, {conv_in, gate, beta, state},
                      kTagGdpRecurrenceF32.data());
  WithInt(node, 0, static_cast<std::int32_t>(k_heads));
  WithInt(node, 1, static_cast<std::int32_t>(v_heads));
  WithInt(node, 2, static_cast<std::int32_t>(k_head_dim));
  WithInt(node, 3, static_cast<std::int32_t>(v_head_dim));
  WithInt(node, 4, static_cast<std::int32_t>(householder));
  return WithInt(node, 5, grouped ? 1 : 0);
}

std::expected<void, KernelFailure> CheckGdpRecurrenceF32(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kGdpRecurrenceF32, 4); !checked) return checked;
  const ggml_tensor* conv = node->src[0];
  const ggml_tensor* gate = node->src[1];
  const ggml_tensor* beta = node->src[2];
  const ggml_tensor* state = node->src[3];
  const std::int32_t hk = LlmpOpInt(node, 0);
  const std::int32_t hv = LlmpOpInt(node, 1);
  const std::int32_t dk = LlmpOpInt(node, 2);
  const std::int32_t dv = LlmpOpInt(node, 3);
  const std::int32_t hh = LlmpOpInt(node, 4);
  const std::int32_t grouped = LlmpOpInt(node, 5);
  if (hk <= 0 || hv <= 0 || (hv % hk) != 0 || dk <= 0 || dv <= 0 || hh <= 0 ||
      (grouped != 0 && grouped != 1) || AnyEmpty({node, conv, gate, beta, state}) ||
      !AllSane({node, conv, gate, beta, state}) || !IsF32(node) || !IsF32(conv) || !IsF32(gate) ||
      !IsF32(beta) || !IsF32(state) || !Packed(node) || !Packed(conv) || !Packed(gate) ||
      !Packed(beta) || !Packed(state)) {
    return Rejected("gdp_recurrence_f32 operand shape, type, or packing mismatch");
  }
  const std::uint64_t smem =
      static_cast<std::uint64_t>(dk) * static_cast<std::uint64_t>(dv) * sizeof(float);
  if (smem > ir::kGdpRecurrenceMaxSmemBytes) {
    return Rejected("gdp_recurrence_f32 requires dk * dv * 4 <= 48 KiB shared memory");
  }
  const std::uint64_t ch =
      (static_cast<std::uint64_t>(hk) * (1ULL + static_cast<std::uint64_t>(hh)) *
       static_cast<std::uint64_t>(dk)) +
      (static_cast<std::uint64_t>(hv) * static_cast<std::uint64_t>(hh) *
       static_cast<std::uint64_t>(dv));
  const auto rows = static_cast<std::uint64_t>(conv->ne[1]);
  std::uint64_t attn_elems = 0;
  std::uint64_t state_elems = 0;
  std::uint64_t total_elems = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(dv) * static_cast<std::uint64_t>(hv), rows,
                             &attn_elems) ||
      __builtin_mul_overflow(static_cast<std::uint64_t>(dk) * static_cast<std::uint64_t>(dv),
                             static_cast<std::uint64_t>(hv), &state_elems) ||
      __builtin_add_overflow(attn_elems, state_elems, &total_elems) ||
      static_cast<std::uint64_t>(conv->ne[0]) != ch || conv->ne[2] != 1 || conv->ne[3] != 1 ||
      static_cast<std::uint64_t>(ggml_nelements(gate)) != static_cast<std::uint64_t>(hv) * rows ||
      gate->ne[3] != 1 ||
      static_cast<std::uint64_t>(ggml_nelements(beta)) !=
          static_cast<std::uint64_t>(hv) * static_cast<std::uint64_t>(hh) * rows ||
      beta->ne[3] != 1 || state->ne[0] != dk || state->ne[1] != dv || state->ne[2] != hv ||
      state->ne[3] != 1 || static_cast<std::uint64_t>(ggml_nelements(node)) != total_elems) {
    return Rejected("gdp_recurrence_f32 operand dimension mismatch");
  }
  return {};
}

std::expected<FusedL2ClipSpec, KernelFailure> ParseFusedL2Clip(
    std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() < 2 || nodes.size() > 5) {
    return std::unexpected(Rejected("fused_l2_clip requires 2..5 nodes").error());
  }
  for (const ggml_tensor* n : nodes) {
    if (n == nullptr) return std::unexpected(Rejected("null fused_l2_clip node").error());
  }
  FusedL2ClipSpec spec{};
  std::size_t idx = 0;
  const ggml_tensor* prev = nullptr;

  if (nodes[idx]->op == GGML_OP_RMS_NORM) {
    const ggml_tensor* norm = nodes[idx++];
    const ggml_tensor* nx = norm->src[0];
    if (nx == nullptr || !IsF32(norm) || !IsF32(nx) || !Packed(norm) || !Packed(nx) ||
        !ggml_are_same_shape(norm, nx)) {
      return std::unexpected(Rejected("fused_l2_clip rms_norm must be packed F32").error());
    }
    float rms_eps = 0.0F;
    std::memcpy(&rms_eps, norm->op_params, sizeof(float));
    if (!std::isfinite(rms_eps) || rms_eps < 0.0F) {
      return std::unexpected(Rejected("fused_l2_clip rms_norm eps invalid").error());
    }
    spec.has_rms_norm = true;
    spec.rms_eps = rms_eps;
    spec.x = nx;
    prev = norm;
  }

  if (idx < nodes.size() && nodes[idx]->op == GGML_OP_MUL) {
    const ggml_tensor* mul = nodes[idx++];
    const ggml_tensor* mx = mul->src[0];
    const ggml_tensor* w = mul->src[1];
    if (mx == nullptr || w == nullptr || (prev != nullptr && mx != prev) || !IsF32(mul) ||
        !IsF32(mx) || !IsF32(w) || !Packed(mul) || !Packed(mx) || !Packed(w) ||
        !ggml_are_same_shape(mul, mx) || w->ne[0] != mul->ne[0]) {
      return std::unexpected(Rejected("fused_l2_clip pre-mul must be packed F32").error());
    }
    std::int64_t weight_rows = 0;
    if (w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1) {
      weight_rows = 1;
    } else if (w->ne[1] == mul->ne[1] && w->ne[2] == 1 && w->ne[3] == 1) {
      weight_rows = mul->ne[1];
    } else if (w->ne[1] == mul->ne[1] && w->ne[2] == mul->ne[2] && w->ne[3] == 1) {
      weight_rows = mul->ne[1] * mul->ne[2];
    } else if (w->ne[1] == mul->ne[1] && w->ne[2] == mul->ne[2] && w->ne[3] == mul->ne[3]) {
      weight_rows = ggml_nrows(mul);
    } else {
      return std::unexpected(
          Rejected("fused_l2_clip pre-mul weight broadcast unsupported").error());
    }
    if (prev == nullptr) spec.x = mx;
    spec.head_weight = w;
    spec.weight_rows = weight_rows;
    prev = mul;
  }

  if (idx >= nodes.size()) {
    return std::unexpected(Rejected("fused_l2_clip missing l2_clip node").error());
  }
  const ggml_tensor* clip = nodes[idx++];
  if (auto checked = CheckCustom(clip, LlmpOp::kL2Clip, 1); !checked) {
    return std::unexpected(checked.error());
  }
  const ggml_tensor* cx = clip->src[0];
  if (cx == nullptr || (prev != nullptr && cx != prev) || !IsF32(clip) || !IsF32(cx) ||
      !Packed(clip) || !Packed(cx) || !ggml_are_same_shape(clip, cx)) {
    return std::unexpected(Rejected("fused_l2_clip clip node must be packed F32").error());
  }
  const float threshold = LlmpOpFloat(clip, 0);
  const float eps = LlmpOpFloat(clip, 1);
  if (!std::isfinite(threshold) || !(threshold > 0.0F) || !std::isfinite(eps) || eps < 0.0F) {
    return std::unexpected(Rejected("fused_l2_clip invalid threshold/eps").error());
  }
  if (prev == nullptr) spec.x = cx;
  spec.threshold = threshold;
  spec.eps = eps;
  prev = clip;

  if (idx < nodes.size() && nodes[idx]->op == GGML_OP_SCALE) {
    const ggml_tensor* sc = nodes[idx++];
    if (sc->src[0] != prev || !IsF32(sc) || !Packed(sc) || !ggml_are_same_shape(sc, prev)) {
      return std::unexpected(Rejected("fused_l2_clip post-scale must be packed F32").error());
    }
    float factor = 0.0F;
    float bias = 0.0F;
    std::memcpy(&factor, sc->op_params, sizeof(float));
    std::memcpy(&bias, reinterpret_cast<const char*>(sc->op_params) + sizeof(float), sizeof(float));
    if (!std::isfinite(factor) || bias != 0.0F) {
      return std::unexpected(Rejected("fused_l2_clip post-scale requires zero bias").error());
    }
    spec.has_post_scale = true;
    spec.post_scale = factor;
    prev = sc;
  }

  if (idx < nodes.size() && nodes[idx]->op == GGML_OP_MUL) {
    const ggml_tensor* rmul = nodes[idx++];
    const ggml_tensor* rs = rmul->src[1];
    if (rmul->src[0] != prev || rs == nullptr || !IsF32(rmul) || !IsF32(rs) || !Packed(rmul) ||
        !Packed(rs) || !ggml_are_same_shape(rmul, prev) || prev->ne[3] != 1 || prev->ne[1] < 1 ||
        rs->ne[0] != 1 || rs->ne[1] != 1 || rs->ne[2] != prev->ne[2] || rs->ne[3] != 1) {
      return std::unexpected(
          Rejected("fused_l2_clip post-mul requires [1, 1, rows] F32 row_scale").error());
    }
    spec.row_scale = rs;
    spec.heads = prev->ne[1];
    prev = rmul;
  }

  if (idx != nodes.size()) {
    return std::unexpected(Rejected("fused_l2_clip has unexpected trailing nodes").error());
  }
  spec.out = prev;
  if (spec.x == nullptr || spec.out == nullptr || AnyEmpty({spec.x, spec.out}) ||
      !AllSane({spec.x, spec.out}) || spec.x->ne[0] < 1 || spec.x->ne[0] > INT32_MAX) {
    return std::unexpected(Rejected("fused_l2_clip empty or invalid dimensions").error());
  }
  if (spec.head_weight != nullptr &&
      (AnyEmpty({spec.head_weight}) || !AllSane({spec.head_weight}))) {
    return std::unexpected(Rejected("fused_l2_clip empty or invalid head_weight").error());
  }
  if (spec.row_scale != nullptr && (AnyEmpty({spec.row_scale}) || !AllSane({spec.row_scale}))) {
    return std::unexpected(Rejected("fused_l2_clip empty or invalid row_scale").error());
  }
  return spec;
}

std::expected<void, KernelFailure> CheckFusedL2Clip(std::span<const ggml_tensor* const> nodes) {
  auto parsed = ParseFusedL2Clip(nodes);
  if (!parsed) return std::unexpected(parsed.error());
  const FusedL2ClipSpec& s = *parsed;
  if (!AllCurrent({s.out, s.x}) || !Aligned(s.out, 4) || !Aligned(s.x, 4)) {
    return Rejected("fused_l2_clip stale or unaligned input/output");
  }
  if (s.head_weight != nullptr && (!AllCurrent({s.head_weight}) || !Aligned(s.head_weight, 4))) {
    return Rejected("fused_l2_clip stale or unaligned head_weight");
  }
  if (s.row_scale != nullptr && (!AllCurrent({s.row_scale}) || !Aligned(s.row_scale, 4))) {
    return Rejected("fused_l2_clip stale or unaligned row_scale");
  }
  if (!Disjoint(s.out, s.x, true)) {
    return Rejected("fused_l2_clip output partially overlaps input");
  }
  if (s.head_weight != nullptr && !Disjoint(s.out, s.head_weight, false)) {
    return Rejected("fused_l2_clip output overlaps head_weight");
  }
  if (s.row_scale != nullptr && !Disjoint(s.out, s.row_scale, false)) {
    return Rejected("fused_l2_clip output overlaps row_scale");
  }
  return {};
}

ggml_tensor* Relu2(ggml_context* context, ggml_tensor* x) {
  return Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}, {x},
                kTagRelu2.data());
}

std::expected<void, KernelFailure> CheckRelu2(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kRelu2, 1); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllCurrent({node, x})) {
    return Rejected("empty, unmeasurable or stale relu2");
  }
  const auto contiguous_f32 = [](const ggml_tensor* t) {
    if (!IsF32(t) || t->nb[0] != sizeof(float)) return false;
    std::uint64_t expected = sizeof(float);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
      if (t->ne[d] <= 0) return false;
      if (t->ne[d] > 1 && t->nb[d] != expected) return false;
      expected *= static_cast<std::uint64_t>(t->ne[d]);
    }
    return true;
  };
  if (!contiguous_f32(x) || !contiguous_f32(node) || !Aligned(x, 4) || !Aligned(node, 4) ||
      x->ne[0] != node->ne[0] || x->ne[1] != node->ne[1] || x->ne[2] != node->ne[2] ||
      x->ne[3] != node->ne[3]) {
    return Rejected("contiguous matching F32 tensors required for relu2");
  }
  if (!Disjoint(node, x, false)) return Rejected("relu2 output overlaps input");
  return {};
}

ggml_tensor* ClampedRelu2(ggml_context* context, ggml_tensor* x, float clamp_scale) {
  auto* node = Custom(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}, {x},
                      kTagClampedRelu2.data());
  return WithFloat(node, 0, clamp_scale);
}

std::expected<void, KernelFailure> CheckClampedRelu2(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kClampedRelu2, 1); !checked) return checked;
  const float clamp_scale = LlmpOpFloat(node, 0);
  if (!std::isfinite(clamp_scale) || clamp_scale < 0.0F) {
    return Rejected("clamped_relu2 requires finite clamp_scale >= 0");
  }
  const ggml_tensor* x = node->src[0];
  if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllCurrent({node, x})) {
    return Rejected("empty, unmeasurable or stale clamped_relu2");
  }
  const auto contiguous_f32 = [](const ggml_tensor* t) {
    if (!IsF32(t) || t->nb[0] != sizeof(float)) return false;
    std::uint64_t expected = sizeof(float);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
      if (t->ne[d] <= 0) return false;
      if (t->ne[d] > 1 && t->nb[d] != expected) return false;
      expected *= static_cast<std::uint64_t>(t->ne[d]);
    }
    return true;
  };
  if (!contiguous_f32(x) || !contiguous_f32(node) || !Aligned(x, 4) || !Aligned(node, 4) ||
      x->ne[0] != node->ne[0] || x->ne[1] != node->ne[1] || x->ne[2] != node->ne[2] ||
      x->ne[3] != node->ne[3]) {
    return Rejected("contiguous matching F32 tensors required for clamped_relu2");
  }
  if (!Disjoint(node, x, false)) return Rejected("clamped_relu2 output overlaps input");
  return {};
}

ggml_tensor* WideReadNorm(ggml_context* context, ggml_tensor* residual, ggml_tensor* read_logit,
                          ggml_tensor* norm_w, ggml_tensor* sc_logit, ggml_tensor* sc_norm_w,
                          float eps) {
  const bool dual = sc_logit != nullptr && sc_norm_w != nullptr;
  ggml_tensor* node =
      dual ? Custom(context, GGML_TYPE_F32, {residual->ne[0], residual->ne[2], 2, 1},
                    {residual, read_logit, norm_w, sc_logit, sc_norm_w}, kTagWideReadNorm.data())
           : Custom(context, GGML_TYPE_F32, {residual->ne[0], residual->ne[2], 1, 1},
                    {residual, read_logit, norm_w}, kTagWideReadNorm.data());
  node = WithInts(node, {dual ? 1 : 0});
  return WithFloat(node, 1, eps);
}

std::expected<void, KernelFailure> CheckWideReadNorm(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kWideReadNorm || !Bound(node)) {
    return Rejected("not a bound wide_read_norm node");
  }
  const int dual_flag = LlmpOpInt(node, 0);
  if (dual_flag != 0 && dual_flag != 1) return Rejected("wide_read_norm dual flag must be 0 or 1");
  const bool dual = dual_flag != 0;
  if (auto checked = CheckCustom(node, LlmpOp::kWideReadNorm, dual ? 5 : 3); !checked) {
    return checked;
  }
  const float eps = LlmpOpFloat(node, 1);
  if (!std::isfinite(eps) || eps <= 0.0F) return Rejected("wide_read_norm requires finite eps > 0");
  const ggml_tensor* r = node->src[0];
  const ggml_tensor* rl = node->src[1];
  const ggml_tensor* nw = node->src[2];
  if (AnyEmpty({node, r, rl, nw}) || !AllSane({node, r, rl, nw}) ||
      !AllCurrent({node, r, rl, nw})) {
    return Rejected("empty, unmeasurable or stale wide_read_norm");
  }
  const auto w = r->ne[0];
  const auto streams = r->ne[1];
  const auto rows = r->ne[2];
  if (!IsF32(r) || !IsF32(rl) || !IsF32(nw) || !IsF32(node) || !Packed(r) || !Packed(rl) ||
      !Packed(nw) || !Packed(node) || !Aligned(r, 4) || !Aligned(rl, 4) || !Aligned(nw, 4) ||
      !Aligned(node, 4) || r->ne[3] != 1 || w < 1 || w > INT32_MAX || streams < 2 || streams > 16 ||
      rows < 1 || rows > INT32_MAX || !Shaped(rl, streams, 1, 1) || !Shaped(nw, w, 1, 1) ||
      !Shaped(node, w, rows, dual ? 2 : 1)) {
    return Rejected("wide_read_norm expects packed F32 [W, 2..16, R], [S], [W]");
  }
  if (!Disjoint(node, r, false) || !Disjoint(node, rl, false) || !Disjoint(node, nw, false)) {
    return Rejected("wide_read_norm output overlaps an operand");
  }
  if (dual) {
    const ggml_tensor* srl = node->src[3];
    const ggml_tensor* snw = node->src[4];
    if (AnyEmpty({srl, snw}) || !AllSane({srl, snw}) || !AllCurrent({srl, snw}) || !IsF32(srl) ||
        !IsF32(snw) || !Packed(srl) || !Packed(snw) || !Aligned(srl, 4) || !Aligned(snw, 4) ||
        !Shaped(srl, streams, 1, 1) || !Shaped(snw, w, 1, 1) || !Disjoint(node, srl, false) ||
        !Disjoint(node, snw, false)) {
      return Rejected("wide_read_norm shortcut operands must be disjoint packed F32 [S], [W]");
    }
  }
  return {};
}

ggml_tensor* WideWrite(ggml_context* context, ggml_tensor* residual, ggml_tensor* block_out,
                       ggml_tensor* write_logit, ggml_tensor* retention_logit, float max_forget) {
  auto* node =
      Custom(context, GGML_TYPE_F32, {residual->ne[0], residual->ne[1], residual->ne[2], 1},
             {residual, block_out, write_logit, retention_logit}, kTagWideWrite.data());
  return WithFloat(node, 0, max_forget);
}

std::expected<void, KernelFailure> CheckWideWrite(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kWideWrite, 4); !checked) return checked;
  const float max_forget = LlmpOpFloat(node, 0);
  if (!std::isfinite(max_forget) || max_forget < 0.0F || max_forget > 1.0F) {
    return Rejected("wide_write requires finite max_forget in [0, 1]");
  }
  const ggml_tensor* r = node->src[0];
  const ggml_tensor* u = node->src[1];
  const ggml_tensor* wl = node->src[2];
  const ggml_tensor* rl = node->src[3];
  if (AnyEmpty({node, r, u, wl, rl}) || !AllSane({node, r, u, wl, rl}) ||
      !AllCurrent({node, r, u, wl, rl})) {
    return Rejected("empty, unmeasurable or stale wide_write");
  }
  const auto w = r->ne[0];
  const auto streams = r->ne[1];
  const auto rows = r->ne[2];
  if (!IsF32(r) || !IsF32(u) || !IsF32(wl) || !IsF32(rl) || !IsF32(node) || !Packed(r) ||
      !Packed(u) || !Packed(wl) || !Packed(rl) || !Packed(node) || !Aligned(r, 4) ||
      !Aligned(u, 4) || !Aligned(wl, 4) || !Aligned(rl, 4) || !Aligned(node, 4) || r->ne[3] != 1 ||
      w < 1 || w > INT32_MAX || streams < 2 || streams > 16 || rows < 1 || rows > INT32_MAX ||
      !Shaped(u, w, rows, 1) || !Shaped(wl, streams, 1, 1) || !Shaped(rl, streams, 1, 1) ||
      !Shaped(node, w, streams, rows)) {
    return Rejected("wide_write expects packed F32 [W, 2..16, R], [W, R], [S], [S]");
  }
  if (!Disjoint(node, r, /*in_place=*/true)) {
    return Rejected("wide_write output partially overlaps residual");
  }
  if (!Disjoint(node, u, false) || !Disjoint(node, wl, false) || !Disjoint(node, rl, false)) {
    return Rejected("wide_write output overlaps block_out or logits");
  }
  return {};
}

ggml_tensor* ShortConv(ggml_context* context, ggml_tensor* x, ggml_tensor* taps,
                       std::span<ggml_tensor* const> histories, ggml_tensor* coefficients,
                       float scale, std::uint32_t dynamic_heads, bool residual,
                       ggml_tensor* addend) {
  std::array<ggml_tensor*, GGML_MAX_SRC> tail{};
  std::size_t ntail = 0;
  for (ggml_tensor* h : histories) {
    if (2 + ntail >= GGML_MAX_SRC) return nullptr;
    tail[ntail++] = h;
  }
  if (coefficients != nullptr) {
    if (2 + ntail >= GGML_MAX_SRC) return nullptr;
    tail[ntail++] = coefficients;
  }
  if (addend != nullptr) {
    if (2 + ntail >= GGML_MAX_SRC) return nullptr;
    tail[ntail++] = addend;
  }
  auto* node = CustomWith(context, GGML_TYPE_F32, {x->ne[0], x->ne[1], 1, 1}, {x, taps},
                          std::span<ggml_tensor* const>(tail.data(), ntail), kTagShortConv.data());
  WithInts(node,
           {0, static_cast<std::int32_t>(histories.size()),
            static_cast<std::int32_t>(dynamic_heads), residual ? 1 : 0, addend != nullptr ? 1 : 0});
  return WithFloat(node, 0, scale);
}

ggml_tensor* GatedShortConv(ggml_context* context, ggml_tensor* bcx, ggml_tensor* taps,
                            std::span<ggml_tensor* const> histories, bool save_bx) {
  if (bcx == nullptr || taps == nullptr || histories.empty() ||
      2 + histories.size() > GGML_MAX_SRC || bcx->ne[0] % 3 != 0) {
    return nullptr;
  }
  const std::int64_t width = bcx->ne[0] / 3;
  const std::int64_t total = bcx->ne[1];
  const std::int64_t planes = save_bx ? 2 : 1;
  auto* node = CustomWith(context, GGML_TYPE_F32, {width, total, planes, 1}, {bcx, taps}, histories,
                          kTagGatedShortConv.data());
  return WithInts(node, {static_cast<std::int32_t>(histories.size()), save_bx ? 1 : 0});
}

ggml_tensor* DynamicConv(ggml_context* context, ggml_tensor* v, ggml_tensor* d, ggml_tensor* base,
                         std::uint32_t side, std::uint32_t taps, std::uint32_t group,
                         std::uint32_t seg_rows) {
  if (v == nullptr || d == nullptr || base == nullptr) return nullptr;
  return WithInts(Custom(context, GGML_TYPE_F32, {v->ne[0], v->ne[1], 1, 1}, {v, d, base},
                         kTagDynamicConv.data()),
                  {static_cast<std::int32_t>(side), static_cast<std::int32_t>(taps),
                   static_cast<std::int32_t>(group), static_cast<std::int32_t>(seg_rows)});
}

std::expected<void, KernelFailure> CheckDynamicConv(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kDynamicConv, 3); !checked) return checked;
  const int side = LlmpOpInt(node, 0);
  const int taps = LlmpOpInt(node, 1);
  const int group = LlmpOpInt(node, 2);
  const int seg_rows = LlmpOpInt(node, 3);
  if (side < 0 || side > 1 || taps <= 0 || group <= 0 || seg_rows <= 0) {
    return Rejected("dynamic_conv requires side in {0,1} and positive taps, group, seg_rows");
  }
  const ggml_tensor* v = node->src[0];
  const ggml_tensor* d = node->src[1];
  const ggml_tensor* base = node->src[2];
  if (AnyEmpty({node, v, d, base}) || !AllSane({node, v, d, base}) ||
      !AllCurrent({node, v, d, base})) {
    return Rejected("empty, unmeasurable or stale dynamic_conv");
  }
  const std::int64_t width = v->ne[0];
  const std::int64_t rows = v->ne[1];
  if (!IsF32(v) || !IsF32(d) || !IsF32(base) || !IsF32(node) || !Shaped(v, width, rows, 1) ||
      !Shaped(node, width, rows, 1) || width % group != 0 || rows % seg_rows != 0 ||
      !Shaped(d, 2 * std::int64_t{taps} * (width / group), rows, 1) ||
      !Shaped(base, width, taps, 2) || std::cmp_greater(width, kInt32Max) ||
      std::cmp_greater(rows, kInt32Max) || std::cmp_greater(ggml_nelements(node), kInt32Max)) {
    return Rejected("dynamic_conv expects F32 [W, R], [2*taps*(W/group), R], [W, taps, 2]");
  }
  if (!Packed(v) || !Packed(d) || !Packed(base) || !Packed(node) || !Aligned(v, 4) ||
      !Aligned(d, 4) || !Aligned(base, 4) || !Aligned(node, 4)) {
    return Rejected("dynamic_conv requires packed aligned F32 operands");
  }
  if (!Disjoint(node, v, false) || !Disjoint(node, d, false) || !Disjoint(node, base, false)) {
    return Rejected("dynamic_conv output overlaps an operand");
  }
  return {};
}

std::expected<void, KernelFailure> CheckShortConv(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kShortConv || !Bound(node)) {
    return Rejected("not a bound short_conv node");
  }
  const float scale = LlmpOpFloat(node, 0);
  const int owners = LlmpOpInt(node, 1);
  const int dynamic_heads = LlmpOpInt(node, 2);
  const int residual = LlmpOpInt(node, 3);
  const int has_addend = LlmpOpInt(node, 4);
  if (!std::isfinite(scale) || owners < 1 || owners > 6 || dynamic_heads < 0 ||
      (residual != 0 && residual != 1) || (has_addend != 0 && has_addend != 1)) {
    return Rejected(
        "short_conv requires 1..6 owners, finite scale, valid dynamic_heads/residual/addend");
  }
  const int expected_args = 2 + owners + (dynamic_heads > 0 ? 1 : 0) + (has_addend != 0 ? 1 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kShortConv, expected_args); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* taps = node->src[1];
  if (AnyEmpty({node, x, taps}) || !AllSane({node, x, taps}) || !AllCurrent({node, x, taps})) {
    return Rejected("empty, unmeasurable or stale short_conv");
  }
  const std::int64_t width = x->ne[0];
  const std::int64_t total = x->ne[1];
  const std::int64_t kernel = taps->ne[0];
  const std::int64_t rows_per_owner = total / owners;
  const std::int64_t prefill_tiles = (rows_per_owner + 15) / 16;
  if (!IsF32(x) || !IsF32(taps) || !IsF32(node) || !Shaped(x, width, total, 1) ||
      !Shaped(taps, kernel, width, 1) || !Shaped(node, width, total, 1) || kernel < 2 ||
      kernel > 8 || total % owners != 0 || std::cmp_greater(width, kInt32Max) ||
      std::cmp_greater(total, kInt32Max) || std::cmp_greater(ggml_nelements(node), kInt32Max) ||
      (rows_per_owner > 32 && prefill_tiles * owners > 65535)) {
    return Rejected("short_conv expects F32 [C, O*n], [K, C] with 2 <= K <= 8 and grid.y <= 65535");
  }
  if (!Packed(x) || !Packed(taps) || !Packed(node) || !Aligned(x, 4) || !Aligned(taps, 4) ||
      !Aligned(node, 4)) {
    return Rejected("short_conv requires packed aligned F32 operands");
  }
  if (!Disjoint(node, x, false) || !Disjoint(node, taps, false)) {
    return Rejected("short_conv output overlaps input or taps");
  }
  const ggml_tensor* coeffs = dynamic_heads > 0 ? node->src[2 + owners] : nullptr;
  if (coeffs != nullptr) {
    if (AnyEmpty({coeffs}) || !AllSane({coeffs}) || !AllCurrent({coeffs}) || !IsF32(coeffs) ||
        !Packed(coeffs) || !Aligned(coeffs, 4) || !Shaped(coeffs, kernel, dynamic_heads, total) ||
        width % dynamic_heads != 0 || !Disjoint(node, coeffs, false)) {
      return Rejected("short_conv coefficients must be packed F32 [K, H, T] with C % H == 0");
    }
  }
  const ggml_tensor* addend =
      has_addend != 0 ? node->src[2 + owners + (dynamic_heads > 0 ? 1 : 0)] : nullptr;
  if (addend != nullptr) {
    if (AnyEmpty({addend}) || !AllSane({addend}) || !AllCurrent({addend}) || !IsF32(addend) ||
        !Shaped(addend, width, total, 1) || !Aligned(addend, 4) || addend->nb[0] != sizeof(float) ||
        addend->nb[1] < static_cast<std::size_t>(width) * sizeof(float) ||
        (addend->nb[1] % sizeof(float)) != 0 || !Disjoint(node, addend, false)) {
      return Rejected(
          "short_conv addend must be F32 [C, O*n] with contiguous dim 0 and 4B-aligned dim 1");
    }
  }
  const std::int64_t hist_elems = (kernel - 1) * width;
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* h = node->src[2 + o];
    if (AnyEmpty({h}) || !AllSane({h}) || !AllCurrent({h}) || !IsF32(h) || !Packed(h) ||
        !Aligned(h, 4) || ggml_nelements(h) != hist_elems) {
      return Rejected("short_conv history must be packed F32 of (K-1)*C elements");
    }
    if (!Disjoint(node, h, false) || !Disjoint(x, h, false) || !Disjoint(taps, h, false) ||
        (coeffs != nullptr && !Disjoint(coeffs, h, false)) ||
        (addend != nullptr && !Disjoint(addend, h, false))) {
      return Rejected("short_conv history overlaps another operand");
    }
    for (int prev = 0; prev < o; ++prev) {
      if (!Disjoint(h, node->src[2 + prev], false)) {
        return Rejected("short_conv owner histories must be disjoint");
      }
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckGatedShortConv(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kGatedShortConv || !Bound(node)) {
    return Rejected("not a bound gated_short_conv node");
  }
  const int owners = LlmpOpInt(node, 0);
  const int save_bx = LlmpOpInt(node, 1);
  if (owners < 1 || owners > 6 || (save_bx != 0 && save_bx != 1)) {
    return Rejected("gated_short_conv requires 1..6 owners and save_bx in {0, 1}");
  }
  const int expected_args = 2 + owners;
  if (auto checked = CheckCustom(node, LlmpOp::kGatedShortConv, expected_args); !checked) {
    return checked;
  }
  const ggml_tensor* bcx = node->src[0];
  const ggml_tensor* taps = node->src[1];
  if (AnyEmpty({node, bcx, taps}) || !AllSane({node, bcx, taps}) ||
      !AllCurrent({node, bcx, taps})) {
    return Rejected("empty, unmeasurable or stale gated_short_conv");
  }
  const std::int64_t width3 = bcx->ne[0];
  const std::int64_t total = bcx->ne[1];
  const std::int64_t kernel = taps->ne[0];
  const std::int64_t width = taps->ne[1];
  const std::int64_t planes = save_bx != 0 ? 2 : 1;
  const std::int64_t rows_per_owner = total / owners;
  const std::int64_t prefill_tiles = (rows_per_owner + 15) / 16;
  if (!IsF32(bcx) || !IsF32(taps) || !IsF32(node) || width3 != 3 * width ||
      !Shaped(bcx, width3, total, 1) || !Shaped(taps, kernel, width, 1) ||
      !Shaped(node, width, total, planes) || kernel < 2 || kernel > 8 || total % owners != 0 ||
      std::cmp_greater(width3, kInt32Max) || std::cmp_greater(total, kInt32Max) ||
      std::cmp_greater(ggml_nelements(bcx), kInt32Max) ||
      std::cmp_greater(ggml_nelements(node), kInt32Max) ||
      (rows_per_owner > 32 && prefill_tiles * owners > 65535)) {
    return Rejected(
        "gated_short_conv expects F32 [3*C, O*n], [K, C] with 2 <= K <= 8 and grid.y <= 65535");
  }
  if (!Packed(bcx) || !Packed(taps) || !Packed(node) || !Aligned(bcx, 4) || !Aligned(taps, 4) ||
      !Aligned(node, 4)) {
    return Rejected("gated_short_conv requires packed aligned F32 operands");
  }
  if (!Disjoint(node, bcx, false) || !Disjoint(node, taps, false)) {
    return Rejected("gated_short_conv output overlaps input or taps");
  }
  const std::int64_t hist_elems = (kernel - 1) * width;
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* h = node->src[2 + o];
    if (AnyEmpty({h}) || !AllSane({h}) || !AllCurrent({h}) || !IsF32(h) || !Packed(h) ||
        !Aligned(h, 4) || ggml_nelements(h) != hist_elems) {
      return Rejected("gated_short_conv history must be packed F32 of (K-1)*C elements");
    }
    if (!Disjoint(node, h, false) || !Disjoint(bcx, h, false) || !Disjoint(taps, h, false)) {
      return Rejected("gated_short_conv history overlaps another operand");
    }
    for (int prev = 0; prev < o; ++prev) {
      if (!Disjoint(h, node->src[2 + prev], false)) {
        return Rejected("gated_short_conv owner histories must be disjoint");
      }
    }
  }
  return {};
}

std::expected<ShortConvKvPrepSpec, KernelFailure> ParseShortConvKvPrep(
    std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() < 2 || nodes.size() > kShortConvKvPrepMaxNodes) {
    return std::unexpected(Rejected("short_conv_kv_prep requires 2..16 nodes").error());
  }
  for (const ggml_tensor* n : nodes) {
    if (n == nullptr) return std::unexpected(Rejected("null short_conv_kv_prep node").error());
  }

  auto root_and_offset = [](const ggml_tensor* t) -> std::pair<const ggml_tensor*, std::size_t> {
    std::size_t off = 0;
    while (t != nullptr && t->view_src != nullptr) {
      off += t->view_offs;
      t = t->view_src;
    }
    return {t, off};
  };

  ShortConvKvPrepSpec spec{};
  std::size_t idx = 0;
  // 1 or 2 leading llmp.short_conv nodes.
  while (idx < nodes.size() && spec.sides < static_cast<int>(kShortConvKvPrepMaxSides) &&
         LlmpOpOf(nodes[idx]) == LlmpOp::kShortConv) {
    const ggml_tensor* conv = nodes[idx++];
    const float scale = LlmpOpFloat(conv, 0);
    const int owners = LlmpOpInt(conv, 1);
    const int dynamic_heads = LlmpOpInt(conv, 2);
    const int residual = LlmpOpInt(conv, 3);
    const int has_addend = LlmpOpInt(conv, 4);
    if (!std::isfinite(scale) || owners < 1 ||
        owners > static_cast<int>(kShortConvKvPrepMaxOwners) || dynamic_heads < 0 ||
        (residual != 0 && residual != 1) || has_addend != 0) {
      return std::unexpected(
          Rejected("short_conv_kv_prep requires 1..6 owners, no addend, finite scale").error());
    }
    const int expected_args = 2 + owners + (dynamic_heads > 0 ? 1 : 0);
    if (conv->op != GGML_OP_CUSTOM || conv->src[expected_args - 1] == nullptr) {
      return std::unexpected(Rejected("short_conv_kv_prep malformed short_conv args").error());
    }
    const ggml_tensor* x = conv->src[0];
    const ggml_tensor* taps = conv->src[1];
    if (x == nullptr || taps == nullptr || AnyEmpty({conv, x, taps}) || !AllSane({conv, x, taps}) ||
        !IsF32(conv) || !IsF32(x) || !IsF32(taps) || !Packed(conv) || !Packed(x) || !Packed(taps)) {
      return std::unexpected(Rejected("short_conv_kv_prep requires packed F32 x/taps/out").error());
    }
    const std::int64_t width = x->ne[0];
    const std::int64_t total = x->ne[1];
    const std::int64_t kernel = taps->ne[0];
    if (width <= 0 || total <= 0 || total % owners != 0 || x->ne[2] != 1 || x->ne[3] != 1 ||
        !Shaped(conv, width, total, 1) || !Shaped(taps, kernel, width, 1) || kernel < 2 ||
        kernel > 8) {
      return std::unexpected(Rejected("short_conv_kv_prep unsupported short_conv shape").error());
    }
    const std::int64_t n = total / owners;
    if (n <= 0 || n > 32) {
      return std::unexpected(Rejected("short_conv_kv_prep requires 1 <= n <= 32").error());
    }
    const ggml_tensor* coeffs = dynamic_heads > 0 ? conv->src[2 + owners] : nullptr;
    if (dynamic_heads > 0) {
      if (coeffs == nullptr || AnyEmpty({coeffs}) || !AllSane({coeffs}) || !IsF32(coeffs) ||
          !Packed(coeffs) || !Shaped(coeffs, kernel, dynamic_heads, total) ||
          width % dynamic_heads != 0) {
        return std::unexpected(Rejected("short_conv_kv_prep invalid dynamic coeffs").error());
      }
    }
    const std::int64_t hist_elems = (kernel - 1) * width;
    ShortConvKvPrepSide& side = spec.side[static_cast<std::size_t>(spec.sides++)];
    side.conv = conv;
    side.x = x;
    side.taps = taps;
    side.coeffs = coeffs;
    side.width = static_cast<int>(width);
    side.n = static_cast<int>(n);
    side.owners = owners;
    side.kernel = static_cast<int>(kernel);
    side.heads = dynamic_heads > 0 ? dynamic_heads : 1;
    side.head_dim = static_cast<int>(width) / side.heads;
    side.scale = scale;
    side.dynamic = dynamic_heads > 0;
    side.residual = residual != 0;
    for (int o = 0; o < owners; ++o) {
      const ggml_tensor* h = conv->src[2 + o];
      if (h == nullptr || AnyEmpty({h}) || !AllSane({h}) || !IsF32(h) || !Packed(h) ||
          ggml_nelements(h) != hist_elems) {
        return std::unexpected(Rejected("short_conv_kv_prep invalid history tensor").error());
      }
      side.hists[static_cast<std::size_t>(o)] = h;
    }
  }
  if (spec.sides == 0) {
    return std::unexpected(Rejected("short_conv_kv_prep requires at least one short_conv").error());
  }

  // Optional post-ops (llmp.l2_clip or ggml.rms_norm), at most one per side, in any order.
  while (idx < nodes.size()) {
    const ggml_tensor* n = nodes[idx];
    const bool is_clip = LlmpOpOf(n) == LlmpOp::kL2Clip;
    const bool is_rms = n->op == GGML_OP_RMS_NORM;
    if (!is_clip && !is_rms) break;
    const ggml_tensor* src = n->src[0];
    if (src == nullptr || AnyEmpty({n, src}) || !AllSane({n, src}) || !IsF32(n) || !IsF32(src) ||
        !Packed(n) || !Packed(src) || !ggml_are_same_shape(n, src) || n->ne[3] != 1) {
      return std::unexpected(Rejected("short_conv_kv_prep post-op must be packed F32").error());
    }
    const auto [src_root, src_off] = root_and_offset(src);
    if (src_off != 0) {
      return std::unexpected(Rejected("short_conv_kv_prep post-op view offset must be 0").error());
    }
    int matched_side = -1;
    for (int s = 0; s < spec.sides; ++s) {
      if (spec.side[static_cast<std::size_t>(s)].conv == src_root) {
        matched_side = s;
        break;
      }
    }
    if (matched_side < 0) {
      return std::unexpected(
          Rejected("short_conv_kv_prep post-op does not consume a matched short_conv").error());
    }
    ShortConvKvPrepSide& side = spec.side[static_cast<std::size_t>(matched_side)];
    if (side.post != nullptr) {
      return std::unexpected(Rejected("short_conv_kv_prep duplicate post-op for side").error());
    }
    const std::int64_t head_dim = n->ne[0];
    const std::int64_t heads = n->ne[1];
    const std::int64_t total_rows = n->ne[2];
    if (head_dim <= 0 || head_dim > 512 || heads <= 0 ||
        head_dim * heads != static_cast<std::int64_t>(side.width) ||
        total_rows != static_cast<std::int64_t>(side.owners) * side.n) {
      return std::unexpected(
          Rejected("short_conv_kv_prep post-op shape incompatible with short_conv").error());
    }
    if (side.dynamic && heads != side.heads) {
      return std::unexpected(
          Rejected("short_conv_kv_prep dynamic heads mismatch post-op heads").error());
    }
    if (is_clip) {
      const float threshold = LlmpOpFloat(n, 0);
      const float eps = LlmpOpFloat(n, 1);
      if (!std::isfinite(threshold) || threshold <= 0.0F || !std::isfinite(eps) || eps < 0.0F) {
        return std::unexpected(Rejected("short_conv_kv_prep invalid l2_clip params").error());
      }
      side.post_kind = ShortConvPostKind::kL2Clip;
      side.post_threshold = threshold;
      side.post_eps = eps;
    } else {
      float eps = 0.0F;
      std::memcpy(&eps, n->op_params, sizeof(float));
      if (!std::isfinite(eps) || eps < 0.0F) {
        return std::unexpected(Rejected("short_conv_kv_prep invalid rms_norm eps").error());
      }
      side.post_kind = ShortConvPostKind::kRmsNorm;
      side.post_eps = eps;
    }
    side.post = n;
    side.heads = static_cast<int>(heads);
    side.head_dim = static_cast<int>(head_dim);
    ++idx;
  }

  // If a side has no post-op, ensure head_dim <= 512 by splitting width into chunks if needed.
  for (int s = 0; s < spec.sides; ++s) {
    ShortConvKvPrepSide& side = spec.side[static_cast<std::size_t>(s)];
    if (side.post == nullptr && side.head_dim > 512) {
      if (!side.dynamic && side.width % 128 == 0) {
        side.head_dim = 128;
        side.heads = side.width / 128;
      } else {
        return std::unexpected(
            Rejected("short_conv_kv_prep head_dim exceeds 512 without post-op").error());
      }
    }
  }

  // Remaining nodes must be the exact set of GGML_OP_SET_ROWS stores for all (side, owner) pairs.
  int expected_stores = 0;
  for (int s = 0; s < spec.sides; ++s) {
    expected_stores += spec.side[static_cast<std::size_t>(s)].owners;
  }
  if (static_cast<int>(nodes.size() - idx) != expected_stores) {
    return std::unexpected(
        Rejected("short_conv_kv_prep store count does not match total owners").error());
  }

  for (; idx < nodes.size(); ++idx) {
    const ggml_tensor* sr = nodes[idx];
    if (sr->op != GGML_OP_SET_ROWS || sr->src[0] == nullptr || sr->src[1] == nullptr) {
      return std::unexpected(Rejected("short_conv_kv_prep trailing node must be set_rows").error());
    }
    const ggml_tensor* vals = sr->src[0];
    const ggml_tensor* ids = sr->src[1];
    if (AnyEmpty({sr, vals, ids}) || !AllSane({sr, vals, ids}) || !IsF32(vals) || !Packed(vals) ||
        vals->ne[2] != 1 || vals->ne[3] != 1 || sr->ne[2] != 1 || sr->ne[3] != 1) {
      return std::unexpected(
          Rejected("short_conv_kv_prep set_rows requires 2D packed F32 values").error());
    }
    if (sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32) {
      return std::unexpected(Rejected("short_conv_kv_prep cache must be F16 or F32").error());
    }
    const std::size_t dst_elem = sr->type == GGML_TYPE_F32 ? sizeof(float) : sizeof(ggml_fp16_t);
    if (sr->nb[0] != dst_elem || sr->nb[1] % dst_elem != 0) {
      return std::unexpected(Rejected("short_conv_kv_prep cache row must be contiguous").error());
    }
    if (ids->type != GGML_TYPE_I32 && ids->type != GGML_TYPE_I64) {
      return std::unexpected(Rejected("short_conv_kv_prep ids must be I32 or I64").error());
    }
    const std::size_t ids_elem =
        ids->type == GGML_TYPE_I32 ? sizeof(std::int32_t) : sizeof(std::int64_t);
    if (ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != ids_elem) {
      return std::unexpected(Rejected("short_conv_kv_prep ids must be 1D contiguous").error());
    }

    const auto [val_root, val_off] = root_and_offset(vals);
    int matched_side = -1;
    for (int s = 0; s < spec.sides; ++s) {
      const ShortConvKvPrepSide& side = spec.side[static_cast<std::size_t>(s)];
      const ggml_tensor* expected_src = side.post != nullptr ? side.post : side.conv;
      if (val_root == expected_src) {
        matched_side = s;
        break;
      }
    }
    if (matched_side < 0) {
      return std::unexpected(
          Rejected("short_conv_kv_prep set_rows values do not come from matched side").error());
    }
    ShortConvKvPrepSide& side = spec.side[static_cast<std::size_t>(matched_side)];
    if (vals->ne[0] != side.width || vals->ne[1] != side.n || sr->ne[0] != side.width ||
        ids->ne[0] != side.n) {
      return std::unexpected(Rejected("short_conv_kv_prep set_rows shape mismatch").error());
    }
    const std::size_t owner_bytes =
        static_cast<std::size_t>(side.n) * static_cast<std::size_t>(side.width) * sizeof(float);
    if (val_off % owner_bytes != 0) {
      return std::unexpected(
          Rejected("short_conv_kv_prep set_rows value offset not owner-aligned").error());
    }
    const std::size_t owner = val_off / owner_bytes;
    if (owner >= static_cast<std::size_t>(side.owners) || side.caches[owner] != nullptr) {
      return std::unexpected(
          Rejected("short_conv_kv_prep invalid or duplicate owner store").error());
    }
    const bool dst_f32 = sr->type == GGML_TYPE_F32;
    const bool ids_i32 = ids->type == GGML_TYPE_I32;
    bool first_store = true;
    for (int o = 0; o < side.owners; ++o) {
      if (side.caches[static_cast<std::size_t>(o)] != nullptr) {
        first_store = false;
        break;
      }
    }
    if (first_store) {
      side.dst_f32 = dst_f32;
      side.ids_i32 = ids_i32;
    } else if (side.dst_f32 != dst_f32 || side.ids_i32 != ids_i32) {
      return std::unexpected(
          Rejected("short_conv_kv_prep owner stores must share cache and id types").error());
    }
    side.caches[owner] = sr;
    side.ids[owner] = ids;
  }

  for (int s = 0; s < spec.sides; ++s) {
    const ShortConvKvPrepSide& side = spec.side[static_cast<std::size_t>(s)];
    for (int o = 0; o < side.owners; ++o) {
      if (side.caches[static_cast<std::size_t>(o)] == nullptr) {
        return std::unexpected(Rejected("short_conv_kv_prep missing owner store").error());
      }
    }
  }
  return spec;
}

std::expected<void, KernelFailure> CheckShortConvKvPrep(std::span<const ggml_tensor* const> nodes) {
  auto parsed = ParseShortConvKvPrep(nodes);
  if (!parsed) return std::unexpected(parsed.error());
  const ShortConvKvPrepSpec& spec = *parsed;

  // Collect all read-only inputs and all mutable outputs (histories + caches) across all sides.
  std::vector<const ggml_tensor*> inputs;
  std::vector<const ggml_tensor*> outputs;
  inputs.reserve(16);
  outputs.reserve(24);
  for (int s = 0; s < spec.sides; ++s) {
    const ShortConvKvPrepSide& side = spec.side[static_cast<std::size_t>(s)];
    if (!AllCurrent({side.x, side.taps}) || !Aligned(side.x, 4) || !Aligned(side.taps, 4)) {
      return Rejected("short_conv_kv_prep stale or unaligned x/taps");
    }
    inputs.push_back(side.x);
    inputs.push_back(side.taps);
    if (side.coeffs != nullptr) {
      if (!AllCurrent({side.coeffs}) || !Aligned(side.coeffs, 4)) {
        return Rejected("short_conv_kv_prep stale or unaligned coeffs");
      }
      inputs.push_back(side.coeffs);
    }
    const std::size_t dst_align = side.dst_f32 ? 4 : 2;
    const std::size_t id_align = side.ids_i32 ? 4 : 8;
    for (int o = 0; o < side.owners; ++o) {
      const ggml_tensor* h = side.hists[static_cast<std::size_t>(o)];
      const ggml_tensor* c = side.caches[static_cast<std::size_t>(o)];
      const ggml_tensor* id = side.ids[static_cast<std::size_t>(o)];
      if (!AllCurrent({h, c, id}) || !Aligned(h, 4) || !Aligned(c, dst_align) ||
          !Aligned(id, id_align)) {
        return Rejected("short_conv_kv_prep stale or unaligned history/cache/ids");
      }
      inputs.push_back(id);
      outputs.push_back(h);
      outputs.push_back(c);
    }
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    for (std::size_t j = i + 1; j < outputs.size(); ++j) {
      if (!Disjoint(outputs[i], outputs[j], false)) {
        return Rejected("short_conv_kv_prep outputs (histories/caches) overlap");
      }
    }
    for (const ggml_tensor* in : inputs) {
      if (!Disjoint(outputs[i], in, false)) {
        return Rejected("short_conv_kv_prep output overlaps input");
      }
    }
  }
  return {};
}

ggml_tensor* BiasedAttn(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                        ggml_tensor* mask, ggml_tensor* rel_table, ggml_tensor* q_pos,
                        ggml_tensor* cell_pos, ggml_tensor* row_sinks, float scale,
                        ggml_tensor* rel_proj) {
  auto* node = CustomPresent(context, GGML_TYPE_F32, {v->ne[0], q->ne[2], q->ne[1], 1},
                             {q, k, v, mask, rel_table, q_pos, cell_pos, row_sinks, rel_proj},
                             kTagBiasedAttn.data());
  const int flags = (rel_table != nullptr ? 1 : 0) | (row_sinks != nullptr ? 2 : 0) |
                    (rel_proj != nullptr ? 4 : 0);
  WithInts(node, {0, flags});
  return WithFloat(node, 0, scale);
}

ggml_tensor* StatelessAttn(ggml_context* context, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                           ggml_tensor* bounds, float scale, float softcap, std::uint32_t window,
                           bool bidirectional) {
  ggml_tensor* node = Custom(context, GGML_TYPE_F32, {v->ne[0], q->ne[1], q->ne[2], 1},
                             {q, k, v, bounds}, kTagStatelessAttn.data());
  WithInts(node, {0, 0, static_cast<int>(window), bidirectional ? 1 : 0});
  WithFloat(node, 0, scale);
  return WithFloat(node, 1, softcap);
}

std::expected<void, KernelFailure> CheckStatelessAttn(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kStatelessAttn || !Bound(node)) {
    return Rejected("not a bound stateless attention node");
  }
  if (auto checked = CheckCustom(node, LlmpOp::kStatelessAttn, 4); !checked) return checked;
  const float scale = LlmpOpFloat(node, 0);
  const float softcap = LlmpOpFloat(node, 1);
  const int window = LlmpOpInt(node, 2);
  const int bidirectional = LlmpOpInt(node, 3);
  if (!std::isfinite(scale) || !(scale > 0.0F) || !std::isfinite(softcap) || softcap < 0.0F ||
      window < 0 || (bidirectional != 0 && bidirectional != 1)) {
    return Rejected("stateless attention parameters out of range");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* bounds = node->src[3];
  auto check_f32 = [&](const ggml_tensor* t) -> bool {
    if (!IsF32(t) || AnyEmpty({t}) || !AllSane({t}) || !AllCurrent({t}) ||
        !Aligned(t, sizeof(float))) {
      return false;
    }
    for (const auto nb : t->nb) {
      if (nb % sizeof(float) != 0) return false;
    }
    return Disjoint(node, t, false);
  };
  if (AnyEmpty({node}) || !AllSane({node}) || !AllCurrent({node}) || !IsF32(node) ||
      !Packed(node) || !Aligned(node, sizeof(float))) {
    return Rejected("stateless attention output must be packed F32");
  }
  if (!check_f32(q) || !check_f32(k) || !check_f32(v)) {
    return Rejected("stateless attention Q, K, V must be element-aligned F32");
  }
  if (bounds->type != GGML_TYPE_I32 || AnyEmpty({bounds}) || !AllSane({bounds}) ||
      !AllCurrent({bounds}) || !Packed(bounds) || !Aligned(bounds, sizeof(std::int32_t)) ||
      !Disjoint(node, bounds, false)) {
    return Rejected("stateless attention bounds must be packed I32");
  }
  const std::int64_t kd = q->ne[0];
  const std::int64_t heads = q->ne[1];
  const std::int64_t total_rows = q->ne[2];
  const std::int64_t kv_heads = k->ne[1];
  const std::int64_t vd = v->ne[0];
  if (kd <= 0 || vd <= 0 || heads <= 0 || kv_heads <= 0 || total_rows <= 0 ||
      heads % kv_heads != 0 || q->ne[3] != 1 || k->ne[0] != kd || k->ne[2] != total_rows ||
      k->ne[3] != 1 || v->ne[1] != kv_heads || v->ne[2] != total_rows || v->ne[3] != 1 ||
      bounds->ne[0] != 2 || bounds->ne[1] != total_rows || bounds->ne[2] != 1 ||
      bounds->ne[3] != 1 || node->ne[0] != vd || node->ne[1] != heads ||
      node->ne[2] != total_rows || node->ne[3] != 1) {
    return Rejected("stateless attention tensor shapes disagree");
  }
  if (std::cmp_greater(total_rows, kInt32Max / static_cast<std::uint64_t>(heads)) ||
      std::cmp_greater(kd, kInt32Max) || std::cmp_greater(vd, kInt32Max)) {
    return Rejected("stateless attention dimensions exceed 32-bit kernel indexing");
  }
  return {};
}

std::expected<void, KernelFailure> CheckBiasedAttn(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kBiasedAttn || !Bound(node)) {
    return Rejected("not a bound biased attention node");
  }
  const float scale = LlmpOpFloat(node, 0);
  const int flags = LlmpOpInt(node, 1);
  if (!std::isfinite(scale) || !(scale > 0.0F) || (flags & ~7) != 0 || (flags & 3) == 0 ||
      ((flags & 4) != 0 && (flags & 1) == 0)) {
    return Rejected("biased attention requires finite positive scale and valid rel/sink flags");
  }
  const bool has_rel = (flags & 1) != 0;
  const bool has_sinks = (flags & 2) != 0;
  const bool has_rel_proj = (flags & 4) != 0;
  const int arguments = 4 + (has_rel ? 3 : 0) + (has_sinks ? 1 : 0) + (has_rel_proj ? 1 : 0);
  if (auto checked = CheckCustom(node, LlmpOp::kBiasedAttn, arguments); !checked) return checked;

  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  int idx = 4;
  const ggml_tensor* rel_table = has_rel ? node->src[idx++] : nullptr;
  const ggml_tensor* q_pos = has_rel ? node->src[idx++] : nullptr;
  const ggml_tensor* cell_pos = has_rel ? node->src[idx++] : nullptr;
  const ggml_tensor* row_sinks = has_sinks ? node->src[idx++] : nullptr;
  const ggml_tensor* rel_proj = has_rel_proj ? node->src[idx++] : nullptr;

  auto check_tensor = [&](const ggml_tensor* t, std::size_t elem_sz) -> bool {
    if (AnyEmpty({t}) || !AllSane({t}) || !AllCurrent({t}) || !Aligned(t, elem_sz)) return false;
    for (const auto nb : t->nb) {
      if (nb % elem_sz != 0) return false;
    }
    return Disjoint(node, t, false);
  };

  if (AnyEmpty({node}) || !AllSane({node}) || !AllCurrent({node}) || !IsF32(node) ||
      !Packed(node) || !Aligned(node, sizeof(float))) {
    return Rejected("biased attention output must be packed F32");
  }
  if (!IsF32(q) || !check_tensor(q, sizeof(float))) {
    return Rejected("biased attention Q must be element-aligned F32");
  }
  if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) || v->type != k->type) {
    return Rejected("biased attention K and V must match in F16 or F32");
  }
  const std::size_t kv_sz = k->type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float);
  if (!check_tensor(k, kv_sz) || !check_tensor(v, kv_sz)) {
    return Rejected("biased attention K and V must be element-aligned");
  }
  if (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) {
    return Rejected("biased attention mask must be F16 or F32");
  }
  const std::size_t m_sz = mask->type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float);
  if (!check_tensor(mask, m_sz)) {
    return Rejected("biased attention mask must be element-aligned");
  }

  const std::int64_t dim = q->ne[0];
  const std::int64_t rows = q->ne[1];
  const std::int64_t heads = q->ne[2];
  const std::int64_t cells = k->ne[1];
  const std::int64_t kv_heads = k->ne[2];
  const std::int64_t vdim = v->ne[0];
  if (dim < 1 || dim > 512 || vdim < 1 || vdim > 512 || rows < 1 || rows > 65535 || heads < 1 ||
      heads > 65535 || cells < 1 || cells > INT32_MAX || kv_heads < 1 || heads % kv_heads != 0 ||
      q->ne[3] != 1 || k->ne[0] != dim || k->ne[3] != 1 || v->ne[1] != cells ||
      v->ne[2] != kv_heads || v->ne[3] != 1 || mask->ne[0] != cells || mask->ne[1] < rows ||
      mask->ne[2] != 1 || mask->ne[3] != 1 || !Shaped(node, vdim, heads, rows)) {
    return Rejected("biased attention operand shapes outside contract");
  }
  if (has_rel) {
    if (!IsF32(rel_table) || !check_tensor(rel_table, sizeof(float)) || rel_table->ne[0] < 1 ||
        rel_table->ne[0] > INT32_MAX || rel_table->ne[1] != heads || rel_table->ne[2] != rows ||
        rel_table->ne[3] != 1) {
      return Rejected("biased attention rel_table must be F32 [1..INT32_MAX, H, R]");
    }
    if (q_pos->type != GGML_TYPE_I32 || !check_tensor(q_pos, sizeof(std::int32_t)) ||
        !Shaped(q_pos, rows, 1, 1)) {
      return Rejected("biased attention q_pos must be I32 [R]");
    }
    if (cell_pos->type != GGML_TYPE_I32 || !check_tensor(cell_pos, sizeof(std::int32_t)) ||
        !Shaped(cell_pos, cells, 1, 1)) {
      return Rejected("biased attention cell_pos must be I32 [C]");
    }
    if (has_rel_proj) {
      if (!IsF32(rel_proj) || !check_tensor(rel_proj, sizeof(float)) ||
          rel_proj->ne[0] != rel_table->ne[0] || rel_proj->ne[0] > 256 || rel_proj->ne[1] < 1 ||
          rel_proj->ne[1] > INT32_MAX || rel_proj->ne[2] != 1 || rel_proj->ne[3] != 1) {
        return Rejected("biased attention rel_proj must be F32 [Dr<=256, 1..INT32_MAX]");
      }
    }
  }
  if (has_sinks) {
    if (!IsF32(row_sinks) || !check_tensor(row_sinks, sizeof(float)) ||
        !Shaped(row_sinks, heads, rows, 1)) {
      return Rejected("biased attention row_sinks must be F32 [H, R]");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckOwnerBiasedAttn(std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() < 3 || nodes.size() > 7 || (nodes.size() % 2) == 0) {
    return Rejected("grouped biased attention expects 2..4 owners and their dim-1 concats");
  }
  const std::size_t owners = (nodes.size() + 1) / 2;
  const ggml_tensor* out = nodes.back();
  if (out == nullptr || out->op != GGML_OP_CONCAT || !Bound(out) || AnyEmpty({out}) ||
      !AllSane({out}) || !AllCurrent({out}) || !IsF32(out) || !Packed(out) || !Aligned(out, 16)) {
    return Rejected("grouped biased attention output must be a 16-aligned packed F32 concat");
  }
  std::array<const ggml_tensor*, 4> want{};
  auto unwrap_reshape = [](const ggml_tensor* t) -> const ggml_tensor* {
    if (t == nullptr || t->op != GGML_OP_RESHAPE || t->view_offs != 0 || !ggml_is_contiguous(t)) {
      return nullptr;
    }
    const ggml_tensor* src = t->src[0];
    return (src != nullptr && LlmpOpOf(src) == LlmpOp::kBiasedAttn) ? src : nullptr;
  };
  const ggml_tensor* cur = out;
  for (std::size_t o = owners - 1; o >= 1; --o) {
    if (cur == nullptr || cur->op != GGML_OP_CONCAT || cur->op_params[0] != 1) {
      return Rejected("grouped biased attention requires a left-folded dim-1 concat chain");
    }
    want[o] = unwrap_reshape(cur->src[1]);
    if (want[o] == nullptr) {
      return Rejected("grouped biased attention concat rhs must reshape a biased attention node");
    }
    cur = cur->src[0];
  }
  want[0] = unwrap_reshape(cur);
  if (want[0] == nullptr) {
    return Rejected("grouped biased attention concat lhs must reshape a biased attention node");
  }
  // Verify every node in `nodes` is either one of want[0..owners-1] or one of
  // the owners-1 concats, with no duplicates.
  std::size_t seen_mask = 0;
  std::size_t concat_count = 0;
  for (const ggml_tensor* n : nodes) {
    if (n == nullptr) return Rejected("null node in grouped biased attention");
    if (n->op == GGML_OP_CONCAT) {
      ++concat_count;
      continue;
    }
    bool matched = false;
    for (std::size_t o = 0; o < owners; ++o) {
      if (n == want[o] && (seen_mask & (std::size_t{1} << o)) == 0) {
        seen_mask |= (std::size_t{1} << o);
        matched = true;
        break;
      }
    }
    if (!matched) {
      return Rejected("unexpected node in grouped biased attention step");
    }
  }
  if (concat_count != owners - 1 || seen_mask != ((std::size_t{1} << owners) - 1)) {
    return Rejected("grouped biased attention node set does not match its concat chain");
  }

  const float scale0 = LlmpOpFloat(want[0], 0);
  const int flags0 = LlmpOpInt(want[0], 1);
  const std::int64_t seg_rows = want[0]->src[0]->ne[1];
  const std::int64_t heads = want[0]->src[0]->ne[2];
  const std::int64_t kv_heads = want[0]->src[1]->ne[2];
  const ggml_type kv_type = want[0]->src[1]->type;
  const ggml_type mask_type = want[0]->src[3]->type;
  if (seg_rows * static_cast<std::int64_t>(owners) > 16 ||
      !Shaped(out, 128 * heads, seg_rows * static_cast<std::int64_t>(owners), 1)) {
    return Rejected("grouped biased attention output shape or row count outside decode contract");
  }
  const std::size_t kv_sz = kv_type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float);
  constexpr std::size_t kv_vec_align = 16;
  const std::size_t m_sz = mask_type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float);
  const bool has_rel = (flags0 & 1) != 0;
  const bool has_sinks = (flags0 & 2) != 0;
  const bool has_rel_proj = (flags0 & 4) != 0;
  const ggml_tensor* rel_proj0 = nullptr;
  for (std::size_t o = 0; o < owners; ++o) {
    const ggml_tensor* w = want[o];
    if (auto checked = CheckBiasedAttn(w); !checked) return checked;
    if (LlmpOpFloat(w, 0) != scale0 || LlmpOpInt(w, 1) != flags0) {
      return Rejected("grouped biased attention owners must share scale and flags");
    }
    const ggml_tensor* q = w->src[0];
    const ggml_tensor* k = w->src[1];
    const ggml_tensor* v = w->src[2];
    const ggml_tensor* mask = w->src[3];
    if (q->ne[0] != 128 || v->ne[0] != 128 || q->ne[1] != seg_rows || q->ne[2] != heads ||
        k->ne[2] != kv_heads || k->type != kv_type || v->type != kv_type ||
        mask->type != mask_type) {
      return Rejected(
          "grouped biased attention owners must match D=Dv=128, rows, heads, and types");
    }
    if (q->nb[0] != sizeof(float) || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || !Aligned(q, 16) ||
        k->nb[0] != kv_sz || k->nb[1] % kv_vec_align != 0 || k->nb[2] % kv_vec_align != 0 ||
        !Aligned(k, kv_vec_align) || v->nb[0] != kv_sz || v->nb[1] % kv_vec_align != 0 ||
        v->nb[2] % kv_vec_align != 0 || !Aligned(v, kv_vec_align) || mask->nb[0] != m_sz) {
      return Rejected("grouped biased attention operands must satisfy FastDecode128 alignment");
    }
    if (!Disjoint(out, q, false) || !Disjoint(out, k, false) || !Disjoint(out, v, false) ||
        !Disjoint(out, mask, false)) {
      return Rejected("grouped biased attention output overlaps an input");
    }
    int idx = 4;
    if (has_rel) {
      const ggml_tensor* rt = w->src[idx++];
      const ggml_tensor* qp = w->src[idx++];
      const ggml_tensor* cp = w->src[idx++];
      if (rt->ne[0] != want[0]->src[4]->ne[0] || !Disjoint(out, rt, false) ||
          !Disjoint(out, qp, false) || !Disjoint(out, cp, false)) {
        return Rejected("grouped biased attention rel operands mismatch or overlap output");
      }
    }
    if (has_sinks) {
      const ggml_tensor* rs = w->src[idx++];
      if (!Disjoint(out, rs, false)) {
        return Rejected("grouped biased attention row_sinks overlaps output");
      }
    }
    if (has_rel_proj) {
      const ggml_tensor* rp = w->src[idx++];
      if (o == 0) {
        rel_proj0 = rp;
      } else if (rp->data != rel_proj0->data || rp->ne[0] != rel_proj0->ne[0] ||
                 rp->ne[1] != rel_proj0->ne[1] || rp->nb[0] != rel_proj0->nb[0] ||
                 rp->nb[1] != rel_proj0->nb[1]) {
        return Rejected("grouped biased attention owners must share rel_proj");
      }
      if (!Disjoint(out, rp, false)) {
        return Rejected("grouped biased attention rel_proj overlaps output");
      }
    }
  }
  return {};
}

ggml_tensor* VisibleTopK(ggml_context* context, ggml_tensor* scores, ggml_tensor* counts,
                         std::int64_t top) {
  return Custom(context, GGML_TYPE_I32, {top, scores->ne[1], 1, 1}, {scores, counts},
                kTagVisibleTopK.data());
}

ggml_tensor* SelectedMask(ggml_context* context, ggml_tensor* raw, ggml_tensor* ids,
                          std::int64_t raw_cells, std::int64_t cells) {
  return WithInts(Custom(context, GGML_TYPE_F16, {raw_cells + cells, raw->ne[1], 1, 1}, {raw, ids},
                         kTagSelectedMask.data()),
                  {raw_cells});
}

std::expected<void, KernelFailure> CheckVisibleTopK(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kVisibleTopK, 2); !checked) return checked;
  const ggml_tensor* scores = node->src[0];
  const ggml_tensor* counts = node->src[1];
  if (AnyEmpty({node, scores, counts}) || !AllSane({node, scores, counts}) ||
      !AllCurrent({node, scores, counts}))
    return Rejected("empty, unmeasurable or stale selection");
  const auto cells = scores->ne[0];
  const auto rows = scores->ne[1];
  const auto top = node->ne[0];
  if (!IsF32(scores) || scores->ne[2] != 1 || scores->ne[3] != 1 || counts->type != GGML_TYPE_I32 ||
      !Shaped(counts, rows, 1, 1) || node->type != GGML_TYPE_I32 || !Packed(node) ||
      !Shaped(node, top, rows, 1) || top > 65536 || cells > std::int64_t{INT32_MAX} / 4 ||
      rows > std::int64_t{INT32_MAX} / top || !Aligned(scores, 4) || scores->nb[0] % 4 ||
      scores->nb[1] % 4 || !Aligned(counts, 4) || counts->nb[0] % 4 || !Aligned(node, 4)) {
    return Rejected("F32 [C,T], I32 [T] into I32 [top,T], top<=65536 and bounded radix extents");
  }
  if (!Disjoint(node, scores, false) || !Disjoint(node, counts, false))
    return Rejected("a selection output overlapping an operand");
  return {};
}

std::expected<void, KernelFailure> CheckStableTopK(const ggml_tensor* node) {
  if (auto checked = CheckTopK(node); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  if (node->ne[0] > 65536 || x->ne[0] > std::int64_t{INT32_MAX} / 4 ||
      ggml_nrows(x) > std::int64_t{INT32_MAX} / node->ne[0])
    return Rejected("top_k of at most 65,536 a row within the radix select's extents");
  return {};
}

std::expected<void, KernelFailure> CheckSelectedMask(const ggml_tensor* node) {
  if (auto checked = CheckCustom(node, LlmpOp::kSelectedMask, 2); !checked) return checked;
  const ggml_tensor* raw = node->src[0];
  const ggml_tensor* ids = node->src[1];
  if (AnyEmpty({node, raw, ids}) || !AllSane({node, raw, ids}) || !AllCurrent({node, raw, ids}))
    return Rejected("empty, unmeasurable or stale selected mask");
  const auto raw_cells = LlmpOpInt(node, 0);
  const auto width = node->ne[0];
  const auto rows = node->ne[1];
  if (raw->type != GGML_TYPE_F16 || !Shaped(raw, raw->ne[0], rows, 1) ||
      ids->type != GGML_TYPE_I32 || !Shaped(ids, ids->ne[0], rows, 1) ||
      node->type != GGML_TYPE_F16 || !Packed(node) || !Shaped(node, width, rows, 1) ||
      raw_cells < raw->ne[0] || width <= raw_cells || width > std::int64_t{65535} * 4096 ||
      rows > std::int64_t{INT32_MAX} / width || ids->ne[0] > std::int64_t{INT32_MAX} / 4 ||
      !Aligned(raw, 2) || raw->nb[0] % 2 || raw->nb[1] % 2 || !Aligned(ids, 4) || ids->nb[0] % 4 ||
      ids->nb[1] % 4 || !Aligned(node, 2)) {
    return Rejected("F16 [window,T], I32 [top,T] into a bounded F16 [raw_cells+C,T] mask");
  }
  if (!Disjoint(node, raw, false) || !Disjoint(node, ids, false))
    return Rejected("a selected mask output overlapping an operand");
  return {};
}

ggml_tensor* Bf16Siblings(ggml_context* context, std::span<ggml_tensor* const> weights,
                          ggml_tensor* input) {
  if (!context || !input || weights.size() < 2 || weights.size() > kBf16SiblingsMax) {
    return nullptr;
  }
  const int count = static_cast<int>(weights.size());
  if (input->type != GGML_TYPE_F32 || input->ne[0] < 256 || (input->ne[0] % 16) != 0 ||
      input->ne[1] < 1 || input->ne[1] > 8 || input->ne[2] != 1 || input->ne[3] != 1) {
    return nullptr;
  }
  Bf16SiblingsLayout layout{};
  layout.rows = input->ne[1];
  layout.count = count;
  const ggml_type w_type = weights[0] ? weights[0]->type : GGML_TYPE_COUNT;
  if (w_type != GGML_TYPE_BF16 && w_type != GGML_TYPE_F16) return nullptr;
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  for (int i = 0; i < count; ++i) {
    ggml_tensor* w = weights[static_cast<std::size_t>(i)];
    if (!w || w->type != w_type || w->ne[0] != input->ne[0] || w->ne[1] <= 0 || w->ne[2] != 1 ||
        w->ne[3] != 1) {
      return nullptr;
    }
    layout.n[static_cast<std::size_t>(i)] = w->ne[1];
    list[static_cast<std::size_t>(i)] = w;
  }
  list[static_cast<std::size_t>(count)] = input;
  const std::uint64_t total_bytes = layout.bytes();
  if (total_bytes == 0 || (total_bytes % sizeof(float)) != 0 ||
      total_bytes > static_cast<std::uint64_t>(INT32_MAX))
    return nullptr;
  ggml_tensor* node =
      ggml_custom_4d(context, GGML_TYPE_F32, static_cast<std::int64_t>(total_bytes / sizeof(float)),
                     1, 1, 1, list.data(), count + 1, &LlmpCustomTag, 1, kTagBf16Siblings.data());
  return WithInts(node, {count});
}

std::expected<void, KernelFailure> CheckBf16Siblings(const ggml_tensor* node) {
  if (!node) return Rejected("null bf16_siblings node");
  const int count = static_cast<int>(LlmpOpInt(node, 0));
  if (count < 2 || count > kBf16SiblingsMax) {
    return Rejected("llmp.mul_mat.bf16_siblings requires 2..8 sibling matrices");
  }
  if (auto checked = CheckCustom(node, LlmpOp::kBf16Siblings, count + 1); !checked) {
    return checked;
  }
  const ggml_tensor* input = node->src[count];
  if (!Bound(node) || !Bound(input) || AnyEmpty({node, input}) || !AllSane({node, input}) ||
      !AllCurrent({node, input})) {
    return Rejected("unbound, empty, or stale bf16_siblings operands");
  }
  if (input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) || input->ne[0] < 256 ||
      (input->ne[0] % 16) != 0 || input->ne[1] < 1 || input->ne[1] > 8 || input->ne[2] != 1 ||
      input->ne[3] != 1 || !Aligned(input, 16)) {
    return Rejected("llmp.mul_mat.bf16_siblings requires 16B-aligned contiguous F32 [K, 1..8]");
  }
  const ggml_type w_type = node->src[0]->type;
  if (w_type != GGML_TYPE_BF16 && w_type != GGML_TYPE_F16) {
    return Rejected("llmp.mul_mat.bf16_siblings requires BF16 or F16 weights");
  }
  Bf16SiblingsLayout layout{};
  layout.rows = input->ne[1];
  layout.count = count;
  std::uint64_t total_blocks = 0;
  for (int i = 0; i < count; ++i) {
    const ggml_tensor* w = node->src[i];
    if (!Bound(w) || AnyEmpty({w}) || !AllSane({w}) || !AllCurrent({w}) || w->type != w_type ||
        !ggml_is_contiguous(w) || w->ne[0] != input->ne[0] || w->ne[1] <= 0 || w->ne[2] != 1 ||
        w->ne[3] != 1 || !Aligned(w, 32)) {
      return Rejected(
          "llmp.mul_mat.bf16_siblings requires 32B-aligned contiguous same-type BF16/F16 weights");
    }
    if (!Disjoint(node, w, false)) {
      return Rejected("llmp.mul_mat.bf16_siblings output overlaps a weight");
    }
    layout.n[static_cast<std::size_t>(i)] = w->ne[1];
    const std::uint64_t min_rows_per_block = input->ne[1] <= 4 ? 4U : 2U;
    total_blocks +=
        (static_cast<std::uint64_t>(w->ne[1]) + min_rows_per_block - 1U) / min_rows_per_block;
  }
  if (!Disjoint(node, input, false)) {
    return Rejected("llmp.mul_mat.bf16_siblings output overlaps input");
  }
  const std::uint64_t needed = layout.bytes();
  if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[1] != 1 ||
      node->ne[2] != 1 || node->ne[3] != 1 || !Aligned(node, 16) || needed == 0 ||
      (needed % sizeof(float)) != 0 || needed > static_cast<std::uint64_t>(INT32_MAX) ||
      static_cast<std::uint64_t>(node->ne[0]) * sizeof(float) < needed ||
      total_blocks > static_cast<std::uint64_t>(INT32_MAX)) {
    return Rejected("llmp.mul_mat.bf16_siblings blob layout or bounds invalid");
  }
  return {};
}

ggml_tensor* Mxfp8Siblings(ggml_context* context, std::span<ggml_tensor* const> codes,
                           std::span<ggml_tensor* const> scales, ggml_tensor* input,
                           std::uint32_t atoms_mask) {
  if (!context || !input || codes.size() < 2 || codes.size() > kMxfp8SiblingsMax ||
      scales.size() != codes.size()) {
    return nullptr;
  }
  const int count = static_cast<int>(codes.size());
  if (input->type != GGML_TYPE_F32 || input->ne[0] <= 0 || (input->ne[0] % 32) != 0 ||
      input->ne[1] < 1 || input->ne[1] > kMxfp8VecWaveColumns || input->ne[2] != 1 ||
      input->ne[3] != 1) {
    return nullptr;
  }
  Mxfp8SiblingsLayout layout{};
  layout.rows = input->ne[1];
  layout.count = count;
  std::array<ggml_tensor*, GGML_MAX_SRC> list{};
  for (int i = 0; i < count; ++i) {
    ggml_tensor* c = codes[static_cast<std::size_t>(i)];
    ggml_tensor* s = scales[static_cast<std::size_t>(i)];
    if (!c || !s || c->type != GGML_TYPE_I8 || s->type != GGML_TYPE_I8 ||
        c->ne[0] != input->ne[0] || c->ne[1] <= 0 || c->ne[2] != 1 || c->ne[3] != 1) {
      return nullptr;
    }
    layout.n[static_cast<std::size_t>(i)] = c->ne[1];
    list[static_cast<std::size_t>(i)] = c;
    list[static_cast<std::size_t>(count + i)] = s;
  }
  list[static_cast<std::size_t>(2 * count)] = input;
  const std::uint64_t total_bytes = layout.bytes();
  if (total_bytes == 0 || (total_bytes % sizeof(float)) != 0 ||
      total_bytes > static_cast<std::uint64_t>(INT32_MAX)) {
    return nullptr;
  }
  ggml_tensor* node = ggml_custom_4d(
      context, GGML_TYPE_F32, static_cast<std::int64_t>(total_bytes / sizeof(float)), 1, 1, 1,
      list.data(), (2 * count) + 1, &LlmpCustomTag, 1, kTagMxfp8Siblings.data());
  return WithInts(node, {count, static_cast<std::int32_t>(atoms_mask)});
}

std::expected<void, KernelFailure> CheckMxfp8Siblings(const ggml_tensor* node) {
  if (!node) return Rejected("null mxfp8_siblings node");
  const int count = static_cast<int>(LlmpOpInt(node, 0));
  const auto atoms_mask = static_cast<std::uint32_t>(LlmpOpInt(node, 1));
  if (count < 2 || count > kMxfp8SiblingsMax) {
    return Rejected("llmp.mxfp8.mul_mat_vec_siblings requires 2..5 sibling matrices");
  }
  if ((atoms_mask >> count) != 0U) {
    return Rejected("llmp.mxfp8.mul_mat_vec_siblings invalid atoms_mask");
  }
  if (auto checked = CheckCustom(node, LlmpOp::kMxfp8Siblings, (2 * count) + 1); !checked) {
    return checked;
  }
  const ggml_tensor* x = node->src[2 * count];
  if (!Bound(node) || !Bound(x) || AnyEmpty({node, x}) || !AllSane({node, x}) ||
      !AllCurrent({node, x})) {
    return Rejected("unbound, empty, or stale mxfp8_siblings operands");
  }
  if (!IsF32(x) || !Matrix2d(x) || x->ne[0] <= 0 || (x->ne[0] % 32) != 0 || x->ne[1] < 1 ||
      x->ne[1] > kMxfp8VecWaveColumns || x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 ||
      !Aligned(x, 16) || std::cmp_greater(x->nb[1] / sizeof(float), kInt32Max)) {
    return Rejected("llmp.mxfp8.mul_mat_vec_siblings requires 16B-aligned F32 [K, 1..16]");
  }
  Mxfp8SiblingsLayout layout{};
  layout.rows = x->ne[1];
  layout.count = count;
  std::uint64_t total_blocks = 0;
  for (int i = 0; i < count; ++i) {
    const ggml_tensor* codes = node->src[i];
    const ggml_tensor* scales = node->src[count + i];
    const bool atoms = ((atoms_mask >> i) & 1U) != 0U;
    if (auto checked = CheckMxfp8Weights(codes, scales, atoms); !checked) {
      return checked;
    }
    if (codes->ne[0] != x->ne[0]) {
      return Rejected("llmp.mxfp8.mul_mat_vec_siblings sibling K mismatch");
    }
    if (!AllCurrent({codes, scales}) || !Disjoint(node, codes, false) ||
        !Disjoint(node, scales, false)) {
      return Rejected("llmp.mxfp8.mul_mat_vec_siblings stale view or output overlaps weights");
    }
    layout.n[static_cast<std::size_t>(i)] = codes->ne[1];
    total_blocks += (static_cast<std::uint64_t>(codes->ne[1]) + 3U) / 4U;
  }
  if (!Disjoint(node, x, false)) {
    return Rejected("llmp.mxfp8.mul_mat_vec_siblings output overlaps input");
  }
  const std::uint64_t needed = layout.bytes();
  if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[1] != 1 ||
      node->ne[2] != 1 || node->ne[3] != 1 || !Aligned(node, 16) || needed == 0 ||
      (needed % sizeof(float)) != 0 || needed > static_cast<std::uint64_t>(INT32_MAX) ||
      static_cast<std::uint64_t>(node->ne[0]) * sizeof(float) < needed ||
      total_blocks > static_cast<std::uint64_t>(INT32_MAX)) {
    return Rejected("llmp.mxfp8.mul_mat_vec_siblings blob layout or bounds invalid");
  }
  return {};
}

ggml_tensor* SinkhornCorridorInit(ggml_context* context, ggml_tensor* x, ggml_tensor* fn,
                                  ggml_tensor* scale, ggml_tensor* base, ggml_tensor* norm,
                                  const SinkhornCorridorParams& params, ggml_tensor* previous) {
  constexpr auto kStreams = static_cast<std::int64_t>(kSinkhornCorridorStreams);
  constexpr auto kMixes = static_cast<std::int64_t>(kSinkhornCorridorMixes);
  if (!context || !x || !fn || !scale || !base || !norm || x->ne[0] <= 0 || x->ne[1] != kStreams ||
      x->ne[2] <= 0 || x->ne[3] != 1 || fn->ne[0] != x->ne[0] * kStreams || fn->ne[1] != kMixes ||
      scale->ne[0] != 3 || base->ne[0] != kMixes || norm->ne[0] != x->ne[0] ||
      params.iterations == 0 || params.streams != kSinkhornCorridorStreams ||
      params.f16_normed > 2U || !std::isfinite(params.rms_eps) || params.rms_eps <= 0.0F ||
      !std::isfinite(params.hc_eps) || params.hc_eps < 0.0F ||
      !SinkhornCorridorWeightType(fn->type) ||
      (previous &&
       (previous->type != GGML_TYPE_F32 || fn->type != GGML_TYPE_F32 ||
        previous->ne[0] != kStreams || previous->ne[1] != x->ne[2] || previous->ne[2] != 1 ||
        previous->ne[3] != 1 || !ggml_is_contiguous(previous)))) {
    return nullptr;
  }
  const auto layout = SinkhornCorridorShape(static_cast<std::uint64_t>(x->ne[0]), params.streams,
                                            static_cast<std::uint64_t>(x->ne[2]),
                                            /*has_post=*/false, params.f16_normed == 1U,
                                            params.f16_normed == 2U, false, 0, previous != nullptr);
  if (!layout) return nullptr;
  constexpr auto offset = GGML_MAX_OP_PARAMS - sizeof(SinkhornCorridorParams);
  static_assert(sizeof(LlmpCustomParams) <= offset);
  SinkhornCorridorParams stored = params;
  stored.has_post = 0;
  ggml_tensor* node =
      Custom(context, GGML_TYPE_F32, {static_cast<std::int64_t>(layout->output_bytes / 4), 1, 1, 1},
             {x, fn, scale, base, norm}, kTagSinkhornCorridor.data());
  node->src[5] = previous;
  std::memcpy(reinterpret_cast<char*>(node->op_params) + offset, &stored, sizeof(stored));
  return node;
}

ggml_tensor* SinkhornCorridorPost(ggml_context* context, ggml_tensor* y, ggml_tensor* residual,
                                  ggml_tensor* post_in, ggml_tensor* comb_in, ggml_tensor* fn,
                                  ggml_tensor* scale, ggml_tensor* base, ggml_tensor* norm,
                                  const SinkhornCorridorParams& params, ggml_tensor* y_add) {
  constexpr auto kStreams = static_cast<std::int64_t>(kSinkhornCorridorStreams);
  constexpr auto kMixes = static_cast<std::int64_t>(kSinkhornCorridorMixes);
  if (!context || !y || !residual || !post_in || !comb_in || !fn || !scale || !base || !norm ||
      residual->ne[0] <= 0 || residual->ne[1] != kStreams || residual->ne[2] <= 0 ||
      residual->ne[3] != 1 || y->ne[0] != residual->ne[0] || y->ne[1] != residual->ne[2] ||
      (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_F16) ||
      (y_add != nullptr &&
       (y_add->ne[0] != residual->ne[0] || y_add->ne[1] != residual->ne[2] || y_add->ne[2] != 1 ||
        y_add->ne[3] != 1 || (y_add->type != GGML_TYPE_F32 && y_add->type != GGML_TYPE_F16))) ||
      post_in->ne[0] != kStreams || post_in->ne[1] != residual->ne[2] ||
      comb_in->ne[0] != kStreams || comb_in->ne[1] != kStreams ||
      comb_in->ne[2] != residual->ne[2] || fn->ne[0] != residual->ne[0] * kStreams ||
      fn->ne[1] != kMixes || scale->ne[0] != 3 || base->ne[0] != kMixes ||
      norm->ne[0] != residual->ne[0] || params.iterations == 0 ||
      params.streams != kSinkhornCorridorStreams || params.f16_normed > 2U ||
      !std::isfinite(params.rms_eps) || params.rms_eps <= 0.0F || !std::isfinite(params.hc_eps) ||
      params.hc_eps < 0.0F || !SinkhornCorridorWeightType(fn->type)) {
    return nullptr;
  }
  const auto layout =
      SinkhornCorridorShape(static_cast<std::uint64_t>(residual->ne[0]), params.streams,
                            static_cast<std::uint64_t>(residual->ne[2]), /*has_post=*/true,
                            params.f16_normed == 1U, params.f16_normed == 2U);
  if (!layout) return nullptr;
  constexpr auto offset = GGML_MAX_OP_PARAMS - sizeof(SinkhornCorridorParams);
  static_assert(sizeof(LlmpCustomParams) <= offset);
  SinkhornCorridorParams stored = params;
  stored.has_post = 1;
  ggml_tensor* node = y_add != nullptr
                          ? Custom(context, GGML_TYPE_F32,
                                   {static_cast<std::int64_t>(layout->output_bytes / 4), 1, 1, 1},
                                   {y, residual, post_in, comb_in, fn, scale, base, norm, y_add},
                                   kTagSinkhornCorridor.data())
                          : Custom(context, GGML_TYPE_F32,
                                   {static_cast<std::int64_t>(layout->output_bytes / 4), 1, 1, 1},
                                   {y, residual, post_in, comb_in, fn, scale, base, norm},
                                   kTagSinkhornCorridor.data());
  std::memcpy(reinterpret_cast<char*>(node->op_params) + offset, &stored, sizeof(stored));
  return node;
}

SinkhornCorridorParams SinkhornCorridorParamsOf(const ggml_tensor* node) {
  SinkhornCorridorParams params{};
  if (node == nullptr) return params;
  constexpr auto offset = GGML_MAX_OP_PARAMS - sizeof(SinkhornCorridorParams);
  std::memcpy(&params, reinterpret_cast<const char*>(node->op_params) + offset, sizeof(params));
  return params;
}

}  // namespace llmp::kernels::ggml
