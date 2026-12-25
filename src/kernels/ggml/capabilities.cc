// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

#include "kernels/ggml/capabilities.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/nvfp4_gemm_band.h"
#include "kernels/ggml/attention_f32.h"
#include "kernels/ggml/conv2d_tiled.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/float_route.h"
#include "kernels/ggml/hc_norm.h"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/measured_ranks.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/norm_fused.h"
#include "kernels/ggml/nvfp4_cutlass.h"
#include "kernels/ggml/outa.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/qhead.h"
#include "kernels/ggml/rounded_index_score.h"
#include "kernels/ggml/set_rows_group.h"
#include "kernels/ggml/sinkhorn.h"
#include "kernels/ggml/sinkhorn_corridor.h"
#include "kernels/ggml/topk_moe.h"
#include "kernels/ggml/topk_moe_fusion.h"
#include "kernels/ggml/weighted_reduce.h"

#ifndef LLMP_GGML_CUDA_ARCHITECTURES
#error "the build names the GGML module's device architectures"
#endif

namespace llmp::kernels::ggml {
namespace {

namespace ex = llmp::execution;
using format::Encoding;
using format::Layout;
using ir::FusedKind;
using ir::Op;

// ------------------------------------------------------------- operand lists

constexpr std::array kF32 = {Encoding::kF32};
constexpr std::array kF16 = {Encoding::kF16};
constexpr std::array kF32F16 = {Encoding::kF32, Encoding::kF16};
constexpr std::array kI32 = {Encoding::kI32};
constexpr std::array kF32F16I32 = {Encoding::kF32, Encoding::kF16, Encoding::kI32};
constexpr std::array kI64 = {Encoding::kI64};
constexpr std::array kIds = {Encoding::kI32, Encoding::kI64};
constexpr std::array kQ8_1 = {Encoding::kQ8_1};
constexpr std::array kFloats = {Encoding::kF32, Encoding::kF16, Encoding::kBF16};
// A cast's sources: the floats, and I32 widened to F32 (GGML's cpy_i32_f32:
// an embedding.sum's ids, slice P6a-2).
constexpr std::array kFloatsI32 = {Encoding::kF32, Encoding::kF16, Encoding::kBF16, Encoding::kI32};
constexpr std::array kQ8 = {Encoding::kQ8_0};
constexpr std::array kFp8 = {Encoding::kF8E4M3};
constexpr std::array kQ4 = {Encoding::kQ4_0};
constexpr std::array kQ4_1 = {Encoding::kQ4_1};
constexpr std::array kBlocks = {Encoding::kQ8_0, Encoding::kQ4_0};
// The quantized products' weight types (validate_ext.cc QuantizedWeightTypes,
// those in GGML's block layout).
constexpr std::array kQuantized = {
    Encoding::kQ8_0,    Encoding::kQ4_K,  Encoding::kQ5_K,  Encoding::kQ6_K,    Encoding::kIQ2_XS,
    Encoding::kIQ3_XXS, Encoding::kMxfp4, Encoding::kQ2_K,  Encoding::kIQ2_XXS, Encoding::kQ4_1,
    Encoding::kQ5_0,    Encoding::kQ5_1,  Encoding::kQ4_0,  Encoding::kQ2_0,    Encoding::kQ3_K,
    Encoding::kIQ1_S,   Encoding::kIQ2_S, Encoding::kIQ3_S, Encoding::kIQ4_NL,  Encoding::kIQ4_XS};
// The weights a prepared Q8_1 input serves (shared_q8.h SharedQ8Inputs).
constexpr std::array kPreparedWeights = {Encoding::kQ4_0, Encoding::kQ4_K, Encoding::kQ5_K,
                                         Encoding::kQ6_K, Encoding::kQ8_0, Encoding::kQ4_1,
                                         Encoding::kQ5_0, Encoding::kQ5_1, Encoding::kIQ4_NL};
constexpr std::array kDense = {Layout::kDense};
constexpr std::array kGgml = {Layout::kGgmlBlocks};
// Qwen3.8's fast forms' (slice G3b): MXFP8 weights split, MXFP8 rows
// prepared, BF16 activations, NVFP4 in its layouts.
constexpr std::array kBf16 = {Encoding::kBF16};
constexpr std::array kF32Bf16 = {Encoding::kF32, Encoding::kBF16};
constexpr std::array kMxfp8 = {Encoding::kMxfp8};
constexpr std::array kNvfp4 = {Encoding::kNvfp4};
constexpr std::array kMxfp8WeightLayouts = {Layout::kSplit,
                                            Layout::kScaleAtoms};  // also NVFP4's W4A4
constexpr std::array kAtoms = {Layout::kScaleAtoms};
constexpr std::array kRowsLayout = {Layout::kRowInterleaved};
constexpr std::array kNvfp4Ggml = {Layout::kGgmlNvfp4Blocks};
// GGML's expert products over NVFP4 blocks (the ModelOpt import's GGML
// layout).
constexpr std::array kQuantizedNvfp4 = {Encoding::kNvfp4};

using Rule = ex::OperandRule;
constexpr std::array<Rule, 1> kF32In = {{{.operand = 0, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 1> kF32OrBf16In = {
    {{.operand = 0, .encodings = kF32Bf16, .layouts = kDense}}};
// GGML's fill (CheckFill): F32 or F16 output only.
constexpr std::array<Rule, 1> kFillRules = {
    {{.operand = ex::kOutputOperand, .encodings = kF32F16, .layouts = kDense}}};
constexpr std::array<Rule, 2> kF32Binary = {{{.operand = 0, .encodings = kF32, .layouts = kDense},
                                             {.operand = 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kF32Ternary = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kSpatialConvRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kSpatialConvFallbackRules = {
    {{.operand = 0, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
// fused.rms_norm_mul_rope_sections' (x, w, pos0[, pos1, pos2]): the
// later sections' positions are checked by its predicate.
constexpr std::array<Rule, 3> kNormRopeSectionsRules = {
    {{.operand = 0, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 1, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense}}};
// Media's 1-D operations (llmp_ops.h kConv1dDirectName and the others):
// weights and bias in their stored float encodings, F32 activations.
// The optional operands (a bias, initial states) are their predicates'
// (a rule needs its operand present).
constexpr std::array<Rule, 3> kMediaConvRules = {
    {{.operand = 0, .encodings = kFloats, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kLstmRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kFloats, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
// llmp.sample: F32 logits and each row's I32 parameters.
constexpr std::array<Rule, 2> kSampleRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kSpatialUpRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
// A weighted stream fold has an F32 result even when a caller permits
// rounded IR outputs. Gated folds retain their primitive decomposition.
constexpr std::array<Rule, 3> kWeightedHcPreRules = {
    {kF32Binary[0],
     kF32Binary[1],
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kSinkhornHcMixRules = {
    {kF32Binary[0],
     kF32Binary[1],
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kAddIdRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kAddRules = {
    {{.operand = 0, .encodings = kF32F16, .layouts = kDense},
     {.operand = 1, .encodings = kF32F16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kIndexScoreRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 5> kRoundedIndexScoreRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kVisibleTopKRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kPrefixOverwriteRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kRelativeBiasRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kFwhtRules = {
    {{.operand = 0, .encodings = kF32F16, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kSelectedMaskRules = {
    {{.operand = 0, .encodings = kF16, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 2> kF32Glu = kF32Binary;
constexpr std::array<Rule, 2> kMaskPackRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 2> kRopeTableRules = {
    {{.operand = 0, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 7> kQkAttentionRules = {
    {{.operand = 0, .encodings = kBf16, .layouts = kDense},
     {.operand = 1, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 2, .encodings = kBf16, .layouts = kDense},
     {.operand = 3, .encodings = kBf16, .layouts = kDense},
     {.operand = 4, .encodings = kF16, .layouts = kDense},
     {.operand = 5, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32Bf16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kModulateSplitRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32Bf16, .layouts = kDense}}};
constexpr std::array<Rule, 5> kGatedSplitRules = {
    {{.operand = 0, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 1, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 8> kGatedModulateSplitRules = {
    {{.operand = 0, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 1, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = 5, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = ex::kOutputOperand + 1, .encodings = kF32Bf16, .layouts = kDense}}};
constexpr std::array<Rule, 3> kSwiGluBf16Rules = {
    {{.operand = 0, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 1, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kBf16, .layouts = kDense}}};
constexpr std::array<format::Encoding, 2> kF32OrF16Glu = {format::Encoding::kF32,
                                                          format::Encoding::kF16};
constexpr std::array<Rule, 3> kSwiGluF16Rules = {
    {{.operand = 0, .encodings = kF32OrF16Glu, .layouts = kDense},
     {.operand = 1, .encodings = kF32OrF16Glu, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 1> kFloatTable = {
    {{.operand = 0, .encodings = kFloats, .layouts = kDense}}};
constexpr std::array<Rule, 2> kRope = {{{.operand = 0, .encodings = kF32, .layouts = kDense},
                                        {.operand = 1, .encodings = kI32, .layouts = kDense}}};
// kCacheStore's (cache, src, idx).
constexpr std::array<Rule, 3> kF16Store = {{{.operand = 0, .encodings = kF16, .layouts = kDense},
                                            {.operand = 1, .encodings = kF32, .layouts = kDense},
                                            {.operand = 2, .encodings = kI64, .layouts = kDense}}};
// grouped_stores' member store's (cache, src, idx): F32/F16 into F16 or F32 into F32,
// at I32 or I64 ids (AcceptsGroupedStore rejects F16 into F32).
constexpr std::array<Rule, 3> kGroupedStore = {
    {{.operand = 0, .encodings = kF32F16, .layouts = kDense},
     {.operand = 1, .encodings = kF32F16, .layouts = kDense},
     {.operand = 2, .encodings = kIds, .layouts = kDense}}};
constexpr std::array<Rule, 3> kFloatStore = {
    {{.operand = 0, .encodings = kFloats, .layouts = kDense},
     {.operand = 1, .encodings = kFloats, .layouts = kDense},
     {.operand = 2, .encodings = kIds, .layouts = kDense}}};
constexpr std::array kQuantStoreEncs = {Encoding::kQ8_0, Encoding::kQ4_0, Encoding::kQ4_1,
                                        Encoding::kNvfp4};
constexpr std::array kQuantStoreLayouts = {Layout::kGgmlBlocks, Layout::kGgmlNvfp4Blocks};
constexpr std::array<Rule, 3> kQuantStore = {
    {{.operand = 0, .encodings = kQuantStoreEncs, .layouts = kQuantStoreLayouts},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kIds, .layouts = kDense}}};
constexpr std::array<Rule, 3> kFp8Store = {{{.operand = 0, .encodings = kFp8, .layouts = kDense},
                                            {.operand = 1, .encodings = kF32, .layouts = kDense},
                                            {.operand = 2, .encodings = kIds, .layouts = kDense}}};
// kRopeStore's (x, pos, cache, idx, freq?).
constexpr std::array<Rule, 4> kF16RopeStore = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = 2, .encodings = kF16, .layouts = kDense},
     {.operand = 3, .encodings = kI64, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQuantRopeStore = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = 2, .encodings = kBlocks, .layouts = kGgml},
     {.operand = 3, .encodings = kI64, .layouts = kDense}}};
// kAttention's (q, k, v, mask, sinks?).
constexpr std::array<Rule, 4> kF16Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF16, .layouts = kDense},
     {.operand = 3, .encodings = kF16, .layouts = kDense}}};
// The zero-copy bank recipe computes the same F32 attention result. Rounded
// fused outputs retain the ordinary Attention + Convert decomposition.
constexpr std::array<Rule, 5> kStateBankAttention = {
    {kF16Attention[0],
     kF16Attention[1],
     kF16Attention[2],
     kF16Attention[3],
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kCommonF16Attention = {
    {kF16Attention[0],
     kF16Attention[1],
     kF16Attention[2],
     kF16Attention[3],
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kMlaF16Attention = {
    {kF16Attention[0],
     kF16Attention[1],
     kF16Attention[2],
     kF16Attention[3],
     {.operand = ex::kOutputOperand, .encodings = kF32F16, .layouts = kDense}}};
// The group-one MMA's: the mask optional (no mask: bidirectional over every
// cell), checked as F16 by CommonAttention when present.
constexpr std::array<Rule, 4> kCommonMaskOptionalAttention = {
    {kF16Attention[0],
     kF16Attention[1],
     kF16Attention[2],
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kFa2F16QAttention = {
    {{.operand = 0, .encodings = kF16, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF16, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQ8Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kQ8, .layouts = kGgml},
     {.operand = 2, .encodings = kQ8, .layouts = kGgml},
     {.operand = 3, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQ4Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kQ4, .layouts = kGgml},
     {.operand = 2, .encodings = kQ4, .layouts = kGgml},
     {.operand = 3, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQ4_1Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kQ4_1, .layouts = kGgml},
     {.operand = 2, .encodings = kQ4_1, .layouts = kGgml},
     {.operand = 3, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kNvfp4Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kNvfp4, .layouts = kNvfp4Ggml},
     {.operand = 2, .encodings = kNvfp4, .layouts = kNvfp4Ggml},
     {.operand = 3, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kFp8Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kFp8, .layouts = kDense},
     {.operand = 2, .encodings = kFp8, .layouts = kDense},
     {.operand = 3, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 5> kMlaFp8Attention = {
    {kFp8Attention[0],
     kFp8Attention[1],
     kFp8Attention[2],
     kFp8Attention[3],
     {.operand = ex::kOutputOperand, .encodings = kF32F16, .layouts = kDense}}};
// Products (w, x).
constexpr std::array kCublasQWeights = {Encoding::kQ1_0,  Encoding::kIQ1_M,   Encoding::kTQ1_0,
                                        Encoding::kTQ2_0, Encoding::kQ8_1,    Encoding::kQ8_K,
                                        Encoding::kIQ1_S, Encoding::kIQ2_XXS, Encoding::kIQ2_XS,
                                        Encoding::kIQ2_S, Encoding::kIQ3_XXS, Encoding::kIQ3_S};
constexpr std::array<Rule, 3> kCublasQProduct = {
    {{.operand = 0, .encodings = kCublasQWeights, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kQuantProduct = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kFloatProduct = {
    {{.operand = 0, .encodings = kFloats, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kCublasProduct = {
    {{.operand = 0, .encodings = kFloats, .layouts = kDense},
     {.operand = 1, .encodings = kF32F16, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32F16, .layouts = kDense}}};
// The explicitly tuned vector product keeps F32 activation values.
constexpr std::array<Rule, 3> kBf16VectorProduct = {
    {{.operand = 0, .encodings = kBf16, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array kBf16OrF16 = {Encoding::kBF16, Encoding::kF16};
constexpr std::array kBf16OrF16OrF32 = {Encoding::kBF16, Encoding::kF16, Encoding::kF32};
constexpr std::array<Rule, 3> kFloat16VectorProduct = {
    {{.operand = 0, .encodings = kBf16OrF16OrF32, .layouts = kDense},
     {.operand = 1, .encodings = kBf16OrF16OrF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kQ8Prepare = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kQ8_1, .layouts = kGgml}}};
constexpr std::array<Rule, 2> kPreparedProduct = {
    {{.operand = 0, .encodings = kPreparedWeights, .layouts = kGgml},
     {.operand = 1, .encodings = kQ8_1, .layouts = kGgml}}};
// fused.mul_mat_glu's (w_gate, w_up, x).
constexpr std::array<Rule, 3> kQuantGlu = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Encoding, 13> kQuantMmqGluWeights = {
    Encoding::kQ4_0,   Encoding::kQ4_1,   Encoding::kQ5_0, Encoding::kQ5_1, Encoding::kQ2_K,
    Encoding::kQ3_K,   Encoding::kQ4_K,   Encoding::kQ5_K, Encoding::kQ6_K, Encoding::kQ8_0,
    Encoding::kIQ4_NL, Encoding::kIQ4_XS, Encoding::kNvfp4};
constexpr std::array<Rule, 4> kQuantMmqGlu = {
    {{.operand = 0, .encodings = kQuantMmqGluWeights, .layouts = kGgml},
     {.operand = 1, .encodings = kQuantMmqGluWeights, .layouts = kGgml},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQuantProductAdd = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQuantGluProduct = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kQuantGluProductAdd = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kF16ProductAdd = {
    {{.operand = 0, .encodings = kF16, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kF16ProductGlu = {
    {{.operand = 0, .encodings = kF16, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
// The norms' (x, w, ...).
constexpr std::array<Rule, 2> kNormMul = kF32Binary;
constexpr std::array<Rule, 4> kNormMulAdd = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kNormMulRope = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
// fused.owner_attention's (q, mask, k0, v0 or k1, ...): the first four;
// the predicate checks every root.
constexpr std::array kF16OrFp8 = {Encoding::kF16, Encoding::kF8E4M3};
constexpr std::array<Rule, 4> kOwnerAttention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF16, .layouts = kDense},
     {.operand = 3, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kOwnerAttentionMla = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF16OrFp8, .layouts = kDense},
     {.operand = 3, .encodings = kF16OrFp8, .layouts = kDense}}};
constexpr std::array<Rule, 1> kMaskPositions = {
    {{.operand = 0, .encodings = kI32, .layouts = kDense}}};
// kMatMulId's (as, b, ids) and output.
constexpr std::array<Rule, 4> kQuantExperts = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQuantExpertsBf16Out = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32Bf16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQuantExpertsGlu = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kQuantExpertsAdd = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kNvfp4Experts = {
    {{.operand = 0, .encodings = kQuantizedNvfp4, .layouts = kNvfp4Ggml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense}}};
// The fast forms' products (w, x) and their results.
constexpr std::uint8_t kOut = ex::kOutputOperand;
constexpr std::array<Rule, 3> kMxfp8Vec = {
    {{.operand = 0, .encodings = kMxfp8, .layouts = kMxfp8WeightLayouts},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kMxfp8Gemm = {
    {{.operand = 0, .encodings = kMxfp8, .layouts = kMxfp8WeightLayouts},
     {.operand = 1, .encodings = kMxfp8, .layouts = kAtoms},
     {.operand = kOut, .encodings = kF32Bf16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kMxfp8GemmAdd = {
    {{.operand = 0, .encodings = kMxfp8, .layouts = kMxfp8WeightLayouts},
     {.operand = 1, .encodings = kMxfp8, .layouts = kAtoms},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kMxfp8Experts = {
    {{.operand = 0, .encodings = kMxfp8, .layouts = kMxfp8WeightLayouts},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
// A checkpoint-declared W4A4 dense product (llmp.nvfp4.gemm.cutlass): the
// weight's NVFP4 parts with its tensor scale (scale atoms as stored, or
// split scales into atoms per call), F32 input rows, F32 result.
constexpr std::array<Rule, 3> kNvfp4Gemm = {
    {{.operand = 0, .encodings = kNvfp4, .layouts = kMxfp8WeightLayouts},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kMxfp8Prepare = {
    {{.operand = 0, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = kOut, .encodings = kMxfp8, .layouts = kAtoms}}};
constexpr std::array<Rule, 3> kBf16Product = {
    {{.operand = 0, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = 1, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = kOut, .encodings = kBf16OrF16OrF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kQuantBf16Product = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = kOut, .encodings = kBf16OrF16OrF32, .layouts = kDense}}};
// Widening, narrowing to F16, and F32 to I32 (a graph's own integer
// values: a spatial grid's positions, exact below 2^24; ggml_cpy truncates).
constexpr std::array<Rule, 2> kFloatConvert = {
    {{.operand = 0, .encodings = kFloatsI32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32F16I32, .layouts = kDense}}};
// A Q8_0, Q4_0, Q4_1, or NVFP4 cache's cells, or a Q8_0, Q4_0, Q4_1, or MXFP4
// weight, decoded to F16 (kv_quant.h kKvDecodeF16Name).
constexpr std::array kDecodeBlocks = {Encoding::kQ8_0, Encoding::kQ4_0, Encoding::kQ4_1,
                                      Encoding::kMxfp4, Encoding::kNvfp4};
constexpr std::array<Rule, 2> kKvDecode = {
    {{.operand = 0, .encodings = kDecodeBlocks, .layouts = kQuantStoreLayouts},
     {.operand = kOut, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 2> kFp8KvDecode = {
    {{.operand = 0, .encodings = kFp8, .layouts = kDense},
     {.operand = kOut, .encodings = kF16, .layouts = kDense}}};
constexpr std::array kQ16_0Enc = {Encoding::kQ16_0};
constexpr std::array<Rule, 2> kQ16_0Decode = {
    {{.operand = 0, .encodings = kQ16_0Enc, .layouts = kGgml},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kQ16_0Store = {
    {{.operand = 0, .encodings = kQ16_0Enc, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kIds, .layouts = kDense}}};
constexpr std::array<Rule, 2> kToBf16 = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kBf16, .layouts = kDense}}};
constexpr std::array<Rule, 2> kNvfp4Table = {
    {{.operand = 0, .encodings = kNvfp4, .layouts = kRowsLayout},
     {.operand = 1, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kQRowsTable = {
    {{.operand = 0, .encodings = {}, .layouts = kGgml},
     {.operand = 1, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kHcPrepRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kBf16OrF16, .layouts = kDense}}};
constexpr std::array<Rule, 2> kHcLoRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kBf16OrF16, .layouts = kDense}}};
constexpr std::array<Rule, 2> kHcFoldRules = {
    {{.operand = 0, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = 1, .encodings = kBf16OrF16, .layouts = kDense}}};
constexpr std::array<Rule, 3> kGemmBf16HcFoldRules = {
    {{.operand = 0, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = 1, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = 2, .encodings = kBf16OrF16, .layouts = kDense}}};
constexpr std::array<Rule, 3> kGemmBf16QuantHcFoldRules = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = 2, .encodings = kBf16OrF16, .layouts = kDense}}};
constexpr std::array<Rule, 3> kHcCombineRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 7> kPleMixRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = 5, .encodings = kF32, .layouts = kDense},
     {.operand = 6, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kHcNormRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kHcMixRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array kF32Bf16F16 = {Encoding::kF32, Encoding::kBF16, Encoding::kF16};
constexpr std::array<Rule, 3> kGdnConvRules = {
    {{.operand = 0, .encodings = kF32Bf16F16, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kGdnOwnersConvRules = {
    {{.operand = 0, .encodings = kF32Bf16F16, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kMlaKvPrepRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kIndexerSparseMaskRules = {
    {{.operand = 0, .encodings = kI32, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF16, .layouts = kDense},
     {.operand = kOut, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kGdnOwnersStepRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 1> kGdnOwnersCommitHistRules = {
    {{.operand = 0, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 1> kGdnOwnersCommitStepRules = {
    {{.operand = 0, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kSsmConvRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 1> kGdnHistoryRules = {
    {{.operand = 0, .encodings = kF32Bf16F16, .layouts = kDense}}};
constexpr std::array<Rule, 3> kNormGateRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32Bf16, .layouts = kDense}}};
constexpr std::array<Rule, 4> kKdaDecayGateRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kHeadGateRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kMxfp8, .layouts = kAtoms}}};
constexpr std::array<Rule, 2> kQsaPoolRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kBf16, .layouts = kDense}}};
constexpr std::array kF16Q8Fp8 = {Encoding::kF16, Encoding::kQ8_0, Encoding::kF8E4M3};
constexpr std::array kDenseGgml = {Layout::kDense, Layout::kGgmlBlocks};
constexpr std::array<Rule, 5> kQsaAttnRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF16Q8Fp8, .layouts = kDenseGgml},
     {.operand = 2, .encodings = kF16Q8Fp8, .layouts = kDenseGgml},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kBf16, .layouts = kDense}}};
constexpr std::array<Rule, 3> kSelectedRouteRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kI32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kSelectedCombineRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kMoeRouterRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kCutlassExperts = {
    {{.operand = 0, .encodings = kNvfp4, .layouts = kMxfp8WeightLayouts},
     {.operand = 1, .encodings = kNvfp4, .layouts = kMxfp8WeightLayouts},
     {.operand = 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kMxfp8MoeExpertsRules = {
    {{.operand = 0, .encodings = kMxfp8, .layouts = kMxfp8WeightLayouts},
     {.operand = 1, .encodings = kMxfp8, .layouts = kMxfp8WeightLayouts},
     {.operand = 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kGroupedVecQRules = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kVecQProduct = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kQ8_1, .layouts = kGgml}}};
constexpr std::array<Rule, 3> kVecQGlu = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 2, .encodings = kQ8_1, .layouts = kGgml}}};
constexpr std::array<Rule, 3> kVecQExperts = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kQ8_1, .layouts = kGgml},
     {.operand = 2, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kVecQExpertsGlu = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 2, .encodings = kQ8_1, .layouts = kGgml},
     {.operand = 3, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kVecQExpertsAdd = {
    {{.operand = 0, .encodings = kQuantized, .layouts = kGgml},
     {.operand = 1, .encodings = kQ8_1, .layouts = kGgml},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense}}};
constexpr std::array kF32F16Q16_0 = {Encoding::kF32, Encoding::kF16, Encoding::kQ16_0};
constexpr std::array kDenseOrGgml = {Layout::kDense, Layout::kGgmlBlocks};
constexpr std::array<Rule, 7> kGatedDeltaStepRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = 5, .encodings = kF32F16Q16_0, .layouts = kDenseOrGgml},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 7> kKdaFusedStepRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = 5, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 8> kGdnChunkRules = {
    {{.operand = 0, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = 5, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 7> kGdnGateProductsRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32Bf16F16, .layouts = kDense},
     {.operand = 2, .encodings = kF32Bf16F16, .layouts = kDense},
     {.operand = 3, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 8> kGatedDeltaRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = 5, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 8> kSsmScanRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = 5, .encodings = kF32F16Q16_0, .layouts = kDenseOrGgml},
     {.operand = kOut, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kSsmDtRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kSsmGateNormRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32Bf16, .layouts = kDense}}};
constexpr std::array<Rule, 9> kSsmChunkRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = 5, .encodings = kF32F16Q16_0, .layouts = kDenseOrGgml},
     {.operand = 6, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kSsmOwnersConvRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kSsmOwnersScanRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};

// kRoute's logits; kExpertReduce's (x, w, ids, scale).
constexpr std::array<Rule, 1> kRouteLogits = kF32In;
constexpr std::array<Rule, 4> kScaledReduce = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kUnscaledReduce = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kBlockMixRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kWriteSlotsRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kDualRmsNormConcatRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kTanhGateMixRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array kF32F16Bf16 = {Encoding::kF32, Encoding::kF16, Encoding::kBF16};
constexpr std::array<Rule, 6> kDualGateProjTanhMixRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32F16Bf16, .layouts = kDense},
     {.operand = 4, .encodings = kF32F16Bf16, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kL2ClipRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kLlama4QueryScaleRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 3> kShortConvRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kBiasedAttnRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32F16, .layouts = kDense},
     {.operand = 2, .encodings = kF32F16, .layouts = kDense},
     {.operand = 3, .encodings = kF32F16, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 2> kOwnerBiasedAttnRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kStatelessAttnRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kI32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};

constexpr std::array<Rule, 3> kDsv4QHeadRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kI32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 6> kDsv4CompressRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kI32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 6> kDsv4LidMaskRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kI32, .layouts = kDense},
     {.operand = 4, .encodings = kF16, .layouts = kDense},
     {.operand = kOut, .encodings = kF16, .layouts = kDense}}};
constexpr std::array<Rule, 8> kDsv4HcPreRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kFloats, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 8> kSinkhornInitCorridorRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kFloats, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32F16, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 2, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 12> kSinkhornPostPreCorridorRules = {
    {{.operand = 0, .encodings = kF32F16, .layouts = kDense},
     {.operand = 1, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = 4, .encodings = kFloats, .layouts = kDense},
     {.operand = 5, .encodings = kF32, .layouts = kDense},
     {.operand = 6, .encodings = kF32, .layouts = kDense},
     {.operand = 7, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32Bf16, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32F16, .layouts = kDense},
     {.operand = kOut + 2, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 3, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kHcPostRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 6> kDsv4HcPostRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};
constexpr std::array kDsv4OutAWeights = {Encoding::kF32,  Encoding::kF16,  Encoding::kBF16,
                                         Encoding::kQ8_0, Encoding::kQ4_0, Encoding::kQ4_1,
                                         Encoding::kQ5_0, Encoding::kQ5_1, Encoding::kIQ4_NL};
constexpr std::array kDsv4OutALayouts = {Layout::kDense, Layout::kGgmlBlocks};
constexpr std::array<Rule, 4> kDsv4OutARules = {
    {{.operand = 0, .encodings = kDsv4OutAWeights, .layouts = kDsv4OutALayouts},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};

// ------------------------------------------------------------- predicates

template <typename P>
std::optional<P> ParamsOf(const ex::CapabilityQuery& q) {
  if (q.params.size() < sizeof(P)) {
    return std::nullopt;
  }
  P p{};
  std::memcpy(&p, q.params.data(), sizeof(P));
  return p;
}

bool Has(const ex::CapabilityQuery& q, std::uint8_t operand) {
  return std::ranges::any_of(
      q.operands, [operand](const ex::OperandFormat& o) { return o.operand == operand; });
}

const ex::OperandFormat* Operand(const ex::CapabilityQuery& q, std::uint8_t operand) {
  const auto it = std::ranges::find_if(
      q.operands, [operand](const ex::OperandFormat& o) { return o.operand == operand; });
  return it == q.operands.end() ? nullptr : &*it;
}

bool Built(const ex::CapabilityQuery& q) { return CompiledFor(q.arch); }
bool BuiltCutlass(const ex::CapabilityQuery& q) {
  return Built(q) && CompiledForBlockScaledMma(q.arch);
}

// The native competitors' known physical facts, before a binding exists.
bool KnownAligned(const ex::OperandFormat& operand, std::uint64_t bytes) {
  return !operand.memory ||
         (operand.memory->view_offset % bytes == 0 &&
          (operand.memory->root_alignment == 0 || (operand.memory->root_alignment >= bytes &&
                                                   operand.memory->root_alignment % bytes == 0)));
}
bool NativePacked(const ex::OperandFormat& operand, std::uint64_t bytes) {
  for (std::size_t d = 0; d < 4; ++d) {
    if ((operand.memory && operand.memory->nb[d] != bytes) ||
        __builtin_mul_overflow(bytes, operand.ne[d], &bytes) ||
        bytes > static_cast<std::uint64_t>(INT64_MAX))
      return false;
  }
  return !operand.memory ||
         operand.memory->view_offset <= static_cast<std::uint64_t>(INT64_MAX) - bytes;
}

bool AcceptsUnary(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::UnaryParams>(q);
  if (!p) return false;
  switch (p->fn) {
    case ir::UnaryFn::kAbs:
    case ir::UnaryFn::kSgn:
    case ir::UnaryFn::kNeg:
    case ir::UnaryFn::kSilu:
    case ir::UnaryFn::kGeluTanh:
    case ir::UnaryFn::kTanh:
    case ir::UnaryFn::kRelu:
    case ir::UnaryFn::kSigmoid:
    case ir::UnaryFn::kExp:
    case ir::UnaryFn::kSoftplus:
    case ir::UnaryFn::kSqrt:
    case ir::UnaryFn::kSin:
    case ir::UnaryFn::kCos:
    case ir::UnaryFn::kLog:  // GGML_OP_LOG (CUDA supports it: logf)
    // ggml_gelu_erf (GGML_UNARY_OP_GELU_ERF: CUDA supports it), which the
    // lowering emits; PyTorch's exact GELU (a decision head's feed-forward).
    case ir::UnaryFn::kGeluErf:
      return true;
    case ir::UnaryFn::kSqr:
      return false;
  }
  return false;
}

bool OptionEnabled(const ex::CapabilityQuery& q, std::string_view name) {
  if (name == "bf16_vec_rows") {
    return q.policy.options && std::ranges::contains(*q.policy.options, name);
  }
  return !q.policy.options || std::ranges::contains(*q.policy.options, name);
}

// GGML's rope_ext over positions (not a table), not inverted (rope_back is
// ggml.rope.ext's), in a mode the lowering builds.
bool PlainRope(const ir::RopeParams& r) {
  return !r.table && (r.mode == ir::RopeMode::kNeox || r.mode == ir::RopeMode::kNormal);
}

// ggml.rope.neox: NEOX without frequency factors (operand 2) or an offset
// (graph_plan.cc's structural choice).
bool AcceptsRopeNeox(const ex::CapabilityQuery& q) {
  const auto r = ParamsOf<ir::RopeParams>(q);
  return Built(q) && r && PlainRope(*r) && r->mode == ir::RopeMode::kNeox && !r->inverse &&
         r->offset == 0 && !Has(q, 2) && r->llama4_scaling_beta == 0.0F &&
         r->llama4_scaling_orig_ctx == 0U;
}
bool AcceptsRopeExt(const ex::CapabilityQuery& q) {
  const auto r = ParamsOf<ir::RopeParams>(q);
  if (!Built(q) || !r) return false;
  if (PlainRope(*r)) return true;
  // The ordinary QSA pool decomposition uses the existing forward IMROPE
  // launcher. Four dense position planes are required by ggml_rope_multi;
  // preserve the earlier NORMAL/NEOX domain above unchanged.
  const auto* x = Operand(q, 0);
  const auto* positions = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  // CheckRopeExt's (validate_ext.cc) scalar domain: finite parameters with
  // positive frequency base, scale and attention factor, and no YaRN or
  // Llama 3 scaling in a multi-section mode (the lowering passes Llama 3 as
  // ext_factor -1), so the planner falls back instead of failing to lower.
  if (r->llama3 || r->ext_factor != 0.0F || r->llama4_scaling_beta != 0.0F ||
      r->llama4_scaling_orig_ctx != 0U || !std::isfinite(r->base) || !std::isfinite(r->scale) ||
      !std::isfinite(r->attn_factor) || !std::isfinite(r->beta_fast) ||
      !std::isfinite(r->beta_slow) || !(r->base > 0.0F) || !(r->scale > 0.0F) ||
      !(r->attn_factor > 0.0F))
    return false;
  // GGML's vision rotation (rope.cu rope_vision) pairs (i, i + dims) for
  // every i of the head's first half: a head of exactly 2 · dims, no offset
  // (Qwen3-VL's vision tower; I1).
  const bool vision = r->mode == ir::RopeMode::kVision;
  if (vision && (!x || x->ne[0] != 2ULL * r->dims || r->offset != 0)) return false;
  if (r->table || r->inverse ||
      (r->mode != ir::RopeMode::kInterleavedMulti && r->mode != ir::RopeMode::kMulti &&
       r->mode != ir::RopeMode::kVision) ||
      r->rotated_dims != UINT32_MAX || !x || !positions || x->encoding != Encoding::kF32 ||
      x->layout != Layout::kDense || positions->encoding != Encoding::kI32 ||
      positions->layout != Layout::kDense || x->ne[0] == 0 || x->ne[0] % 2 || r->dims == 0 ||
      r->dims % 2 || r->offset % 2 || r->offset > x->ne[0] || r->dims > x->ne[0] - r->offset ||
      x->ne[0] > std::uint64_t{65535} * 512 || r->original_context > INT32_MAX ||
      positions->ne[0] != x->ne[2] * 4 || positions->ne[1] != 1 || positions->ne[2] != 1 ||
      positions->ne[3] != 1 ||
      (out &&
       (out->encoding != Encoding::kF32 || out->layout != Layout::kDense || out->ne != x->ne)))
    return false;
  std::uint64_t rows = 1;
  std::uint64_t sections = 0;
  for (std::size_t d = 1; d < 4; ++d) {
    if (x->ne[d] == 0 || x->ne[d] > INT32_MAX || rows > INT32_MAX / x->ne[d]) return false;
    rows *= x->ne[d];
  }
  for (const auto section : r->sections) {
    if (section > INT32_MAX) return false;
    sections += section;
  }
  return sections != 0 && sections <= INT32_MAX &&
         (r->sections[0] || r->sections[1] || r->sections[2]);
}

bool AcceptsVideoRope(const ex::CapabilityQuery& q) {
  const auto r = ParamsOf<ir::RopeParams>(q);
  const ex::OperandFormat* x = Operand(q, 0);
  const ex::OperandFormat* positions = Operand(q, 1);
  const ex::OperandFormat* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !r || Has(q, 2) || r->table || r->inverse ||
      r->mode != ir::RopeMode::kVideoMulti || r->rotated_dims != UINT32_MAX || r->offset != 0 ||
      !std::isfinite(r->base) || !(r->base > 0.0F) || !std::isfinite(r->scale) ||
      !(r->scale > 0.0F) || !x || !positions || x->encoding != Encoding::kF32 ||
      x->layout != Layout::kDense || positions->encoding != Encoding::kI32 ||
      positions->layout != Layout::kDense || x->ne[0] == 0 || x->ne[0] % 2 || x->ne[3] != 1 ||
      r->dims == 0 || r->dims % 2 || r->dims > x->ne[0] || positions->ne[0] != x->ne[2] * 4 ||
      positions->ne[1] != 1 || positions->ne[2] != 1 || positions->ne[3] != 1 ||
      (out &&
       (out->encoding != Encoding::kF32 || out->layout != Layout::kDense || out->ne != x->ne))) {
    return false;
  }
  if (r->sections[3] != 0 ||
      (r->sections[1] != r->sections[2] && r->sections[1] != r->sections[2] + 1)) {
    return false;
  }
  std::uint64_t total = x->ne[0];
  if (x->ne[1] == 0 || x->ne[2] == 0 || __builtin_mul_overflow(total, x->ne[1], &total) ||
      __builtin_mul_overflow(total, x->ne[2], &total) ||
      total > static_cast<std::uint64_t>(INT32_MAX) - 255U) {
    return false;
  }
  const std::uint64_t sections = std::uint64_t{r->sections[0]} + r->sections[1] + r->sections[2];
  return sections * 2 == r->dims;
}

// CheckGemmaNormRope's (gemma_norm.cc): a full even-width NEOX rotation, its parameters finite and
// positive, with F32 frequency factors or none (upstream's fused launcher reads the rotation's;
// Gemma 4's global layers).
bool AcceptsNormRope(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormRopeParams>(q);
  const ex::OperandFormat* freq = Operand(q, 3);
  if (!Built(q) || !p || (q.k == 0 || q.k % 2 != 0 || q.k > std::numeric_limits<int>::max()) ||
      (freq != nullptr && (freq->encoding != Encoding::kF32 || freq->layout != Layout::kDense))) {
    return false;
  }
  const ir::RopeParams& r = p->rope;
  const std::array values = {r.base,        r.scale,     r.ext_factor,
                             r.attn_factor, r.beta_fast, r.beta_slow};
  return r.mode == ir::RopeMode::kNeox && !r.inverse && !r.table && !r.llama3 &&
         !r.yarn_unrounded && r.rotated_dims == UINT32_MAX && r.llama4_scaling_beta == 0.0F &&
         r.llama4_scaling_orig_ctx == 0U && r.ext_factor >= 0.0F && r.offset == 0 &&
         r.dims == q.k && r.original_context > 0 &&
         std::ranges::all_of(values, [](float v) { return std::isfinite(v); }) && r.base > 1.0F &&
         r.scale > 0.0F && r.beta_fast > 0.0F && r.beta_slow > 0.0F && r.attn_factor > 0.0F &&
         std::isfinite(p->eps) && p->eps >= 0.0F;
}
// Upstream fused RMS norm loops over any positive int width.
bool AcceptsNormAdd(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormParams>(q);
  return Built(q) && q.k > 0 && q.k <= std::numeric_limits<int>::max() && p &&
         std::isfinite(p->eps) && p->eps >= 0;
}

bool AcceptsGroupedStore(const ex::CapabilityQuery& q) {
  const ex::OperandFormat* dst = Operand(q, 0);
  const ex::OperandFormat* src = Operand(q, 1);
  if (!Built(q) || dst == nullptr || src == nullptr) return false;
  return dst->encoding == Encoding::kF16 ||
         (dst->encoding == Encoding::kF32 && src->encoding == Encoding::kF32);
}

// Upstream's MMVQ for the product (the weights are operand 0).
bool Routed(const ex::CapabilityQuery& q) {
  const ex::OperandFormat* w = Operand(q, 0);
  return w != nullptr && MmvqRouted(w->encoding, q.arch, q.rows);
}
// Wide dense Q6_K projections (LM heads) on GB10 at 2..16 rows use
// llmp.vecq.dense (VecQMmaQ6KKernel, +7.5-8.1% over MMVQ on 5120x248320,
// single weight pass through 16 rows).
bool UsesWideQ6KMma(const ex::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  return !q.row_invariant && (q.features & ex::kF16Mma) != 0U && w != nullptr &&
         w->encoding == Encoding::kQ6_K && q.rows >= 2 && q.rows <= 16 && q.n >= 32768 &&
         (q.n % 16) == 0 && q.k <= 8192;
}

bool MmvqRowFootprintOk(const ex::CapabilityQuery& q) {
  if (q.n == 0) return true;
  const ex::OperandFormat* w = Operand(q, 0);
  if (w == nullptr) return false;
  const int rows_per_block = MmvqRowsPerBlockFor(w->encoding, q.k, q.rows);
  return rows_per_block >= 1 && (q.n % static_cast<std::uint64_t>(rows_per_block)) == 0;
}

bool AcceptsMmvq(const ex::CapabilityQuery& q) {
  return Built(q) && MmvqRowFootprintOk(q) &&
         (Routed(q) || (ex::HasMeasuredWinner(q, "ggml.mul_mat.mmvq") && q.rows <= 8));
}
bool AcceptsMulMatIdVecQ(const ex::CapabilityQuery& q) { return Built(q) && MmvqRowFootprintOk(q); }
// A D-092 exact verify's products (lower.cc lowers them through
// llmp.mul_mat*.mmvq_rows and llmp.mul_mat.mmvf_rows, each column with the
// one-column launch's arithmetic): requested by a row-invariant plan, and
// also used as the guarded row primitive when ordinary MMVQ's unguarded row
// block does not divide q.n (ne[1] % rows_per_block != 0).
bool AcceptsQuantRows(const ex::CapabilityQuery& q) {
  if (!Built(q) || q.rows < 1 || q.rows > static_cast<std::uint64_t>(kRowInvariantColumns)) {
    return false;
  }
  if (q.row_invariant) return true;
  if (MmvqRowFootprintOk(q)) return false;
  return Routed(q) || (ex::HasMeasuredWinner(q, "ggml.mul_mat.mmvq") && q.rows <= 8);
}
bool AcceptsQuantIdRows(const ex::CapabilityQuery& q) {
  if (!Built(q) || q.rows < 1 || q.rows > static_cast<std::uint64_t>(kRowInvariantColumns)) {
    return false;
  }
  return q.row_invariant || !MmvqRowFootprintOk(q);
}
bool AcceptsMmq(const ex::CapabilityQuery& q) {
  return Built(q) && (!Routed(q) || ex::HasMeasuredWinner(q, "ggml.mul_mat.mmq"));
}
bool AcceptsFloatProduct(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  return Built(q) && (!p || p->hint == ir::ProductHint::kNone);
}
bool AcceptsCublasProduct(const ex::CapabilityQuery& q) {
  if (!AcceptsFloatProduct(q)) return false;
  const auto* input = Operand(q, 1);
  if (!input) return false;
  const auto* out = Operand(q, ex::kOutputOperand);
  const bool f16_out = out != nullptr && out->encoding == Encoding::kF16;
  if (input->encoding == Encoding::kF32) return !f16_out;
  if (input->encoding != Encoding::kF16) return false;
  const auto* weight = Operand(q, 0);
  const auto p = ParamsOf<ir::ProductParams>(q);
  return weight && weight->encoding == Encoding::kF16 && (q.features & ex::kF16Mma) != 0U &&
         (!p || (p->accumulate != ir::Accumulate::kF32 &&
                 p->arithmetic != ir::ProductArithmetic::kTf32F32));
}
bool AcceptsFloatRows(const ex::CapabilityQuery& q) {
  return q.row_invariant && Built(q) && q.rows >= 1 &&
         q.rows <= static_cast<std::uint64_t>(kRowInvariantColumns) && AcceptsFloatProduct(q);
}
// A deliberately narrow, packed two-dimensional descriptor domain. The
// physical column count comes from the actual operands, never owner counts.
// Tuning is a separate exact-shape opt-in; ordinary products are unchanged.
bool AcceptsBf16VectorProduct(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  if (!Built(q) || !p || q.params.size() > ir::kMaxParamBytes ||
      !std::ranges::all_of(q.params.subspan(sizeof(*p)),
                           [](std::byte value) { return value == std::byte{0}; }) ||
      p->accumulate != ir::Accumulate::kDefault || p->hint != ir::ProductHint::kNone ||
      p->reserved[0] || p->reserved[1] || q.rows < 1 || q.rows > 8 || q.k == 0 || q.k % 2 != 0 ||
      q.n == 0 || q.n % 2 != 0)
    return false;
  const auto packed = [&](std::uint8_t index, Encoding encoding, std::uint64_t columns,
                          std::uint64_t rows, std::uint64_t element) {
    const auto* op = Operand(q, index);
    constexpr auto max = static_cast<std::uint64_t>(INT32_MAX);
    if (!op || op->encoding != encoding || op->layout != Layout::kDense || !op->memory ||
        columns > max / element || rows > max / (columns * element) ||
        op->ne != std::array<std::uint64_t, 4>{columns, rows, 1, 1})
      return false;
    const auto pitch = columns * element;
    const auto bytes = pitch * rows;
    const auto& m = *op->memory;
    const auto alignment = 2 * element;
    return m.nb == std::array<std::uint64_t, 4>{element, pitch, bytes, bytes} &&
           m.root_alignment >= alignment && m.root_alignment % alignment == 0 &&
           m.view_offset % alignment == 0;
  };
  // Require the output-typed pin, even though legacy TunedShape entries may
  // omit it for other implementations; or general shapes on GB10 or with option.
  const bool pinned = std::ranges::any_of(q.tuned, [&](const ex::TunedShape& t) {
    return t.implementation == kMulMatVecFRows && t.rows == q.rows && t.k == q.k && t.n == q.n &&
           t.output_encoding == Encoding::kF32;
  });
  const bool shape_ok = q.k >= 256 && (q.k % 256) == 0 && q.n > 0;
  // On Ampere+ (sm_80+), vectorized BF16 GEMV (llmp.mul_mat.mmvf_rows) beats
  // upstream MMF at 2..4 rows (INK-10 for M=2; Track2-BF16 for M=2..4).
  const bool bf16_small = (q.features & ex::kBf16Mma) != 0U && q.rows >= 2 && q.rows <= 4;
  if (!pinned && !(shape_ok && (OptionEnabled(q, "bf16_vec_rows") || bf16_small))) return false;
  return packed(0, Encoding::kBF16, q.k, q.n, 2) && packed(1, Encoding::kF32, q.k, q.rows, 4) &&
         packed(ex::kOutputOperand, Encoding::kF32, q.n, q.rows, 4);
}

bool AcceptsBf16Vec128(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  const std::uint64_t max_rows =
      q.row_invariant ? static_cast<std::uint64_t>(kRowInvariantColumns) : 8ULL;
  if (!Built(q) || !p || (q.features & ex::kBf16Mma) == 0U || q.rows < 1 || q.rows > max_rows ||
      q.k < 64 || (q.k < 256 && (q.k % 16) != 0) || (q.k % 8) != 0 || q.n == 0 ||
      q.params.size() > ir::kMaxParamBytes ||
      !std::ranges::all_of(q.params.subspan(sizeof(*p)),
                           [](std::byte value) { return value == std::byte{0}; }) ||
      (p->accumulate != ir::Accumulate::kDefault && p->accumulate != ir::Accumulate::kF32) ||
      p->hint != ir::ProductHint::kNone || p->arithmetic == ir::ProductArithmetic::kTf32F32 ||
      p->reserved[0] || p->reserved[1])
    return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  if (!w ||
      (w->encoding != Encoding::kBF16 && w->encoding != Encoding::kF16 &&
       w->encoding != Encoding::kF32) ||
      !x ||
      (x->encoding != Encoding::kBF16 && x->encoding != Encoding::kF16 &&
       x->encoding != Encoding::kF32))
    return false;
  const std::uint64_t batches = w->ne[2];
  if (batches < 1 || batches > 65535 || w->ne[3] != 1) return false;
  if (batches == 1 && q.k < 128) return false;
  if (batches > 1 && (q.k % 16) != 0) return false;
  if (!q.row_invariant && batches == 1 &&
      (w->encoding != Encoding::kF32 || x->encoding != Encoding::kF32) && q.rows > 4)
    return false;
  if (!q.row_invariant && batches == 1 && w->encoding == Encoding::kBF16 &&
      x->encoding == Encoding::kF32 && std::ranges::any_of(q.tuned, [&](const ex::TunedShape& t) {
        return t.implementation == kMulMatVecFRows && t.rows == q.rows && t.k == q.k &&
               t.n == q.n && t.output_encoding == Encoding::kF32;
      })) {
    return false;
  }
  const auto strided3d = [&](std::uint8_t index, Encoding encoding, std::uint64_t columns,
                             std::uint64_t rows, std::uint64_t batch, std::uint64_t element,
                             std::uint64_t align) {
    const auto* op = Operand(q, index);
    if (!op || op->encoding != encoding || op->layout != Layout::kDense || !op->memory ||
        op->ne != std::array<std::uint64_t, 4>{columns, rows, batch, 1})
      return false;
    std::uint64_t pitch = 0;
    if (__builtin_mul_overflow(columns, element, &pitch)) return false;
    const auto& m = *op->memory;
    const bool align_ok =
        (m.root_alignment >= align && (m.root_alignment % align) == 0) ||
        (m.root_alignment == 0 && (op->binding.source == ex::OperandSource::kOther ||
                                   op->binding.source == ex::OperandSource::kUnknown));
    // Do not require nb[2] >= rows * nb[1]: Permute(q_nope, {0, 2, 1, 3}) has
    // nb[1] (token stride) larger than nb[2] (head stride).
    return m.nb[0] == element && m.nb[1] >= pitch && (m.nb[1] % align) == 0 &&
           (batch == 1 || (m.nb[2] % align) == 0) && align_ok && (m.view_offset % align) == 0;
  };
  const auto packed_out = [&](std::uint8_t index, Encoding encoding, std::uint64_t columns,
                              std::uint64_t rows, std::uint64_t batch, std::uint64_t element,
                              std::uint64_t align) {
    const auto* op = Operand(q, index);
    if (!op || op->encoding != encoding || op->layout != Layout::kDense || !op->memory ||
        op->ne != std::array<std::uint64_t, 4>{columns, rows, batch, 1})
      return false;
    std::uint64_t pitch = 0;
    std::uint64_t plane = 0;
    std::uint64_t bytes = 0;
    if (__builtin_mul_overflow(columns, element, &pitch) ||
        __builtin_mul_overflow(pitch, rows, &plane) || __builtin_mul_overflow(plane, batch, &bytes))
      return false;
    const auto& m = *op->memory;
    const bool align_ok =
        (m.root_alignment >= align && (m.root_alignment % align) == 0) ||
        (m.root_alignment == 0 && (op->binding.source == ex::OperandSource::kOther ||
                                   op->binding.source == ex::OperandSource::kUnknown));
    return m.nb == std::array<std::uint64_t, 4>{element, pitch, plane, bytes} && align_ok &&
           (m.view_offset % align) == 0;
  };
  const std::uint64_t w_elem = w->encoding == Encoding::kF32 ? 4 : 2;
  const std::uint64_t x_elem = x->encoding == Encoding::kF32 ? 4 : 2;
  return strided3d(0, w->encoding, q.k, q.n, batches, w_elem, 16) &&
         strided3d(1, x->encoding, q.k, q.rows, batches, x_elem, 16) &&
         packed_out(ex::kOutputOperand, Encoding::kF32, q.n, q.rows, batches, 4, 4);
}

bool AcceptsBf16VecAdd(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  const std::uint64_t max_rows =
      q.row_invariant ? static_cast<std::uint64_t>(kRowInvariantColumns) : 8ULL;
  if (!Built(q) || !p || (q.features & ex::kBf16Mma) == 0U || q.rows < 1 || q.rows > max_rows ||
      q.k < 128 || (q.k < 256 && (q.k % 16) != 0) || (q.k % 8) != 0 || q.n == 0 ||
      q.params.size() > ir::kMaxParamBytes ||
      !std::ranges::all_of(q.params.subspan(sizeof(*p)),
                           [](std::byte value) { return value == std::byte{0}; }) ||
      (p->accumulate != ir::Accumulate::kDefault && p->accumulate != ir::Accumulate::kF32) ||
      p->hint != ir::ProductHint::kNone || p->arithmetic == ir::ProductArithmetic::kTf32F32 ||
      p->reserved[0] || p->reserved[1])
    return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* bias = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!w ||
      (w->encoding != Encoding::kBF16 && w->encoding != Encoding::kF16 &&
       w->encoding != Encoding::kF32) ||
      !x ||
      (x->encoding != Encoding::kBF16 && x->encoding != Encoding::kF16 &&
       x->encoding != Encoding::kF32))
    return false;
  if (w->ne[2] != 1 || w->ne[3] != 1) return false;
  if (!q.row_invariant && (w->encoding != Encoding::kF32 || x->encoding != Encoding::kF32) &&
      q.rows > 8)
    return false;
  const auto strided2d = [&](const ex::OperandFormat* op, Encoding encoding, std::uint64_t columns,
                             std::uint64_t rows, std::uint64_t element, std::uint64_t align) {
    if (!op || op->encoding != encoding || op->layout != Layout::kDense || !op->memory ||
        op->ne != std::array<std::uint64_t, 4>{columns, rows, 1, 1})
      return false;
    std::uint64_t pitch = 0;
    if (__builtin_mul_overflow(columns, element, &pitch)) return false;
    const auto& m = *op->memory;
    return m.nb[0] == element && (rows == 1 || m.nb[1] >= pitch) && (m.nb[1] % align) == 0 &&
           (m.root_alignment == 0 ||
            (m.root_alignment >= align && (m.root_alignment % align) == 0)) &&
           (m.view_offset % align) == 0;
  };
  if (!out || out->encoding != Encoding::kF32 || out->layout != Layout::kDense || !out->memory ||
      out->ne != std::array<std::uint64_t, 4>{q.n, q.rows, 1, 1})
    return false;
  {
    std::uint64_t pitch = 0;
    std::uint64_t bytes = 0;
    if (__builtin_mul_overflow(q.n, 4ULL, &pitch) || __builtin_mul_overflow(pitch, q.rows, &bytes))
      return false;
    const auto& om = *out->memory;
    if (om.nb != std::array<std::uint64_t, 4>{4, pitch, bytes, bytes} ||
        (om.root_alignment != 0 && (om.root_alignment < 4 || (om.root_alignment % 4) != 0)) ||
        (om.view_offset % 4) != 0)
      return false;
  }
  const std::uint64_t w_elem = w->encoding == Encoding::kF32 ? 4 : 2;
  const std::uint64_t x_elem = x->encoding == Encoding::kF32 ? 4 : 2;
  if (!strided2d(w, w->encoding, q.k, q.n, w_elem, 16) ||
      !strided2d(x, x->encoding, q.k, q.rows, x_elem, 16))
    return false;
  if (!bias || (bias->ne[1] != 1 && bias->ne[1] != q.rows)) return false;
  return strided2d(bias, Encoding::kF32, q.n, bias->ne[1], 4, 4);
}

bool AcceptsBf16Siblings(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  if (!Built(q) || !p || q.row_invariant || (q.features & ex::kBf16Mma) == 0U || q.rows < 1 ||
      q.rows > 4 || q.k < 256 || (q.k % 16) != 0 || q.n == 0 ||
      q.params.size() > ir::kMaxParamBytes ||
      !std::ranges::all_of(q.params.subspan(sizeof(*p)),
                           [](std::byte value) { return value == std::byte{0}; }) ||
      (p->accumulate != ir::Accumulate::kDefault && p->accumulate != ir::Accumulate::kF32) ||
      p->hint != ir::ProductHint::kNone || p->arithmetic == ir::ProductArithmetic::kTf32F32 ||
      p->reserved[0] || p->reserved[1]) {
    return false;
  }
  std::size_t n_inputs = 0;
  std::size_t n_outputs = 0;
  for (const auto& op : q.operands) {
    if (op.operand >= ex::kOutputOperand) {
      ++n_outputs;
    } else {
      ++n_inputs;
    }
  }
  if (n_outputs < 2 || n_outputs > static_cast<std::size_t>(kBf16SiblingsMax) ||
      n_inputs != n_outputs + 1) {
    return false;
  }
  const auto packed64 = [&](std::uint8_t index, Encoding encoding, std::uint64_t columns,
                            std::uint64_t rows, std::uint64_t element, std::uint64_t align) {
    const auto* op = Operand(q, index);
    if (!op || op->encoding != encoding || op->layout != Layout::kDense || !op->memory ||
        op->ne != std::array<std::uint64_t, 4>{columns, rows, 1, 1}) {
      return false;
    }
    std::uint64_t pitch = 0;
    std::uint64_t bytes = 0;
    if (__builtin_mul_overflow(columns, element, &pitch) ||
        __builtin_mul_overflow(pitch, rows, &bytes)) {
      return false;
    }
    const auto& m = *op->memory;
    return m.nb == std::array<std::uint64_t, 4>{element, pitch, bytes, bytes} &&
           (m.root_alignment == 0 ||
            (m.root_alignment >= align && m.root_alignment % align == 0)) &&
           m.view_offset % align == 0;
  };
  const auto* w0 = Operand(q, 0);
  if (!w0 || (w0->encoding != Encoding::kBF16 && w0->encoding != Encoding::kF16)) return false;
  const Encoding w_enc = w0->encoding;
  if (!packed64(static_cast<std::uint8_t>(n_outputs), Encoding::kF32, q.k, q.rows, 4, 16)) {
    return false;
  }
  Bf16SiblingsLayout layout{};
  layout.rows = static_cast<std::int64_t>(q.rows);
  layout.count = static_cast<int>(n_outputs);
  for (std::size_t i = 0; i < n_outputs; ++i) {
    const auto* wi = Operand(q, static_cast<std::uint8_t>(i));
    if (!wi || wi->ne[1] == 0) return false;
    const std::uint64_t ni = wi->ne[1];
    if (w_enc == Encoding::kBF16 && std::ranges::any_of(q.tuned, [&](const ex::TunedShape& t) {
          return t.implementation == kMulMatVecFRows && t.rows == q.rows && t.k == q.k &&
                 t.n == ni && t.output_encoding == Encoding::kF32;
        })) {
      return false;
    }
    if (!packed64(static_cast<std::uint8_t>(i), w_enc, q.k, ni, 2, 32) ||
        !packed64(static_cast<std::uint8_t>(ex::kOutputOperand + i), Encoding::kF32, ni, q.rows, 4,
                  4)) {
      return false;
    }
    layout.n[i] = static_cast<std::int64_t>(ni);
  }
  const std::uint64_t total_bytes = layout.bytes();
  return total_bytes > 0 && total_bytes <= static_cast<std::uint64_t>(INT32_MAX);
}

bool AcceptsMxfp8Siblings(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  if (!Built(q) || !p || q.row_invariant || q.rows < 1 ||
      std::cmp_greater(q.rows, kMxfp8VecWaveColumns) || q.k == 0 || (q.k % 32) != 0 ||
      q.k > INT32_MAX || q.n == 0 || q.params.size() > ir::kMaxParamBytes ||
      !std::ranges::all_of(q.params.subspan(sizeof(*p)),
                           [](std::byte value) { return value == std::byte{0}; }) ||
      (p->accumulate != ir::Accumulate::kDefault && p->accumulate != ir::Accumulate::kF32) ||
      p->hint != ir::ProductHint::kNone || p->reserved[0] || p->reserved[1]) {
    return false;
  }
  std::size_t n_inputs = 0;
  std::size_t n_outputs = 0;
  for (const auto& op : q.operands) {
    if (op.operand >= ex::kOutputOperand) {
      ++n_outputs;
    } else {
      ++n_inputs;
    }
  }
  if (n_outputs < 2 || n_outputs > static_cast<std::size_t>(kMxfp8SiblingsMax) ||
      n_inputs != n_outputs + 1) {
    return false;
  }
  const auto* x = Operand(q, static_cast<std::uint8_t>(n_outputs));
  if (!x || x->encoding != Encoding::kF32 || x->layout != Layout::kDense) return false;
  if (x->ne[0] != 0) {
    if (x->ne != std::array{q.k, q.rows, std::uint64_t{1}, std::uint64_t{1}} ||
        !KnownAligned(*x, 16)) {
      return false;
    }
    if (x->memory &&
        (x->memory->nb[0] != 4 || x->memory->nb[1] % 16 != 0 || x->memory->nb[1] / 4 > INT32_MAX)) {
      return false;
    }
  }
  Mxfp8SiblingsLayout layout{};
  layout.rows = static_cast<std::int64_t>(q.rows);
  layout.count = static_cast<int>(n_outputs);
  std::uint64_t total_blocks = 0;
  std::uint64_t total_n = 0;
  for (std::size_t i = 0; i < n_outputs; ++i) {
    const auto* wi = Operand(q, static_cast<std::uint8_t>(i));
    const auto* oi = Operand(q, static_cast<std::uint8_t>(ex::kOutputOperand + i));
    if (!wi || wi->encoding != Encoding::kMxfp8) return false;
    if (wi->layout == Layout::kScaleAtoms) {
      if (q.k % 128 != 0) return false;
    } else if (wi->layout != Layout::kSplit) {
      return false;
    }
    if (wi->ne[0] == 0) continue;
    if (wi->ne[0] != q.k || wi->ne[1] == 0 || wi->ne[2] != 1 || wi->ne[3] != 1 ||
        (wi->memory && (wi->memory->is_view || wi->memory->view_offset != 0))) {
      return false;
    }
    const std::uint64_t ni = wi->ne[1];
    if (ni > static_cast<std::uint64_t>(INT32_MAX) - 16U) return false;
    if (oi && (oi->encoding != Encoding::kF32 || oi->layout != Layout::kDense ||
               oi->ne != std::array{ni, q.rows, std::uint64_t{1}, std::uint64_t{1}} ||
               !NativePacked(*oi, 4) || !KnownAligned(*oi, 4))) {
      return false;
    }
    layout.n[i] = static_cast<std::int64_t>(ni);
    total_n += ni;
    total_blocks += (ni + 3U) / 4U;
  }
  if (std::cmp_greater(q.rows, kMxfp8VecColumns) && q.multiprocessors > 0 &&
      ((total_n + 127U) / 128U) >= static_cast<std::uint64_t>(q.multiprocessors)) {
    return false;
  }
  if (total_blocks > static_cast<std::uint64_t>(INT32_MAX)) return false;
  const std::uint64_t total_bytes = layout.bytes();
  return total_bytes == 0 || total_bytes <= static_cast<std::uint64_t>(INT32_MAX);
}

bool AcceptsFloatProductFusion(const ex::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  // Upstream MMVF's one-column F16 case on NVIDIA: even K and a
  // single matrix make every dense row pitch half2 aligned and src0_small.
  return Built(q) && q.rows == 1 && q.k % 2 == 0 && w != nullptr && w->ne[2] == 1 && w->ne[3] == 1;
}
bool AcceptsFloatSwiGlu(const ex::CapabilityQuery& q) {
  const auto g = ParamsOf<ir::GluParams>(q);
  return AcceptsFloatProductFusion(q) && g && g->kind == ir::GluKind::kSwiGlu && !g->swapped;
}
bool AcceptsHadamard(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  return Built(q) && p && p->hint == ir::ProductHint::kHadamard && q.k == q.n;
}
// MulMatVecQGluFusible (mul_mat_q.cu): one column, a device past Pascal,
// gate and up weights of one type (operands 0 and 1), MMVQ selected for
// the up product, and the GLU it fuses.
bool QuantGlu(const ex::CapabilityQuery& q, ir::GluKind kind) {
  const auto g = ParamsOf<ir::GluParams>(q);
  const ex::OperandFormat* gate = Operand(q, 0);
  const ex::OperandFormat* up = Operand(q, 1);
  if (!Built(q) || !g || g->kind != kind || g->swapped || q.arch <= 60 || gate == nullptr ||
      up == nullptr || gate->encoding != up->encoding)
    return false;
  if (q.rows == 1) return Routed(q);
  return q.row_invariant && q.rows >= 1 &&
         q.rows <= static_cast<std::uint64_t>(kRowInvariantColumns) &&
         MmvqRouted(gate->encoding, q.arch, 1);
}
bool AcceptsQuantGeGlu(const ex::CapabilityQuery& q) {
  return QuantGlu(q, ir::GluKind::kGeGluTanh);
}
bool AcceptsQuantSwiGlu(const ex::CapabilityQuery& q) { return QuantGlu(q, ir::GluKind::kSwiGlu); }
// MulMatQGluFusible (mul_mat_q.cu): Turing+ MMA for upstream-fused types,
// Ampere+ INT8 MMA (kInt8Mma | kBf16Mma) for INT8-MMA-fused types, whole-tile
// output rows (n % 128 == 0), MMQ selected (!Routed), gate and up weights of
// one MMQ-fusion-supported type, and the GLU it fuses.
bool QuantMmqGlu(const ex::CapabilityQuery& q, ir::GluKind kind) {
  const auto g = ParamsOf<ir::GluParams>(q);
  const ex::OperandFormat* gate = Operand(q, 0);
  const ex::OperandFormat* up = Operand(q, 1);
  if (!Built(q) || q.row_invariant || !g || g->kind != kind || g->swapped || q.rows <= 1 ||
      q.n == 0 || q.n % 128 != 0 || (q.features & ex::kInt8Mma) == 0U || gate == nullptr ||
      up == nullptr || gate->encoding != up->encoding || Routed(q)) {
    return false;
  }
  const Encoding enc = gate->encoding;
  const bool int8_mma_only = enc == Encoding::kQ4_0 || enc == Encoding::kQ4_1 ||
                             enc == Encoding::kQ5_0 || enc == Encoding::kQ5_1 ||
                             enc == Encoding::kQ2_K || enc == Encoding::kQ3_K ||
                             enc == Encoding::kIQ4_NL;
  if (int8_mma_only) {
    if ((q.features & ex::kBf16Mma) == 0U) {
      return false;
    }
    if ((enc == Encoding::kQ4_0 || enc == Encoding::kQ4_1 || enc == Encoding::kQ5_0 ||
         enc == Encoding::kQ5_1) &&
        (q.k == 0 || q.k % 256 != 0)) {
      return false;
    }
  }
  return true;
}
bool AcceptsQuantMmqGeGlu(const ex::CapabilityQuery& q) {
  return QuantMmqGlu(q, ir::GluKind::kGeGluTanh);
}
bool AcceptsQuantMmqSwiGlu(const ex::CapabilityQuery& q) {
  return QuantMmqGlu(q, ir::GluKind::kSwiGlu);
}
bool AcceptsMmqAdd(const ex::CapabilityQuery& q) {
  const auto* residual = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  return Built(q) && !q.row_invariant && q.rows > 1 && q.n > 0 && !Routed(q) &&
         residual != nullptr && residual->encoding == Encoding::kF32 &&
         residual->layout == Layout::kDense &&
         residual->ne == std::array<std::uint64_t, 4>{q.n, q.rows, 1, 1} && out != nullptr &&
         out->encoding == Encoding::kF32 && out->layout == Layout::kDense &&
         out->ne == std::array<std::uint64_t, 4>{q.n, q.rows, 1, 1};
}
bool MmqGluProduct(const ex::CapabilityQuery& q, bool with_add) {
  const auto g = ParamsOf<ir::GluParams>(q);
  const auto* w = Operand(q, 0);
  if (!Built(q) || q.row_invariant || q.rows <= 1 || Routed(q) || !g || g->swapped ||
      q.operands.size() != (with_add ? 5U : 4U) || q.k == 0 || q.k % 4 != 0 || w == nullptr ||
      w->encoding == Encoding::kMxfp4 || w->encoding == Encoding::kNvfp4) {
    return false;
  }
  switch (g->kind) {
    case ir::GluKind::kSwiGlu:
    case ir::GluKind::kGeGluTanh:
    case ir::GluKind::kSwiGluClamp:
      return true;
    case ir::GluKind::kSwiGluOai:
      return g->limit == 7.0F;
    default:
      return false;
  }
}
bool AcceptsMmqGluProduct(const ex::CapabilityQuery& q) { return MmqGluProduct(q, false); }
bool AcceptsMmqGluProductAdd(const ex::CapabilityQuery& q) { return MmqGluProduct(q, true); }

bool ExpertBiasValid(const ex::OperandFormat* bias, std::uint64_t n, std::uint64_t experts) {
  if (bias == nullptr) return true;
  if (bias->encoding != Encoding::kF32 || bias->layout != Layout::kDense || bias->ne[0] != n ||
      bias->ne[1] != experts || bias->ne[2] != 1 || bias->ne[3] != 1) {
    return false;
  }
  if (bias->memory) {
    const auto pitch = n * sizeof(float);
    const auto bytes = pitch * experts;
    if (bias->memory->nb != std::array<std::uint64_t, 4>{sizeof(float), pitch, bytes, bytes}) {
      return false;
    }
  }
  return true;
}

// Upstream get_mmvq_mmid_max_batch(type, cc) on NVIDIA (mmvq.cu:150-296):
// Volta (cc 700) and Ada+ (arch >= 89) support up to 8; Turing/Ampere
// (75 <= arch < 89) and Pascal-older (arch < 75) have per-quant caps.
std::uint64_t MmvqMmidMaxBatch(Encoding encoding, std::uint32_t arch) {
  switch (arch * 10) {
    case 700:  // Volta (GGML_CUDA_CC_VOLTA)
      return 8;
    default:
      break;
  }
  if (arch >= 89) return 8;
  if (arch >= 75) {
    switch (encoding) {
      case Encoding::kIQ2_S:
      case Encoding::kIQ3_XXS:
      case Encoding::kMxfp4:
      case Encoding::kQ2_K:
        return 7;
      case Encoding::kIQ3_S:
        return 6;
      case Encoding::kQ3_K:
        return 5;
      default:
        return 8;
    }
  }
  switch (encoding) {
    case Encoding::kIQ1_S:
    case Encoding::kIQ1_M:
    case Encoding::kIQ4_NL:
    case Encoding::kQ4_0:
    case Encoding::kQ4_1:
    case Encoding::kQ5_0:
    case Encoding::kQ5_1:
      return 6;
    case Encoding::kIQ2_XS:
    case Encoding::kIQ2_XXS:
    case Encoding::kIQ4_XS:
    case Encoding::kQ4_K:
    case Encoding::kQ5_K:
      return 5;
    case Encoding::kIQ2_S:
    case Encoding::kIQ3_S:
    case Encoding::kIQ3_XXS:
    case Encoding::kMxfp4:
    case Encoding::kQ2_K:
    case Encoding::kQ3_K:
    case Encoding::kQ6_K:
    case Encoding::kQ8_0:
      return 4;
    default:
      return 8;
  }
}

bool AcceptsMulMatIdVecQGlu(const ex::CapabilityQuery& q) {
  if (!Built(q) || q.arch <= 60 || q.rows < 1 || q.rows > 8 || !Routed(q) || !MmvqRowFootprintOk(q))
    return false;
  const auto p = ParamsOf<ir::MoeExpertsParams>(q);
  if (!p || p->glu.swapped || p->scale_input || p->stacked_gate_up || p->expert_scales ||
      !std::isfinite(p->glu.limit))
    return false;
  const bool glu_ok =
      ((p->glu.kind == ir::GluKind::kSwiGlu || p->glu.kind == ir::GluKind::kGeGluTanh) &&
       p->glu.limit == 0.0F) ||
      (p->glu.kind == ir::GluKind::kSwiGluClamp && p->glu.limit > 0.0F) ||
      (p->glu.kind == ir::GluKind::kSwiGluOai && p->glu.limit == 7.0F);
  if (!glu_ok) return false;
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  const auto* x = Operand(q, 2);
  const auto* ids = Operand(q, 3);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!gate || !up || !x || !ids || gate->encoding != up->encoding || gate->layout != up->layout ||
      gate->ne != up->ne || gate->ne[3] != 1 || x->ne[0] != gate->ne[0] || x->ne[1] != q.rows ||
      x->ne[2] != 1 || x->ne[3] != 1 || ids->ne[0] < 1 || ids->ne[1] != q.rows || ids->ne[2] != 1 ||
      ids->ne[3] != 1) {
    return false;
  }
  if (q.rows > MmvqMmidMaxBatch(gate->encoding, q.arch)) return false;
  // Measured on GB10 (F4c, f4c-mrun3): mul_mat_vec_q_moe<type, 2, true> with
  // use_gate=true wins at rows <= 2 for MXFP4 and rows <= 4 for K-quants, and
  // spills past that (where bias-only mul_mat_id_add still wins through rows=8).
  if (gate->encoding == Encoding::kMxfp4 ? q.rows > 2 : q.rows > 4) return false;
  if (out != nullptr && (out->encoding != Encoding::kF32 || out->layout != Layout::kDense)) {
    return false;
  }
  if (gate->memory && up->memory && gate->memory->nb != up->memory->nb) return false;
  return ExpertBiasValid(Operand(q, 4), gate->ne[1], gate->ne[2]) &&
         ExpertBiasValid(Operand(q, 5), gate->ne[1], gate->ne[2]);
}

bool AcceptsMulMatIdVecQAdd(const ex::CapabilityQuery& q) {
  if (!Built(q) || q.arch <= 60 || q.rows < 1 || q.rows > 8 || !Routed(q) || !MmvqRowFootprintOk(q))
    return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  const auto* bias = Operand(q, 3);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!w || !x || !ids || !bias || w->ne[3] != 1 || x->ne[0] != w->ne[0] || x->ne[2] != q.rows ||
      x->ne[3] != 1 || ids->ne[0] < 1 || ids->ne[1] != q.rows || ids->ne[2] != 1 ||
      ids->ne[3] != 1 || (x->ne[1] != 1 && x->ne[1] != ids->ne[0])) {
    return false;
  }
  if (q.rows > MmvqMmidMaxBatch(w->encoding, q.arch)) return false;
  // On Blackwell, MXFP4 at rows > 4 prefers tensor-core MMQ over vector MMVQ
  // (F4c, f4c-ab6: forcing MXFP4 rows=8 into MMVQ regressed gpt-oss-20b C8 by -5.8%).
  if (w->encoding == Encoding::kMxfp4 && q.rows > 4) return false;
  if (out != nullptr && (out->encoding != Encoding::kF32 || out->layout != Layout::kDense)) {
    return false;
  }
  return ExpertBiasValid(bias, w->ne[1], w->ne[2]);
}

// The GLU node's kind, of two sources (split), not swapped.
bool Glu(const ex::CapabilityQuery& q, ir::GluKind kind) {
  const auto g = ParamsOf<ir::GluParams>(q);
  return Built(q) && g && g->kind == kind && !g->swapped && Has(q, 1);
}
// GGML's split GLUs write F32.
bool GgmlGlu(const ex::CapabilityQuery& q, ir::GluKind kind) {
  const auto* out = Operand(q, ex::kOutputOperand);
  return Glu(q, kind) && (out == nullptr || out->encoding == Encoding::kF32);
}
bool AcceptsGeGlu(const ex::CapabilityQuery& q) { return GgmlGlu(q, ir::GluKind::kGeGluTanh); }
bool AcceptsSwiGlu(const ex::CapabilityQuery& q) { return GgmlGlu(q, ir::GluKind::kSwiGlu); }
bool AcceptsSwiGluClamp(const ex::CapabilityQuery& q) {
  return GgmlGlu(q, ir::GluKind::kSwiGluClamp);
}
// fused.add_id (CheckAddId): F32 a [n, U, T], b [n, E], I32 ids [U, T];
// T within the grid's y.
bool AcceptsAddId(const ex::CapabilityQuery& q) {
  const auto* a = Operand(q, 0);
  const auto* b = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  if (!Built(q) || a == nullptr || b == nullptr || ids == nullptr) return false;
  return a->ne[3] == 1 && b->ne[0] == a->ne[0] && b->ne[2] == 1 && b->ne[3] == 1 &&
         ids->ne == std::array<std::uint64_t, 4>{a->ne[1], a->ne[2], 1, 1} && a->ne[2] <= 65535 &&
         a->ne[1] <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
}
bool AcceptsSwiGluOai(const ex::CapabilityQuery& q) {
  const auto g = ParamsOf<ir::GluParams>(q);
  return GgmlGlu(q, ir::GluKind::kSwiGluOai) && g && g->limit > 0.0F && std::isfinite(g->limit);
}
bool AcceptsGluRelu2(const ex::CapabilityQuery& q) {
  const auto g = ParamsOf<ir::GluParams>(q);
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!GgmlGlu(q, ir::GluKind::kRelu2) || !g || !gate || !up || !out || g->limit != 0.0F ||
      g->up_limit != 0.0F || gate->ne != up->ne || out->ne != up->ne ||
      out->encoding != Encoding::kF32 || out->layout != Layout::kDense)
    return false;
  if (!NativePacked(*up, 4) || !NativePacked(*out, 4) || !KnownAligned(*up, 16) ||
      !KnownAligned(*out, 16))
    return false;
  std::uint64_t elements = 1;
  for (std::size_t d = 0; d < 4; ++d) {
    if (up->ne[d] == 0 || __builtin_mul_overflow(elements, up->ne[d], &elements)) return false;
  }
  return elements % 4 == 0 && (elements / 4) <= static_cast<std::uint64_t>(INT32_MAX) * 256;
}
bool AcceptsSwiGluSoftcap(const ex::CapabilityQuery& q) {
  const auto g = ParamsOf<ir::GluParams>(q);
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  if (!GgmlGlu(q, ir::GluKind::kSwiGluSoftcap) || !g || !gate || !up || !(g->limit > 0.0F) ||
      !std::isfinite(g->limit) || !(g->up_limit > 0.0F) || !std::isfinite(g->up_limit) ||
      gate->ne != up->ne)
    return false;
  std::uint64_t elements = 1;
  for (std::size_t d = 0; d < 4; ++d) {
    if (gate->ne[d] == 0 || (d < 3 && gate->ne[d] > INT32_MAX) ||
        __builtin_mul_overflow(elements, gate->ne[d], &elements))
      return false;
    if (gate->memory && gate->memory->nb[d] % 4 != 0) return false;
    if (up->memory && up->memory->nb[d] % 4 != 0) return false;
  }
  return elements <= static_cast<std::uint64_t>(INT32_MAX) * 256;
}

// Packed elements of `bytes` each through its last wide axis.
bool PackedOf(const ex::OperandFormat* operand, std::uint64_t bytes) {
  if (operand == nullptr || !operand->memory) return false;
  for (std::size_t d = 0; d < 4; ++d) {
    if (operand->ne[d] == 0 || (operand->ne[d] > 1 && operand->memory->nb[d] != bytes))
      return false;
    bytes *= operand->ne[d];
  }
  return true;
}

constexpr bool IsAlwaysCublasQWeight(Encoding e) {
  return e == Encoding::kQ1_0 || e == Encoding::kIQ1_M || e == Encoding::kTQ1_0 ||
         e == Encoding::kTQ2_0 || e == Encoding::kQ8_1 || e == Encoding::kQ8_K;
}

constexpr bool IsCodebookCublasQWeight(Encoding e) {
  return e == Encoding::kIQ1_S || e == Encoding::kIQ2_XXS || e == Encoding::kIQ2_XS ||
         e == Encoding::kIQ2_S || e == Encoding::kIQ3_XXS || e == Encoding::kIQ3_S;
}

// Analytical capability-gated roofline crossover for codebook quants
// (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S): compares dequant-to-FP16 +
// cuBLAS FP32-accumulate GEMM against MMQ's LUT dequantization + INT8 MMA.
// Units: bytes / (GB/s) = ns; FLOPs / (TOPS * 1e3) = ns.
bool CublasQCodebookFaster(const ex::CapabilityQuery& q, const ex::OperandFormat& w,
                           const ex::OperandFormat& x, const format::EncodingInfo& info,
                           std::uint64_t w_elements) {
  if ((q.features & ex::kF16Mma) == 0U || q.rows < 64) return false;
  if (q.peak_bw_gbps <= 0.0f || q.peak_bf16_tops <= 0.0f || q.peak_int8_tops <= 0.0f) {
    return false;
  }
  // Cap transient FP16 weight scratch (2 * K * N * batches) at 512 MiB so huge
  // output heads do not blow up prefill workspace.
  constexpr std::uint64_t kMaxCublasQCodebookScratchBytes = 512ULL << 20U;
  if (w_elements > kMaxCublasQCodebookScratchBytes / 2U) return false;

  const std::uint64_t bs = info.ggml->block_elements;
  const std::uint64_t ts0 = info.ggml->block_bytes;
  const double weight_bytes = static_cast<double>(w_elements / bs) * static_cast<double>(ts0);
  const double fp16_bytes = 2.0 * static_cast<double>(w_elements);
  const double flops = 2.0 * static_cast<double>(q.rows) * static_cast<double>(w.ne[0]) *
                       static_cast<double>(w.ne[1]) * static_cast<double>(x.ne[2]) *
                       static_cast<double>(x.ne[3]);
  constexpr double kEffBw = 0.78;
  constexpr double kEffBf16 = 0.78;
  constexpr double kEtaIq = 0.15;
  const double bw_denom = kEffBw * static_cast<double>(q.peak_bw_gbps);
  const double t_cublas_q = (weight_bytes + (2.0 * fp16_bytes)) / bw_denom +
                            flops / (kEffBf16 * static_cast<double>(q.peak_bf16_tops) * 1.0e3);
  const double t_mmq_iq =
      weight_bytes / bw_denom + flops / (kEtaIq * static_cast<double>(q.peak_int8_tops) * 1.0e3);
  return t_cublas_q < t_mmq_iq;
}

bool AcceptsMulMatCublasQ(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::ProductParams>(q);
  if (p && (p->hint != ir::ProductHint::kNone || p->reserved[0] || p->reserved[1] ||
            p->arithmetic_reserved[0] || p->arithmetic_reserved[1] || p->arithmetic_reserved[2])) {
    return false;
  }
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!w) return false;
  const auto info = format::Info(w->encoding);
  if (!info.ggml || w->layout != Layout::kGgmlBlocks) return false;
  const bool always_cublas = IsAlwaysCublasQWeight(w->encoding);
  const bool codebook_cublas = IsCodebookCublasQWeight(w->encoding);
  if (!always_cublas && !codebook_cublas) {
    return false;
  }
  if (w->ne[0] == 0) return always_cublas;  // shape-free probe
  if (!x || !out) return false;

  if (w->ne[0] == 0 || w->ne[1] == 0 || w->ne[2] == 0 || w->ne[3] == 0) return false;
  if (x->ne[0] == 0 || x->ne[1] == 0 || x->ne[2] == 0 || x->ne[3] == 0) return false;
  if (w->ne[0] != x->ne[0]) return false;
  if (out->ne != std::array<std::uint64_t, 4>{w->ne[1], x->ne[1], x->ne[2], x->ne[3]}) return false;
  if (x->ne[2] % w->ne[2] != 0 || x->ne[3] % w->ne[3] != 0) return false;

  const std::uint64_t bs = info.ggml->block_elements;
  const std::uint64_t ts0 = info.ggml->block_bytes;
  const std::uint64_t align =
      (w->encoding == Encoding::kQ8_1 || w->encoding == Encoding::kQ8_K) ? 4U : 2U;
  if (w->ne[0] % bs != 0) return false;
  if (w->ne[0] > INT32_MAX || w->ne[1] > INT32_MAX || x->ne[1] > INT32_MAX) return false;
  if (out->ne[2] > (65535ULL * 16) - 15 || out->ne[3] > (65535ULL * 16) - 15) return false;
  if (x->ne[2] * x->ne[3] > INT32_MAX) return false;

  std::uint64_t w_elements = 0;
  if (__builtin_mul_overflow(w->ne[0] * w->ne[1], w->ne[2] * w->ne[3], &w_elements)) return false;
  if (codebook_cublas && !CublasQCodebookFaster(q, *w, *x, info, w_elements)) {
    return false;
  }
  if (w->encoding == Encoding::kQ1_0) {
    if ((w_elements + 511) / 512 > INT32_MAX) return false;
  } else if (w->encoding == Encoding::kQ8_1) {
    if (w_elements / 32 > INT32_MAX) return false;
  } else {
    if (w_elements / 256 > INT32_MAX) return false;
  }

  std::uint64_t x_elements = 0;
  if (__builtin_mul_overflow(x->ne[0] * x->ne[1], x->ne[2] * x->ne[3], &x_elements)) return false;
  if ((x_elements + 255) / 256 > INT32_MAX) return false;

  std::uint64_t out_elements = 0;
  if (__builtin_mul_overflow(out->ne[0] * out->ne[1], out->ne[2] * out->ne[3], &out_elements))
    return false;
  if ((out_elements + 255) / 256 > INT32_MAX) return false;

  if (w->memory) {
    if (w->memory->nb[0] != ts0 || w->memory->nb[1] != (w->ne[0] / bs) * ts0 ||
        w->memory->nb[2] != w->memory->nb[1] * w->ne[1] ||
        w->memory->nb[3] != w->memory->nb[2] * w->ne[2]) {
      return false;
    }
    if (w->memory->view_offset % align != 0) return false;
    if (w->memory->root_alignment != 0 && w->memory->root_alignment % align != 0) return false;
  }

  if (x->memory) {
    if (!PackedOf(x, 4)) return false;
    if (x->memory->view_offset % 4 != 0) return false;
    if (x->memory->root_alignment != 0 && x->memory->root_alignment % 4 != 0) return false;
  }

  if (out->memory) {
    if (!PackedOf(out, 4)) return false;
    if (out->memory->view_offset % 4 != 0) return false;
    if (out->memory->root_alignment != 0 && out->memory->root_alignment % 4 != 0) return false;
  }

  return true;
}
// The existing two-dimensional BF16 kernel also covers packed activation
// batches by flattening their columns. Weight batches are not this operation.
bool AcceptsBf16MatrixProduct(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* out = Operand(q, kOut);
  if (!Built(q) || !p || !w || !x || !out) return false;
  const bool half_ok = (w->encoding == Encoding::kBF16 && x->encoding == Encoding::kBF16 &&
                        (out->encoding == Encoding::kF32 || out->encoding == Encoding::kBF16)) ||
                       (w->encoding == Encoding::kF16 && x->encoding == Encoding::kF16 &&
                        (out->encoding == Encoding::kF32 || out->encoding == Encoding::kF16));
  if (!half_ok || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] != x->ne[0] ||
      out->ne != std::array<std::uint64_t, 4>{w->ne[1], x->ne[1], x->ne[2], x->ne[3]} ||
      (p->accumulate != ir::Accumulate::kDefault && p->accumulate != ir::Accumulate::kF32) ||
      (p->hint != ir::ProductHint::kNone && p->hint != ir::ProductHint::kHadamard) ||
      p->reserved[0] || p->reserved[1])
    return false;
  constexpr auto max = static_cast<std::uint64_t>(INT32_MAX);
  std::uint64_t columns = 1;
  for (std::size_t axis = 1; axis < 4; ++axis)
    if (__builtin_mul_overflow(columns, x->ne[axis], &columns) || columns > max) return false;
  if (w->ne[0] > max || w->ne[1] > max) return false;
  const auto packed = [](const ex::OperandFormat* value) {
    if (value->layout != Layout::kDense || !value->memory) return false;
    std::uint64_t bytes =
        (value->encoding == Encoding::kBF16 || value->encoding == Encoding::kF16) ? 2 : 4;
    for (std::size_t axis = 0; axis < 4; ++axis)
      if (value->ne[axis] == 0 || (value->ne[axis] > 1 && value->memory->nb[axis] != bytes) ||
          __builtin_mul_overflow(bytes, value->ne[axis], &bytes))
        return false;
    return true;
  };
  return packed(w) && packed(x) && packed(out);
}
bool AcceptsBf16QuantMatrixProduct(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* out = Operand(q, kOut);
  if (!Built(q) || q.row_invariant || !p || !w || !x || !out) return false;
  const auto info = format::Info(w->encoding);
  if (!info.ggml || w->layout != Layout::kGgmlBlocks) return false;
  const bool half_ok = (x->encoding == Encoding::kBF16 &&
                        (out->encoding == Encoding::kF32 || out->encoding == Encoding::kBF16)) ||
                       (x->encoding == Encoding::kF16 &&
                        (out->encoding == Encoding::kF32 || out->encoding == Encoding::kF16));
  if (!half_ok) return false;
  const auto need_mma = x->encoding == Encoding::kF16 ? ex::kF16Mma : ex::kBf16Mma;
  if ((q.features & need_mma) == 0U) return false;
  if ((p->accumulate != ir::Accumulate::kDefault && p->accumulate != ir::Accumulate::kF32) ||
      p->hint != ir::ProductHint::kNone || p->reserved[0] || p->reserved[1]) {
    return false;
  }
  if (w->ne[0] == 0 || x->ne[0] == 0) return true;  // shape-free probe
  // Prefill only (rows > 16); decode rows <= 16 stay on quantized GEMV paths.
  if (x->ne[1] <= 16 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
      w->ne[0] != x->ne[0] || w->ne[1] == 0 ||
      out->ne != std::array<std::uint64_t, 4>{w->ne[1], x->ne[1], 1, 1}) {
    return false;
  }
  constexpr auto max = static_cast<std::uint64_t>(INT32_MAX);
  if (w->ne[0] > max || w->ne[1] > max || x->ne[1] > max) return false;
  std::uint64_t w_elems = 0;
  if (__builtin_mul_overflow(w->ne[0], w->ne[1], &w_elems)) return false;
  const std::uint64_t bs = info.ggml->block_elements;
  const std::uint64_t ts0 = info.ggml->block_bytes;
  if (bs == 0 || (w->ne[0] % bs) != 0) return false;
  if (w->memory) {
    const std::uint64_t row_bytes = (w->ne[0] / bs) * ts0;
    if (w->memory->nb[0] != ts0 || (w->ne[1] > 1 && w->memory->nb[1] != row_bytes)) return false;
  }
  const std::uint64_t out_elem = out->encoding == Encoding::kF32 ? 4U : 2U;
  return x->layout == Layout::kDense && out->layout == Layout::kDense && NativePacked(*x, 2) &&
         NativePacked(*out, out_elem) && KnownAligned(*x, 16) && KnownAligned(*out, 16);
}
bool AcceptsBf16LtProduct(const ex::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  return w != nullptr && w->encoding == Encoding::kBF16 && AcceptsBf16MatrixProduct(q);
}
// This named recipe never falls back to cuBLAS. It is requested only by a
// per-row arithmetic contract, so ordinary qualified BF16 dispatch is unchanged.
bool AcceptsInvariantBf16Product(const ex::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  return q.row_invariant && AcceptsBf16MatrixProduct(q) && w != nullptr && x != nullptr &&
         w->memory && w->binding.source == ex::OperandSource::kWholeWeight && !w->memory->is_view &&
         x->ne[2] == 1 && x->ne[3] == 1 && GemvBf16VectorExtents(w->ne[0], x->ne[1]);
}
// llmp.image.attention_mask_pack's (CheckAttentionMaskPack's bounds): a
// plane each image's ([C, R, 1, N]).
bool AcceptsMaskPack(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::MaskPackParams>(q);
  const auto* mask = Operand(q, 0);
  const auto* out = Operand(q, ex::kOutputOperand);
  return Built(q) && p && mask && out && mask->memory && mask->memory->nb[0] == 4 &&
         mask->memory->nb[3] % 4 == 0 && mask->ne[2] == 1 && mask->ne[3] >= 1 &&
         mask->ne[3] <= 65535 && p->cells % 256 == 0 && p->cells >= mask->ne[0] &&
         p->rows >= mask->ne[1] && p->rows <= 65535ULL * 1024 && PackedOf(out, 2) &&
         out->ne == ir::ShapeOf({p->cells, p->rows, 1, mask->ne[3]}).ne;
}
// llmp.image.rope_table's (CheckRopeTable's bounds).
bool AcceptsRopeTable(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RopeSectionsParams>(q);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->sections < 1 || p->sections > 3 || p->mode != ir::RopeMode::kNormal ||
      !std::isfinite(p->base) || p->base <= 0.0F || !PackedOf(out, 4))
    return false;
  std::uint64_t dims = 0;
  for (std::size_t i = 0; i < p->sections; ++i) {
    const auto* pos = Operand(q, static_cast<std::uint8_t>(i));
    if (p->dims.at(i) == 0 || p->dims.at(i) % 2 != 0 || pos == nullptr ||
        pos->encoding != Encoding::kI32 || !PackedOf(pos, 4) ||
        pos->ne != ir::ShapeOf({out->ne[2]}).ne)
      return false;
    dims += p->dims.at(i);
  }
  return dims <= 512 && out->ne == ir::ShapeOf({2, dims / 2, out->ne[2]}).ne;
}
// llmp.image.qk_attention's (CheckQkAttention's bounds): heads of 128.
bool AcceptsQkAttention(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::QkAttentionParams>(q);
  const auto* qs = Operand(q, 0);
  const auto* w = Operand(q, 1);
  const auto* k = Operand(q, 2);
  const auto* v = Operand(q, 3);
  const auto* mask = Operand(q, 4);
  const auto* table = Operand(q, 5);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || (q.features & ex::kBf16Mma) == 0U || !p || !std::isfinite(p->eps) ||
      p->eps < 0.0F || !std::isfinite(p->scale) || !PackedOf(qs, 2) || w == nullptr ||
      !PackedOf(w, w->encoding == Encoding::kF32 ? 4 : 2) || !PackedOf(k, 2) || !PackedOf(v, 2) ||
      !PackedOf(mask, 2) || !PackedOf(table, 4) || out == nullptr ||
      !PackedOf(out, out->encoding == Encoding::kF32 ? 4 : 2))
    return false;
  // Several images: the mask's planes, each image's rows the query's over
  // them.
  const std::uint64_t total = qs->ne[1];
  const std::uint64_t images = mask->ne[3];
  if (images == 0 || images > 65535 || total % images != 0) return false;
  const std::uint64_t rows = total / images;
  return qs->ne[0] % 128 == 0 && k->ne[0] % 128 == 0 && k->ne == v->ne && k->ne[1] == total &&
         qs->ne[2] == 1 && qs->ne[3] == 1 && k->ne[2] == 1 && k->ne[3] == 1 &&
         (qs->ne[0] / 128) % (k->ne[0] / 128) == 0 && w->ne == ir::ShapeOf({128}).ne &&
         table->ne == ir::ShapeOf({2, 64, total}).ne && mask->ne[0] >= (rows + 255) / 256 * 256 &&
         mask->ne[1] >= rows && mask->ne[2] == 1 && out->ne == qs->ne &&
         total <= static_cast<std::uint64_t>(INT32_MAX);
}
// llmp.image.layer_norm_modulate_split's and gated_residual_split's
// (their checks' bounds): packed rows [C, R] (or several images' [C, R,
// N], each image's split alike) and [C] vectors.
bool AcceptsSplitRows(const ex::CapabilityQuery& q, bool gated) {
  const auto p = ParamsOf<ir::SplitModulateParams>(q);
  const auto* x = Operand(q, 0);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || x == nullptr || out == nullptr ||
      !PackedOf(x, x->encoding == Encoding::kF32 ? 4 : 2) ||
      !PackedOf(out, out->encoding == Encoding::kF32 ? 4 : 2) || x->ne != out->ne ||
      x->ne[3] != 1 || p->split > x->ne[1] || x->ne[0] > 65536 ||
      x->ne[1] * x->ne[2] > static_cast<std::uint64_t>(INT32_MAX) || !std::isfinite(p->eps) ||
      p->eps < 0.0F)
    return false;
  if (gated) {
    const auto* branch = Operand(q, 1);
    if (branch == nullptr || branch->ne != x->ne ||
        !PackedOf(branch, branch->encoding == Encoding::kF32 ? 4 : 2) ||
        x->ne[0] * x->ne[1] * x->ne[2] > static_cast<std::uint64_t>(INT32_MAX))
      return false;
  }
  for (int i = gated ? 2 : 1; i < (gated ? 4 : 3); ++i) {
    const auto* v = Operand(q, static_cast<std::uint8_t>(i));
    if (v == nullptr || !PackedOf(v, 4) || v->ne != ir::ShapeOf({x->ne[0]}).ne) return false;
  }
  return true;
}
bool AcceptsModulateSplit(const ex::CapabilityQuery& q) { return AcceptsSplitRows(q, false); }
// llmp.image.swiglu_bf16's: a split SwiGLU of two operands of one shape
// and float type into BF16.
bool AcceptsSwiGluBf16(const ex::CapabilityQuery& q) {
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  return Glu(q, ir::GluKind::kSwiGlu) && gate && up && out && gate->encoding == up->encoding &&
         gate->ne == up->ne && out->ne == gate->ne;
}
bool AcceptsGeGluBf16(const ex::CapabilityQuery& q) {
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  return Glu(q, ir::GluKind::kGeGluTanh) && gate && up && out && gate->encoding == up->encoding &&
         gate->ne == up->ne && out->ne == gate->ne;
}
bool AcceptsAttentionF32(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  if (!Built(q) || (q.features & ex::kInt8Mma) == 0U || q.k != 128 || q.n != 128 || !p || p->tf32 ||
      !query || !key || !value || !mask || Has(q, 4) || p->max_bias != 0 || p->softcap != 0 ||
      p->sparse_any || p->n_kv_max != 0)
    return false;
  return query->ne[0] == 128 && key->ne[0] == 128 && value->ne == key->ne &&
         query->ne[2] == key->ne[2] && query->ne[3] == 1 && key->ne[3] == 1 &&
         mask->ne[0] == key->ne[1] && mask->ne[1] == query->ne[1] && mask->ne[2] == 1 &&
         mask->ne[3] == 1;
}
constexpr std::array<Rule, 5> kF32Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};

bool AcceptsAttentionF32D64(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  if (!Built(q) || q.k != 64 || q.n != 64 || !p || p->tf32 || !query || !key || !value ||
      Has(q, 4) || p->max_bias != 0 || p->softcap != 0 || p->sparse_any || p->n_kv_max != 0 ||
      !std::isfinite(p->scale) || p->scale <= 0.0F)
    return false;
  return query->ne[0] == 64 && key->ne[0] == 64 && value->ne[0] == 64 &&
         value->ne[1] == key->ne[1] && value->ne[2] == key->ne[2] && query->ne[2] > 0 &&
         key->ne[2] > 0 && query->ne[2] % key->ne[2] == 0 && query->ne[3] == 1 && key->ne[3] == 1 &&
         value->ne[3] == 1 &&
         (!mask || (mask->encoding == Encoding::kF32 && mask->layout == Layout::kDense &&
                    mask->ne[0] == key->ne[1] && mask->ne[1] == query->ne[1] && mask->ne[2] == 1 &&
                    mask->ne[3] == 1));
}
bool AcceptsAttentionTf32(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  const auto d = q.k;
  const bool supported_d = d >= 64 && d <= 128 && (d % 8) == 0;
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U || !supported_d || q.n != d || !p || !p->tf32 ||
      !query || !key || !value || Has(q, 4) || p->max_bias != 0 || p->softcap != 0 ||
      p->sparse_any || p->n_kv_max != 0 || !std::isfinite(p->scale) || p->scale <= 0.0F)
    return false;
  return query->ne[0] == d && key->ne[0] == d && value->ne[0] == d && value->ne[1] == key->ne[1] &&
         value->ne[2] == key->ne[2] && query->ne[2] > 0 && key->ne[2] > 0 &&
         query->ne[2] % key->ne[2] == 0 && query->ne[3] > 0 && key->ne[3] == query->ne[3] &&
         value->ne[3] == query->ne[3] &&
         (!mask || (mask->encoding == Encoding::kF32 && mask->layout == Layout::kDense &&
                    mask->ne[0] == key->ne[1] && mask->ne[1] == query->ne[1] && mask->ne[2] == 1 &&
                    (mask->ne[3] == 1 || mask->ne[3] == query->ne[3])));
}
constexpr std::array<Rule, 4> kF32D64Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};

bool AcceptsAttentionF16KvD64(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  if (!Built(q) || q.k != 64 || q.n != 64 || !p || !query || !key || !value || mask || Has(q, 4) ||
      p->max_bias != 0 || p->softcap != 0 || p->sparse_any || p->n_kv_max != 0 ||
      !std::isfinite(p->scale) || p->scale <= 0.0F)
    return false;
  return query->ne[0] == 64 && query->ne[1] == 1 && key->ne[0] == 64 && value->ne[0] == 64 &&
         key->ne[1] >= 512 && value->ne[1] == key->ne[1] && value->ne[2] == key->ne[2] &&
         query->ne[2] > 0 && query->ne[2] <= 32 && key->ne[2] > 0 &&
         query->ne[2] % key->ne[2] == 0 && query->ne[3] == 1 && key->ne[3] == 1 &&
         value->ne[3] == 1;
}
constexpr std::array<Rule, 4> kF16KvD64Attention = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF16, .layouts = kDense},
     {.operand = 2, .encodings = kF16, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};

// The F16 flash-attention family (graph_plan.cc): D 256 (the GQA-2 pair,
// vector or tensor-core, by device) or 512, K's head size V's.
bool AcceptsAttention(const ex::CapabilityQuery& q) {
  return Built(q) && (q.k == 256 || q.k == 512) && q.n == q.k;
}
// A declared sparse-at-any-length D512 recipe can share each query tile's
// visible KV union. The ordinary attention declarations keep their defaults.
std::uint64_t QueryHeadGroup(const ex::CapabilityQuery& q);
bool AcceptsWideAttention(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto group = QueryHeadGroup(q);
  // The wide gather is compiled for 8-head tiles (a group above 4).
  return AcceptsAttention(q) && q.k == 512 && (group == 0 || group > 4) && p && p->sparse_any &&
         p->n_kv_max > 0 && p->n_kv_max <= std::numeric_limits<std::int32_t>::max();
}
bool AcceptsStateBankAttention(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* raw = Operand(q, 1);
  const auto* compressed = Operand(q, 2);
  const auto* query = Operand(q, 0);
  const auto* mask = Operand(q, 3);
  const auto* sinks = Operand(q, 4);
  constexpr std::uint64_t limit = std::numeric_limits<std::int32_t>::max();
  if (!AcceptsAttention(q) || !p || (p->sparse_any && (q.k != 512 || p->n_kv_max == 0)) ||
      p->softcap != 0 || p->max_bias != 0 || p->n_kv_max > limit || !raw || !compressed || !query ||
      !mask || query->ne[2] <= 4 || query->ne[2] > limit ||
      query->ne[1] > limit / 4 / q.k / query->ne[2] || raw->ne[2] > limit / 2 ||
      compressed->ne[2] > (limit / 2) - raw->ne[2])
    return false;
  const auto cells = raw->ne[2] + compressed->ne[2];
  if (sinks &&
      (sinks->encoding != Encoding::kF32 || sinks->ne[0] != query->ne[2] || sinks->ne[1] != 1 ||
       sinks->ne[2] != 1 || sinks->ne[3] != 1 || query->ne[2] % 8 != 0))
    return false;
  return raw->ne[0] == q.k && compressed->ne[0] == q.k && raw->ne[1] == 1 &&
         compressed->ne[1] == 1 && raw->ne[3] == 1 && compressed->ne[3] == 1 && query->ne[3] == 1 &&
         cells % 256 == 0 && mask->ne[0] == cells && mask->ne[1] >= query->ne[1] &&
         mask->ne[2] == 1 && mask->ne[3] == 1;
}
// The policy's bound on the row-at-a-time forms (SelectionPolicy
// vector_rows), where it sets one.
std::uint64_t VectorRows(const ex::CapabilityQuery& q) {
  return q.policy.vector_rows == 0 ? std::numeric_limits<std::uint64_t>::max()
                                   : q.policy.vector_rows;
}
bool CommonAttention(const ex::CapabilityQuery& q, bool vector);
// Per-query-head F32 sinks (operand 4, gpt-oss's), or none: dense [heads].
// The tensor-core kernels read a group's sinks from its first head
// (RE-030): there, a whole multiple of 8 query heads per KV head.
bool AttentionSinks(const ex::CapabilityQuery& q, bool grouped) {
  const auto* sinks = Operand(q, 4);
  if (sinks == nullptr) return true;
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  return query && key && key->ne[2] > 0 && sinks->encoding == Encoding::kF32 &&
         sinks->layout == Layout::kDense &&
         sinks->ne == std::array<std::uint64_t, 4>{query->ne[2], 1, 1, 1} &&
         (!grouped || (query->ne[2] / key->ne[2]) % 8 == 0);
}
bool AcceptsAttention64(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  if (!Built(q) || q.k != 64 || q.n != 64 || !p || !query || !key || !value || !mask ||
      !AttentionSinks(q, false) || p->sparse_any || p->softcap != 0 || p->max_bias != 0 ||
      p->accumulate != ir::Accumulate::kF32 || !(p->scale > 0) ||
      !(p->scale < std::numeric_limits<float>::infinity()) || p->n_kv_max != 0)
    return false;
  return query->ne[0] == 64 && key->ne[0] == 64 && value->ne == key->ne && query->ne[1] > 0 &&
         (query->ne[1] <= VectorRows(q) || !CommonAttention(q, false)) && query->ne[2] > 0 &&
         key->ne[2] > 0 && query->ne[2] % key->ne[2] == 0 && query->ne[3] == 1 && key->ne[3] == 1 &&
         key->ne[1] > 0 && key->ne[1] % 256 == 0 && mask->ne[0] == key->ne[1] &&
         mask->ne[1] >= query->ne[1] + (query->ne[1] >= 1024 ? query->ne[1] % 2 : 0) &&
         mask->ne[2] == 1 && mask->ne[3] == 1;
}
bool CommonAttention(const ex::CapabilityQuery& q, bool vector) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  // No mask is full bidirectional attention over every cell (the encoder
  // towers', VEncFA): the tensor-core kernel only, whose tail tile bounds
  // the cells itself; the vector kernels read 256-padded cells and a mask.
  // D256 (tensor-core only) at one query head a KV head: the expanded MLA
  // prompt form's K 256 / V 256 (MLA-MHA); grouped D256 has its own recipes.
  if (q.k == 256 && (vector || QueryHeadGroup(q) != 1)) return false;
  if (!Built(q) || (q.features & ex::kInt8Mma) == 0U ||
      (q.k != 64 && q.k != 72 && q.k != 80 && q.k != 96 && q.k != 112 && q.k != 128 && q.k != 192 &&
       q.k != 256) ||
      (q.k == 192 && !vector ? (q.n != 128 && q.n != 192) : q.n != q.k) || !p || !query || !key ||
      !value || (!mask && vector) || !AttentionSinks(q, !vector) || p->sparse_any ||
      p->n_kv_max != 0 || p->max_bias != 0 || p->accumulate != ir::Accumulate::kF32 ||
      !std::isfinite(p->scale) || p->scale <= 0)
    return false;
  const bool softcap_ok =
      p->softcap == 0.0F || (q.k == 128 && std::isfinite(p->softcap) && p->softcap > 0.0F &&
                             std::isfinite(p->scale / p->softcap));
  if (!softcap_ok) return false;
  if (mask && key->ne[1] % 256 == 0 && query->ne[1] >= 1024) {
    // The upstream mask pre-pass reads whole query tiles. Vector uses two
    // rows. At one query head a KV head the plan takes the 32-row tile where
    // the mask's rows do not reach the 64-row tiles' tail (PlanFlashAttnMmaCommon,
    // MLA-MHA2), and the grouped tiles are 8 or 16 rows, so whole 32-row tiles
    // (the framework's mask padding) suffice for every MMA plan (XM2, measured
    // per family in docs/experiments/m35-xm2/README.md).
    const std::uint64_t columns = vector ? 2 : 32;
    if (mask->ne[1] / columns < ((query->ne[1] - 1) / columns) + 1) return false;
  }
  const std::int64_t fa2_min_rows =
      query->ne[2] > 0 && key->ne[2] > 0 && query->ne[2] % key->ne[2] == 0
          ? fa2::BandMinRows((q.features & ex::kF16Mma) != 0U, (q.features & ex::kTma) != 0U,
                             static_cast<std::int64_t>(q.k),
                             static_cast<std::int64_t>(query->ne[2] / key->ne[2]))
          : 0;
  const bool fa2_batched =
      !vector && fa2_min_rows > 0 && query->ne[1] >= static_cast<std::uint64_t>(fa2_min_rows) &&
      query->ne[3] > 1 && query->ne[3] <= 65535 && key->ne[3] == query->ne[3] &&
      query->ne[2] <= 65535 && (query->ne[1] + 63) / 64 <= 65535 &&
      (q.k == 64 || q.k == 96 || q.k == 128 || q.k == 256) && q.n == q.k &&
      (!mask || (key->ne[1] % 128 == 0 && (mask->ne[3] == 1 || mask->ne[3] == query->ne[3])));
  return query->ne[0] == q.k && key->ne[0] == q.k && value->ne[0] == q.n &&
         value->ne[1] == key->ne[1] && value->ne[2] == key->ne[2] && value->ne[3] == key->ne[3] &&
         query->ne[1] > 0 && query->ne[2] > 0 && key->ne[2] > 0 && key->ne[1] > 0 &&
         query->ne[2] % key->ne[2] == 0 &&
         ((query->ne[3] == 1 && key->ne[3] == 1) || fa2_batched) &&
         (!mask || (mask->encoding == Encoding::kF16 && mask->layout == Layout::kDense &&
                    mask->ne[0] >= key->ne[1] && mask->ne[1] >= query->ne[1] && mask->ne[2] == 1 &&
                    (mask->ne[3] == 1 || (fa2_batched && mask->ne[3] == query->ne[3]))));
}
// Choice of the vector kernel over the tensor-core one at head size 128 for
// F16 K/V on any kInt8Mma device (Turing/Ampere/Ada/Hopper/Blackwell): a single
// query row over 256-padded cells, unless the GQA ratio is above 4 and the
// cells reach 8,192 (the grouped MMA tile reads each K/V cell once for 8 query
// heads, the vector kernel once per head). Every other row count takes the
// tensor-core kernel. Upstream's sparse-decode branch is not modelled, and the
// grouped tile here forms at ratios that are multiples of 8 where upstream's
// ncols2 reaches ratios above 4, 2 and 1: the group-one tile covers the rest.
// So the vector kernel stays preferred past 8,192 cells where the grouped tile
// cannot form (a ratio above 4 that is no multiple of 8: Llama 4 Scout's 5),
// since the group-one tile reads each cell once per head too, at a query row of
// a 16-wide tile: at 8,192 cells Scout's decode took 78.5 ms a token over it
// against 54.0 ms at 6,144 over the vector kernel (F7a).
bool PrefersVectorDecode128(const ex::CapabilityQuery& q) {
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  if (!Built(q) || (q.features & ex::kInt8Mma) == 0U || q.k != 128 || query == nullptr ||
      key == nullptr || Operand(q, 3) == nullptr || query->ne[3] != 1 || key->ne[2] == 0 ||
      query->ne[2] % key->ne[2] != 0 || query->ne[1] != 1 || key->ne[1] % 256 != 0)
    return false;
  const std::uint64_t group = query->ne[2] / key->ne[2];
  return group <= 4 || group % 8 != 0 || key->ne[1] < 8192;
}
bool AcceptsCommonAttention(const ex::CapabilityQuery& q) {
  return CommonAttention(q, false) && !PrefersVectorDecode128(q);
}
bool AcceptsFa2F16QAttention(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U ||
      (q.k != 64 && q.k != 96 && q.k != 128 && q.k != 256 && q.k != 512) || q.n != q.k || !p ||
      !query || !key || !value || !AttentionSinks(q, false) || p->sparse_any || p->n_kv_max != 0 ||
      p->max_bias != 0 || p->accumulate != ir::Accumulate::kF32 || !std::isfinite(p->scale) ||
      p->scale <= 0.0F || !std::isfinite(p->softcap) || p->softcap < 0.0F ||
      (p->softcap > 0.0F &&
       (!std::isfinite(p->scale / p->softcap) || !std::isfinite(1.0F / p->softcap)))) {
    return false;
  }
  constexpr auto kIntMax = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  if (query->ne[0] != q.k || key->ne[0] != q.k || value->ne[0] != q.n ||
      value->ne[1] != key->ne[1] || value->ne[2] != key->ne[2] || value->ne[3] != key->ne[3] ||
      query->ne[1] == 0 || key->ne[1] == 0 || query->ne[2] == 0 || key->ne[2] == 0 ||
      query->ne[2] % key->ne[2] != 0 || query->ne[3] == 0 || key->ne[3] != query->ne[3] ||
      query->ne[1] > kIntMax || key->ne[1] > kIntMax || query->ne[3] > 65535 ||
      query->ne[2] > 65535 || (query->ne[1] + 63) / 64 > 65535) {
    return false;
  }
  if (mask != nullptr) {
    if (mask->encoding != Encoding::kF16 || mask->layout != Layout::kDense ||
        key->ne[1] % 128 != 0 || mask->ne[0] < key->ne[1] || mask->ne[1] < query->ne[1] ||
        mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != query->ne[3])) {
      return false;
    }
  } else if (q.k == 512 && key->ne[1] % 64 != 0) {
    return false;
  }
  const auto aligned16 = [](const ex::OperandFormat* op, bool is_mask) {
    if (!op->memory) return true;
    if (op->memory->nb[0] != 2ULL) return false;
    if (op->memory->root_alignment != 0ULL && (op->memory->root_alignment % 16ULL) != 0ULL) {
      return false;
    }
    if ((op->memory->view_offset % 16ULL) != 0ULL) return false;
    if (is_mask) {
      return (op->memory->nb[1] % 16ULL) == 0ULL &&
             (op->ne[3] == 1 || (op->memory->nb[3] % 16ULL) == 0ULL);
    }
    for (std::size_t axis = 1; axis < 4; ++axis) {
      if ((op->memory->nb[axis] % 16ULL) != 0ULL) return false;
    }
    return true;
  };
  return aligned16(query, false) && aligned16(key, false) && aligned16(value, false) &&
         (!mask || aligned16(mask, true));
}
// Absorbed MLA, a mask and no sinks, at the two shapes upstream compiles for it:
// - Q and K of 576, V the first 512 columns of K's own cells (GLM-4.7-Flash's 20 heads, or
//   a multiple of 16 query heads over one KV head such as Kimi-Linear's 32 or DeepSeek's 128;
//   qualified in tests/unit/glm_mla_gpu_test.cc): the tile choice is upstream's fattn.cu
//   `case 576` (GLM's ratio-20 rule, or group 16 when ratio % 16 == 0). Other ratios' partial
//   group tiles keep the decomposed form until they have shapes (review S1).
// - Q and K of 320, V of 256 over the same cells (Mistral Small 4's 256-wide latent plus its
//   64-wide rotary part), one KV head and a ratio that is a multiple of 32: fattn.cu `case 320`
//   groups 32 query heads to a tile and asserts the ratio (qualified at 32 and 64 by
//   glm_mla_gpu_test's MlaAttention320 test). The kernel reads V through its own strides there,
//   so V need not be a view of K.
bool AcceptsMlaAttention(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  const auto* out = Operand(q, ex::kOutputOperand);
  const bool wide = q.k == 576 && q.n == 512;
  const bool nope512 = q.k == 512 && q.n == 512;
  const bool narrow = q.k == 320 && q.n == 256;
  if (!Built(q) || (q.features & ex::kInt8Mma) == 0U || !(wide || nope512 || narrow) || !p ||
      !query || !key || !value || !mask || Operand(q, 4) != nullptr || p->sparse_any ||
      p->n_kv_max != 0 || p->softcap != 0 || p->max_bias != 0 ||
      p->accumulate != ir::Accumulate::kF32 || !std::isfinite(p->scale) || p->scale <= 0)
    return false;
  if (out && out->encoding == Encoding::kF16) {
    const std::uint64_t max_f16_rows = nope512 ? 65535ULL : 4ULL;
    if ((q.features & ex::kF16Mma) == 0U || key->ne[2] != 1 || query->ne[1] < 1 ||
        query->ne[1] > max_f16_rows || query->ne[2] < 1 || query->ne[2] > 65535ULL ||
        !key->memory || !value->memory || !key->memory->is_view || !value->memory->is_view ||
        key->memory->nb[1] != value->memory->nb[1] ||
        key->memory->view_offset != value->memory->view_offset ||
        key->memory->root_group != value->memory->root_group) {
      return false;
    }
  }
  // At 576 and NoPE 512, V reads K's tile: the same storage root, cells, stride and offset, as
  // views.
  const bool v_is_k_view = wide || nope512;
  if (v_is_k_view && (!key->memory || !value->memory || !key->memory->is_view ||
                      !value->memory->is_view || key->memory->nb[1] != value->memory->nb[1] ||
                      key->memory->view_offset != value->memory->view_offset ||
                      key->memory->root_group != value->memory->root_group ||
                      (key->ne[2] > 1 && key->memory->nb[2] != value->memory->nb[2])))
    return false;
  // Upstream selects 576/320 kernels only over cells padded to 256 (fattn.cu's gqa_opt_applies
  // requires K->ne[1] % FATTN_KQ_STRIDE == 0, and `case 576`/`case 320` are unreachable without
  // it; llama.cpp pads n_kv); a tail tile read past them gave wrong values in the device test (9
  // rows over 1,000 cells). NoPE 512 with hardware FP16 MMA runs MlaMmaSplitKernel directly over
  // any cell count; without FP16 MMA it falls back to the upstream 256-padded MMA tiles.
  // At 320 the kernel reads V through its own strides: contiguous F16 rows at 16-byte strides
  // (CheckFlashAttnMmaMla), wherever the asker describes V's memory.
  if (narrow && value->memory &&
      (value->memory->nb[0] != 2 || value->memory->nb[1] % 16 != 0 ||
       value->memory->nb[2] % 16 != 0 || value->memory->nb[3] % 16 != 0))
    return false;
  const bool nope512_split_kv = nope512 && (q.features & ex::kF16Mma) != 0U;
  if (!nope512_split_kv && key->ne[1] % 256 != 0) return false;
  if (key->ne[2] != 1) return false;
  if (wide && query->ne[2] != 20 && query->ne[2] % 16 != 0) return false;
  if (nope512 && !nope512_split_kv && query->ne[2] % 8 != 0) return false;
  if (nope512_split_kv && (query->ne[1] > 65535 || query->ne[2] > 65535)) return false;
  if (narrow && query->ne[2] % 32 != 0) return false;
  // The mask pre-pass reads whole query tiles of up to 16 rows (group 4).
  if (!nope512_split_kv && query->ne[1] >= 1024 && mask->ne[1] / 16 < ((query->ne[1] - 1) / 16) + 1)
    return false;
  if (nope512 && !nope512_split_kv &&
      (mask->ne[0] % 2 != 0 ||
       (mask->memory &&
        (mask->memory->nb[0] != 2 || mask->memory->nb[1] != mask->ne[0] * 2 ||
         (mask->memory->root_alignment != 0 && mask->memory->root_alignment % 4 != 0)))))
    return false;
  if (nope512_split_kv && mask->memory &&
      (mask->memory->nb[0] != 2 || mask->memory->nb[1] % 2 != 0 ||
       (mask->memory->root_alignment != 0 && mask->memory->root_alignment % 2 != 0)))
    return false;
  const std::uint64_t head = wide ? 576 : (nope512 ? 512 : 320);
  const std::uint64_t width = v_is_k_view ? 512 : 256;
  return query->ne[0] == head && key->ne[0] == head && value->ne[0] == width &&
         value->ne[1] == key->ne[1] && value->ne[2] == key->ne[2] && value->ne[3] == key->ne[3] &&
         query->ne[1] > 0 && query->ne[2] > 0 && key->ne[2] > 0 && key->ne[1] > 0 &&
         query->ne[2] % key->ne[2] == 0 && query->ne[3] == 1 && key->ne[3] == 1 &&
         mask->ne[0] >= key->ne[1] && mask->ne[1] >= query->ne[1] && mask->ne[2] == 1 &&
         mask->ne[3] == 1;
}
bool AcceptsCommonVectorAttention(const ex::CapabilityQuery& q) {
  if (!CommonAttention(q, true) || (q.k != 64 && q.k != 128 && q.k != 192) ||
      Operand(q, 0)->ne[1] > VectorRows(q) || Operand(q, 1)->ne[1] % 256 != 0)
    return false;
  // At head size 128 the vector kernel takes only what upstream gives it.
  return q.k != 128 || PrefersVectorDecode128(q) || Operand(q, 0)->ne[2] == Operand(q, 1)->ne[2];
}
bool AcceptsAttention256Base(const ex::CapabilityQuery& q) {
  return Built(q) && q.k == 256 && q.n == 256;
}
// The query heads a KV head serves, when the query names both operands
// (validate_ext.cc CheckFlashAttnMmaGroup: the grouped MMA kernels are
// compiled for tiles of 4 query heads (a group of 3 or 4, K2) or 8 (more
// than 4), or exactly 2 with group2); 0 when unknown. A ratio no rung's
// check takes must not select it (a group of 1 at D256/D512).
std::uint64_t QueryHeadGroup(const ex::CapabilityQuery& q) {
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  if (query == nullptr || key == nullptr || key->ne[2] == 0 || query->ne[2] % key->ne[2] != 0)
    return 0;
  return query->ne[2] / key->ne[2];
}
bool AcceptsAttentionMma(const ex::CapabilityQuery& q) {
  const auto group = QueryHeadGroup(q);
  if (!AcceptsAttention(q) || (group != 0 && group <= 2)) return false;
  if (group == 0 || group > 4) return true;
  // The 4-head tiles (a group of 3 or 4) are dense, and read a whole tile of
  // sinks (CheckFlashAttnMmaGroup); lowering makes a sparse node wide.
  const auto p = ParamsOf<ir::AttnParams>(q);
  return p && !p->sparse_any && (!Has(q, 4) || group % 4 == 0);
}
bool AcceptsAttentionGqa2(const ex::CapabilityQuery& q) {
  const auto group = QueryHeadGroup(q);
  return AcceptsAttention256Base(q) && (group == 0 || group == 2);
}
bool AcceptsAttention256(const ex::CapabilityQuery& q) {
  if (!AcceptsAttention256Base(q)) return false;
  // On multi-row prefill, defer to .mma / .mma_gqa2 whenever they accept the
  // shape (lowering still overrides both with FA2 when rows >= BandMinRows).
  if (q.rows > 1 && (AcceptsAttentionMma(q) || AcceptsAttentionGqa2(q))) return false;
  return true;
}

// llmp.causal.mask (llmp_ops.h CausalMask): a causal or window mask; its
// producer derives the cells' positions from the ring's capacity.
bool AcceptsMask(const ex::CapabilityQuery& q) {
  const auto m = ParamsOf<ir::MaskParams>(q);
  return Built(q) && m &&
         (m->kind == ir::MaskKind::kCausal || m->kind == ir::MaskKind::kWindow ||
          m->kind == ir::MaskKind::kAhead || m->kind == ir::MaskKind::kBidirectional ||
          m->kind == ir::MaskKind::kDecision);
}

// CheckFlashAttnOwners' contract (fattn_owner.h), over the node's extents:
// q [D, R, H, n], mask [C, Pad(R, 32), 1, n], each owner's K and V [D,
// C_o, H / (D 256: 2, 512: 8), 1] in F16. D 256 or 512 at 16 or 32 heads,
// or D 256 at 8 heads in a cohort of 2 to 4, whole 8 or 12 (four roots a
// node) or a partial 5 to 7 or 9 to 11 (its real groups, by offset);
// scale 1, no bias, sinks or sparse bound, a softcap of 0 or 50 (50 only
// for D 256, 8 heads, two owners alone). One query row: cells of 256 to
// 16,384 in steps of 256; 2 to 512 rows: two owners alone at D 256 and 8
// heads with every cache the mask's width, through 131,072 cells without
// a softcap and 16,384 with it. Caches narrower than the mask (bounded
// roots) only for two owners alone at one row, each a multiple of 256, the
// widest the mask's (the kernel's whole-twelve bounded carriers are not
// declared: no recipe selects them). 16 or 32 heads or D 512 (Gemma 4's
// forms) on the GB10 alone.
bool AcceptsOwnerAttentionCommon(const ex::CapabilityQuery& q);

// Packed owner-attention query layout required by CheckFlashAttnOwners and
// CheckFlashAttnOwnersCommon: [D, rows, heads, owners] with strides
// {4, 4*D*heads, 4*D, 4*D*heads*rows} on every non-singleton axis (rejecting
// q_permuted_12 strides {4, 4*D, 4*D*rows*n, 4*D*rows} that only the MLA
// owner kernel accepts).
bool OwnerPackedQueryStrides(const ex::OperandFormat& query) {
  if (!query.memory) return true;
  const std::uint64_t kd = query.ne[0];
  const std::uint64_t rows = query.ne[1];
  const std::uint64_t heads = query.ne[2];
  const std::uint64_t row_bytes = kd * heads * sizeof(float);
  const std::array<std::uint64_t, 4> expected = {sizeof(float), row_bytes, kd * sizeof(float),
                                                 row_bytes * rows};
  for (std::size_t axis = 0; axis < expected.size(); ++axis) {
    if (query.ne[axis] != 1 && query.memory->nb[axis] != expected[axis]) return false;
  }
  return true;
}

bool AcceptsOwnerAttention(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::OwnerAttnParams>(q);
  const auto sources = std::ranges::count_if(
      q.operands, [](const ex::OperandFormat& o) { return o.operand < ex::kOutputOperand; });
  if (!Built(q) || !p || p->owners < 1 || p->owners > 4 ||
      sources != 2 + (2 * static_cast<std::ptrdiff_t>(p->owners)))
    return false;
  const ir::AttnParams& a = p->attn;
  if (a.scale != 1.0F || a.max_bias != 0.0F || a.sinks || a.sparse_any || a.n_kv_max != 0 ||
      (a.softcap != 0.0F && a.softcap != 50.0F))
    return false;
  const std::uint32_t n = p->owners;
  const std::uint32_t cohort = p->cohort == 0 ? n : p->cohort;
  const std::uint32_t offset = p->offset;
  const ex::OperandFormat* qf = Operand(q, 0);
  const ex::OperandFormat* mf = Operand(q, 1);
  if (qf == nullptr || mf == nullptr) return false;
  if (!OwnerPackedQueryStrides(*qf)) return false;
  const std::uint64_t d = qf->ne[0];
  const std::uint64_t rows = qf->ne[1];
  const std::uint64_t heads = qf->ne[2];
  const std::uint64_t cells = mf->ne[0];
  const bool partial =
      cohort == 5 || cohort == 6 || cohort == 7 || cohort == 9 || cohort == 10 || cohort == 11;
  if (partial) {
    if (offset % 4 != 0 || offset >= cohort || n != std::min(4U, cohort - offset)) return false;
  } else if (cohort == 8 || cohort == 12) {
    if (n != 4 || offset % 4 != 0 || offset + n > cohort) return false;
  } else if (cohort < 2 || cohort > 4 || n != cohort || offset != 0) {
    return false;
  }
  if ((d != 256 && d != 512) || qf->ne[3] != n ||
      (heads != 16 && heads != 32 && (d != 256 || heads != 8)))
    return false;
  const bool cap50 = a.softcap == 50.0F;
  if (cap50 && (d != 256 || heads != 8 || n != 2 || cohort != 2)) return false;
  const std::uint64_t kv_heads = heads / (d == 256 ? 2 : 8);
  // Decode at D=256 with a 2-head KV group and enough (kv_head, owner) tiles
  // to saturate the device routes to the common Split-K FlashDecoding kernel
  // (F32-Q, matching C1 vec_d256) whenever the common capability accepts the
  // same query (avoiding the 4-column padded MMA tile's 3/4 wasted query
  // columns, Stream-K fixup, and F16-Q vs F32-Q precision mismatch).
  if (d == 256 && rows == 1 && !cap50 && (heads / kv_heads) == 2 && (kv_heads * n) >= 16 &&
      AcceptsOwnerAttentionCommon(q))
    return false;
  const std::uint64_t mask_rows = (rows + 31) / 32 * 32;
  if (mf->ne[1] != mask_rows || mf->ne[2] != 1 || mf->ne[3] != n || cells < 256 || cells % 256 != 0)
    return false;
  const bool lone_pair = n == 2 && cohort == 2;
  if (rows == 1) {
    if (cells > 16384) return false;
  } else if (rows < 2 || rows > 512 || d != 256 || heads != 8 || !lone_pair ||
             cells > (cap50 ? 16384U : 131072U)) {
    return false;
  }
  bool bounded = false;
  std::uint64_t widest = 0;
  for (std::uint32_t o = 0; o < 2 * n; ++o) {
    const ex::OperandFormat* kv = Operand(q, static_cast<std::uint8_t>(2 + o));
    if (kv == nullptr || kv->encoding != Encoding::kF16 || kv->layout != Layout::kDense ||
        kv->ne[0] != d || kv->ne[2] != kv_heads || kv->ne[3] != 1 || kv->ne[1] > cells ||
        kv->ne[1] < 256 || kv->ne[1] % 256 != 0)
      return false;
    // K and V of one owner read as many cells.
    if (o >= n && kv->ne[1] != Operand(q, static_cast<std::uint8_t>(2 + o - n))->ne[1])
      return false;
    bounded = bounded || kv->ne[1] != cells;
    widest = std::max(widest, kv->ne[1]);
  }
  return !bounded || (rows == 1 && lone_pair && widest == cells);
}

// Multi-owner warp-grouped split-KV absorbed MLA decode (fattn_mla_decode.cu):
// 1..4 owners, 1..8 rows/owner, D=576/512, NoPE D=512/512, or D=320/256, H_kv=1,
// F16 or split-precision FP8 K with V as K's prefix view, F16 mask, zero softcap,
// no sinks, finite positive scale.
// Requires hardware FP16 MMA (Ampere+ cp.async + mma.m16n8k16).
bool AcceptsOwnerAttentionMla(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::OwnerAttnParams>(q);
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U || !p || p->owners < 1 || p->owners > 4)
    return false;
  const std::int64_t cohort = p->cohort == 0 ? p->owners : p->cohort;
  if (!OwnerCohortCarrierValid(cohort, p->owners, p->offset)) return false;
  const auto& a = p->attn;
  if (a.max_bias != 0 || a.sparse_any || a.n_kv_max != 0 || a.sinks || a.softcap != 0.0F ||
      a.accumulate != ir::Accumulate::kF32 || !std::isfinite(a.scale) || a.scale <= 0.0F)
    return false;

  const auto* query = Operand(q, 0);
  const auto* mask = Operand(q, 1);
  const auto* key0 = Operand(q, 2);
  const auto* val0 = Operand(q, static_cast<std::uint8_t>(2 + p->owners));
  if (!query || !mask || !key0 || !val0) return false;

  const auto sources = std::ranges::count_if(
      q.operands, [](const ex::OperandFormat& o) { return o.operand < ex::kOutputOperand; });
  if (sources != 2 + (2 * static_cast<std::ptrdiff_t>(p->owners))) return false;

  const auto kd = static_cast<std::int64_t>(query->ne[0]);
  const auto vd = static_cast<std::int64_t>(val0->ne[0]);
  const bool shape_576 = kd == 576 && vd == 512;
  const bool shape_512 = kd == 512 && vd == 512;
  const bool shape_320 = kd == 320 && vd == 256;
  if (!shape_576 && !shape_512 && !shape_320) return false;

  const auto rows = static_cast<std::int64_t>(query->ne[1]);
  const auto q_heads = static_cast<std::int64_t>(query->ne[2]);
  const auto cells = static_cast<std::int64_t>(mask->ne[0]);
  if (rows < 1 || rows > 8 || q_heads < 1 || cells <= 0 || query->ne[3] != p->owners ||
      static_cast<std::int64_t>(mask->ne[1]) < rows || mask->ne[2] != 1 || mask->ne[3] != p->owners)
    return false;

  if (query->encoding != Encoding::kF32 || query->layout != Layout::kDense ||
      mask->encoding != Encoding::kF16 || mask->layout != Layout::kDense)
    return false;

  if (const auto* out = Operand(q, ex::kOutputOperand)) {
    if (out->encoding != Encoding::kF32 || out->layout != Layout::kDense ||
        (out->memory && out->memory->is_view != 0) ||
        out->ne != std::array<std::uint64_t, 4>{static_cast<std::uint64_t>(vd),
                                                static_cast<std::uint64_t>(q_heads),
                                                static_cast<std::uint64_t>(rows), p->owners})
      return false;
  }

  const Encoding kv_enc = key0->encoding;
  if (kv_enc != Encoding::kF16 && kv_enc != Encoding::kF8E4M3) return false;
  const bool fp8_kv = kv_enc == Encoding::kF8E4M3;
  const std::uint64_t fp8_cell_bytes =
      fp8_kv ? MlaFp8CellBytes(static_cast<std::uint64_t>(vd), static_cast<std::uint64_t>(kd - vd))
             : 0U;

  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto* k = Operand(q, static_cast<std::uint8_t>(2 + o));
    const auto* v = Operand(q, static_cast<std::uint8_t>(2 + p->owners + o));
    if (!k || !v || k->encoding != kv_enc || v->encoding != kv_enc || k->layout != Layout::kDense ||
        v->layout != Layout::kDense || std::cmp_not_equal(k->ne[0], kd) ||
        std::cmp_not_equal(v->ne[0], vd) || k->ne[2] != 1 || v->ne[2] != 1 || k->ne[3] != 1 ||
        v->ne[3] != 1 || k->ne[1] != v->ne[1] || k->ne[1] == 0 || std::cmp_greater(k->ne[1], cells))
      return false;
    // On real IR nodes (not synthetic OwnerNodesImplemented queries), V must
    // be K's prefix view: the same storage root, cell stride and offset. A
    // separate V cache of K's width and layout (Gemma 4 E2B's one-head D512
    // global layers) is another implementation's, not this kernel's.
    if (k->memory && v->memory && k->memory->root_group != v->memory->root_group) return false;
    if (k->memory && v->memory && (k->memory->is_view || v->memory->is_view)) {
      if (!k->memory->is_view || !v->memory->is_view || k->memory->nb[1] != v->memory->nb[1] ||
          k->memory->nb[1] % 16 != 0 || k->memory->view_offset != v->memory->view_offset)
        return false;
      if (fp8_kv &&
          (!k->params.mla_fp8_split || !v->params.mla_fp8_split ||
           k->binding.source != ex::OperandSource::kState ||
           v->binding.source != ex::OperandSource::kState || k->memory->nb[1] != fp8_cell_bytes ||
           k->memory->view_offset % fp8_cell_bytes != 0 ||
           (k->memory->root_alignment != 0 && k->memory->root_alignment % 16 != 0)))
        return false;
    }
  }
  return true;
}

// Compiled owner MMA (group one, or eight at decode where it divides the ratio). The qualified
// owner implementation has priority; this accepts the same shared operation over additional shapes.
bool AcceptsOwnerAttentionCommon(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::OwnerAttnParams>(q);
  if (!Built(q) || !p || p->owners < 1 || p->owners > 4) return false;
  const std::int64_t cohort = p->cohort == 0 ? p->owners : p->cohort;
  if (!OwnerCohortCarrierValid(cohort, p->owners, p->offset)) return false;
  const auto& a = p->attn;
  if (a.max_bias != 0 || a.sparse_any || a.n_kv_max != 0) return false;
  if (!std::isfinite(a.softcap) || a.softcap < 0.0F) return false;
  // Any finite positive score scale without a softcap (the dense layers'
  // scale_scores); with a softcap, scale 1 (CheckOwnerCommonShape).
  if (!std::isfinite(a.scale) || a.scale <= 0.0F || (a.scale != 1.0F && a.softcap != 0.0F))
    return false;

  const auto* query = Operand(q, 0);
  const auto* mask = Operand(q, 1);
  const auto* key0 = Operand(q, 2);
  const auto* val0 = Operand(q, static_cast<std::uint8_t>(2 + p->owners));
  if (!query || !mask || !key0 || !val0) return false;

  const auto sources = std::ranges::count_if(
      q.operands, [](const ex::OperandFormat& o) { return o.operand < ex::kOutputOperand; });
  if (sources != 2 + (2 * static_cast<std::ptrdiff_t>(p->owners)) + (a.sinks ? 1 : 0)) return false;

  const auto kd = static_cast<std::int64_t>(query->ne[0]);
  const auto vd = static_cast<std::int64_t>(val0->ne[0]);
  if (!OwnerCommonHeadSupported(kd, vd)) return false;

  const auto rows = static_cast<std::int64_t>(query->ne[1]);
  const auto q_heads = static_cast<std::int64_t>(query->ne[2]);
  const auto kv_heads = static_cast<std::int64_t>(key0->ne[2]);
  const auto cells = static_cast<std::int64_t>(mask->ne[0]);
  if (rows <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 || cells <= 0)
    return false;
  // A group-one decode joins owners only where that pays: nowhere measured.
  if (OwnerCommonGroupOneDecodeLoses(kd, vd, rows, q_heads, kv_heads, a.softcap)) return false;

  const std::int64_t padded_mask_rows = (rows + 31) / 32 * 32;
  const bool exact_mask =
      mask->ne[1] == 1 &&
      OwnerCommonExactDecodeMaskSupported(kd, vd, rows, q_heads, kv_heads, a.softcap, a.sinks);
  if (query->ne[3] != p->owners ||
      (static_cast<std::int64_t>(mask->ne[1]) != padded_mask_rows && !exact_mask) ||
      mask->ne[2] != 1 || mask->ne[3] != p->owners)
    return false;

  if (query->encoding != Encoding::kF32 || query->layout != Layout::kDense ||
      !OwnerPackedQueryStrides(*query) || mask->encoding != Encoding::kF16 ||
      mask->layout != Layout::kDense)
    return false;

  if (const auto* out = Operand(q, ex::kOutputOperand)) {
    if (out->encoding != Encoding::kF32 || out->layout != Layout::kDense ||
        (out->memory && out->memory->is_view != 0) ||
        out->ne != std::array<std::uint64_t, 4>{static_cast<std::uint64_t>(vd),
                                                static_cast<std::uint64_t>(q_heads),
                                                static_cast<std::uint64_t>(rows), p->owners})
      return false;
  }

  OwnerCommonShape shape{
      .head = kd,
      .kd = kd,
      .vd = vd,
      .cells = cells,
      .batch = 256,
      .rows = rows,
      .q_heads = q_heads,
      .heads = q_heads,
      .kv_heads = kv_heads,
      .owners = p->owners,
      .cohort = cohort,
      .offset = p->offset,
      .scale = a.scale,
      .softcap = a.softcap,
  };

  bool bounded = false;
  bool all_aligned = true;
  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto* k = Operand(q, static_cast<std::uint8_t>(2 + o));
    const auto* v = Operand(q, static_cast<std::uint8_t>(2 + p->owners + o));
    if (!k || !v || k->encoding != Encoding::kF16 || v->encoding != Encoding::kF16 ||
        k->layout != Layout::kDense || v->layout != Layout::kDense ||
        std::cmp_not_equal(k->ne[0], kd) || std::cmp_not_equal(v->ne[0], vd) ||
        std::cmp_not_equal(k->ne[2], kv_heads) || std::cmp_not_equal(v->ne[2], kv_heads) ||
        k->ne[3] != 1 || v->ne[3] != 1 || k->ne[1] != v->ne[1] || k->ne[1] <= 0 ||
        std::cmp_greater(k->ne[1], cells))
      return false;
    shape.kv_cells[o] = static_cast<std::int64_t>(k->ne[1]);
    if (std::cmp_not_equal(k->ne[1], cells)) bounded = true;
    if (k->ne[1] % 256 != 0) all_aligned = false;
  }
  shape.bounded_roots = bounded;
  shape.mma_compiled =
      OwnerCommonMmaCompiled(kd, vd, cells, a.softcap) && (!bounded || all_aligned);
  if (!shape.mma_compiled && cells > 512) return false;
  // A score scale other than 1 joins owners only where that pays (AttnSeg).
  if (a.scale != 1.0F && !OwnerCommonScaledPays(kd, vd, rows, q_heads, kv_heads, a.softcap,
                                                shape.mma_compiled, cells, cohort, a.sinks))
    return false;
  // Sinks (F4a): the layer's dense F32 [heads], at one row an owner (decode),
  // on the MMA kernel only (the
  // runtime fallback has no sink term). Its tiles take one or eight heads of
  // a KV head, eight only where they divide the ratio, so every tile's sinks
  // are real heads' (RE-030; fattn_owner_common.cu).
  if (a.sinks) {
    const auto* sinks = Operand(q, static_cast<std::uint8_t>(2 + (2 * p->owners)));
    const bool mqa_mr = OwnerCommonMqaMultiRowEligible(kd, vd, rows, q_heads, kv_heads, a.softcap);
    // Decode rows only (plus MQA D=512 multi-row verify): other multirow tiles with sinks are not
    // qualified.
    if (!shape.mma_compiled || (rows != 1 && !mqa_mr) || sinks == nullptr ||
        (OwnerCommonGroupedDecode(kd, vd, rows, q_heads, kv_heads, a.softcap) &&
         !OwnerCommonGroupedWhole(q_heads, kv_heads)) ||
        sinks->encoding != Encoding::kF32 || sinks->layout != Layout::kDense ||
        sinks->ne != std::array<std::uint64_t, 4>{static_cast<std::uint64_t>(q_heads), 1, 1, 1} ||
        !KnownAligned(*sinks, 4) || !NativePacked(*sinks, 4))
      return false;
  }

  if (!CheckOwnerCommonShape(shape).has_value()) return false;

  const std::uint64_t align = shape.mma_compiled ? 16 : 4;
  const std::uint64_t f16_align = shape.mma_compiled ? 16 : 2;
  const auto qr_in = static_cast<std::uint64_t>(kd * q_heads * 4);
  const auto kr = static_cast<std::uint64_t>(kd * kv_heads * 2);
  const auto vr = static_cast<std::uint64_t>(vd * kv_heads * 2);

  if (!KnownAligned(*query, align) || !KnownAligned(*mask, f16_align) || !NativePacked(*mask, 2))
    return false;
  if (query->memory) {
    const bool permuted_q =
        query->memory->nb[0] == 4 && (rows == 1 || query->memory->nb[1] == qr_in) &&
        (q_heads == 1 || std::cmp_equal(query->memory->nb[2], kd * 4)) &&
        (p->owners == 1 || query->memory->nb[3] == qr_in * static_cast<std::uint64_t>(rows));
    const bool packed_q = !query->memory->is_view && NativePacked(*query, 4);
    if (!permuted_q && !packed_q) return false;
  }
  if (const auto* out = Operand(q, ex::kOutputOperand)) {
    if (!NativePacked(*out, 4) || !KnownAligned(*out, align)) return false;
  }
  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto* k = Operand(q, static_cast<std::uint8_t>(2 + o));
    const auto* v = Operand(q, static_cast<std::uint8_t>(2 + p->owners + o));
    if (!KnownAligned(*k, f16_align) || !KnownAligned(*v, f16_align)) return false;
    if (k->memory) {
      const bool cell_major_k = k->memory->nb[0] == 2 &&
                                (k->ne[1] == 1 || k->memory->nb[1] == kr) &&
                                (kv_heads == 1 || std::cmp_equal(k->memory->nb[2], kd * 2));
      const bool packed_k = !k->memory->is_view && NativePacked(*k, 2);
      if (!cell_major_k && !packed_k) return false;
    }
    if (v->memory) {
      const bool cell_major_v = v->memory->nb[0] == 2 &&
                                (v->ne[1] == 1 || v->memory->nb[1] == vr) &&
                                (kv_heads == 1 || std::cmp_equal(v->memory->nb[2], vd * 2));
      const bool packed_v = !v->memory->is_view && NativePacked(*v, 2);
      if (!cell_major_v && !packed_v) return false;
    }
  }
  return true;
}

// GemmaRoutingFusionAt's (gemma_moe_fusion.cc) over kRoute: F32 logits of
// a compiled expert count and bounded rows, softmax, selected slots renormalized
// (the clamp 2^-14 is the op's), scale 1, no bias, table or tokens.
bool AcceptsGemmaRoute(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RouteParams>(q);
  const ex::OperandFormat* logits = Operand(q, 0);
  return Built(q) && p && logits != nullptr && p->kind == ir::RouteKind::kSoftmaxTopK &&
         p->normalize &&
         (logits->ne[1] <= INT32_MAX &&
          GemmaRoutingShapeFits(p->experts, p->used, static_cast<std::int64_t>(logits->ne[1]))) &&
         p->scale == 1.0F && !Has(q, 1) && !Has(q, 2) && !Has(q, 3) &&
         logits->ne[0] == p->experts && logits->ne[1] >= 1 &&
         logits->ne[1] <= static_cast<std::uint64_t>(kGemmaMoeMaxRows) && logits->ne[2] == 1 &&
         logits->ne[3] == 1;
}
// GemmaReductionFusionAt's over kExpertReduce: the experts' F32 outputs
// [width, used, rows] within its grid/index bounds, weights [used, rows] and
// each slot's scale already gathered [1, used, rows] (the ids only name the
// slots' experts).
bool AcceptsGemmaReduce(const ex::CapabilityQuery& q) {
  const ex::OperandFormat* x = Operand(q, 0);
  const ex::OperandFormat* w = Operand(q, 1);
  const ex::OperandFormat* s = Operand(q, 3);
  if (!Built(q) || x == nullptr || w == nullptr || s == nullptr) return false;
  const std::uint64_t rows = x->ne[2];
  using Ne = std::array<std::uint64_t, 4>;
  return x->ne[1] >= 2 &&
         (x->ne[0] <= INT32_MAX && x->ne[1] <= INT32_MAX && rows <= INT32_MAX &&
          GemmaReductionShapeFits(static_cast<std::int64_t>(x->ne[0]),
                                  static_cast<std::int64_t>(x->ne[1]),
                                  static_cast<std::int64_t>(rows))) &&
         x->ne == Ne{x->ne[0], x->ne[1], rows, 1} && w->ne == Ne{x->ne[1], rows, 1, 1} &&
         s->ne == Ne{1, x->ne[1], rows, 1};
}
bool AcceptsOrderedReduce(const ex::CapabilityQuery& q) {
  const ex::OperandFormat* x = Operand(q, 0);
  const ex::OperandFormat* w = Operand(q, 1);
  const ex::OperandFormat* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || x == nullptr || w == nullptr || out == nullptr || Has(q, 3)) return false;
  const std::uint64_t width = x->ne[0];
  const std::uint64_t slots = x->ne[1];
  const std::uint64_t rows = x->ne[2];
  using Ne = std::array<std::uint64_t, 4>;
  if (width == 0 || slots == 0 || rows == 0 || x->ne[3] != 1 || w->ne != Ne{slots, rows, 1, 1} ||
      out->ne != Ne{width, rows, 1, 1})
    return false;
  std::uint64_t bytes = 4;
  if (__builtin_mul_overflow(bytes, width, &bytes) ||
      __builtin_mul_overflow(bytes, slots, &bytes) || __builtin_mul_overflow(bytes, rows, &bytes) ||
      bytes > static_cast<std::uint64_t>(INT64_MAX))
    return false;
  return (!x->memory || PackedOf(x, 4)) && (!w->memory || PackedOf(w, 4)) &&
         (!out->memory || PackedOf(out, 4));
}
bool AcceptsBlockMix(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::BlockMixParams>(q);
  const auto* entries = Operand(q, 0);
  const auto* queries = Operand(q, 1);
  const auto* partial = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !entries || !queries || !out || !(p->eps > 0.0F) || !std::isfinite(p->eps))
    return false;
  const std::uint64_t w = entries->ne[0];
  const std::uint64_t n = entries->ne[1];
  const std::uint64_t rows = entries->ne[2];
  const std::uint64_t total_n = n + (partial != nullptr ? 1U : 0U);
  const std::uint64_t qn = queries->ne[1];
  using Ne = std::array<std::uint64_t, 4>;
  if (w == 0 || w > static_cast<std::uint64_t>(INT32_MAX) || n == 0 || total_n > 16 || qn == 0 ||
      qn > 4 || rows == 0 || rows > 65535 || entries->ne[3] != 1 ||
      queries->ne != Ne{w, qn, 1, 1} || out->ne != Ne{w, qn, rows, 1})
    return false;
  if (partial != nullptr && (partial->encoding != Encoding::kF32 ||
                             partial->layout != Layout::kDense || partial->ne != Ne{w, rows, 1, 1}))
    return false;
  if (entries->memory && (entries->memory->nb[0] != 4 || entries->memory->nb[1] % 4 != 0 ||
                          entries->memory->nb[2] % 4 != 0 || entries->memory->nb[1] < w * 4))
    return false;
  return (!queries->memory || PackedOf(queries, 4)) &&
         (!partial || !partial->memory || PackedOf(partial, 4)) &&
         (!out->memory || PackedOf(out, 4));
}

bool AcceptsWriteSlots(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::WriteSlotsParams>(q);
  const auto* r = Operand(q, 0);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !r || !out || p->count < 1 || p->count > 7) return false;
  const std::uint64_t w = r->ne[0];
  const std::uint64_t streams = r->ne[1];
  const std::uint64_t rows = r->ne[2];
  using Ne = std::array<std::uint64_t, 4>;
  if (w == 0 || w > static_cast<std::uint64_t>(INT32_MAX) || streams == 0 || streams > 64 ||
      rows == 0 || rows > 65535 || r->ne[3] != 1 || out->ne != Ne{w, streams, rows, 1})
    return false;
  if ((r->memory && !PackedOf(r, 4)) || (out->memory && !PackedOf(out, 4))) return false;
  for (std::uint8_t k = 0; k < p->count; ++k) {
    const auto* v = Operand(q, static_cast<std::uint8_t>(1 + k));
    if (!v || p->slots.at(k) >= streams || v->encoding != Encoding::kF32 ||
        v->layout != Layout::kDense || v->ne != Ne{w, rows, 1, 1} || (v->memory && !PackedOf(v, 4)))
      return false;
  }
  return true;
}

bool AcceptsDualRmsNormConcat(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormParams>(q);
  const auto* a = Operand(q, 0);
  const auto* b = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !a || !b || !out || !(p->eps > 0.0F) || !std::isfinite(p->eps))
    return false;
  const std::uint64_t w = a->ne[0];
  const std::uint64_t rows = a->ne[1];
  using Ne = std::array<std::uint64_t, 4>;
  if (w == 0 || w > static_cast<std::uint64_t>(INT32_MAX / 2) || rows == 0 || rows > 65535 ||
      a->ne != Ne{w, rows, 1, 1} || b->ne != Ne{w, rows, 1, 1} || out->ne != Ne{2 * w, rows, 1, 1})
    return false;
  return (!a->memory || PackedOf(a, 4)) && (!b->memory || PackedOf(b, 4)) &&
         (!out->memory || PackedOf(out, 4));
}

bool AcceptsTanhGateMix(const ex::CapabilityQuery& q) {
  const auto* x = Operand(q, 0);
  const auto* m = Operand(q, 1);
  const auto* f = Operand(q, 2);
  const auto* g = Operand(q, 3);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !x || !m || !f || !g || !out) return false;
  if (x->ne != m->ne || x->ne != f->ne || x->ne != g->ne || x->ne != out->ne) return false;
  return std::ranges::all_of(std::array{x, m, f, g, out},
                             [](const auto* op) { return !op->memory || PackedOf(op, 4); });
}

bool AcceptsDualGateProjTanhMix(const ex::CapabilityQuery& q) {
  const auto* x = Operand(q, 0);
  const auto* m = Operand(q, 1);
  const auto* down = Operand(q, 2);
  const auto* forget_w = Operand(q, 3);
  const auto* gain_w = Operand(q, 4);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U || !x || !m || !down || !forget_w || !gain_w ||
      !out)
    return false;
  const std::uint64_t width = x->ne[0];
  const std::uint64_t rows = x->ne[1];
  const std::uint64_t k = down->ne[0];
  if (width == 0 || width > static_cast<std::uint64_t>(INT32_MAX) || rows < 1 || rows > 65535 ||
      k < 8 || k > 512 || (k % 8) != 0 || x->ne[2] != 1 || x->ne[3] != 1 || m->ne != x->ne ||
      out->ne != x->ne || down->ne != std::array<std::uint64_t, 4>{k, rows, 1, 1} ||
      forget_w->ne != std::array<std::uint64_t, 4>{k, width, 1, 1} || gain_w->ne != forget_w->ne ||
      forget_w->encoding != gain_w->encoding) {
    return false;
  }
  const auto weight_packed16 = [](const ex::OperandFormat* op) {
    if (!op->memory) return true;
    const std::uint64_t elem = op->encoding == Encoding::kF32 ? 4ULL : 2ULL;
    const std::uint64_t pitch = op->ne[0] * elem;
    const std::uint64_t bytes = pitch * op->ne[1];
    const auto& mem = *op->memory;
    const bool align_ok =
        mem.root_alignment == 0 || (mem.root_alignment >= 16 && (mem.root_alignment % 16) == 0);
    return mem.nb == std::array<std::uint64_t, 4>{elem, pitch, bytes, bytes} && align_ok &&
           (mem.view_offset % 16) == 0;
  };
  return std::ranges::all_of(std::array{x, m, down, out},
                             [](const auto* op) { return !op->memory || PackedOf(op, 4); }) &&
         weight_packed16(forget_w) && weight_packed16(gain_w);
}

bool AcceptsL2Clip(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::L2ClipParams>(q);
  const auto* x = Operand(q, 0);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !x || !out || !std::isfinite(p->threshold) || !(p->threshold > 0.0F) ||
      !std::isfinite(p->eps) || p->eps < 0.0F)
    return false;
  if (x->ne[0] == 0 || x->ne[0] > static_cast<std::uint64_t>(INT32_MAX) || x->ne != out->ne)
    return false;
  return (!x->memory || PackedOf(x, 4)) && (!out->memory || PackedOf(out, 4));
}

bool AcceptsLlama4QueryScale(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::Llama4QueryScaleParams>(q);
  const auto* query = Operand(q, 0);
  const auto* pos = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !query || !pos || !out || !std::isfinite(p->beta) || p->beta < 0.0F ||
      p->orig_ctx == 0 || p->orig_ctx > static_cast<std::uint32_t>(INT32_MAX))
    return false;
  if (query->ne[0] == 0 || query->ne[1] == 0 || query->ne[2] == 0 || query->ne[3] != 1 ||
      pos->ne[0] != query->ne[2] || pos->ne[1] != 1 || pos->ne[2] != 1 || pos->ne[3] != 1 ||
      query->ne != out->ne)
    return false;
  return (!query->memory || PackedOf(query, 4)) && (!pos->memory || PackedOf(pos, 4)) &&
         (!out->memory || PackedOf(out, 4));
}

constexpr std::array<Rule, 5> kDsaKvStoreRules = {
    {{.operand = 0, .encodings = kFp8, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kI64, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kDsaIdxStoreRules = {
    {{.operand = 0, .encodings = kFp8, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kI64, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kDsaIdxSelectRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kFp8, .layouts = kDense},
     {.operand = 3, .encodings = kI32, .layouts = kDense},
     {.operand = kOut, .encodings = kI32, .layouts = kDense}}};
constexpr std::array<Rule, 4> kDsaSparseMqaRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kFp8, .layouts = kDense},
     {.operand = 2, .encodings = kI32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};
constexpr std::array<Rule, 5> kGdpRecurrenceRules = {
    {{.operand = 0, .encodings = kF32, .layouts = kDense},
     {.operand = 1, .encodings = kF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = 3, .encodings = kF32, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense}}};

bool AcceptsDsaKvStoreFp8Ds(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::DsaKvStoreParams>(q);
  return Built(q) && p && p->head_dim > 0 && (p->head_dim % 128U) == 0 && p->head_dim <= 512U;
}
bool AcceptsDsaIndexerStoreFp8(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::DsaIndexerStoreParams>(q);
  return Built(q) && p && p->index_dim > 0 && (p->index_dim % 128U) == 0;
}
bool AcceptsDsaIndexerSelectFp8(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::DsaIndexerSelectParams>(q);
  const auto* cache = Operand(q, 2);
  return Built(q) && p && cache && p->index_dim > 0 && (p->index_dim % 128U) == 0 &&
         p->indexer_heads > 0 && p->top_k > 0 && p->read_cells > 0 &&
         std::uint64_t{p->read_cells} <= cache->ne[1];
}
bool AcceptsDsaSparseMqaFp8Ds(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::DsaSparseMqaParams>(q);
  const auto* cache = Operand(q, 1);
  if (!Built(q) || !p || !cache || p->heads == 0 || p->head_dim == 0 || (p->head_dim % 128U) != 0 ||
      p->head_dim > 512U || p->read_cells == 0 || std::uint64_t{p->read_cells} > cache->ne[1]) {
    return false;
  }
  const auto* sel = Operand(q, 3);
  return !sel || (sel->encoding == Encoding::kI32 && p->top_k > 0);
}
bool AcceptsGdpRecurrenceF32(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::GdpRecurrenceParams>(q);
  if (!Built(q) || !p || p->k_heads == 0 || p->v_heads == 0 || (p->v_heads % p->k_heads) != 0 ||
      p->k_head_dim == 0 || p->v_head_dim == 0 || p->householder == 0 || p->grouped > 1U) {
    return false;
  }
  const std::uint64_t smem =
      std::uint64_t{p->k_head_dim} * std::uint64_t{p->v_head_dim} * sizeof(float);
  return smem <= ir::kGdpRecurrenceMaxSmemBytes;
}

bool AcceptsRelu2(const ex::CapabilityQuery& q) {
  const auto* x = Operand(q, 0);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !x || !out || x->ne[0] == 0 || x->ne != out->ne) return false;
  const auto ok = [](const ex::OperandFormat* op) {
    return !op->memory || (op->memory->nb[0] == 4 && PackedOf(op, 4));
  };
  return ok(x) && ok(out);
}

bool AcceptsClampedRelu2(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ClampedRelu2Params>(q);
  if (!p || !std::isfinite(p->clamp_scale) || p->clamp_scale < 0.0F) return false;
  return AcceptsRelu2(q);
}

constexpr std::array<Rule, 7> kWideReadNormRules = {
    Rule{.operand = 0, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 1, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 2, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 3, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 4, .encodings = kF32, .layouts = kDense},
    Rule{.operand = kOut, .encodings = kF32, .layouts = kDense},
    Rule{.operand = kOut + 1, .encodings = kF32, .layouts = kDense},
};

bool AcceptsWideReadNorm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::WideReadNormParams>(q);
  const auto* r = Operand(q, 0);
  const auto* rl = Operand(q, 1);
  const auto* nw = Operand(q, 2);
  const auto* out0 = Operand(q, kOut);
  if (!Built(q) || !p || !r || !rl || !nw || !out0 || p->dual > 1U || !std::isfinite(p->eps) ||
      p->eps <= 0.0F) {
    return false;
  }
  const std::uint64_t w = r->ne[0];
  const std::uint64_t s = r->ne[1];
  const std::uint64_t rows = r->ne[2];
  const auto packed = [](const ex::OperandFormat* op) {
    return op != nullptr && (!op->memory || (op->memory->nb[0] == 4 && PackedOf(op, 4)));
  };
  if (w == 0 || w > INT32_MAX || s < 2 || s > 16 || rows == 0 || rows > INT32_MAX ||
      r->ne[3] != 1 || rl->ne != std::array<std::uint64_t, 4>{s, 1, 1, 1} ||
      nw->ne != std::array<std::uint64_t, 4>{w, 1, 1, 1} ||
      out0->ne != std::array<std::uint64_t, 4>{w, rows, 1, 1} || !packed(r) || !packed(rl) ||
      !packed(nw) || !packed(out0)) {
    return false;
  }
  if (p->dual != 0U) {
    const auto* srl = Operand(q, 3);
    const auto* snw = Operand(q, 4);
    const auto* out1 = Operand(q, kOut + 1);
    return srl && snw && out1 && !Has(q, 5) && !Has(q, kOut + 2) &&
           srl->ne == std::array<std::uint64_t, 4>{s, 1, 1, 1} &&
           snw->ne == std::array<std::uint64_t, 4>{w, 1, 1, 1} &&
           out1->ne == std::array<std::uint64_t, 4>{w, rows, 1, 1} && packed(srl) && packed(snw) &&
           packed(out1);
  }
  return !Has(q, 3) && !Has(q, kOut + 1);
}

constexpr std::array<Rule, 5> kWideWriteRules = {
    Rule{.operand = 0, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 1, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 2, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 3, .encodings = kF32, .layouts = kDense},
    Rule{.operand = kOut, .encodings = kF32, .layouts = kDense},
};

bool AcceptsWideWrite(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::WideWriteParams>(q);
  const auto* r = Operand(q, 0);
  const auto* u = Operand(q, 1);
  const auto* wl = Operand(q, 2);
  const auto* rl = Operand(q, 3);
  const auto* out = Operand(q, kOut);
  if (!Built(q) || !p || !r || !u || !wl || !rl || !out || Has(q, 4) || Has(q, kOut + 1) ||
      !std::isfinite(p->max_forget) || p->max_forget < 0.0F || p->max_forget > 1.0F) {
    return false;
  }
  const std::uint64_t w = r->ne[0];
  const std::uint64_t s = r->ne[1];
  const std::uint64_t rows = r->ne[2];
  const auto packed = [](const ex::OperandFormat* op) {
    return op != nullptr && (!op->memory || (op->memory->nb[0] == 4 && PackedOf(op, 4)));
  };
  return w > 0 && w <= INT32_MAX && s >= 2 && s <= 16 && rows > 0 && rows <= INT32_MAX &&
         r->ne[3] == 1 && u->ne == std::array<std::uint64_t, 4>{w, rows, 1, 1} &&
         wl->ne == std::array<std::uint64_t, 4>{s, 1, 1, 1} &&
         rl->ne == std::array<std::uint64_t, 4>{s, 1, 1, 1} && out->ne == r->ne && packed(r) &&
         packed(u) && packed(wl) && packed(rl) && packed(out);
}

constexpr std::array<Rule, 4> kDynamicConvRules = {
    Rule{.operand = 0, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 1, .encodings = kF32, .layouts = kDense},
    Rule{.operand = 2, .encodings = kF32, .layouts = kDense},
    Rule{.operand = kOut, .encodings = kF32, .layouts = kDense},
};

bool AcceptsDynamicConv(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::DynamicConvParams>(q);
  const auto* v = Operand(q, 0);
  const auto* d = Operand(q, 1);
  const auto* base = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !v || !d || !base || !out || p->side > 1 || p->taps == 0 ||
      p->group == 0 || p->seg_rows == 0)
    return false;
  const std::uint64_t width = v->ne[0];
  const std::uint64_t rows = v->ne[1];
  if (width == 0 || rows == 0 || v->ne[2] != 1 || v->ne[3] != 1 || out->ne != v->ne ||
      width % p->group != 0 || rows % p->seg_rows != 0 ||
      d->ne != std::array<std::uint64_t, 4>{2 * std::uint64_t{p->taps} * (width / p->group), rows,
                                            1, 1} ||
      base->ne != std::array<std::uint64_t, 4>{width, p->taps, 2, 1} ||
      width > static_cast<std::uint64_t>(INT32_MAX) ||
      rows > static_cast<std::uint64_t>(INT32_MAX) ||
      width * rows > static_cast<std::uint64_t>(INT32_MAX))
    return false;
  if ((v->memory && !PackedOf(v, 4)) || (d->memory && !PackedOf(d, 4)) ||
      (base->memory && !PackedOf(base, 4)) || (out->memory && !PackedOf(out, 4)))
    return false;
  return true;
}

bool AcceptsShortConv(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ShortConvParams>(q);
  const auto* x = Operand(q, 0);
  const auto* taps = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !x || !taps || !out || !std::isfinite(p->scale) || p->owners == 0 ||
      p->owners > ir::kShortConvOwnersMax || p->residual > 1)
    return false;
  const std::uint64_t width = x->ne[0];
  const std::uint64_t total = x->ne[1];
  const std::uint64_t kernel = taps->ne[0];
  const std::uint64_t rows_per_owner = total / p->owners;
  const std::uint64_t prefill_tiles = (rows_per_owner + 15) / 16;
  if (x->ne[2] != 1 || x->ne[3] != 1 || taps->ne[1] != width || taps->ne[2] != 1 ||
      taps->ne[3] != 1 || out->ne != x->ne || kernel < 2 || kernel > 8 || total % p->owners != 0 ||
      width > static_cast<std::uint64_t>(INT32_MAX) ||
      total > static_cast<std::uint64_t>(INT32_MAX) ||
      width * total > static_cast<std::uint64_t>(INT32_MAX) ||
      (rows_per_owner > 32 && prefill_tiles * p->owners > 65535))
    return false;
  if ((x->memory && !PackedOf(x, 4)) || (taps->memory && !PackedOf(taps, 4)) ||
      (out->memory && !PackedOf(out, 4)))
    return false;
  if (p->dynamic_heads > 0) {
    const auto* coeffs = Operand(q, 3);
    if (!coeffs || coeffs->encoding != Encoding::kF32 || coeffs->layout != Layout::kDense ||
        coeffs->ne != std::array<std::uint64_t, 4>{kernel, p->dynamic_heads, total, 1} ||
        width % p->dynamic_heads != 0 || (coeffs->memory && !PackedOf(coeffs, 4)))
      return false;
  }
  if (const auto* addend = Operand(q, 4); addend != nullptr) {
    if (addend->encoding != Encoding::kF32 || addend->layout != Layout::kDense ||
        addend->ne != x->ne)
      return false;
    if (addend->memory) {
      const auto& am = *addend->memory;
      const bool align_ok =
          am.root_alignment == 0 || (am.root_alignment >= 4 && (am.root_alignment % 4) == 0);
      if (am.nb[0] != 4 || am.nb[1] < width * 4 || (am.nb[1] % 4) != 0 || !align_ok ||
          (am.view_offset % 4) != 0)
        return false;
    }
  }
  const std::uint64_t hist_elems = (kernel - 1) * width;
  for (std::uint8_t o = 0; o < p->owners; ++o) {
    const auto* h = Operand(q, 5 + o);
    if (!h || h->encoding != Encoding::kF32 || h->layout != Layout::kDense ||
        h->ne[0] * h->ne[1] * h->ne[2] * h->ne[3] != hist_elems || (h->memory && !PackedOf(h, 4)))
      return false;
  }
  return true;
}

bool AcceptsGatedShortConv(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::GatedShortConvParams>(q);
  const auto* bcx = Operand(q, 0);
  const auto* taps = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !bcx || !taps || !out || p->owners == 0 ||
      p->owners > ir::kGatedShortConvOwnersMax || p->save_bx > 1)
    return false;
  const std::uint64_t width3 = bcx->ne[0];
  const std::uint64_t total = bcx->ne[1];
  const std::uint64_t kernel = taps->ne[0];
  const std::uint64_t width = taps->ne[1];
  const std::uint64_t rows_per_owner = total / p->owners;
  const std::uint64_t prefill_tiles = (rows_per_owner + 15) / 16;
  const std::array<std::uint64_t, 4> expected_out{width, total, 1, 1};
  if (bcx->ne[2] != 1 || bcx->ne[3] != 1 || width3 != 3 * width || taps->ne[2] != 1 ||
      taps->ne[3] != 1 || out->ne != expected_out || kernel < 2 || kernel > 8 ||
      total % p->owners != 0 || width3 > static_cast<std::uint64_t>(INT32_MAX) ||
      total > static_cast<std::uint64_t>(INT32_MAX) ||
      width3 * total > static_cast<std::uint64_t>(INT32_MAX) ||
      (p->save_bx != 0 && 2 * width * total > static_cast<std::uint64_t>(INT32_MAX)) ||
      (rows_per_owner > 32 && prefill_tiles * p->owners > 65535))
    return false;
  if ((bcx->memory && !PackedOf(bcx, 4)) || (taps->memory && !PackedOf(taps, 4)) ||
      (out->memory && !PackedOf(out, 4)))
    return false;
  if (p->save_bx != 0) {
    const auto* bx_out = Operand(q, ex::kOutputOperand + 1);
    if (!bx_out || bx_out->encoding != Encoding::kF32 || bx_out->layout != Layout::kDense ||
        bx_out->ne != expected_out || (bx_out->memory && !PackedOf(bx_out, 4)))
      return false;
  }
  const std::uint64_t hist_elems = (kernel - 1) * width;
  for (std::uint8_t o = 0; o < p->owners; ++o) {
    const auto* h = Operand(q, 3 + o);
    if (!h || h->encoding != Encoding::kF32 || h->layout != Layout::kDense ||
        h->ne[0] * h->ne[1] * h->ne[2] * h->ne[3] != hist_elems || (h->memory && !PackedOf(h, 4)))
      return false;
  }
  return true;
}

bool AcceptsStatelessAttn(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::StatelessAttnParams>(q);
  const auto* queries = Operand(q, 0);
  const auto* keys = Operand(q, 1);
  const auto* values = Operand(q, 2);
  const auto* bounds = Operand(q, 3);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !std::isfinite(p->scale) || !(p->scale > 0.0F) ||
      !std::isfinite(p->softcap) || p->softcap < 0.0F || p->bidirectional > 1 ||
      p->window > static_cast<std::uint32_t>(INT32_MAX) || !queries || !keys || !values ||
      !bounds || !out) {
    return false;
  }
  const std::uint64_t kd = queries->ne[0];
  const std::uint64_t heads = queries->ne[1];
  const std::uint64_t rows = queries->ne[2];
  const std::uint64_t kv_heads = keys->ne[1];
  const std::uint64_t vd = values->ne[0];
  using Ne = std::array<std::uint64_t, 4>;
  if (kd == 0 || vd == 0 || heads == 0 || kv_heads == 0 || rows == 0 || heads % kv_heads != 0 ||
      queries->ne[3] != 1 || keys->ne != Ne{kd, kv_heads, rows, 1} ||
      values->ne != Ne{vd, kv_heads, rows, 1} || bounds->ne != Ne{2, rows, 1, 1} ||
      out->ne != Ne{vd, heads, rows, 1}) {
    return false;
  }
  if (rows > static_cast<std::uint64_t>(INT32_MAX) / heads ||
      kd > static_cast<std::uint64_t>(INT32_MAX) || vd > static_cast<std::uint64_t>(INT32_MAX)) {
    return false;
  }
  auto aligned_f32 = [](const ex::OperandFormat* op) {
    if (!op->memory) return true;
    for (std::size_t d = 0; d < 4; ++d) {
      if (op->memory->nb[d] % sizeof(float) != 0) return false;
    }
    return true;
  };
  return aligned_f32(queries) && aligned_f32(keys) && aligned_f32(values) &&
         (!bounds->memory || PackedOf(bounds, sizeof(std::int32_t))) &&
         (!out->memory || PackedOf(out, sizeof(float)));
}

bool AcceptsBiasedAttn(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::BiasedAttnParams>(q);
  const auto* queries = Operand(q, 0);
  const auto* keys = Operand(q, 1);
  const auto* values = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  const auto* rel_table = Operand(q, 4);
  const auto* q_pos = Operand(q, 5);
  const auto* cell_pos = Operand(q, 6);
  const auto* row_sinks = Operand(q, 7);
  const auto* rel_proj = Operand(q, 8);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !std::isfinite(p->scale) || !(p->scale > 0.0F) || !queries || !keys ||
      !values || !mask || !out) {
    return false;
  }
  const bool has_rel = rel_table != nullptr;
  const bool has_rel_proj = rel_proj != nullptr;
  if ((q_pos != nullptr) != has_rel || (cell_pos != nullptr) != has_rel) return false;
  if (has_rel_proj && !has_rel) return false;
  const bool has_sinks = row_sinks != nullptr;
  if (!has_rel && !has_sinks) return false;
  if (keys->encoding != values->encoding) return false;
  const std::uint64_t dim = queries->ne[0];
  const std::uint64_t rows = queries->ne[1];
  const std::uint64_t heads = queries->ne[2];
  const std::uint64_t cells = keys->ne[1];
  const std::uint64_t kv_heads = keys->ne[2];
  const std::uint64_t vdim = values->ne[0];
  using Ne = std::array<std::uint64_t, 4>;
  if (dim == 0 || dim > 512 || vdim == 0 || vdim > 512 || rows == 0 || rows > 65535 || heads == 0 ||
      heads > 65535 || cells == 0 || cells > static_cast<std::uint64_t>(INT32_MAX) ||
      kv_heads == 0 || heads % kv_heads != 0 || queries->ne[3] != 1 || keys->ne[0] != dim ||
      keys->ne[3] != 1 || values->ne[1] != cells || values->ne[2] != kv_heads ||
      values->ne[3] != 1 || mask->ne[0] != cells || mask->ne[1] < rows || mask->ne[2] != 1 ||
      mask->ne[3] != 1 || out->ne != Ne{vdim, heads, rows, 1}) {
    return false;
  }
  auto aligned_strides = [](const ex::OperandFormat* op, std::uint64_t sz) {
    if (!op->memory) return true;
    for (std::size_t d = 0; d < 4; ++d) {
      if (op->memory->nb[d] % sz != 0) return false;
    }
    return true;
  };
  const std::uint64_t kv_sz = keys->encoding == Encoding::kF16 ? 2 : 4;
  const std::uint64_t m_sz = mask->encoding == Encoding::kF16 ? 2 : 4;
  if (!aligned_strides(queries, 4) || !aligned_strides(keys, kv_sz) ||
      !aligned_strides(values, kv_sz) || !aligned_strides(mask, m_sz) ||
      (out->memory && !PackedOf(out, 4))) {
    return false;
  }
  if (has_rel) {
    if (rel_table->encoding != Encoding::kF32 || q_pos->encoding != Encoding::kI32 ||
        cell_pos->encoding != Encoding::kI32 || rel_table->ne[0] == 0 ||
        rel_table->ne[0] > static_cast<std::uint64_t>(INT32_MAX) || rel_table->ne[1] != heads ||
        rel_table->ne[2] != rows || rel_table->ne[3] != 1 || q_pos->ne != Ne{rows, 1, 1, 1} ||
        cell_pos->ne != Ne{cells, 1, 1, 1} || !aligned_strides(rel_table, 4) ||
        !aligned_strides(q_pos, 4) || !aligned_strides(cell_pos, 4)) {
      return false;
    }
    if (has_rel_proj) {
      if (rel_proj->encoding != Encoding::kF32 || rel_proj->ne[0] != rel_table->ne[0] ||
          rel_proj->ne[0] > 256 || rel_proj->ne[1] == 0 ||
          rel_proj->ne[1] > static_cast<std::uint64_t>(INT32_MAX) || rel_proj->ne[2] != 1 ||
          rel_proj->ne[3] != 1 || !aligned_strides(rel_proj, 4)) {
        return false;
      }
    }
  }
  if (has_sinks) {
    if (row_sinks->encoding != Encoding::kF32 || row_sinks->ne != Ne{heads, rows, 1, 1} ||
        !aligned_strides(row_sinks, 4)) {
      return false;
    }
  }
  return true;
}

bool AcceptsOwnerBiasedAttn(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::OwnerBiasedAttnParams>(q);
  const auto* queries = Operand(q, 0);
  const auto* rel_arg = Operand(q, 1);
  const auto* q_pos = Operand(q, 2);
  const auto* row_sinks = Operand(q, 3);
  const auto* rel_proj = Operand(q, 4);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !std::isfinite(p->scale) || !(p->scale > 0.0F) || p->owners < 2 ||
      p->owners > ir::kOwnerBiasedAttnMax || !queries || !out) {
    return false;
  }
  const bool has_rel = rel_arg != nullptr;
  const bool has_sinks = row_sinks != nullptr;
  const bool has_rel_proj = rel_proj != nullptr;
  if ((q_pos != nullptr) != has_rel || (has_rel_proj && !has_rel) || (!has_rel && !has_sinks)) {
    return false;
  }
  using Ne = std::array<std::uint64_t, 4>;
  const std::uint64_t dim = queries->ne[0];
  const std::uint64_t heads = queries->ne[1];
  const std::uint64_t total_rows = queries->ne[2];
  if (dim != 128 || heads == 0 || heads > 65535 || total_rows == 0 || total_rows > 16 ||
      total_rows % p->owners != 0 || queries->ne[3] != 1 ||
      out->ne != Ne{128 * heads, total_rows, 1, 1}) {
    return false;
  }
  const std::uint64_t seg_rows = total_rows / p->owners;
  auto aligned_strides = [](const ex::OperandFormat* op, std::uint64_t sz) {
    if (!op->memory) return true;
    for (std::size_t d = 0; d < 4; ++d) {
      if (op->memory->nb[d] % sz != 0) return false;
    }
    return true;
  };
  if (queries->memory && (queries->memory->nb[0] != sizeof(float) ||
                          queries->memory->nb[1] % 16 != 0 || queries->memory->nb[2] % 16 != 0)) {
    return false;
  }
  if (out->memory && !PackedOf(out, sizeof(float))) return false;
  if (has_rel) {
    if (rel_arg->encoding != Encoding::kF32 || q_pos->encoding != Encoding::kI32 ||
        rel_arg->ne[0] == 0 || rel_arg->ne[0] > static_cast<std::uint64_t>(INT32_MAX) ||
        rel_arg->ne[1] != heads || rel_arg->ne[2] != total_rows || rel_arg->ne[3] != 1 ||
        q_pos->ne != Ne{total_rows, 1, 1, 1} || !aligned_strides(rel_arg, 4) ||
        !aligned_strides(q_pos, 4)) {
      return false;
    }
    if (has_rel_proj) {
      if (rel_proj->encoding != Encoding::kF32 || rel_proj->ne[0] != rel_arg->ne[0] ||
          rel_proj->ne[0] > 256 || rel_proj->ne[1] == 0 ||
          rel_proj->ne[1] > static_cast<std::uint64_t>(INT32_MAX) || rel_proj->ne[2] != 1 ||
          rel_proj->ne[3] != 1 || !aligned_strides(rel_proj, 4)) {
        return false;
      }
    }
  }
  if (has_sinks) {
    if (row_sinks->encoding != Encoding::kF32 || row_sinks->ne != Ne{heads, total_rows, 1, 1} ||
        !aligned_strides(row_sinks, 4)) {
      return false;
    }
  }
  const auto* k0 = Operand(q, 5);
  const auto* m0 = Operand(q, static_cast<std::uint8_t>(5 + 2 * p->owners));
  if (!k0 || !m0) return false;
  if (k0->encoding != Encoding::kF16 && k0->encoding != Encoding::kF32) return false;
  if (m0->encoding != Encoding::kF16 && m0->encoding != Encoding::kF32) return false;
  const std::uint64_t kv_heads = k0->ne[2];
  if (kv_heads == 0 || heads % kv_heads != 0) return false;
  const std::uint64_t kv_sz = k0->encoding == Encoding::kF16 ? 2 : 4;
  const std::uint64_t kv_vec_align = k0->encoding == Encoding::kF16 ? 8 : 16;
  const std::uint64_t m_sz = m0->encoding == Encoding::kF16 ? 2 : 4;
  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto* ko = Operand(q, static_cast<std::uint8_t>(5 + o));
    const auto* vo = Operand(q, static_cast<std::uint8_t>(5 + p->owners + o));
    const auto* mo = Operand(q, static_cast<std::uint8_t>(5 + 2 * p->owners + o));
    if (!ko || !vo || !mo) return false;
    if (ko->encoding != k0->encoding || vo->encoding != k0->encoding ||
        mo->encoding != m0->encoding) {
      return false;
    }
    const std::uint64_t cells = ko->ne[1];
    if (ko->ne[0] != 128 || cells == 0 || cells > static_cast<std::uint64_t>(INT32_MAX) ||
        ko->ne[2] != kv_heads || ko->ne[3] != 1 || vo->ne != Ne{128, cells, kv_heads, 1} ||
        mo->ne[0] != cells || mo->ne[1] < seg_rows || mo->ne[2] != 1 || mo->ne[3] != 1) {
      return false;
    }
    if (ko->memory && (ko->memory->nb[0] != kv_sz || ko->memory->nb[1] % kv_vec_align != 0 ||
                       ko->memory->nb[2] % kv_vec_align != 0)) {
      return false;
    }
    if (vo->memory && (vo->memory->nb[0] != kv_sz || vo->memory->nb[1] % kv_vec_align != 0 ||
                       vo->memory->nb[2] % kv_vec_align != 0)) {
      return false;
    }
    if (mo->memory && (mo->memory->nb[0] != m_sz || !aligned_strides(mo, m_sz))) return false;
    if (has_rel) {
      const auto* cpo = Operand(q, static_cast<std::uint8_t>(5 + 3 * p->owners + o));
      if (!cpo || cpo->encoding != Encoding::kI32 || cpo->ne != Ne{cells, 1, 1, 1} ||
          !aligned_strides(cpo, 4)) {
        return false;
      }
    }
  }
  return true;
}

bool AcceptsAdd(const ex::CapabilityQuery& q) {
  const auto* a = Operand(q, 0);
  const auto* b = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  return Built(q) && a != nullptr && b != nullptr && out != nullptr &&
         ((a->encoding == b->encoding && out->encoding == a->encoding) ||
          (a->encoding == Encoding::kF32 && b->encoding == Encoding::kF16 &&
           out->encoding == Encoding::kF32));
}

// CheckKvDecodeF16's contract: whole-block rows, the source contiguous at
// a whole block from its root, the destination packed F16 of its shape.
bool AcceptsKvDecode(const ex::CapabilityQuery& q) {
  const auto* from = Operand(q, 0);
  const auto* to = Operand(q, ex::kOutputOperand);
  if (!Built(q) || from == nullptr || to == nullptr || from->ne != to->ne || !from->memory ||
      !to->memory || from->ne[0] == 0)
    return false;
  const bool nvfp4 = from->encoding == Encoding::kNvfp4;
  if (nvfp4 != (from->layout == Layout::kGgmlNvfp4Blocks)) return false;
  const std::uint64_t bv = nvfp4 ? 64ULL : 32ULL;
  if (from->ne[0] % bv != 0) return false;
  // GGML's block bytes (MXFP4/NVFP4 EncodingInfo carries them in .ggml only).
  const auto block_opt =
      nvfp4 ? std::optional<std::uint32_t>{36U} : format::BlockBytes(from->encoding);
  const std::uint64_t block = block_opt.value_or(0);
  const auto& source = *from->memory;
  // block_q8_0/q4_0/q4_1 begin with an F16 scale; mxfp4/nvfp4 with a byte.
  const std::uint64_t alignment = (from->encoding == Encoding::kMxfp4 || nvfp4) ? 1 : 2;
  if (block == 0 || source.view_offset % block != 0 ||
      (source.root_alignment != 0 && source.root_alignment < alignment))
    return false;
  std::uint64_t stride = from->ne[0] / bv * block;
  std::uint64_t count = from->ne[0];
  for (std::size_t d = 1; d < 4; ++d) {
    const auto n = from->ne[d];
    if (n == 0 || n > static_cast<std::uint64_t>(INT32_MAX) / count) return false;
    if (n > 1 && source.nb[d] != stride) return false;
    count *= n;
    stride *= n;
  }
  return PackedOf(to, 2);
}

bool AcceptsConvert(const ex::CapabilityQuery& q) {
  const auto* from = Operand(q, 0);
  const auto* to = Operand(q, ex::kOutputOperand);
  if (!Built(q) || from == nullptr || to == nullptr || from->encoding == to->encoding) return false;
  const bool widen = (from->encoding == Encoding::kF16 || from->encoding == Encoding::kBF16) &&
                     to->encoding == Encoding::kF32;
  const bool narrow = from->encoding == Encoding::kF32 && to->encoding == Encoding::kF16;
  const bool integer = from->encoding == Encoding::kF32 && to->encoding == Encoding::kI32;
  const bool from_integer = from->encoding == Encoding::kI32 && to->encoding == Encoding::kF32;
  if ((!widen && !narrow && !integer && !from_integer) || from->ne != to->ne || !from->memory ||
      !to->memory || from->layout != Layout::kDense || to->layout != Layout::kDense)
    return false;
  const std::uint64_t from_size = narrow || integer || from_integer ? 4 : 2;
  const std::uint64_t to_size = narrow ? 2 : 4;
  const auto& source = *from->memory;
  const auto& destination = *to->memory;
  if ((source.root_alignment != 0 && source.root_alignment < from_size) ||
      source.view_offset % from_size != 0 ||
      (destination.root_alignment != 0 && destination.root_alignment < to_size) ||
      destination.view_offset % to_size != 0)
    return false;
  std::uint64_t count = 1;
  std::uint64_t extent = from_size;
  std::uint64_t packed_stride = to_size;
  constexpr auto signed_max = static_cast<std::uint64_t>(INT64_MAX);
  for (std::size_t d = 0; d < 4; ++d) {
    const auto n = from->ne[d];
    if (n == 0 || n > static_cast<std::uint64_t>(INT32_MAX) / count || source.nb[d] > signed_max ||
        destination.nb[d] > signed_max ||
        (n > 1 && (source.nb[d] % from_size != 0 || destination.nb[d] != packed_stride)))
      return false;
    count *= n;
    std::uint64_t step = 0;
    if (__builtin_mul_overflow(n - 1, source.nb[d], &step) ||
        __builtin_add_overflow(extent, step, &extent) || extent > signed_max ||
        __builtin_mul_overflow(packed_stride, n, &packed_stride))
      return false;
  }
  std::uint64_t end = 0;
  return !__builtin_add_overflow(source.view_offset, extent, &end);
}

bool AcceptsFp4IndexScore(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RoundedIndexScoreParams>(q);
  const auto* x = Operand(q, 0);
  if (!Built(q) || !(q.features & ex::kHwFp4) || !p || p->query != ir::QueryRounding::kFp4 ||
      p->reserved != std::array<std::uint8_t, 3>{} || !x || x->ne[0] % 32 ||
      x->ne[0] > kFp4IndexMaxChannels)
    return false;
  for (std::uint8_t i = 0; i < 4; ++i) {
    const auto* operand = Operand(q, i);
    if (!operand) return false;
    if (!operand->memory) continue;
    const auto& m = *operand->memory;
    const auto unit = operand->encoding == Encoding::kF16 ? 2U : 4U;
    if (m.nb[0] != unit || m.nb[1] % unit || m.nb[2] % unit || m.nb[3] % unit ||
        m.view_offset % unit || m.root_alignment < unit || m.root_alignment % unit)
      return false;
  }
  return true;
}
bool AcceptsIndexScore(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RoundedIndexScoreParams>(q);
  if (p && p->query != ir::QueryRounding::kF16) return false;
  const auto* query = Operand(q, 0);
  const auto* keys = Operand(q, 1);
  return Built(q) && Has(q, 3) && query != nullptr && keys != nullptr && query->ne[0] == 128 &&
         (query->ne[1] == 32 || query->ne[1] == 64) && query->ne[2] > 0 && query->ne[2] <= 65535 &&
         query->ne[3] > 0 && query->ne[3] <= 65535 && keys->ne[2] > 0 &&
         keys->ne[2] <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) - 64;
}

// llmp.argmax (CheckArgmax): F32 rows of one matrix, a block a row; each
// row's elements packed, rows a whole number of floats apart and not
// overlapping (a strided view of a padded head's rows reads in place).
bool AcceptsArgmax(const ex::CapabilityQuery& q) {
  const auto* x = Operand(q, 0);
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  if (!Built(q) || x == nullptr || x->ne[0] == 0 || x->ne[1] == 0 || x->ne[2] != 1 ||
      x->ne[3] != 1 || x->ne[0] > max || x->ne[1] > max)
    return false;
  if (!x->memory) return true;
  const auto& m = *x->memory;
  return m.nb[0] == sizeof(float) && m.nb[1] % sizeof(float) == 0 &&
         m.nb[1] >= x->ne[0] * sizeof(float) && m.view_offset % sizeof(float) == 0 &&
         (m.root_alignment == 0 ||
          (m.root_alignment >= sizeof(float) && m.root_alignment % sizeof(float) == 0));
}
// llmp.sample (CheckSampleRows): the rows kind only, over rows as the
// argmax takes them, with each row's parameters.
bool AcceptsSample(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::SampleParams>(q);
  const auto* rows = Operand(q, 1);
  const auto* x = Operand(q, 0);
  if (!p || p->kind != ir::SampleKind::kRows || rows == nullptr || x == nullptr ||
      x->ne[0] > (std::uint64_t{1} << 30) || !AcceptsArgmax(q))
    return false;
  if (!rows->memory) return true;
  const auto& m = *rows->memory;
  return m.nb[0] == sizeof(std::int32_t) && m.nb[1] == rows->ne[0] * sizeof(std::int32_t) &&
         m.view_offset % sizeof(std::int32_t) == 0 &&
         (m.root_alignment == 0 || (m.root_alignment >= sizeof(std::int32_t) &&
                                    m.root_alignment % sizeof(std::int32_t) == 0));
}
bool AcceptsTopK(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::TopKParams>(q);
  const auto* x = Operand(q, 0);
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  return Built(q) && p && x != nullptr && p->k > 0 && p->k <= x->ne[0] && x->ne[0] <= max &&
         x->ne[1] != 0 && x->ne[2] != 0 && x->ne[3] != 0 && x->ne[1] <= max / x->ne[2] / x->ne[3];
}

// llmp.top_k.stable: the incumbent's shapes, k at most 65,536 and the
// radix select's extents (CheckStableTopK).
bool AcceptsStableTopK(const ex::CapabilityQuery& q) {
  if (!AcceptsTopK(q)) return false;
  const auto p = ParamsOf<ir::TopKParams>(q);
  const auto* x = Operand(q, 0);
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  return p && x && p->k <= 65536 && x->ne[0] <= max / 4 &&
         x->ne[1] * x->ne[2] * x->ne[3] <= max / p->k;
}

bool AcceptsCont(const ex::CapabilityQuery& q) {
  const auto* input = Operand(q, 0);
  const auto* output = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !input || !output || input->encoding != output->encoding ||
      (input->encoding != Encoding::kF32 && input->encoding != Encoding::kF16 &&
       input->encoding != Encoding::kBF16 && input->encoding != Encoding::kI32) ||
      input->layout != Layout::kDense || output->layout != Layout::kDense)
    return false;
  // CheckCont's upstream 64-thread scalar grid bound. Strides/addresses are
  // validated at launch; operand format metadata contains neither.
  constexpr auto max = (static_cast<std::uint64_t>(INT32_MAX) * 64) - 1;
  const auto elements = [](const ex::OperandFormat& value) {
    std::uint64_t n = 1;
    for (const auto dim : value.ne) {
      if (!dim || dim > max / n) return std::uint64_t{0};
      n *= dim;
    }
    return n;
  };
  const auto count = elements(*input);
  return count != 0 && count == elements(*output);
}

bool AcceptsRoundedIndexScore(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RoundedIndexScoreParams>(q);
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U || !p || p->query != ir::QueryRounding::kF16 ||
      p->reserved[0] || p->reserved[1] || p->reserved[2])
    return false;
  constexpr std::array<std::uint8_t, 5> indexes{0, 1, 2, 3, ex::kOutputOperand};
  constexpr std::array<std::uint64_t, 5> needed{8, 16, 4, 4, 4};
  std::array<ScoreOperand, 5> metadata{};
  for (std::size_t i = 0; i < indexes.size(); ++i) {
    const auto* operand = Operand(q, indexes[i]);
    if (!operand || !operand->memory) return false;
    const auto& memory = *operand->memory;
    if (memory.root_alignment < needed[i] ||
        (memory.root_alignment & (memory.root_alignment - 1)) != 0)
      return false;
    metadata[i] = {.ne = operand->ne, .nb = memory.nb, .offset = memory.view_offset};
  }
  return RoundedIndexScoreFits(metadata);
}

bool AcceptsDsv4LidMask(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RoundedIndexMaskParams>(q);
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U || !p || p->top == 0 || p->top > 65536 ||
      p->cells == 0 || p->cells > INT32_MAX / 4 || p->raw_cells == 0)
    return false;
  constexpr std::array<std::uint8_t, 6> indexes{0, 1, 2, 3, 4, ex::kOutputOperand};
  constexpr std::array<std::uint64_t, 6> alignment{8, 16, 4, 4, 2, 2};
  std::array<const ex::OperandFormat*, 6> op{};
  std::array<const decltype(op[0]->memory)::value_type*, 6> mems{};
  for (std::size_t i = 0; i < op.size(); ++i) {
    const auto* op_i = Operand(q, indexes[i]);
    if (!op_i || !op_i->memory) return false;
    const auto& m = *op_i->memory;
    if (m.root_alignment < alignment[i] || (m.root_alignment & (m.root_alignment - 1)) ||
        m.view_offset % alignment[i])
      return false;
    op[i] = op_i;
    mems[i] = &m;
  }
  const auto rows = op[0]->ne[2];
  const auto width = std::uint64_t{p->raw_cells} + p->cells;
  if (rows == 0 || rows > std::uint64_t{65535} * 4 || rows > INT32_MAX / p->top ||
      width > std::uint64_t{65535} * 4096 || rows > INT32_MAX / width ||
      op[0]->ne != std::array<std::uint64_t, 4>{128, 64, rows, 1} ||
      op[1]->ne != std::array<std::uint64_t, 4>{128, 1, p->cells, 1} ||
      op[2]->ne != std::array<std::uint64_t, 4>{64, rows, 1, 1} ||
      op[3]->ne != std::array<std::uint64_t, 4>{rows, 1, 1, 1} || op[4]->ne[0] == 0 ||
      op[4]->ne[0] > p->raw_cells || op[4]->ne[1] != rows || op[4]->ne[2] != 1 ||
      op[4]->ne[3] != 1 || op[5]->ne != std::array<std::uint64_t, 4>{width, rows, 1, 1})
    return false;
  const auto& qnb = mems[0]->nb;
  const auto& knb = mems[1]->nb;
  const auto& wnb = mems[2]->nb;
  const auto& cnb = mems[3]->nb;
  const auto& rnb = mems[4]->nb;
  const auto& onb = mems[5]->nb;
  return qnb[0] == 4 && qnb[1] % 8 == 0 && qnb[2] % 8 == 0 && qnb[2] / 4 <= INT32_MAX / rows &&
         knb[0] == 2 && knb[2] % 16 == 0 && knb[2] / 2 <= INT32_MAX / p->cells && wnb[0] == 4 &&
         wnb[1] % 4 == 0 && wnb[1] / 4 <= INT32_MAX / rows && cnb[0] == 4 && cnb[1] == rows * 4 &&
         cnb[2] == cnb[1] && cnb[3] == cnb[1] && rnb[0] == 2 && rnb[1] % 2 == 0 &&
         rnb[1] / 2 <= INT32_MAX / rows && onb[0] == 2 && onb[1] == width * 2 &&
         onb[2] == width * rows * 2 && onb[3] == onb[2];
}

bool AcceptsSelect(const ex::CapabilityQuery& q) {
  const auto* condition = Operand(q, 0);
  const auto* yes = Operand(q, 1);
  const auto* no = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!Built(q) || q.operands.size() != 4 || !condition || !yes || !no || !out ||
      condition->encoding != Encoding::kI32 || condition->layout != Layout::kDense ||
      yes->layout != Layout::kDense || no->layout != Layout::kDense ||
      out->layout != Layout::kDense || yes->encoding != no->encoding ||
      yes->encoding != out->encoding || yes->ne != out->ne)
    return false;
  const auto& info = format::Info(yes->encoding);
  if (!info.ggml || info.block_elements != 1) return false;
  std::uint64_t elements = 1;
  for (unsigned axis = 0; axis < 4; ++axis) {
    if (!condition->ne[axis] || !no->ne[axis] || !yes->ne[axis] ||
        yes->ne[axis] % condition->ne[axis] || yes->ne[axis] % no->ne[axis] ||
        __builtin_mul_overflow(elements, yes->ne[axis], &elements) || elements > INT32_MAX)
      return false;
  }
  return true;
}
bool AcceptsPrefixOverwrite(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::PrefixOverwriteParams>(q);
  const auto* values = Operand(q, 0);
  const auto* counts = Operand(q, 1);
  constexpr auto max = static_cast<std::uint64_t>(INT32_MAX);
  return Built(q) && p && values && counts && values->ne[0] > 0 && values->ne[0] <= max &&
         values->ne[1] > 0 && values->ne[1] <= max / values->ne[0] && values->ne[2] == 1 &&
         values->ne[3] == 1 && counts->ne == std::array<std::uint64_t, 4>{values->ne[1], 1, 1, 1};
}

// CheckRelativeBias's shape bounds: every index within I32.
bool AcceptsRelativeBias(const ex::CapabilityQuery& q) {
  const auto* table = Operand(q, 0);
  const auto* q_pos = Operand(q, 1);
  const auto* cell_pos = Operand(q, 2);
  constexpr auto max = static_cast<std::uint64_t>(INT32_MAX);
  if (!Built(q) || !table || !q_pos || !cell_pos) return false;
  const std::uint64_t distances = table->ne[0];
  const std::uint64_t heads = table->ne[1];
  const std::uint64_t rows = table->ne[2];
  const std::uint64_t cells = cell_pos->ne[0];
  return distances > 0 && distances <= max && heads > 0 && rows > 0 && table->ne[3] == 1 &&
         cells > 0 && cells <= max && rows <= max / cells && heads <= max / (cells * rows) &&
         q_pos->ne == std::array<std::uint64_t, 4>{rows, 1, 1, 1} &&
         cell_pos->ne == std::array<std::uint64_t, 4>{cells, 1, 1, 1};
}

bool AcceptsFwht(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::FwhtParams>(q);
  const auto* x = Operand(q, 0);
  if (!Built(q) || !p || !x || p->block_size < 1 || p->block_size > 8192 ||
      !std::has_single_bit(p->block_size) || x->ne[0] == 0 || x->ne[0] % p->block_size != 0) {
    return false;
  }
  std::uint64_t elem_bytes = 0;
  if (x->encoding == format::Encoding::kF16) {
    elem_bytes = 2;
  } else if (x->encoding == format::Encoding::kF32) {
    elem_bytes = 4;
  }
  if (elem_bytes == 0 || (x->memory && !NativePacked(*x, elem_bytes))) return false;
  const std::uint64_t n_blk = x->ne[0] / p->block_size;
  if (n_blk > static_cast<std::uint64_t>(INT32_MAX)) return false;
  std::uint64_t chunks = n_blk;
  for (std::size_t d = 1; d < 4; ++d) {
    if (x->ne[d] == 0 || chunks > static_cast<std::uint64_t>(INT32_MAX) / x->ne[d]) return false;
    chunks *= x->ne[d];
  }
  if (const auto* signs = Operand(q, 1); signs != nullptr) {
    if (signs->encoding != format::Encoding::kF32 || signs->layout != format::Layout::kDense ||
        signs->ne != std::array<std::uint64_t, 4>{x->ne[0], 1, 1, 1} ||
        (signs->memory && !NativePacked(*signs, sizeof(float)))) {
      return false;
    }
  }
  return true;
}

bool AcceptsVisibleTopK(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::TopKParams>(q);
  const auto* scores = Operand(q, 0);
  const auto* counts = Operand(q, 1);
  constexpr auto max = static_cast<std::uint64_t>(INT32_MAX);
  return Built(q) && p && scores && counts && p->k > 0 && p->k <= 65536 && scores->ne[0] > 0 &&
         scores->ne[0] <= max / 4 && scores->ne[1] > 0 && scores->ne[1] <= max / p->k &&
         scores->ne[2] == 1 && scores->ne[3] == 1 &&
         counts->ne == std::array<std::uint64_t, 4>{scores->ne[1], 1, 1, 1};
}
bool AcceptsSelectedMask(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::SelectedMaskParams>(q);
  const auto* raw = Operand(q, 0);
  const auto* ids = Operand(q, 1);
  if (!Built(q) || !p || !raw || !ids || p->cells == 0 || p->raw_cells == 0) return false;
  const auto width = std::uint64_t{p->raw_cells} + p->cells;
  return raw->ne[0] > 0 && raw->ne[0] <= p->raw_cells && raw->ne[1] > 0 && raw->ne[2] == 1 &&
         raw->ne[3] == 1 && ids->ne[0] > 0 &&
         ids->ne[0] <= static_cast<std::uint64_t>(INT32_MAX) / 4 && ids->ne[1] == raw->ne[1] &&
         ids->ne[2] == 1 && ids->ne[3] == 1 && width <= std::uint64_t{65535} * 4096 &&
         raw->ne[1] <= INT32_MAX / width;
}

// ------------------------------------------------- Qwen3.8's fast forms

std::uint64_t Ne(const ex::CapabilityQuery& q, std::uint8_t operand, std::size_t d) {
  const ex::OperandFormat* o = Operand(q, operand);
  return o == nullptr ? 0 : o->ne.at(d);
}

// ------------------------------------------------- DeepSeek's local forms

bool ShapedOperand(const ex::CapabilityQuery& q, std::uint8_t at,
                   std::array<std::uint64_t, 4> shape) {
  const auto* operand = Operand(q, at);
  return operand != nullptr && operand->ne == shape;
}

bool AcceptsDsv4QHead(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormRopeParams>(q);
  const auto width = Ne(q, 0, 0);
  const auto heads = Ne(q, 0, 1);
  const auto tokens = Ne(q, 0, 2);
  if (!Built(q) || !p || q.operands.size() != 3 ||
      !ShapedOperand(q, 0, {width, heads, tokens, 1}) || !ShapedOperand(q, 1, {tokens, 1, 1, 1}) ||
      !ShapedOperand(q, kOut, {width, heads, tokens, 1}))
    return false;
  const auto& r = p->rope;
  if (r.mode != ir::RopeMode::kNormal || r.inverse || r.table || r.llama3 || r.yarn_unrounded ||
      r.rotated_dims != UINT32_MAX || r.original_context > INT32_MAX ||
      !Dsv4QHeadShape(width, heads, tokens,
                      {.eps = p->eps,
                       .original_context = static_cast<std::int32_t>(r.original_context),
                       .base = r.base,
                       .scale = r.scale,
                       .extension = r.ext_factor,
                       .attention = r.attn_factor,
                       .beta_fast = r.beta_fast,
                       .beta_slow = r.beta_slow,
                       .dims = r.dims,
                       .offset = r.offset}))
    return false;
  for (const auto& o : q.operands) {
    const auto encoding = o.operand == 1 ? Encoding::kI32 : Encoding::kF32;
    if (o.encoding != encoding || o.layout != Layout::kDense || !o.memory) return false;
    const auto& mem = *o.memory;
    if (mem.view_offset % sizeof(float) != 0 ||
        (mem.root_alignment != 0 &&
         (mem.root_alignment < sizeof(float) || mem.root_alignment % sizeof(float) != 0)))
      return false;
    std::uint64_t stride = sizeof(float);
    for (std::size_t d = 0; d < 4; ++d) {
      if (mem.nb[d] != stride || o.ne[d] == 0 || o.ne[d] > INT64_MAX / stride) return false;
      stride *= o.ne[d];
    }
    if (mem.view_offset > static_cast<std::uint64_t>(INT64_MAX) - stride) return false;
  }
  return true;
}

bool AcceptsDsv4OutA(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RopeParams>(q);
  if (!Built(q) || !p || Has(q, 3) || q.operands.size() != 4) return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* pos = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!w || !x || !pos || !out) return false;

  const bool is_float = w->encoding == Encoding::kF32 || w->encoding == Encoding::kF16 ||
                        w->encoding == Encoding::kBF16;
  if (is_float) {
    if (w->layout != Layout::kDense) return false;
  } else {
    if (w->layout != Layout::kGgmlBlocks || w->ne[0] % 32 != 0) return false;
  }

  const auto per = w->ne[0];
  const auto head_dim = x->ne[0];
  const auto heads = x->ne[1];
  const auto tokens = x->ne[2];
  if (per == 0 || head_dim == 0 || heads == 0 || per % head_dim != 0) return false;
  const std::uint64_t heads_per_group = per / head_dim;
  if (heads_per_group == 0 || heads % heads_per_group != 0) return false;
  const std::uint64_t groups = heads / heads_per_group;
  if (w->ne[3] != 1) return false;
  if (w->ne[2] != groups && w->ne[2] != 1) return false;
  if (w->ne[2] == 1 && (groups == 0 || w->ne[1] % groups != 0)) return false;
  const std::uint64_t o_rank = w->ne[2] == groups ? w->ne[1] : w->ne[1] / groups;

  const auto& r = *p;
  if (r.mode != ir::RopeMode::kNormal || !r.inverse || r.table || r.llama3 || r.yarn_unrounded ||
      r.rotated_dims != UINT32_MAX ||
      r.original_context > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
    return false;

  const Dsv4OutAParams outa_params{
      .original_context = static_cast<std::int32_t>(r.original_context),
      .base = r.base,
      .scale = r.scale,
      .extension = r.ext_factor,
      .attention = r.attn_factor,
      .beta_fast = r.beta_fast,
      .beta_slow = r.beta_slow,
      .dims = r.dims,
      .offset = r.offset,
  };
  if (!Dsv4OutAShape(per, o_rank, groups, head_dim, heads, tokens, outa_params)) return false;

  if (!ShapedOperand(q, 1, {head_dim, heads, tokens, 1}) ||
      !ShapedOperand(q, 2, {tokens, 1, 1, 1}) ||
      !ShapedOperand(q, kOut, {o_rank * groups, tokens, 1, 1}))
    return false;

  if (is_float) {
    const std::uint64_t elem_bytes = w->encoding == Encoding::kF32 ? 4 : 2;
    if (!NativePacked(*w, elem_bytes) || !KnownAligned(*w, elem_bytes)) return false;
  } else {
    const auto info = format::Info(w->encoding);
    if (!info.ggml) return false;
    const auto& ggml_info = *info.ggml;
    const std::uint64_t align =
        (w->encoding == Encoding::kQ4_1 || w->encoding == Encoding::kQ5_1) ? 4 : 2;
    if (!KnownAligned(*w, align)) return false;
    if (w->memory) {
      if (w->memory->view_offset != 0) return false;
      if (w->memory->nb[0] != ggml_info.block_bytes) return false;
      const std::uint64_t row_bytes = (per / ggml_info.block_elements) * ggml_info.block_bytes;
      if (w->memory->nb[1] != row_bytes) return false;
      if (w->memory->nb[2] != row_bytes * w->ne[1]) return false;
      if (w->memory->nb[3] != w->memory->nb[2] * w->ne[2]) return false;
    }
  }

  if (!NativePacked(*x, 4) || !KnownAligned(*x, 4)) return false;
  if (!NativePacked(*pos, 4) || !KnownAligned(*pos, 4)) return false;
  if (!NativePacked(*out, 4) || !KnownAligned(*out, 4)) return false;

  return true;
}

bool AcceptsDsv4Compress(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::CompressorParams>(q);
  if (!Built(q) || !p || p->ratio < 1 || p->ratio > 1024) return false;
  const auto channels = Ne(q, 0, 0);
  const auto state = Ne(q, 0, 1);
  const auto tokens = Ne(q, 2, 1);
  const auto count = Ne(q, 4, 0);
  const std::uint64_t halves = p->overlap ? 2 : 1;
  const std::uint64_t per_block = halves * p->ratio;
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  return channels > 0 && channels / halves <= 65535ULL * 64 && channels % 2 == 0 && state > 0 &&
         tokens > 0 && count > 0 && state <= max / channels && tokens <= max / channels &&
         count % per_block == 0 && count / per_block <= 65535 &&
         ShapedOperand(q, 0, {channels, state, 1, 1}) &&
         ShapedOperand(q, 1, {channels, state, 1, 1}) &&
         ShapedOperand(q, 2, {channels, tokens, 1, 1}) &&
         ShapedOperand(q, 3, {channels, tokens, 1, 1}) && ShapedOperand(q, 4, {count, 1, 1, 1}) &&
         ShapedOperand(q, kOut, {channels / halves, 1, count / per_block, 1});
}

bool AcceptsSinkhornHcMix(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcParams>(q);
  const auto tokens = Ne(q, 0, 1);
  constexpr auto max = (static_cast<std::uint64_t>(INT32_MAX) * 256) - 1;
  if (!Built(q) || !p || p->mix != ir::HcMixKind::kSinkhorn || p->streams != 4 ||
      p->iterations < 1 || p->iterations > INT32_MAX || !std::isfinite(p->eps) || p->eps < 0 ||
      (p->mix_offset != 0 && p->mix_offset != 8) || (p->scale_index != 0 && p->scale_index != 2) ||
      tokens == 0 || tokens > max || !ShapedOperand(q, 0, {24, tokens, 1, 1}) ||
      !ShapedOperand(q, 1, {3, 1, 1, 1}) || !ShapedOperand(q, 2, {24, 1, 1, 1}) ||
      !ShapedOperand(q, kOut, {4, 4, tokens, 1}))
    return false;
  // This primitive's native recipe retains the helper's ordered F32
  // affine/softmax and epsilon-first row/column reductions. Other valid
  // shapes and layouts continue through its existing decomposition.
  for (const auto index : {std::uint8_t{0}, std::uint8_t{1}, std::uint8_t{2}, kOut}) {
    const auto* o = Operand(q, index);
    if (!o || o->encoding != Encoding::kF32 || o->layout != Layout::kDense || !o->memory ||
        o->memory->view_offset % sizeof(float) != 0)
      return false;
    std::uint64_t stride = sizeof(float);
    for (std::size_t d = 0; d < 4; ++d) {
      if (o->memory->nb[d] != stride) return false;
      stride *= o->ne[d];  // All products are bounded by the geometry above.
    }
  }
  return true;
}

bool AcceptsGenericSinkhorn(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcParams>(q);
  const auto mixes = Ne(q, 0, 0);
  const auto rows = Ne(q, 0, 1);
  const auto scales = Ne(q, 1, 0);
  if (!Built(q) || !p || p->mix != ir::HcMixKind::kSinkhorn || q.operands.size() != 4 ||
      !SinkhornShape(mixes, rows, scales,
                     {.streams = p->streams,
                      .iterations = p->iterations,
                      .mix_offset = p->mix_offset,
                      .scale_index = p->scale_index,
                      .eps = p->eps}) ||
      !ShapedOperand(q, 0, {mixes, rows, 1, 1}) || !ShapedOperand(q, 1, {scales, 1, 1, 1}) ||
      !ShapedOperand(q, 2, {mixes, 1, 1, 1}) ||
      !ShapedOperand(q, kOut, {p->streams, p->streams, rows, 1}))
    return false;
  for (const auto& o : q.operands) {
    if (o.encoding != Encoding::kF32 || o.layout != Layout::kDense || !o.memory) return false;
    const auto& mem = *o.memory;
    if (mem.view_offset % sizeof(float) != 0 ||
        (mem.root_alignment != 0 &&
         (mem.root_alignment < sizeof(float) || mem.root_alignment % sizeof(float) != 0)))
      return false;
    std::uint64_t stride = sizeof(float);
    for (std::size_t d = 0; d < 4; ++d) {
      if (mem.nb[d] != stride || o.ne[d] == 0 || o.ne[d] > INT64_MAX / stride) return false;
      stride *= o.ne[d];
    }
    if (mem.view_offset > static_cast<std::uint64_t>(INT64_MAX) - stride) return false;
  }
  return true;
}

bool AcceptsWeightedHcPre(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcParams>(q);
  const auto width = Ne(q, 0, 0);
  const auto tokens = Ne(q, 0, 2);
  const std::uint64_t streams = p ? p->streams : 0;
  constexpr auto max = (static_cast<std::uint64_t>(INT32_MAX) * 256) - 1;
  if (!Built(q) || !p || p->fold != ir::HcFold::kWeights || streams == 0 || p->scale != 1.0F ||
      width == 0 || tokens == 0 || width > max / tokens ||
      !ShapedOperand(q, 0, {width, streams, tokens, 1}) ||
      !ShapedOperand(q, 1, {streams, tokens, 1, 1}) ||
      !ShapedOperand(q, kOut, {width, tokens, 1, 1}))
    return false;
  for (const auto index : {std::uint8_t{0}, std::uint8_t{1}, kOut}) {
    const auto* o = Operand(q, index);
    if (!o || o->encoding != Encoding::kF32 || o->layout != Layout::kDense || !o->memory ||
        !KnownAligned(*o, sizeof(float)))
      return false;
    std::uint64_t stride = sizeof(float);
    for (std::size_t d = 0; d < 4; ++d) {
      if (o->memory->nb[d] != stride || __builtin_mul_overflow(stride, o->ne[d], &stride) ||
          stride > static_cast<std::uint64_t>(INT64_MAX))
        return false;
    }
    if (o->memory->view_offset > static_cast<std::uint64_t>(INT64_MAX) - stride) return false;
  }
  return true;
}

bool AcceptsDsv4HcPre(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::SinkhornPreParams>(q);
  const auto width = Ne(q, 0, 0);
  const auto tokens = Ne(q, 0, 2);
  const auto l = p ? HcFullShape(width, p->streams, tokens) : std::nullopt;
  const auto* weights = Operand(q, 1);
  const std::uint64_t weight_bytes = weights && weights->encoding == Encoding::kF32 ? 4 : 2;
  return Built(q) && p && l && weights &&
         width * l->streams <= (INT64_MAX / weight_bytes) / l->mixes && p->iterations >= 1 &&
         std::isfinite(p->eps) && p->eps >= 0 && std::isfinite(p->hc_eps) && p->hc_eps >= 0 &&
         ShapedOperand(q, 0, {width, l->streams, tokens, 1}) &&
         ShapedOperand(q, 1, {width * l->streams, l->mixes, 1, 1}) &&
         ShapedOperand(q, 2, {3, 1, 1, 1}) && ShapedOperand(q, 3, {l->mixes, 1, 1, 1}) &&
         ShapedOperand(q, 4, {width, 1, 1, 1}) && ShapedOperand(q, kOut, {width, tokens, 1, 1}) &&
         ShapedOperand(q, kOut + 1, {l->streams, tokens, 1, 1}) &&
         ShapedOperand(q, kOut + 2, {l->streams, l->streams, tokens, 1});
}

// The existing standalone kernel computes each destination with ordered FMAs.
// Addresses, alignment, current views and disjoint output are checked at bind.
bool AcceptsHcPost(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcParams>(q);
  const auto width = Ne(q, 0, 0);
  const auto tokens = Ne(q, 0, 1);
  const std::uint64_t streams = p ? p->streams : 0;
  constexpr std::uint64_t max_elements =
      (static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) * 256) - 1;
  if (!Built(q) || !p || streams == 0 || width == 0 || tokens == 0 ||
      width > (max_elements / streams) / tokens || q.operands.size() != 5 ||
      !ShapedOperand(q, 0, {width, tokens, 1, 1}) ||
      !ShapedOperand(q, 1, {width, streams, tokens, 1}) ||
      !ShapedOperand(q, 2, {streams, tokens, 1, 1}) ||
      !ShapedOperand(q, 3, {streams, streams, tokens, 1}) ||
      !ShapedOperand(q, kOut, {width, streams, tokens, 1}))
    return false;
  for (const auto& operand : q.operands) {
    if (operand.encoding != Encoding::kF32 || operand.layout != Layout::kDense || !operand.memory)
      return false;
    const auto& mem = *operand.memory;
    if (mem.nb[0] != sizeof(float) || !KnownAligned(operand, sizeof(float))) return false;
    if (operand.operand == kOut && !NativePacked(operand, sizeof(float))) return false;
    std::uint64_t span = sizeof(float);
    for (std::size_t d = 0; d < 4; ++d) {
      const auto stride = mem.nb[d];
      if (stride % sizeof(float) != 0 ||
          stride > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        return false;
      if (operand.ne[d] > 1) {
        std::uint64_t extent = 0;
        if (__builtin_mul_overflow(operand.ne[d] - 1, stride, &extent) ||
            __builtin_add_overflow(span, extent, &span) ||
            span > static_cast<std::uint64_t>(INT64_MAX))
          return false;
      }
    }
    if (mem.view_offset > static_cast<std::uint64_t>(INT64_MAX) - span) return false;
  }
  return true;
}

bool AcceptsDsv4HcPost(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcNormPostParams>(q);
  const auto width = Ne(q, 0, 0);
  const auto tokens = Ne(q, 0, 1);
  const std::uint64_t streams = p ? p->streams : 0;
  constexpr std::uint64_t max_post_elements =
      (static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) * 256) - 1;
  constexpr std::uint64_t max_f32_elements =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / sizeof(float);
  std::uint64_t flat = 0;
  std::uint64_t comb_row = 0;
  if (!Built(q) || !p || streams == 0 || width == 0 || tokens == 0 || !std::isfinite(p->eps) ||
      p->eps <= 0.0F || __builtin_mul_overflow(width, streams, &flat) ||
      flat > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
      flat > max_post_elements / tokens || flat > max_f32_elements / tokens ||
      __builtin_mul_overflow(streams, streams, &comb_row) || comb_row > max_f32_elements / tokens)
    return false;
  if (!ShapedOperand(q, 0, {width, tokens, 1, 1}) ||
      !ShapedOperand(q, 1, {width, streams, tokens, 1}) ||
      !ShapedOperand(q, 2, {streams, tokens, 1, 1}) ||
      !ShapedOperand(q, 3, {streams, streams, tokens, 1}) ||
      !ShapedOperand(q, kOut, {width, streams, tokens, 1}) ||
      !ShapedOperand(q, kOut + 1, {flat, tokens, 1, 1}))
    return false;
  return std::ranges::all_of(q.operands, [](const auto& operand) {
    if (operand.encoding != Encoding::kF32 || operand.layout != Layout::kDense ||
        !KnownAligned(operand, sizeof(float)) || !NativePacked(operand, sizeof(float)))
      return false;
    if (operand.memory) {
      const std::uint64_t bytes =
          operand.ne[0] * operand.ne[1] * operand.ne[2] * operand.ne[3] * sizeof(float);
      if (operand.memory->view_offset > static_cast<std::uint64_t>(INT64_MAX) - bytes) return false;
    }
    return true;
  });
}

bool StridedF32ExtentFits(const ex::OperandFormat& operand) {
  if (!KnownAligned(operand, sizeof(float))) return false;
  if (!operand.memory) return true;
  const auto& mem = *operand.memory;
  if (mem.nb[0] != sizeof(float)) return false;
  std::uint64_t span = sizeof(float);
  for (std::size_t d = 0; d < 4; ++d) {
    const auto stride = mem.nb[d];
    if (stride % sizeof(float) != 0 ||
        stride > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      return false;
    if (operand.ne[d] > 1) {
      std::uint64_t extent = 0;
      if (__builtin_mul_overflow(operand.ne[d] - 1, stride, &extent) ||
          __builtin_add_overflow(span, extent, &span) ||
          span > static_cast<std::uint64_t>(INT64_MAX))
        return false;
    }
  }
  return mem.view_offset <= static_cast<std::uint64_t>(INT64_MAX) - span;
}

template <bool kHasPost>
bool AcceptsSinkhornCorridor(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::SinkhornPreParams>(q);
  const std::uint64_t x_op = kHasPost ? 1ULL : 0ULL;
  const std::uint64_t fn_op = kHasPost ? 4ULL : 1ULL;
  const auto width = Ne(q, x_op, 0);
  const auto tokens = Ne(q, x_op, 2);
  if (!Built(q) || !p || p->streams != kSinkhornCorridorStreams || p->iterations < 1 ||
      p->iterations > static_cast<std::uint32_t>(INT32_MAX) || !std::isfinite(p->eps) ||
      p->eps <= 0.0F || !std::isfinite(p->hc_eps) || p->hc_eps < 0.0F ||
      width > static_cast<std::uint64_t>(INT32_MAX) / kSinkhornCorridorStreams ||
      tokens > static_cast<std::uint64_t>(INT32_MAX) || (q.row_invariant && tokens > 16)) {
    return false;
  }
  const std::uint64_t normed_op = kHasPost ? (kOut + 1ULL) : kOut;
  const std::uint64_t dual_op = kHasPost ? (kOut + 4ULL) : (kOut + 3ULL);
  const auto* normed_desc = Operand(q, normed_op);
  const auto* dual_desc = p->dual_normed ? Operand(q, dual_op) : nullptr;
  const bool f16_normed =
      !p->dual_normed && normed_desc != nullptr && normed_desc->encoding == Encoding::kF16;
  const auto* h_out_desc = kHasPost ? Operand(q, kOut) : nullptr;
  const bool bf16_h_out =
      kHasPost && h_out_desc != nullptr && h_out_desc->encoding == Encoding::kBF16;
  const auto layout = SinkhornCorridorShape(width, p->streams, tokens, kHasPost, f16_normed,
                                            p->dual_normed, bf16_h_out);
  const auto* weights = Operand(q, fn_op);
  if (!layout || !weights || p->reserved[0] || p->reserved[1] || p->reserved[2]) return false;
  if (p->dual_normed && (!normed_desc || normed_desc->encoding != Encoding::kF32 || !dual_desc ||
                         dual_desc->encoding != Encoding::kF16)) {
    return false;
  }
  const std::uint64_t fn_bytes = weights->encoding == Encoding::kF32 ? 4ULL : 2ULL;
  if (weights->encoding != Encoding::kF32 && weights->encoding != Encoding::kF16 &&
      weights->encoding != Encoding::kBF16) {
    return false;
  }
  if (width * layout->streams > (static_cast<std::uint64_t>(INT64_MAX) / fn_bytes) / layout->mixes)
    return false;

  if constexpr (kHasPost) {
    const bool has_y_add = Has(q, 8);
    const std::uint64_t expected_ops =
        12ULL + (p->dual_normed ? 1ULL : 0ULL) + (has_y_add ? 1ULL : 0ULL);
    if (q.operands.size() != expected_ops || !ShapedOperand(q, 0, {width, tokens, 1, 1}) ||
        !ShapedOperand(q, 1, {width, layout->streams, tokens, 1}) ||
        !ShapedOperand(q, 2, {layout->streams, tokens, 1, 1}) ||
        !ShapedOperand(q, 3, {layout->streams, layout->streams, tokens, 1}) ||
        !ShapedOperand(q, 4, {width * layout->streams, layout->mixes, 1, 1}) ||
        !ShapedOperand(q, 5, {3, 1, 1, 1}) || !ShapedOperand(q, 6, {layout->mixes, 1, 1, 1}) ||
        !ShapedOperand(q, 7, {width, 1, 1, 1}) ||
        (has_y_add && !ShapedOperand(q, 8, {width, tokens, 1, 1})) ||
        !ShapedOperand(q, kOut, {width, layout->streams, tokens, 1}) ||
        !ShapedOperand(q, kOut + 1, {width, tokens, 1, 1}) ||
        !ShapedOperand(q, kOut + 2, {layout->streams, tokens, 1, 1}) ||
        !ShapedOperand(q, kOut + 3, {layout->streams, layout->streams, tokens, 1}) ||
        (p->dual_normed && !ShapedOperand(q, dual_op, {width, tokens, 1, 1}))) {
      return false;
    }
  } else {
    const bool shifted = Has(q, 5);
    // The shifted kernel loses to the vector path through 32 rows.
    // Its next wave at 289 rows breaks the continuous winning range
    // (docs/experiments/w7d2-kernels.md).
    if (shifted && !ir::ShiftedHcCorridorRows(tokens)) return false;
    if (shifted &&
        (p->dual_normed || f16_normed || weights->encoding != Encoding::kF32 ||
         !ShapedOperand(q, 5, {layout->streams, tokens, 1, 1}) ||
         !ShapedOperand(q, kOut + 3, {layout->streams, tokens, 1, 1}) ||
         !SinkhornCorridorShape(width, p->streams, tokens, false, false, false, false, 0, true)))
      return false;
    if (q.operands.size() != (shifted          ? 10ULL
                              : p->dual_normed ? 9ULL
                                               : 8ULL) ||
        !ShapedOperand(q, 0, {width, layout->streams, tokens, 1}) ||
        !ShapedOperand(q, 1, {width * layout->streams, layout->mixes, 1, 1}) ||
        !ShapedOperand(q, 2, {3, 1, 1, 1}) || !ShapedOperand(q, 3, {layout->mixes, 1, 1, 1}) ||
        !ShapedOperand(q, 4, {width, 1, 1, 1}) || !ShapedOperand(q, kOut, {width, tokens, 1, 1}) ||
        !ShapedOperand(q, kOut + 1, {layout->streams, tokens, 1, 1}) ||
        !ShapedOperand(q, kOut + 2, {layout->streams, layout->streams, tokens, 1}) ||
        (p->dual_normed && !ShapedOperand(q, dual_op, {width, tokens, 1, 1}))) {
      return false;
    }
  }

  const bool has_y_add = kHasPost && Has(q, 8);
  return std::ranges::all_of(q.operands, [&](const ex::OperandFormat& operand) {
    if (operand.layout != Layout::kDense) return false;
    if (kHasPost && (operand.operand == 2 || operand.operand == 3)) {
      return operand.encoding == Encoding::kF32 && StridedF32ExtentFits(operand);
    }
    const bool allow_f16_io =
        (kHasPost && (operand.operand == 0 || (has_y_add && operand.operand == 8))) ||
        (!p->dual_normed && operand.operand == normed_op) ||
        (p->dual_normed && operand.operand == dual_op);
    const bool allow_bf16_io = kHasPost && (operand.operand == 1 || operand.operand == kOut);
    if (allow_f16_io && operand.encoding != Encoding::kF32 && operand.encoding != Encoding::kF16) {
      return false;
    }
    if (allow_bf16_io && operand.encoding != Encoding::kF32 &&
        operand.encoding != Encoding::kBF16) {
      return false;
    }
    if (!allow_f16_io && !allow_bf16_io && operand.operand != fn_op &&
        operand.encoding != Encoding::kF32) {
      return false;
    }
    std::uint64_t elem_bytes = sizeof(float);
    if (operand.operand == fn_op) {
      elem_bytes = fn_bytes;
    } else if (operand.encoding == Encoding::kF16 || operand.encoding == Encoding::kBF16) {
      elem_bytes = sizeof(std::uint16_t);
    }
    return KnownAligned(operand, elem_bytes) && NativePacked(operand, elem_bytes);
  });
}
bool NativeRows(const ex::CapabilityQuery& q) {
  const auto* table = Operand(q, 0);
  const auto* ids = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  return table && ids && table->ne[0] && table->ne[1] && ids->ne[0] && table->ne[2] == 1 &&
         table->ne[3] == 1 && ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
         table->ne[1] <= INT32_MAX && ids->ne[0] <= 65535ULL * 1024 && NativePacked(*ids, 4) &&
         KnownAligned(*ids, 4) &&
         (!out ||
          (out->encoding == Encoding::kF32 && out->layout == Layout::kDense &&
           out->ne == std::array{table->ne[0], ids->ne[0], std::uint64_t{1}, std::uint64_t{1}} &&
           NativePacked(*out, 4) && KnownAligned(*out, 4)));
}
template <Mxfp8VecSchedule schedule = Mxfp8VecSchedule::kDefault>
bool AcceptsMxfp8Vec(const ex::CapabilityQuery& q) {
  constexpr auto max_columns =
      schedule == Mxfp8VecSchedule::kDefault ? kMxfp8VecWaveColumns : kMxfp8VecColumns;
  if (!Built(q) || q.rows < 1 || std::cmp_greater(q.rows, max_columns) || q.k == 0 || q.k % 32 ||
      q.k > INT32_MAX || q.n == 0 ||
      std::cmp_greater(q.n, INT32_MAX - Mxfp8VecGridPadding(schedule, q.rows, q.n)))
    return false;
  const auto p = ParamsOf<ir::ProductParams>(q);
  if (p && p->hint != ir::ProductHint::kNone) return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!w || !x) return false;
  if (w->layout == Layout::kScaleAtoms && q.k % 128 != 0) return false;
  // Queries without logical extents carry no physical geometry yet.
  if (w->ne[0] == 0 || x->ne[0] == 0) return true;
  if (w->ne != std::array{q.k, q.n, std::uint64_t{1}, std::uint64_t{1}} ||
      x->ne != std::array{q.k, q.rows, std::uint64_t{1}, std::uint64_t{1}} ||
      (w->memory && (w->memory->is_view || w->memory->view_offset != 0)) || !KnownAligned(*x, 16))
    return false;
  if (x->memory &&
      (x->memory->nb[0] != 4 || x->memory->nb[1] % 16 || x->memory->nb[1] / 4 > INT32_MAX))
    return false;
  return !out || (out->ne == std::array{q.n, q.rows, std::uint64_t{1}, std::uint64_t{1}} &&
                  NativePacked(*out, 4) && KnownAligned(*out, 4));
}
// Native product/row kernels rank above the generic decoder at the same rung.
constexpr std::uint16_t kNativeProductPriority = 8;

// The schedule is a performance preference, not a storage restriction. Every
// narrow variant admits every K/N its own signed grid rounding supports.
// A four-warp one-row block exposes parallelism for grids smaller than one CTA
// per SM. Medium grids
// trade that parallelism for reuse; the measured column classes retain their
// different register occupancy. No model dimension or input-width whitelist.
template <Mxfp8VecSchedule schedule>
std::uint16_t Mxfp8SchedulePriority(const ex::CapabilityQuery& q) {
  if ((q.features & (ex::kHwFp8 | ex::kBlockScaledMma)) != (ex::kHwFp8 | ex::kBlockScaledMma) ||
      q.multiprocessors == 0 || q.rows <= 1)
    return 0;
  const auto sms = static_cast<std::uint64_t>(q.multiprocessors);
  if (q.n <= sms * 4)
    return schedule == Mxfp8VecSchedule::kRows1Warps4 ? kNativeProductPriority + 5 : 0;
  if (q.n <= sms * 16) {
    if (q.rows == 3 || q.rows == 4)
      return schedule == Mxfp8VecSchedule::kRows2Warps4 ? kNativeProductPriority + 5 : 0;
    if (q.rows == 5 || q.rows == 7)
      return schedule == Mxfp8VecSchedule::kRows4Warps4 ? kNativeProductPriority + 5 : 0;
  }
  return 0;
}
// CheckMxfp8Gemm's extent domain: k a multiple of 128 up to 2^20, padded rows
// and padded rows * k within the kernels' 32-bit grids.
bool Mxfp8GemmExtentsOk(std::uint64_t k, std::uint64_t rows) {
  constexpr std::uint64_t kInt32 = 0x7fffffffU;
  if (k == 0 || k % 128 != 0 || k > (1U << 20U) || rows == 0) return false;
  const std::uint64_t padded = mxfp8::PaddedRows(rows);
  return padded <= kInt32 && padded * (k / 32) <= kInt32;
}
// llmp.mxfp8.gemm.cutlass: past 4 columns (non-row-invariant), built for sm_121a.
// At rows <= 16, require enough 128x128 tiles to saturate the device's SMs so
// narrow projections stay on Mxfp8MulMatVec / Mxfp8Siblings.
bool AcceptsMxfp8Gemm(const ex::CapabilityQuery& q) {
  if (!BuiltCutlass(q) ||
      (q.features & (ex::kFp8Mma | ex::kBlockScaledMma)) != (ex::kFp8Mma | ex::kBlockScaledMma) ||
      q.rows <= 4 || !Mxfp8GemmExtentsOk(q.k, q.rows) || !Mxfp8GemmExtentsOk(q.k, q.n)) {
    return false;
  }
  if (q.rows <= 16 && q.multiprocessors > 0) {
    const std::uint64_t cta_tiles = (mxfp8::PaddedRows(q.rows) / 128U) * ((q.n + 127U) / 128U);
    if (cta_tiles < static_cast<std::uint64_t>(q.multiprocessors)) return false;
  }
  const auto* out = Operand(q, kOut);
  const std::uint64_t elem_bytes =
      (out != nullptr && out->encoding == Encoding::kBF16) ? sizeof(std::uint16_t) : sizeof(float);
  return (q.n * elem_bytes) % 16 == 0;
}
// llmp.mxfp8.gemm_add.cutlass: MXFP8 GEMM with fused F32 residual epilogue.
bool AcceptsMxfp8GemmAdd(const ex::CapabilityQuery& q) {
  if (!AcceptsMxfp8Gemm(q) || q.n == 0 || q.n % 4 != 0) return false;
  const auto* c = Operand(q, 2);
  return c != nullptr && c->encoding == Encoding::kF32 && c->layout == Layout::kDense &&
         c->ne == std::array{q.n, q.rows, std::uint64_t{1}, std::uint64_t{1}} &&
         KnownAligned(*c, 16) && NativePacked(*c, sizeof(float));
}
// llmp.nvfp4.gemm.cutlass: only where the stage's policy names the
// checkpoint's declared W4A4 (planner/policy.h ProductPolicy::
// declared_fp4_inputs: its `input_scale` tensors, D-130's carve-out; never
// a default) and the weight's own declaration (its format's fp4_inputs),
// built for sm_121a, from Nvfp4GemmMinRows (kernels/common/nvfp4_gemm_band.h: the
// measured rows by the weight's outputs below which the decode family is as fast), a whole matrix
// with its tensor scale, K of whole 64-value atom columns, N of whole 16-byte rows.
bool AcceptsNvfp4Gemm(const ex::CapabilityQuery& q) {
  if (!BuiltCutlass(q) ||
      (q.features & (ex::kFp4Mma | ex::kBlockScaledMma)) != (ex::kFp4Mma | ex::kBlockScaledMma) ||
      !q.policy.options || !std::ranges::contains(*q.policy.options, ex::kDeclaredFp4Inputs))
    return false;
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  if (w == nullptr || x == nullptr || q.rows < Nvfp4GemmMinRows(w->ne[1], w->layout, w->ne[0]))
    return false;
  if (q.params.size() >= sizeof(ir::ProductParams)) {
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    if (p.hint != ir::ProductHint::kNone || p.accumulate != ir::Accumulate::kDefault ||
        p.arithmetic != ir::ProductArithmetic::kImplementation)
      return false;
  }
  // CheckNvfp4Gemm's extents too, so a refusal falls back at planning
  // rather than failing at lowering: K to 2^20, padded rows and rows times
  // K within the kernels' 32-bit problem.
  constexpr std::uint64_t kInt32 = 0x7fffffffU;
  const auto extent_ok = [&](std::uint64_t rows) {
    const std::uint64_t padded = nvfp4::PaddedRows(rows);
    return padded <= kInt32 && padded * w->ne[0] <= kInt32 * 16U;
  };
  if (nvfp4::PaddedRows(w->ne[1]) / nvfp4::kAtomRows > 65535U) return false;
  // CheckNvfp4Gemm's operands too: packed, 16-byte aligned F32 rows, and a
  // whole weight (no view or row-paged slot of one).
  if (!KnownAligned(*x, 16) || !NativePacked(*x, sizeof(float)) ||
      (w->memory && (w->memory->is_view || w->memory->view_offset != 0)))
    return false;
  return w->params.tensor_scale && w->params.fp4_inputs && w->stacked == 1 && w->ne[2] == 1 &&
         w->ne[3] == 1 && w->ne[0] % 64 == 0 && w->ne[0] <= (1U << 20U) && w->ne[1] % 4 == 0 &&
         extent_ok(w->ne[1]) && extent_ok(x->ne[1]) && x->ne[0] == w->ne[0] && x->ne[2] == 1 &&
         x->ne[3] == 1;
}
bool AcceptsMxfp8Quantize(const ex::CapabilityQuery& q) {
  return Built(q) &&
         (q.features & (ex::kHwFp8 | ex::kBlockScaledMma)) == (ex::kHwFp8 | ex::kBlockScaledMma) &&
         Ne(q, 0, 0) % 128 == 0 && Ne(q, 0, 2) <= 1 && Ne(q, 0, 3) <= 1;
}
// llmp.nvfp4.get_rows: CheckNvfp4Rows' rows of 16 to 2^20 values and its grid of ids.
bool AcceptsNvfp4Rows(const ex::CapabilityQuery& q) {
  const auto* table = Operand(q, 0);
  const auto* ids = Operand(q, 1);
  // This kernel reads one global scale, unlike the general decoder's
  // optional per-stack scales and batched tables.
  return Built(q) && NativeRows(q) && table && ids && table->params.tensor_scale &&
         table->stacked == 1 &&
         (!table->memory || (!table->memory->is_view && table->memory->view_offset == 0)) &&
         Ne(q, 0, 0) % 16 == 0 && Ne(q, 0, 0) >= 16 && Ne(q, 0, 0) <= (std::uint64_t{1} << 20U) &&
         Ne(q, 0, 1) <= static_cast<std::uint64_t>(INT32_MAX) &&
         Ne(q, 1, 0) <= std::uint64_t{65535} * 1024;
}
// llmp.qrows.get_rows: a table of 32-value blocks whose rows are not GGML's
// whole 256-value steps (its get_rows takes those), at most 1,024 values.
bool AcceptsQRows(const ex::CapabilityQuery& q) {
  const ex::OperandFormat* t = Operand(q, 0);
  if (!Built(q) || t == nullptr) return false;
  const bool type = t->encoding == Encoding::kQ4_0 || t->encoding == Encoding::kQ4_1 ||
                    t->encoding == Encoding::kQ5_0 || t->encoding == Encoding::kQ5_1 ||
                    t->encoding == Encoding::kQ8_0 || t->encoding == Encoding::kIQ4_NL;
  if (!type || !NativeRows(q) || t->ne[0] % 32 || t->ne[0] % 256 == 0 || t->ne[0] > 1024)
    return false;
  const auto& ggml_info = format::Info(t->encoding).ggml;
  if (!ggml_info) return false;
  const auto& native = *ggml_info;
  if (!KnownAligned(*t, t->encoding == Encoding::kQ4_1 || t->encoding == Encoding::kQ5_1 ? 4 : 2))
    return false;
  if (!t->memory) return true;
  const auto& mem = *t->memory;
  const auto stride = (t->ne[0] / native.block_elements) * native.block_bytes;
  return mem.nb == std::array{std::uint64_t{native.block_bytes}, stride, stride * t->ne[1],
                              stride * t->ne[1]};
}
bool AcceptsNvfp4Experts(const ex::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  // GGML's NVFP4 tensor contains only Data. Optional per-stack global
  // scales are separate physical parts consumed by the generic decoder.
  if (!Built(q) || !w || w->params.tensor_scale || !x || !ids ||
      (out && (out->encoding != Encoding::kF32 || out->layout != Layout::kDense)))
    return false;
  if (!w->ne[0] || !x->ne[0] || !ids->ne[0]) return true;
  const auto indexed = [](const ex::OperandFormat& operand, std::uint64_t unit, std::uint64_t block,
                          std::uint64_t alignment, std::uint64_t tail) {
    std::uint64_t span = unit;
    for (const auto dim : operand.ne)
      if (dim == 0 || dim > INT32_MAX) return false;
    if (!KnownAligned(operand, alignment)) return false;
    if (!operand.memory) return true;
    if (operand.memory->nb[0] != unit || operand.ne[0] % block ||
        operand.memory->nb[1] < (operand.ne[0] / block) * unit)
      return false;
    for (std::size_t d = 0; d < 4; ++d) {
      const auto stride = operand.memory->nb[d];
      std::uint64_t step = 0;
      if (stride % unit || stride / unit > INT32_MAX ||
          __builtin_mul_overflow(d == 0 ? (operand.ne[d] / block) - 1 : operand.ne[d] - 1, stride,
                                 &step) ||
          __builtin_add_overflow(span, step, &span))
        return false;
    }
    return span / unit <= static_cast<std::uint64_t>(INT32_MAX) + (block > 1 ? 1U : 0U) - tail;
  };
  const auto& nvfp4_info = format::Info(Encoding::kNvfp4).ggml;
  if (!nvfp4_info) return false;
  const auto& native = *nvfp4_info;
  const auto tail = ((512 - (w->ne[0] % 512)) % 512) / native.block_elements;
  if (!indexed(*w, native.block_bytes, native.block_elements, 16, tail) ||
      !indexed(*x, 4, 1, 4, 0) || !indexed(*ids, 4, 1, 4, 0) || (out && !indexed(*out, 4, 1, 4, 0)))
    return false;
  if ((x->memory && (x->memory->nb[1] == 0 || x->memory->nb[2] % x->memory->nb[1])) ||
      (out && out->memory && (out->memory->nb[1] == 0 || out->memory->nb[2] % out->memory->nb[1])))
    return false;
  return w->ne[3] == 1 && x->ne[3] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
         w->ne[0] == x->ne[0] && (x->ne[1] == 1 || x->ne[1] == ids->ne[0]) &&
         x->ne[2] == ids->ne[1] && ids->ne[0] <= w->ne[2] &&
         (!out || out->ne == std::array{w->ne[1], ids->ne[0], ids->ne[1], std::uint64_t{1}});
}
// Both implementations share the same complete logical/storage contract.
// Only the vector schedule's register and thread geometry differs.
template <bool Vector>
bool AcceptsHcPrepSchedule(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcNormPostParams>(q);
  const auto width = Ne(q, 0, 0);
  const auto hc = Ne(q, 0, 1);
  const auto rows = Ne(q, 0, 2);
  const bool inject = Has(q, 2);
  const bool combine = Has(q, 3);
  if (!Built(q) || !p || p->streams != hc || combine != Has(q, 4) || !std::isfinite(p->eps) ||
      p->eps < 0.0F || !HcPrepExtents(width, hc, rows, combine, inject) ||
      HcPrepVectorExtents(width, hc, rows) != Vector ||
      !ShapedOperand(q, 0, {width, hc, rows, 1}) || !ShapedOperand(q, 1, {width * hc, 1, 1, 1}) ||
      !ShapedOperand(q, kOut, {width * hc, rows, 1, 1}))
    return false;
  const auto packed = [&](std::uint8_t index, Encoding encoding, std::uint64_t element,
                          std::uint64_t alignment) {
    const auto* o = Operand(q, index);
    return o && o->encoding == encoding && o->layout == Layout::kDense &&
           NativePacked(*o, element) && KnownAligned(*o, alignment);
  };
  const auto alignment = Vector ? 16U : 4U;
  if (!packed(0, Encoding::kF32, 4, alignment) || !packed(1, Encoding::kF32, 4, alignment) ||
      (Has(q, kOut) && !packed(kOut, Encoding::kBF16, 2, 2) && !packed(kOut, Encoding::kF16, 2, 2)))
    return false;
  if (inject) {
    if (!ShapedOperand(q, 2, {width * hc, hc, 1, 1})) return false;
    const auto* o = Operand(q, 2);
    if (!o) return false;
    const std::uint64_t wide = width * hc;
    const bool bf16_ok = (o->encoding == Encoding::kBF16 || o->encoding == Encoding::kF16) &&
                         o->layout == Layout::kDense && NativePacked(*o, 2) &&
                         KnownAligned(*o, Vector ? 16 : 2);
    const bool affine_ok =
        o->encoding == Encoding::kAffine && o->layout == Layout::kSplit &&
        !o->params.tensor_scale && !o->params.fractional_offset && !o->params.signed_codes &&
        (o->params.bits == 4 || o->params.bits == 8) &&
        (o->params.group == 32 || o->params.group == 64 || o->params.group == 128) &&
        (o->params.scale == format::AffineScale::kBF16 ||
         o->params.scale == format::AffineScale::kF16 ||
         o->params.scale == format::AffineScale::kF32) &&
        wide % o->params.group == 0 && (!o->memory || !o->memory->is_view);
    const bool mxfp8_ok = o->encoding == Encoding::kMxfp8 &&
                          (o->layout == Layout::kSplit || o->layout == Layout::kScaleAtoms) &&
                          wide % (o->layout == Layout::kScaleAtoms ? 128U : 32U) == 0 &&
                          (!o->memory || !o->memory->is_view);
    const bool q8_ok = o->encoding == Encoding::kQ8_0 && o->layout == Layout::kGgmlBlocks &&
                       wide % 32U == 0 && (!o->memory || !o->memory->is_view);
    if (!bf16_ok && !affine_ok && !mxfp8_ok && !q8_ok) return false;
  }
  if (combine &&
      (!ShapedOperand(q, 3, {width, rows, 1, 1}) || !ShapedOperand(q, 4, {hc, rows, 1, 1}) ||
       !packed(3, Encoding::kF32, 4, alignment) || !packed(4, Encoding::kF32, 4, 4)))
    return false;
  const auto next = static_cast<std::uint8_t>(kOut + 1);
  if (inject && (!ShapedOperand(q, next, {hc, rows, 1, 1}) ||
                 (Has(q, next) && !packed(next, Encoding::kF32, 4, 4))))
    return false;
  const auto combined = static_cast<std::uint8_t>(next + (inject ? 1 : 0));
  return !combine || (ShapedOperand(q, combined, {width, hc, rows, 1}) &&
                      (!Has(q, combined) || packed(combined, Encoding::kF32, 4, 4)));
}
bool AcceptsHcLo(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ScaledUnaryParams>(q);
  if (!Built(q) || !p || p->fn != ir::UnaryFn::kSilu) return false;
  const auto* x = Operand(q, 0);
  return std::isfinite(p->scale) && x && x->ne[0] > 0 && x->ne[1] > 0 &&
         x->ne[0] <= INT32_MAX / x->ne[1] && x->ne[2] == 1 && x->ne[3] == 1;
}
bool AcceptsHcFold(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcFoldParams>(q);
  if (!Built(q) || Has(q, 2) || !p || p->streams < 2 || p->streams > INT32_MAX ||
      Ne(q, 0, 0) > INT64_MAX || Ne(q, 0, 1) > INT32_MAX || Ne(q, 0, 0) % p->streams != 0)
    return false;
  if (!ShapedOperand(q, 0, {Ne(q, 0, 0), Ne(q, 0, 1), 1, 1}) ||
      !ShapedOperand(q, 1, {Ne(q, 0, 0), Ne(q, 0, 1), 1, 1}))
    return false;
  const auto* n0 = Operand(q, 0);
  const auto* g0 = Operand(q, 1);
  if (!n0 || !g0 || n0->encoding != g0->encoding ||
      (n0->encoding != Encoding::kBF16 && n0->encoding != Encoding::kF16))
    return false;
  const std::uint64_t width = Ne(q, 0, 0) / p->streams;
  const std::uint64_t rows = Ne(q, 0, 1);
  if (!HcFoldExtents(static_cast<std::int64_t>(width), p->streams, static_cast<std::int64_t>(rows),
                     p->prepared))
    return false;
  // Prepared MXFP8 and rounded BF16 rows are only used past 4 columns;
  // prepared MXFP8 additionally requires whole 128-value rows (HcMixLayout).
  if ((p->prepared || p->rounded) && rows <= 4) return false;
  if (p->prepared && width % 128 != 0) return false;
  return true;
}
bool AcceptsGemmBf16HcFold(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcFoldParams>(q);
  if (!Built(q) || !p || p->streams != 4 || p->prepared) {
    return false;
  }
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* xn = Operand(q, 2);
  const auto* y = Operand(q, ex::kOutputOperand);
  if (!w || (w->encoding != Encoding::kBF16 && w->encoding != Encoding::kF16)) {
    return false;
  }
  const Encoding enc = w->encoding;
  const auto need_mma = enc == Encoding::kF16 ? ex::kF16Mma : ex::kBf16Mma;
  if ((q.features & need_mma) == 0U) {
    return false;
  }
  if (w->layout != Layout::kDense || !NativePacked(*w, 2) || !KnownAligned(*w, 16) ||
      (w->ne[0] != 0 && ((w->ne[0] % 32) != 0 || w->ne[2] != 1 || w->ne[3] != 1)) ||
      (w->ne[1] != 0 && (w->ne[1] % 128) != 0)) {
    return false;
  }
  if (!x || x->ne[0] == 0 || w->ne[0] == 0) return true;
  const std::uint64_t rows = x->ne[1];
  if (q.row_invariant && rows > static_cast<std::uint64_t>(kGemvBf16Columns)) return false;
  if (x->encoding != enc || x->layout != Layout::kDense || !NativePacked(*x, 2) ||
      !KnownAligned(*x, 16) || x->ne[0] != w->ne[0] || rows == 0 || x->ne[2] != 1 ||
      x->ne[3] != 1) {
    return false;
  }
  if (!xn || xn->ne[0] == 0 || xn->encoding != enc || xn->layout != Layout::kDense ||
      !NativePacked(*xn, 2) || !KnownAligned(*xn, 16) || xn->ne[0] != w->ne[1] ||
      xn->ne[1] != rows || xn->ne[2] != 1 || xn->ne[3] != 1) {
    return false;
  }
  if (y && y->ne[0] != 0) {
    const Encoding want_enc = p->rounded ? enc : Encoding::kF32;
    if (y->encoding != want_enc || y->layout != Layout::kDense ||
        !NativePacked(*y, p->rounded ? 2 : 4) || !KnownAligned(*y, p->rounded ? 8 : 16) ||
        y->ne != std::array{w->ne[1] / 4, rows, std::uint64_t{1}, std::uint64_t{1}}) {
      return false;
    }
  }
  return true;
}
bool AcceptsGemmBf16QuantHcFold(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HcFoldParams>(q);
  if (!Built(q) || q.row_invariant || !p || p->streams != 4 || p->prepared) {
    return false;
  }
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* xn = Operand(q, 2);
  const auto* y = Operand(q, ex::kOutputOperand);
  if (!w) return false;
  const auto info = format::Info(w->encoding);
  if (!info.ggml || w->layout != Layout::kGgmlBlocks) return false;
  if (!x || (x->encoding != Encoding::kBF16 && x->encoding != Encoding::kF16)) {
    return false;
  }
  const Encoding enc = x->encoding;
  const auto need_mma = enc == Encoding::kF16 ? ex::kF16Mma : ex::kBf16Mma;
  if ((q.features & need_mma) == 0U) return false;
  if (w->ne[0] == 0 || x->ne[0] == 0) return true;
  const std::uint64_t rows = x->ne[1];
  if (rows <= 16) return false;
  const std::uint64_t bs = info.ggml->block_elements;
  const std::uint64_t ts0 = info.ggml->block_bytes;
  if (bs == 0 || (w->ne[0] % bs) != 0 || (w->ne[0] % 32) != 0 || w->ne[2] != 1 || w->ne[3] != 1 ||
      w->ne[1] == 0 || (w->ne[1] % 128) != 0) {
    return false;
  }
  std::uint64_t w_elems = 0;
  if (__builtin_mul_overflow(w->ne[0], w->ne[1], &w_elems)) return false;
  if (w->memory) {
    const std::uint64_t row_bytes = (w->ne[0] / bs) * ts0;
    if (w->memory->nb[0] != ts0 || (w->ne[1] > 1 && w->memory->nb[1] != row_bytes)) return false;
  }
  if (x->layout != Layout::kDense || !NativePacked(*x, 2) || !KnownAligned(*x, 16) ||
      x->ne[0] != w->ne[0] || x->ne[2] != 1 || x->ne[3] != 1) {
    return false;
  }
  if (!xn || xn->ne[0] == 0 || xn->encoding != enc || xn->layout != Layout::kDense ||
      !NativePacked(*xn, 2) || !KnownAligned(*xn, 16) || xn->ne[0] != w->ne[1] ||
      xn->ne[1] != rows || xn->ne[2] != 1 || xn->ne[3] != 1) {
    return false;
  }
  if (y && y->ne[0] != 0) {
    const Encoding want_enc = p->rounded ? enc : Encoding::kF32;
    if (y->encoding != want_enc || y->layout != Layout::kDense ||
        !NativePacked(*y, p->rounded ? 2 : 4) || !KnownAligned(*y, p->rounded ? 8 : 16) ||
        y->ne != std::array{w->ne[1] / 4, rows, std::uint64_t{1}, std::uint64_t{1}}) {
      return false;
    }
  }
  return true;
}
bool AcceptsHcCombine(const ex::CapabilityQuery& q) {
  const auto* res = Operand(q, 0);
  const auto* out = Operand(q, 1);
  const auto* inject = Operand(q, 2);
  if (!Built(q) || !res || !out || !inject) return false;
  const std::uint64_t width = res->ne[0];
  const std::uint64_t hc = res->ne[1];
  const std::uint64_t t = res->ne[2];
  if (width == 0 || width % 4 != 0 || hc < 2 || t == 0 || res->ne[3] != 1) return false;
  const std::uint64_t width4 = width / 4;
  if (width4 > static_cast<std::uint64_t>(INT32_MAX) / hc ||
      t > static_cast<std::uint64_t>(INT32_MAX) / (width4 * hc)) {
    return false;
  }
  return ShapedOperand(q, 1, {width, t, 1, 1}) && ShapedOperand(q, 2, {hc, t, 1, 1}) &&
         res->layout == Layout::kDense && out->layout == Layout::kDense &&
         inject->layout == Layout::kDense && NativePacked(*res, sizeof(float)) &&
         NativePacked(*out, sizeof(float)) && NativePacked(*inject, sizeof(float)) &&
         KnownAligned(*res, 16) && KnownAligned(*out, 16) && KnownAligned(*inject, sizeof(float));
}
bool AcceptsPleMix(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::PleMixParams>(q);
  if (!Built(q) || !p || !(p->eps > 0.0F) || !std::isfinite(p->eps) || p->conv < 2 ||
      p->conv > 16 || p->dil < 1 || p->dil > 16 || p->owners < 1 || p->owners > ir::kPleOwnersMax)
    return false;
  const std::uint64_t width = Ne(q, 0, 0);
  const std::uint64_t hc = Ne(q, 0, 1);
  const std::uint64_t rows = Ne(q, 0, 2);
  if (width == 0 || width > INT32_MAX || hc < 2 || hc > INT32_MAX || rows == 0 ||
      rows > INT32_MAX || rows % p->owners != 0 || Ne(q, 0, 3) != 1)
    return false;
  const std::uint64_t hw = width * hc;
  const std::uint64_t hist = static_cast<std::uint64_t>(p->conv - 1) * p->dil;
  if (!ShapedOperand(q, 1, {hw, rows, 1, 1}) || !ShapedOperand(q, 2, {width, rows, 1, 1}) ||
      !ShapedOperand(q, 3, {hw, 1, 1, 1}) || !ShapedOperand(q, 4, {hw, 1, 1, 1}) ||
      !ShapedOperand(q, 5, {hw, 1, 1, 1}) || !ShapedOperand(q, 6, {p->conv, hw, 1, 1}))
    return false;
  for (std::uint8_t i = 0; i < 7; ++i) {
    const auto* op = Operand(q, i);
    if (!op || !NativePacked(*op, sizeof(float))) return false;
  }
  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto idx = static_cast<std::uint8_t>(8 + o);
    const auto* h = Operand(q, idx);
    if (!h || h->encoding != Encoding::kF32 || h->layout != Layout::kDense ||
        !ShapedOperand(q, idx, {hist * hw, 1, 1, 1}) || !NativePacked(*h, sizeof(float)) ||
        !KnownAligned(*h, sizeof(float)))
      return false;
  }
  return true;
}
// Hypothetical queries may lack memory facts. Once known, every axis must
// agree with CheckDense, including singleton axes; aligned packed views work.
bool HcNativeStorage(const ex::OperandFormat* operand, std::uint64_t bytes) {
  return operand && operand->layout == Layout::kDense && NativePacked(*operand, bytes) &&
         KnownAligned(*operand, bytes);
}
bool HcNormOperands(const ex::CapabilityQuery& q) {
  const auto width = Ne(q, 0, 0);
  const auto streams = Ne(q, 0, 1);
  const auto rows = Ne(q, 0, 2);
  return Built(q) && HcNormExtents(width, streams, rows) &&
         ShapedOperand(q, 0, {width, streams, rows, 1}) &&
         ShapedOperand(q, 1, {width * streams, 1, 1, 1}) && HcNativeStorage(Operand(q, 0), 4) &&
         HcNativeStorage(Operand(q, 1), 4);
}
bool AcceptsHcNorm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormParams>(q);
  const auto* out = Operand(q, kOut);
  return HcNormOperands(q) && !Has(q, 2) && p && std::isfinite(p->eps) && p->eps >= 0.0F &&
         (!out || ((out->encoding == Encoding::kF32 || out->encoding == Encoding::kBF16) &&
                   ShapedOperand(q, kOut, {Ne(q, 0, 0) * Ne(q, 0, 1), Ne(q, 0, 2), 1, 1}) &&
                   HcNativeStorage(out, out->encoding == Encoding::kF32 ? 4 : 2)));
}
bool AcceptsHcMix(const ex::CapabilityQuery& q) {
  if (!HcNormOperands(q) || !Has(q, 2) || Has(q, 3) ||
      !ShapedOperand(q, 2, {Ne(q, 0, 0) * Ne(q, 0, 1), Ne(q, 0, 2), 1, 1}) ||
      !HcNativeStorage(Operand(q, 2), 4))
    return false;
  const auto* out = Operand(q, kOut);
  if (out &&
      (out->encoding != Encoding::kF32 ||
       !ShapedOperand(q, kOut, {Ne(q, 0, 0), Ne(q, 0, 2), 1, 1}) || !HcNativeStorage(out, 4)))
    return false;
  if (const auto p = ParamsOf<ir::HcFoldParams>(q)) {
    return p->streams == Ne(q, 0, 1) && std::isfinite(p->eps) && p->eps >= 0.0F && !p->prepared &&
           !p->rounded;
  }
  return false;
}
// llmp.gdn.conv: 128-wide heads, a kernel of 4 (3 taps).
// GGML's convolution of one sequence (past 32 tokens not whole windows, the
// lowering pads its input, RE-032).
bool AcceptsSsmConv(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto* x = Operand(q, 0);
  const auto* w = Operand(q, 1);
  const auto* out = Operand(q, kOut);
  if (!x || !w || !out || Has(q, 2) || Has(q, kOut + 1)) return false;
  if (x->encoding != Encoding::kF32 || x->layout != Layout::kDense ||
      w->encoding != Encoding::kF32 || w->layout != Layout::kDense ||
      out->encoding != Encoding::kF32 || out->layout != Layout::kDense) {
    return false;
  }
  const std::uint64_t conv = w->ne[0];
  const std::uint64_t channels = w->ne[1];
  if (conv != 3 && conv != 4 && conv != 5 && conv != 9 && conv != 15) return false;
  if (channels == 0 || channels % 128 != 0 || w->ne[2] != 1 || w->ne[3] != 1) return false;
  if (x->ne[0] < conv || x->ne[1] != channels || x->ne[2] != 1 || x->ne[3] != 1) return false;
  const std::uint64_t tokens = x->ne[0] - conv + 1;
  if (tokens == 0 || !ShapedOperand(q, kOut, {channels, tokens, 1, 1})) return false;

  const std::uint64_t padded_tokens =
      tokens > 32 && tokens % 32 != 0 ? (tokens + 31) / 32 * 32 : tokens;
  if (channels / 128 > 65535 || (padded_tokens + 31) / 32 > 65535) return false;

  std::uint64_t x_items = 0;
  std::uint64_t x_span = 0;
  if (__builtin_add_overflow(conv - 1, padded_tokens, &x_items) ||
      __builtin_mul_overflow(x_items, channels, &x_items) ||
      __builtin_mul_overflow(x_items, 4ULL, &x_span) ||
      x_span > static_cast<std::uint64_t>(INT32_MAX)) {
    return false;
  }

  std::uint64_t w_items = 0;
  std::uint64_t w_span = 0;
  if (__builtin_mul_overflow(conv, channels, &w_items) ||
      __builtin_mul_overflow(w_items, 4ULL, &w_span) ||
      w_span > static_cast<std::uint64_t>(INT32_MAX)) {
    return false;
  }

  std::uint64_t out_items = 0;
  std::uint64_t out_span = 0;
  if (__builtin_mul_overflow(channels, padded_tokens, &out_items) ||
      __builtin_mul_overflow(out_items, 4ULL, &out_span) ||
      out_span > static_cast<std::uint64_t>(INT32_MAX)) {
    return false;
  }

  if (out->memory && !PackedOf(out, 4)) return false;
  if (x->memory) {
    if (padded_tokens == tokens) {
      if (!PackedOf(x, 4)) return false;
    } else {
      if (x->memory->nb[0] != sizeof(float)) return false;
      const std::uint64_t seqs = x->ne[2] * x->ne[3];
      if (!PackedOf(x, 4) && seqs > 65535) return false;
      std::uint64_t padded_width = 0;
      std::uint64_t concat_plane = 0;
      if (__builtin_add_overflow(x->ne[0], padded_tokens - tokens, &padded_width) ||
          __builtin_mul_overflow(padded_width, channels, &concat_plane) ||
          __builtin_mul_overflow(concat_plane, seqs, &concat_plane) ||
          concat_plane > static_cast<std::uint64_t>(INT32_MAX) * 256ULL) {
        return false;
      }
    }
  }

  for (const auto* op : {x, w, out}) {
    if (!op->memory) continue;
    const auto& m = *op->memory;
    if (m.view_offset % 4 != 0 || (m.root_alignment != 0 && m.root_alignment % 4 != 0)) {
      return false;
    }
    if ((op == w || op == out || (op == x && padded_tokens != tokens)) &&
        m.nb[0] != sizeof(float)) {
      return false;
    }
    std::uint64_t strided_span = sizeof(float);
    for (std::size_t d = 0; d < 4; ++d) {
      if (m.nb[d] % 4 != 0 || m.nb[d] > static_cast<std::uint64_t>(INT32_MAX)) return false;
      std::uint64_t dim_span = 0;
      if (__builtin_mul_overflow(op->ne[d] - 1, m.nb[d], &dim_span) ||
          __builtin_add_overflow(strided_span, dim_span, &strided_span)) {
        return false;
      }
    }
    if (strided_span > static_cast<std::uint64_t>(INT32_MAX)) return false;
  }
  return true;
}

bool AcceptsGdnConv(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::GdnConvParams>(q);
  const auto* x = Operand(q, 0);
  const auto* history = Operand(q, 1);
  const auto* weight = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!p || !x || !history || !weight || !out || Has(q, 3) || Has(q, kOut + 1)) return false;

  if (p->head != 128 || p->eps < 0.0F || !std::isfinite(p->eps) || !std::isfinite(p->scale)) {
    return false;
  }
  const std::uint64_t channels = x->ne[0];
  const std::uint64_t t = x->ne[1];
  if (channels == 0 || channels % 128 != 0 || p->qk_channels % 128 != 0 ||
      p->qk_channels > channels || t == 0 || t > 65535 || x->ne[2] != 1 || x->ne[3] != 1) {
    return false;
  }
  std::uint64_t items = 0;
  if (__builtin_mul_overflow(channels, t, &items) ||
      items > static_cast<std::uint64_t>(INT32_MAX)) {
    return false;
  }
  if ((x->encoding != Encoding::kF32 && x->encoding != Encoding::kBF16 &&
       x->encoding != Encoding::kF16) ||
      x->layout != Layout::kDense) {
    return false;
  }
  if (weight->encoding != Encoding::kF32 || weight->layout != Layout::kDense ||
      !ShapedOperand(q, 2, {4, channels, 1, 1})) {
    return false;
  }
  if (out->encoding != Encoding::kF32 || out->layout != Layout::kDense ||
      !ShapedOperand(q, kOut, {channels, t, 1, 1})) {
    return false;
  }
  if (history->encoding != Encoding::kF32 || history->layout != Layout::kDense) return false;
  std::uint64_t hist_count = 1;
  for (const auto dim : history->ne) {
    if (dim == 0 || __builtin_mul_overflow(hist_count, dim, &hist_count)) return false;
  }
  if (hist_count != 3 * channels) return false;

  for (const auto* op : {x, history, weight, out}) {
    if (!op->memory) continue;
    const auto elem = (op->encoding == Encoding::kBF16 || op->encoding == Encoding::kF16) ? 2U : 4U;
    const auto& m = *op->memory;
    if (m.nb[0] != elem) return false;
    std::uint64_t stride = elem;
    for (std::size_t d = 1; d < 4; ++d) {
      if (__builtin_mul_overflow(stride, op->ne[d - 1], &stride) || m.nb[d] != stride) {
        return false;
      }
    }
    if (m.view_offset % elem != 0 || (m.root_alignment != 0 && m.root_alignment % elem != 0)) {
      return false;
    }
  }
  return true;
}

bool PackedQ16_0(const ex::OperandFormat* op) {
  if (!op || op->ne[0] == 0 || op->ne[0] % 128 != 0) return false;
  if (!op->memory) return true;
  const auto& m = *op->memory;
  if (m.view_offset % 4 != 0 || (m.root_alignment != 0 && m.root_alignment % 4 != 0) ||
      m.nb[0] != kQ16_0BlockBytes) {
    return false;
  }
  std::uint64_t stride = (op->ne[0] / 128) * kQ16_0BlockBytes;
  for (std::size_t d = 1; d < 4; ++d) {
    if (op->ne[d] > 1 && m.nb[d] != stride) return false;
    if (__builtin_mul_overflow(stride, op->ne[d], &stride)) return false;
  }
  return true;
}

bool AcceptsQ16_0Decode(const ex::CapabilityQuery& q) {
  const auto* from = Operand(q, 0);
  const auto* to = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !from || !to || from->ne != to->ne || !PackedQ16_0(from)) return false;
  std::uint64_t blocks = from->ne[0] / 128;
  for (std::size_t d = 1; d < 4; ++d) {
    if (from->ne[d] == 0 || __builtin_mul_overflow(blocks, from->ne[d], &blocks)) return false;
  }
  if (blocks > static_cast<std::uint64_t>(INT32_MAX)) return false;
  return !to->memory || PackedOf(to, 4);
}

bool AcceptsQ16_0Store(const ex::CapabilityQuery& q) {
  const auto* cache = Operand(q, 0);
  const auto* src = Operand(q, 1);
  const auto* idx = Operand(q, 2);
  if (!Built(q) || !cache || !src || !idx || !PackedQ16_0(cache) || cache->ne[0] != src->ne[0] ||
      cache->ne[2] != src->ne[2] || cache->ne[3] != src->ne[3] || src->ne[1] == 0 ||
      src->ne[1] != idx->ne[0] || idx->ne[1] == 0 || idx->ne[2] == 0 ||
      src->ne[2] % idx->ne[1] != 0 || src->ne[3] % idx->ne[2] != 0 || idx->ne[3] != 1) {
    return false;
  }
  std::uint64_t planes = 0;
  if (src->ne[0] / 128 > static_cast<std::uint64_t>(INT32_MAX) || src->ne[1] > 65535 ||
      __builtin_mul_overflow(src->ne[2], src->ne[3], &planes) || planes > 65535) {
    return false;
  }
  if (src->memory && !PackedOf(src, 4)) return false;
  if (idx->memory && !PackedOf(idx, idx->encoding == Encoding::kI64 ? 8 : 4)) return false;
  return true;
}

// An owner cohort's in-place states (operands `first` on, `owners` of
// them, the last): F32 of `elements` each, packed where described.
// Each owner's history or state: packed, of `elements`, F32 (or, with
// `f16`, every owner's F16 or Q16_0: a reduced-precision recurrent state,
// components/gdn.cc).
bool OwnerStates(const ex::CapabilityQuery& q, std::uint8_t first, std::uint32_t owners,
                 std::uint64_t elements, bool f16 = false) {
  if (owners == 0 || owners > ir::kGdnOwnersMax ||
      Has(q, static_cast<std::uint8_t>(first + owners)))
    return false;
  const auto* lead = Operand(q, first);
  if (!lead) return false;
  const bool lead_ok =
      lead->encoding == Encoding::kF32 ||
      (f16 && (lead->encoding == Encoding::kF16 || lead->encoding == Encoding::kQ16_0));
  if (!lead_ok) return false;
  const Layout want_layout =
      lead->encoding == Encoding::kQ16_0 ? Layout::kGgmlBlocks : Layout::kDense;
  const std::uint64_t element = lead->encoding == Encoding::kF16 ? 2 : 4;
  for (std::uint32_t o = 0; o < owners; ++o) {
    const auto* s = Operand(q, static_cast<std::uint8_t>(first + o));
    if (!s || s->encoding != lead->encoding || s->layout != want_layout) return false;
    std::uint64_t count = 1;
    for (const auto dim : s->ne) {
      if (dim == 0 || __builtin_mul_overflow(count, dim, &count)) return false;
    }
    if (count != elements) return false;
    if (lead->encoding == Encoding::kQ16_0) {
      if (!PackedQ16_0(s)) return false;
    } else if (s->memory && !PackedOf(s, element)) {
      return false;
    }
  }
  return true;
}

// llmp.gdn.owners_conv: llmp.gdn.conv's shapes (heads of 128, 4 taps) for
// 1 to kGdnOwnersMax owners of equal rows, each history written in place.
bool AcceptsGdnOwnersConv(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::GdnOwnersConvParams>(q);
  const auto* x = Operand(q, 0);
  const auto* weight = Operand(q, 1);
  const auto* idx = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!p || !x || !weight || (!p->read_only && !idx) || !out || Has(q, kOut + 1)) return false;
  const auto& c = p->conv;
  if (c.head != 128 || c.eps < 0.0F || !std::isfinite(c.eps) || !std::isfinite(c.scale) ||
      p->owners == 0)
    return false;
  const std::uint64_t channels = x->ne[0];
  const std::uint64_t total = x->ne[1];
  std::uint64_t items = 0;
  if (channels == 0 || channels % 128 != 0 || c.qk_channels % 128 != 0 ||
      c.qk_channels > channels || total == 0 || total % p->owners != 0 || x->ne[2] != 1 ||
      x->ne[3] != 1 || __builtin_mul_overflow(channels, total, &items) ||
      items > static_cast<std::uint64_t>(INT32_MAX))
    return false;
  if ((idx && idx->encoding != Encoding::kI32 && idx->encoding != Encoding::kI64) ||
      !ShapedOperand(q, 1, {4, channels, 1, 1}) || !ShapedOperand(q, kOut, {channels, total, 1, 1}))
    return false;
  for (const auto* op : {x, weight, out}) {
    const std::uint64_t elem =
        (op->encoding == Encoding::kBF16 || op->encoding == Encoding::kF16) ? 2U : 4U;
    if (op->memory && !PackedOf(op, elem)) return false;
  }
  return OwnerStates(q, 3, p->owners, 3 * channels);
}

bool AcceptsMlaKvPrep(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::MlaKvPrepParams>(q);
  const auto* kva = Operand(q, 0);
  const auto* norm = Operand(q, 1);
  const auto* pos = Operand(q, 2);
  if (!p || !kva || !norm || !pos || Has(q, kOut + 1)) return false;
  if (p->kv_lora_rank == 0 || (p->qk_rope_dim % 2) != 0 || !(p->eps > 0.0F) ||
      !std::isfinite(p->eps) || !(p->rope_base > 0.0F) || !std::isfinite(p->rope_base) ||
      !(p->rope_scale > 0.0F) || !std::isfinite(p->rope_scale) || !std::isfinite(p->ext_factor) ||
      p->ext_factor < 0.0F || !(p->attn_factor > 0.0F) || !std::isfinite(p->attn_factor))
    return false;
  if (p->rope_mode != ir::RopeMode::kNormal && p->rope_mode != ir::RopeMode::kNeox) return false;
  const std::uint64_t kd = std::uint64_t{p->kv_lora_rank} + std::uint64_t{p->qk_rope_dim};
  const std::uint64_t rows = kva->ne[1];
  if (kva->ne[0] < kd || rows == 0 || rows > static_cast<std::uint64_t>(INT32_MAX) ||
      kva->ne[2] != 1 || kva->ne[3] != 1 || !ShapedOperand(q, 1, {p->kv_lora_rank, 1, 1, 1}) ||
      !ShapedOperand(q, 2, {rows, 1, 1, 1}))
    return false;
  std::uint64_t total_owner_rows = 0;
  std::uint8_t owners = 0;
  Encoding cache_enc = Encoding::kF16;
  std::uint64_t expected_cache_ne0 = kd;
  for (std::uint8_t o = 0; o < ir::kMlaKvPrepOwnersMax; ++o) {
    const auto* cache = Operand(q, static_cast<std::uint8_t>(3U + (2U * o)));
    const auto* ids = Operand(q, static_cast<std::uint8_t>(4U + (2U * o)));
    if (cache == nullptr && ids == nullptr) break;
    if (cache == nullptr || ids == nullptr) return false;
    if (o == 0) {
      if (cache->encoding != Encoding::kF16 && cache->encoding != Encoding::kF8E4M3) return false;
      cache_enc = cache->encoding;
      if (cache_enc == Encoding::kF8E4M3) {
        if (!cache->params.mla_fp8_split || p->kv_lora_rank % 128 != 0 || p->qk_rope_dim % 8 != 0)
          return false;
        expected_cache_ne0 = MlaFp8CellBytes(p->kv_lora_rank, p->qk_rope_dim);
      }
    } else if (cache->encoding != cache_enc ||
               (cache_enc == Encoding::kF8E4M3 && !cache->params.mla_fp8_split)) {
      return false;
    }
    if (cache->layout != Layout::kDense || cache->ne[0] != expected_cache_ne0 ||
        cache->ne[1] == 0 || cache->ne[2] != 1 || cache->ne[3] != 1)
      return false;
    if ((ids->encoding != Encoding::kI64 && ids->encoding != Encoding::kI32) ||
        ids->layout != Layout::kDense || ids->ne[0] == 0 || ids->ne[1] != 1 || ids->ne[2] != 1 ||
        ids->ne[3] != 1)
      return false;
    total_owner_rows += ids->ne[0];
    ++owners;
  }
  return owners >= 1 && !Has(q, static_cast<std::uint8_t>(3U + (2U * owners))) &&
         total_owner_rows == rows;
}

bool AcceptsIndexerSparseMask(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::IndexerSparseMaskParams>(q);
  const auto* best = Operand(q, 0);
  const auto* gmask = Operand(q, 1);
  const auto* cm_rows = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!p || best == nullptr || gmask == nullptr || cm_rows == nullptr || out == nullptr ||
      Has(q, kOut + 1)) {
    return false;
  }
  if (p->ratio == 0 || p->ratio > kIndexerSparseMaskMaxRatio || p->read == 0 ||
      p->read > static_cast<std::uint64_t>(INT32_MAX) || p->read_groups == 0 ||
      p->read_groups > kIndexerSparseMaskMaxGroups || p->select_tail > 1 ||
      (p->select_tail != 0 && p->ratio < 2)) {
    return false;
  }
  const std::uint64_t rows = best->ne[1];
  if (best->ne[0] == 0 || rows == 0 || rows > static_cast<std::uint64_t>(INT32_MAX) ||
      best->ne[2] != 1 || best->ne[3] != 1 ||
      (gmask->ne[0] != p->read_groups && gmask->ne[0] != 1) || gmask->ne[1] != rows ||
      gmask->ne[2] != 1 || gmask->ne[3] != 1 ||
      (cm_rows->ne[0] != p->read && cm_rows->ne[0] != 1) || cm_rows->ne[1] != rows ||
      cm_rows->ne[2] != 1 || cm_rows->ne[3] != 1 || out->ne[0] != p->read || out->ne[1] != rows ||
      out->ne[2] != 1 || out->ne[3] != 1) {
    return false;
  }
  if (p->select_tail != 0) {
    const auto* tail = Operand(q, 3);
    if (tail == nullptr || tail->encoding != Encoding::kI32 || tail->layout != Layout::kDense ||
        tail->ne[0] != p->ratio - 1 || tail->ne[1] != rows || tail->ne[2] != 1 ||
        tail->ne[3] != 1 || Has(q, 4)) {
      return false;
    }
  } else if (Has(q, 3)) {
    return false;
  }
  return true;
}

// llmp.gdn.owners_step / llmp.kda.owners_step: 128-wide heads, up to
// kGatedDeltaNetLanesTokens tokens an owner over the joined convolution,
// 1 to kGdnOwnersMax owners, each state written in place.
bool AcceptsOwnersStepImpl(const ex::CapabilityQuery& q, std::uint64_t g_dim, bool f16_state) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::GdnOwnersStepParams>(q);
  const auto* conv = Operand(q, 0);
  const auto* g = Operand(q, 1);
  const auto* beta = Operand(q, 2);
  const auto* idx = Operand(q, 3);
  const auto* out = Operand(q, kOut);
  if (!p || !conv || !g || !beta || (!p->read_only && !idx) || !out || Has(q, kOut + 1) ||
      p->head != 128 || p->k_heads == 0 || p->owners == 0)
    return false;
  const std::uint64_t heads = g->ne[1];
  const std::uint64_t total = conv->ne[1];
  const std::uint64_t hk = p->k_heads;
  if (heads == 0 || heads > 65535 || heads % hk != 0 || total == 0 || total % p->owners != 0 ||
      total / p->owners > static_cast<std::uint64_t>(kGatedDeltaNetLanesTokens) ||
      !ShapedOperand(q, 0, {((2 * hk) + heads) * 128, total, 1, 1}) ||
      !ShapedOperand(q, 1, {g_dim, heads, total, 1}) ||
      !ShapedOperand(q, 2, {1, heads, total, 1}) ||
      !ShapedOperand(q, kOut, {128, heads, total, 1}) ||
      conv->ne[0] * total > static_cast<std::uint64_t>(INT32_MAX) ||
      (idx && idx->encoding != Encoding::kI32 && idx->encoding != Encoding::kI64))
    return false;
  for (const auto* op : {conv, g, beta, out}) {
    if (op->memory && !PackedOf(op, 4)) return false;
  }
  return OwnerStates(q, 4, p->owners, 128ULL * 128ULL * heads, f16_state);
}

bool AcceptsGdnOwnersStep(const ex::CapabilityQuery& q) {
  return AcceptsOwnersStepImpl(q, /*g_dim=*/1, /*f16_state=*/true);
}

bool AcceptsKdaOwnersStep(const ex::CapabilityQuery& q) {
  return AcceptsOwnersStepImpl(q, /*g_dim=*/128, /*f16_state=*/false);
}

bool AcceptsGdnOwnersCommitHist(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::GdnOwnersCommitHistParams>(q);
  const auto* pos = Operand(q, 0);
  if (!p || !pos || p->owners == 0 || p->owners > ir::kGdnOwnersCommitHistMax || p->max_rows == 0 ||
      p->taps == 0 || p->taps > 16 || Has(q, static_cast<std::uint8_t>(1 + (2 * p->owners))))
    return false;
  const auto aligned_packed = [](const ex::OperandFormat* op, std::uint64_t bytes) {
    if (!op->memory) return true;
    const auto& m = *op->memory;
    return PackedOf(op, bytes) && m.view_offset % bytes == 0 &&
           (m.root_alignment == 0 || m.root_alignment % bytes == 0);
  };
  if (pos->encoding != Encoding::kI32 || pos->layout != Layout::kDense ||
      pos->ne[0] < (std::uint64_t{p->first_owner} + p->owners) * p->max_rows ||
      !aligned_packed(pos, 4))
    return false;
  std::uint64_t channels = 0;
  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto* h = Operand(q, static_cast<std::uint8_t>(1 + (2 * o)));
    const auto* qkv = Operand(q, static_cast<std::uint8_t>(2 + (2 * o)));
    if (!h || !qkv || h->encoding != Encoding::kF32 || h->layout != Layout::kDense ||
        qkv->encoding != Encoding::kF32 || qkv->layout != Layout::kDense ||
        qkv->ne[1] != p->max_rows || qkv->ne[2] != 1 || qkv->ne[3] != 1)
      return false;
    if (o == 0) {
      channels = qkv->ne[0];
      if (channels == 0 || channels % 128 != 0) return false;
    } else if (qkv->ne[0] != channels) {
      return false;
    }
    if (h->ne[0] != channels * p->taps || h->ne[1] != 1 || h->ne[2] != 1 || h->ne[3] != 1 ||
        !aligned_packed(h, 4) || !aligned_packed(qkv, 4))
      return false;
  }
  return true;
}

bool AcceptsOwnersCommitStepImpl(const ex::CapabilityQuery& q, std::uint64_t gate_mult,
                                 bool allow_half_state) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::GdnOwnersCommitStepParams>(q);
  const auto* pos = Operand(q, 0);
  if (!p || !pos || p->owners == 0 || p->owners > ir::kGdnOwnersCommitStepMax || p->k_heads == 0 ||
      p->head != 128 || p->max_rows == 0 ||
      p->max_rows > static_cast<std::uint32_t>(kGatedDeltaNetLanesTokens) ||
      Has(q, static_cast<std::uint8_t>(1 + (4 * p->owners))))
    return false;
  const auto aligned_packed = [](const ex::OperandFormat* op, std::uint64_t bytes) {
    if (!op->memory) return true;
    const auto& m = *op->memory;
    return PackedOf(op, bytes) && m.view_offset % bytes == 0 &&
           (m.root_alignment == 0 || m.root_alignment % bytes == 0);
  };
  if (pos->encoding != Encoding::kI32 || pos->layout != Layout::kDense ||
      pos->ne[0] < (std::uint64_t{p->first_owner} + p->owners) * p->max_rows ||
      !aligned_packed(pos, 4))
    return false;
  const auto* lead_st = Operand(q, 1);
  if (!lead_st) return false;
  const Encoding st_enc = lead_st->encoding;
  if (st_enc != Encoding::kF32 &&
      (!allow_half_state || (st_enc != Encoding::kF16 && st_enc != Encoding::kQ16_0)))
    return false;
  const Layout st_layout = st_enc == Encoding::kQ16_0 ? Layout::kGgmlBlocks : Layout::kDense;
  std::uint64_t heads = 0;
  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto* st = Operand(q, static_cast<std::uint8_t>(1 + (4 * o)));
    const auto* conv = Operand(q, static_cast<std::uint8_t>(2 + (4 * o)));
    const auto* g = Operand(q, static_cast<std::uint8_t>(3 + (4 * o)));
    const auto* b = Operand(q, static_cast<std::uint8_t>(4 + (4 * o)));
    if (!st || !conv || !g || !b || st->encoding != st_enc || st->layout != st_layout ||
        conv->encoding != Encoding::kF32 || conv->layout != Layout::kDense ||
        g->encoding != Encoding::kF32 || g->layout != Layout::kDense ||
        b->encoding != Encoding::kF32 || b->layout != Layout::kDense)
      return false;
    if (o == 0) {
      heads = b->ne[0];
      if (heads == 0 || heads > 65535 || heads % p->k_heads != 0) return false;
    } else if (b->ne[0] != heads) {
      return false;
    }
    const std::uint64_t ch = ((2 * std::uint64_t{p->k_heads}) + heads) * 128;
    if (conv->ne[0] != ch || conv->ne[1] != p->max_rows || conv->ne[2] != 1 || conv->ne[3] != 1 ||
        g->ne[0] != gate_mult * heads || g->ne[1] != p->max_rows || g->ne[2] != 1 ||
        g->ne[3] != 1 || b->ne[1] != p->max_rows || b->ne[2] != 1 || b->ne[3] != 1 ||
        !aligned_packed(conv, 4) || !aligned_packed(g, 4) || !aligned_packed(b, 4))
      return false;
    std::uint64_t st_count = 1;
    for (const auto dim : st->ne) {
      if (dim == 0 || __builtin_mul_overflow(st_count, dim, &st_count)) return false;
    }
    if (st_count != 128ULL * 128ULL * heads) return false;
    if (st_enc == Encoding::kQ16_0) {
      if (!PackedQ16_0(st)) return false;
    } else if (!aligned_packed(st, st_enc == Encoding::kF16 ? 2U : 4U)) {
      return false;
    }
  }
  return true;
}

bool AcceptsGdnOwnersCommitStep(const ex::CapabilityQuery& q) {
  return AcceptsOwnersCommitStepImpl(q, /*gate_mult=*/1, /*allow_half_state=*/true);
}

bool AcceptsKdaOwnersCommitStep(const ex::CapabilityQuery& q) {
  return AcceptsOwnersCommitStepImpl(q, /*gate_mult=*/128, /*allow_half_state=*/false);
}

bool AcceptsGdnHistory(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::GdnHistoryParams>(q);
  const auto* x = Operand(q, 0);
  const auto* history = Operand(q, 1);
  const auto* out = Operand(q, kOut);
  if (!Built(q) || !p || !x || !out || Has(q, 2) ||
      (x->encoding != Encoding::kF32 && x->encoding != Encoding::kBF16 &&
       x->encoding != Encoding::kF16) ||
      !ShapedOperand(q, 0, {x->ne[0], x->ne[1], 1, 1}) ||
      !GdnHistoryShapeFits(x->ne[0], x->ne[1], p->taps, x->encoding == Encoding::kF32 ? 4 : 2,
                           history != nullptr))
    return false;
  const auto elements = x->ne[0] * p->taps;
  if (out->encoding != Encoding::kF32 || !ShapedOperand(q, kOut, {elements, 1, 1, 1})) return false;
  if (history) {
    if (history->encoding != Encoding::kF32) return false;
    std::uint64_t count = 1;
    for (const auto dim : history->ne) {
      if (dim == 0 || dim > elements / count) return false;
      count *= dim;
    }
    if (count != elements) return false;
  }
  for (const auto* operand : {x, history, out}) {
    if (!operand) continue;
    if (operand->layout != Layout::kDense) return false;
    if (operand->memory) {
      const auto element =
          (operand->encoding == Encoding::kBF16 || operand->encoding == Encoding::kF16) ? 2U : 4U;
      const auto& m = *operand->memory;
      std::uint64_t stride = element;
      for (std::size_t axis = 0; axis < 4; ++axis) {
        if (m.nb[axis] != stride) return false;
        stride *= operand->ne[axis];  // Shape products already fit signed bytes.
      }
      if (m.view_offset % element != 0 ||
          (m.root_alignment != 0 && m.root_alignment % element != 0))
        return false;
    }
  }
  return true;
}
// llmp.gdn.step: 128-wide heads, up to kGatedDeltaNetLanesTokens tokens.
bool AcceptsGdnStep(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::GdnStepParams>(q);
  if (!p || (p->state_only && !p->write)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* k_op = Operand(q, 1);
  const auto* v_op = Operand(q, 2);
  const auto* g_op = Operand(q, 3);
  const auto* b_op = Operand(q, 4);
  const auto* s_op = Operand(q, 5);
  const auto* out0 = Operand(q, kOut);
  if (!q_op || !k_op || !v_op || !g_op || !b_op || !s_op || !out0) return false;
  if (p->write) {
    const auto* idx = Operand(q, 6);
    const auto* out1 = Operand(q, kOut + 1);
    const Layout want_layout =
        s_op->encoding == Encoding::kQ16_0 ? Layout::kGgmlBlocks : Layout::kDense;
    if (!idx || (idx->encoding != Encoding::kI32 && idx->encoding != Encoding::kI64) ||
        idx->layout != Layout::kDense || Has(q, 7) || !out1 || out1->encoding != s_op->encoding ||
        out1->layout != want_layout || Has(q, kOut + 2) || out1->ne != s_op->ne) {
      return false;
    }
  } else {
    if (Has(q, 6) || Has(q, kOut + 1)) return false;
  }
  const auto* out1 = p->write ? Operand(q, kOut + 1) : nullptr;

  for (const auto* op : {q_op, k_op, v_op, g_op, b_op, out0}) {
    if (op->encoding != Encoding::kF32 || op->layout != Layout::kDense) return false;
  }
  // The state F32, F16, or Q16_0 (components/gdn.cc's state_encoding), its store's alike.
  const bool state_ok = ((s_op->encoding == Encoding::kF32 || s_op->encoding == Encoding::kF16) &&
                         s_op->layout == Layout::kDense) ||
                        (s_op->encoding == Encoding::kQ16_0 && s_op->layout == Layout::kGgmlBlocks);
  if (!state_ok) return false;
  const std::uint64_t state_element = s_op->encoding == Encoding::kF16 ? 2 : 4;
  if (out1 && (out1->encoding != s_op->encoding || out1->layout != s_op->layout)) return false;

  const std::uint64_t s = q_op->ne[0];
  const std::uint64_t qk_heads = q_op->ne[1];
  const std::uint64_t tokens = q_op->ne[2];
  const std::uint64_t heads = v_op->ne[1];
  if (s != 128 || v_op->ne[0] != 128 || qk_heads == 0 || heads == 0 || heads > 65535 ||
      heads % qk_heads != 0 || tokens < 1 ||
      tokens > static_cast<std::uint64_t>(kGatedDeltaNetLanesTokens) || q_op->ne[3] != 1 ||
      v_op->ne[2] != tokens || v_op->ne[3] != 1 || k_op->ne != q_op->ne) {
    return false;
  }
  if (!ShapedOperand(q, 3, {1, heads, tokens, 1}) || !ShapedOperand(q, 4, {1, heads, tokens, 1})) {
    return false;
  }
  const std::uint64_t state_matrix = 128ULL * 128ULL * heads;
  std::uint64_t state_elements = 1;
  for (const auto dim : s_op->ne) {
    if (dim == 0 || __builtin_mul_overflow(state_elements, dim, &state_elements)) return false;
  }
  if (state_elements != state_matrix) return false;
  if (!ShapedOperand(q, kOut, {128, heads, tokens, 1})) return false;
  if (p->write && out1->ne != s_op->ne) return false;

  if (!q_op->memory || !k_op->memory || q_op->memory->nb == k_op->memory->nb) {
  } else {
    return false;
  }

  for (const auto* op : {q_op, k_op, v_op, g_op, b_op, s_op, out0, out1}) {
    if (!op || !op->memory) continue;
    const auto& m = *op->memory;
    const bool is_q16 = (op == s_op || op == out1) && s_op->encoding == Encoding::kQ16_0;
    const std::uint64_t e = (op == s_op || op == out1) ? state_element : 4;
    if (is_q16) {
      if (!PackedQ16_0(op)) return false;
      continue;
    }
    if (m.view_offset % e != 0 || (m.root_alignment != 0 && m.root_alignment % e != 0) ||
        m.nb[0] != e || m.nb[1] % e != 0 || m.nb[2] % e != 0 || m.nb[3] % e != 0) {
      return false;
    }
  }
  for (const auto* op : {g_op, b_op, s_op, out0, out1}) {
    if (!op || !op->memory) continue;
    if ((op == s_op || op == out1) && s_op->encoding == Encoding::kQ16_0) continue;
    if (!PackedOf(op, (op == s_op || op == out1) ? state_element : 4)) {
      return false;
    }
  }
  for (const auto* op : {q_op, k_op, v_op}) {
    if (!op || !op->memory) continue;
    const auto& m = *op->memory;
    if (m.nb[2] / 4 > static_cast<std::uint64_t>(INT32_MAX)) return false;
    std::uint64_t extent = 4;
    for (std::size_t d = 0; d < 4; ++d) {
      if (m.nb[d] > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return false;
      }
      std::uint64_t step = 0;
      if (__builtin_mul_overflow(op->ne[d] - 1, m.nb[d], &step) ||
          __builtin_add_overflow(extent, step, &extent) ||
          extent > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return false;
      }
    }
  }
  return true;
}
// llmp.gdn.gates: independent pointwise rows, two F32 output views.
bool AcceptsGdnGates(const ex::CapabilityQuery& q) {
  const auto heads = Ne(q, 0, 0);
  const auto rows = Ne(q, 0, 1);
  if (!Built(q) || !GdnGatesShapeFits(heads, rows)) return false;
  for (std::uint8_t i = 0; i < 4; ++i) {
    const auto* operand = Operand(q, i);
    if (!operand || operand->encoding != Encoding::kF32 || operand->layout != Layout::kDense ||
        !ShapedOperand(q, i, {heads, i < 2 ? rows : 1, 1, 1}))
      return false;
  }
  return std::ranges::all_of(
      std::array{ex::kOutputOperand, static_cast<std::uint8_t>(ex::kOutputOperand + 1)},
      [&](const auto i) {
        const auto* operand = Operand(q, i);
        return operand && operand->encoding == Encoding::kF32 &&
               operand->layout == Layout::kDense && ShapedOperand(q, i, {1, heads, rows, 1});
      });
}
// llmp.gdn.gate_products (GDNP3): both products' weights of one type (F16,
// BF16, or F32 for decode_vec 1..16 on GB10 where x stays exact F32; F16 only
// for tiled MMA prefill), a depth of whole 128s, at most 64 heads (a multiple
// of 4). A speed-only fusion: GB10 at 1..16 (GdnGateProductsVecKernel) and from
// kGdnGateProductsRows rows (its screen, docs/experiments/m35-gdnp part 4);
// sm_86 from kGdnGateProductsSm86Rows rows (docs/experiments/m35-gdn86); other
// archs are unscreened.
bool AcceptsGdnGateProducts(const ex::CapabilityQuery& q) {
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U) return false;
  const bool has_hw_fp8 = (q.features & ex::kHwFp8) != 0U;
  const auto min_rows = has_hw_fp8 ? kGdnGateProductsRows : kGdnGateProductsSm86Rows;
  const auto* x = Operand(q, 0);
  const auto* wa = Operand(q, 1);
  const auto* wb = Operand(q, 2);
  const auto* dt = Operand(q, 3);
  const auto* a = Operand(q, 4);
  if (!x || !wa || !wb || !dt || !a || Has(q, 5) || Has(q, kOut + 2) ||
      wa->encoding != wb->encoding)
    return false;
  const std::uint64_t k = x->ne[0];
  const std::uint64_t t = x->ne[1];
  const std::uint64_t heads = wa->ne[1];
  const bool decode_vec = has_hw_fp8 && t >= 1 && t <= 16;
  // Tiled MMA prefill (GdnGateProductsKernel) truncates x to BF16/F16; BF16
  // weights failed a quality cell of prereg-4 (FP8 depth |PPL delta| 0.267
  // against main's 0.072 + 0.0909 at chunk 512) and F32 has no tiled MMA
  // kernel, so prefill selects F16 only. Decode vector (1..16 on GB10) keeps x
  // in exact F32 and supports F16, BF16, and F32 weights.
  if (decode_vec) {
    if (wa->encoding != Encoding::kF16 && wa->encoding != Encoding::kBF16 &&
        wa->encoding != Encoding::kF32)
      return false;
  } else if (wa->encoding != Encoding::kF16) {
    return false;
  }
  if (k == 0 || k % 128 != 0 || k > static_cast<std::uint64_t>(INT32_MAX) || heads == 0 ||
      heads % 4 != 0 || heads > 64 || (!decode_vec && std::cmp_less(t, min_rows)) ||
      t > static_cast<std::uint64_t>(INT32_MAX / 2) || x->ne[2] != 1 || x->ne[3] != 1 ||
      !ShapedOperand(q, 1, {k, heads, 1, 1}) || !ShapedOperand(q, 2, {k, heads, 1, 1}) ||
      dt->ne[0] * dt->ne[1] * dt->ne[2] * dt->ne[3] != heads ||
      a->ne[0] * a->ne[1] * a->ne[2] * a->ne[3] != heads ||
      !ShapedOperand(q, kOut, {1, heads, t, 1}) || !ShapedOperand(q, kOut + 1, {1, heads, t, 1}))
    return false;
  if (x->memory &&
      (x->memory->nb[0] != 4 || x->memory->nb[1] % 16 != 0 || x->memory->view_offset % 16 != 0))
    return false;
  const std::uint64_t w_elem = wa->encoding == Encoding::kF32 ? 4 : 2;
  for (const auto* w : {wa, wb}) {
    if (w->memory && (!PackedOf(w, w_elem) || w->memory->view_offset % 16 != 0)) return false;
  }
  if (dt->memory && !PackedOf(dt, dt->encoding == Encoding::kBF16 ? 2 : 4)) return false;
  if (a->memory && !PackedOf(a, 4)) return false;
  return true;
}
bool AcceptsGdnNormGate(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::NormGateParams>(q);
  const auto* o = Operand(q, 0);
  const auto* weight = Operand(q, 1);
  const auto* z = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!p || !o || !weight || !z || !out || Has(q, 3) || Has(q, kOut + 1)) return false;

  if ((p->gate != ir::NormGateFn::kSigmoid && p->gate != ir::NormGateFn::kSilu) ||
      !std::isfinite(p->eps) || p->eps < 0.0F) {
    return false;
  }
  const std::uint64_t d = o->ne[0];
  const std::uint64_t heads = o->ne[1];
  const std::uint64_t t = o->ne[2];
  if (d != 128 || heads == 0 || t == 0 || o->ne[3] != 1) return false;
  std::uint64_t rows = 0;
  std::uint64_t k = 0;
  if (__builtin_mul_overflow(heads, t, &rows) || rows > static_cast<std::uint64_t>(INT32_MAX) ||
      __builtin_mul_overflow(d, heads, &k)) {
    return false;
  }
  if (o->encoding != Encoding::kF32 || o->layout != Layout::kDense) return false;
  if (weight->encoding != Encoding::kF32 || weight->layout != Layout::kDense ||
      !ShapedOperand(q, 1, {128, 1, 1, 1})) {
    return false;
  }
  if ((z->encoding != Encoding::kF32 && z->encoding != Encoding::kBF16) ||
      z->layout != Layout::kDense ||
      (!ShapedOperand(q, 2, {128, heads, t, 1}) && !ShapedOperand(q, 2, {k, t, 1, 1}))) {
    return false;
  }
  if ((out->encoding != Encoding::kF32 && out->encoding != Encoding::kBF16 &&
       out->encoding != Encoding::kF16) ||
      out->layout != Layout::kDense || !ShapedOperand(q, kOut, {128, heads, t, 1})) {
    return false;
  }
  for (const auto* op : {o, weight, z, out}) {
    if (!op->memory) continue;
    const auto elem = (op->encoding == Encoding::kBF16 || op->encoding == Encoding::kF16) ? 2U : 4U;
    const auto& m = *op->memory;
    if (m.nb[0] != elem) return false;
    std::uint64_t stride = elem;
    for (std::size_t axis = 1; axis < 4; ++axis) {
      if (__builtin_mul_overflow(stride, op->ne[axis - 1], &stride) || m.nb[axis] != stride) {
        return false;
      }
    }
    if (m.view_offset % elem != 0 || (m.root_alignment != 0 && m.root_alignment % elem != 0)) {
      return false;
    }
  }
  return true;
}

bool AcceptsKdaDecayGate(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::KdaDecayGateParams>(q);
  const auto* x = Operand(q, 0);
  const auto* dt_b = Operand(q, 1);
  const auto* a_in = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!p || !std::isfinite(p->out_scale) || !std::isfinite(p->a_scale) || !x || !dt_b || !a_in ||
      !out || Has(q, 3) || Has(q, kOut + 1)) {
    return false;
  }
  const std::uint64_t d = x->ne[0];
  const std::uint64_t h = x->ne[1];
  const std::uint64_t t = x->ne[2];
  if (d == 0 || h == 0 || t == 0 || x->ne[3] != 1 || d > static_cast<std::uint64_t>(INT32_MAX) ||
      h > static_cast<std::uint64_t>(INT32_MAX) || t > static_cast<std::uint64_t>(INT32_MAX) ||
      d > static_cast<std::uint64_t>(INT32_MAX) / h ||
      d * h > static_cast<std::uint64_t>(INT32_MAX) / t || !ShapedOperand(q, kOut, {d, h, t, 1})) {
    return false;
  }
  const bool dt_ok = ShapedOperand(q, 1, {d, h, 1, 1}) || ShapedOperand(q, 1, {d, h, t, 1}) ||
                     ShapedOperand(q, 1, {1, h, 1, 1}) || ShapedOperand(q, 1, {1, h, t, 1});
  const bool a_ok = ShapedOperand(q, 2, {1, h, 1, 1}) || ShapedOperand(q, 2, {1, h, t, 1}) ||
                    ShapedOperand(q, 2, {d, h, 1, 1}) || ShapedOperand(q, 2, {d, h, t, 1});
  if (!dt_ok || !a_ok) return false;
  return std::ranges::all_of(std::array{x, dt_b, a_in, out}, [](const ex::OperandFormat* op) {
    return op->encoding == Encoding::kF32 && op->layout == Layout::kDense &&
           (!op->memory || (NativePacked(*op, 4) && KnownAligned(*op, 4)));
  });
}

bool AcceptsGatedDelta(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* k_op = Operand(q, 1);
  const auto* v_op = Operand(q, 2);
  const auto* g_op = Operand(q, 3);
  const auto* b_op = Operand(q, 4);
  const auto* s_op = Operand(q, 5);
  const auto* out0 = Operand(q, kOut);
  const auto* out1 = Operand(q, kOut + 1);
  if (!q_op || !k_op || !v_op || !g_op || !b_op || !s_op || !out0 || !out1 || Has(q, 6) ||
      Has(q, kOut + 2)) {
    return false;
  }
  for (const auto* op : {q_op, k_op, v_op, g_op, b_op, s_op, out0, out1}) {
    if (op->encoding != Encoding::kF32 || op->layout != Layout::kDense) return false;
  }
  const std::uint64_t s = q_op->ne[0];
  const std::uint64_t hk = q_op->ne[1];
  const std::uint64_t tokens = q_op->ne[2];
  const std::uint64_t seqs = q_op->ne[3];
  const std::uint64_t heads = v_op->ne[1];
  if ((s != 16 && s != 32 && s != 64 && s != 128) || hk == 0 || heads == 0 || tokens == 0 ||
      seqs != 1) {
    return false;
  }
  if (v_op->ne[0] != s || v_op->ne[2] != tokens || v_op->ne[3] != seqs || k_op->ne != q_op->ne ||
      heads % hk != 0) {
    return false;
  }
  if ((g_op->ne[0] != 1 && g_op->ne[0] != s) || g_op->ne[1] != heads || g_op->ne[2] != tokens ||
      g_op->ne[3] != seqs) {
    return false;
  }
  if (!ShapedOperand(q, 4, {1, heads, tokens, seqs})) {
    return false;
  }
  if (!ShapedOperand(q, 5, {s, s, heads, seqs}) ||
      !ShapedOperand(q, kOut, {s, heads, tokens, seqs}) ||
      !ShapedOperand(q, kOut + 1, {s, s, heads, seqs})) {
    return false;
  }
  if (heads > static_cast<std::uint64_t>(INT32_MAX) ||
      tokens > static_cast<std::uint64_t>(UINT32_MAX)) {
    return false;
  }
  std::uint64_t total_t = 0;
  std::uint64_t total_vals = 0;
  if (__builtin_add_overflow(tokens, s, &total_t) ||
      __builtin_mul_overflow(s, heads, &total_vals) ||
      __builtin_mul_overflow(total_vals, total_t, &total_vals) ||
      total_vals > static_cast<std::uint64_t>(INT64_MAX) / sizeof(float)) {
    return false;
  }

  if (!q_op->memory || !k_op->memory || q_op->memory->nb == k_op->memory->nb) {
  } else {
    return false;
  }

  for (const auto* op : {q_op, k_op, v_op}) {
    if (!op->memory) continue;
    const auto& m = *op->memory;
    if (m.nb[0] != 4 || m.nb[1] % 4 != 0 || m.nb[2] % 4 != 0 || m.nb[3] % 4 != 0 ||
        m.view_offset % 4 != 0 || (m.root_alignment != 0 && m.root_alignment % 4 != 0)) {
      return false;
    }
  }
  for (const auto* op : {g_op, b_op, s_op, out0, out1}) {
    if (!op->memory) continue;
    const auto& m = *op->memory;
    if (!PackedOf(op, 4) || m.view_offset % 4 != 0 ||
        (m.root_alignment != 0 && m.root_alignment % 4 != 0)) {
      return false;
    }
  }
  for (const auto* op : {q_op, k_op, v_op, g_op, b_op, s_op, out0, out1}) {
    if (!op || !op->memory) continue;
    const auto& m = *op->memory;
    std::uint64_t extent = 4;
    for (std::size_t d = 0; d < 4; ++d) {
      if (m.nb[d] > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return false;
      }
      std::uint64_t step = 0;
      if (__builtin_mul_overflow(op->ne[d] - 1, m.nb[d], &step) ||
          __builtin_add_overflow(extent, step, &extent) ||
          extent > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return false;
      }
    }
  }
  return true;
}

bool AcceptsGatedDeltaColumns(const ex::CapabilityQuery& q) {
  if (!AcceptsGatedDelta(q)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* v_op = Operand(q, 2);
  const auto* g_op = Operand(q, 3);
  const auto* b_op = Operand(q, 4);
  return q_op->ne[0] == 128 && g_op->ne[0] == 1 && b_op->ne == g_op->ne && v_op->ne[1] <= 65535 &&
         q_op->ne[2] <= static_cast<std::uint64_t>(INT32_MAX);
}

bool AcceptsGatedDeltaLanes(const ex::CapabilityQuery& q) {
  if (!AcceptsGatedDeltaColumns(q)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* k_op = Operand(q, 1);
  const auto* v_op = Operand(q, 2);
  const auto* s_op = Operand(q, 5);
  const auto* out0 = Operand(q, kOut);
  const auto* out1 = Operand(q, kOut + 1);
  if (v_op->ne[2] <= static_cast<std::uint64_t>(kGatedDeltaNetLanesTokens)) return false;

  for (const auto* op : {q_op, k_op, v_op}) {
    if (op->memory && (op->memory->nb[1] % 16 != 0 || op->memory->nb[2] % 16 != 0)) {
      return false;
    }
  }
  return std::ranges::all_of(std::array{q_op, k_op, v_op, s_op, out0, out1}, [](const auto* op) {
    if (!op->memory) return true;
    const auto& m = *op->memory;
    return m.view_offset % 16 == 0 && (m.root_alignment == 0 || m.root_alignment % 16 == 0);
  });
}

// llmp.gdn.chunk: llmp.gdn.conv's shapes (heads of 128, a kernel of 4) over
// one owner's rows from kGatedDeltaNetChunkedTokens (the chunked kernel's
// prefill), its q and k the recurrence's key heads; F32 gates and state.
// A speed-only fusion, so only where it measured a win (rule 11): GB10
// (sm_121; docs/experiments/m35-gdnp, screen4). sm_86 (GDN86,
// docs/experiments/m35-gdn86): the ungated form over F32 rows from
// kGdnChunkSm86Rows; BF16 rows and the gated norm lost there.
bool AcceptsGdnChunk(const ex::CapabilityQuery& q) {
  if (!Built(q) || (q.features & ex::kBf16Mma) == 0U) return false;
  const bool has_hw_fp8 = (q.features & ex::kHwFp8) != 0U;
  const auto p = ParamsOf<ir::GdnChunkParams>(q);
  const auto* x = Operand(q, 0);
  const auto* g = Operand(q, 3);
  const auto* key = Operand(q, 1);
  const auto* w = Operand(q, 2);
  const auto* b = Operand(q, 4);
  const auto* z = Operand(q, 6);
  const auto* w_gate = Operand(q, 7);
  if (!p || !x || !g || !key || !w || !b || !Operand(q, 5) || !Operand(q, kOut) ||
      !Operand(q, kOut + 1) || Has(q, kOut + 2) || Has(q, 8) || p->gate > 2 ||
      Has(q, 6) != (p->gate != 0) || Has(q, 7) != (p->gate != 0))
    return false;
  if (Operand(q, kOut)->encoding == Encoding::kBF16 && (!has_hw_fp8 || p->gate == 0)) return false;
  if (!has_hw_fp8 && (p->gate != 0 || x->encoding != Encoding::kF32 ||
                      x->ne[1] < static_cast<std::uint64_t>(kGdnChunkSm86Rows)))
    return false;
  if (p->conv.head != 128 || p->conv.qk_channels == 0 || p->conv.qk_channels % 256 != 0 ||
      p->conv.eps < 0.0F || !std::isfinite(p->conv.eps) || !std::isfinite(p->conv.scale))
    return false;
  const std::uint64_t hk = p->conv.qk_channels / 256;
  const std::uint64_t heads = g->ne[1];
  const std::uint64_t channels = x->ne[0];
  const std::uint64_t t = x->ne[1];
  if (heads == 0 || heads > 65535 || heads % hk != 0 || channels != ((2 * hk) + heads) * 128 ||
      t < static_cast<std::uint64_t>(kGatedDeltaNetChunkedTokens) ||
      channels > static_cast<std::uint64_t>(INT32_MAX) / 4 ||
      t > static_cast<std::uint64_t>(INT32_MAX) / (128 * heads) ||
      !ShapedOperand(q, 0, {channels, t, 1, 1}) || !ShapedOperand(q, 2, {4, channels, 1, 1}) ||
      key->ne[0] * key->ne[1] * key->ne[2] * key->ne[3] != 3 * channels ||
      !ShapedOperand(q, 3, {1, heads, t, 1}) || !ShapedOperand(q, 4, {1, heads, t, 1}) ||
      !ShapedOperand(q, 5, {128, 128, heads, 1}) || !ShapedOperand(q, kOut, {128, heads, t, 1}) ||
      !ShapedOperand(q, kOut + 1, {128, 128, heads, 1}))
    return false;
  if (x->memory && !PackedOf(x, x->encoding == Encoding::kBF16 ? 2 : 4)) return false;
  for (const std::uint8_t at : {std::uint8_t{1}, std::uint8_t{2}, std::uint8_t{5}}) {
    const auto* op = Operand(q, at);
    if (op && op->memory && !PackedOf(op, 4)) return false;
  }
  // As CheckGdnChunk: g and beta of the same element strides; the rows
  // 8- (BF16) or 16-byte (F32) aligned, the weight 16.
  if (g->memory && b->memory && (g->memory->nb != b->memory->nb || g->memory->nb[0] != 4))
    return false;
  if (x->memory && x->memory->view_offset % (x->encoding == Encoding::kBF16 ? 8 : 16) != 0)
    return false;
  if (w->memory && w->memory->view_offset % 16 != 0) return false;
  if (p->gate != 0) {
    // The gated norm in the attention's place (GDNP3): z of its shape, F32
    // or BF16, packed; an F32 weight of a head.
    if (!z || !w_gate || !std::isfinite(p->norm_eps) || p->norm_eps < 0.0F ||
        t < static_cast<std::uint64_t>(kGdnChunkGateRows) ||
        (z->encoding != Encoding::kF32 && z->encoding != Encoding::kBF16) ||
        z->layout != Layout::kDense || w_gate->encoding != Encoding::kF32 ||
        w_gate->layout != Layout::kDense || !ShapedOperand(q, 6, {128, heads, t, 1}) ||
        w_gate->ne[0] * w_gate->ne[1] * w_gate->ne[2] * w_gate->ne[3] != 128)
      return false;
    if (z->memory && !PackedOf(z, z->encoding == Encoding::kBF16 ? 2 : 4)) return false;
    if (w_gate->memory && !PackedOf(w_gate, 4)) return false;
  }
  return true;
}

// The chunked kernel's operands are the lanes kernel's, from 64 tokens
// (kGatedDeltaNetChunkedTokens; docs/experiments/m35-gdnp's screen).
bool AcceptsGatedDeltaChunked(const ex::CapabilityQuery& q) {
  return AcceptsGatedDeltaLanes(q) &&
         Operand(q, 2)->ne[2] >= static_cast<std::uint64_t>(kGatedDeltaNetChunkedTokens);
}

bool AcceptsKdaStep(const ex::CapabilityQuery& q) {
  if (!AcceptsGatedDelta(q)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* v_op = Operand(q, 2);
  const auto* g_op = Operand(q, 3);
  const std::uint64_t s = q_op->ne[0];
  return (s == 32 || s == 64 || s == 128) && g_op->ne[0] == s && v_op->ne[1] <= 65535 &&
         q_op->ne[2] <= static_cast<std::uint64_t>(INT32_MAX);
}

bool AcceptsKdaChunk(const ex::CapabilityQuery& q) {
  if ((q.features & ex::kBf16Mma) == 0U || !AcceptsKdaStep(q)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* k_op = Operand(q, 1);
  const auto* v_op = Operand(q, 2);
  const auto* g_op = Operand(q, 3);
  const auto* s_op = Operand(q, 5);
  const auto* out0 = Operand(q, kOut);
  const auto* out1 = Operand(q, kOut + 1);
  if ((q_op->ne[0] != 64 && q_op->ne[0] != 128) ||
      v_op->ne[2] < static_cast<std::uint64_t>(kKdaChunkTokens)) {
    return false;
  }
  for (const auto* op : {q_op, k_op, v_op}) {
    if (op->memory && (op->memory->nb[1] % 16 != 0 || op->memory->nb[2] % 16 != 0 ||
                       op->memory->nb[3] % 16 != 0)) {
      return false;
    }
  }
  return std::ranges::all_of(
      std::array{q_op, k_op, v_op, g_op, s_op, out0, out1}, [](const auto* op) {
        if (!op->memory) return true;
        const auto& m = *op->memory;
        return m.view_offset % 16 == 0 && (m.root_alignment == 0 || m.root_alignment % 16 == 0);
      });
}

bool AcceptsKdaFusedStep(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::GdnStepParams>(q);
  if (!p || (p->state_only && !p->write)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* k_op = Operand(q, 1);
  const auto* v_op = Operand(q, 2);
  const auto* g_op = Operand(q, 3);
  const auto* b_op = Operand(q, 4);
  const auto* s_op = Operand(q, 5);
  const auto* out0 = Operand(q, kOut);
  if (!q_op || !k_op || !v_op || !g_op || !b_op || !s_op || !out0) return false;
  if (p->write) {
    const auto* idx = Operand(q, 6);
    const auto* out1 = Operand(q, kOut + 1);
    if (!idx || (idx->encoding != Encoding::kI32 && idx->encoding != Encoding::kI64) ||
        idx->layout != Layout::kDense || Has(q, 7) || !out1 || out1->encoding != Encoding::kF32 ||
        out1->layout != Layout::kDense || Has(q, kOut + 2) || out1->ne != s_op->ne) {
      return false;
    }
  } else {
    if (Has(q, 6) || Has(q, kOut + 1)) return false;
  }
  const auto* out1 = p->write ? Operand(q, kOut + 1) : nullptr;
  for (const auto* op : {q_op, k_op, v_op, g_op, b_op, s_op, out0}) {
    if (op->encoding != Encoding::kF32 || op->layout != Layout::kDense) return false;
  }
  const std::uint64_t s = q_op->ne[0];
  const std::uint64_t qk_heads = q_op->ne[1];
  const std::uint64_t tokens = q_op->ne[2];
  const std::uint64_t heads = v_op->ne[1];
  if ((s != 32 && s != 64 && s != 128) || v_op->ne[0] != s || qk_heads == 0 || heads == 0 ||
      heads > 65535 || heads % qk_heads != 0 || (p->grouped && qk_heads != heads) || tokens == 0 ||
      tokens > static_cast<std::uint64_t>(INT32_MAX) || q_op->ne[3] != 1 || v_op->ne[2] != tokens ||
      v_op->ne[3] != 1 || k_op->ne != q_op->ne) {
    return false;
  }
  if (!ShapedOperand(q, 3, {s, heads, tokens, 1}) || !ShapedOperand(q, 4, {1, heads, tokens, 1}) ||
      !ShapedOperand(q, kOut, {s, heads, tokens, 1})) {
    return false;
  }
  const std::uint64_t state_matrix = s * s * heads;
  std::uint64_t state_elements = 1;
  for (const auto dim : s_op->ne) {
    if (dim == 0 || __builtin_mul_overflow(state_elements, dim, &state_elements)) return false;
  }
  if (state_elements != state_matrix) return false;
  if (q_op->memory && k_op->memory && q_op->memory->nb != k_op->memory->nb) return false;
  for (const auto* op : {q_op, k_op, v_op, g_op, b_op, s_op, out0, out1}) {
    if (!op || !op->memory) continue;
    const auto& m = *op->memory;
    if (m.view_offset % 4 != 0 || (m.root_alignment != 0 && m.root_alignment % 4 != 0) ||
        m.nb[0] != 4 || m.nb[1] % 4 != 0 || m.nb[2] % 4 != 0 || m.nb[3] % 4 != 0) {
      return false;
    }
  }
  for (const auto* op : {g_op, b_op, s_op, out0, out1}) {
    if (!op || !op->memory) continue;
    if (!PackedOf(op, 4)) return false;
  }
  for (const auto* op : {q_op, k_op, v_op}) {
    if (!op || !op->memory) continue;
    const auto& m = *op->memory;
    if (m.nb[2] / 4 > static_cast<std::uint64_t>(INT32_MAX)) return false;
    std::uint64_t span = 4;
    for (std::size_t d = 0; d < 4; ++d) {
      std::uint64_t term = 0;
      if (__builtin_mul_overflow(op->ne[d] - 1, m.nb[d], &term) ||
          __builtin_add_overflow(span, term, &span)) {
        return false;
      }
    }
    if (span > static_cast<std::uint64_t>(INT64_MAX)) return false;
  }
  return true;
}

bool AcceptsKdaFusedChunk(const ex::CapabilityQuery& q) {
  if ((q.features & ex::kBf16Mma) == 0U || !AcceptsKdaFusedStep(q)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* k_op = Operand(q, 1);
  const auto* v_op = Operand(q, 2);
  const auto* g_op = Operand(q, 3);
  const auto* s_op = Operand(q, 5);
  const auto* out0 = Operand(q, kOut);
  const auto* out1 = Operand(q, kOut + 1);
  if ((q_op->ne[0] != 64 && q_op->ne[0] != 128) ||
      v_op->ne[2] < static_cast<std::uint64_t>(kKdaChunkTokens)) {
    return false;
  }
  for (const auto* op : {q_op, k_op, v_op}) {
    if (op->memory && (op->memory->nb[1] % 16 != 0 || op->memory->nb[2] % 16 != 0 ||
                       op->memory->nb[3] % 16 != 0)) {
      return false;
    }
  }
  return std::ranges::all_of(
      std::array{q_op, k_op, v_op, g_op, s_op, out0, out1}, [](const auto* op) {
        if (!op || !op->memory) return true;
        const auto& m = *op->memory;
        return m.view_offset % 16 == 0 && (m.root_alignment == 0 || m.root_alignment % 16 == 0);
      });
}

bool AcceptsScanOperands(const ex::CapabilityQuery& q, bool allow_packed_state = false,
                         bool mul_a = false) {
  if (!Built(q)) return false;
  const auto* q_op = Operand(q, 0);
  const auto* k_op = Operand(q, 1);
  const auto* v_op = Operand(q, 2);
  const auto* g_op = Operand(q, 3);
  const auto* b_op = Operand(q, 4);
  const auto* s_op = Operand(q, 5);
  const auto* out0 = Operand(q, kOut);
  const auto* out1 = Operand(q, kOut + 1);
  if (!q_op || !k_op || !v_op || !g_op || !b_op || !s_op || !out0 || !out1 || Has(q, 6) ||
      Has(q, kOut + 2)) {
    return false;
  }
  for (const auto* op : {q_op, k_op, v_op, g_op, b_op, out0, out1}) {
    if (op->encoding != Encoding::kF32 || op->layout != Layout::kDense) return false;
  }
  const bool state_q16 = allow_packed_state && s_op->encoding == Encoding::kQ16_0 &&
                         s_op->layout == Layout::kGgmlBlocks;
  const bool state_f16 =
      allow_packed_state && s_op->encoding == Encoding::kF16 && s_op->layout == Layout::kDense;
  const bool state_f32 = s_op->encoding == Encoding::kF32 && s_op->layout == Layout::kDense;
  if (!state_f32 && !state_f16 && !state_q16) return false;
  const std::uint64_t sk = q_op->ne[0];
  if (state_q16 && sk != 128U) return false;
  const std::uint64_t sv = v_op->ne[0];
  const std::uint64_t hk = q_op->ne[1];
  const std::uint64_t tokens = q_op->ne[2];
  const std::uint64_t seqs = q_op->ne[3];
  const std::uint64_t heads = v_op->ne[1];
  constexpr std::uint64_t kMaxGridY = 65535;
  constexpr std::uint64_t kColsPerBlock = 16;
  if (sk == 0 || sk > 512 || sv == 0 || sv > kMaxGridY * kColsPerBlock || hk == 0 || heads == 0 ||
      tokens == 0 || seqs != 1) {
    return false;
  }
  if (v_op->ne[2] != tokens || v_op->ne[3] != seqs || k_op->ne != q_op->ne || heads % hk != 0) {
    return false;
  }
  if (mul_a) {
    if (g_op->ne != std::array<std::uint64_t, 4>{1, heads, 1, 1}) return false;
  } else if ((g_op->ne[0] != 1 && g_op->ne[0] != sk) || g_op->ne[1] != heads ||
             g_op->ne[2] != tokens || g_op->ne[3] != seqs) {
    return false;
  }
  if (!ShapedOperand(q, 4, {1, heads, tokens, seqs})) {
    return false;
  }
  if (!ShapedOperand(q, 5, {sk, sv, heads, seqs}) ||
      !ShapedOperand(q, kOut, {sv, heads, tokens, seqs}) ||
      !ShapedOperand(q, kOut + 1, {sk, sv, heads, seqs})) {
    return false;
  }
  if (heads > static_cast<std::uint64_t>(INT32_MAX) ||
      tokens > static_cast<std::uint64_t>(INT32_MAX)) {
    return false;
  }
  std::uint64_t total_t = 0;
  std::uint64_t total_vals = 0;
  if (__builtin_add_overflow(tokens, sk, &total_t) ||
      __builtin_mul_overflow(sv, heads, &total_vals) ||
      __builtin_mul_overflow(total_vals, total_t, &total_vals) ||
      total_vals > static_cast<std::uint64_t>(INT64_MAX) / sizeof(float)) {
    return false;
  }
  if (!q_op->memory || !k_op->memory || q_op->memory->nb == k_op->memory->nb) {
  } else {
    return false;
  }
  for (const auto* op : {q_op, k_op, v_op, g_op, b_op}) {
    if (!op->memory) continue;
    const auto& m = *op->memory;
    if (m.nb[0] != 4 || m.nb[1] % 4 != 0 || m.nb[2] % 4 != 0 || m.nb[3] % 4 != 0 ||
        m.view_offset % 4 != 0 || (m.root_alignment != 0 && m.root_alignment % 4 != 0)) {
      return false;
    }
  }
  if (s_op->memory) {
    if (state_q16) {
      if (!PackedQ16_0(s_op)) return false;
    } else {
      const std::uint64_t s_el = state_f16 ? 2 : 4;
      const auto& m = *s_op->memory;
      if (!PackedOf(s_op, s_el) || m.view_offset % s_el != 0 ||
          (m.root_alignment != 0 && m.root_alignment % s_el != 0)) {
        return false;
      }
    }
  }
  for (const auto* op : {out0, out1}) {
    if (!op->memory) continue;
    const auto& m = *op->memory;
    if (!PackedOf(op, 4) || m.view_offset % 4 != 0 ||
        (m.root_alignment != 0 && m.root_alignment % 4 != 0)) {
      return false;
    }
  }
  for (const auto* op : {q_op, k_op, v_op, g_op, b_op, out0, out1}) {
    if (!op || !op->memory) continue;
    const auto& m = *op->memory;
    std::uint64_t extent = 4;
    for (std::size_t d = 0; d < 4; ++d) {
      if (m.nb[d] > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return false;
      }
      std::uint64_t step = 0;
      if (__builtin_mul_overflow(op->ne[d] - 1, m.nb[d], &step) ||
          __builtin_add_overflow(extent, step, &extent) ||
          extent > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return false;
      }
    }
  }
  return true;
}

bool AcceptsGatedDeltaRect(const ex::CapabilityQuery& q) { return AcceptsScanOperands(q); }

bool AcceptsSsmScan(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::SsmScanParams>(q);
  if (!p) return false;
  return AcceptsScanOperands(q, true, p->mul_a);
}

bool AcceptsSsmDt(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::SsmDtParams>(q);
  const auto* raw = Operand(q, 0);
  const auto* bias = Operand(q, 1);
  const auto* out = Operand(q, kOut);
  if (!p || !raw || !bias || !out || Has(q, 2) || Has(q, kOut + 1)) return false;
  if (p->has_clamp &&
      (!std::isfinite(p->dt_min) || !std::isfinite(p->dt_max) || !(p->dt_min <= p->dt_max))) {
    return false;
  }
  for (const auto* op : {raw, bias, out}) {
    if (op->encoding != Encoding::kF32 || op->layout != Layout::kDense) return false;
  }
  const std::uint64_t heads = raw->ne[0];
  const std::uint64_t rows = raw->ne[1];
  if (heads == 0 || rows == 0 || heads > static_cast<std::uint64_t>(INT32_MAX) ||
      rows > static_cast<std::uint64_t>(INT32_MAX) || raw->ne[2] != 1 || raw->ne[3] != 1 ||
      bias->ne != std::array<std::uint64_t, 4>{heads, 1, 1, 1} ||
      out->ne != std::array<std::uint64_t, 4>{heads, rows, 1, 1}) {
    return false;
  }
  if (raw->memory) {
    const auto& m = *raw->memory;
    if (m.nb[0] != 4 || m.nb[1] < heads * 4 || m.nb[1] % 4 != 0 || m.view_offset % 4 != 0 ||
        (m.root_alignment != 0 && m.root_alignment % 4 != 0)) {
      return false;
    }
  }
  for (const auto* op : {bias, out}) {
    if (!op->memory) continue;
    const auto& m = *op->memory;
    if (!PackedOf(op, 4) || m.view_offset % 4 != 0 ||
        (m.root_alignment != 0 && m.root_alignment % 4 != 0)) {
      return false;
    }
  }
  return true;
}

bool AcceptsSsmGateNorm(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::SsmGateNormParams>(q);
  const auto* y = Operand(q, 0);
  const auto* z = Operand(q, 1);
  const auto* w = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!p || !y || !z || !w || !out || Has(q, 3) || Has(q, kOut + 1)) return false;
  if (p->groups == 0 || !(p->eps >= 0.0F) || !std::isfinite(p->eps)) return false;
  const std::uint64_t dim = y->ne[0];
  const std::uint64_t rows = y->ne[1];
  if (dim == 0 || rows == 0 || dim % p->groups != 0 || y->ne[2] != 1 || y->ne[3] != 1 ||
      z->ne != y->ne || w->ne[0] != dim || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
      out->ne != y->ne) {
    return false;
  }
  if (y->memory && !PackedOf(y, 4)) return false;
  if (w->memory && !PackedOf(w, 4)) return false;
  if (z->memory &&
      (z->memory->nb[0] != 4 || z->memory->nb[1] < dim * 4 || z->memory->nb[1] % 4 != 0)) {
    return false;
  }
  if (out->memory && !PackedOf(out, out->encoding == Encoding::kBF16 ? 2 : 4)) return false;
  return true;
}

bool AcceptsSsmChunk(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::SsmChunkParams>(q);
  const auto* xbc = Operand(q, 0);
  const auto* hist = Operand(q, 1);
  const auto* cw = Operand(q, 2);
  const auto* s3 = Operand(q, 3);
  const auto* s4 = Operand(q, 4);
  const auto* state = Operand(q, 5);
  const auto* dh = Operand(q, 6);
  const auto* out0 = Operand(q, kOut);
  const auto* out1 = Operand(q, kOut + 1);
  if (!p || !xbc || !hist || !cw || !s3 || !s4 || !state || !dh || !out0 || !out1 ||
      Has(q, kOut + 2) || Has(q, 9) || Has(q, 7) != p->has_bias || Has(q, 8) != p->fused_dt) {
    return false;
  }
  if (p->heads == 0 || p->heads > 65535 || p->head_dim == 0 || p->head_dim % 64 != 0 ||
      p->state_size != 128 || p->groups == 0 || p->heads % p->groups != 0 || p->conv != 4) {
    return false;
  }
  if (p->has_dt_clamp && (!p->fused_dt || !(p->dt_min <= p->dt_max))) {
    return false;
  }
  const std::uint64_t d_inner = std::uint64_t{p->heads} * p->head_dim;
  const std::uint64_t conv_ch = d_inner + (std::uint64_t{2} * p->groups * p->state_size);
  const std::uint64_t nt = xbc->ne[1];
  if (nt < 64 || xbc->ne[0] != conv_ch || xbc->ne[2] != 1 || xbc->ne[3] != 1 ||
      hist->ne[0] * hist->ne[1] * hist->ne[2] * hist->ne[3] != 3 * conv_ch ||
      !ShapedOperand(q, 2, {4, conv_ch, 1, 1}) ||
      !ShapedOperand(q, 5, {p->state_size, p->head_dim, p->heads, 1}) ||
      !ShapedOperand(q, 6, {p->heads, 1, 1, 1}) ||
      !ShapedOperand(q, kOut, {p->head_dim, p->heads, nt, 1}) ||
      !ShapedOperand(q, kOut + 1, {p->state_size, p->head_dim, p->heads, 1})) {
    return false;
  }
  if (p->fused_dt) {
    const auto* ah = Operand(q, 8);
    if (!ah || ah->encoding != Encoding::kF32 || ah->layout != Layout::kDense ||
        !ShapedOperand(q, 8, {p->heads, 1, 1, 1}) || (ah->memory && !PackedOf(ah, 4))) {
      return false;
    }
    if (s3->ne[0] != p->heads || s3->ne[1] != nt || s3->ne[2] != 1 || s3->ne[3] != 1 ||
        !ShapedOperand(q, 4, {p->heads, 1, 1, 1})) {
      return false;
    }
    if (s3->memory && (s3->memory->nb[0] != 4 || s3->memory->nb[1] < p->heads * 4 ||
                       s3->memory->nb[1] % 4 != 0)) {
      return false;
    }
    if (s4->memory && !PackedOf(s4, 4)) return false;
  } else {
    if (!ShapedOperand(q, 3, {1, p->heads, nt, 1}) || !ShapedOperand(q, 4, {1, p->heads, nt, 1})) {
      return false;
    }
    if (s3->memory &&
        (s3->memory->nb[0] != 4 || s3->memory->nb[1] % 4 != 0 || s3->memory->nb[2] % 4 != 0)) {
      return false;
    }
    if (s4->memory &&
        (s4->memory->nb[0] != 4 || s4->memory->nb[1] % 4 != 0 || s4->memory->nb[2] % 4 != 0)) {
      return false;
    }
  }
  if (p->has_bias) {
    const auto* cb = Operand(q, 7);
    if (!cb || cb->encoding != Encoding::kF32 || cb->layout != Layout::kDense ||
        !ShapedOperand(q, 7, {conv_ch, 1, 1, 1}) || (cb->memory && !PackedOf(cb, 4))) {
      return false;
    }
  }
  if (xbc->memory && (xbc->memory->nb[0] != 4 || xbc->memory->nb[1] < conv_ch * 4 ||
                      xbc->memory->nb[1] % 4 != 0)) {
    return false;
  }
  for (const std::uint8_t at : {std::uint8_t{1}, std::uint8_t{2}, std::uint8_t{6}}) {
    const auto* op = Operand(q, at);
    if (op->memory && !PackedOf(op, 4)) return false;
  }
  if (state->encoding == Encoding::kQ16_0) {
    if (state->layout != Layout::kGgmlBlocks || !PackedQ16_0(state)) return false;
  } else if (state->encoding == Encoding::kF16) {
    if (state->layout != Layout::kDense || (state->memory && !PackedOf(state, 2))) return false;
  } else if (state->encoding == Encoding::kF32) {
    if (state->layout != Layout::kDense || (state->memory && !PackedOf(state, 4))) return false;
  } else {
    return false;
  }
  return true;
}

bool AcceptsSsmOwnersConv(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::SsmOwnersConvParams>(q);
  const auto* xbc = Operand(q, 0);
  const auto* cw = Operand(q, 1);
  const auto* idx = Operand(q, 2);
  const auto* out = Operand(q, kOut);
  if (!p || !xbc || !cw || !idx || !out || Has(q, kOut + 1) || p->owners == 0 ||
      p->owners > ir::kSsmOwnersMax || Has(q, 3) != p->has_bias ||
      Has(q, static_cast<std::uint8_t>(4 + p->owners))) {
    return false;
  }
  const std::uint64_t conv_ch = xbc->ne[0];
  const std::uint64_t tot = xbc->ne[1];
  if (conv_ch == 0 || tot == 0 || tot % p->owners != 0 || xbc->ne[2] != 1 || xbc->ne[3] != 1 ||
      !ShapedOperand(q, 1, {4, conv_ch, 1, 1}) || !ShapedOperand(q, kOut, {conv_ch, tot, 1, 1})) {
    return false;
  }
  if (p->has_bias) {
    const auto* cb = Operand(q, 3);
    if (!cb || cb->encoding != Encoding::kF32 || cb->layout != Layout::kDense ||
        !ShapedOperand(q, 3, {conv_ch, 1, 1, 1}) || (cb->memory && !PackedOf(cb, 4))) {
      return false;
    }
  }
  if (xbc->memory && (xbc->memory->nb[0] != 4 || xbc->memory->nb[1] < conv_ch * 4 ||
                      xbc->memory->nb[1] % 4 != 0)) {
    return false;
  }
  if (cw->memory && !PackedOf(cw, 4)) return false;
  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto* h = Operand(q, static_cast<std::uint8_t>(4 + o));
    if (!h || h->encoding != Encoding::kF32 || h->layout != Layout::kDense ||
        h->ne[0] * h->ne[1] * h->ne[2] * h->ne[3] != 3 * conv_ch ||
        (h->memory && !PackedOf(h, 4))) {
      return false;
    }
  }
  return true;
}

bool AcceptsSsmOwnersScan(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto p = ParamsOf<ir::SsmOwnersScanParams>(q);
  const auto* conv = Operand(q, 0);
  const auto* s1 = Operand(q, 1);
  const auto* s2 = Operand(q, 2);
  const auto* dh = Operand(q, 3);
  const auto* idx = Operand(q, 4);
  const auto* out = Operand(q, kOut);
  if (!p || !conv || !s1 || !s2 || !dh || !idx || !out || Has(q, kOut + 1) || p->owners == 0 ||
      p->owners > ir::kSsmOwnersMax || p->heads == 0 || p->heads > 65535 || p->head_dim == 0 ||
      p->state_size == 0 || p->groups == 0 || p->heads % p->groups != 0 ||
      Has(q, 5) != p->fused_dt || Has(q, static_cast<std::uint8_t>(6 + p->owners))) {
    return false;
  }
  if (p->has_dt_clamp && (!p->fused_dt || !(p->dt_min <= p->dt_max))) {
    return false;
  }
  const std::uint64_t d_inner = std::uint64_t{p->heads} * p->head_dim;
  const std::uint64_t conv_ch = d_inner + (std::uint64_t{2} * p->groups * p->state_size);
  const std::uint64_t tot = conv->ne[1];
  if (conv->ne[0] != conv_ch || tot == 0 || tot % p->owners != 0 || conv->ne[2] != 1 ||
      conv->ne[3] != 1 || !ShapedOperand(q, 3, {p->heads, 1, 1, 1}) ||
      !ShapedOperand(q, kOut, {p->head_dim, p->heads, tot, 1})) {
    return false;
  }
  if (conv->memory && !PackedOf(conv, 4)) return false;
  if (dh->memory && !PackedOf(dh, 4)) return false;
  if (p->fused_dt) {
    const auto* ah = Operand(q, 5);
    if (!ah || ah->encoding != Encoding::kF32 || ah->layout != Layout::kDense ||
        !ShapedOperand(q, 5, {p->heads, 1, 1, 1}) || (ah->memory && !PackedOf(ah, 4))) {
      return false;
    }
    if (s1->ne[0] != p->heads || s1->ne[1] != tot || s1->ne[2] != 1 || s1->ne[3] != 1 ||
        !ShapedOperand(q, 2, {p->heads, 1, 1, 1})) {
      return false;
    }
    if (s1->memory && (s1->memory->nb[0] != 4 || s1->memory->nb[1] < p->heads * 4 ||
                       s1->memory->nb[1] % 4 != 0)) {
      return false;
    }
    if (s2->memory && !PackedOf(s2, 4)) return false;
  } else {
    if (!ShapedOperand(q, 1, {1, p->heads, tot, 1}) ||
        !ShapedOperand(q, 2, {1, p->heads, tot, 1})) {
      return false;
    }
    if (s1->memory &&
        (s1->memory->nb[0] != 4 || s1->memory->nb[1] % 4 != 0 || s1->memory->nb[2] % 4 != 0)) {
      return false;
    }
    if (s2->memory &&
        (s2->memory->nb[0] != 4 || s2->memory->nb[1] % 4 != 0 || s2->memory->nb[2] % 4 != 0)) {
      return false;
    }
  }
  const std::uint64_t state_elems = std::uint64_t{p->state_size} * d_inner;
  const auto* lead = Operand(q, 6);
  if (!lead) return false;
  const bool lead_ok = lead->encoding == Encoding::kF32 || lead->encoding == Encoding::kF16 ||
                       (p->state_size == 128 && lead->encoding == Encoding::kQ16_0);
  if (!lead_ok) return false;
  const Layout want_layout =
      lead->encoding == Encoding::kQ16_0 ? Layout::kGgmlBlocks : Layout::kDense;
  const std::uint64_t state_el = lead->encoding == Encoding::kF16 ? 2 : 4;
  for (std::uint32_t o = 0; o < p->owners; ++o) {
    const auto* s = Operand(q, static_cast<std::uint8_t>(6 + o));
    if (!s || s->encoding != lead->encoding || s->layout != want_layout ||
        s->ne[0] * s->ne[1] * s->ne[2] * s->ne[3] != state_elems) {
      return false;
    }
    if (lead->encoding == Encoding::kQ16_0) {
      if (!PackedQ16_0(s)) return false;
    } else if (s->memory && !PackedOf(s, state_el)) {
      return false;
    }
  }
  return true;
}
// llmp.qsa.prep: the interleaved multi-section rotation of 64 dimensions,
// heads of whole warps from 64 to 512 values.
bool QsaRope(const ir::RopeParams& r) {
  // These kernels rotate at pos * base^(-2 / dims), without inverse,
  // frequency scaling, a table, an offset or YaRN amplitude correction.
  return r.mode == ir::RopeMode::kInterleavedMulti && r.dims == 64 && !r.inverse && !r.table &&
         r.rotated_dims == UINT32_MAX && r.offset == 0 && r.scale == 1.0F && r.ext_factor == 0.0F &&
         r.attn_factor == 1.0F;
}

bool AcceptsQsaPrep(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormRopeParams>(q);
  const std::uint64_t d = Ne(q, 0, 0);
  return Built(q) && p && QsaRope(p->rope) && Has(q, 2) && !Has(q, 3) && d >= 64 && d <= 512 &&
         d % 32 == 0;
}
bool AcceptsQsaPool(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::BlockPoolParams>(q);
  const std::uint64_t d = Ne(q, 0, 0);
  return Built(q) && p && p->ratio >= 1 && p->ratio <= 32 && QsaRope(p->rope) && d >= 64 &&
         d <= 512 && d % 32 == 0 && Has(q, 5);
}
// Streaming IMROPE keeps the primitive's forward, non-YaRN scalar domain.
// The lowerer authenticates replicated text positions; no section is guessed.
bool QsaStreamingRope(const ir::RopeParams& r, std::uint64_t d, float eps, std::uint64_t step) {
  std::uint64_t sections = 0;
  for (const auto section : r.sections) {
    if (section > 255U) return false;
    sections += section;
  }
  if (r.mode != ir::RopeMode::kInterleavedMulti || r.inverse || r.table || r.llama3 ||
      r.rotated_dims != UINT32_MAX || r.ext_factor != 0.0F || !std::isfinite(r.base) ||
      !(r.base > 0.0F) || !std::isfinite(r.beta_fast) || !std::isfinite(r.beta_slow) ||
      sections == 0 || sections > INT32_MAX || r.original_context > INT32_MAX || step == 0 ||
      step > INT32_MAX || r.dims == 0)
    return false;
  return QsaStreamingScalars({.eps = eps,
                              .theta_scale = std::pow(r.base, -2.0F / static_cast<float>(r.dims)),
                              .frequency_scale = r.scale,
                              .attention = r.attn_factor,
                              .dims = r.dims,
                              .offset = r.offset,
                              .step = static_cast<std::uint32_t>(step)},
                             d);
}

bool AcceptsQsaPrepStreaming(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormRopeParams>(q);
  const auto* x = Operand(q, 0);
  if (!Built(q) || !p || !x || !Has(q, 2) || Has(q, 3) || AcceptsQsaPrep(q)) return false;
  const auto d = x->ne[0];
  const auto heads = x->ne[1];
  const auto rows = x->ne[2];
  if (d == 0 || heads == 0 || heads > INT32_MAX || rows == 0 || rows > INT32_MAX / heads ||
      x->ne[3] != 1 || d > INT64_MAX / 4ULL / heads / rows ||
      !QsaStreamingRope(p->rope, d, p->eps, d))
    return false;
  const auto* norm = Operand(q, 1);
  const auto* pos = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (x->encoding != Encoding::kF32 || x->layout != Layout::kDense || !KnownAligned(*x, 4))
    return false;
  if (x->memory) {
    const auto& m = *x->memory;
    const auto& nb = m.nb;
    if (m.view_offset != 0 || nb[0] != 4 || nb[1] % 4 || nb[1] / 4 < d || nb[1] / 4 > INT32_MAX ||
        nb[2] % 4 || nb[2] > INT64_MAX / rows || nb[1] > (UINT64_MAX - (d * 4)) / heads ||
        ((heads - 1) * nb[1]) + (d * 4) > nb[2] || nb[3] != nb[2] * rows)
      return false;
  }
  return norm && pos && norm->encoding == Encoding::kF32 && pos->encoding == Encoding::kI32 &&
         HcNativeStorage(norm, 4) && HcNativeStorage(pos, 4) &&
         norm->ne == std::array<std::uint64_t, 4>{d, 1, 1, 1} &&
         pos->ne == std::array<std::uint64_t, 4>{4 * rows, 1, 1, 1} &&
         (!out || (out->encoding == Encoding::kF32 && out->ne == x->ne && HcNativeStorage(out, 4)));
}

bool AcceptsQsaPoolStreaming(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::BlockPoolParams>(q);
  const auto* raw = Operand(q, 0);
  const auto* blocks = Operand(q, 1);
  const auto* norm = Operand(q, 2);
  if (!Built(q) || !p || !raw || !blocks || !norm || !Has(q, 5) || AcceptsQsaPool(q) ||
      !QsaStreamingRope(p->rope, raw->ne[0], p->eps, p->ratio))
    return false;
  const auto d = raw->ne[0];
  const auto cells = raw->ne[1];
  const auto* positions = Operand(q, 5);
  if (raw->encoding != Encoding::kF32 || blocks->encoding != Encoding::kBF16 ||
      norm->encoding != Encoding::kF32 || !HcNativeStorage(raw, 4) || !HcNativeStorage(blocks, 2) ||
      !HcNativeStorage(norm, 4) || !positions || positions->encoding != Encoding::kI32 ||
      positions->layout != Layout::kDense || positions->ne[0] == 0 ||
      positions->ne[0] > INT32_MAX || positions->ne[1] != 1 || positions->ne[2] != 1 ||
      positions->ne[3] != 1 || !KnownAligned(*positions, 4) ||
      (positions->memory && positions->memory->nb[0] != 4))
    return false;
  return cells > 0 && cells <= INT32_MAX && d <= INT64_MAX / 4ULL / cells && cells >= p->ratio &&
         cells % p->ratio == 0 && raw->ne[2] == 1 && raw->ne[3] == 1 && blocks->ne[0] == d &&
         blocks->ne[1] >= cells / p->ratio && blocks->ne[1] <= INT32_MAX && blocks->ne[2] == 1 &&
         blocks->ne[3] == 1 && norm->ne == std::array<std::uint64_t, 4>{d, 1, 1, 1};
}
// llmp.qsa.topk and llmp.qsa.attn: checked positive head dimensions and GQA
// ratios, selection within its tiles.
bool AcceptsQsaAttention(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::BlockSparseAttnParams>(q);
  const ex::OperandFormat* k_op = Operand(q, 1);
  const ex::OperandFormat* v_op = Operand(q, 2);
  if (!Built(q) || !p || !Has(q, 8) || !std::isfinite(p->attn.scale) || p->attn.softcap != 0.0F ||
      p->attn.max_bias != 0.0F || p->attn.window != 0 || p->attn.sinks || !k_op || !v_op ||
      k_op->encoding != v_op->encoding || k_op->layout != v_op->layout ||
      ((k_op->encoding == Encoding::kF16 || k_op->encoding == Encoding::kF8E4M3) &&
       k_op->layout != Layout::kDense) ||
      (k_op->encoding == Encoding::kQ8_0 && k_op->layout != Layout::kGgmlBlocks))
    return false;
  const std::uint64_t d = Ne(q, 0, 0);
  const std::uint64_t heads = Ne(q, 0, 1);
  const std::uint64_t t = Ne(q, 0, 2);
  const std::uint64_t kv = Ne(q, 1, 2);
  if (d < 1 || d > static_cast<std::uint64_t>(INT32_MAX) || kv < 1 || heads < 1 || heads % kv != 0)
    return false;
  if (k_op->encoding == Encoding::kQ8_0 && d % 32 != 0) return false;
  const bool legacy_mma = d == static_cast<std::uint64_t>(kQsaAttnHead) && heads / kv <= 16;
  if (d > static_cast<std::uint64_t>(INT32_MAX) / heads ||
      d > static_cast<std::uint64_t>(INT32_MAX) / kv)
    return false;
  const auto row = static_cast<std::uint64_t>(QsaTopKRow(p->width));
  const auto shares = static_cast<std::uint64_t>(QsaAttnShares(
      static_cast<std::int64_t>(t), static_cast<std::int64_t>(kv), static_cast<std::int64_t>(row)));
  if (t < 1 || heads > static_cast<std::uint64_t>(INT32_MAX) / t ||
      shares > static_cast<std::uint64_t>(INT32_MAX) / (t * heads))
    return false;
  if (shares > 1) {
    std::uint64_t prod = 0;
    if (__builtin_mul_overflow(t, kv, &prod) || __builtin_mul_overflow(prod, shares, &prod) ||
        __builtin_mul_overflow(
            prod,
            QsaAttnPartial(static_cast<std::int64_t>(heads / kv), static_cast<std::int64_t>(d)),
            &prod) ||
        prod > std::numeric_limits<std::uint64_t>::max() - 255)
      return false;
  }
  const QsaTopKLayout layout{.t = static_cast<std::int64_t>(t),
                             .n_blocks = static_cast<std::int64_t>(Ne(q, 4, 1)),
                             .width = static_cast<std::int64_t>(p->width),
                             .ratio = static_cast<std::int64_t>(p->ratio),
                             .d = static_cast<std::int64_t>(Ne(q, 3, 0)),
                             .heads = static_cast<std::int64_t>(Ne(q, 3, 1))};
  if (!layout.valid()) return false;
  if (!ShapedOperand(q, 0, {d, heads, t, 1}) || !NativePacked(*Operand(q, 0), 4) ||
      !KnownAligned(*Operand(q, 0), legacy_mma ? 16 : 4))
    return false;
  const auto* out = Operand(q, kOut);
  if (out && (!ShapedOperand(q, kOut, {d * heads, t, 1, 1}) || !NativePacked(*out, 4) ||
              !KnownAligned(*out, legacy_mma ? 8 : 4)))
    return false;
  const std::uint64_t cells = Ne(q, 1, 1);
  if (Ne(q, 1, 0) != d || Ne(q, 2, 0) != d || cells < 1 || cells != Ne(q, 2, 1) ||
      cells != Ne(q, 4, 1) * p->ratio || cells > static_cast<std::uint64_t>(INT32_MAX) ||
      Ne(q, 1, 2) != kv || Ne(q, 2, 2) != kv || Ne(q, 1, 3) != 1 || Ne(q, 2, 3) != 1)
    return false;
  const std::uint64_t cache_align =
      (k_op->encoding == Encoding::kF8E4M3)
          ? (legacy_mma ? 8 : 1)
          : ((legacy_mma && k_op->encoding == Encoding::kF16) ? 16 : 2);
  if (!KnownAligned(*k_op, cache_align) || !KnownAligned(*v_op, cache_align)) return false;
  const std::uint64_t unit =
      k_op->encoding == Encoding::kQ8_0 ? 34 : (k_op->encoding == Encoding::kF8E4M3 ? 1 : 2);
  const std::uint64_t head_bytes = k_op->encoding == Encoding::kQ8_0
                                       ? (d / 32) * 34
                                       : (k_op->encoding == Encoding::kF8E4M3 ? d : d * 2);
  for (const ex::OperandFormat* cache : {k_op, v_op}) {
    if (!cache->memory) continue;
    if (cache->memory->view_offset != 0 || cache->memory->nb[0] != unit ||
        cache->memory->nb[2] != head_bytes || cache->memory->nb[1] < kv * head_bytes ||
        cache->memory->nb[1] % cache_align != 0 ||
        cache->memory->nb[1] > static_cast<std::uint64_t>(INT64_MAX))
      return false;
  }
  if (k_op->memory && v_op->memory && k_op->memory->nb[1] != v_op->memory->nb[1]) return false;
  return ShapedOperand(q, 3, {Ne(q, 3, 0), Ne(q, 3, 1), t, 1}) &&
         ShapedOperand(q, 4, {Ne(q, 3, 0), Ne(q, 4, 1), 1, 1}) && NativePacked(*Operand(q, 3), 4) &&
         NativePacked(*Operand(q, 4), 2) && KnownAligned(*Operand(q, 3), 16) &&
         KnownAligned(*Operand(q, 4), 16);
}
bool AcceptsHeadGate(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::HeadGateParams>(q);
  return Built(q) &&
         (q.features & (ex::kHwFp8 | ex::kBlockScaledMma)) == (ex::kHwFp8 | ex::kBlockScaledMma) &&
         p && p->head % 32 == 0;
}
bool AcceptsSelectedRoute(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RouteParams>(q);
  const auto* logits = Operand(q, 0);
  const auto* out_ids = Operand(q, kOut);
  const auto* weights = Operand(q, kOut + 1);
  if (!Built(q) || !p || (p->experts < 1 || p->experts > 1024) || p->used < 1 ||
      p->used > std::min(32U, p->experts) || !std::isfinite(p->scale) || !logits || !out_ids ||
      !weights)
    return false;
  const auto packed = [](const ex::OperandFormat& operand, std::uint64_t width,
                         std::uint64_t count) {
    return operand.ne == std::array<std::uint64_t, 4>{width, count, 1, 1} && operand.memory &&
           operand.memory->view_offset == 0 &&
           operand.memory->nb ==
               std::array<std::uint64_t, 4>{4, 4 * width, 4 * width * count, 4 * width * count};
  };
  const auto rows = logits->ne[1];
  if (p->kind == ir::RouteKind::kSigmoidTopK) {
    if (p->scale <= 0.0F || rows < 1 || rows > 65535 || Has(q, 2) || Has(q, 3)) return false;
    if (p->n_group > 1 &&
        (p->n_group > 32 || p->experts % p->n_group != 0 || p->experts / p->n_group < 2 ||
         p->topk_group < 1 || p->topk_group > p->n_group))
      return false;
    if (Has(q, 1)) {
      const auto* bias = Operand(q, 1);
      if (!bias || bias->encoding != Encoding::kF32 || bias->layout != Layout::kDense ||
          (!packed(*bias, p->experts, 1U) && !packed(*bias, p->experts, rows)))
        return false;
    }
    return packed(*logits, p->experts, rows) && packed(*out_ids, p->used, rows) &&
           packed(*weights, p->used, rows);
  }
  if (q.operands.size() != 4) return false;
  const bool biased = p->kind == ir::RouteKind::kSqrtSoftplusBias;
  if ((!biased && p->kind != ir::RouteKind::kHash) ||
      !OptionEnabled(q, biased ? "biased_route" : "hash_route"))
    return false;
  const auto* source = Operand(q, biased ? 1 : 2);
  if (!source || source->encoding != (biased ? Encoding::kF32 : Encoding::kI32) ||
      source->layout != Layout::kDense || (biased && p->scale <= 0.0F))
    return false;
  const std::uint64_t max_rows = std::min<std::uint64_t>(
      biased ? std::min<std::uint64_t>(kVecQMaxTokens, 16) : 8U, VectorRows(q));
  if (rows < 1 || rows > max_rows) return false;
  return packed(*logits, p->experts, rows) &&
         packed(*source, biased ? p->experts : p->used, biased ? 1U : rows) &&
         packed(*out_ids, p->used, rows) && packed(*weights, p->used, rows);
}
bool ExpertIdsReadable(const ex::OperandFormat& ids, std::uint64_t used, std::uint64_t t) {
  std::uint64_t min_nb1 = 0;
  std::uint64_t min_bytes = 0;
  if (used == 0 || used > static_cast<std::uint64_t>(INT32_MAX) || t == 0 ||
      __builtin_mul_overflow(used, std::uint64_t{4}, &min_nb1) ||
      __builtin_mul_overflow(min_nb1, t, &min_bytes) ||
      min_bytes > static_cast<std::uint64_t>(INT64_MAX) || ids.encoding != Encoding::kI32 ||
      ids.layout != Layout::kDense || ids.ne != std::array<std::uint64_t, 4>{used, t, 1, 1} ||
      !KnownAligned(ids, 4))
    return false;
  if (!ids.memory) return true;
  std::uint64_t nb2 = 0;
  if (__builtin_mul_overflow(ids.memory->nb[1], t, &nb2) ||
      nb2 > static_cast<std::uint64_t>(INT64_MAX))
    return false;
  return ids.memory->nb[0] == 4 && ids.memory->nb[1] >= min_nb1 && ids.memory->nb[1] % 4 == 0 &&
         ids.memory->nb[1] / 4 <= static_cast<std::uint64_t>(INT32_MAX) &&
         ids.memory->nb[2] == nb2 && ids.memory->nb[3] == nb2 &&
         ids.memory->view_offset <= static_cast<std::uint64_t>(INT64_MAX) - nb2;
}
bool AcceptsMoeRouter(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RouteParams>(q);
  const ex::OperandFormat* gate = Operand(q, 2);
  if (!Built(q) || !p || p->kind != ir::RouteKind::kSoftmaxTopK || !p->normalize ||
      p->scale != 1.0F || p->experts == 0 || p->experts % 32 != 0 || p->experts > 1024 ||
      p->used == 0 || p->used > 32 || p->used > p->experts || gate == nullptr ||
      (gate->encoding != Encoding::kBF16 && gate->encoding != Encoding::kF32))
    return false;
  if (q.operands.size() != 6) return false;
  const auto* logits = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* ids = Operand(q, ex::kOutputOperand);
  const auto* weights = Operand(q, ex::kOutputOperand + 1);
  const auto* shared_gate = Operand(q, ex::kOutputOperand + 2);
  if (!logits || !x || !ids || !weights || !shared_gate) return false;
  if (logits->encoding != Encoding::kF32 || logits->layout != Layout::kDense ||
      x->encoding != Encoding::kF32 || x->layout != Layout::kDense ||
      gate->layout != Layout::kDense || ids->encoding != Encoding::kI32 ||
      ids->layout != Layout::kDense || weights->encoding != Encoding::kF32 ||
      weights->layout != Layout::kDense || shared_gate->encoding != Encoding::kF32 ||
      shared_gate->layout != Layout::kDense)
    return false;
  const std::uint64_t t = logits->ne[1];
  const std::uint64_t width = x->ne[0];
  if (t == 0 || t > static_cast<std::uint64_t>(INT32_MAX) || width == 0 || width % 4 != 0 ||
      width > static_cast<std::uint64_t>(INT32_MAX))
    return false;
  if (logits->ne != std::array<std::uint64_t, 4>{p->experts, t, 1, 1} ||
      x->ne != std::array<std::uint64_t, 4>{width, t, 1, 1} ||
      gate->ne != std::array<std::uint64_t, 4>{width, 1, 1, 1} ||
      ids->ne != std::array<std::uint64_t, 4>{p->used, t, 1, 1} ||
      weights->ne != std::array<std::uint64_t, 4>{p->used, t, 1, 1} ||
      shared_gate->ne != std::array<std::uint64_t, 4>{1, t, 1, 1})
    return false;
  if (MoeRouterLayout{.used = static_cast<std::int64_t>(p->used), .t = static_cast<std::int64_t>(t)}
          .ints() > INT32_MAX)
    return false;
  if (!NativePacked(*logits, 4) || !NativePacked(*x, 4) ||
      !NativePacked(*gate, gate->encoding == Encoding::kBF16 ? 2 : 4) || !NativePacked(*ids, 4) ||
      !NativePacked(*weights, 4) || !NativePacked(*shared_gate, 4))
    return false;
  if (!KnownAligned(*logits, 4) || !KnownAligned(*x, 16) ||
      !KnownAligned(*gate, gate->encoding == Encoding::kBF16 ? 8 : 16) || !KnownAligned(*ids, 4) ||
      !KnownAligned(*weights, 4) || !KnownAligned(*shared_gate, 4))
    return false;
  return true;
}
// The grouped GEMM quantizes the experts' activations to NVFP4. The forms
// past Qwen3.8's (input-scaled routing, an ungated shared expert: Llama 4)
// take it only where the checkpoint declared both expert tables W4A4 (their
// formats' fp4_inputs) and the stage's policy names it (declared_fp4_inputs,
// D-130's carve-out); elsewhere their experts stay on the format ladder's
// W4A16 products.
bool AcceptsMoeExperts(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::MoeExpertsParams>(q);
  if (!BuiltCutlass(q) ||
      (q.features & (ex::kHwFp4 | ex::kBlockScaledMma)) != (ex::kHwFp4 | ex::kBlockScaledMma) ||
      !p || !Has(q, 8) || !Has(q, 9))
    return false;
  if (p->ungated_relu2) {
    if (Has(q, 7)) return false;
  } else {
    if ((p->glu.kind != ir::GluKind::kSwiGlu && p->glu.kind != ir::GluKind::kSwiGluSoftcap &&
         p->glu.kind != ir::GluKind::kGeGluTanh) ||
        p->glu.swapped || !Has(q, 7))
      return false;
    if (p->glu.kind == ir::GluKind::kSwiGluSoftcap &&
        (!std::isfinite(p->glu.limit) || !(p->glu.limit > 0.0F) ||
         !std::isfinite(p->glu.up_limit) || !(p->glu.up_limit > 0.0F)))
      return false;
  }
  if (!Has(q, 5) && Has(q, 6)) return false;
  const auto* gate_up = Operand(q, 0);
  const auto* down = Operand(q, 1);
  if (gate_up == nullptr || down == nullptr) return false;
  if (p->ungated_relu2) {
    // Decode/verify runs W4A16 MoeGemvRelu2 + MoeGemv + MoeCombine (no FP4
    // activation quantization) whenever MoeGemvEligible holds (always <= 8
    // tokens, <= 16 for split-scale layouts, or <= 64 when avg_m <= 4.0 and
    // slots <= kMoeGemvMaxSlots); denser scale-atoms waves run W4A4 grouped MMA
    // when declared_fp4_inputs is set.
    const bool split_scales = gate_up->layout == Layout::kSplit || down->layout == Layout::kSplit;
    const auto* x = Operand(q, 2);
    const auto* ids = Operand(q, 3);
    if (x != nullptr && ids != nullptr &&
        MoeGemvEligible(static_cast<std::int64_t>(x->ne[1]), static_cast<std::int64_t>(ids->ne[0]),
                        static_cast<std::int64_t>(gate_up->ne[2]), split_scales)) {
      return true;
    }
    if (gate_up->layout != Layout::kScaleAtoms || down->layout != Layout::kScaleAtoms) return false;
  } else {
    if (gate_up->layout != Layout::kScaleAtoms || down->layout != Layout::kScaleAtoms) return false;
    if (p->glu.kind == ir::GluKind::kSwiGlu && !p->scale_input && Has(q, 6)) return true;
  }
  // Per linear: both expert tables' checkpoint declared them W4A4 (their
  // formats' fp4_inputs), and the stage's policy names it.
  return q.policy.options && std::ranges::contains(*q.policy.options, ex::kDeclaredFp4Inputs) &&
         gate_up->params.fp4_inputs && down->params.fp4_inputs;
}
bool AcceptsMxfp8MoeExperts(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::MoeExpertsParams>(q);
  if (!Built(q) || !p || Has(q, 7) || Has(q, 8) || Has(q, 9)) return false;
  if (!p->ungated_relu2) {
    if ((p->glu.kind != ir::GluKind::kSwiGlu && p->glu.kind != ir::GluKind::kSwiGluSoftcap &&
         p->glu.kind != ir::GluKind::kGeGluTanh) ||
        p->glu.swapped)
      return false;
    if (p->glu.kind == ir::GluKind::kSwiGluSoftcap &&
        (!std::isfinite(p->glu.limit) || !(p->glu.limit > 0.0F) ||
         !std::isfinite(p->glu.up_limit) || !(p->glu.up_limit > 0.0F)))
      return false;
  }
  if (!Has(q, 5) && Has(q, 6)) return false;
  const auto* gate_up = Operand(q, 0);
  const auto* down = Operand(q, 1);
  const auto* x = Operand(q, 2);
  const auto* ids = Operand(q, 3);
  const auto* weights = Operand(q, 4);
  const auto* shared = Operand(q, 5);
  const auto* shared_gate = Operand(q, 6);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!gate_up || !down || !x || !ids || !weights || !out) return false;
  if (gate_up->binding.source == ex::OperandSource::kState ||
      (gate_up->binding.source == ex::OperandSource::kWholeWeight &&
       !gate_up->binding.stored.expert_array) ||
      down->binding.source == ex::OperandSource::kState ||
      (down->binding.source == ex::OperandSource::kWholeWeight &&
       !down->binding.stored.expert_array))
    return false;
  const std::uint64_t k = gate_up->ne[0];
  const std::uint64_t f = p->hidden;
  const std::uint64_t gate_up_rows = p->ungated_relu2 ? f : 2 * f;
  const std::uint64_t experts = gate_up->ne[2];
  const std::uint64_t used = ids->ne[0];
  const std::uint64_t tokens = ids->ne[1];
  if (k == 0 || k % 32 != 0 || k > static_cast<std::uint64_t>(INT32_MAX) || f == 0 || f % 32 != 0 ||
      gate_up_rows > static_cast<std::uint64_t>(INT32_MAX) || gate_up->ne[1] != gate_up_rows ||
      gate_up->ne[3] != 1 || down->ne != std::array<std::uint64_t, 4>{f, k, experts, 1} ||
      experts == 0 || experts > static_cast<std::uint64_t>(INT32_MAX) || used == 0 || tokens == 0 ||
      ids->ne[2] != 1 || ids->ne[3] != 1 ||
      x->ne != std::array<std::uint64_t, 4>{k, tokens, 1, 1} ||
      weights->ne != std::array<std::uint64_t, 4>{used, tokens, 1, 1} ||
      out->ne != std::array<std::uint64_t, 4>{k, tokens, 1, 1})
    return false;
  if (shared != nullptr &&
      (shared->encoding != Encoding::kF32 || shared->layout != Layout::kDense ||
       shared->ne != std::array<std::uint64_t, 4>{k, tokens, 1, 1}))
    return false;
  if (shared_gate != nullptr &&
      (shared_gate->encoding != Encoding::kF32 || shared_gate->layout != Layout::kDense ||
       shared_gate->ne != std::array<std::uint64_t, 4>{1, tokens, 1, 1}))
    return false;
  if ((gate_up->layout == Layout::kScaleAtoms && k % 128 != 0) ||
      (down->layout == Layout::kScaleAtoms && f % 128 != 0))
    return false;
  if ((x->memory && (!PackedOf(x, 4) || !KnownAligned(*x, 16))) ||
      (out->memory && (!PackedOf(out, 4) || !KnownAligned(*out, 16))) ||
      !ExpertIdsReadable(*ids, used, tokens))
    return false;
  if (tokens <= static_cast<std::uint64_t>(kMxfp8MoeGemvMaxTokens)) {
    return used <= (tokens > 1 ? 1024ULL : 65535ULL) / tokens;
  }
  return BuiltCutlass(q) &&
         (q.features & (ex::kFp8Mma | ex::kBlockScaledMma)) ==
             (ex::kFp8Mma | ex::kBlockScaledMma) &&
         q.policy.options && std::ranges::contains(*q.policy.options, ex::kDeclaredFp8Inputs) &&
         k % 128 == 0 && f % 128 == 0;
}
bool AcceptsMxfp8Experts(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!BuiltCutlass(q) ||
      (q.features & (ex::kFp8Mma | ex::kBlockScaledMma)) != (ex::kFp8Mma | ex::kBlockScaledMma) ||
      !p || p->arithmetic != ir::ProductArithmetic::kMxfp8F32 ||
      p->hint != ir::ProductHint::kNone || !q.policy.options ||
      !std::ranges::contains(*q.policy.options, ex::kDeclaredFp8Inputs) || !w || !x || !ids || !out)
    return false;
  if (w->binding.source == ex::OperandSource::kState ||
      (w->binding.source == ex::OperandSource::kWholeWeight && !w->binding.stored.expert_array))
    return false;
  const std::uint64_t k = w->ne[0];
  const std::uint64_t n = w->ne[1];
  const std::uint64_t experts = w->ne[2];
  const std::uint64_t used = ids->ne[0];
  const std::uint64_t tokens = ids->ne[1];
  if (k == 0 || k % 128 != 0 || n == 0 || n % 4 != 0 || experts == 0 ||
      experts > static_cast<std::uint64_t>(INT32_MAX) || w->ne[3] != 1 || used == 0 ||
      tokens <= static_cast<std::uint64_t>(kMxfp8VecWaveColumns) || ids->ne[2] != 1 ||
      ids->ne[3] != 1 || x->ne[0] != k || (x->ne[1] != 1 && x->ne[1] != used) ||
      x->ne[2] != tokens || x->ne[3] != 1 ||
      out->ne != std::array<std::uint64_t, 4>{n, used, tokens, 1})
    return false;
  if ((x->memory && (!PackedOf(x, 4) || !KnownAligned(*x, 16))) ||
      (out->memory && (!PackedOf(out, 4) || !KnownAligned(*out, 16))) ||
      !ExpertIdsReadable(*ids, used, tokens))
    return false;
  return true;
}
bool AcceptsMxfp8ExpertsGemv(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) ||
      (p && (p->arithmetic != ir::ProductArithmetic::kImplementation ||
             p->hint != ir::ProductHint::kNone)) ||
      !w || !x || !ids || !out)
    return false;
  if (w->binding.source == ex::OperandSource::kState ||
      (w->binding.source == ex::OperandSource::kWholeWeight && !w->binding.stored.expert_array))
    return false;
  const std::uint64_t k = w->ne[0];
  const std::uint64_t n = w->ne[1];
  const std::uint64_t experts = w->ne[2];
  const std::uint64_t used = ids->ne[0];
  const std::uint64_t tokens = ids->ne[1];
  if (k == 0 || k % 32 != 0 || (w->layout == Layout::kScaleAtoms && k % 128 != 0) ||
      k > static_cast<std::uint64_t>(INT32_MAX) || n == 0 ||
      n > static_cast<std::uint64_t>(INT32_MAX) || experts == 0 ||
      experts > static_cast<std::uint64_t>(INT32_MAX) || w->ne[3] != 1 || used == 0 ||
      tokens == 0 || tokens > static_cast<std::uint64_t>(kMxfp8MoeGemvMaxTokens) ||
      used > (tokens > 1 ? 1024ULL : 65535ULL) / tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
      x->ne[0] != k || (x->ne[1] != 1 && x->ne[1] != used) || x->ne[2] != tokens || x->ne[3] != 1 ||
      out->ne != std::array<std::uint64_t, 4>{n, used, tokens, 1})
    return false;
  if ((x->memory && (!PackedOf(x, 4) || !KnownAligned(*x, 16))) ||
      (out->memory && (!PackedOf(out, 4) || !KnownAligned(*out, 4))) ||
      !ExpertIdsReadable(*ids, used, tokens))
    return false;
  return true;
}
bool AcceptsMoeGlu(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::GluParams>(q);
  if (!Built(q) || !p || (p->kind != ir::GluKind::kSwiGlu && p->kind != ir::GluKind::kRelu2) ||
      p->swapped || p->limit != 0.0F)
    return false;
  if (q.operands.size() != 6) return false;
  const auto* gate = Operand(q, 0);
  const auto* up = Operand(q, 1);
  const auto* ids = Operand(q, 2);
  const auto* gate_scale = Operand(q, 3);
  const auto* up_scale = Operand(q, 4);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!gate || !up || !ids || !gate_scale || !up_scale || !out) return false;
  const bool bf16_out = p->kind == ir::GluKind::kRelu2 && out->encoding == Encoding::kBF16;
  if (gate->encoding != Encoding::kF32 || gate->layout != Layout::kDense ||
      up->encoding != Encoding::kF32 || up->layout != Layout::kDense ||
      gate_scale->encoding != Encoding::kF32 || gate_scale->layout != Layout::kDense ||
      up_scale->encoding != Encoding::kF32 || up_scale->layout != Layout::kDense ||
      (!bf16_out && out->encoding != Encoding::kF32) || out->layout != Layout::kDense)
    return false;
  const std::uint64_t n = gate->ne[0];
  const std::uint64_t used = gate->ne[1];
  const std::uint64_t t = gate->ne[2];
  const std::uint64_t experts = gate_scale->ne[0];
  if (n == 0 || n % 4 != 0 || used == 0 || t == 0 || experts == 0 ||
      experts > static_cast<std::uint64_t>(INT32_MAX))
    return false;
  std::uint64_t words = 0;
  std::uint64_t elements = 0;
  if (__builtin_mul_overflow(n / 4, used, &words) || __builtin_mul_overflow(words, t, &elements) ||
      elements > static_cast<std::uint64_t>(INT32_MAX))
    return false;
  if (gate->ne != std::array<std::uint64_t, 4>{n, used, t, 1} || up->ne != gate->ne ||
      out->ne != gate->ne || gate_scale->ne != std::array<std::uint64_t, 4>{experts, 1, 1, 1} ||
      up_scale->ne != gate_scale->ne)
    return false;
  if (!NativePacked(*gate, 4) || !NativePacked(*up, 4) || !NativePacked(*gate_scale, 4) ||
      !NativePacked(*up_scale, 4) || !NativePacked(*out, bf16_out ? 2 : 4))
    return false;
  if (!KnownAligned(*gate, 16) || !KnownAligned(*up, 16) ||
      !KnownAligned(*out, bf16_out ? 8 : 16) || !KnownAligned(*gate_scale, 4) ||
      !KnownAligned(*up_scale, 4))
    return false;
  if (!ExpertIdsReadable(*ids, used, t)) return false;
  return true;
}
std::uint64_t MaxVecQRows(const ex::CapabilityQuery& q) {
  return std::min<std::uint64_t>(static_cast<std::uint64_t>(kVecQMaxTokens), VectorRows(q));
}
// llmp.vecq: decode's quantized products (up to kVecQTokens tokens), of a
// type it has a kernel for.
bool VecQ(const ex::CapabilityQuery& q) {
  const ex::OperandFormat* w = Operand(q, 0);
  if (w == nullptr) return false;
  const format::EncodingInfo& info = format::Info(w->encoding);
  return Built(q) && info.ggml.has_value() && VecQType(static_cast<ggml_type>(info.ggml->type)) &&
         q.k % 32 == 0;
}
bool AcceptsGroupedVecQ(const ex::CapabilityQuery& q) {
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* out = Operand(q, kOut);
  const auto p = ParamsOf<ir::ProductParams>(q);
  if (!Built(q) || !w || !x || !out || !p || q.operands.size() != 3 ||
      p->accumulate != ir::Accumulate::kDefault || p->hint != ir::ProductHint::kNone)
    return false;
  const auto& info = format::Info(w->encoding);
  if (!info.ggml || !VecQType(static_cast<ggml_type>(info.ggml->type))) return false;
  const auto k = w->ne[0];
  const auto n = w->ne[1];
  const auto groups = w->ne[2];
  const auto tokens = x->ne[2];
  constexpr std::uint64_t limit = INT32_MAX;
  const auto block = info.ggml->block_elements;
  const auto bytes = info.ggml->block_bytes;
  if (k == 0 || k > limit - 511 || k % 32 != 0 || k % block != 0 || n == 0 || n > limit ||
      groups < 2 || groups > 256 || tokens == 0 || tokens > MaxVecQRows(q) || w->ne[3] != 1 ||
      x->ne != std::array<std::uint64_t, 4>{k, groups, tokens, 1} ||
      out->ne != std::array<std::uint64_t, 4>{n, groups, tokens, 1} ||
      n > limit / (k / block) / groups || !w->memory || !x->memory || !out->memory)
    return false;
  // The lowering reads the weight's own bytes: either a whole stored 2D table
  // of one data part reshaped into the groups, or a whole stored 3D tensor
  // [K, N, G] of one data part (e.g. absorbed MLA w_kb / w_vb). Known for a
  // graph's node; a descriptor-only query (a matcher's) is decided again when
  // its node is selected.
  if (w->binding.source == ex::OperandSource::kOther ||
      w->binding.source == ex::OperandSource::kState)
    return false;
  if (w->binding.source == ex::OperandSource::kWholeWeight) {
    const auto& stored = w->binding.stored;
    if (stored.expert_array || (stored.rank != 2 && stored.rank != 3) || stored.stacked != 1)
      return false;
    format::TensorFormat table{};
    table.encoding = w->encoding;
    table.params = w->params;
    table.layout = w->layout;
    table.shape = stored.rank == 3 ? format::Shape{.ne = {k, n, groups, 1}, .rank = 3}
                                   : format::Shape{.ne = {k, n * groups, 1, 1}, .rank = 2};
    const auto parts = format::PartsOf(table);
    if (!parts || parts->size() != 1 || (*parts)[0].role != format::PartRole::kData) return false;
  }
  const auto packed = [](const ex::OperandFormat& operand, std::uint64_t unit,
                         std::uint64_t inner) {
    if (operand.memory->view_offset != 0 || operand.memory->nb[0] != unit) return false;
    std::uint64_t stride = unit * inner;
    for (std::size_t axis = 1; axis < 4; ++axis) {
      if (operand.memory->nb[axis] != stride ||
          __builtin_mul_overflow(stride, operand.ne[axis], &stride))
        return false;
    }
    return true;
  };
  const auto strided_f32 = [](const ex::OperandFormat& operand, std::uint64_t inner) {
    return operand.memory->view_offset == 0 && operand.memory->nb[0] == sizeof(float) &&
           operand.memory->nb[1] % sizeof(float) == 0 &&
           operand.memory->nb[2] % sizeof(float) == 0 &&
           operand.memory->nb[1] >= sizeof(float) * inner && KnownAligned(operand, sizeof(float));
  };
  return packed(*w, bytes, k / block) && strided_f32(*x, k) && packed(*out, sizeof(float), n);
}

bool VecQGluFormula(const ex::CapabilityQuery& q) {
  std::optional<ir::GluParams> glu;
  if (q.op == ir::Fused(FusedKind::kMatMulGlu)) {
    glu = ParamsOf<ir::GluParams>(q);
  } else if (q.op == ir::Fused(FusedKind::kMatMulIdGlu)) {
    const auto p = ParamsOf<ir::MoeExpertsParams>(q);
    if (p && !p->stacked_gate_up && !p->expert_scales) glu = p->glu;
  } else {
    return true;
  }
  return glu && !glu->swapped && std::isfinite(glu->limit) &&
         (((glu->kind == ir::GluKind::kSwiGluClamp || glu->kind == ir::GluKind::kSwiGluOai) &&
           glu->limit > 0.0F) ||
          ((glu->kind == ir::GluKind::kSwiGlu || glu->kind == ir::GluKind::kGeGluTanh) &&
           glu->limit == 0.0F));
}

// What the kernel computes; which of it and GGML's MMVQ runs a shape is
// measured rank data (measured_ranks.h). Dense products hand off to tensor-core
// ggml.mul_mat.mmq outside the MMVQ row band (Routed(q), up to 8 rows on GB10;
// routed experts in AcceptsVecQRouted use up to kVecQMaxRoutedTokens = 32).
bool AcceptsVecQ(const ex::CapabilityQuery& q) {
  return VecQ(q) && VecQGluFormula(q) &&
         (Routed(q) || ex::HasMeasuredWinner(q, "llmp.vecq.dense")) && q.rows >= 1 &&
         q.rows <= MaxVecQRows(q);
}
// Routed: its (token, slot) pairs within the kernel's 256 (up to 32 tokens for
// C4 speculative verify parity with C1/C2).
// The primitive accepts one broadcast input slot or one for each selected
// expert. Intermediate repeating-slot counts require the ordinary fallback.
bool AcceptsVecQRouted(const ex::CapabilityQuery& q) {
  const bool glu = q.op == ir::Fused(FusedKind::kMatMulIdGlu);
  const bool add = q.op == ir::Fused(FusedKind::kMatMulIdAdd);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, glu ? 2 : 1);
  const auto* ids = Operand(q, glu ? 3 : 2);
  const std::uint64_t max_routed_rows =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(kVecQMaxRoutedTokens), VectorRows(q));
  if (!VecQ(q) || !VecQGluFormula(q) || !w || !x || !ids || q.rows < 1 ||
      q.rows > max_routed_rows || ids->ne[0] < 1 || ids->ne[0] > 256 / q.rows ||
      ids->ne[1] != q.rows || ids->ne[2] != 1 || ids->ne[3] != 1 || x->ne[0] != q.k ||
      x->ne[3] != 1)
    return false;
  if (glu) {
    if (x->ne[1] != q.rows || x->ne[2] != 1) return false;
    // Measured on GB10 (F4c, f4c-mrun3): VecQ's fused GLU on MXFP4 and VecQ's
    // kBias=true epilogue lose to unfused VecQ (+AddId) on occupancy; only
    // unbiased non-MXFP4 routed GLU wins in VecQ (+8.7% to +11.3% on Q4_K).
    if (w->encoding == Encoding::kMxfp4 || Operand(q, 4) != nullptr || Operand(q, 5) != nullptr) {
      return false;
    }
    return true;
  }
  if (add) {
    // Measured on GB10 (F4c, f4c-mrun3): VecQ kBias=true loses to
    // VecQ(kBias=false) + AddId; bias-only fusion wins in ggml.mul_mat_id_add.mmvq_fused.
    return false;
  }
  return (x->ne[1] == 1 || x->ne[1] == ids->ne[0]) && x->ne[2] == q.rows;
}
// validate_ext.cc CheckGetRowsExt: GGML's decoder has no NVFP4 or
// multipart split case. Do not let this generic native rung preempt an
// actually supported selected-source decoder.
bool AcceptsGetRowsExt(const ex::CapabilityQuery& q) {
  const auto* rows = Operand(q, 0);
  const auto* ids = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || rows == nullptr || ids == nullptr || out == nullptr ||
      ids->encoding != Encoding::kI32 || ids->layout != Layout::kDense ||
      out->layout != Layout::kDense)
    return false;
  for (const auto* operand : {rows, ids, out})
    if (std::ranges::find(operand->ne, 0) != operand->ne.end()) return false;
  if (ids->ne[0] > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
      ids->ne[1] > std::numeric_limits<std::uint32_t>::max() / ids->ne[2])
    return false;
  const bool quantized = rows->layout == Layout::kGgmlBlocks &&
                         std::ranges::find(kQuantized, rows->encoding) != kQuantized.end();
  const auto step = (rows->encoding == Encoding::kIQ4_NL || rows->encoding == Encoding::kMxfp4)
                        ? std::uint64_t{256}
                        : format::Info(rows->encoding).block_elements;
  const bool integers = rows->encoding == Encoding::kI32 && rows->layout == Layout::kDense &&
                        out->encoding == Encoding::kI32;
  return ((quantized && out->encoding == Encoding::kF32 && step > 0 && rows->ne[0] % step == 0) ||
          integers) &&
         rows->ne[2] == ids->ne[1] && rows->ne[3] == ids->ne[2] && ids->ne[3] == 1 &&
         out->ne[0] == rows->ne[0] && out->ne[1] == ids->ne[0] && out->ne[2] == ids->ne[1] &&
         out->ne[3] == ids->ne[2];
}
// Packed F32 or BF16 (SpatialPackedF32's bounds at the element's size).
bool SpatialPacked(const ex::OperandFormat* operand) {
  if (operand == nullptr || operand->layout != Layout::kDense || !operand->memory ||
      (operand->encoding != Encoding::kF32 && operand->encoding != Encoding::kBF16))
    return false;
  std::uint64_t bytes = operand->encoding == Encoding::kF32 ? 4 : 2;
  for (std::size_t d = 0; d < 4; ++d) {
    if (operand->ne[d] == 0 || operand->memory->nb[d] != bytes ||
        __builtin_mul_overflow(bytes, operand->ne[d], &bytes) ||
        bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) - 256)
      return false;
  }
  return true;
}
bool SpatialPackedF32(const ex::OperandFormat* operand) {
  if (operand == nullptr || operand->encoding != Encoding::kF32 ||
      operand->layout != Layout::kDense || !operand->memory)
    return false;
  std::uint64_t bytes = 4;
  for (std::size_t d = 0; d < 4; ++d) {
    if (operand->ne[d] == 0 || operand->memory->nb[d] != bytes ||
        __builtin_mul_overflow(bytes, operand->ne[d], &bytes) ||
        bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) - 256)
      return false;
  }
  return true;
}
bool SpatialPackedFloat(const ex::OperandFormat* operand) {
  if (operand == nullptr || operand->layout != Layout::kDense || !operand->memory ||
      (operand->encoding != Encoding::kF32 && operand->encoding != Encoding::kBF16))
    return false;
  const std::uint64_t size = operand->encoding == Encoding::kF32 ? 4 : 2;
  std::uint64_t bytes = size;
  for (std::size_t d = 0; d < 4; ++d) {
    if (operand->ne[d] == 0 || operand->memory->nb[d] != bytes ||
        __builtin_mul_overflow(bytes, operand->ne[d], &bytes))
      return false;
  }
  return bytes <= static_cast<std::uint64_t>(INT32_MAX) - 256;
}
bool AcceptsSpatialConv(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::Conv2dParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* b = Operand(q, 2);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->stride != 1 || p->dilation != 1 || p->padding > 1 ||
      !SpatialPackedF32(w) || !SpatialPackedF32(x) || !SpatialPackedF32(b) || !SpatialPackedF32(o))
    return false;
  return (w->ne[0] == 1 || w->ne[0] == 3) && w->ne[1] == w->ne[0] && w->ne[2] == x->ne[2] &&
         b->ne == ir::ShapeOf({w->ne[3]}).ne &&
         x->ne[0] + (std::uint64_t{2} * p->padding) >= w->ne[0] &&
         x->ne[1] + (std::uint64_t{2} * p->padding) >= w->ne[1] &&
         o->ne == ir::ShapeOf({x->ne[0] + (std::uint64_t{2} * p->padding) - w->ne[0] + 1,
                               x->ne[1] + (std::uint64_t{2} * p->padding) - w->ne[1] + 1, w->ne[3],
                               x->ne[3]})
                      .ne;
}
bool AcceptsSpatialConvStrided(const ex::CapabilityQuery& q) {
  // Preserve every source-format/geometry case already owned by the direct,
  // tiled and pointwise F32 implementations. This entry is a genuine fallback.
  if (AcceptsSpatialConv(q)) return false;
  const auto p = ParamsOf<ir::Conv2dParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* b = Operand(q, 2);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->stride == 0 || p->dilation == 0 ||
      p->stride > static_cast<std::uint64_t>(INT32_MAX) ||
      p->padding > static_cast<std::uint64_t>(INT32_MAX) ||
      p->dilation > static_cast<std::uint64_t>(INT32_MAX) || w == nullptr ||
      w->layout != Layout::kDense || !w->memory ||
      (w->encoding != Encoding::kF32 && w->encoding != Encoding::kBF16) || !SpatialPackedF32(x) ||
      !SpatialPackedFloat(b) || !SpatialPackedF32(o) || w->ne[0] == 0 || w->ne[1] == 0 ||
      w->ne[2] != x->ne[2] || w->ne[3] == 0 || b->ne != ir::ShapeOf({w->ne[3]}).ne)
    return false;
  const std::uint64_t elem = w->encoding == Encoding::kBF16 ? 2 : 4;
  if (w->memory->nb[0] != elem ||
      std::ranges::any_of(w->memory->nb, [elem](auto n) { return n % elem != 0; }))
    return false;
  std::uint64_t pw = 0;
  std::uint64_t ph = 0;
  std::uint64_t kw = 0;
  std::uint64_t kh = 0;
  if (__builtin_mul_overflow(p->padding, std::uint64_t{2}, &pw) ||
      __builtin_mul_overflow(p->padding, std::uint64_t{2}, &ph) ||
      __builtin_add_overflow(x->ne[0], pw, &pw) || __builtin_add_overflow(x->ne[1], ph, &ph) ||
      __builtin_mul_overflow(w->ne[0] - 1, p->dilation, &kw) ||
      __builtin_add_overflow(kw, std::uint64_t{1}, &kw) ||
      __builtin_mul_overflow(w->ne[1] - 1, p->dilation, &kh) ||
      __builtin_add_overflow(kh, std::uint64_t{1}, &kh) || pw < kw || ph < kh)
    return false;
  const std::array<std::uint64_t, 4> expected{((pw - kw) / p->stride) + 1,
                                              ((ph - kh) / p->stride) + 1, w->ne[3], x->ne[3]};
  std::uint64_t elements = 1;
  for (const std::uint64_t extent : expected) {
    if (__builtin_mul_overflow(elements, extent, &elements) ||
        elements > static_cast<std::uint64_t>(INT32_MAX) / sizeof(float))
      return false;
  }
  std::uint64_t max_x = 0;
  std::uint64_t max_y = 0;
  if (__builtin_mul_overflow(expected[0] - 1, p->stride, &max_x) ||
      __builtin_mul_overflow(expected[1] - 1, p->stride, &max_y) ||
      __builtin_add_overflow(max_x, kw - 1, &max_x) ||
      __builtin_add_overflow(max_y, kh - 1, &max_y))
    return false;
  return o->ne == expected;
}
bool AcceptsSpatialTiled(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::Conv2dParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* b = Operand(q, 2);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !w || !x || !b || !o || p->stride != 1 || p->dilation != 1 ||
      p->padding != 1 || w->ne[0] != 3 || w->ne[1] != 3 || w->ne[2] != x->ne[2] ||
      b->ne != ir::ShapeOf({w->ne[3]}).ne || !SpatialPackedF32(x) || !SpatialPackedF32(o) ||
      o->ne != ir::ShapeOf({x->ne[0], x->ne[1], w->ne[3], x->ne[3]}).ne)
    return false;
  const bool bf16_params = w->encoding == Encoding::kBF16 || b->encoding == Encoding::kBF16;
  if (bf16_params) {
    if (!SpatialPackedFloat(w) || !SpatialPackedFloat(b) ||
        (w->encoding != Encoding::kF32 && w->encoding != Encoding::kBF16) ||
        (b->encoding != Encoding::kF32 && b->encoding != Encoding::kBF16))
      return false;
    // BF16 weights/bias run on the SM80+ implicit BF16-MMA 3x3 kernel directly.
    if ((q.features & ex::kBf16Mma) == 0U || w->ne[2] < 16 || (w->ne[2] % 16) != 0 ||
        x->ne[0] < 2 || (x->ne[0] % 2) != 0 || w->ne[3] == 0 || x->ne[1] == 0 || x->ne[3] == 0 ||
        w->ne[2] > static_cast<std::uint64_t>(INT32_MAX) / 9 || w->ne[3] > INT32_MAX ||
        x->ne[0] > INT32_MAX || x->ne[1] > INT32_MAX || !KnownAligned(*x, 8) ||
        !KnownAligned(*o, 16))
      return false;
    const auto round = [](std::uint64_t n) { return (n + 255) & ~std::uint64_t{255}; };
    const auto w_krsc_bytes = round(w->ne[3] * w->ne[2] * std::uint64_t{9} * sizeof(std::uint16_t));
    return w_krsc_bytes <= kConv2dTileBudget;
  }
  if (!AcceptsSpatialConv(q)) return false;
  // SpatialPackedF32 already bounded the complete packed source/output spans.
  const auto round = [](std::uint64_t n) { return (n + 255) & ~std::uint64_t{255}; };
  const auto k = 9 * w->ne[2];
  if (k > static_cast<std::uint64_t>(INT32_MAX) ||
      round(4 * x->ne[0] * k) + (2 * round(4 * x->ne[0] * w->ne[3])) > kConv2dTileBudget)
    return false;
  // On the GB10, one image whose shape lies within the measured envelope:
  // at least 32 x 32 pixels, 64 input and 4 output channels (slice IMGB
  // screened from 64 x 64 up: the exact 1024² shape list it replaced left
  // the 512² decoder on the direct convolution, 250-290 ms a call against
  // the tiled GEMM's few ms; NORMW-7 measured the 512² decoder's 32 x 32
  // 1,152-channel convolutions, 46 ms a call direct, 0.46 s an image).
  // Smaller convolutions and other devices take it where tuned (unmeasured).
  if ((q.features & ex::kF16Mma) != 0U && x->ne[3] == 1 && x->ne[0] * x->ne[1] >= 1024 &&
      w->ne[2] >= 64 && w->ne[3] >= 4)
    return true;
  // Preserve the existing explicit owned-tuning path for diagnostic or later
  // qualification shapes; it still passes every physical check above.
  return std::ranges::any_of(q.tuned, [&](const ex::TunedShape& t) {
    return t.implementation == kConv2dTiledF32 && t.rows == q.rows && t.k == q.k && t.n == q.n &&
           (!t.output_encoding || *t.output_encoding == Encoding::kF32);
  });
}
// fused.dup_up_add's (x [2W, 2H, Co, 1], shortcut [W, H, Ci, 1]): packed
// F32, the repeats whole, an int element count (CheckDupUpAdd's bounds).
bool AcceptsDupUpAdd(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::DupUpParams>(q);
  const auto* x = Operand(q, 0);
  const auto* sc = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->factor_t < 1 || p->factor_t > 2 || !SpatialPackedF32(x) ||
      !SpatialPackedF32(sc) || !SpatialPackedF32(out) || x->ne != out->ne || x->ne[3] != 1 ||
      sc->ne[3] != 1 || sc->ne[0] == 0 || sc->ne[1] == 0 || sc->ne[2] == 0 ||
      x->ne[0] != 2 * sc->ne[0] || x->ne[1] != 2 * sc->ne[1] || x->ne[2] == 0 ||
      (x->ne[2] * p->factor_t * 4) % sc->ne[2] != 0)
    return false;
  return x->ne[0] * x->ne[1] * x->ne[2] <=
         static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
}
bool AcceptsRelativeWindowAttn(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RelativeWindowAttnParams>(q);
  const auto* qr = Operand(q, 0);
  const auto* kr = Operand(q, 1);
  const auto* vr = Operand(q, 2);
  const auto* rr = Operand(q, 3);
  const auto* out = Operand(q, ex::kOutputOperand);
  constexpr auto kMax = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  return Built(q) && p && p->window >= 1 && std::isfinite(p->softcap) && p->softcap >= 0.0f &&
         SpatialPackedF32(qr) && SpatialPackedF32(kr) && SpatialPackedF32(vr) &&
         SpatialPackedF32(rr) && SpatialPackedF32(out) && qr->ne == kr->ne && qr->ne == vr->ne &&
         qr->ne == out->ne && qr->ne[0] > 0 && qr->ne[1] > 0 && qr->ne[2] > 0 && qr->ne[3] == 1 &&
         rr->ne[0] == qr->ne[0] && rr->ne[1] > p->window && rr->ne[2] == qr->ne[2] &&
         rr->ne[3] == 1 && qr->ne[0] <= kMax && qr->ne[1] <= kMax && qr->ne[2] <= kMax &&
         rr->ne[1] <= kMax;
}
// llmp.image.conv1x1's: a 1x1 kernel without padding over packed F32 of one
// image, its pixels, channels and outputs ints (CheckConv1x1's bounds).
bool AcceptsConv1x1(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::Conv2dParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* b = Operand(q, 2);
  const auto* o = Operand(q, ex::kOutputOperand);
  constexpr auto kMax = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  if (!Built(q) || !p || !w || !x || !b || !o || p->stride != 1 || p->dilation != 1 ||
      p->padding != 0 || w->ne[0] != 1 || w->ne[1] != 1 || w->ne[2] != x->ne[2] ||
      b->ne != ir::ShapeOf({w->ne[3]}).ne || !SpatialPackedF32(x) || !SpatialPackedF32(o) ||
      !SpatialPackedFloat(w) || !SpatialPackedFloat(b) ||
      (w->encoding != Encoding::kF32 && w->encoding != Encoding::kBF16) ||
      (b->encoding != Encoding::kF32 && b->encoding != Encoding::kBF16) || x->ne[3] != 1 ||
      o->ne != ir::ShapeOf({x->ne[0], x->ne[1], w->ne[3], 1}).ne)
    return false;
  return x->ne[0] * x->ne[1] <= kMax && w->ne[2] <= kMax && w->ne[3] <= kMax;
}
bool AcceptsGatedSplit(const ex::CapabilityQuery& q) { return AcceptsSplitRows(q, true); }
// fused.gated_residual_modulate_split's: the gated residual's operands and
// sum as above, the modulation's two vectors and its packed result.
bool AcceptsGatedModulateSplit(const ex::CapabilityQuery& q) {
  if (!AcceptsSplitRows(q, true)) return false;
  const auto* x = Operand(q, 0);
  const auto* modulated = Operand(q, ex::kOutputOperand + 1);
  const auto* sum = Operand(q, ex::kOutputOperand);
  // A BF16 sum only where the pass keeps the row (CheckGatedResidualModulateSplit).
  if (modulated == nullptr || modulated->ne != x->ne ||
      !PackedOf(modulated, modulated->encoding == Encoding::kF32 ? 4 : 2) ||
      (sum->encoding == Encoding::kBF16 && x->ne[0] > 8192))
    return false;
  for (std::uint8_t i = 4; i < 6; ++i) {
    const auto* v = Operand(q, i);
    if (v == nullptr || !PackedOf(v, 4) || v->ne != ir::ShapeOf({x->ne[0]}).ne) return false;
  }
  return true;
}
bool AcceptsSpatialUp(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::UpsampleParams>(q);
  const auto* x = Operand(q, 0);
  const auto* o = Operand(q, ex::kOutputOperand);
  return Built(q) && p && p->factor == 2 && SpatialPackedF32(x) && SpatialPackedF32(o) &&
         // upscale_f32 converts every output coordinate to float before dividing.
         // Keep all axis indices exactly representable, including unchanged C/N.
         std::ranges::all_of(o->ne, [](auto axis) { return axis <= (1ULL << 24U); }) &&
         o->ne == ir::ShapeOf({2 * x->ne[0], 2 * x->ne[1], x->ne[2], x->ne[3]}).ne;
}
// ---------------------------------------------------------------- media (I1)
// Whether an operand's known strides are those of a packed tensor (none
// known: a hypothetical query, which the lowering's checks settle).
bool MediaPacked(const ex::OperandFormat* operand) {
  if (operand == nullptr) return false;
  if (!operand->memory) return true;
  std::uint64_t bytes = (format::Info(operand->encoding).element_bits / 8U);
  for (std::size_t d = 0; d < 4; ++d) {
    if (operand->memory->nb[d] != bytes || __builtin_mul_overflow(bytes, operand->ne[d], &bytes))
      return false;
  }
  return true;
}
bool MediaInt(const ex::OperandFormat* operand) {
  return operand != nullptr && std::ranges::all_of(operand->ne, [](auto v) {
           return v > 0 && v <= static_cast<std::uint64_t>(INT32_MAX);
         });
}
bool MediaWeight(const ex::OperandFormat* w) {
  return MediaInt(w) && w->layout == Layout::kDense &&
         (w->encoding == Encoding::kF32 || w->encoding == Encoding::kF16 ||
          w->encoding == Encoding::kBF16) &&
         (!w->memory || w->memory->nb[0] == (format::Info(w->encoding).element_bits / 8U));
}
// ggml.pad: zeros (+0, as pad_f32 writes) over F32, its grid's y and z.
bool AcceptsPadZero(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::PadParams>(q);
  const auto* x = Operand(q, 0);
  const auto* o = Operand(q, ex::kOutputOperand);
  return Built(q) && p && p->mode == ir::PadMode::kConstant &&
         std::bit_cast<std::uint32_t>(p->value) == 0 && MediaInt(x) && MediaInt(o) &&
         MediaPacked(o) && (!x->memory || x->memory->nb[0] == 4) && o->ne[1] <= 65535 &&
         o->ne[2] * o->ne[3] <= 65535 &&
         o->ne[0] * o->ne[1] * o->ne[2] * o->ne[3] <= static_cast<std::uint64_t>(INT32_MAX);
}
// ggml.pad_reflect_1d: a reflection of axis 0 only.
bool AcceptsPadReflect(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::PadParams>(q);
  const auto* x = Operand(q, 0);
  const auto* o = Operand(q, ex::kOutputOperand);
  // ggml_pad_reflect_1d asserts a contiguous source.
  if (!Built(q) || !p || p->mode != ir::PadMode::kReflect || !MediaInt(x) || !MediaPacked(x) ||
      !MediaInt(o) || !MediaPacked(o))
    return false;
  for (std::size_t d = 1; d < 4; ++d)
    if (p->lo.at(d) != 0 || p->hi.at(d) != 0) return false;
  return p->lo[0] < x->ne[0] && p->hi[0] < x->ne[0] && o->ne[2] <= 65535 && o->ne[3] <= 65535 &&
         o->ne[0] * o->ne[1] * o->ne[2] * o->ne[3] <= static_cast<std::uint64_t>(INT32_MAX);
}
// llmp.conv1d.direct: a thread an output whose loop covers the group's
// channels times the taps, F = (IC/g) · K of them. Its domain is F at most
// measured_ranks.h kConv1dDirectField, the measured crossover on the GB10:
// the depthwise and small grouped ones (the codec's depthwise K 7 ran at
// 0.06 of the decomposition's time). Past it the per-tap GEMMs are faster.
bool AcceptsConv1dDirect(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::Conv1dParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->groups == 0 || p->stride == 0 || p->dilation == 0 ||
      p->stride > INT32_MAX || p->padding > INT32_MAX / 4 || p->dilation > INT32_MAX ||
      !MediaWeight(w) || !MediaInt(x) || !MediaPacked(x) || !MediaInt(o) || !MediaPacked(o) ||
      (Has(q, 2) && !MediaWeight(Operand(q, 2))))
    return false;
  const std::uint64_t field = w->ne[1] * w->ne[0];
  return (field <= kConv1dDirectField ||
          (w->ne[2] / p->groups < 16 && field <= kConv1dDirectNarrowField)) &&
         x->ne[3] == 1 && o->ne[0] * o->ne[1] * o->ne[2] <= static_cast<std::uint64_t>(INT32_MAX) &&
         x->ne[0] * x->ne[1] * x->ne[2] <= static_cast<std::uint64_t>(INT32_MAX);
}
// llmp.conv_transpose_1d: any group, int extents and index range.
bool AcceptsConvTranspose1d(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ConvTranspose1dParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->groups == 0 || p->stride == 0 || p->dilation == 0 ||
      p->stride > INT32_MAX || p->padding > INT32_MAX / 4 || p->dilation > INT32_MAX ||
      p->output_padding > INT32_MAX || !MediaWeight(w) || !MediaInt(x) || !MediaPacked(x) ||
      !MediaInt(o) || !MediaPacked(o) || (Has(q, 2) && !MediaWeight(Operand(q, 2))))
    return false;
  return x->ne[3] == 1 && o->ne[0] + (2ULL * p->padding) <= static_cast<std::uint64_t>(INT32_MAX) &&
         o->ne[0] * o->ne[1] * o->ne[2] <= static_cast<std::uint64_t>(INT32_MAX) &&
         x->ne[0] * x->ne[1] * x->ne[2] <= static_cast<std::uint64_t>(INT32_MAX);
}
// llmp.conv1d.gemm: the implicit GEMM, preferred (priority 1) over the
// direct kernel once a group has 16 inputs and 16 outputs (a quarter of its
// 64-row tile), any field (P6a-1: 0.04 to 0.8 of the direct kernel's time on
// those), within the device's measured gate (measured_ranks.h
// ConvGemmGateFor: output tiles an SM, the receptive field and the channels
// a group; elsewhere the decomposition's cuBLAS GEMMs or the direct kernel
// win, and a device without a gate keeps them); a grid's z within CUDA's.
bool AcceptsConv1dGemm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::Conv1dParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->groups == 0 || p->stride == 0 || p->dilation == 0 ||
      p->stride > INT32_MAX || p->padding > INT32_MAX / 4 || p->dilation > INT32_MAX ||
      !MediaWeight(w) || !MediaInt(x) || !MediaPacked(x) || !MediaInt(o) || !MediaPacked(o) ||
      (Has(q, 2) && !MediaWeight(Operand(q, 2))))
    return false;
  const std::uint64_t ocg = w->ne[2] / p->groups;
  const std::uint64_t tiles = ((o->ne[0] + 127) / 128) * ((ocg + 63) / 64) * x->ne[2] * p->groups;
  const std::uint64_t field = w->ne[1] * w->ne[0];
  // Large F16/BF16 dense 1D convolutions are faster via the im2col + Tensor
  // Core GEMM decomposition than the SIMT F32 ConvGemmKernel on Blackwell.
  if ((q.features & ex::kF16Mma) != 0U &&
      (w->encoding == Encoding::kF16 || w->encoding == Encoding::kBF16) && p->groups == 1 &&
      ocg >= 512 && field >= 256 && o->ne[0] * x->ne[2] >= 1024) {
    return false;
  }
  const auto gate_matches = [&](const ConvGemmGate& gate) {
    if (gate.min_tiles_per_sm != 0 && q.multiprocessors == 0) return false;
    return w->ne[1] >= std::max<std::uint64_t>(16, gate.min_group_inputs) && ocg >= 16 &&
           ocg <= gate.max_group_outputs &&
           tiles >= gate.min_tiles_per_sm * std::uint64_t{q.multiprocessors} &&
           field <= gate.max_field;
  };
  bool admitted = false;
  bool exact_arch = false;
  for (const auto& gate : kConvGemmGates) {
    if (gate.arch != q.arch) continue;
    exact_arch = true;
    if (gate_matches(gate)) {
      admitted = true;
      break;
    }
  }
  if (!exact_arch && (q.features & ex::kHwFp4) != 0U) {
    for (const auto& gate : kConvGemmGates) {
      // Measured gates for one device; a device without its own row and with
      // hardware FP4 takes the GB10 row (the only measured FP4 device).
      if (gate.arch != 121) continue;
      if (gate_matches(gate)) {
        admitted = true;
        break;
      }
    }
  } else if (!exact_arch && (q.features & ex::kF16Mma) != 0U) {
    admitted = gate_matches(kDefaultConvGemmGate);
  }
  return admitted && x->ne[3] == 1 && x->ne[2] * p->groups <= 65535 &&
         o->ne[0] * o->ne[1] * o->ne[2] <= static_cast<std::uint64_t>(INT32_MAX) &&
         x->ne[0] * x->ne[1] * x->ne[2] <= static_cast<std::uint64_t>(INT32_MAX);
}
// llmp.conv_transpose_1d.gemm: the polyphase GEMM, preferred (priority 1)
// over the gather once a group has 16 inputs and 16 outputs; K and the
// stride within its tap table, the grid's z within CUDA's bound.
bool AcceptsConvTranspose1dGemm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ConvTranspose1dParams>(q);
  const auto* w = Operand(q, 0);
  const auto* x = Operand(q, 1);
  if (!AcceptsConvTranspose1d(q) || !p || w == nullptr || x == nullptr) return false;
  return w->ne[0] <= static_cast<std::uint64_t>(kConvGemmMaxTaps) &&
         p->stride <= static_cast<std::uint64_t>(kConvGemmMaxTaps) && x->ne[1] / p->groups >= 16 &&
         w->ne[1] >= 16 && x->ne[2] * p->groups * p->stride <= 65535;
}
// llmp.lstm: a block a sequence with the step's shared state, H <= 2,048.
bool AcceptsLstm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::LstmParams>(q);
  const auto* xp = Operand(q, 0);
  const auto* w = Operand(q, 1);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->hidden == 0 || p->hidden > 2048 || !MediaInt(xp) ||
      (xp->memory && xp->memory->nb[0] != 4) || !MediaWeight(w) || !MediaInt(o) ||
      !MediaPacked(o) || Has(q, 2) != Has(q, 3))
    return false;
  for (std::uint8_t i = 2; i < 4; ++i) {
    const auto* state = Operand(q, i);
    if (state != nullptr && (state->encoding != Encoding::kF32 || state->layout != Layout::kDense ||
                             !MediaPacked(state)))
      return false;
  }
  return xp->ne[2] <= 65535 &&
         o->ne[0] * o->ne[1] * o->ne[2] <= static_cast<std::uint64_t>(INT32_MAX) &&
         xp->ne[0] * xp->ne[1] * xp->ne[2] <= static_cast<std::uint64_t>(INT32_MAX);
}
bool AcceptsInstanceNormAffine(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::InstanceNormAffineParams>(q);
  const auto* x = Operand(q, 0);
  const auto* gb = Operand(q, 1);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || !std::isfinite(p->eps) || p->eps < 0.0F || !std::isfinite(p->gamma_bias) ||
      !SpatialPackedF32(x) || !SpatialPackedF32(gb) || !SpatialPackedF32(o))
    return false;
  return x->ne == o->ne && x->ne[0] > 0 && x->ne[1] == 1 && x->ne[2] > 0 &&
         gb->ne[0] == 2 * x->ne[2] && gb->ne[1] == 1 && gb->ne[2] == 1 && gb->ne[3] == 1 &&
         x->ne[2] * x->ne[3] <= 65535 &&
         x->ne[0] * x->ne[2] * x->ne[3] <= static_cast<std::uint64_t>(INT32_MAX);
}
bool AcceptsSnakeAlpha(const ex::CapabilityQuery& q) {
  const auto* x = Operand(q, 0);
  const auto* a = Operand(q, 1);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !SpatialPackedF32(x) || !SpatialPackedF32(a) || !SpatialPackedF32(o))
    return false;
  return x->ne == o->ne && a->ne[0] == 1 && a->ne[1] == 1 && a->ne[2] == x->ne[2] &&
         a->ne[3] == 1 && x->ne[2] * x->ne[3] <= 65535 &&
         x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3] <= static_cast<std::uint64_t>(INT32_MAX);
}
bool AcceptsSnakeBeta(const ex::CapabilityQuery& q) {
  const auto* x = Operand(q, 0);
  const auto* a = Operand(q, 1);
  const auto* b = Operand(q, 2);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !SpatialPackedF32(x) || !SpatialPackedF32(a) || !SpatialPackedF32(b) ||
      !SpatialPackedF32(o))
    return false;
  return x->ne == o->ne && a->ne[0] == 1 && a->ne[1] == 1 && a->ne[2] == x->ne[2] &&
         a->ne[3] == 1 && b->ne[0] == 1 && b->ne[1] == 1 && b->ne[2] == x->ne[2] && b->ne[3] == 1 &&
         x->ne[2] * x->ne[3] <= 65535 &&
         x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3] <= static_cast<std::uint64_t>(INT32_MAX);
}
bool AcceptsWeightNorm(const ex::CapabilityQuery& q) {
  const auto* v = Operand(q, 0);
  const auto* g = Operand(q, 1);
  const auto* o = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !SpatialPackedF32(v) || !SpatialPackedF32(g) || !SpatialPackedF32(o))
    return false;
  return v->ne == o->ne && v->ne[0] > 0 && v->ne[1] > 0 && v->ne[2] == 1 && v->ne[3] == 1 &&
         g->ne[0] == 1 && g->ne[1] == v->ne[1] && g->ne[2] == 1 && g->ne[3] == 1 &&
         v->ne[1] <= 65535 && v->ne[0] * v->ne[1] <= static_cast<std::uint64_t>(INT32_MAX);
}

bool AcceptsLayerNorm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormParams>(q);
  const auto* x = Operand(q, 0);
  const auto* out = Operand(q, ex::kOutputOperand);
  return Built(q) && p && std::isfinite(p->eps) && p->eps >= 0.0F && SpatialPackedF32(x) &&
         SpatialPackedF32(out) && x->ne == out->ne && x->ne[2] <= 65535 && x->ne[3] <= 65535;
}
bool AcceptsL2Norm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::NormParams>(q);
  const auto* x = Operand(q, 0);
  const auto* out = Operand(q, ex::kOutputOperand);
  return Built(q) && p && p->eps >= 1e-18F && p->eps <= 1e18F && SpatialPackedF32(x) &&
         SpatialPackedF32(out) && x->ne == out->ne && x->ne[2] <= 65535 && x->ne[3] <= 65535;
}
// fused.spatial_channel_norm's (x [W, H, C, 1], gamma [C]): packed F32, a
// pixel a thread over a grid of 256-thread blocks (llmp_ops.h
// CheckSpatialChannelNorm's bounds).
bool AcceptsSpatialChannelNorm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::SpatialNormParams>(q);
  const auto* x = Operand(q, 0);
  const auto* gamma = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  // The L2 norm's floor bounds, as ggml.l2_norm's (validate.cc CheckL2Norm):
  // a floor below 1e-18 underflows its square.
  if (!Built(q) || !p || p->eps < 1e-18F || p->eps > 1e18F || !std::isfinite(p->scale) ||
      !SpatialPackedF32(x) || !SpatialPackedF32(out) || x->ne != out->ne || x->ne[3] != 1 ||
      gamma == nullptr || gamma->encoding != Encoding::kF32 || gamma->layout != Layout::kDense ||
      gamma->ne[0] != x->ne[2] || gamma->ne[1] != 1 || gamma->ne[2] != 1 || gamma->ne[3] != 1)
    return false;
  return x->ne[2] <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
}
bool AcceptsGroupNorm(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::GroupNormParams>(q);
  const auto* x = Operand(q, 0);
  const auto* w = Operand(q, 1);
  const auto* b = Operand(q, 2);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->groups == 0 || !std::isfinite(p->eps) || p->eps < 0.0f ||
      !SpatialPackedF32(x) || !SpatialPackedF32(out) || x->ne != out->ne ||
      (x->ne[2] % p->groups) != 0 || w == nullptr || b == nullptr ||
      w->encoding != Encoding::kF32 || b->encoding != Encoding::kF32 ||
      w->layout != Layout::kDense || b->layout != Layout::kDense ||
      w->ne != ir::ShapeOf({x->ne[2]}).ne || b->ne != ir::ShapeOf({x->ne[2]}).ne)
    return false;
  return x->ne[2] <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) &&
         static_cast<std::uint64_t>(p->groups) * x->ne[3] <= 65535ULL;
}
// fused.rms_norm_mul_rope_sections' (CheckNormRopeSections' bounds):
// packed F32 heads [D, heads, rows] (D even, at most 512), a packed [D]
// weight, one to three plain sections covering D in one mode, each with
// packed I32 positions [rows].
bool AcceptsNormRopeSections(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::RopeSectionsParams>(q);
  const auto* x = Operand(q, 0);
  const auto* w = Operand(q, 1);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!Built(q) || !p || p->sections < 1 || p->sections > 3 ||
      (p->mode != ir::RopeMode::kNormal && p->mode != ir::RopeMode::kNeox) ||
      !std::isfinite(p->eps) || p->eps < 0.0F || !std::isfinite(p->base) || p->base <= 0.0F ||
      !SpatialPacked(x) || !SpatialPacked(out) || x->ne != out->ne || w == nullptr || !w->memory ||
      w->ne != ir::ShapeOf({x->ne[0]}).ne ||
      w->memory->nb[0] != (w->encoding == Encoding::kF32 ? 4U : 2U))
    return false;
  const std::uint64_t dim = x->ne[0];
  const std::uint64_t heads = x->ne[1];
  const std::uint64_t rows = x->ne[2];
  if (dim == 0 || dim % 2 != 0 || dim > 512 || heads > 65535 || rows > 65535 || x->ne[3] != 1)
    return false;
  std::uint64_t covered = 0;
  for (std::size_t i = 0; i < p->sections; ++i) {
    const auto* pos = Operand(q, static_cast<std::uint8_t>(2 + i));
    if (p->dims.at(i) == 0 || p->dims.at(i) % 2 != 0 || pos == nullptr ||
        pos->encoding != Encoding::kI32 || pos->layout != Layout::kDense || !pos->memory ||
        pos->ne != ir::ShapeOf({rows}).ne || pos->memory->nb[0] != sizeof(std::int32_t))
      return false;
    covered += p->dims.at(i);
  }
  return covered == dim && Operand(q, static_cast<std::uint8_t>(2 + p->sections)) == nullptr;
}
bool AcceptsSelectedCombine(const ex::CapabilityQuery& q) {
  if (!OptionEnabled(q, "moe_combine")) return false;
  const auto n = Ne(q, 0, 0);
  const auto used = Ne(q, 0, 1);
  const auto tokens = Ne(q, 0, 2);
  if (!Built(q) || q.operands.size() != 5 || n == 0 || n > INT32_MAX - 1024 || n % 4 != 0 ||
      used == 0 || used > 32 || tokens == 0 || tokens > 65535 ||
      !ShapedOperand(q, 0, {n, used, tokens, 1}) || !ShapedOperand(q, 1, {used, tokens, 1, 1}) ||
      !ShapedOperand(q, 2, {used, tokens, 1, 1}) || !ShapedOperand(q, 3, {n, tokens, 1, 1}) ||
      !ShapedOperand(q, kOut, {n, tokens, 1, 1}))
    return false;
  for (const auto& o : q.operands) {
    const std::uint64_t alignment = o.operand == 1 || o.operand == 2 ? 4 : 16;
    if (!o.memory || o.memory->view_offset % alignment != 0) return false;
    if (o.operand == 1) {
      // IDs retain the route's typed [used,tokens,1,1] view (for example a
      // strided view of argsort's [experts,tokens,1,1] output). The
      // selected-weights kernel does not load IDs; their real source, view
      // extent and lifetime still belong to the verified graph.
      if (o.memory->nb[0] != 4 || o.memory->nb[1] < used * 4 || o.memory->nb[1] % 4 != 0 ||
          o.memory->nb[2] < o.memory->nb[1] * tokens || o.memory->nb[3] < o.memory->nb[2] ||
          o.memory->view_offset >
              std::numeric_limits<std::uint64_t>::max() - (o.memory->nb[1] * tokens))
        return false;
      continue;
    }
    std::uint64_t stride = 4;
    if (!o.memory) return false;
    const auto& mem = *o.memory;
    for (std::size_t d = 0; d < 4; ++d) {
      if (mem.nb[d] != stride) return false;
      stride *= o.ne[d];  // Every extent is bounded above.
    }
  }
  return true;
}
bool AcceptsGatedCombine(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto* down = Operand(q, 0);
  const auto* ids = Operand(q, 1);
  const auto* weights = Operand(q, 2);
  const auto* shared = Operand(q, 3);
  const auto* shared_gate = Operand(q, 4);
  const auto* down_scale = Operand(q, 5);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (!down || !ids || !weights || !shared || !out) return false;
  if (!shared_gate && !down_scale) return false;
  const std::size_t expected_operands =
      5 + (shared_gate != nullptr ? 1 : 0) + (down_scale != nullptr ? 1 : 0);
  if (q.operands.size() != expected_operands) return false;
  const bool bf16_down = down->encoding == Encoding::kBF16;
  if ((!bf16_down && down->encoding != Encoding::kF32) || down->layout != Layout::kDense ||
      weights->encoding != Encoding::kF32 || weights->layout != Layout::kDense ||
      shared->encoding != Encoding::kF32 || shared->layout != Layout::kDense ||
      (shared_gate != nullptr &&
       (shared_gate->encoding != Encoding::kF32 || shared_gate->layout != Layout::kDense)) ||
      out->encoding != Encoding::kF32 || out->layout != Layout::kDense)
    return false;
  const std::uint64_t width = down->ne[0];
  const std::uint64_t used = down->ne[1];
  const std::uint64_t t = down->ne[2];
  if (width == 0 || width % 4 != 0 || used == 0 || t == 0) return false;
  std::uint64_t elements = 0;
  if (__builtin_mul_overflow(width / 4, t, &elements) ||
      elements > static_cast<std::uint64_t>(INT32_MAX))
    return false;
  if (down->ne != std::array<std::uint64_t, 4>{width, used, t, 1} ||
      weights->ne != std::array<std::uint64_t, 4>{used, t, 1, 1} ||
      shared->ne != std::array<std::uint64_t, 4>{width, t, 1, 1} ||
      (shared_gate != nullptr && shared_gate->ne != std::array<std::uint64_t, 4>{1, t, 1, 1}) ||
      out->ne != shared->ne)
    return false;
  if (!NativePacked(*down, bf16_down ? 2 : 4) || !NativePacked(*weights, 4) ||
      !NativePacked(*shared, 4) || (shared_gate != nullptr && !NativePacked(*shared_gate, 4)) ||
      !NativePacked(*out, 4))
    return false;
  if (!KnownAligned(*down, bf16_down ? 8 : 16) || !KnownAligned(*shared, 16) ||
      !KnownAligned(*out, 16) || !KnownAligned(*weights, 4) ||
      (shared_gate != nullptr && !KnownAligned(*shared_gate, 4)))
    return false;
  if (!ExpertIdsReadable(*ids, used, t)) return false;
  if (down_scale != nullptr) {
    if (down_scale->encoding != Encoding::kF32 || down_scale->layout != Layout::kDense ||
        down_scale->ne[0] == 0 || down_scale->ne[0] > static_cast<std::uint64_t>(INT32_MAX) ||
        down_scale->ne != std::array<std::uint64_t, 4>{down_scale->ne[0], 1, 1, 1} ||
        !NativePacked(*down_scale, 4) || !KnownAligned(*down_scale, 4))
      return false;
  }
  return true;
}
bool AcceptsAny(const ex::CapabilityQuery& q) { return Built(q); }
bool AcceptsQuantExpertsOut(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto* out = Operand(q, ex::kOutputOperand);
  if (out == nullptr || out->encoding == Encoding::kF32) return true;
  if (out->encoding != Encoding::kBF16 ||
      (q.features & (ex::kInt8Mma | ex::kBf16Mma)) != (ex::kInt8Mma | ex::kBf16Mma) ||
      q.rows <= 32 || q.n == 0) {
    return false;
  }
  const auto* w = Operand(q, 0);
  if (w == nullptr) return false;
  switch (w->encoding) {
    case Encoding::kQ8_0:
    case Encoding::kIQ4_NL:
      return q.k > 0 && q.k % 32 == 0;
    case Encoding::kQ2_K:
    case Encoding::kQ3_K:
    case Encoding::kQ4_K:
    case Encoding::kQ5_K:
    case Encoding::kQ6_K:
    case Encoding::kIQ4_XS:
      return q.k > 0 && q.k % 256 == 0;
    default:
      return false;
  }
}
bool AcceptsPrepared(const ex::CapabilityQuery& q) {
  if (!Built(q) || !Routed(q) || !MmvqRowFootprintOk(q)) return false;
  if (UsesWideQ6KMma(q)) return false;
  return true;
}

// kv_quant.h's: head sizes 64, 128, 256 (with optional positive logit softcap
// at D=128/256), and 512 for Q8_0 alone (fattn_vec_quant.cu compiles no Q4_0 instance
// there), optional F32 sinks; rows of whole blocks.
bool QuantAttention(const ex::CapabilityQuery& q, bool d512 = true) {
  const auto* sinks = Operand(q, 4);
  if (!Built(q) || (q.k != 64 && q.k != 128 && q.k != 256 && (!d512 || q.k != 512)) || q.n != q.k) {
    return false;
  }
  if (sinks && (sinks->encoding != Encoding::kF32 || sinks->layout != Layout::kDense)) {
    return false;
  }
  if (const auto p = ParamsOf<ir::AttnParams>(q)) {
    if (!std::isfinite(p->scale) || p->scale <= 0.0F || p->max_bias != 0.0F ||
        p->accumulate != ir::Accumulate::kF32 || p->sparse_any || p->n_kv_max != 0 ||
        !std::isfinite(p->softcap) ||
        (p->softcap != 0.0F && !std::isfinite(p->scale / p->softcap)) ||
        (p->softcap != 0.0F && ((q.k != 128 && q.k != 256) || p->softcap <= 0.0F))) {
      return false;
    }
  }
  const auto* qo = Operand(q, 0);
  const auto* ko = Operand(q, 1);
  // Shape-free probes enumerate implementations; real planner queries carry
  // all operands. Match the launch contract before selecting the primitive.
  if (!qo || qo->ne[0] == 0) return true;
  const auto* vo = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  const auto* out = Operand(q, kOut);
  if (!ko || !vo || !mask || !out || ko->params.mla_fp8_split || vo->params.mla_fp8_split ||
      qo->ne[0] != q.k || ko->ne[0] != q.k || vo->ne != ko->ne || qo->ne[3] != 1 ||
      ko->ne[3] != 1 || qo->ne[1] == 0 || qo->ne[2] == 0 || ko->ne[1] == 0 || ko->ne[2] == 0 ||
      qo->ne[2] % ko->ne[2] != 0 || ko->ne[1] % 256 != 0 || mask->ne[0] != ko->ne[1] ||
      mask->ne[1] < qo->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
      (qo->ne[1] >= 1024 && mask->ne[1] - qo->ne[1] < qo->ne[1] % 2) ||
      out->encoding != Encoding::kF32 || out->layout != Layout::kDense ||
      out->ne != std::array<std::uint64_t, 4>{q.k, qo->ne[2], qo->ne[1], 1})
    return false;
  const auto bounded = [](const ex::OperandFormat* op, std::uint64_t element, std::uint64_t block,
                          std::uint64_t alignment, std::uint64_t limit, bool every_stride) {
    if (!op->memory || op->memory->nb[0] != element || op->ne[0] % block != 0 ||
        op->memory->view_offset % alignment != 0 ||
        (op->memory->root_alignment && op->memory->root_alignment % alignment != 0))
      return false;
    std::uint64_t extent = 0;
    if (__builtin_mul_overflow(op->ne[0] / block, element, &extent)) return false;
    for (std::size_t i = 1; i < 4; ++i) {
      const auto stride = op->memory->nb[i];
      if (op->ne[i] == 0 || stride > std::uint64_t{INT64_MAX} ||
          (every_stride && stride % alignment != 0) || (block > 1 && stride % element != 0))
        return false;
      std::uint64_t term = 0;
      if (__builtin_mul_overflow(op->ne[i] - 1, stride, &term) ||
          __builtin_add_overflow(extent, term, &extent))
        return false;
    }
    return extent <= limit;
  };
  const std::uint64_t block = ko->encoding == Encoding::kQ8_0 ? 34 : 18;
  if (!bounded(qo, 4, 1, 16, INT32_MAX, true) || !bounded(ko, block, 32, 2, INT32_MAX, false) ||
      !bounded(vo, block, 32, 2, INT32_MAX, false) ||
      !bounded(mask, 2, 1, 16, std::uint64_t{INT32_MAX} * 2, true) || !PackedOf(mask, 2) ||
      !bounded(out, 4, 1, 16, std::uint64_t{INT32_MAX} * 4, false) || !PackedOf(out, 4))
    return false;
  if (!mask->memory || mask->memory->nb[1] > INT32_MAX / std::max<std::uint64_t>(1, qo->ne[1] - 1))
    return false;
  // PlanVectorGrid's launch-time bounds: x=query tiles, z=query heads,
  // and the pinned launcher's signed tail-efficiency product (times100).
  const auto tiles_x = (qo->ne[1] / 2) + (qo->ne[1] % 2);
  const auto tiles_kv = (ko->ne[1] / q.k) + (ko->ne[1] % q.k != 0);
  std::uint64_t tiles = 0;
  if (tiles_x > INT32_MAX || qo->ne[2] > 65535 ||
      __builtin_mul_overflow(tiles_x, qo->ne[2], &tiles) || tiles_kv > (INT32_MAX / 100) / tiles)
    return false;
  return !sinks || (sinks->ne == std::array<std::uint64_t, 4>{qo->ne[2], 1, 1, 1} &&
                    bounded(sinks, 4, 1, 4, INT32_MAX, false));
}
bool AcceptsQuantAttention(const ex::CapabilityQuery& q) { return QuantAttention(q, true); }
bool AcceptsQ4Attention(const ex::CapabilityQuery& q) { return QuantAttention(q, false); }
bool Quant4BitMmaAttention(const ex::CapabilityQuery& q, bool nvfp4) {
  const auto* sinks = Operand(q, 4);
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U || (q.k != 64 && q.k != 128) || q.n != q.k) {
    return false;
  }
  if (sinks && (sinks->encoding != Encoding::kF32 || sinks->layout != Layout::kDense)) {
    return false;
  }
  if (const auto p = ParamsOf<ir::AttnParams>(q)) {
    if (!std::isfinite(p->scale) || p->scale <= 0.0F || p->max_bias != 0.0F ||
        p->accumulate != ir::Accumulate::kF32 || p->sparse_any || p->n_kv_max != 0 ||
        p->softcap != 0.0F) {
      return false;
    }
  }
  const auto* qo = Operand(q, 0);
  const auto* ko = Operand(q, 1);
  if (!qo || qo->ne[0] == 0) return true;
  const auto* vo = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  const auto* out = Operand(q, kOut);
  if (!ko || !vo || !mask || !out || ko->params.mla_fp8_split || vo->params.mla_fp8_split ||
      qo->ne[0] != q.k || ko->ne[0] != q.k || vo->ne != ko->ne || qo->ne[3] != 1 ||
      ko->ne[3] != 1 || qo->ne[1] == 0 || qo->ne[2] == 0 || ko->ne[1] == 0 || ko->ne[2] == 0 ||
      qo->ne[2] % ko->ne[2] != 0 || ko->ne[1] % 256 != 0 || mask->ne[0] != ko->ne[1] ||
      mask->ne[1] < qo->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
      (qo->ne[1] >= 1024 && mask->ne[1] - qo->ne[1] < qo->ne[1] % 2) ||
      out->encoding != Encoding::kF32 || out->layout != Layout::kDense ||
      out->ne != std::array<std::uint64_t, 4>{q.k, qo->ne[2], qo->ne[1], 1})
    return false;
  const auto bounded = [](const ex::OperandFormat* op, std::uint64_t element, std::uint64_t block,
                          std::uint64_t alignment, std::uint64_t limit, bool every_stride) {
    if (!op->memory || op->memory->nb[0] != element || op->ne[0] % block != 0 ||
        op->memory->view_offset % alignment != 0 ||
        (op->memory->root_alignment && op->memory->root_alignment % alignment != 0))
      return false;
    std::uint64_t extent = 0;
    if (__builtin_mul_overflow(op->ne[0] / block, element, &extent)) return false;
    for (std::size_t i = 1; i < 4; ++i) {
      const auto stride = op->memory->nb[i];
      if (op->ne[i] == 0 || stride > std::uint64_t{INT64_MAX} ||
          (every_stride && stride % alignment != 0) || (block > 1 && stride % element != 0))
        return false;
      std::uint64_t term = 0;
      if (__builtin_mul_overflow(op->ne[i] - 1, stride, &term) ||
          __builtin_add_overflow(extent, term, &extent))
        return false;
    }
    return extent <= limit;
  };
  const std::uint64_t block_bytes = nvfp4 ? 36 : 20;
  const std::uint64_t block_values = nvfp4 ? 64 : 32;
  const std::uint64_t block_align = nvfp4 ? 1 : 4;
  if (!bounded(qo, 4, 1, 16, INT32_MAX, true) ||
      !bounded(ko, block_bytes, block_values, block_align, INT32_MAX, false) ||
      !bounded(vo, block_bytes, block_values, block_align, INT32_MAX, false) ||
      !bounded(mask, 2, 1, 16, std::uint64_t{INT32_MAX} * 2, true) || !PackedOf(mask, 2) ||
      !bounded(out, 4, 1, 16, std::uint64_t{INT32_MAX} * 4, false) || !PackedOf(out, 4))
    return false;
  if (!mask->memory || mask->memory->nb[1] > INT32_MAX / std::max<std::uint64_t>(1, qo->ne[1] - 1))
    return false;
  return !sinks || (sinks->ne == std::array<std::uint64_t, 4>{qo->ne[2], 1, 1, 1} &&
                    bounded(sinks, 4, 1, 4, INT32_MAX, false));
}
bool AcceptsQ4_1Attention(const ex::CapabilityQuery& q) { return Quant4BitMmaAttention(q, false); }
bool AcceptsNvfp4Attention(const ex::CapabilityQuery& q) { return Quant4BitMmaAttention(q, true); }
bool AcceptsFp8Attention(const ex::CapabilityQuery& q) {
  const auto* sinks = Operand(q, 4);
  if (!Built(q) || (q.k != 64 && q.k != 128 && q.k != 256 && q.k != 512) || q.n != q.k) {
    return false;
  }
  if (sinks && (sinks->encoding != Encoding::kF32 || sinks->layout != Layout::kDense)) {
    return false;
  }
  if (const auto p = ParamsOf<ir::AttnParams>(q)) {
    if (!std::isfinite(p->scale) || p->scale <= 0.0F || p->max_bias != 0.0F ||
        p->accumulate != ir::Accumulate::kF32 || p->sparse_any || p->n_kv_max != 0 ||
        !std::isfinite(p->softcap) ||
        (p->softcap != 0.0F && (p->softcap <= 0.0F || !std::isfinite(p->scale / p->softcap)))) {
      return false;
    }
  }
  const auto* qo = Operand(q, 0);
  const auto* ko = Operand(q, 1);
  if (!qo || qo->ne[0] == 0) return true;
  const auto* vo = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  const auto* out = Operand(q, kOut);
  if (!ko || !vo || !mask || !out || ko->params.mla_fp8_split || vo->params.mla_fp8_split ||
      qo->ne[0] != q.k || ko->ne[0] != q.k || vo->ne != ko->ne || qo->ne[3] != 1 ||
      ko->ne[3] != 1 || qo->ne[1] == 0 || qo->ne[2] == 0 || ko->ne[1] == 0 || ko->ne[2] == 0 ||
      qo->ne[2] % ko->ne[2] != 0 || mask->ne[0] != ko->ne[1] || mask->ne[1] < qo->ne[1] ||
      mask->ne[2] != 1 || mask->ne[3] != 1 || out->encoding != Encoding::kF32 ||
      out->layout != Layout::kDense ||
      out->ne != std::array<std::uint64_t, 4>{q.k, qo->ne[2], qo->ne[1], 1} || qo->ne[2] > 65535 ||
      qo->ne[1] > 65535 || ko->ne[1] > INT32_MAX) {
    return false;
  }
  return !sinks || sinks->ne == std::array<std::uint64_t, 4>{qo->ne[2], 1, 1, 1};
}
bool AcceptsFp8Store(const ex::CapabilityQuery& q) {
  if (!Built(q) || q.k == 0) return false;
  const auto* dst = Operand(q, 0);
  if (dst && dst->memory && (dst->memory->nb[0] != 1 || dst->memory->nb[1] != dst->ne[0])) {
    return false;
  }
  return true;
}
bool AcceptsMlaFp8Attention(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::AttnParams>(q);
  const auto* query = Operand(q, 0);
  const auto* key = Operand(q, 1);
  const auto* value = Operand(q, 2);
  const auto* mask = Operand(q, 3);
  const auto* out = Operand(q, ex::kOutputOperand);
  if (out && out->encoding != Encoding::kF32 && out->encoding != Encoding::kF16) return false;
  const bool wide = q.k == 576 && q.n == 512;
  const bool nope512 = q.k == 512 && q.n == 512;
  const bool narrow = q.k == 320 && q.n == 256;
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U || !(wide || nope512 || narrow) || !p ||
      !query || !key || !value || !mask || Operand(q, 4) != nullptr || p->sparse_any ||
      p->n_kv_max != 0 || p->softcap != 0 || p->max_bias != 0 ||
      p->accumulate != ir::Accumulate::kF32 || !std::isfinite(p->scale) || p->scale <= 0)
    return false;
  const std::uint64_t max_rows = nope512 ? 65535 : 64;
  if (query->ne[1] < 1 || query->ne[1] > max_rows || key->ne[2] != 1 || value->ne[2] != 1 ||
      query->ne[3] != 1 || key->ne[3] != 1 || value->ne[3] != 1)
    return false;
  const std::uint64_t head = wide ? 576 : (nope512 ? 512 : 320);
  const std::uint64_t width = (wide || nope512) ? 512 : 256;
  const std::uint64_t cell_bytes = MlaFp8CellBytes(width, head - width);
  if (key->binding.source != ex::OperandSource::kState ||
      value->binding.source != ex::OperandSource::kState || !key->params.mla_fp8_split ||
      !value->params.mla_fp8_split || !key->memory || !value->memory || !key->memory->is_view ||
      !value->memory->is_view || key->memory->view_offset % cell_bytes != 0 ||
      (key->memory->root_alignment != 0 && key->memory->root_alignment % 16 != 0) ||
      key->memory->nb[1] != value->memory->nb[1] ||
      key->memory->view_offset != value->memory->view_offset ||
      key->memory->root_group != value->memory->root_group || key->memory->nb[1] != cell_bytes)
    return false;
  return query->ne[0] == head && key->ne[0] == head && value->ne[0] == width &&
         value->ne[1] == key->ne[1] && query->ne[2] > 0 && query->ne[2] <= 65535 &&
         key->ne[1] > 0 && key->ne[1] <= INT32_MAX && mask->ne[0] >= key->ne[1] &&
         mask->ne[1] >= query->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1;
}
bool AcceptsFp8KvDecode(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto* src = Operand(q, 0);
  if (!src || src->ne[0] == 0) return true;
  if (src->params.mla_fp8_split) return false;
  std::uint64_t n = src->ne[0];
  for (std::size_t d = 1; d < 4; ++d) {
    if (src->ne[d] == 0 || __builtin_mul_overflow(n, src->ne[d], &n)) return false;
  }
  if (n == 0 || n % 2 != 0 || n > INT32_MAX) return false;
  if (src->memory && !Fp8KvDecodeStridesValid(src->ne, src->memory->nb)) {
    return false;
  }
  return true;
}
bool AcceptsMlaFp8KvDecode(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto* src = Operand(q, 0);
  if (!src || !src->params.mla_fp8_split || src->binding.source != ex::OperandSource::kState ||
      !src->memory || !src->memory->is_view || src->memory->nb[0] != 1 || src->ne[3] != 1 ||
      (src->memory->root_alignment != 0 && src->memory->root_alignment % 16 != 0))
    return false;
  const std::uint64_t kd = src->ne[0];
  const bool single_3d =
      src->ne[1] == 1 && src->ne[2] == 1 && src->memory->nb[1] == kd && src->memory->nb[2] > kd;
  const bool is_2d = src->ne[2] == 1 && !single_3d;
  const bool is_3d = src->ne[1] == 1 && src->ne[2] >= 1;
  if (!is_2d && !is_3d) return false;
  const std::uint64_t cell_stride = is_2d ? src->memory->nb[1] : src->memory->nb[2];
  const std::uint64_t cells = is_2d ? src->ne[1] : src->ne[2];
  if (cells == 0 || cells > INT32_MAX) return false;
  const bool valid_geom = (kd == 576 && cell_stride == MlaFp8CellBytes(512, 64)) ||
                          (kd == 320 && cell_stride == MlaFp8CellBytes(256, 64)) ||
                          (kd == 512 && cell_stride == MlaFp8CellBytes(512, 0)) ||
                          (kd == 256 && cell_stride == MlaFp8CellBytes(256, 0));
  return valid_geom && src->memory->view_offset % cell_stride == 0;
}
bool AcceptsQuantStore(const ex::CapabilityQuery& q) {
  if (!Built(q)) return false;
  const auto* dst = Operand(q, 0);
  if (dst == nullptr) return q.k >= 32;
  const bool nvfp4 = dst->encoding == Encoding::kNvfp4;
  if (nvfp4 != (dst->layout == Layout::kGgmlNvfp4Blocks)) return false;
  return nvfp4 ? (q.k >= 64 && q.k % 64 == 0) : (q.k >= 32);
}
bool AcceptsQuantRopeStore(const ex::CapabilityQuery& q) {
  const auto* dst = Operand(q, 2);
  if (dst != nullptr && dst->encoding != Encoding::kQ8_0 && dst->encoding != Encoding::kQ4_0)
    return false;
  const auto r = ParamsOf<ir::RopeParams>(q);
  const ex::OperandFormat* freq = Operand(q, 4);
  return Built(q) && q.k >= 32 && r && !r->llama3 && !r->yarn_unrounded && r->ext_factor >= 0.0F &&
         r->rotated_dims == UINT32_MAX &&
         (freq == nullptr || (freq->encoding == Encoding::kF32 && freq->layout == Layout::kDense));
}
// ggml.rope_set_rows.fused (RopeSetRowsFusionAt): NEOX into F16 rows.
bool AcceptsRopeStore(const ex::CapabilityQuery& q) {
  const auto r = ParamsOf<ir::RopeParams>(q);
  return Built(q) && r && PlainRope(*r) && r->mode == ir::RopeMode::kNeox && !r->inverse &&
         r->rotated_dims == UINT32_MAX && r->offset == 0 && !Has(q, 4);
}

// ------------------------------------------------------------- the table

// Rung 1 (each computes its encoding's definition), no expansion but
// cuBLAS's (GGML's cuBLAS product dequantizes into pool scratch: not for
// quantized weights here, which upstream routes to MMVQ or MMQ), not
// lossy, capturable. Row-invariant where each row is computed alone
// (norms, rotations, elementwise, gathers and stores): not the products,
// whose kernels upstream picks by the column count, nor attention.
struct Entry {
  std::string_view name;
  ex::Capability capability;
  std::string_view accepts;
};

ex::Rung GetRowsRung(const ex::CapabilityQuery& q) {
  const auto* table = Operand(q, 0);
  return table && std::ranges::contains(kQuantized, table->encoding) ? ex::Rung::kOnChipDecode
                                                                     : ex::Rung::kNative;
}

// Concrete numerical facts, including the group's actual routing. A BF16
// weight alone does not prove input rounding: this proof covers the resolved
// cuBLAS BF16 operands/F32 accumulation path with declared output storage;
// it makes no claim about MMVF/MMF arithmetic. Explicit F32 accumulation
// with an F32 input makes cuBLAS widen both operands.
ir::ProductArithmetic Bf16ProductArithmetic(const ex::CapabilityQuery& q) {
  const auto* weight = Operand(q, 0);
  const auto* input = Operand(q, 1);
  const auto* output = Operand(q, ex::kOutputOperand);
  const auto p = ParamsOf<ir::ProductParams>(q);
  if (!weight || !input || !output || weight->encoding != Encoding::kBF16 ||
      (output->encoding != Encoding::kF32 && output->encoding != Encoding::kBF16) ||
      weight->ne[2] != 1 || weight->ne[3] != 1 || input->ne[2] != 1 || input->ne[3] != 1 ||
      (q.features & ex::kBf16Mma) == 0U || !CompiledFor(q.arch))
    return ir::ProductArithmetic::kImplementation;
  // Both supported accumulation requests use CUBLAS_COMPUTE_32F for
  // already-BF16 operands. RunGemmBf16 and its pinned Lt path use F32
  // accumulation with either declared F32 or BF16 output storage. A Hadamard
  // hint is only an optional algorithm
  // hint; the ordinary BF16 GEMM still computes those actual weights.
  if (input->encoding == Encoding::kBF16 && input->layout == Layout::kDense && p &&
      (p->accumulate == ir::Accumulate::kDefault || p->accumulate == ir::Accumulate::kF32) &&
      (p->hint == ir::ProductHint::kNone || p->hint == ir::ProductHint::kHadamard))
    return ir::ProductArithmetic::kBf16F32;
  if (input->encoding == Encoding::kF32 && output->encoding == Encoding::kF32 && p &&
      p->accumulate == ir::Accumulate::kDefault && p->hint == ir::ProductHint::kNone &&
      FloatProductUsesCublas(q))
    return ir::ProductArithmetic::kBf16F32;
  return ir::ProductArithmetic::kImplementation;
}
// G5: the cuBLAS F32 product with TF32 multiplicands (mul_mat_cublas.cu,
// kTf32F32: CUBLAS_COMPUTE_32F_FAST_TF32), claimed only when the request asks
// for it and the product reaches cuBLAS in the F32 compute type (F32 weights,
// or F16/BF16 weights under F32 accumulation at n >= 17 above MMVF/MMF), F32
// input and output, one matrix each, on an architecture with TF32 tensor cores.
// MMVF (1-3 columns of F32 weights) and small-batch half-weight decode/verify
// (1-16 columns) keep their exact/native paths and claim nothing.
ir::ProductArithmetic Tf32ProductArithmetic(const ex::CapabilityQuery& q) {
  const auto* weight = Operand(q, 0);
  const auto* input = Operand(q, 1);
  const auto* output = Operand(q, ex::kOutputOperand);
  const auto p = ParamsOf<ir::ProductParams>(q);
  constexpr auto unknown = ir::ProductArithmetic::kImplementation;
  if (q.op != ir::Primitive(Op::kMatMul) || !p || !weight || !input || !output ||
      weight->ne[0] == 0 || !weight->memory || p->hint != ir::ProductHint::kNone ||
      p->reserved[0] || p->reserved[1] || (q.features & ex::kF16Mma) == 0U || !CompiledFor(q.arch))
    return unknown;
  // F32 weights stay exact F32 on MMVF (FloatProductUsesCublas rejects small
  // batches); F16/BF16 weights under F32 accumulation (e.g. router_f32) also
  // compute in the F32 compute type and unconditionally route to cuBLAS at
  // n >= 17 (above MMVF's 8-column and MMF's 16-column caps, keeping Expands
  // and D-108 max_decode_rows consistent across all shapes).
  const bool f32_weight = weight->encoding == Encoding::kF32;
  const bool widened_half_weight =
      (weight->encoding == Encoding::kF16 || weight->encoding == Encoding::kBF16) &&
      p->accumulate == ir::Accumulate::kF32 && input->ne[1] >= 17;
  if ((!f32_weight && !widened_half_weight) || weight->layout != Layout::kDense ||
      input->encoding != Encoding::kF32 || input->layout != Layout::kDense ||
      output->encoding != Encoding::kF32 || output->layout != Layout::kDense ||
      weight->ne[2] != 1 || weight->ne[3] != 1 || input->ne[2] != 1 || input->ne[3] != 1 ||
      !FloatProductUsesCublas(q))
    return unknown;
  return ir::ProductArithmetic::kTf32F32;
}
// The float products' arithmetic facts: TF32 where requested (above), else
// the BF16 recipe's.
ir::ProductArithmetic FloatProductArithmetic(const ex::CapabilityQuery& q) {
  const auto p = ParamsOf<ir::ProductParams>(q);
  if (p && p->arithmetic == ir::ProductArithmetic::kTf32F32) return Tf32ProductArithmetic(q);
  return Bf16ProductArithmetic(q);
}

// Both ordinary MMVQ and its explicit Prepare use quantize_row_q8_1_cuda:
bool IsIq2Q2VecQDenseEquivalent(const ex::CapabilityQuery& q, Encoding encoding) {
  if (encoding != Encoding::kIQ2_XXS && encoding != Encoding::kQ2_K) return false;
  // On GB10 (arch == 121), mmvq (nwarps=4 for rows 1..8) and VecQKernel
  // (variant 0 at 1 row, variant 7/6 at 2..8 rows, W=4) share the exact same
  // 4-warp K-stride and shared-memory reduction order. On Ampere+ non-GB10
  // GPUs (MMVQ_PARAMETERS_GENERIC, arch >= 80), mmvq uses nwarps=4 for rows
  // 1..4 and VecQ uses W=4 (variant 0/2) when passes < 8 (lanes = (K/256)*8).
  // Upstream GGML's own MMVQ_PARAMETERS_GB10 table (mmvq.cu) keys on the
  // device number; this models upstream's routing, so it stays here in the
  // module's probe, keyed as upstream keys it.
  if (q.arch == 121) return true;
  const std::uint64_t lanes = (q.k / 256) * 8;
  const std::uint64_t passes = (lanes + 127) / 128;
  return (q.features & ex::kF16Mma) != 0U && q.rows <= 4 && passes < 8;
}

bool PackedGgmlOperand(const ex::OperandFormat& operand, std::uint64_t bytes, std::uint64_t inner) {
  if (!operand.memory || operand.memory->nb[0] != bytes) return false;
  std::uint64_t stride = bytes * inner;
  for (std::size_t axis = 1; axis < 4; ++axis) {
    if (operand.memory->nb[axis] != stride ||
        __builtin_mul_overflow(stride, operand.ne[axis], &stride))
      return false;
  }
  return true;
}

// On GB10 (arch == 121), 3D grouped products whose K fits in a single 32-lane
// warp (lanes = k / (4 * QR * VDR_MMVQ) <= 32: K <= 256 for Q8_0, K <= 512 for
// Q4_0/Q4_1/Q5_0/Q5_1/MXFP4/IQ4_NL/Q4_K/Q5_K/Q6_K, K <= 1024 for
// Q2_K/Q3_K/IQ2_*/IQ3_*/IQ4_XS) execute all K-blocks in warp 0's single trip in
// both ggml.mul_mat.mmvq (nwarps=4 at rows 1..4, nwarps=2 at rows 5..8, with
// warps 1..nwarps-1 contributing 0.0f) and llmp.vecq.grouped (SchedForm::kGrouped
// kWarpRows=true variants 4/3 at 1 row, 8/9 at 2..8 rows), over the exact same
// quantize_row_q8_1_cuda blocks and vec_dot_*_q8_1 sums.
bool IsGroupedVecQSingleWarpK(ggml_type type, std::uint64_t k) {
  switch (type) {
    case GGML_TYPE_Q8_0:
      return k <= 256;
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_MXFP4:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
      return k <= 512;
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
      return k <= 1024;
    default:
      return false;
  }
}

ir::ProductArithmetic Q8GroupedProductArithmetic(const ex::CapabilityQuery& q) {
  constexpr auto unknown = ir::ProductArithmetic::kImplementation;
  if (!Built(q) || (q.features & ex::kF16Mma) == 0U || q.rows == 0 || q.rows > 8) return unknown;
  const auto* weight = Operand(q, 0);
  const auto* input = Operand(q, 1);
  const auto* output = Operand(q, ex::kOutputOperand);
  const auto params = ParamsOf<ir::ProductParams>(q);
  if (!weight || !input || !output || !params || params->hint != ir::ProductHint::kNone ||
      params->accumulate != ir::Accumulate::kDefault || weight->layout != Layout::kGgmlBlocks ||
      !weight->memory || !input->memory || !output->memory)
    return unknown;
  const auto& info = format::Info(weight->encoding);
  if (!info.ggml || !VecQType(static_cast<ggml_type>(info.ggml->type)) ||
      !IsGroupedVecQSingleWarpK(static_cast<ggml_type>(info.ggml->type), q.k) || q.k == 0 ||
      q.k > INT32_MAX - 511 || q.k % 32 != 0 || q.k % info.ggml->block_elements != 0)
    return unknown;
  const std::uint64_t groups = weight->ne[2];
  if (groups < 2 || groups > 256 || weight->ne[0] != q.k || weight->ne[1] != q.n ||
      weight->ne[3] != 1 || weight->memory->view_offset != 0 ||
      !PackedGgmlOperand(*weight, info.ggml->block_bytes, q.k / info.ggml->block_elements))
    return unknown;
  if (input->encoding != Encoding::kF32 || input->layout != Layout::kDense ||
      output->encoding != Encoding::kF32 || output->layout != Layout::kDense ||
      input->memory->nb[0] != sizeof(float) || input->memory->nb[1] % sizeof(float) != 0 ||
      input->memory->nb[2] % sizeof(float) != 0 || !KnownAligned(*input, sizeof(float)))
    return unknown;
  if (q.op == ir::Primitive(Op::kMatMul)) {
    if (!Routed(q) || input->ne != std::array<std::uint64_t, 4>{q.k, q.rows, groups, 1} ||
        output->ne != std::array<std::uint64_t, 4>{q.n, q.rows, groups, 1} ||
        !PackedOf(output, sizeof(float)))
      return unknown;
    return ir::ProductArithmetic::kBlock32Q8SumF32;
  }
  if (q.op == ir::Fused(FusedKind::kGroupedMatMul)) {
    if (!AcceptsGroupedVecQ(q)) return unknown;
    return ir::ProductArithmetic::kBlock32Q8SumF32;
  }
  return unknown;
}

// 32-value max-abs blocks, FP16 scale/sum, signed int8 rounded values and
// zero-filled padding to 512 values. The prepared product calls the original
// ggml_cuda_op_mul_mat_vec_q with that exact padded stride (or, for IQ2_XXS and
// Q2_K where VecQKernel shares the exact same 4-warp K-stride and reduction
// order as mul_mat_vec_q, llmp.vecq.dense). MMQ and other VecQ encodings have
// different packing/reduction recipes and deliberately do not claim it.
ir::ProductArithmetic Q8ProductArithmetic(const ex::CapabilityQuery& q) {
  const auto* weight = Operand(q, 0);
  if (weight != nullptr && weight->ne[2] >= 2) {
    return Q8GroupedProductArithmetic(q);
  }
  const auto* input = Operand(q, 1);
  const auto* output = Operand(q, ex::kOutputOperand);
  const auto params = ParamsOf<ir::ProductParams>(q);
  constexpr auto unknown = ir::ProductArithmetic::kImplementation;
  if (q.op != ir::Primitive(Op::kMatMul) || !Built(q) || !weight || !input || !output || !params ||
      params->hint != ir::ProductHint::kNone || q.k == 0 || q.k > INT32_MAX - 511 || q.k % 32 ||
      q.rows == 0 || q.rows > 8 || weight->layout != Layout::kGgmlBlocks ||
      (!std::ranges::contains(kPreparedWeights, weight->encoding) &&
       !IsIq2Q2VecQDenseEquivalent(q, weight->encoding)) ||
      weight->ne != std::array<std::uint64_t, 4>{q.k, q.n, 1, 1} ||
      input->ne != std::array<std::uint64_t, 4>{q.k, q.rows, 1, 1} ||
      output->ne != std::array<std::uint64_t, 4>{q.n, q.rows, 1, 1} ||
      output->encoding != Encoding::kF32 || output->layout != Layout::kDense || !weight->memory ||
      weight->memory->is_view || weight->memory->view_offset != 0 || !input->memory ||
      input->memory->is_view || input->memory->view_offset != 0 ||
      !PackedOf(output, sizeof(float)) || !Routed(q))
    return unknown;
  const auto& info = format::Info(weight->encoding);
  if (!info.ggml || q.k % info.ggml->block_elements) return unknown;
  if (!PackedGgmlOperand(*weight, info.ggml->block_bytes, q.k / info.ggml->block_elements))
    return unknown;
  if (input->encoding == Encoding::kF32 && input->layout == Layout::kDense &&
      PackedGgmlOperand(*input, sizeof(float), q.k))
    return ir::ProductArithmetic::kBlock32Q8SumF32;
  // Logical Q8_1 row strides describe unpadded blocks; the owned Prepare
  // lowering authenticates and funds the complete physical padded rows.
  if (input->encoding == Encoding::kQ8_1 && input->layout == Layout::kGgmlBlocks &&
      PackedGgmlOperand(*input, 36, q.k / 32))
    return ir::ProductArithmetic::kBlock32Q8SumF32;
  return unknown;
}

// llmp.vecq.dense only claims kBlock32Q8SumF32 for IQ2_XXS and Q2_K, where its
// 4-warp schedule is bit-identical to ggml.mul_mat.mmvq (keeping kPreparedWeights
// on llmp.mmvq.prepared).
ir::ProductArithmetic Q8VecQDenseArithmetic(const ex::CapabilityQuery& q) {
  const auto* weight = Operand(q, 0);
  const auto* input = Operand(q, 1);
  if (!weight || !input || input->encoding != Encoding::kQ8_1 ||
      !IsIq2Q2VecQDenseEquivalent(q, weight->encoding))
    return ir::ProductArithmetic::kImplementation;
  return Q8ProductArithmetic(q);
}

// Routed IQ2_XXS, Q2_K, and unfused MXFP4: upstream ggml.mul_mat_id.mmvq /
// ggml.mul_mat_id_glu.mmvq_fused (mul_mat_vec_q_moe, 1 warp / 32 lanes per row
// for all tokens >= 1 under GGML_LLMP) and llmp.vecq.experts /
// llmp.vecq.experts_glu (kWarpRows=true variants 3/4/8/9, 1 warp / 32 lanes per
// row over the exact same quantize_row_q8_1_cuda blocks, vec_dot_*_q8_1
// arithmetic, and IEEE-754 GLU formulas) are bit-identical.
ir::ProductArithmetic Q8RoutedProductArithmetic(const ex::CapabilityQuery& q) {
  constexpr auto unknown = ir::ProductArithmetic::kImplementation;
  const bool glu = q.op == ir::Fused(FusedKind::kMatMulIdGlu);
  if ((q.op != ir::Primitive(Op::kMatMulId) && !glu) || !Built(q)) return unknown;
  const auto* weight = Operand(q, 0);
  const auto* up = glu ? Operand(q, 1) : nullptr;
  const auto* input = Operand(q, glu ? 2 : 1);
  const auto* ids = Operand(q, glu ? 3 : 2);
  const auto* output = Operand(q, ex::kOutputOperand);
  const bool mxfp4_plain = !glu && weight != nullptr && weight->encoding == Encoding::kMxfp4;
  if (!weight || !input || !ids || !output || q.k == 0 || q.k > INT32_MAX - 511 || q.k % 32 != 0 ||
      q.rows == 0 || weight->layout != Layout::kGgmlBlocks ||
      (weight->encoding != Encoding::kIQ2_XXS && weight->encoding != Encoding::kQ2_K &&
       !mxfp4_plain) ||
      weight->ne[0] != q.k || weight->ne[1] != q.n || weight->ne[2] == 0 || weight->ne[3] != 1 ||
      ids->encoding != Encoding::kI32 || ids->layout != Layout::kDense || ids->ne[0] == 0 ||
      ids->ne[1] != q.rows || ids->ne[2] != 1 || ids->ne[3] != 1 || input->ne[0] != q.k ||
      input->ne[3] != 1 || output->encoding != Encoding::kF32 || output->layout != Layout::kDense ||
      output->ne != std::array<std::uint64_t, 4>{q.n, ids->ne[0], q.rows, 1} || !weight->memory ||
      weight->memory->is_view || weight->memory->view_offset != 0 || !input->memory ||
      input->memory->view_offset != 0 || !ids->memory || ids->memory->view_offset != 0 ||
      !PackedOf(output, sizeof(float)))
    return unknown;
  if (glu) {
    const auto params = ParamsOf<ir::MoeExpertsParams>(q);
    if (!params || params->stacked_gate_up || params->expert_scales || params->glu.swapped ||
        params->scale_input || !std::isfinite(params->glu.limit))
      return unknown;
    const bool glu_ok =
        ((params->glu.kind == ir::GluKind::kSwiGlu ||
          params->glu.kind == ir::GluKind::kGeGluTanh) &&
         params->glu.limit == 0.0F) ||
        (params->glu.kind == ir::GluKind::kSwiGluClamp && params->glu.limit > 0.0F) ||
        (params->glu.kind == ir::GluKind::kSwiGluOai && params->glu.limit == 7.0F);
    if (!glu_ok || !up || up->encoding != weight->encoding || up->layout != weight->layout ||
        up->ne != weight->ne || !up->memory || up->memory->is_view ||
        up->memory->view_offset != 0 || Operand(q, 4) != nullptr || Operand(q, 5) != nullptr ||
        input->ne[1] != q.rows || input->ne[2] != 1 || q.arch <= 60 || q.rows > 4 ||
        q.rows > MmvqMmidMaxBatch(weight->encoding, q.arch))
      return unknown;
  } else {
    const auto params = ParamsOf<ir::ProductParams>(q);
    if (!params || params->hint != ir::ProductHint::kNone ||
        (input->ne[1] != 1 && input->ne[1] != ids->ne[0]) || input->ne[2] != q.rows)
      return unknown;
    const bool sparse_moe_verify = (q.features & ex::kInt8Mma) != 0U &&
                                   output->encoding != Encoding::kBF16 && weight->ne[2] >= 32 &&
                                   q.rows <= 32;
    const bool vector_routed =
        sparse_moe_verify || (q.rows <= 8 && q.rows <= MmvqMmidMaxBatch(weight->encoding, q.arch));
    if (!vector_routed) return unknown;
  }
  const auto& info = format::Info(weight->encoding);
  if (!info.ggml || q.k % info.ggml->block_elements != 0) return unknown;
  if (!PackedGgmlOperand(*weight, info.ggml->block_bytes, q.k / info.ggml->block_elements) ||
      (glu && !PackedGgmlOperand(*up, info.ggml->block_bytes, q.k / info.ggml->block_elements)) ||
      !PackedGgmlOperand(*ids, sizeof(std::int32_t), ids->ne[0]))
    return unknown;
  if (input->encoding == Encoding::kF32 && input->layout == Layout::kDense &&
      PackedGgmlOperand(*input, sizeof(float), q.k))
    return ir::ProductArithmetic::kBlock32Q8SumF32;
  if (input->encoding == Encoding::kQ8_1 && input->layout == Layout::kGgmlBlocks &&
      PackedGgmlOperand(*input, 36, q.k / 32))
    return ir::ProductArithmetic::kBlock32Q8SumF32;
  return unknown;
}

constexpr ex::Capability Cap(ir::OpKey op, std::span<const Rule> rules,
                             bool (*accepts)(const ex::CapabilityQuery&), bool row_invariant,
                             std::string_view group = {}, std::uint16_t priority = 0,
                             ex::ShapeRule shape = {}, std::uint16_t batch = 0,
                             std::span<const std::string_view> launches = {},
                             bool needs_state_span = false) {
  ex::Capability result{
      .op = op,
      .operands = rules,
      .shape = shape,
      .rung = ex::Rung::kNative,
      .expansion = ex::Expansion::kNone,
      .lossy = false,
      .row_invariant = row_invariant,
      .capturable = true,
      .group = group,
      .priority = static_cast<std::uint16_t>(
          priority + ((op.op == Op::kMatMul || op.op == Op::kMatMulId || op.op == Op::kGetRows ||
                       op.op == Op::kAdd || op.fused == FusedKind::kMatMulGlu ||
                       op.fused == FusedKind::kMatMulIdGlu || op.fused == FusedKind::kMatMulIdAdd)
                          ? kNativeProductPriority
                          : 0)),
      .batch = batch,
      .accepts = accepts,
      .launches = launches,
      .needs_state_span = needs_state_span};
  const bool reads_quantized = op.op == Op::kMatMul || op.op == Op::kMatMulId ||
                               op.op == Op::kGetRows || op.op == Op::kAttention ||
                               (op.op == Op::kFused && op.fused != FusedKind::kGroupedStores &&
                                op.fused != FusedKind::kRopeStore);
  if (reads_quantized) {
    for (const auto& rule : rules) {
      if (rule.operand >= ex::kOutputOperand) continue;
      for (const auto encoding : rule.encodings)
        if (std::ranges::contains(kQuantized, encoding) || encoding == Encoding::kNvfp4 ||
            encoding == Encoding::kMxfp8 || encoding == Encoding::kMxfp4 ||
            encoding == Encoding::kAffine)
          result.rung = ex::Rung::kOnChipDecode;
    }
  }
  if (op == ir::Primitive(Op::kGetRows) && rules.empty()) {
    result.rung = ex::Rung::kOnChipDecode;
    result.rung_for = &GetRowsRung;
  }
  if (group == "ggml.mul_mat" && std::ranges::any_of(rules, [](const Rule& r) {
        return r.operand == 0 && std::ranges::contains(r.encodings, Encoding::kF16);
      })) {
    result.expansion = ex::Expansion::kDenseF32Accumulation;
    result.expands = &FloatProductUsesCublas;
  }
  if (op.op == Op::kMatMul) {
    if (group == "ggml.mul_mat" &&
        (accepts == &AcceptsFloatProduct || accepts == &AcceptsCublasProduct ||
         accepts == &AcceptsFloatRows))
      result.product_arithmetic = &Bf16ProductArithmetic;
    if (accepts != &AcceptsBf16Vec128 && accepts != &AcceptsBf16VecAdd &&
        std::ranges::any_of(rules, [](const Rule& rule) {
          return rule.operand == 1 && std::ranges::contains(rule.encodings, Encoding::kBF16);
        }))
      result.product_arithmetic = &Bf16ProductArithmetic;
    if ((group == "ggml.mul_mat" && (accepts == &AcceptsMmvq || accepts == &AcceptsQuantRows)) ||
        accepts == &AcceptsPrepared)
      result.product_arithmetic = &Q8ProductArithmetic;
    if (accepts == &AcceptsVecQ) result.product_arithmetic = &Q8VecQDenseArithmetic;
    // Only the float product group's cuBLAS route computes TF32 (G5).
    if (group == "ggml.mul_mat" &&
        (accepts == &AcceptsFloatProduct || accepts == &AcceptsCublasProduct))
      result.product_arithmetic = &FloatProductArithmetic;
  }
  if (op.op == Op::kMatMulId && accepts == &AcceptsMxfp8Experts) {
    result.product_arithmetic =
        +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kMxfp8F32; };
  }
  if (op.op == Op::kMatMulId &&
      ((group == "ggml.mul_mat_id" &&
        (((accepts == &AcceptsAny || accepts == &AcceptsMulMatIdVecQ) && priority == 1) ||
         accepts == &AcceptsQuantRows || accepts == &AcceptsQuantIdRows)) ||
       accepts == &AcceptsVecQRouted)) {
    result.product_arithmetic = &Q8RoutedProductArithmetic;
  }
  if (op == ir::Fused(FusedKind::kGroupedMatMul) && accepts == &AcceptsGroupedVecQ) {
    result.product_arithmetic = &Q8GroupedProductArithmetic;
  }
  if (op == ir::Fused(FusedKind::kMatMulIdGlu) &&
      (accepts == &AcceptsMulMatIdVecQGlu || accepts == &AcceptsVecQRouted)) {
    result.product_arithmetic = &Q8RoutedProductArithmetic;
  }
  return result;
}

// Its output 0 at source 0's row pitch (ex::Capability::pitched_output).
constexpr ex::Capability Pitched(ex::Capability cap) {
  cap.pitched_output = true;
  return cap;
}

constexpr ex::Capability NativeBlockScaled(ex::Capability cap, std::uint32_t features) {
  cap.rung = ex::Rung::kNative;
  cap.device.needs = features;
  return cap;
}

constexpr ex::Capability F32MaskedAttention() {
  auto cap = Cap(ir::Primitive(Op::kAttention), kF32Attention, &AcceptsAttentionF32, false);
  cap.needs_tuning = true;
  return cap;
}

constexpr ex::Capability Bf16VectorProduct() {
  auto cap = Cap(ir::Primitive(Op::kMatMul), kBf16VectorProduct, &AcceptsBf16VectorProduct, false,
                 {}, 3, {.min_rows = 1, .max_rows = 8, .k_multiple = 2, .n_multiple = 2});
  cap.needs_tuning = false;
  return cap;
}

constexpr std::array<Rule, 4> kBf16VecAddRules = {
    {{.operand = 0, .encodings = kBf16OrF16OrF32, .layouts = kDense},
     {.operand = 1, .encodings = kBf16OrF16OrF32, .layouts = kDense},
     {.operand = 2, .encodings = kF32, .layouts = kDense},
     {.operand = ex::kOutputOperand, .encodings = kF32, .layouts = kDense}}};

constexpr ex::Capability Bf16Vec128Add() {
  auto cap =
      Cap(ir::Fused(FusedKind::kMatMulAdd), kBf16VecAddRules, &AcceptsBf16VecAdd, true, {}, 12,
          {.min_rows = 1,
           .max_rows = static_cast<std::uint32_t>(kRowInvariantColumns),
           .k_multiple = 8,
           .n_multiple = 1});
  cap.needs_tuning = false;
  return cap;
}

constexpr ex::Capability Bf16Vec128Product() {
  auto cap = Cap(ir::Primitive(Op::kMatMul), kFloat16VectorProduct, &AcceptsBf16Vec128, true, {}, 4,
                 {.min_rows = 1,
                  .max_rows = static_cast<std::uint32_t>(kRowInvariantColumns),
                  .k_multiple = 8,
                  .n_multiple = 1});
  cap.priority_for = +[](const ex::CapabilityQuery& q) -> std::uint16_t {
    const auto* w = Operand(q, 0);
    const auto* x = Operand(q, 1);
    const std::uint16_t boost =
        (w && x && (w->encoding != Encoding::kBF16 || x->encoding != Encoding::kBF16)) ? 1U : 0U;
    return static_cast<std::uint16_t>(kNativeProductPriority + 4U + boost);
  };
  cap.needs_tuning = false;
  return cap;
}

constexpr std::array<Rule, 4> kBf16SiblingsRules = {
    {{.operand = 0, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = 1, .encodings = kBf16OrF16, .layouts = kDense},
     {.operand = kOut, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};

constexpr ex::Capability Bf16SiblingsProduct() {
  auto cap =
      Cap(ir::Fused(FusedKind::kBf16SiblingProducts), kBf16SiblingsRules, &AcceptsBf16Siblings,
          false, {}, 4, {.min_rows = 1, .max_rows = 4, .k_multiple = 16, .n_multiple = 1});
  cap.needs_tuning = false;
  return cap;
}

constexpr std::array<Rule, 4> kMxfp8SiblingsRules = {
    {{.operand = 0, .encodings = kMxfp8, .layouts = kMxfp8WeightLayouts},
     {.operand = 1, .encodings = kMxfp8, .layouts = kMxfp8WeightLayouts},
     {.operand = kOut, .encodings = kF32, .layouts = kDense},
     {.operand = kOut + 1, .encodings = kF32, .layouts = kDense}}};

constexpr ex::Capability Mxfp8SiblingsProduct() {
  auto cap =
      Cap(ir::Fused(FusedKind::kMxfp8SiblingProducts), kMxfp8SiblingsRules, &AcceptsMxfp8Siblings,
          false, {}, 4,
          {.min_rows = 1, .max_rows = kMxfp8VecWaveColumns, .k_multiple = 32, .n_multiple = 1});
  cap.needs_tuning = false;
  return cap;
}

constexpr ir::OpKey P(Op op) { return ir::Primitive(op); }
constexpr ir::OpKey F(FusedKind kind) { return ir::Fused(kind); }

constexpr std::string_view kMulMatGroup = "ggml.mul_mat";
// The IR implementations whose nodes launch several of the module's steps,
// or a step named otherwise (Capability::launches).
constexpr std::string_view kQsaAttentionName = "llmp.qsa.topk_attn";
constexpr std::string_view kMoeExpertsName = "llmp.moe.experts.cutlass";
constexpr std::string_view kMxfp8MoeExpertsName = "llmp.mxfp8.moe.experts";
constexpr std::string_view kMxfp8ExpertsName = "llmp.mxfp8.matmul_id.cutlass";
constexpr std::string_view kVecQDenseName = "llmp.vecq.dense";
constexpr std::string_view kVecQGluName = "llmp.vecq.glu";
constexpr std::string_view kVecQExpertsName = "llmp.vecq.experts";
constexpr std::string_view kVecQExpertsGluName = "llmp.vecq.experts_glu";
constexpr std::string_view kVecQExpertsAddName = "llmp.vecq.experts_add";
template <Mxfp8VecSchedule schedule>
constexpr ex::Capability Mxfp8ScheduleCapability() {
  auto cap = Cap(P(Op::kMatMul), kMxfp8Vec, &AcceptsMxfp8Vec<schedule>, false, {}, 0,
                 {.min_rows = 1, .max_rows = kMxfp8VecColumns});
  cap.priority_for = &Mxfp8SchedulePriority<schedule>;
  return cap;
}
constexpr ex::Capability CublasQProduct() {
  auto cap = Cap(P(Op::kMatMul), kCublasQProduct, &AcceptsMulMatCublasQ, false);
  cap.rung = ex::Rung::kOnChipDecode;
  cap.rung_for = +[](const ex::CapabilityQuery& q) -> ex::Rung {
    const auto* w = Operand(q, 0);
    if (w != nullptr && IsCodebookCublasQWeight(w->encoding)) {
      return ex::Rung::kNative;
    }
    return ex::Rung::kOnChipDecode;
  };
  cap.expansion = ex::Expansion::kTransientWorkspace;
  cap.expands = +[](const ex::CapabilityQuery& q) { return q.rows > 0; };
  cap.priority = 1;
  cap.priority_for = +[](const ex::CapabilityQuery& q) -> std::uint16_t {
    const auto* w = Operand(q, 0);
    if (w != nullptr && IsCodebookCublasQWeight(w->encoding)) {
      return kNativeProductPriority + 1;
    }
    if (w != nullptr && (w->encoding == Encoding::kIQ1_M || w->encoding == Encoding::kQ8_K)) {
      return 2;
    }
    if ((q.features & ex::kBf16Mma) == 0U) return 2;
    return 1;
  };
  return cap;
}

constexpr ex::Capability SpatialTiled() {
  // The qualified geometry predicate supplies default eligibility. Explicit
  // caller ranks still take precedence over this measured ordinary preference.
  // One step: the bias rides on the convolution (lower.cc).
  return Cap(P(Op::kConv2d), kSpatialConvFallbackRules, &AcceptsSpatialTiled, false, {}, 1);
}
constexpr std::array<std::string_view, 2> kSpatialConvSteps = {"ggml.conv2d.f32", "ggml.add"};
constexpr std::array<std::string_view, 2> kMxfp8GemmSteps = {kMxfp8SwizzleName, kMxfp8GemmName};
constexpr std::array<std::string_view, 2> kMxfp8GemmAddSteps = {kMxfp8SwizzleName,
                                                                kMxfp8GemmAddName};
constexpr std::array<std::string_view, 5> kMxfp8ExpertsSteps = {
    kMoeRouteName, kMxfp8MoeQuantizeName, kMxfp8MoeSwizzleName, kMxfp8MoeGemmName,
    kMxfp8MoeUnsortName};
constexpr std::array<std::string_view, 2> kQsaAttentionSteps = {kQsaTopKName, kQsaAttnName};
// A padded window's copy and concatenation, then the convolution.
constexpr std::array<std::string_view, 3> kSsmConvSteps = {kContName, kConcatName, kSsmConvName};
constexpr std::array<std::string_view, 7> kMoeExpertsSteps = {
    kMoeGemvName, kMoeCombineName,     kMoeRouteName,        kMoeQuantizeName,
    kMoeGemmName, kMoeGluQuantizeName, kMoeCombineSortedName};
constexpr std::array<std::string_view, 8> kMxfp8MoeExpertsSteps = {
    kMxfp8MoeGemvName,        kMoeCombineName,           kMoeRouteName,
    kMxfp8MoeQuantizeName,    kMxfp8MoeSwizzleName,      kMxfp8MoeGemmName,
    kMxfp8MoeGluQuantizeName, kMxfp8MoeCombineSortedName};
constexpr std::array<std::string_view, 1> kVecQSteps = {kVecQName};
constexpr std::array<std::string_view, 2> kGroupedVecQSteps = {kQuantizeQ8Name, kVecQName};
// GGML's expert products over NVFP4 blocks: upstream's routing picks MMVQ
// or MMQ (ggml_cuda_mul_mat_id).
// The pre's two kernels and packed copies of its tiny strided carries.
constexpr std::array<std::string_view, 2> kDsv4LidMaskSteps = {kDsv4LidTopKName,
                                                               kDsv4SparseMaskName};
constexpr std::array<std::string_view, 3> kDsv4HcPreSteps = {kDsv4HcMixName, kDsv4HcPreName,
                                                             kContName};
constexpr std::string_view kMulMatIdNvfp4Name = "ggml.mul_mat_id.nvfp4";
constexpr std::array<std::string_view, 4> kMulMatIdSteps = {kMulMatIdVecQ, kMulMatIdQ,
                                                            kMulMatIdVecQRows, kMulMatIdQCompact};
constexpr std::string_view kAttentionGroup = "ggml.flash_attn_ext";
constexpr std::string_view kMulMatIdGroup = "ggml.mul_mat_id";
constexpr std::string_view kBuilt = "; selectable for the build's SASS architectures";
constexpr std::string_view kMmvqText =
    "; selectable where upstream's ggml_cuda_should_use_mmvq takes the product";
constexpr std::string_view kMmqText =
    "; selectable where upstream's ggml_cuda_should_use_mmvq does not take the product";

const std::array kEntries = {
    // Gathers, elementwise, norms.
    Entry{"ggml.get_rows", Cap(P(Op::kGetRows), kFloatTable, &AcceptsAny, true, {}, 1), kBuilt},
    Entry{"ggml.get_rows.ext", Cap(P(Op::kGetRows), {}, &AcceptsGetRowsExt, true), kBuilt},
    Entry{kConv2dTiledF32, SpatialTiled(), kBuilt},
    Entry{kConv1x1Name,
          Cap(P(Op::kConv2d), kSpatialConvFallbackRules, &AcceptsConv1x1, false, {}, 2), kBuilt},
    Entry{"ggml.conv2d.f32",
          Cap(P(Op::kConv2d), kSpatialConvRules, &AcceptsSpatialConv, false, {}, 0, {}, 0,
              kSpatialConvSteps),
          kBuilt},
    Entry{kConv2dStridedName,
          Cap(P(Op::kConv2d), kSpatialConvFallbackRules, &AcceptsSpatialConvStrided, false, {}, 0),
          kBuilt},
    Entry{"ggml.upsample.nearest", Cap(P(Op::kUpsample), kSpatialUpRules, &AcceptsSpatialUp, false),
          kBuilt},
    Entry{"ggml.pad", Cap(P(Op::kPad), kSpatialUpRules, &AcceptsPadZero, true), kBuilt},
    Entry{"ggml.pad_reflect_1d", Cap(P(Op::kPad), kSpatialUpRules, &AcceptsPadReflect, false),
          kBuilt},
    Entry{kConv1dDirectName, Cap(P(Op::kConv1d), kMediaConvRules, &AcceptsConv1dDirect, false),
          kBuilt},
    Entry{kConvTranspose1dName,
          Cap(P(Op::kConvTranspose1d), kMediaConvRules, &AcceptsConvTranspose1d, false), kBuilt},
    Entry{kConv1dGemmName, Cap(P(Op::kConv1d), kMediaConvRules, &AcceptsConv1dGemm, false, {}, 1),
          kBuilt},
    Entry{kConvTranspose1dGemmName,
          Cap(P(Op::kConvTranspose1d), kMediaConvRules, &AcceptsConvTranspose1dGemm, false, {}, 1),
          kBuilt},
    Entry{kLstmName, Cap(F(FusedKind::kLstm), kLstmRules, &AcceptsLstm, false), kBuilt},
    Entry{kInstanceNormAffineName,
          Cap(F(FusedKind::kInstanceNormAffine), kF32Binary, &AcceptsInstanceNormAffine, false),
          kBuilt},
    Entry{kSnakeAlphaName, Cap(F(FusedKind::kSnakeAlpha), kF32Binary, &AcceptsSnakeAlpha, false),
          kBuilt},
    Entry{kSnakeBetaName, Cap(F(FusedKind::kSnakeBeta), kF32Ternary, &AcceptsSnakeBeta, false),
          kBuilt},
    Entry{kWeightNormName, Cap(F(FusedKind::kWeightNorm), kF32Binary, &AcceptsWeightNorm, false),
          kBuilt},
    Entry{"ggml.scale", Cap(P(Op::kScale), kF32In, &AcceptsAny, true), kBuilt},
    Entry{"ggml.add", Cap(P(Op::kAdd), kAddRules, &AcceptsAdd, true), kBuilt},
    Entry{"ggml.mul", Cap(P(Op::kMul), kF32Binary, &AcceptsAny, true), kBuilt},
    Entry{"ggml.sub", Cap(P(Op::kSub), kF32Binary, &AcceptsAny, true), kBuilt},
    Entry{"ggml.div", Cap(P(Op::kDiv), kF32Binary, &AcceptsAny, true), kBuilt},
    Entry{"ggml.unary", Cap(P(Op::kUnary), kF32In, &AcceptsUnary, true), kBuilt},
    Entry{"ggml.clamp", Cap(P(Op::kClamp), kF32In, &AcceptsAny, true), kBuilt},
    Entry{"ggml.fill", Cap(P(Op::kFill), kFillRules, &AcceptsAny, true), kBuilt},
    Entry{"ggml.repeat", Cap(P(Op::kRepeat), {}, &AcceptsAny, true), kBuilt},
    Entry{"ggml.concat", Cap(P(Op::kConcat), {}, &AcceptsAny, true), kBuilt},
    Entry{"ggml.cont", Cap(P(Op::kCont), {}, &AcceptsCont, true), kBuilt},
    Entry{"ggml.sum_rows", Cap(P(Op::kSumRows), kF32In, &AcceptsAny, true), kBuilt},
    Entry{"ggml.soft_max", Cap(P(Op::kSoftMax), {}, &AcceptsAny, true), kBuilt},
    Entry{"ggml.argsort.bitonic", Cap(P(Op::kArgsort), kF32In, &AcceptsAny, true), kBuilt},
    Entry{"llmp.fp4_index_score",
          Cap(P(Op::kIndexScore), kIndexScoreRules, &AcceptsFp4IndexScore, true),
          "; FP4 Q/K per 32, BF16 logits"},
    Entry{"llmp.fp4_rounded_index_score",
          Cap(P(Op::kRoundedIndexScore), kRoundedIndexScoreRules, &AcceptsFp4IndexScore, false),
          "; FP4 Q/K per 32, BF16 logits with visible counts"},
    Entry{kLightningIndexerName,
          Cap(P(Op::kIndexScore), kIndexScoreRules, &AcceptsIndexScore, true),
          "; selectable for the build's SASS architectures: D 128, 32 or 64 indexer heads"},
    Entry{kVisibleTopKName, Cap(P(Op::kVisibleTopK), kVisibleTopKRules, &AcceptsVisibleTopK, true),
          kBuilt},
    Entry{
        kRoundedIndexScoreName,
        Cap(P(Op::kRoundedIndexScore), kRoundedIndexScoreRules, &AcceptsRoundedIndexScore, false),
        "; explicit root alignment and native pitches; paid literal fill then original Lid groups"},
    Entry{"llmp.select", Cap(P(Op::kSelect), {}, &AcceptsSelect, true),
          "; I32 nonzero predicate; same dense scalar branches; bounded broadcast byte copies"},
    Entry{kPrefixOverwriteName,
          Cap(P(Op::kPrefixOverwrite), kPrefixOverwriteRules, &AcceptsPrefixOverwrite, true),
          kBuilt},
    Entry{kRelativeBiasName,
          Cap(P(Op::kRelativeBias), kRelativeBiasRules, &AcceptsRelativeBias, true), kBuilt},
    Entry{kFwhtName, Cap(P(Op::kFwht), kFwhtRules, &AcceptsFwht, true), kBuilt},
    Entry{kSelectedMaskName,
          Cap(P(Op::kSelectedMask), kSelectedMaskRules, &AcceptsSelectedMask, true), kBuilt},
    Entry{kTopKName, Cap(P(Op::kTopK), kF32In, &AcceptsTopK, true),
          "; selectable for the build's SASS architectures: F32 rows within I32 counts"},
    // Ranked above GGML's radix select (priority 1): the same selection with
    // ties to the lower index, so a selection repeats (RE-031).
    Entry{kStableTopKName, Cap(P(Op::kTopK), kF32In, &AcceptsStableTopK, true, {}, 1),
          "; selectable for the build's SASS architectures: F32 rows within I32 counts, k at "
          "most 65,536"},
    Entry{"ggml.norm", Cap(P(Op::kLayerNorm), kF32In, &AcceptsLayerNorm, true),
          "; locked centered F32 normalization over packed rows; finite nonnegative epsilon"},
    Entry{"ggml.l2_norm", Cap(P(Op::kL2Norm), kF32In, &AcceptsL2Norm, true), kBuilt},
    Entry{kSpatialChannelNormName,
          Cap(F(FusedKind::kSpatialChannelNorm), kF32Binary, &AcceptsSpatialChannelNorm, true),
          "; selectable for the build's SASS architectures: packed F32 [W, H, C, 1] and an F32 "
          "[C] gamma"},
    Entry{kGroupNormName, Cap(F(FusedKind::kGroupNorm), kF32Ternary, &AcceptsGroupNorm, true),
          "; selectable for the build's SASS architectures: packed F32 [W, H, C, N] and F32 [C] "
          "weight/bias"},
    Entry{kNormRopeSectionsName,
          Cap(F(FusedKind::kRmsNormMulRopeSections), kNormRopeSectionsRules,
              &AcceptsNormRopeSections, true),
          "; selectable for the build's SASS architectures: packed F32 or BF16 heads of D at most "
          "512, an F32 or BF16 [D] weight, one to three plain sections covering D"},
    Entry{"ggml.rms_norm", Cap(P(Op::kRmsNorm), kF32In, &AcceptsAny, true), kBuilt},
    Entry{"ggml.rms_norm_mul.fused", Cap(F(FusedKind::kRmsNormMul), kNormMul, &AcceptsAny, true),
          kBuilt},
    Entry{kGemmaNormRopeName,
          Cap(F(FusedKind::kRmsNormMulRope), kNormMulRope, &AcceptsNormRope, true),
          "; full even-width NEOX rotation within launcher integer bounds "
          "with F32 frequency factors or none, its parameters finite"},
    Entry{kGemmaNormAddName, Cap(F(FusedKind::kRmsNormMulAdd), kNormMulAdd, &AcceptsNormAdd, true),
          "; positive F32 widths within launcher integer bounds, finite nonnegative epsilon"},
    // Rotations and stores.
    Entry{"ggml.rope.neox", Cap(P(Op::kRope), kRope, &AcceptsRopeNeox, true, {}, 1),
          "; selectable for the build's SASS architectures: NEOX over positions without "
          "frequency factors or an offset; proportional pairs use the owned primitive "
          "and a separate cache store"},
    Entry{"ggml.rope.ext", Cap(P(Op::kRope), kRope, &AcceptsRopeExt, true),
          "; selectable for the build's SASS architectures over positions; proportional pairs "
          "use the owned primitive and a separate cache store"},
    Entry{kVideoRopeName, Cap(P(Op::kRope), kRope, &AcceptsVideoRope, true),
          "; BailingMM2 video_rope multi-section partial NeoX rotation"},
    Entry{"ggml.set_rows", Cap(P(Op::kCacheStore), kF16Store, &AcceptsAny, true, {}, 1), kBuilt},
    Entry{"ggml.set_rows.ext", Cap(P(Op::kCacheStore), kFloatStore, &AcceptsAny, true), kBuilt},
    Entry{kSetRowsGroupedName,
          Cap(F(FusedKind::kGroupedStores), kGroupedStore, &AcceptsGroupedStore, true, {}, 0, {},
              static_cast<std::uint16_t>(kSetRowsGroupMax)),
          kBuilt},
    Entry{"ggml.rope_set_rows.fused",
          Cap(F(FusedKind::kRopeStore), kF16RopeStore, &AcceptsRopeStore, true),
          "; selectable for the build's SASS architectures: NEOX into F16 rows"},
    // Products.
    Entry{"ggml.mul_mat.mmvq",
          Cap(P(Op::kMatMul), kQuantProduct, &AcceptsMmvq, false, kMulMatGroup, 1), kMmvqText},
    Entry{"ggml.mul_mat.mmq", Cap(P(Op::kMatMul), kQuantProduct, &AcceptsMmq, false, kMulMatGroup),
          kMmqText},
    Entry{"ggml.mul_mat.mmvq_rows",
          Cap(P(Op::kMatMul), kQuantProduct, &AcceptsQuantRows, true, kMulMatGroup),
          "; a D-092 exact verify's quantized product of 1..32 columns, each with the "
          "one-column MMVQ launch's arithmetic (llmp.mul_mat.mmvq_rows)"},
    Entry{kMulMatBf16Vec, Bf16Vec128Product(),
          "; GB10 128-bit vectorized BF16/F32/F32 product (64-bit offsets), 1..4 rows (F32/3D "
          "up to 8, row-invariant up to 32)"},
    Entry{kMulMatAddBf16Vec, Bf16Vec128Add(),
          "; 256-bit PDL BF16/F16/F32 vector product + fused F32 [N, 1] or [N, rows] add"},
    Entry{kMulMatBf16Siblings, Bf16SiblingsProduct(),
          "; horizontal sibling BF16/F16 256-bit streaming multi-projection GEMV with PDL, 2..8 "
          "siblings, 1..4 rows"},
    Entry{kMulMatVecFRows, Bf16VectorProduct(),
          "; exact output-typed tuning; packed BF16/F32/F32 product, 1..8 physical columns"},
    Entry{"ggml.mul_mat.mmvf",
          Cap(P(Op::kMatMul), kFloatProduct, &AcceptsFloatProduct, false, kMulMatGroup, 2), kBuilt},
    Entry{"ggml.mul_mat.mmf",
          Cap(P(Op::kMatMul), kFloatProduct, &AcceptsFloatProduct, false, kMulMatGroup, 1), kBuilt},
    Entry{"ggml.mul_mat.cublas",
          Cap(P(Op::kMatMul), kCublasProduct, &AcceptsCublasProduct, false, kMulMatGroup), kBuilt},
    Entry{"ggml.mul_mat.mmvf_rows",
          Cap(P(Op::kMatMul), kFloatProduct, &AcceptsFloatRows, true, kMulMatGroup),
          "; a D-092 exact verify's float product of 1..32 columns, each with the one-column "
          "MMVF launch's arithmetic (llmp.mul_mat.mmvf_rows)"},
    Entry{kMulMatCublasQ, CublasQProduct(),
          "; contiguous Q1_0 or IQ1_M weights dequantized into transient workspace for cuBLAS"},
    Entry{"ggml.mul_mat.fwht", Cap(P(Op::kMatMul), kFloatProduct, &AcceptsHadamard, false, {}, 3),
          "; selectable for the build's SASS architectures: a square Hadamard hint"},
    Entry{
        "ggml.mul_mat_add.mmvf_fused",
        Cap(F(FusedKind::kMatMulAdd), kF16ProductAdd, &AcceptsFloatProductFusion, false),
        "; selectable for the build's SASS architectures: one F32 input column, one dense "
        "F16 matrix with even K, F32 add of the same shape; actual MMVF and fusion gates checked"},
    Entry{"ggml.mul_mat_glu.mmvf_fused",
          Cap(F(FusedKind::kMatMulGlu), kF16ProductGlu, &AcceptsFloatSwiGlu, false),
          "; selectable for the build's SASS architectures: one F32 input column, dense F16 "
          "gate/up matrices with even K, split unswapped SwiGLU; actual MMVF and fusion gates "
          "checked"},
    // Routed experts: the expert products by upstream's routing (MMVQ or
    // MMQ, ggml_cuda_mul_mat_id), and Gemma's fused routing and scaled
    // reduce (gemma_moe_fusion.h).
    Entry{kMulMatIdVecQ,
          Cap(P(Op::kMatMulId), kQuantExperts, &AcceptsMulMatIdVecQ, false, kMulMatIdGroup, 1),
          kBuilt},
    Entry{kMulMatIdGluQFused,
          Cap(F(FusedKind::kMatMulIdGlu), kQuantExpertsGlu, &AcceptsMulMatIdVecQGlu, false, {}, 1),
          "; selectable past Pascal at 1..8 rows: routed gate+up+GLU with optional per-expert "
          "biases via ggml_cuda_mul_mat_vec_q (mul_mat_vec_q_moe / mul_mat_vec_q<type, 1, true>)"},
    Entry{kMulMatIdAddQFused,
          Cap(F(FusedKind::kMatMulIdAdd), kQuantExpertsAdd, &AcceptsMulMatIdVecQAdd, false, {}, 1),
          "; selectable past Pascal at 1..8 rows: routed product + per-expert bias via "
          "ggml_cuda_mul_mat_vec_q (mul_mat_vec_q_moe / mul_mat_vec_q<type, 1, true>)"},
    Entry{
        kMulMatIdQ,
        Cap(P(Op::kMatMulId), kQuantExpertsBf16Out, &AcceptsQuantExpertsOut, false, kMulMatIdGroup),
        kBuilt},
    Entry{"ggml.mul_mat_id.mmvq_rows",
          Cap(P(Op::kMatMulId), kQuantExperts, &AcceptsQuantIdRows, true, kMulMatIdGroup),
          "; a D-092 exact verify's expert products of 1..32 tokens, each token's the one-token "
          "launch's (llmp.mul_mat_id.mmvq_rows)"},
    Entry{
        kMulMatIdQCompact,
        Cap(P(Op::kMatMulId), kQuantExpertsBf16Out, &AcceptsQuantExpertsOut, false, kMulMatIdGroup),
        kBuilt},
    Entry{
        kMulMatIdQCompactPrequant,
        Cap(P(Op::kMatMulId), kQuantExpertsBf16Out, &AcceptsQuantExpertsOut, false, kMulMatIdGroup),
        kBuilt},
    Entry{kMulMatIdQ2D2r, Cap(P(Op::kMatMulId), kQuantExperts, &AcceptsAny, false, kMulMatIdGroup),
          kBuilt},
    Entry{kDsv4RouteName, Cap(P(Op::kRoute), kSelectedRouteRules, &AcceptsSelectedRoute, true),
          "; typed selected routing of 1..256 experts, used 1..min(experts,32): hash rows <=8, "
          "biased rows <=min(16,native vector bound), under the supplied arithmetic policy"},
    Entry{kGemmaRouteName, Pitched(Cap(P(Op::kRoute), kRouteLogits, &AcceptsGemmaRoute, true)),
          "; compiled expert counts, valid top-k, scale1 and int-bounded row offsets"},
    Entry{kGemmaReduceName, Cap(P(Op::kExpertReduce), kScaledReduce, &AcceptsGemmaReduce, true),
          "; F32 expert slots, each scale gathered, within the 2-D grid and uint64 indexing"},
    Entry{kDsv4WeightedReduceName,
          Cap(P(Op::kExpertReduce), kUnscaledReduce, &AcceptsOrderedReduce, true),
          "; F32 unscaled expert slots in ascending order, no contraction or scratch"},
    Entry{kBlockMixName, Cap(F(FusedKind::kBlockMix), kBlockMixRules, &AcceptsBlockMix, true),
          "; packed F32 entries [W, 1..16, 1..65535] and queries [W, 1..4]"},
    Entry{kWriteSlotsName,
          Cap(F(FusedKind::kWriteSlots), kWriteSlotsRules, &AcceptsWriteSlots, true),
          "; packed F32 streams [W, 1..64, R] with 1..7 slot replacements in one pass"},
    Entry{kDualRmsNormConcatName,
          Cap(F(FusedKind::kDualRmsNormConcat), kDualRmsNormConcatRules, &AcceptsDualRmsNormConcat,
              true),
          "; fused unweighted RMS norm of two F32 [W, 1..65535] tensors concatenated on axis 0"},
    Entry{kTanhGateMixName,
          Cap(F(FusedKind::kTanhGateMix), kTanhGateMixRules, &AcceptsTanhGateMix, true),
          "; fused (x - tanh(f) * x) + tanh(g) * m over matching packed F32 tensors"},
    Entry{kDualGateProjTanhMixName,
          Cap(F(FusedKind::kDualGateProjTanhMix), kDualGateProjTanhMixRules,
              &AcceptsDualGateProjTanhMix, true),
          "; fused sub-warp dual gate projection (forget/gain @ down) + tanh gate mix"},
    Entry{kL2ClipName, Cap(F(FusedKind::kL2Clip), kL2ClipRules, &AcceptsL2Clip, true),
          "; fused warp-per-row L2 norm clip over packed F32 tensors"},
    Entry{kLlama4QueryScaleName,
          Cap(F(FusedKind::kLlama4QueryScale), kLlama4QueryScaleRules, &AcceptsLlama4QueryScale,
              true),
          "; per-row Ministral3/Llama4 query scaling from runtime I32 positions"},
    Entry{kDsaKvStoreFp8DsName,
          Cap(F(FusedKind::kDsaKvStoreFp8Ds), kDsaKvStoreRules, &AcceptsDsaKvStoreFp8Ds, false),
          "; DSA UE8M0 fp8_ds KV cache store"},
    Entry{kDsaIndexerStoreFp8Name,
          Cap(F(FusedKind::kDsaIndexerStoreFp8), kDsaIdxStoreRules, &AcceptsDsaIndexerStoreFp8,
              false),
          "; DSA UE8M0 FP8 indexer K cache store"},
    Entry{kDsaIndexerSelectFp8Name,
          Cap(F(FusedKind::kDsaIndexerSelectFp8), kDsaIdxSelectRules, &AcceptsDsaIndexerSelectFp8,
              false),
          "; DSA FP8 lightning indexer scoring + deterministic radix top-K"},
    Entry{
        kDsaSparseMqaFp8DsName,
        Cap(F(FusedKind::kDsaSparseMqaFp8Ds), kDsaSparseMqaRules, &AcceptsDsaSparseMqaFp8Ds, false),
        "; DSA causal MQA over packed fp8_ds KV cache"},
    Entry{kGdpRecurrenceF32Name,
          Cap(F(FusedKind::kGdpRecurrenceF32), kGdpRecurrenceRules, &AcceptsGdpRecurrenceF32, true),
          "; fused strictly-FP32 Householder-N GDP recurrence"},
    Entry{kRelu2Name, Cap(F(FusedKind::kRelu2), kL2ClipRules, &AcceptsRelu2, true),
          "; fused squared-ReLU max(x, 0)^2 over packed F32 tensors"},
    Entry{kClampedRelu2Name,
          Cap(F(FusedKind::kClampedRelu2), kL2ClipRules, &AcceptsClampedRelu2, true),
          "; fused tanh-clamped squared-ReLU max(0, BF16(c * tanh(x / c)))^2 over packed F32"},
    Entry{kWideReadNormName,
          Cap(F(FusedKind::kWideReadNorm), kWideReadNormRules, &AcceptsWideReadNorm, true),
          "; fused multi-stream wide residual read + RMSNorm (optional dual shortcut output)"},
    Entry{kWideWriteName, Cap(F(FusedKind::kWideWrite), kWideWriteRules, &AcceptsWideWrite, true),
          "; fused multi-stream wide residual write (in-place safe)"},
    Entry{kShortConvName, Cap(F(FusedKind::kShortConv), kShortConvRules, &AcceptsShortConv, true),
          "; fused causal depthwise short convolution with optional dynamic per-head taps, "
          "residual add, scale, optional addend, and in-place history updates for 1..6 owners"},
    Entry{kGatedShortConvName,
          Cap(F(FusedKind::kGatedShortConv), kShortConvRules, &AcceptsGatedShortConv, true),
          "; fused LFM2 gated causal depthwise short convolution (B*x -> conv1d -> C*y) "
          "with in-place history update or read-only verify bx save for 1..6 owners"},
    Entry{kDynamicConvName,
          Cap(F(FusedKind::kDynamicConv), kDynamicConvRules, &AcceptsDynamicConv, true),
          "; fused grouped causal dynamic convolution side within uniform segments"},
    Entry{kBiasedAttnName,
          Cap(F(FusedKind::kBiasedAttention), kBiasedAttnRules, &AcceptsBiasedAttn, true),
          "; fused biased attention (relative bias and/or row sinks) for F16/F32 K/V/mask"},
    Entry{kOwnerBiasedAttnName,
          Cap(F(FusedKind::kOwnerBiasedAttention), kOwnerBiasedAttnRules, &AcceptsOwnerBiasedAttn,
              false),
          "; grouped 2..4-owner D=128 biased attention decode (F16/F32 K/V/mask)"},
    Entry{kStatelessAttnName,
          Cap(F(FusedKind::kStatelessAttention), kStatelessAttnRules, &AcceptsStatelessAttn, true),
          "; fused packed variable-length stateless self-attention over per-row [start, end) "
          "sequence bounds"},
    Entry{"llmp.q8_1",
          Cap(P(Op::kPrepare), kQ8Prepare, &AcceptsAny, true, {}, 0, {.k_multiple = 32}),
          "; selectable for the build's SASS architectures: rows of whole Q8_1 blocks"},
    Entry{"llmp.mmvq.prepared",
          Cap(P(Op::kMatMul), kPreparedProduct, &AcceptsPrepared, false, {}, 0,
              {.min_rows = 1, .max_rows = 32, .k_multiple = 32}),
          kMmvqText},
    Entry{"ggml.mul_mat_geglu.mmvq_fused",
          Cap(F(FusedKind::kMatMulGlu), kQuantGlu, &AcceptsQuantGeGlu, true),
          "; selectable for the build's SASS architectures past Pascal: GELU-tanh of one column "
          "(or 1..32 columns per-column for D-092 row-invariant plans) over gate and up weights of "
          "one type, which upstream's ggml_cuda_should_use_mmvq takes"},
    Entry{"ggml.mul_mat_glu.mmvq_fused",
          Cap(F(FusedKind::kMatMulGlu), kQuantGlu, &AcceptsQuantSwiGlu, true),
          "; selectable for the build's SASS architectures past Pascal: SwiGLU of one column "
          "(or 1..32 columns per-column for D-092 row-invariant plans) over gate and up weights of "
          "one type, which upstream's ggml_cuda_should_use_mmvq takes"},
    Entry{"ggml.mul_mat_geglu.mmq_fused",
          Cap(F(FusedKind::kMatMulGlu), kQuantMmqGlu, &AcceptsQuantMmqGeGlu, false),
          "; selectable from compute capability 7.5: GELU-tanh fused into MMQ over gate and up "
          "weights of one supported quantized type with whole-tile rows (n % 128 == 0)"},
    Entry{"ggml.mul_mat_glu.mmq_fused",
          Cap(F(FusedKind::kMatMulGlu), kQuantMmqGlu, &AcceptsQuantMmqSwiGlu, false),
          "; selectable from compute capability 7.5: SwiGLU fused into MMQ over gate and up "
          "weights of one supported quantized type with whole-tile rows (n % 128 == 0)"},
    Entry{"ggml.mul_mat_add.mmq",
          Cap(F(FusedKind::kMatMulAdd), kQuantProductAdd, &AcceptsMmqAdd, false),
          "; dense MMQ product with fused F32 residual add in write-back"},
    Entry{"ggml.glu_mul_mat.mmq",
          Cap(F(FusedKind::kGluMatMul), kQuantGluProduct, &AcceptsMmqGluProduct, false),
          "; dense MMQ product with GLU fused into quantize_mmq_q8_1"},
    Entry{"ggml.glu_mul_mat_add.mmq",
          Cap(F(FusedKind::kGluMatMul), kQuantGluProductAdd, &AcceptsMmqGluProductAdd, false),
          "; dense MMQ product with GLU fused into quantize_mmq_q8_1 and residual add"},
    Entry{"ggml.geglu", Cap(P(Op::kGlu), kF32Glu, &AcceptsGeGlu, true),
          "; selectable for the build's SASS architectures: split GELU-tanh, not swapped"},
    Entry{kAttentionMaskPackName,
          Cap(F(FusedKind::kAttentionMaskPack), kMaskPackRules, &AcceptsMaskPack, true),
          "; selectable for the build's SASS architectures: an F32 mask into F16 padded to "
          "multiples of 256 columns"},
    Entry{kRopeTableName, Cap(F(FusedKind::kRopeTable), kRopeTableRules, &AcceptsRopeTable, true),
          "; selectable for the build's SASS architectures: one to three normal sections of a "
          "head of at most 512"},
    Entry{kQkAttentionName,
          Cap(F(FusedKind::kQkAttention), kQkAttentionRules, &AcceptsQkAttention, false),
          "; selectable from compute capability 8.0: BF16 heads of 128, an F32 or BF16 [128] "
          "query norm weight, a packed mask and table"},
    Entry{kLayerNormModulateSplitName,
          Cap(F(FusedKind::kLayerNormModulateSplit), kModulateSplitRules, &AcceptsModulateSplit,
              true),
          "; selectable for the build's SASS architectures: packed F32 rows of at most 65536"},
    Entry{kGatedResidualModulateSplitName,
          Cap(F(FusedKind::kGatedResidualModulateSplit), kGatedModulateSplitRules,
              &AcceptsGatedModulateSplit, true),
          "; selectable for the build's SASS architectures: the residual's sum and its "
          "modulation in one pass over packed rows"},
    Entry{kDupUpAddName, Cap(F(FusedKind::kDupUpAdd), kF32Binary, &AcceptsDupUpAdd, false),
          "; selectable for the build's SASS architectures: packed F32 of one image, an int "
          "element count"},
    Entry{kRelativeWindowAttnName,
          Cap(F(FusedKind::kRelativeWindowAttention), kF32Attention, &AcceptsRelativeWindowAttn,
              false),
          "; selectable for the build's SASS architectures: packed F32 [D, T, H] Q/K/V and "
          "[D, R > window, H] relative keys"},
    Entry{kGatedResidualSplitName,
          Cap(F(FusedKind::kGatedResidualSplit), kGatedSplitRules, &AcceptsGatedSplit, true),
          "; selectable for the build's SASS architectures: packed rows of int elements"},
    Entry{kSwiGluBf16Name, Cap(P(Op::kGlu), kSwiGluBf16Rules, &AcceptsSwiGluBf16, true),
          "; selectable for the build's SASS architectures: a split SwiGLU of F32 or BF16 "
          "operands of one shape into BF16"},
    Entry{kGeGluBf16Name, Cap(P(Op::kGlu), kSwiGluBf16Rules, &AcceptsGeGluBf16, true),
          "; selectable for the build's SASS architectures: a split GeGLU (GELU-tanh) of F32 or "
          "BF16 operands of one shape into BF16"},
    Entry{kSwiGluF16Name, Cap(P(Op::kGlu), kSwiGluF16Rules, &AcceptsSwiGluBf16, true),
          "; selectable for the build's SASS architectures: a split SwiGLU of F32 or F16 "
          "operands of one shape into F16"},
    Entry{kGeGluF16Name, Cap(P(Op::kGlu), kSwiGluF16Rules, &AcceptsGeGluBf16, true),
          "; selectable for the build's SASS architectures: a split GeGLU (GELU-tanh) of F32 or "
          "F16 operands of one shape into F16"},
    Entry{"ggml.swiglu", Cap(P(Op::kGlu), kF32Glu, &AcceptsSwiGlu, true),
          "; selectable for the build's SASS architectures: split SwiGLU, not swapped"},
    Entry{"ggml.swiglu_clamp", Cap(P(Op::kGlu), kF32Glu, &AcceptsSwiGluClamp, true),
          "; selectable for the build's SASS architectures: split clamped SwiGLU"},
    Entry{"ggml.add_id", Cap(F(FusedKind::kAddId), kAddIdRules, &AcceptsAddId, true),
          "; selectable for the build's SASS architectures: F32 rows plus their experts' F32 "
          "bias rows by I32 ids, tokens on the grid's y"},
    Entry{"ggml.swiglu_oai", Cap(P(Op::kGlu), kF32Glu, &AcceptsSwiGluOai, true),
          "; selectable for the build's SASS architectures: split gpt-oss SwiGLU"},
    Entry{kSwiGluSoftcapName, Cap(P(Op::kGlu), kF32Glu, &AcceptsSwiGluSoftcap, true),
          "; selectable for the build's SASS architectures: split softcapped SwiGLU"},
    Entry{kGluRelu2Name, Cap(P(Op::kGlu), kF32Glu, &AcceptsGluRelu2, true),
          "; selectable for the build's SASS architectures: squared ReLU (relu(x)^2)"},
    // Attention and its masks.
    Entry{kAttentionF32, F32MaskedAttention(),
          "; opt-in packed D128 MHA: transient F16 Q/K/V MMA operands and additive mask, "
          "F32 accumulation/output; finite F16 operand range must be qualified"},
    Entry{kAttentionF32D64,
          Cap(P(Op::kAttention), kF32D64Attention, &AcceptsAttentionF32D64, false, kAttentionGroup),
          "; exact F32 online-softmax flash attention at D64, optional F32 mask, MHA/GQA"},
    Entry{kAttentionF16KvD64,
          Cap(P(Op::kAttention), kF16KvD64Attention, &AcceptsAttentionF16KvD64, false,
              kAttentionGroup, 2),
          "; split-K 128-bit vectorized F16-KV decode flash attention at D64 (unmasked, nk>=512, "
          "heads<=32; planner hoists invariant F32->F16 KV converts into prologue)"},
    Entry{kAttentionTf32,
          Cap(P(Op::kAttention), kF32D64Attention, &AcceptsAttentionTf32, false, kAttentionGroup),
          "; TF32 Tensor Core flash attention at D64/72/80/88/96/112/128, F32 online softmax "
          "and output, optional F32 mask, batched MHA/GQA"},
    Entry{"ggml.state_bank_attention",
          Cap(F(FusedKind::kStateBankAttention), kStateBankAttention, &AcceptsStateBankAttention,
              false, kAttentionGroup, 0, {}, 0, {}, true),
          "; the existing flash-attention group over a proven contiguous F16 state span"},
    Entry{"ggml.flash_attn_ext.vec",
          Cap(P(Op::kAttention), kF16Attention, &AcceptsAttention64, false, kAttentionGroup, 1),
          "; selectable for the build's SASS architectures: D64 F32 query, F16 K/V/mask, "
          "256-padded cells, no sinks, softcap or ALiBi and F32 precision"},
    Entry{"ggml.flash_attn_ext.mma_common",
          Cap(P(Op::kAttention), kCommonMaskOptionalAttention, &AcceptsCommonAttention, false,
              kAttentionGroup),
          "; compiled D64/72/80/96/112/128/192 group-one MMA, F16 KV, F16 mask or none, "
          "arbitrary GQA; D256 at one query head a KV head"},
    Entry{kFlashAttnFa2Name,
          Cap(P(Op::kAttention), kFa2F16QAttention, &AcceptsFa2F16QAttention, false,
              kAttentionGroup, 1),
          "; FA2 prefill directly over F16 queries and F16 K/V, F16 mask or none"},
    Entry{"ggml.flash_attn_ext.mma_mla",
          Cap(P(Op::kAttention), kMlaF16Attention, &AcceptsMlaAttention, false, kAttentionGroup, 1),
          "; compiled D576/512 and NoPE D512/512 (V read from K) and D320/256 (GQA ratio a "
          "multiple of 32) absorbed-MLA MMA, F16 KV/mask, F32 or F16 output"},
    Entry{"ggml.flash_attn_ext.vec_common",
          Cap(P(Op::kAttention), kCommonF16Attention, &AcceptsCommonVectorAttention, false,
              kAttentionGroup),
          "; compiled D64/128/192 vector kernels with 256-padded KV cells"},
    Entry{"ggml.flash_attn_ext.vec_d256",
          Cap(P(Op::kAttention), kF16Attention, &AcceptsAttention256, false, kAttentionGroup, 2),
          "; selectable for the build's SASS architectures at head size 256"},
    Entry{"ggml.flash_attn_ext.mma_gqa2",
          Cap(P(Op::kAttention), kF16Attention, &AcceptsAttentionGqa2, false, kAttentionGroup, 1),
          "; selectable for the build's SASS architectures at head size 256"},
    Entry{"ggml.flash_attn_ext.mma",
          Cap(P(Op::kAttention), kF16Attention, &AcceptsAttentionMma, false, kAttentionGroup),
          "; selectable for the build's SASS architectures at head size 256 or 512"},
    Entry{kFlashAttnMmaWideName,
          Cap(P(Op::kAttention), kF16Attention, &AcceptsWideAttention, false, kAttentionGroup, 1),
          "; a declared D512 sparse-any recipe over bounded F16 K/V and masks"},
    Entry{kFlashAttnOwnersMlaName,
          Cap(F(FusedKind::kOwnerAttention), kOwnerAttentionMla, &AcceptsOwnerAttentionMla, false,
              {}, 2),
          "; multi-owner warp-grouped split-KV absorbed MLA decode (D=576/512, NoPE D=512/512, "
          "and D=320/256, 1..4 owners, 1..8 rows/owner, F16 or split-precision FP8 latent KV "
          "prefix views, L2-bounded total-row split-KV)"},
    Entry{kFlashAttnOwnersName,
          Cap(F(FusedKind::kOwnerAttention), kOwnerAttention, &AcceptsOwnerAttention, false, {}, 1),
          "; selectable for the build's SASS architectures: CheckFlashAttnOwners' Gemma "
          "cohorts, head sizes, cells and rows over independent F16 caches, a softcap of 0 or "
          "50, and bounded roots for two owners alone; requires a 32-lane warp"},
    Entry{kFlashAttnOwnersCommonName,
          Cap(F(FusedKind::kOwnerAttention), kOwnerAttention, &AcceptsOwnerAttentionCommon, false),
          "; compiled common-head group-one MMA; integral GQA from actual KV heads; "
          "equal-width physical carriers, finite supported F32 softcap and checked byte bounds"},
    Entry{kCausalMaskName, Cap(P(Op::kMaskBuild), kMaskPositions, &AcceptsMask, true),
          "; selectable for the build's SASS architectures: causal, window, ahead, bidirectional "
          "and decision masks"},
    Entry{"llmp.all_reduce", Cap(P(Op::kAllReduce), {}, &AcceptsAny, true), kBuilt},
    Entry{"llmp.all_gather", Cap(P(Op::kAllGather), {}, &AcceptsAny, true), kBuilt},
    Entry{"llmp.send", Cap(P(Op::kSend), {}, &AcceptsAny, true), kBuilt},
    Entry{"llmp.recv", Cap(P(Op::kRecv), {}, &AcceptsAny, true), kBuilt},
    Entry{"llmp.argmax", Cap(P(Op::kArgmax), kF32In, &AcceptsArgmax, true), kBuilt},
    Entry{"llmp.sample", Cap(P(Op::kSample), kSampleRules, &AcceptsSample, true), kBuilt},
    Entry{"llmp.mqa.lid_mask",
          Cap(F(FusedKind::kRoundedIndexMask), kDsv4LidMaskRules, &AcceptsDsv4LidMask, false, {}, 0,
              {}, 0, kDsv4LidMaskSteps),
          "; closed rounded-query score, visible selection and complete sparse mask"},
    Entry{kDsv4QHeadName,
          Cap(F(FusedKind::kRmsNormMulRope), kDsv4QHeadRules, &AcceptsDsv4QHead, true),
          "; checked packed F32 heads, normal even rotary suffix and one I32 position per token"},
    Entry{kDsv4CompressName,
          Cap(F(FusedKind::kSoftmaxPoolCompress), kDsv4CompressRules, &AcceptsDsv4Compress, true),
          "; F32 compressor values/scores, ratio 1..1024, at most 65535 blocks"},
    Entry{kHcCombName, Cap(P(Op::kHcMix), kSinkhornHcMixRules, &AcceptsSinkhornHcMix, true, {}, 1),
          "; packed F32 four-stream Sinkhorn, positive I32 iterations; native ordered reductions"},
    Entry{kSinkhornName, Cap(P(Op::kHcMix), kSinkhornHcMixRules, &AcceptsGenericSinkhorn, true),
          "; packed F32 Sinkhorn, positive U32 streams/iterations and checked signed byte extents"},
    Entry{kHcPreName, Cap(P(Op::kHcPre), kWeightedHcPreRules, &AcceptsWeightedHcPre, true),
          "; packed F32 weighted fold; the original native ordered reduction"},
    Entry{kDsv4HcPrePackedName,
          Cap(F(FusedKind::kSinkhornHcPre), kDsv4HcPreRules, &AcceptsDsv4HcPre, true, {}, 0, {}, 0,
              kDsv4HcPreSteps),
          "; full Sinkhorn carry, positive width/streams/rows and U32 iterations; "
          "checked output-funded scratch and packed carry copies"},
    Entry{kHcPostName, Cap(P(Op::kHcPost), kHcPostRules, &AcceptsHcPost, true),
          "F32 HC post with ordered native FMAs, element strides and bounded grid"},
    Entry{kDsv4HcPostNormF16Name,
          Cap(F(FusedKind::kHcNormPost), kDsv4HcPostRules, &AcceptsDsv4HcPost, true),
          "; checked F32 streams, post and flat norm"},
    Entry{kSinkhornPreCorridorName,
          Cap(F(FusedKind::kSinkhornHcInit), kSinkhornInitCorridorRules,
              &AcceptsSinkhornCorridor<false>, true),
          "; fused 4-stream Sinkhorn Init corridor: packed normed, post, and comb"},
    Entry{kSinkhornPostPreCorridorName,
          Cap(F(FusedKind::kSinkhornHcPostPre), kSinkhornPostPreCorridorRules,
              &AcceptsSinkhornCorridor<true>, true),
          "; fused 4-stream HcPost + Sinkhorn + HcPre + RmsNorm corridor: packed streams, "
          "normed, post, and comb"},
    Entry{kDsv4OutAFastPackName,
          Cap(F(FusedKind::kInverseRopeGroupedMatMul), kDsv4OutARules, &AcceptsDsv4OutA, true),
          "; paid raw-Q8 packing, inverse tail64 RoPE, staged F16/HMMA grouped output-A"},
    // Qwen3.8's fast forms (slice G3b): the MXFP8 and BF16
    // products, the n-gram tables' rows, the hyper-connections, Gated
    // DeltaNet, QSA and the routed experts.
    Entry{
        kMxfp8MulMatVecName, Cap(P(Op::kMatMul), kMxfp8Vec, &AcceptsMxfp8Vec<>, false, {}, 4),
        "; selectable for the build's SASS architectures: up to 16 columns; concrete grid padding"},
    Entry{kMxfp8SiblingsName, Mxfp8SiblingsProduct(),
          "; horizontal sibling MXFP8 multi-projection GEMV with PDL, 2..5 siblings, 1..4 rows"},
    Entry{kMxfp8VecR1W4Name, Mxfp8ScheduleCapability<Mxfp8VecSchedule::kRows1Warps4>(),
          "; narrow products within concrete grid padding; preference from GB10 CTA occupancy"},
    Entry{kMxfp8VecR2W4Name, Mxfp8ScheduleCapability<Mxfp8VecSchedule::kRows2Warps4>(),
          "; narrow products within concrete grid padding; preference from GB10 CTA occupancy and "
          "column class"},
    Entry{kMxfp8VecR4W4Name, Mxfp8ScheduleCapability<Mxfp8VecSchedule::kRows4Warps4>(),
          "; narrow products within concrete grid padding; preference from GB10 CTA occupancy and "
          "column class"},
    Entry{kMxfp8GemmName,
          NativeBlockScaled(Cap(P(Op::kMatMul), kMxfp8Gemm, &AcceptsMxfp8Gemm, false, {}, 4, {}, 0,
                                kMxfp8GemmSteps),
                            ex::kFp8Mma | ex::kBlockScaledMma),
          "; selectable on sm_121 past 4 columns, K of whole 128-value rows"},
    Entry{kMxfp8GemmAddName,
          NativeBlockScaled(Cap(F(FusedKind::kMatMulAdd), kMxfp8GemmAdd, &AcceptsMxfp8GemmAdd,
                                false, {}, 4, {}, 0, kMxfp8GemmAddSteps),
                            ex::kFp8Mma | ex::kBlockScaledMma),
          "; selectable on sm_121 past 4 columns, K of whole 128-value rows, N % 4 == 0, "
          "fused F32 residual epilogue"},
    Entry{
        kMxfp8ExpertsName,
        NativeBlockScaled(Cap(P(Op::kMatMulId), kMxfp8Experts, &AcceptsMxfp8Experts, false, {}, 4,
                              {}, 0, kMxfp8ExpertsSteps),
                          ex::kFp8Mma | ex::kBlockScaledMma),
        "; selectable on sm_121 past 16 tokens for MXFP8 expert arrays, K % 128 == 0, N % 4 == 0"},
    Entry{kMxfp8MoeGemvName,
          Cap(P(Op::kMatMulId), kMxfp8Experts, &AcceptsMxfp8ExpertsGemv, true, {}, 4,
              {.min_rows = 1, .max_rows = kMxfp8MoeGemvMaxTokens}),
          "; selectable for the build's SASS architectures: up to 4 tokens for MXFP8 expert "
          "arrays (split or scale atoms), exact F32"},
    Entry{kNvfp4GemmName,
          NativeBlockScaled(
              Cap(P(Op::kMatMul), kNvfp4Gemm, &AcceptsNvfp4Gemm, false, {}, 4, {.k_multiple = 64}),
              ex::kFp4Mma | ex::kBlockScaledMma),
          "; selectable on sm_121 for a checkpoint's declared W4A4 (policy declared_fp4_inputs) "
          "past the measured rows, K of whole 64-value atom columns"},
    Entry{kMxfp8QuantizeName, Cap(P(Op::kPrepare), kMxfp8Prepare, &AcceptsMxfp8Quantize, true),
          "; selectable on sm_121: rows of whole 128 values"},
    Entry{kGemmBf16Name, Cap(P(Op::kMatMul), kBf16Product, &AcceptsBf16MatrixProduct, false, {}, 4),
          kBuilt},
    Entry{kGemmBf16QuantName,
          Cap(P(Op::kMatMul), kQuantBf16Product, &AcceptsBf16QuantMatrixProduct, false, {}, 4),
          "; prefill (rows > 16) block-quantized weight dequant-to-half + cuBLAS GEMM"},
    Entry{kGemvBf16InvariantName,
          Cap(P(Op::kMatMul), kBf16Product, &AcceptsInvariantBf16Product, true, {}, 4),
          "; row-invariant BF16 vector recipe within checked vector resources; whole weight only"},
    // The pinned form below the plain one: a policy that ranks it (the
    // image's) takes it.
    Entry{kGemmBf16LtName, Cap(P(Op::kMatMul), kBf16Product, &AcceptsBf16LtProduct, false, {}, 3),
          kBuilt},
    Entry{
        "ggml.convert", Cap(P(Op::kConvert), kFloatConvert, &AcceptsConvert, true),
        "; selectable for the build's SASS architectures: F16/F32 casts and I32 to F32 within I32 "
        "counts"},
    Entry{kBf16Name, Cap(P(Op::kConvert), kToBf16, &AcceptsAny, true), kBuilt},
    Entry{kKvDecodeF16Name, Cap(P(Op::kConvert), kKvDecode, &AcceptsKvDecode, true),
          "; selectable for the build's SASS architectures: contiguous Q8_0, Q4_0 or MXFP4 rows of "
          "whole blocks into packed F16"},
    Entry{kQ16_0DecodeName,
          Cap(P(Op::kConvert), kQ16_0Decode, &AcceptsQ16_0Decode, true, {}, 0, {.k_multiple = 128}),
          "; selectable for the build's SASS architectures: Q16_0 128-element blocks into F32"},
    Entry{
        kQ16_0StoreName,
        Cap(P(Op::kCacheStore), kQ16_0Store, &AcceptsQ16_0Store, true, {}, 0, {.k_multiple = 128}),
        "; selectable for the build's SASS architectures: F32 rows into Q16_0 128-element blocks"},
    Entry{kNvfp4RowsName, Cap(P(Op::kGetRows), kNvfp4Table, &AcceptsNvfp4Rows, true, {}, 2),
          kBuilt},
    Entry{kQRowsName, Cap(P(Op::kGetRows), kQRowsTable, &AcceptsQRows, true, {}, 2),
          "; selectable for the build's SASS architectures: 32-value blocks of rows GGML's "
          "get_rows does not take"},
    Entry{kHcPrepName, Cap(F(FusedKind::kHcPrep), kHcPrepRules, &AcceptsHcPrepSchedule<true>, true),
          "; packed BF16 preparation within float4, 1,024-thread and eight-register-stream bounds"},
    Entry{kHcPrepScalarName,
          Cap(F(FusedKind::kHcPrep), kHcPrepRules, &AcceptsHcPrepSchedule<false>, true),
          "; scalar grid-stride preparation, checked signed storage, planned per-stream scales"},
    Entry{kHcLoName, Cap(F(FusedKind::kScaledUnary), kHcLoRules, &AcceptsHcLo, true),
          "; selectable for the build's SASS architectures: SiLU with the original finite scale"},
    Entry{kHcMixBf16Name, Cap(F(FusedKind::kHcFold), kHcFoldRules, &AcceptsHcFold, true),
          "; selectable for the build's SASS architectures: positive I32 streams within signed "
          "storage; prepared past 4 "
          "rows of whole 128-value rows"},
    Entry{kGemmBf16HcFoldName,
          Cap(F(FusedKind::kMatMulHcFold), kGemmBf16HcFoldRules, &AcceptsGemmBf16HcFold, true),
          "; BF16 hc_up GEMM/GEMV fused with 4-stream HcMixBf16 epilogue (kBf16Mma; zero gate "
          "DRAM traffic)"},
    Entry{kGemmBf16QuantHcFoldName,
          Cap(F(FusedKind::kMatMulHcFold), kGemmBf16QuantHcFoldRules, &AcceptsGemmBf16QuantHcFold,
              false),
          "; prefill (rows > 16) block-quantized hc_up dequant-to-half + fused 4-stream "
          "HcMixBf16 epilogue"},
    Entry{kHcCombineName, Cap(F(FusedKind::kHcCombine), kHcCombineRules, &AcceptsHcCombine, true),
          kBuilt},
    Entry{kPleMixName, Cap(F(FusedKind::kPleMix), kPleMixRules, &AcceptsPleMix, true), kBuilt},
    Entry{kHcNormName, Cap(F(FusedKind::kHcNorm), kHcNormRules, &AcceptsHcNorm, true),
          "; selectable for the build's SASS architectures: positive HC extents within signed byte "
          "indexing"},
    Entry{kHcMixName, Cap(F(FusedKind::kHcFold), kHcMixRules, &AcceptsHcMix, true),
          "; selectable for the build's SASS architectures: positive HC extents within signed byte "
          "indexing"},
    Entry{kSsmConvName,
          Cap(P(Op::kSsmConv), kSsmConvRules, &AcceptsSsmConv, true, {}, 0, {}, 0, kSsmConvSteps),
          "; one sequence; past 32 tokens of a partial window, its input padded"},
    Entry{kGdnConvName, Cap(F(FusedKind::kGdnConv), kGdnConvRules, &AcceptsGdnConv, true),
          "; selectable for the build's SASS architectures: F32/BF16/F16 rows, heads of 128, a "
          "kernel of 4"},
    Entry{kGdnHistoryName,
          Cap(F(FusedKind::kGdnHistory), kGdnHistoryRules, &AcceptsGdnHistory, true),
          "; positive representable F32/BF16/F16 rows and U32 taps; old history for short chunks"},
    Entry{kGdnStepName, Cap(F(FusedKind::kGdnStep), kGatedDeltaStepRules, &AcceptsGdnStep, false),
          "; selectable for the build's SASS architectures: heads of 128, up to 16 tokens"},
    Entry{kKdaFusedStepName,
          Cap(F(FusedKind::kGdnStep), kKdaFusedStepRules, &AcceptsKdaFusedStep, false, {}, 1),
          "; selectable for the build's SASS architectures: direct-state vector-gate KDA "
          "(g[d,h,t,1]) for 32-, 64-, or 128-wide heads; optional verify read-only and commit "
          "state-only"},
    Entry{kKdaFusedChunkName,
          Cap(F(FusedKind::kGdnStep), kKdaFusedStepRules, &AcceptsKdaFusedChunk, false, {}, 2),
          "; selectable for kBf16Mma devices: direct-state vector-gate KDA for 64- or 128-wide "
          "heads from 32 tokens in 32-token WY chunks on BF16-pair tensor cores"},
    Entry{kGdnOwnersConvName,
          Cap(F(FusedKind::kGdnOwnersConv), kGdnOwnersConvRules, &AcceptsGdnOwnersConv, true),
          "; selectable for the build's SASS architectures: heads of 128, a kernel of 4, 1 to 7 "
          "owners of equal rows"},
    Entry{kMlaKvPrepName, Cap(F(FusedKind::kMlaKvPrep), kMlaKvPrepRules, &AcceptsMlaKvPrep, true),
          "; fused MLA latent RMSNorm * gamma + RoPE directly into 1 to 4 owners' F16 caches"},
    Entry{kIndexerSparseMaskName,
          Cap(F(FusedKind::kIndexerSparseMask), kIndexerSparseMaskRules, &AcceptsIndexerSparseMask,
              true),
          "; fused MLA DSA indexer sparse mask expansion into F16 [read, rows]"},
    Entry{kGdnOwnersStepName,
          Cap(F(FusedKind::kGdnOwnersStep), kGdnOwnersStepRules, &AcceptsGdnOwnersStep, true),
          "; selectable for the build's SASS architectures: heads of 128, 1 to 7 owners of up to "
          "16 tokens"},
    Entry{kKdaOwnersStepName,
          Cap(F(FusedKind::kGdnOwnersStep), kGdnOwnersStepRules, &AcceptsKdaOwnersStep, true),
          "; selectable for the build's SASS architectures: vector-gate KDA (g[128,h,o*n,1]), "
          "heads of 128, 1 to 7 owners of up to 16 tokens"},
    Entry{kGdnOwnersCommitHistName,
          Cap(F(FusedKind::kGdnOwnersCommitHist), kGdnOwnersCommitHistRules,
              &AcceptsGdnOwnersCommitHist, true),
          "; multi-owner GDN commit history update with runtime per-owner keep"},
    Entry{kGdnOwnersCommitStepName,
          Cap(F(FusedKind::kGdnOwnersCommitStep), kGdnOwnersCommitStepRules,
              &AcceptsGdnOwnersCommitStep, true),
          "; multi-owner GDN commit recurrent state update with runtime per-owner keep"},
    Entry{kKdaOwnersCommitStepName,
          Cap(F(FusedKind::kGdnOwnersCommitStep), kGdnOwnersCommitStepRules,
              &AcceptsKdaOwnersCommitStep, true),
          "; multi-owner KDA commit recurrent state update with runtime per-owner keep"},
    Entry{kGdnChunkName, Cap(F(FusedKind::kGdnChunk), kGdnChunkRules, &AcceptsGdnChunk, false),
          "; selectable on sm_121 (heads of 128, a kernel of 4, from 64 tokens in the chunked "
          "recurrence's 64-token chunks; the gated norm from 1,024) and on sm_86 (F32 rows, "
          "ungated, from 2,048)"},
    Entry{
        kGdnGateProductsName,
        Cap(F(FusedKind::kGdnGateProducts), kGdnGateProductsRules, &AcceptsGdnGateProducts, false),
        "; selectable on GB10 (from 1,024 rows) and sm_86 (from 2,048): F16 alpha and beta "
        "weights (BF16's quality cell failed) of whole 128-deep rows, at most 64 heads"},
    Entry{kGdnGatesName, Cap(F(FusedKind::kGdnGates), kHcNormRules, &AcceptsGdnGates, true),
          "; selectable for the build's SASS architectures: positive heads/rows, representable F32 "
          "planes"},
    Entry{kGdnNormGateName, Cap(F(FusedKind::kNormGate), kNormGateRules, &AcceptsGdnNormGate, true),
          "; selectable for the build's SASS architectures: heads of 128"},
    Entry{kKdaDecayGateName,
          Cap(F(FusedKind::kKdaDecayGate), kKdaDecayGateRules, &AcceptsKdaDecayGate, true),
          "; selectable for the build's SASS architectures: fused F32 KDA decay gate "
          "(x + dt_b) * (a_scale * a_in) -> out_scale * sigmoid"},
    Entry{kGatedDeltaNetName,
          Cap(P(Op::kGatedDeltaNet), kGatedDeltaRules, &AcceptsGatedDelta, false),
          "; selectable for the build's SASS architectures: one sequence, heads of 16, 32, 64 or "
          "128 within launcher grid and stride bounds"},
    Entry{kGatedDeltaNetColumnsName,
          Cap(P(Op::kGatedDeltaNet), kGatedDeltaRules, &AcceptsGatedDeltaColumns, false, {}, 1),
          "; selectable for the build's SASS architectures: one sequence of 128-wide heads and a "
          "scalar gate within column-blocked grid bounds"},
    Entry{kGatedDeltaNetLanesName,
          Cap(P(Op::kGatedDeltaNet), kGatedDeltaRules, &AcceptsGatedDeltaLanes, false, {}, 2),
          "; selectable for the build's SASS architectures: one sequence of 128-wide heads, a "
          "scalar gate, past 16 tokens with 16-byte aligned operands and strides"},
    Entry{kGatedDeltaNetChunkedName,
          Cap(P(Op::kGatedDeltaNet), kGatedDeltaRules, &AcceptsGatedDeltaChunked, false, {}, 3),
          "; selectable for the build's SASS architectures: the lanes kernel's operands, from 64 "
          "tokens, in 64-token chunks on BF16-pair tensor cores"},
    Entry{kKdaStepName, Cap(P(Op::kGatedDeltaNet), kGatedDeltaRules, &AcceptsKdaStep, false, {}, 1),
          "; selectable for the build's SASS architectures: vector-gate KDA (g[d,h,t,b]) for 32-, "
          "64-, or 128-wide heads with register-tiled F32 state"},
    Entry{kKdaChunkName,
          Cap(P(Op::kGatedDeltaNet), kGatedDeltaRules, &AcceptsKdaChunk, false, {}, 2),
          "; selectable for kBf16Mma devices: vector-gate KDA for 64- or 128-wide heads from 32 "
          "tokens in 32-token WY chunks on BF16-pair tensor cores"},
    Entry{
        kGdnRectName, Cap(P(Op::kGatedDeltaNet), kGatedDeltaRules, &AcceptsGatedDeltaRect, false),
        "; selectable for the build's SASS architectures: rectangular state, heads within bounds"},
    Entry{kSsmScanName, Cap(F(FusedKind::kSsmScan), kSsmScanRules, &AcceptsSsmScan, false),
          "; selectable for the build's SASS architectures: Mamba2 SSD recurrence over [sk, sv] "
          "state"},
    Entry{kSsmDtName, Cap(F(FusedKind::kSsmDt), kSsmDtRules, &AcceptsSsmDt, true),
          "; selectable for the build's SASS architectures: fused Mamba2 clamp(softplus(dt_raw + "
          "dt_bias))"},
    Entry{kSsmGateNormName,
          Cap(F(FusedKind::kSsmGateNorm), kSsmGateNormRules, &AcceptsSsmGateNorm, true),
          "; selectable for the build's SASS architectures: fused y * silu(z) + grouped RMSNorm * "
          "w"},
    Entry{kSsmChunkName, Cap(F(FusedKind::kSsmChunk), kSsmChunkRules, &AcceptsSsmChunk, false),
          "; selectable for the build's SASS architectures: fused Mamba2 prefill conv + SSD + "
          "skip for state_size 128, head_dim % 64 == 0, >= 64 tokens"},
    Entry{kSsmOwnersConvName,
          Cap(F(FusedKind::kSsmOwnersConv), kSsmOwnersConvRules, &AcceptsSsmOwnersConv, true),
          "; selectable for the build's SASS architectures: multi-owner Mamba2 decode conv + "
          "in-place history update for 1 to 6 owners"},
    Entry{kSsmOwnersScanName,
          Cap(F(FusedKind::kSsmOwnersScan), kSsmOwnersScanRules, &AcceptsSsmOwnersScan, false),
          "; selectable for the build's SASS architectures: multi-owner Mamba2 decode SSD + skip "
          "+ in-place state update for 1 to 6 owners"},
    Entry{kQsaPrepName,
          Cap(F(FusedKind::kRmsNormMulRope), kNormMulRope, &AcceptsQsaPrep, true, {}, 1),
          "; selectable for the build's SASS architectures: the interleaved multi-section "
          "rotation of 64 dimensions over heads of 64 to 512, without frequency or amplitude "
          "scaling; lowering requires the step's typed four-section positions"},
    Entry{kQsaPoolName,
          Cap(F(FusedKind::kMeanPoolNormRopeStore), kQsaPoolRules, &AcceptsQsaPool, true),
          "; selectable for the build's SASS architectures: blocks of 1 to 32 cells, with a "
          "forward unscaled 64-dimension interleaved rotation; lowering requires canonical "
          "typed block positions/cells and stored raw keys"},
    Entry{kQsaPrepStreamingName,
          Cap(F(FusedKind::kRmsNormMulRope), kNormMulRope, &AcceptsQsaPrepStreaming, true, {}, 0),
          "; streaming warp reduction for bounded positive head widths and forward replicated "
          "IMROPE spans, offsets, frequency and amplitude scales; no temporary allocation"},
    Entry{kQsaPoolStreamingName,
          Cap(F(FusedKind::kMeanPoolNormRopeStore), kQsaPoolRules, &AcceptsQsaPoolStreaming, true),
          "; streaming ordered pooling over bounded positive ratios and widths; completed "
          "blocks only, authenticated owners and forward replicated IMROPE"},
    Entry{kQsaAttentionName,
          Cap(F(FusedKind::kBlockSparseAttention), kQsaAttnRules, &AcceptsQsaAttention, false, {},
              0, {}, 0, kQsaAttentionSteps),
          "; selectable for the build's SASS architectures: checked positive head dimensions and "
          "integral GQA ratios, selection within its tiles; lowering requires "
          "canonical typed position tables, stores and causal masks"},
    Entry{kQsaGateQuantizeName,
          Cap(F(FusedKind::kHeadGate), kHeadGateRules, &AcceptsHeadGate, true),
          "; selectable on sm_121: heads of whole 32 values into MXFP8 rows"},
    Entry{kMoeRouterName, Cap(F(FusedKind::kMoeRouter), kMoeRouterRules, &AcceptsMoeRouter, true),
          "; selectable for the build's SASS architectures: a normalized softmax top-k of up to "
          "32 of up to 1,024 experts"},
    Entry{kMoeExpertsName,
          NativeBlockScaled(Cap(F(FusedKind::kMoeExperts), kCutlassExperts, &AcceptsMoeExperts,
                                false, {}, 0, {}, 0, kMoeExpertsSteps),
                            ex::kFp4Mma | ex::kBlockScaledMma),
          "; selectable on sm_121: the CUTLASS layout's experts with their scales, SwiGLU"},
    Entry{kMxfp8MoeExpertsName,
          Cap(F(FusedKind::kMoeExperts), kMxfp8MoeExpertsRules, &AcceptsMxfp8MoeExperts, false, {},
              4, {}, 0, kMxfp8MoeExpertsSteps),
          "; fused MXFP8 routed experts (split or scale atoms): fused GLU decode GEMV + combine "
          "(<= 16 tokens) and CUTLASS grouped GEMM + sorted GLU-quantize + sorted combine on "
          "sm_121 (> 16 tokens)"},
    Entry{kMoeGluName, Cap(F(FusedKind::kMoeGlu), kF32Binary, &AcceptsMoeGlu, true), kBuilt},
    Entry{kDsv4CombineName,
          Cap(F(FusedKind::kMoeCombine), kSelectedCombineRules, &AcceptsSelectedCombine, true),
          "; packed ungated ordered-FMA combination, used 1..32, rows 1..8"},
    Entry{kMoeCombineName, Cap(F(FusedKind::kMoeCombine), kF32OrBf16In, &AcceptsGatedCombine, true),
          kBuilt},
    Entry{"llmp.vecq.grouped",
          Cap(F(FusedKind::kGroupedMatMul), kGroupedVecQRules, &AcceptsGroupedVecQ, true, {}, 0, {},
              0, kGroupedVecQSteps),
          "packed grouped F32 input, two-to-256 immutable GGML groups, one-to-eight tokens; "
          "original Q8_1 preparation and per-slot VecQ in paid activation space"},
    Entry{kVecQDenseName,
          Cap(P(Op::kMatMul), kVecQProduct, &AcceptsVecQ, true, {}, 3, {}, 0, kVecQSteps),
          "; selectable for the build's SASS architectures: up to 8 tokens"},
    Entry{kVecQGluName,
          Cap(F(FusedKind::kMatMulGlu), kVecQGlu, &AcceptsVecQ, true, {}, 3, {}, 0, kVecQSteps),
          "; selectable for the build's SASS architectures: up to 8 tokens"},
    Entry{kVecQExpertsName,
          Cap(P(Op::kMatMulId), kVecQExperts, &AcceptsVecQRouted, true, {}, 3, {}, 0, kVecQSteps),
          "; selectable for the build's SASS architectures: up to 64 (token, slot) pairs"},
    Entry{kVecQExpertsGluName,
          Cap(F(FusedKind::kMatMulIdGlu), kVecQExpertsGlu, &AcceptsVecQRouted, true, {}, 3, {}, 0,
              kVecQSteps),
          "; selectable for the build's SASS architectures: up to 64 (token, slot) pairs"},
    // Not row-invariant, and never selected: AcceptsVecQRouted refuses every
    // MatMulIdAdd (its biased epilogue measured slower), so neither decode
    // nor a verify takes it.
    Entry{kVecQExpertsAddName,
          Cap(F(FusedKind::kMatMulIdAdd), kVecQExpertsAdd, &AcceptsVecQRouted, false, {}, 3, {}, 0,
              kVecQSteps),
          "; selectable for the build's SASS architectures: up to 64 (token, slot) pairs"},
    Entry{kMulMatIdNvfp4Name,
          Cap(P(Op::kMatMulId), kNvfp4Experts, &AcceptsNvfp4Experts, false, {}, 0, {}, 0,
              kMulMatIdSteps),
          kBuilt},
    // Block-quantized KV caches (kv_quant.h).
    Entry{
        kFlashAttnVecQ8Name, Cap(P(Op::kAttention), kQ8Attention, &AcceptsQuantAttention, false),
        "; selectable for the build's SASS architectures at head size 64, 128, 256 or 512 (K's and "
        "V's), with or without F32 sinks"},
    Entry{kFlashAttnVecQ4Name, Cap(P(Op::kAttention), kQ4Attention, &AcceptsQ4Attention, false),
          "; selectable for the build's SASS architectures at head size 64, 128 or 256 (K's and "
          "V's), "
          "with or without F32 sinks"},
    Entry{kFlashAttnVecQ4_1Name,
          Cap(P(Op::kAttention), kQ4_1Attention, &AcceptsQ4_1Attention, false),
          "; selectable on FP16-MMA GPUs at head size 64 or 128 (Q4_1 K/V, no softcap), "
          "with or without F32 sinks"},
    Entry{kFlashAttnVecNvfp4Name,
          Cap(P(Op::kAttention), kNvfp4Attention, &AcceptsNvfp4Attention, false),
          "; selectable on FP16-MMA GPUs at head size 64 or 128 (NVFP4 K/V, no softcap), "
          "with or without F32 sinks"},
    Entry{kSetRowsQuantName,
          Cap(P(Op::kCacheStore), kQuantStore, &AcceptsQuantStore, true, {}, 0, {.k_multiple = 32}),
          "; selectable for the build's SASS architectures, rows of whole 32-value blocks"},
    Entry{kSetRowsQuantGroupName,
          Cap(F(FusedKind::kGroupedStores), kQuantStore, &AcceptsQuantStore, true, {}, 0,
              {.k_multiple = 32}, static_cast<std::uint16_t>(kSetRowsQuantGroupMax)),
          "; selectable for the build's SASS architectures, rows of whole 32-value blocks"},
    Entry{kRopeSetRowsQuantName,
          Cap(F(FusedKind::kRopeStore), kQuantRopeStore, &AcceptsQuantRopeStore, true, {}, 0,
              {.k_multiple = 32}),
          "; selectable for the build's SASS architectures, rows of whole 32-value blocks"},
    // Opt-in OCP E4M3 FP8 KV caches (kv_fp8.h).
    Entry{kFlashAttnVecFp8Name, Cap(P(Op::kAttention), kFp8Attention, &AcceptsFp8Attention, false),
          "; selectable for the build's SASS architectures at head size 64, 128, 256 or 512, "
          "with optional softcap and F32 sinks"},
    Entry{kFlashAttnMlaFp8Name,
          Cap(P(Op::kAttention), kMlaFp8Attention, &AcceptsMlaFp8Attention, false),
          "; selectable on Ampere+ for absorbed-MLA D576/512, D320/256 (1..4 rows), and NoPE "
          "D512/512 (1..65535 rows) E4M3 KV attention (V a prefix view of K)"},
    Entry{kSetRowsFp8Name, Cap(P(Op::kCacheStore), kFp8Store, &AcceptsFp8Store, true),
          "; selectable for the build's SASS architectures, F32 rows into E4M3 KV cache"},
    Entry{kKvDecodeFp8F16Name, Cap(P(Op::kConvert), kFp8KvDecode, &AcceptsFp8KvDecode, true),
          "; selectable for the build's SASS architectures, contiguous E4M3 KV cache to F16"},
    Entry{kMlaKvDecodeFp8F16Name, Cap(P(Op::kConvert), kFp8KvDecode, &AcceptsMlaFp8KvDecode, true),
          "; selectable for the build's SASS architectures, split-precision FP8 MLA latent cell "
          "(per-128-ch scaled E4M3 c_kv + exact F16 k_rope) unpacked to F16"},
};

const std::array<CapabilityDeclaration, kEntries.size()> kDeclarations = [] {
  std::array<CapabilityDeclaration, kEntries.size()> out{};
  for (std::size_t i = 0; i < kEntries.size(); ++i) {
    out[i] = {.name = kEntries[i].name, .capability = &kEntries[i].capability};
  }
  return out;
}();

const Entry* Find(std::string_view name) {
  const auto* const it = std::ranges::find(kEntries, name, &Entry::name);
  return it == kEntries.end() ? nullptr : &*it;
}

}  // namespace

const execution::Capability* CapabilityOf(std::string_view implementation) {
  const Entry* e = Find(implementation);
  return e == nullptr ? nullptr : &e->capability;
}

std::string_view AcceptsTextOf(std::string_view implementation) {
  const Entry* e = Find(implementation);
  return e == nullptr ? std::string_view{} : e->accepts;
}

std::span<const CapabilityDeclaration> CapabilityDeclarations() { return kDeclarations; }

std::span<const RecipeDeclaration> RecipeDeclarations() {
  static constexpr auto recipes = std::to_array<RecipeDeclaration>({
#define LLMP_GGML_NORM_RECIPE(NAME, VARIANT, CHECK, RUN) \
  {NAME, ir::Fused(ir::FusedKind::kRmsNormMul), VARIANT, 2},
#define LLMP_GGML_RECIPE(NAME, KEY, VARIANT, ARITY, CHECK, RUN) {NAME, KEY, VARIANT, ARITY},
#include "kernels/ggml/recipe_entries.inc"
#undef LLMP_GGML_RECIPE
#undef LLMP_GGML_NORM_RECIPE
  });
  return recipes;
}

namespace {
// Kernel versions past the first, by implementation: bump an entry (or add
// one at 2) when a change to what that implementation launches could move its
// measured speed, then re-measure or retire its rows in measured_ranks.h
// (tests/unit/fusion_ranks_test.cc refuses a row of another version).
struct KernelVersionEntry {
  std::string_view name;
  std::uint32_t version;
};
// 2: llmp.vecq's GB10 prefetch list matches the pinned MMVQ's and its
// prefetches compile for the GB10 only (docs/experiments/vecq-columns).
constexpr auto kKernelVersions = std::to_array<KernelVersionEntry>({
    {kMxfp8MulMatVecName, 3},
    {kMxfp8VecR1W4Name, 2},
    {kMxfp8VecR2W4Name, 2},
    {kMxfp8VecR4W4Name, 2},
    {kMxfp8GemmName, 2},
    {kVecQDenseName, 2},
    {kVecQGluName, 2},
    {kVecQExpertsName, 2},
    {kVecQExpertsGluName, 2},
    {kVecQExpertsAddName, 2},
    {"llmp.vecq.grouped", 2},
});
}  // namespace

std::uint32_t KernelVersion(std::string_view implementation) {
  const auto* const found =
      std::ranges::find(kKernelVersions, implementation, &KernelVersionEntry::name);
  return found == kKernelVersions.end() ? 1 : found->version;
}

std::vector<execution::Implementation> PlanningImplementations() {
  std::vector<execution::Implementation> out;
  out.reserve(RecipeDeclarations().size() + CapabilityDeclarations().size());
  const auto append = [&](std::string_view name, ir::OpKey op, const execution::Capability* cap) {
    const auto recipes = RecipeDeclarations();
    const auto recipe = std::ranges::find(recipes, name, &RecipeDeclaration::name);
    const auto contract = recipe == recipes.end()
                              ? std::string("ordered launches declared by capability")
                              : std::format("{}; ordered descriptor arity {}",
                                            recipe->numerical_contract, recipe->arity);
    out.push_back({.name = std::string(name),
                   .operation = op,
                   .source = "ggml",
                   .revision = "structural declarations; cannot bind executable kernels",
                   .build = "planning only",
                   .variant = std::format("{}; {}", contract, AcceptsTextOf(name)),
                   .version = KernelVersion(name),
                   .capability = cap ? std::optional(*cap) : std::nullopt});
  };
  // Retain the capability inventory's tie order. Concrete helper-only recipes
  // cannot become selectable candidates merely by being present in a registry.
  for (const auto& d : CapabilityDeclarations()) append(d.name, d.capability->op, d.capability);
  for (const auto& recipe : RecipeDeclarations())
    if (!CapabilityOf(recipe.name)) append(recipe.name, recipe.operation, nullptr);
  return out;
}

bool CompiledFor(std::uint32_t arch) {
  const std::string_view list = LLMP_GGML_CUDA_ARCHITECTURES;
  std::size_t at = 0;
  while (at < list.size()) {
    const std::size_t comma = std::min(list.find(',', at), list.size());
    const std::string_view entry = list.substr(at, comma - at);
    std::uint32_t compiled = 0;
    const auto [end, error] = std::from_chars(entry.data(), entry.data() + entry.size(), compiled);
    if (error == std::errc{} && compiled != 0) {
      const bool specific = end != entry.data() + entry.size() && *end == 'a';
      const bool is_virtual = entry.ends_with("-virtual");
      if (is_virtual
              ? (!specific && arch >= compiled)
              : (specific ? arch == compiled : (arch / 10 == compiled / 10 && arch >= compiled))) {
        return true;
      }
    }
    at = comma + 1;
  }
  return false;
}

bool CompiledForBlockScaledMma(std::uint32_t arch) {
  return ::llmp::kernels::CompiledForBlockScaledMma(arch);
}

bool BlockScaledMmaRuns(std::uint32_t arch, std::uint32_t needs) {
  const std::uint32_t required = execution::kBlockScaledMma | needs;
  return (execution::FeaturesForArch(arch) & required) == required &&
         CompiledForBlockScaledMma(arch);
}

bool MmvqRouted(format::Encoding weights, std::uint32_t arch, std::uint64_t columns) {
  // MMVQ_MAX_BATCH_SIZE (mmvq.cuh), and the compute capabilities upstream
  // tunes for (common.cuh GGML_CUDA_CC_*).
  constexpr std::uint64_t kMaxBatch = 8;
  const format::EncodingInfo& info = format::Info(weights);
  if (!info.quantized || !info.ggml.has_value() || columns == 0) {
    return false;
  }
  const std::uint32_t cc = arch * 10;
  const auto bound = [&]() -> std::uint64_t {
    switch (cc) {
      case 890:  // Ada Lovelace, tuned on RTX 4090
        if (weights == Encoding::kQ2_K) return 4;
        return weights == Encoding::kQ3_K ? 6 : kMaxBatch;
      case 1200:  // Blackwell, tuned on RTX 5090
        switch (weights) {
          case Encoding::kQ2_K:
          case Encoding::kQ3_K:
          case Encoding::kQ4_K:
            return 5;
          case Encoding::kQ5_K:
            return 6;
          case Encoding::kQ6_K:
            return 7;
          default:
            return kMaxBatch;
        }
      // Upstream's ggml_cuda_should_use_mmvq table, number for number: a model
      // of upstream's routing (this module's probe), not a llmpalooza gate.
      case 1210:  // DGX Spark GB10
        return weights == Encoding::kQ2_K ? 6 : kMaxBatch;
      case 870:  // Jetson Orin
        switch (weights) {
          case Encoding::kQ2_K:
          case Encoding::kQ3_K:
          case Encoding::kQ4_K:
          case Encoding::kQ5_K:
          case Encoding::kQ6_K:
            return 1;
          default:
            return kMaxBatch;
        }
      case 700:  // Volta
        switch (weights) {
          case Encoding::kQ2_K:
            return 4;
          case Encoding::kQ3_K:
          case Encoding::kQ5_K:
            return 6;
          case Encoding::kQ4_K:
            return 5;
          case Encoding::kQ6_K:
            return 7;
          default:
            return kMaxBatch;
        }
      default:
        return kMaxBatch;
    }
  }();
  return columns <= bound;
}

int MmvqRowsPerBlockFor(format::Encoding weights, std::uint64_t k, std::uint64_t columns) {
  const format::EncodingInfo& info = format::Info(weights);
  if (!info.quantized || !info.ggml.has_value() || columns == 0) {
    return 0;
  }
  if (columns > 1) {
    // Mirrors mmvq_rows.cu MmvqRowsPerBlock on NVIDIA multi-column dense and
    // routed launches: 2 rows per block.
    return 2;
  }
  // (qk, blocks_per_iter_1warp = vdr * 32 / qi) matching ggml-common.h & vecdotq.cuh.
  std::uint64_t qk = 0;
  std::uint64_t per_warp = 0;
  switch (weights) {
    case Encoding::kQ4_0:
    case Encoding::kQ4_1:
    case Encoding::kQ5_0:
    case Encoding::kQ5_1:
    case Encoding::kIQ4_NL:
    case Encoding::kMxfp4:
      qk = 32;
      per_warp = 16;
      break;
    case Encoding::kQ8_0:
      qk = 32;
      per_warp = 8;
      break;
    case Encoding::kNvfp4:
    case Encoding::kQ2_0:
      qk = 64;
      per_warp = 16;
      break;
    case Encoding::kQ1_0:
      qk = 128;
      per_warp = 8;
      break;
    case Encoding::kQ2_K:
    case Encoding::kQ3_K:
    case Encoding::kIQ2_XXS:
    case Encoding::kIQ2_XS:
    case Encoding::kIQ2_S:
    case Encoding::kIQ3_XXS:
    case Encoding::kIQ3_S:
    case Encoding::kIQ4_XS:
    case Encoding::kIQ1_S:
    case Encoding::kIQ1_M:
      qk = 256;
      per_warp = 4;
      break;
    case Encoding::kQ4_K:
    case Encoding::kQ5_K:
    case Encoding::kQ6_K:
      qk = 256;
      per_warp = 2;
      break;
    default:
      return 0;
  }
  // Small-K single-column MMVQ launches can pack up to 4 rows per block (nwarps).
  if (k > 0 && (k / qk) < 4U * per_warp) {
    return 4;
  }
  // Low-bit single-column MMVQ launches can pack 2 rows per block.
  const bool two_rows = weights == Encoding::kQ1_0 || weights == Encoding::kQ2_K ||
                        weights == Encoding::kQ3_K || weights == Encoding::kIQ1_S ||
                        weights == Encoding::kIQ1_M || weights == Encoding::kIQ2_S ||
                        weights == Encoding::kIQ3_S;
  return two_rows ? 2 : 1;
}

}  // namespace llmp::kernels::ggml
