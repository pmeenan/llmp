// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/validate_ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <initializer_list>
#include <limits>
#include <span>
#include <utility>

#include "ggml.h"
#include "kernels/ggml/legacy_row_geometry.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/norm_fused.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

using detail::Aligned;
using detail::AlignedEverywhere;
using detail::AllCurrent;
using detail::AllSane;
using detail::AnyEmpty;
using detail::Bound;
using detail::Current;
using detail::Disjoint;
using detail::ElementStrides;
using detail::Fits32;
using detail::IsF32;
using detail::kInt32Max;
using detail::Overlap;
using detail::Packed;
using detail::ParamF32;
using detail::Product;
using detail::Rejected;
using detail::Span;

constexpr std::array<ggml_type, 21> kQuantizedWeightTypes = {
    GGML_TYPE_Q8_0,    GGML_TYPE_Q4_K,  GGML_TYPE_Q5_K,  GGML_TYPE_Q6_K,  GGML_TYPE_IQ2_XS,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, GGML_TYPE_Q2_K,  GGML_TYPE_IQ2_XXS,
    GGML_TYPE_Q4_1,    GGML_TYPE_Q5_0,  GGML_TYPE_Q5_1,  GGML_TYPE_Q4_0,  GGML_TYPE_Q2_0,
    GGML_TYPE_Q3_K,    GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS,
};

// MarkRowPaddingReadable's bit: above every GGML_TENSOR_FLAG_* (ggml.h).
constexpr std::int32_t kRowPaddingReadable = std::int32_t{1} << 30;

// MATRIX_ROW_PADDING (common.cuh:186): the quantized products read each
// weight row in steps of this many elements.
constexpr std::int64_t kRowPadding = 512;
// QK_K: a k-quant super-block, the step of get_rows' dequantizing kernels.

// Whole-element strides whose element counts fit an int, as launchers pass
// them.
bool StridesFitInt(const ggml_tensor* tensor) {
  const std::uint64_t size = ggml_type_size(tensor->type);
  return std::ranges::all_of(tensor->nb, [size](std::size_t stride) {
    return stride % size == 0 && stride / size <= kInt32Max;
  });
}

bool ElementSpanFitsInt(const ggml_tensor* tensor) {
  const std::uint64_t size = ggml_type_size(tensor->type);
  if (size == 0) return false;
  std::uint64_t span = 0;
  for (int d = 0; d < GGML_MAX_DIMS; ++d) {
    if (tensor->ne[d] <= 0 || tensor->nb[d] % size != 0) return false;
    const std::uint64_t stride = tensor->nb[d] / size;
    if (stride > kInt32Max) return false;
    const std::uint64_t extent = static_cast<std::uint64_t>(tensor->ne[d] - 1);
    if (extent > 0 && stride > (kInt32Max - span) / extent) return false;
    span += extent * stride;
  }
  return span <= kInt32Max;
}

bool AllPacked(std::initializer_list<const ggml_tensor*> tensors) {
  return std::ranges::all_of(tensors, Packed);
}

// What the quantized products need of their weights, activations and
// output, apart from the operation's shape: rows of whole blocks read in
// 512-element steps at a 16-byte aligned base, F32 activations and output
// with contiguous rows, and element counts and strides the launchers pass as
// 32-bit (mmq.cuh:1396-1475; mmvq.cu:1404-1535).
std::expected<void, KernelFailure> CheckQuantizedOperands(const ggml_tensor* weights,
                                                          const ggml_tensor* input,
                                                          const ggml_tensor* out,
                                                          bool check_input_disjoint = true) {
  if (!Bound(weights) || !Bound(input) || !Bound(out)) {
    return Rejected("a quantized product over unbound operands");
  }
  const bool bf16_out = out->op == GGML_OP_MUL_MAT_ID && out->type == GGML_TYPE_BF16 &&
                        (weights->type == GGML_TYPE_Q2_K || weights->type == GGML_TYPE_Q3_K ||
                         weights->type == GGML_TYPE_Q4_K || weights->type == GGML_TYPE_Q5_K ||
                         weights->type == GGML_TYPE_Q6_K || weights->type == GGML_TYPE_Q8_0 ||
                         weights->type == GGML_TYPE_IQ4_NL || weights->type == GGML_TYPE_IQ4_XS);
  if (!IsQuantizedWeightType(weights->type) || !IsF32(input) || (!IsF32(out) && !bf16_out)) {
    return Rejected("a quantized product needs weights of a compiled type and F32 activations");
  }
  // The owned quant packers provide Q8_1, native FP4 for FP4 weights on an
  // explicit Q4 request (the lossy per-alias mode, D-130), and MXFP8 for
  // MXFP4 weights on an explicit F8 request (patch 0015); an undefined
  // request packs Q8_1. New upstream precision requests must not silently
  // select an unfunded path.
  const auto precision = out->op_params[3];
  if (precision != GGML_PREC_UNDEFINED && precision != GGML_PREC_Q4 && precision != GGML_PREC_Q8 &&
      precision != GGML_PREC_F8) {
    return Rejected("unsupported source precision for the owned quantized activation packer");
  }
  if (precision == GGML_PREC_F8 && weights->type != GGML_TYPE_MXFP4) {
    return Rejected("MXFP8 activations are packed for MXFP4 weights only");
  }
  if (AnyEmpty({weights, input, out}) || !AllSane({weights, input, out})) {
    return Rejected("a quantized product on an empty or unmeasurable tensor");
  }
  if (weights->ne[0] % kRowPadding != 0 &&
      (!RowPaddingReadable(weights) || weights->ne[0] % ggml_blck_size(weights->type) != 0)) {
    return Rejected(
        "quantized weight rows must be whole 512-element steps, or whole blocks whose padding "
        "the binder vouches for");
  }
  if (weights->nb[0] != ggml_type_size(weights->type) ||
      weights->nb[1] < ggml_row_size(weights->type, weights->ne[0]) || !ElementStrides(weights) ||
      !Aligned(weights, 16)) {
    return Rejected("quantized weights need rows of whole blocks at a 16-byte aligned base");
  }
  const std::size_t out_elem = bf16_out ? sizeof(ggml_bf16_t) : sizeof(float);
  if (input->nb[0] != sizeof(float) || out->nb[0] != out_elem || !ElementStrides(input) ||
      !ElementStrides(out) || !Aligned(input, sizeof(float)) || !Aligned(out, out_elem)) {
    return Rejected("a quantized product needs contiguous, aligned F32/BF16 rows");
  }
  // MMQ and both MMVQ kernels combine row/channel/sample offsets in
  // signed int quant-block indices. Checking individual strides is not
  // enough: a later expert can overflow their sum. Include the final
  // 512-value step, whose readable tail the binder funds for short rows.
  // Span counts native quant blocks, not scalar weights or bytes; unused
  // dimensions contribute no stride to it.
  const std::uint64_t tail_blocks =
      static_cast<std::uint64_t>((kRowPadding - (weights->ne[0] % kRowPadding)) % kRowPadding) /
      static_cast<std::uint64_t>(ggml_blck_size(weights->type));
  if (!StridesFitInt(weights) || Span(weights) > kInt32Max + 1 - tail_blocks ||
      !StridesFitInt(input) || !StridesFitInt(out) || Span(input) > kInt32Max ||
      Span(out) > kInt32Max) {
    return Rejected("a quantized product beyond the kernels' 32-bit indexing");
  }
  for (const ggml_tensor* tensor : {weights, input, out}) {
    for (const std::int64_t extent : tensor->ne) {
      if (std::cmp_greater(extent, kInt32Max)) {
        return Rejected("a quantized product beyond the kernels' 32-bit extents");
      }
    }
  }
  if (!AllCurrent({weights, input, out}) || !Disjoint(out, weights, /*in_place=*/false) ||
      (check_input_disjoint && !Disjoint(out, input, /*in_place=*/false))) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}

std::int32_t Hint(const ggml_tensor* node) {
  std::int32_t hint = 0;
  std::memcpy(&hint, &node->op_params[1], sizeof(hint));
  return hint;
}

// A packed F32 tensor of the node's shape, in place or not: the elementwise
// operations' common rule. `max_elements` bounds the element count the
// kernel counts in.
std::expected<void, KernelFailure> CheckElementwise(const ggml_tensor* node, ggml_op op,
                                                    std::uint64_t max_elements) {
  if (node == nullptr || node->op != op || !Bound(node) || !Bound(node->src[0])) {
    return Rejected("not a bound node of the operation");
  }
  const ggml_tensor* x = node->src[0];
  if (!IsF32(node) || !IsF32(x)) {
    return Rejected("this implementation is F32 only");
  }
  if (AnyEmpty({node, x}) || !AllSane({node, x})) {
    return Rejected("an elementwise operation on an empty or unmeasurable tensor");
  }
  if (!ggml_are_same_shape(node, x) || !AllPacked({node, x})) {
    return Rejected("an elementwise operation over packed operands of one shape");
  }
  if (std::cmp_greater(ggml_nelements(node), max_elements)) {
    return Rejected("more elements than the kernel counts");
  }
  if (!Aligned(node, sizeof(float)) || !Aligned(x, sizeof(float))) {
    return Rejected("F32 operands at misaligned addresses");
  }
  if (!AllCurrent({node, x}) || !Disjoint(node, x, /*in_place=*/true)) {
    return Rejected("a stale view, or an output overlapping the input other than in place");
  }
  return {};
}

// The kernels that launch one 256-thread block per 256 elements (clamp.cu,
// unary.cu) count elements in an int, and round the count up to whole
// blocks in an int too.
constexpr std::uint64_t kIntElements = kInt32Max - 255;

std::expected<void, KernelFailure> CheckMulMatQImpl(const ggml_tensor* node,
                                                    bool check_input_disjoint) {
  if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr ||
      node->src[1] == nullptr) {
    return Rejected("not a mul_mat node");
  }
  if (Hint(node) != GGML_HINT_NONE) {
    return Rejected("a mul_mat node with a routing hint");
  }
  const ggml_tensor* weights = node->src[0];
  const ggml_tensor* input = node->src[1];
  if (auto checked = CheckQuantizedOperands(weights, input, node, check_input_disjoint); !checked) {
    return checked;
  }
  // ggml_can_mul_mat: activations' channels and samples are whole multiples
  // of the weights'.
  if (weights->ne[0] != input->ne[0] || input->ne[2] % weights->ne[2] != 0 ||
      input->ne[3] % weights->ne[3] != 0 || node->ne[0] != weights->ne[1] ||
      node->ne[1] != input->ne[1] || node->ne[2] != input->ne[2] || node->ne[3] != input->ne[3]) {
    return Rejected("mul_mat whose shape does not follow from its operands");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMulMatQAddImpl(const ggml_tensor* product,
                                                       const ggml_tensor* add,
                                                       bool check_input_disjoint) {
  if (product == nullptr || add == nullptr || product->op != GGML_OP_MUL_MAT ||
      add->op != GGML_OP_ADD || add->src[0] == nullptr || add->src[1] == nullptr ||
      add->src[0] == add->src[1] || (add->src[0] != product && add->src[1] != product)) {
    return Rejected("not a dense MMQ product followed by an elementwise add");
  }
  if (auto checked = CheckMulMatQImpl(product, check_input_disjoint); !checked) {
    return checked;
  }
  const ggml_tensor* residual = add->src[0] == product ? add->src[1] : add->src[0];
  if (!Bound(residual) || !Bound(add) || !AllSane({residual, add}) ||
      !AllCurrent({residual, add}) || !IsF32(residual) || !IsF32(add) ||
      !ggml_are_same_shape(product, residual) || !ggml_are_same_shape(product, add) ||
      !Aligned(residual, sizeof(float)) || !Aligned(add, sizeof(float)) ||
      !StridesFitInt(residual) || !StridesFitInt(add) || !ElementSpanFitsInt(residual) ||
      !ElementSpanFitsInt(add) || residual->nb[0] != sizeof(float) || add->nb[0] != sizeof(float) ||
      residual->nb[1] % sizeof(float) != 0 || residual->nb[2] % sizeof(float) != 0 ||
      residual->nb[3] % sizeof(float) != 0 || add->nb[1] % sizeof(float) != 0 ||
      add->nb[2] % sizeof(float) != 0 || add->nb[3] % sizeof(float) != 0) {
    return Rejected("MMQ residual add requires same-shape F32 residual and destination");
  }
  if (Overlap(add, product->src[0]) || (check_input_disjoint && Overlap(add, product->src[1])) ||
      (Overlap(add, residual) &&
       (add->data != residual->data || !std::ranges::equal(add->nb, residual->nb)))) {
    return Rejected("MMQ residual add destination overlaps weights, input, or shifted residual");
  }
  return {};
}

}  // namespace

std::span<const ggml_type> QuantizedWeightTypes() { return kQuantizedWeightTypes; }

bool IsQuantizedWeightType(ggml_type type) {
  return std::ranges::find(kQuantizedWeightTypes, type) != kQuantizedWeightTypes.end();
}

void MarkRowPaddingReadable(ggml_tensor* weights) {
  if (weights != nullptr) {
    weights->flags |= kRowPaddingReadable;
  }
}

bool RowPaddingReadable(const ggml_tensor* weights) {
  return weights != nullptr && (weights->flags & kRowPaddingReadable) != 0;
}

std::expected<void, KernelFailure> CheckMmvqRowFootprint(const ggml_tensor* node,
                                                         std::int64_t rows_per_block) {
  if (node == nullptr || node->src[0] == nullptr || rows_per_block < 1 || rows_per_block > 32 ||
      node->src[0]->ne[1] < 1 || node->src[0]->ne[1] % rows_per_block != 0) {
    return Rejected("ordinary MMVQ needs whole output row blocks; use the guarded row primitive");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMulMatQ(const ggml_tensor* node) {
  return CheckMulMatQImpl(node, /*check_input_disjoint=*/true);
}

std::expected<void, KernelFailure> CheckMulMatIdQ(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_MUL_MAT_ID || node->src[0] == nullptr ||
      node->src[1] == nullptr || !Bound(node->src[2])) {
    return Rejected("not a bound mul_mat_id node");
  }
  const ggml_tensor* weights = node->src[0];
  const ggml_tensor* input = node->src[1];
  const ggml_tensor* ids = node->src[2];
  if (auto checked = CheckQuantizedOperands(weights, input, node); !checked) {
    return checked;
  }
  if (ids->type != GGML_TYPE_I32 || ggml_is_empty(ids) || !AllSane({ids}) ||
      ids->nb[0] != sizeof(std::int32_t) || !ElementStrides(ids) || !StridesFitInt(ids) ||
      !Aligned(ids, sizeof(std::int32_t))) {
    return Rejected("mul_mat_id takes I32 ids with contiguous rows");
  }
  // ggml_mul_mat_id's shapes (ggml.c:3397-3435), one sample, and what the
  // launchers assert of it (mmq.cu:207-212, mmvq.cu:1420-1423).
  const std::int64_t used = ids->ne[0];
  const std::int64_t tokens = ids->ne[1];
  if (weights->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 || input->ne[3] != 1 ||
      node->ne[3] != 1 || weights->ne[0] != input->ne[0] ||
      (input->ne[1] != used && input->ne[1] != 1) || input->ne[2] != tokens ||
      node->ne[0] != weights->ne[1] || node->ne[1] != used || node->ne[2] != tokens ||
      used > weights->ne[2]) {
    return Rejected("mul_mat_id whose shape does not follow from its operands");
  }
  if (input->nb[2] % input->nb[1] != 0 || node->nb[2] % node->nb[1] != 0) {
    return Rejected("mul_mat_id needs token strides that are whole multiples of the row strides");
  }
  const std::uint64_t dst_slots = node->nb[2] / node->nb[1];
  if (dst_slots < static_cast<std::uint64_t>(used) ||
      static_cast<std::uint64_t>(tokens) > static_cast<std::uint64_t>(kInt32Max) / dst_slots) {
    return Rejected("mul_mat_id destination token stride out of range");
  }
  if (Overlap(node, ids)) {
    return Rejected("an output overlapping the ids");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMulMatIdQ2D2r(const ggml_tensor* node) {
  if (auto checked = CheckMulMatIdQ(node); !checked) {
    return checked;
  }
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const ggml_tensor* ids = node->src[2];
  const auto assignments = Product({x->ne[2], ids->ne[0]});
  // The original worklist packs an expert and a 64-column tile in uint16
  // halves, then decodes the expert with a signed shift. Keep its high bit
  // clear. All raw strides are bounded before the launcher's arithmetic.
  if (!IsF32(node) || w->type != GGML_TYPE_Q2_K || w->ne[0] % 512 != 0 || w->ne[1] % 2 != 0 ||
      w->ne[2] > 32768 || x->ne[1] != ids->ne[0] || !ggml_is_contiguous(node) || !assignments ||
      *assignments > 65535ULL * 64ULL ||
      ((*assignments + 63) / 64) + static_cast<std::uint64_t>(w->ne[2]) > 65535 ||
      w->nb[1] > UINT32_MAX || w->nb[1] % 4 != 0 || w->nb[2] % 4 != 0 ||
      w->nb[1] > w->nb[2] / static_cast<std::uint64_t>(w->ne[1])) {
    return Rejected(
        "raw Q2_K D2R needs bounded even rows, nonoverlapping experts and per-slot input");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMulMatIdQCompact(const ggml_tensor* node) {
  return CheckMulMatIdQ(node);
}

std::expected<void, KernelFailure> CheckMulMatIdQPair(const ggml_tensor* first,
                                                      const ggml_tensor* second) {
  if (auto checked = CheckMulMatIdQ(first); !checked) {
    return checked;
  }
  if (auto checked = CheckMulMatIdQ(second); !checked) {
    return checked;
  }
  const ggml_tensor* a = first->src[0];
  const ggml_tensor* b = second->src[0];
  if (!IsF32(first) || !IsF32(second) || a->type != b->type ||
      first->op_params[3] != second->op_params[3] || first->src[1] != second->src[1] ||
      first->src[2] != second->src[2] || !std::ranges::equal(a->ne, b->ne) ||
      !std::ranges::equal(first->ne, second->ne) ||
      first->nb[2] / first->nb[1] != second->nb[2] / second->nb[1]) {
    return Rejected("paired expert products need one type, precision, shapes, activation and ids");
  }
  if (Overlap(first, second) || Overlap(first, b) || Overlap(second, a)) {
    return Rejected("paired expert outputs overlap each other or the other weights");
  }
  return {};
}

namespace {

// Gate/up expert pair of `type` over a prefill chunk of
// kDsv4StagePairMinRows to kDsv4StageMaxRows tokens, packed.
bool Dsv4ExpertPairOf(const ggml_tensor* first, const ggml_tensor* second, ggml_type type) {
  if (!CheckMulMatIdQPair(first, second)) {
    return false;
  }
  const auto* weights = first->src[0];
  const auto* source = first->src[1];
  const auto* ids = first->src[2];
  const std::int64_t tokens = source->ne[2];
  constexpr std::array<std::int64_t, 4> weight_shape{4096, 2048, 256, 1};
  const std::array<std::int64_t, 4> input_shape{4096, 1, tokens, 1};
  const std::array<std::int64_t, 4> ids_shape{6, tokens, 1, 1};
  return tokens >= kDsv4StagePairMinRows && tokens <= kDsv4StageMaxRows && weights->type == type &&
         std::ranges::equal(weights->ne, weight_shape) &&
         std::ranges::equal(source->ne, input_shape) && std::ranges::equal(ids->ne, ids_shape) &&
         AllPacked({source, first, second});
}

}  // namespace

bool IsMulMatIdQPairIq2Occ2(const ggml_tensor* first, const ggml_tensor* second) {
  return Dsv4ExpertPairOf(first, second, GGML_TYPE_IQ2_XXS);
}

bool IsMulMatIdQPairGluQ8Type(ggml_type type) {
  switch (type) {
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_Q8_0:
      return true;
    default:
      return false;
  }
}

int MulMatIdQCompactPrequantLayout(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q2_K:
      return 0;  // D2S6
    case GGML_TYPE_Q2_0:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_IQ4_NL:
      return 1;  // D4
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
      return 2;  // DS4
    default:
      return -1;
  }
}

bool IsMulMatIdQPairGluPair(const ggml_tensor* first, const ggml_tensor* second) {
  if (!CheckMulMatIdQPair(first, second)) {
    return false;
  }
  const auto* weights = first->src[0];
  const auto* source = first->src[1];
  const auto* ids = first->src[2];
  const std::int64_t tokens = source->ne[2];
  const bool is_q8_pair = IsMulMatIdQPairGluQ8Type(weights->type) && first->op_params[3] == 0;
  const bool is_mxfp4_f8 = weights->type == GGML_TYPE_MXFP4 && first->op_params[3] == GGML_PREC_F8;
  const std::int64_t min_experts = 16;
  return (is_q8_pair || is_mxfp4_f8) && weights->ne[0] >= 256 && weights->ne[0] % 256 == 0 &&
         weights->ne[1] >= 128 && weights->ne[1] % 128 == 0 && weights->ne[2] >= min_experts &&
         weights->ne[2] <= 1024 && weights->ne[3] == 1 && source->ne[0] == weights->ne[0] &&
         source->ne[1] == 1 && tokens >= kDsv4StagePairMinRows && tokens <= kDsv4StageMaxRows &&
         source->ne[3] == 1 && ids->ne[0] >= 1 && ids->ne[0] <= weights->ne[2] &&
         ids->ne[1] == tokens && ids->ne[2] == 1 && ids->ne[3] == 1 &&
         AllPacked({source, first, second});
}

float MulMatIdQPairGluLimit(const ggml_tensor* glu) {
  float limit = 0;
  std::memcpy(&limit, reinterpret_cast<const char*>(glu->op_params) + (3 * sizeof(std::int32_t)),
              sizeof(limit));
  return limit;
}

namespace {

bool IsMmqD4Type(ggml_type t) {
  switch (t) {
    case GGML_TYPE_Q2_0:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_IQ4_NL:
      return true;
    default:
      return false;
  }
}

bool IsRelu2OrClampedRelu2Op(const ggml_tensor* act) {
  if (act == nullptr || act->op != GGML_OP_CUSTOM) return false;
  const LlmpOp op = LlmpOpOf(act);
  return op == LlmpOp::kRelu2 || op == LlmpOp::kClampedRelu2;
}

float Relu2ClampScaleOf(const ggml_tensor* act) {
  if (act != nullptr && act->op == GGML_OP_CUSTOM && LlmpOpOf(act) == LlmpOp::kClampedRelu2) {
    return LlmpOpFloat(act, 0);
  }
  return 0.0F;
}

}  // namespace

bool IsMulMatIdQCompactRelu2(const ggml_tensor* up) {
  if (up == nullptr || up->op != GGML_OP_MUL_MAT_ID || up->src[0] == nullptr ||
      up->src[1] == nullptr || up->src[2] == nullptr) {
    return false;
  }
  const auto* weights = up->src[0];
  const auto* source = up->src[1];
  const auto* ids = up->src[2];
  const std::int64_t tokens = source->ne[2];
  const bool is_iq2 = weights->type == GGML_TYPE_IQ2_XXS && weights->ne[0] >= 256 &&
                      weights->ne[0] % 256 == 0 && tokens >= kDsv4StagePairMinRows;
  const bool is_mxfp4_f8 = weights->type == GGML_TYPE_MXFP4 && up->op_params[3] == GGML_PREC_F8 &&
                           weights->ne[0] >= 128 && weights->ne[0] % 32 == 0 && tokens >= 1;
  if ((!is_iq2 && !is_mxfp4_f8) || weights->ne[1] < 128 || weights->ne[1] % 128 != 0 ||
      weights->ne[2] < 1 || weights->ne[2] > 1024 || weights->ne[3] != 1 ||
      source->ne[0] != weights->ne[0] || source->ne[1] != 1 || tokens > kDsv4StageMaxRows ||
      source->ne[3] != 1 || ids->ne[0] < 1 || ids->ne[0] >= 1024 || ids->ne[0] > weights->ne[2] ||
      ids->ne[1] != tokens || ids->ne[2] != 1 || ids->ne[3] != 1) {
    return false;
  }
  constexpr std::size_t kMmqBlockElems = 128;
  constexpr std::size_t kMmqBlockBytes = 144;
  const auto columns = static_cast<std::size_t>(tokens * ids->ne[0]);
  const auto blocks = static_cast<std::size_t>(weights->ne[1]) / kMmqBlockElems;
  if (ggml_nbytes(up) < ((columns * blocks) + 128U) * kMmqBlockBytes) {
    return false;
  }
  const std::int64_t min_j = is_mxfp4_f8 ? 16 : 64;
  const std::int64_t ntj = (((tokens * ids->ne[0]) + min_j - 1) / min_j) + weights->ne[2];
  return ntj <= 65535 && IsF32(source) && IsF32(up) && AllPacked({source, up});
}

bool MulMatIdQCompactRelu2Fits(const ggml_tensor* up, const ggml_tensor* act) {
  if (!IsRelu2OrClampedRelu2Op(act) || act->src[0] != up || act->view_src != nullptr ||
      !IsMulMatIdQCompactRelu2(up)) {
    return false;
  }
  const float clamp_scale = Relu2ClampScaleOf(act);
  if (!std::isfinite(clamp_scale) || clamp_scale < 0.0F) {
    return false;
  }
  if (up->src[0]->type == GGML_TYPE_IQ2_XXS && clamp_scale > 0.0F) {
    return false;
  }
  return IsF32(act) && ggml_are_same_shape(act, up) && AllPacked({act, up});
}

std::expected<void, KernelFailure> CheckMulMatIdQCompactRelu2(const ggml_tensor* up,
                                                              const ggml_tensor* act) {
  if (!MulMatIdQCompactRelu2Fits(up, act)) {
    return Rejected(
        "not a compact IQ2_XXS or MXFP4 F8 expert product followed by its packed F32 "
        "llmp.relu2 / llmp.clamped_relu2");
  }
  if (auto checked = CheckMulMatIdQCompact(up); !checked) {
    return checked;
  }
  if (up->src[0]->type == GGML_TYPE_MXFP4 && !Aligned(up->src[0], 16)) {
    return Rejected("MXFP4 expert weights must be 16-byte aligned for block-scaled MMA");
  }
  if (LlmpOpOf(act) == LlmpOp::kClampedRelu2) {
    if (auto checked = CheckClampedRelu2(act); !checked) return checked;
  } else {
    if (auto checked = CheckRelu2(act); !checked) return checked;
  }
  if (!Bound(act) || !AllSane({act}) || !AllCurrent({act}) || !Aligned(act, 16)) {
    return Rejected("the relu2 activation is not a bound aligned tensor");
  }
  for (const ggml_tensor* other :
       std::initializer_list<const ggml_tensor*>{up, up->src[0], up->src[1], up->src[2]}) {
    if (!Disjoint(act, other, false)) {
      return Rejected("the relu2 activation overlaps the up product or its operands");
    }
  }
  return {};
}

bool MulMatIdQCompactPrequantFits(const ggml_tensor* down, const ggml_tensor* glu) {
  if (down == nullptr || glu == nullptr || down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu ||
      down->src[0] == nullptr || down->src[2] == nullptr) {
    return false;
  }
  const ggml_tensor* up = nullptr;
  std::int64_t min_tokens = kDsv4StagePairMinRows;
  if (glu->op == GGML_OP_GLU) {
    if (glu->src[1] == nullptr || down->src[2] != glu->src[1]->src[2] ||
        glu->src[1]->src[0] == nullptr || !MulMatIdQPairGluFits(glu->src[1], glu->src[0], glu)) {
      return false;
    }
    const bool q8_pair = IsMulMatIdQPairGluQ8Type(glu->src[1]->src[0]->type) &&
                         glu->src[1]->op_params[3] == 0 && down->op_params[3] == 0 &&
                         MulMatIdQCompactPrequantLayout(down->src[0]->type) >= 0;
    const bool mxfp4_f8 =
        down->src[0]->type == GGML_TYPE_MXFP4 && down->op_params[3] == GGML_PREC_F8 &&
        glu->src[1]->src[0]->type == GGML_TYPE_MXFP4 && glu->src[1]->op_params[3] == GGML_PREC_F8;
    if (!q8_pair && !mxfp4_f8) {
      return false;
    }
    up = glu->src[1];
  } else if (IsRelu2OrClampedRelu2Op(glu)) {
    if (glu->src[0] == nullptr || down->src[2] != glu->src[0]->src[2] ||
        !MulMatIdQCompactRelu2Fits(glu->src[0], glu)) {
      return false;
    }
    const bool q8_relu2 = glu->src[0]->src[0]->type == GGML_TYPE_IQ2_XXS &&
                          glu->src[0]->op_params[3] == 0 && down->op_params[3] == 0 &&
                          IsMmqD4Type(down->src[0]->type);
    const bool mxfp4_f8_relu2 =
        glu->src[0]->src[0]->type == GGML_TYPE_MXFP4 && glu->src[0]->op_params[3] == GGML_PREC_F8 &&
        down->src[0]->type == GGML_TYPE_MXFP4 && down->op_params[3] == GGML_PREC_F8;
    if (!q8_relu2 && !mxfp4_f8_relu2) {
      return false;
    }
    if (mxfp4_f8_relu2) min_tokens = 1;
    up = glu->src[0];
  } else {
    return false;
  }
  const std::int64_t tokens = glu->ne[2];
  return tokens >= min_tokens && tokens <= kDsv4StageMaxRows && down->src[0]->ne[0] >= 128 &&
         down->src[0]->ne[0] % 128 == 0 &&
         down->src[0]->ne[0] % ggml_blck_size(down->src[0]->type) == 0 &&
         down->src[0]->ne[0] == glu->ne[0] && down->src[0]->ne[1] >= 128 &&
         down->src[0]->ne[1] % 128 == 0 && down->src[0]->ne[2] == up->src[0]->ne[2] &&
         down->src[0]->ne[3] == 1 && glu->ne[1] == down->src[2]->ne[0] && glu->ne[2] == tokens &&
         glu->ne[3] == 1 && IsF32(glu) && AllPacked({glu, down});
}

bool MulMatQPairDenseFits(const ggml_tensor* a, const ggml_tensor* b) {
  if (a == nullptr || b == nullptr || a == b || a->op != GGML_OP_MUL_MAT ||
      b->op != GGML_OP_MUL_MAT || a->src[1] == nullptr || a->src[1] != b->src[1] ||
      a->src[0] == nullptr || b->src[0] == nullptr || a->src[0]->type != b->src[0]->type ||
      a->op_params[3] != b->op_params[3] || !ggml_is_quantized(a->src[0]->type)) {
    // Two products of one block-quantized type and activation precision (one
    // quantized activation layout); CheckMulMatQ admits only types with MMQ
    // instances.
    return false;
  }
  const ggml_tensor* x = a->src[1];
  return IsF32(x) && x->ne[2] == 1 && x->ne[3] == 1 && x->ne[1] >= 64 && Packed(x) &&
         a->src[0]->ne[2] == 1 && a->src[0]->ne[3] == 1 && b->src[0]->ne[2] == 1 &&
         b->src[0]->ne[3] == 1 && a->src[0]->ne[1] % 128 == 0 && b->src[0]->ne[1] % 128 == 0;
}

std::expected<void, KernelFailure> CheckMulMatQPairDense(const ggml_tensor* a,
                                                         const ggml_tensor* b) {
  if (!MulMatQPairDenseFits(a, b)) {
    return Rejected("not two dense MMQ products of one type and one packed F32 activation");
  }
  if (auto checked = CheckMulMatQ(a); !checked) {
    return checked;
  }
  if (auto checked = CheckMulMatQ(b); !checked) {
    return checked;
  }
  if (Overlap(a, b) || Overlap(a, b->src[0]) || Overlap(b, a->src[0])) {
    return Rejected("paired dense products overlap each other or the other weights");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMulMatQAdd(const ggml_tensor* product,
                                                   const ggml_tensor* add) {
  return CheckMulMatQAddImpl(product, add, /*check_input_disjoint=*/true);
}

std::expected<void, KernelFailure> CheckGluMulMatQ(const ggml_tensor* glu,
                                                   const ggml_tensor* product,
                                                   const ggml_tensor* add) {
  if (glu == nullptr || product == nullptr || glu->op != GGML_OP_GLU ||
      product->op != GGML_OP_MUL_MAT || product->src[1] != glu || glu->src[0] == nullptr ||
      glu->src[1] == nullptr || glu->src[0] == glu->src[1] || glu->op_params[1] != 0) {
    return Rejected("not an unswapped split GLU feeding a dense MMQ product");
  }
  switch (ggml_get_glu_op(glu)) {
    case GGML_GLU_OP_SWIGLU:
    case GGML_GLU_OP_GEGLU:
    case GGML_GLU_OP_SWIGLU_CLAMP:
      break;
    case GGML_GLU_OP_SWIGLU_OAI: {
      float alpha = 0.0F;
      float limit = 0.0F;
      std::memcpy(&alpha, &glu->op_params[2], sizeof(alpha));
      std::memcpy(&limit, &glu->op_params[3], sizeof(limit));
      if (alpha != 1.702F || limit != 7.0F) {
        return Rejected("unsupported SwiGLU-OAI parameters for MMQ GLU quantization");
      }
      break;
    }
    default:
      return Rejected("unsupported GLU op for MMQ GLU quantization");
  }
  if (product->op_params[3] == GGML_PREC_Q4 || product->op_params[3] == GGML_PREC_F8) {
    return Rejected("fused GLU+Q8_1 quantization requires Q8_1 MMQ activation precision");
  }
  // The fused kernel never reads or writes `glu->data`; lowering aliases the
  // elided `glu` (and `product` when `add != nullptr`) onto the final output.
  // Disjointness is checked against the actual inputs (`gate`, `up`, weights,
  // and any residual) below.
  if (auto checked = CheckMulMatQImpl(product, /*check_input_disjoint=*/false); !checked) {
    return checked;
  }
  const ggml_tensor* gate = glu->src[0];
  const ggml_tensor* up = glu->src[1];
  if (!Bound(gate) || !Bound(up) || !AllSane({gate, up}) || !AllCurrent({gate, up}) ||
      !IsF32(gate) || !IsF32(up) || !ggml_are_same_shape(gate, up) ||
      !ggml_are_same_shape(gate, glu) || !Aligned(gate, 4 * sizeof(float)) ||
      !Aligned(up, 4 * sizeof(float)) || gate->ne[0] % 4 != 0 || gate->nb[0] != sizeof(float) ||
      up->nb[0] != sizeof(float) || gate->nb[1] % (4 * sizeof(float)) != 0 ||
      up->nb[1] % (4 * sizeof(float)) != 0 || gate->nb[2] % (4 * sizeof(float)) != 0 ||
      up->nb[2] % (4 * sizeof(float)) != 0 || gate->nb[3] % (4 * sizeof(float)) != 0 ||
      up->nb[3] % (4 * sizeof(float)) != 0) {
    return Rejected("MMQ GLU quantization requires 16-byte aligned F32 gate and up tensors");
  }
  const ggml_tensor* dst = add != nullptr ? add : product;
  if (Overlap(dst, gate) || Overlap(dst, up)) {
    return Rejected("MMQ GLU product destination overlaps gate or up");
  }
  if (add != nullptr) {
    return CheckMulMatQAddImpl(product, add, /*check_input_disjoint=*/false);
  }
  return {};
}

int MulMatQGluQ8Layout(const ggml_tensor* down) {
  if (down == nullptr || down->src[0] == nullptr || down->op_params[3] == GGML_PREC_Q4 ||
      down->op_params[3] == GGML_PREC_F8) {
    return -1;
  }
  switch (down->src[0]->type) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_IQ1_S:
      return 1;  // MMQ_Q8_1_DS_LAYOUT_DS4
    case GGML_TYPE_Q2_K:
      return 2;  // MMQ_Q8_1_DS_LAYOUT_D2S6
    case GGML_TYPE_Q1_0:
    case GGML_TYPE_Q2_0:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_MXFP4:
    case GGML_TYPE_NVFP4:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_IQ4_NL:
      return 0;  // MMQ_Q8_1_DS_LAYOUT_D4
    default:
      return -1;
  }
}

bool MulMatQGluQ8Fits(const ggml_tensor* gate, const ggml_tensor* up, const ggml_tensor* glu,
                      const ggml_tensor* down) {
  if (gate == nullptr || up == nullptr || glu == nullptr || down == nullptr ||
      gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
      down->op != GGML_OP_MUL_MAT || glu->src[0] != gate || glu->src[1] != up ||
      down->src[1] != glu || glu->view_src != nullptr || MulMatQGluQ8Layout(down) < 0) {
    return false;
  }
  if (!IsF32(glu) || !Packed(glu) || glu->ne[2] != 1 || glu->ne[3] != 1 ||
      down->src[0]->ne[2] != 1 || down->src[0]->ne[3] != 1 || gate->src[0]->ne[2] != 1 ||
      gate->src[0]->ne[3] != 1 || glu->ne[0] <= 0 || glu->ne[0] % 512 != 0 || glu->ne[1] <= 1) {
    return false;
  }
  // block_q8_1_mmq is 144 bytes per 128 values, plus at most 128 * 144 + 1024
  // bytes of trailing tile-load guard padding.
  constexpr std::uint64_t kBlockBytes = 144;
  constexpr std::uint64_t kMaxPadding = (128 * kBlockBytes) + 1024;
  const auto blocks = static_cast<std::uint64_t>(glu->ne[0] / 128);
  const auto cols = static_cast<std::uint64_t>(glu->ne[1]);
  const std::uint64_t needed = (blocks * cols * kBlockBytes) + kMaxPadding;
  return ggml_nbytes(glu) >= needed;
}

std::expected<void, KernelFailure> CheckMulMatQPrequant(const ggml_tensor* product,
                                                        const ggml_tensor* add) {
  if (product == nullptr || product->op != GGML_OP_MUL_MAT || product->src[1] == nullptr ||
      MulMatQGluQ8Layout(product) < 0 || product->src[1]->ne[0] % 512 != 0 ||
      product->src[1]->ne[2] != 1 || product->src[1]->ne[3] != 1 || product->src[0]->ne[2] != 1 ||
      product->src[0]->ne[3] != 1 || !Packed(product->src[1])) {
    return Rejected("not a dense prequantized Q8_1 MMQ product");
  }
  constexpr std::uint64_t kBlockBytes = 144;
  constexpr std::uint64_t kMaxPadding = (128 * kBlockBytes) + 1024;
  const auto blocks = static_cast<std::uint64_t>(product->src[1]->ne[0] / 128);
  const auto cols = static_cast<std::uint64_t>(product->src[1]->ne[1]);
  if (ggml_nbytes(product->src[1]) < (blocks * cols * kBlockBytes) + kMaxPadding) {
    return Rejected("prequantized Q8_1 input buffer is smaller than blocks + guard padding");
  }
  if (add != nullptr) {
    return CheckMulMatQAdd(product, add);
  }
  return CheckMulMatQ(product);
}

std::expected<void, KernelFailure> CheckMulMatIdQCompactPrequant(const ggml_tensor* down) {
  if (down == nullptr || down->src[1] == nullptr ||
      !MulMatIdQCompactPrequantFits(down, down->src[1])) {
    return Rejected("not the down product of a prequantized activation write-back");
  }
  return CheckMulMatIdQCompact(down);
}

bool MulMatIdQPairGluFits(const ggml_tensor* up, const ggml_tensor* gate, const ggml_tensor* glu) {
  if (glu == nullptr || glu->op != GGML_OP_GLU || glu->src[0] != gate || glu->src[1] != up ||
      glu->view_src != nullptr || !IsMulMatIdQPairGluPair(up, gate)) {
    return false;
  }
  const ggml_glu_op op = ggml_get_glu_op(glu);
  if (op == GGML_GLU_OP_SWIGLU_CLAMP) {
    const float limit = MulMatIdQPairGluLimit(glu);
    if (!std::isfinite(limit) || limit <= 0) {
      return false;
    }
  } else if (op != GGML_GLU_OP_SWIGLU) {
    return false;
  }
  std::int32_t swapped = 0;
  std::memcpy(&swapped, reinterpret_cast<const char*>(glu->op_params) + sizeof(std::int32_t),
              sizeof(swapped));
  return swapped == 0 && IsF32(glu) && IsF32(up) && IsF32(gate) && ggml_are_same_shape(glu, up) &&
         ggml_are_same_shape(glu, gate) && AllPacked({glu, up, gate});
}

std::expected<void, KernelFailure> CheckMulMatIdQPairGlu(const ggml_tensor* up,
                                                         const ggml_tensor* gate,
                                                         const ggml_tensor* glu) {
  if (!MulMatIdQPairGluFits(up, gate, glu)) {
    return Rejected("not the IQ2 compact pair followed by its packed F32 swiglu_clamp");
  }
  if (auto checked = CheckMulMatIdQPair(up, gate); !checked) {
    return checked;
  }
  if (!Bound(glu) || !AllSane({glu}) || !AllCurrent({glu}) || !Aligned(glu, 16)) {
    return Rejected("the pair activation is not a bound aligned tensor");
  }
  for (const ggml_tensor* other : std::initializer_list<const ggml_tensor*>{
           up, gate, up->src[0], up->src[1], up->src[2], gate->src[0]}) {
    if (!Disjoint(glu, other, false)) {
      return Rejected("the pair activation overlaps a product or its operands");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckMulMatHadamard(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr || !Bound(node) ||
      !Bound(node->src[1])) {
    return Rejected("not a bound mul_mat node");
  }
  if (Hint(node) != GGML_HINT_SRC0_IS_HADAMARD) {
    return Rejected("a mul_mat node without the Hadamard hint");
  }
  const ggml_tensor* rotation = node->src[0];
  const ggml_tensor* x = node->src[1];
  const std::int64_t n = x->ne[0];
  if (!IsF32(x) || !IsF32(node)) {
    return Rejected("the Hadamard transform is F32");
  }
  if (n != 64 && n != 128 && n != 256 && n != 512) {
    return Rejected("the Hadamard transform takes rows of 64, 128, 256 or 512 elements");
  }
  if (rotation->ne[0] != n || rotation->ne[1] != n || rotation->ne[2] != 1 ||
      rotation->ne[3] != 1 || !ggml_are_same_shape(node, x)) {
    return Rejected("a Hadamard product of a square rotation, the activations' shape");
  }
  if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllPacked({node, x})) {
    return Rejected("the Hadamard transform over packed operands");
  }
  // Four rows per block (fwht.cu:73-78).
  if (ggml_nrows(x) / 4 >= static_cast<std::int64_t>(kInt32Max) || !Aligned(node, sizeof(float)) ||
      !Aligned(x, sizeof(float))) {
    return Rejected("the Hadamard transform beyond its grid, or misaligned");
  }
  if (!AllCurrent({node, x}) || !Disjoint(node, x, /*in_place=*/true)) {
    return Rejected("a stale view, or an output overlapping the input other than in place");
  }
  return {};
}

std::expected<void, KernelFailure> CheckUnary(const ggml_tensor* node) {
  if (node == nullptr) {
    return Rejected("not a node");
  }
  if (node->op == GGML_OP_UNARY) {
    switch (ggml_get_unary_op(node)) {
      case GGML_UNARY_OP_ABS:
      case GGML_UNARY_OP_SGN:
      case GGML_UNARY_OP_NEG:
      case GGML_UNARY_OP_SILU:
      case GGML_UNARY_OP_GELU:      // the tanh approximation
      case GGML_UNARY_OP_GELU_ERF:  // the exact erf form (PyTorch's GELU), not GELU_QUICK
      case GGML_UNARY_OP_TANH:
      case GGML_UNARY_OP_RELU:
      case GGML_UNARY_OP_SIGMOID:
      case GGML_UNARY_OP_EXP:
      case GGML_UNARY_OP_SOFTPLUS:
        break;
      default:
        return Rejected("a unary function this implementation does not launch");
    }
  } else if (node->op != GGML_OP_SQRT && node->op != GGML_OP_SIN && node->op != GGML_OP_COS &&
             node->op != GGML_OP_LOG) {
    return Rejected("not a unary, sqrt, sin, cos or log node");
  }
  return CheckElementwise(node, node->op, kIntElements);
}

namespace {
bool SpatialF32(const ggml_tensor* t) {
  // Upstream upscale converts strides to int and multiplies its four int
  // extents before widening. The common domain bounds complete byte spans.
  return IsF32(t) && Bound(t) && AllSane({t}) && !AnyEmpty({t}) && Packed(t) && Aligned(t, 4) &&
         Current(t) && ggml_nbytes(t) <= kInt32Max - 256;
}
}  // namespace

std::expected<void, KernelFailure> CheckConv2dF32(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CONV_2D || !SpatialF32(node) ||
      !SpatialF32(node->src[0]) || !SpatialF32(node->src[1]))
    return Rejected("direct spatial convolution requires bounded contiguous F32 operands");
  const auto* w = node->src[0];
  const auto* x = node->src[1];
  const auto* p = node->op_params;
  if ((w->ne[0] != 1 && w->ne[0] != 3) || w->ne[1] != w->ne[0] || p[0] != 1 || p[1] != 1 ||
      p[2] < 0 || p[2] > 1 || p[3] != p[2] || p[4] != 1 || p[5] != 1 ||
      !std::ranges::all_of(std::span(node->op_params).subspan(6), [](auto v) { return v == 0; }) ||
      x->ne[0] + (2 * static_cast<std::int64_t>(p[2])) < w->ne[0] ||
      x->ne[1] + (2 * static_cast<std::int64_t>(p[3])) < w->ne[1] ||
      node->ne[0] != x->ne[0] + (2 * static_cast<std::int64_t>(p[2])) - w->ne[0] + 1 ||
      node->ne[1] != x->ne[1] + (2 * static_cast<std::int64_t>(p[3])) - w->ne[1] + 1 ||
      x->ne[2] != w->ne[2] || node->ne[2] != w->ne[3] || node->ne[3] != x->ne[3] ||
      !Disjoint(node, w, false) || !Disjoint(node, x, false))
    return Rejected("direct spatial convolution geometry, parameters or output alias differ");
  return {};
}

std::expected<void, KernelFailure> CheckUpsampleNearest(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_UPSCALE || !SpatialF32(node) ||
      !SpatialF32(node->src[0]))
    return Rejected("nearest upsampling requires bounded contiguous F32 operands");
  const auto* x = node->src[0];
  // upscale_f32 converts all four output coordinates to float, including C/N.
  if (!std::ranges::all_of(node->ne, [](auto axis) { return axis <= (1LL << 24U); }) ||
      node->op_params[0] != GGML_SCALE_MODE_NEAREST ||
      !std::ranges::all_of(std::span(node->op_params).subspan(1), [](auto v) { return v == 0; }) ||
      node->ne[0] != 2 * x->ne[0] || node->ne[1] != 2 * x->ne[1] || node->ne[2] != x->ne[2] ||
      node->ne[3] != x->ne[3] || !Disjoint(node, x, false))
    return Rejected("nearest upsampling must double only width and height without aliasing");
  return {};
}

namespace {
// The pads' common domain: F32, bound and sane, a packed result disjoint
// from its source, every extent and the source's span within int.
std::expected<void, KernelFailure> CheckPadCommon(const ggml_tensor* node, ggml_op op) {
  if (node == nullptr || node->op != op || !IsF32(node) || !IsF32(node->src[0]) || !Bound(node) ||
      !Bound(node->src[0]) || !AllSane({node, node->src[0]}) || AnyEmpty({node, node->src[0]}) ||
      !Packed(node) || !Aligned(node, 4) || !Aligned(node->src[0], 4) ||
      node->src[0]->nb[0] != sizeof(float) || !detail::ElementStrides(node->src[0]) ||
      !AllCurrent({node, node->src[0]}) || !Disjoint(node, node->src[0], false) ||
      std::cmp_greater(ggml_nelements(node), kInt32Max) ||
      detail::Span(node->src[0]) > static_cast<std::uint64_t>(kInt32Max))
    return Rejected("padding between F32 tensors, the result packed and apart from its source");
  return {};
}
}  // namespace

std::expected<void, KernelFailure> CheckPad(const ggml_tensor* node) {
  if (auto checked = CheckPadCommon(node, GGML_OP_PAD); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const auto* p = node->op_params;
  for (int axis = 0; axis < 4; ++axis) {
    const auto idx = static_cast<std::ptrdiff_t>(axis) * 2;
    if (p[idx] < 0 || p[idx + 1] < 0 || node->ne[axis] != x->ne[axis] + p[idx] + p[idx + 1])
      return Rejected("zero padding's sides and extents differ");
  }
  // pad_f32's grid: ne1 on y, ne2 · ne3 on z (65,535 each).
  if (p[8] != 0 || node->ne[1] > 65535 || node->ne[2] * node->ne[3] > 65535 ||
      !std::ranges::all_of(std::span(node->op_params).subspan(9), [](auto v) { return v == 0; }))
    return Rejected("zero padding, not circular, within pad_f32's grid");
  return {};
}

std::expected<void, KernelFailure> CheckPadReflect1d(const ggml_tensor* node) {
  if (auto checked = CheckPadCommon(node, GGML_OP_PAD_REFLECT_1D); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const auto p0 = node->op_params[0];
  const auto p1 = node->op_params[1];
  if (p0 < 0 || p1 < 0 || p0 >= x->ne[0] || p1 >= x->ne[0] || node->ne[0] != x->ne[0] + p0 + p1 ||
      node->ne[1] != x->ne[1] || node->ne[2] != x->ne[2] || node->ne[3] != x->ne[3] ||
      node->ne[2] > 65535 || node->ne[3] > 65535 ||
      !std::ranges::all_of(std::span(node->op_params).subspan(2), [](auto v) { return v == 0; }))
    return Rejected("reflection of axis 0 by less than its length, within the kernel's grid");
  return {};
}

std::expected<void, KernelFailure> CheckScale(const ggml_tensor* node) {
  // A grid-stride loop over 64-bit indices (scale.cu).
  return CheckElementwise(node, GGML_OP_SCALE, std::numeric_limits<std::int64_t>::max());
}

std::expected<void, KernelFailure> CheckClamp(const ggml_tensor* node) {
  if (auto checked = CheckElementwise(node, GGML_OP_CLAMP, kIntElements); !checked) {
    return checked;
  }
  if (!(ParamF32(node, 0) <= ParamF32(node, 1))) {
    return Rejected("clamp's lower bound is above its upper bound");
  }
  return {};
}

std::expected<void, KernelFailure> CheckFill(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_FILL || !Bound(node)) {
    return Rejected("not a bound fill node");
  }
  if (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16) {
    return Rejected("fill writes F32 or F16");
  }
  if (ggml_is_empty(node) || !AllSane({node}) || !Packed(node) ||
      !Aligned(node, ggml_type_size(node->type))) {
    return Rejected("fill writes a packed, aligned, non-empty tensor");
  }
  // One 256-thread block per 256 elements (fill.cu:21-36).
  if (ggml_nelements(node) / 256 >= static_cast<std::int64_t>(kInt32Max)) {
    return Rejected("fill beyond its grid");
  }
  if (!AllCurrent({node})) {
    return Rejected("a stale view");
  }
  return {};
}

std::expected<void, KernelFailure> CheckRepeat(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_REPEAT || !Bound(node) || !Bound(node->src[0])) {
    return Rejected("not a bound repeat node");
  }
  const ggml_tensor* x = node->src[0];
  if (!IsF32(node) || !IsF32(x)) {
    return Rejected("this implementation is F32 only");
  }
  if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllPacked({node, x})) {
    return Rejected("repeat over packed operands");
  }
  // The broadcast launcher's limits, as for add (validate.h CheckBinary).
  if (!ggml_can_repeat(x, node) || !Fits32(node) || !Fits32(x) ||
      std::cmp_greater(ggml_nelements(node), std::numeric_limits<std::uint32_t>::max() - 127)) {
    return Rejected("a repeat that does not tile, or exceeds 32-bit extents");
  }
  if (!Aligned(node, sizeof(float)) || !Aligned(x, sizeof(float))) {
    return Rejected("F32 operands at misaligned addresses");
  }
  if (!AllCurrent({node, x}) || !Disjoint(node, x, /*in_place=*/true)) {
    return Rejected("a stale view, or an output overlapping the input other than in place");
  }
  return {};
}

bool IsInPlaceContiguousDim1Concat(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CONCAT || node->src[0] == nullptr ||
      node->src[1] == nullptr || node->data == nullptr || node->src[0]->data == nullptr ||
      node->src[1]->data == nullptr) {
    return false;
  }
  const ggml_tensor* a = node->src[0];
  const ggml_tensor* b = node->src[1];
  return node->op_params[0] == 1 && node->ne[2] == 1 && node->ne[3] == 1 && a->ne[2] == 1 &&
         a->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1 && a->type == node->type &&
         b->type == node->type && a->ne[0] == node->ne[0] && b->ne[0] == node->ne[0] &&
         a->ne[1] + b->ne[1] == node->ne[1] && ggml_is_contiguous(node) && ggml_is_contiguous(a) &&
         ggml_is_contiguous(b) && a->data == node->data &&
         b->data == static_cast<const std::byte*>(node->data) + ggml_nbytes(a);
}

std::expected<void, KernelFailure> CheckConcat(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CONCAT || !Bound(node) || !Bound(node->src[0]) ||
      !Bound(node->src[1])) {
    return Rejected("not a bound concat node");
  }
  const ggml_tensor* a = node->src[0];
  const ggml_tensor* b = node->src[1];
  const std::int32_t dim = node->op_params[0];
  const bool is_q8 = node->type == GGML_TYPE_Q8_0;
  if (a->type != node->type || b->type != node->type) {
    return Rejected("concat of operands of the same type");
  }
  if (is_q8) {
    if (dim <= 0 || dim > 3 || node->ne[0] % ggml_blck_size(node->type) != 0) {
      return Rejected("quantized concat along a higher dimension with whole blocks");
    }
  } else {
    if (dim < 0 || dim > 3) {
      return Rejected("concat along dimension 0 to 3");
    }
    if (ggml_is_quantized(node->type) || ggml_blck_size(node->type) != 1 ||
        (ggml_type_size(node->type) != 2 && ggml_type_size(node->type) != 4)) {
      return Rejected("concat of one unblocked 2- or 4-byte type");
    }
  }
  if (AnyEmpty({node, a, b}) || !AllSane({node, a, b})) {
    return Rejected("concat of empty or unmeasurable tensors");
  }
  // ggml_concat's shape (ggml.c:2627-2656).
  for (int i = 0; i < GGML_MAX_DIMS; ++i) {
    const std::int64_t want = i == dim ? a->ne[i] + b->ne[i] : a->ne[i];
    if ((i != dim && b->ne[i] != a->ne[i]) || node->ne[i] != want) {
      return Rejected("concat whose shape does not follow from its operands");
    }
  }
  // The contiguous kernels write the output densely, whatever its strides,
  // and count blocks in an int; the others launch a block per output row,
  // channel and sample (concat.cu:94-196). concat_cuda takes the contiguous
  // kernel (a one-dimensional grid over each sample's plane) when both
  // operands are contiguous in their first three dimensions, and two copies
  // along dimension 3 when both are contiguous (concat.cu:142-162), so only
  // the per-row kernel meets the grid's row and channel limits (RE-038).
  const std::uint64_t size = ggml_type_size(node->type);
  if (!Packed(node) || !ElementStrides(a) || !ElementStrides(b) || a->nb[0] != size ||
      b->nb[0] != size) {
    return Rejected("concat into a packed output from rows of contiguous elements");
  }
  const bool dense = dim != 3 ? ggml_is_contiguous_to_3(a) && ggml_is_contiguous_to_3(b)
                              : ggml_is_contiguous(a) && ggml_is_contiguous(b);
  if (is_q8 && !dense) {
    return Rejected("quantized concat requires contiguous operands");
  }
  const auto plane = Product({node->ne[0], node->ne[1], node->ne[2]});
  if (!plane || *plane / 256 >= kInt32Max ||
      (!dense &&
       (std::cmp_greater(node->ne[1], kInt32Max) || node->ne[2] > 65535 || node->ne[3] > 65535))) {
    return Rejected("concat beyond the kernels' grid");
  }
  const std::uint64_t align = ggml_is_quantized(node->type) ? 2 : size;
  if (!AlignedEverywhere(a, align) || !AlignedEverywhere(b, align) || !Aligned(node, align)) {
    return Rejected("concat operands at misaligned addresses");
  }
  const bool in_place_dim1 = IsInPlaceContiguousDim1Concat(node);
  if (!AllCurrent({node, a, b}) || (!in_place_dim1 && (!Disjoint(node, a, /*in_place=*/false) ||
                                                       !Disjoint(node, b, /*in_place=*/false)))) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}

std::expected<void, KernelFailure> CheckSumRows(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_SUM_ROWS || !Bound(node) || !Bound(node->src[0])) {
    return Rejected("not a bound sum_rows node");
  }
  const ggml_tensor* x = node->src[0];
  if (!IsF32(node) || !IsF32(x)) {
    return Rejected("sum_rows is F32");
  }
  if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllPacked({node, x})) {
    return Rejected("sum_rows over packed operands");
  }
  if (node->ne[0] != 1 || node->ne[1] != x->ne[1] || node->ne[2] != x->ne[2] ||
      node->ne[3] != x->ne[3]) {
    return Rejected("sum_rows whose shape does not follow from its input");
  }
  // One block per row, rows and columns counted in an int.
  if (ggml_nrows(x) > static_cast<std::int64_t>(kInt32Max) || Span(x) > kInt32Max ||
      !Aligned(node, sizeof(float)) || !Aligned(x, sizeof(float))) {
    return Rejected("sum_rows beyond its grid or 32-bit indexing, or misaligned");
  }
  if (!AllCurrent({node, x}) || !Disjoint(node, x, /*in_place=*/false)) {
    return Rejected("a stale view, or an output overlapping the input");
  }
  return {};
}

std::uint64_t ArgsortSharedBytes(const ggml_tensor* node) {
  std::uint64_t padded = 1;
  while (std::cmp_less(padded, node->src[0]->ne[0])) {
    padded *= 2;
  }
  return padded * sizeof(std::int32_t);
}

std::expected<void, KernelFailure> CheckArgsort(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_ARGSORT || !Bound(node) || !Bound(node->src[0])) {
    return Rejected("not a bound argsort node");
  }
  const ggml_tensor* x = node->src[0];
  const std::int32_t order = node->op_params[0];
  if (!IsF32(x) || node->type != GGML_TYPE_I32 ||
      (order != GGML_SORT_ORDER_ASC && order != GGML_SORT_ORDER_DESC)) {
    return Rejected("argsort of F32 rows into I32 indices, ascending or descending");
  }
  if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllPacked({node, x}) ||
      !ggml_are_same_shape(node, x)) {
    return Rejected("argsort over packed operands of one shape");
  }
  // The bitonic kernel: one block per row, a thread per padded column.
  if (x->ne[0] > 1024 || ggml_nrows(x) > static_cast<std::int64_t>(kInt32Max) ||
      Span(x) > kInt32Max) {
    return Rejected("argsort of rows longer than 1,024 takes CUB's sort upstream, not built");
  }
  if (!Aligned(node, sizeof(std::int32_t)) || !Aligned(x, sizeof(float))) {
    return Rejected("argsort operands at misaligned addresses");
  }
  if (!AllCurrent({node, x}) || !Disjoint(node, x, /*in_place=*/false)) {
    return Rejected("a stale view, or an output overlapping the input");
  }
  return {};
}

std::expected<void, KernelFailure> CheckTopK(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_TOP_K || !Bound(node) || !Bound(node->src[0])) {
    return Rejected("not a bound top_k node");
  }
  const ggml_tensor* x = node->src[0];
  if (!IsF32(x) || node->type != GGML_TYPE_I32) {
    return Rejected("top_k of F32 rows into I32 indices");
  }
  if (AnyEmpty({node, x}) || !AllSane({node, x}) || !AllPacked({node, x})) {
    return Rejected("top_k over packed operands");
  }
  if (node->ne[0] > x->ne[0] || node->ne[1] != x->ne[1] || node->ne[2] != x->ne[2] ||
      node->ne[3] != x->ne[3]) {
    return Rejected("top_k whose shape does not follow from its input");
  }
  // Rows, columns and k are passed as int (top-k.cu:17-39).
  if (std::cmp_greater(x->ne[0], kInt32Max) || std::cmp_greater(ggml_nrows(x), kInt32Max) ||
      !Aligned(node, sizeof(std::int32_t)) || !Aligned(x, sizeof(float))) {
    return Rejected("top_k beyond its 32-bit counts, or misaligned");
  }
  if (!AllCurrent({node, x}) || !Disjoint(node, x, /*in_place=*/false)) {
    return Rejected("a stale view, or an output overlapping the input");
  }
  return {};
}

namespace {
// The clamped split GLUs' shared contract (swiglu_clamp and swiglu_oai:
// unary.cu's split kernels index both alike).
std::expected<void, KernelFailure> CheckClampedGlu(const ggml_tensor* node, ggml_glu_op op);
}  // namespace

std::expected<void, KernelFailure> CheckSwiGluClamp(const ggml_tensor* node) {
  return CheckClampedGlu(node, GGML_GLU_OP_SWIGLU_CLAMP);
}
// ggml_swiglu_oai (unary.cu swiglu_oai_kernel): min(gate, limit) ·
// sigmoid(alpha · min(gate, limit)) · (clamp(up, -limit, limit) + 1).
std::expected<void, KernelFailure> CheckSwiGluOai(const ggml_tensor* node) {
  if (node != nullptr && node->op == GGML_OP_GLU &&
      ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU_OAI) {
    float alpha = 0.0f;
    float limit = 0.0f;
    std::memcpy(&alpha, node->op_params + 2, sizeof(float));
    std::memcpy(&limit, node->op_params + 3, sizeof(float));
    if (!std::isfinite(alpha) || !(limit > 0.0f) || !std::isfinite(limit) ||
        node->op_params[1] != 0)
      return Rejected("swiglu_oai with finite alpha, a positive limit, not swapped");
  }
  return CheckClampedGlu(node, GGML_GLU_OP_SWIGLU_OAI);
}

std::expected<void, KernelFailure> CheckAddId(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_ADD_ID) return Rejected("not an add_id node");
  const ggml_tensor* a = node->src[0];
  const ggml_tensor* b = node->src[1];
  const ggml_tensor* ids = node->src[2];
  if (a == nullptr || b == nullptr || ids == nullptr || !IsF32(node) || !IsF32(a) || !IsF32(b) ||
      ids->type != GGML_TYPE_I32 || !Bound(node) || !Bound(a) || !Bound(b) || !Bound(ids) ||
      !AllSane({node, a, b, ids}) || AnyEmpty({node, a, b, ids}) || !AllCurrent({node, a, b, ids}))
    return Rejected("add_id over bound F32 a and b and I32 ids, into F32");
  if (!ggml_are_same_shape(node, a) || node->ne[3] != 1 || b->ne[0] != a->ne[0] || b->ne[2] != 1 ||
      b->ne[3] != 1 || ids->ne[0] != a->ne[1] || ids->ne[1] != a->ne[2] || ids->ne[2] != 1 ||
      ids->ne[3] != 1)
    return Rejected("add_id's a [n, U, T], b [n, E] and ids [U, T]");
  if (a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) ||
      !Packed(node) || !Aligned(node, 4) || !Aligned(a, 4) || !Aligned(b, 4) || !Aligned(ids, 4))
    return Rejected("add_id reads element-strided rows and writes a packed result");
  if (std::cmp_greater(node->ne[1], kInt32Max) || node->ne[2] > 65535)
    return Rejected("add_id's grid: U on x, T at most 65,535 on y");
  if (!Disjoint(node, a, false) || !Disjoint(node, b, false) || !Disjoint(node, ids, false))
    return Rejected("add_id's result apart from its sources");
  return {};
}

namespace {
std::expected<void, KernelFailure> CheckClampedGlu(const ggml_tensor* node, ggml_glu_op op) {
  if (node == nullptr || node->op != GGML_OP_GLU || !Bound(node) || !Bound(node->src[0])) {
    return Rejected("not a bound GLU node");
  }
  if (ggml_get_glu_op(node) != op) {
    return Rejected("not this clamped SwiGLU");
  }
  const ggml_tensor* gate = node->src[0];
  const ggml_tensor* up = node->src[1];
  if (!IsF32(node) || !IsF32(gate) || (up != nullptr && !IsF32(up))) {
    return Rejected("this implementation is F32 only");
  }
  if (up != nullptr && !Bound(up)) {
    return Rejected("an unbound up operand");
  }
  const ggml_tensor* second = up != nullptr ? up : gate;
  if (AnyEmpty({node, gate, second}) || !AllSane({node, gate, second})) {
    return Rejected("a GLU over empty or unmeasurable tensors");
  }
  // The kernel indexes each operand as rows of `n` elements at its row
  // stride (unary.cu:432-449): rows contiguous, and every higher dimension
  // packed over the rows (ggml_is_contiguous_1).
  const std::int64_t n = up != nullptr ? gate->ne[0] : gate->ne[0] / 2;
  if ((up == nullptr && gate->ne[0] % 2 != 0) || node->ne[0] != n ||
      ggml_nrows(node) != ggml_nrows(gate) || !Packed(node) || gate->nb[0] != sizeof(float) ||
      !ggml_is_contiguous_1(gate) ||
      (up != nullptr && (up->nb[0] != sizeof(float) || !ggml_is_contiguous_1(up) ||
                         !ggml_are_same_shape(up, gate)))) {
    return Rejected("a clamped SwiGLU over contiguous rows into a packed output");
  }
  if (!ggml_are_same_shape(node, gate) && up != nullptr) {
    return Rejected("a split GLU's output has its operands' shape");
  }
  if (!ElementStrides(gate) || !ElementStrides(second) || !Aligned(node, sizeof(float)) ||
      !Aligned(gate, sizeof(float)) || !Aligned(second, sizeof(float))) {
    return Rejected("GLU operands at misaligned addresses or strides");
  }
  if (!AllCurrent({node, gate, second}) || !Disjoint(node, gate, /*in_place=*/false) ||
      !Disjoint(node, second, /*in_place=*/false)) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}
}  // namespace

std::expected<void, KernelFailure> CheckRopeExt(const ggml_tensor* node) {
  if (node == nullptr || (node->op != GGML_OP_ROPE && node->op != GGML_OP_ROPE_BACK) ||
      !Bound(node) || !Bound(node->src[0]) || !Bound(node->src[1])) {
    return Rejected("not a bound rope node");
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* positions = node->src[1];
  if (!IsF32(x) || !IsF32(node) || positions->type != GGML_TYPE_I32) {
    return Rejected("RoPE over F32 with I32 positions");
  }
  if (auto factors = CheckRopeFrequencyFactors(node); !factors) return factors;
  // op_params (ggml_rope_impl, ggml.c:4288-4318).
  const std::int32_t n_dims = node->op_params[1];
  const std::int32_t mode = node->op_params[2];
  const std::int32_t offset = node->op_params[15];
  const bool vision = mode == GGML_ROPE_TYPE_VISION;
  const bool multi = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE || vision;
  const float freq_base = ParamF32(node, 5);
  const float freq_scale = ParamF32(node, 6);
  const float ext_factor = ParamF32(node, 7);
  const float attn_factor = ParamF32(node, 8);
  const float beta_fast = ParamF32(node, 9);
  const float beta_slow = ParamF32(node, 10);
  if (!std::isfinite(freq_base) || !std::isfinite(freq_scale) || !std::isfinite(ext_factor) ||
      !std::isfinite(attn_factor) || !std::isfinite(beta_fast) || !std::isfinite(beta_slow) ||
      freq_base <= 0.0f || freq_scale <= 0.0f || attn_factor <= 0.0f) {
    return Rejected("RoPE requires finite parameters and positive frequency and attention scales");
  }
  if (multi && ext_factor != 0.0f) {
    return Rejected("RopeExt MROPE/IMROPE does not support YaRN ext_factor");
  }
  // Llama 3's smoothing (ext_factor < 0) takes equal factors (Llama 4: both
  // 1) as a step without a band (rope_scaled.cuh); YaRN needs a range.
  if (ext_factor != 0.0f && (node->op_params[4] <= 0 || beta_slow <= 0.0f ||
                             (ext_factor > 0.0f ? beta_fast <= beta_slow : beta_fast < beta_slow) ||
                             (ext_factor > 0.0f && freq_base == 1.0f))) {
    return Rejected(
        "RoPE frequency scaling requires positive original context and beta_fast > beta_slow > 0 "
        "(Llama 3: beta_fast >= beta_slow)");
  }
  // Word 12 of a one-dimensional mode: YaRN over an unrounded correction
  // range (lower.cc), which only the owned launcher computes.
  if (!multi && node->op_params[12] != 0 &&
      (node->op_params[12] != 1 || !(ext_factor > 0.0F) || node->op_params[11] != 0)) {
    return Rejected("an unrounded YaRN range needs YaRN and the full rotation");
  }
  if (!multi && node->op_params[11] != 0) {
    const auto active = static_cast<std::int64_t>(node->op_params[11]) - 1;
    if (active < 0 || active % 2 != 0 || active > n_dims || ext_factor != 0.0F)
      return Rejected("invalid proportional RoPE dimensions or frequency scaling");
  }
  if (!multi && (node->op_params[13] != 0 || node->op_params[14] != 0)) {
    float llama4_beta = 0.0f;
    std::memcpy(&llama4_beta, &node->op_params[13], sizeof(float));
    if (!std::isfinite(llama4_beta) || llama4_beta < 0.0f || node->op_params[14] <= 0) {
      return Rejected("invalid Llama4 query scaling parameters on RoPE");
    }
  }
  if (mode != 0 && mode != GGML_ROPE_TYPE_NEOX && !multi) {
    return Rejected("normal, NEOX, MROPE, IMROPE or vision rotation");
  }
  // rope_vision's threads cover the head's first half and pair (i, i +
  // n_dims): the head is exactly 2 · n_dims, from its first value.
  if (vision && (x->ne[0] != 2 * static_cast<std::int64_t>(n_dims) || offset != 0)) {
    return Rejected("a vision rotation over the whole head, pairs (i, i + n_dims)");
  }
  if (AnyEmpty({node, x, positions}) || !AllSane({node, x, positions})) {
    return Rejected("RoPE on an empty or unmeasurable tensor");
  }
  // The launcher asserts an even head (rope.cu:383); pairs are rotated
  // within [offset, offset + n_dims).
  if (!ggml_are_same_shape(node, x) || x->ne[0] % 2 != 0 || n_dims <= 0 || n_dims % 2 != 0 ||
      offset < 0 || offset % 2 != 0 || n_dims > x->ne[0] - offset) {
    return Rejected("RoPE over even heads, rotating an even part of each");
  }
  if (multi) {
    std::array<std::int32_t, 4> sections{};
    std::memcpy(sections.data(), &node->op_params[11], sizeof(sections));
    std::int64_t sum = 0;
    for (const std::int32_t section : sections) {
      if (section < 0) {
        return Rejected("negative rotation sections");
      }
      sum += section;
    }
    // The launcher asserts a non-empty section (rope.cu:609); the kernel
    // takes each pair's section modulo their sum.
    if (sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) {
      return Rejected("multi-section RoPE with no position section");
    }
    if (sum <= 0) {
      return Rejected("multi-section RoPE with no sections");
    }
  }
  // One position per token, or four for the multi-section modes, read
  // densely (ggml.c:4288-4297).
  const std::int64_t per_token = multi ? 4 : 1;
  if (!ggml_is_vector(positions) || positions->ne[0] != x->ne[2] * per_token ||
      positions->nb[0] != sizeof(std::int32_t) || !Aligned(positions, sizeof(std::int32_t))) {
    return Rejected("RoPE takes packed positions for each token");
  }
  // Extents and element strides pass as int; a block per row and a
  // 256-thread column per 512 elements of the head; pairs are stored as
  // one 8-byte value (rope.cu:44-116, 380-390).
  if (x->nb[0] != sizeof(float) || node->nb[0] != sizeof(float) || !StridesFitInt(x) ||
      !StridesFitInt(node) || Span(x) > kInt32Max || Span(node) > kInt32Max ||
      ggml_nrows(x) > static_cast<std::int64_t>(kInt32Max) || (x->ne[0] + 511) / 512 > 65535 ||
      !Aligned(x, sizeof(float)) || !AlignedEverywhere(node, 2 * sizeof(float))) {
    return Rejected("RoPE operands beyond the kernel's 32-bit indexing or grid, or misaligned");
  }
  if (!AllCurrent({node, x, positions}) || !Disjoint(node, x, /*in_place=*/true) ||
      Overlap(node, positions) || (node->src[2] != nullptr && Overlap(node, node->src[2]))) {
    return Rejected("a stale view, or an output overlapping an operand other than in place");
  }
  return {};
}

std::expected<void, KernelFailure> CheckGetRowsExt(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_GET_ROWS || !Bound(node) || !Bound(node->src[0]) ||
      !Bound(node->src[1])) {
    return Rejected("not a bound get_rows node");
  }
  const ggml_tensor* rows = node->src[0];
  const ggml_tensor* ids = node->src[1];
  // getrows.cu's type switch has no NVFP4 case (it aborts), so NVFP4 rows
  // are refused here rather than at launch.
  const bool quantized = IsQuantizedWeightType(rows->type) && rows->type != GGML_TYPE_NVFP4;
  const bool integers = rows->type == GGML_TYPE_I32 && node->type == GGML_TYPE_I32;
  if ((!quantized || !IsF32(node)) && !integers) {
    return Rejected("get_rows of quantized rows into F32, or of I32 rows into I32");
  }
  if (ids->type != GGML_TYPE_I32) {
    return Rejected("get_rows takes I32 ids");
  }
  if (AnyEmpty({node, rows, ids}) || !AllSane({node, rows, ids})) {
    return Rejected("get_rows on an empty or unmeasurable tensor");
  }
  // ggml_get_rows's shape (ggml.c:3959-3980); the launcher asserts one
  // sample of ids and contiguous rows (getrows.cu:450-455).
  if (rows->ne[2] != ids->ne[1] || rows->ne[3] != ids->ne[2] || ids->ne[3] != 1 ||
      node->ne[0] != rows->ne[0] || node->ne[1] != ids->ne[0] || node->ne[2] != ids->ne[1] ||
      node->ne[3] != ids->ne[2]) {
    return Rejected("get_rows whose shape does not follow from its operands");
  }
  constexpr std::int64_t kSuperBlock = 256;
  const std::int64_t step = (rows->type == GGML_TYPE_IQ4_NL || rows->type == GGML_TYPE_MXFP4)
                                ? kSuperBlock
                                : ggml_blck_size(rows->type);
  if (quantized && (step <= 0 || rows->ne[0] % step != 0)) {
    return Rejected("quantized rows must be whole quantization blocks");
  }
  if (rows->nb[0] != ggml_type_size(rows->type) || ids->nb[0] != sizeof(std::int32_t) ||
      node->nb[0] != ggml_type_size(node->type) || !ElementStrides(rows) || !ElementStrides(ids) ||
      !ElementStrides(node)) {
    return Rejected("get_rows needs contiguous rows and whole-element strides");
  }
  // A block column per id, and the ids' channels and samples counted in 32
  // bits (getrows.cu:253-254).
  const auto planes = Product({ids->ne[1], ids->ne[2]});
  if (std::cmp_greater(ids->ne[0], kInt32Max) || !planes ||
      *planes > std::numeric_limits<std::uint32_t>::max()) {
    return Rejected("get_rows ids beyond the launcher's grid");
  }
  if (!Aligned(rows, quantized ? 2 : sizeof(std::int32_t)) || !Aligned(ids, sizeof(std::int32_t)) ||
      !Aligned(node, sizeof(float))) {
    return Rejected("get_rows operands at misaligned addresses");
  }
  if (!AllCurrent({node, rows, ids}) || !Disjoint(node, rows, /*in_place=*/false) ||
      !Disjoint(node, ids, /*in_place=*/false)) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}

std::expected<void, KernelFailure> CheckSetRowsExt(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_SET_ROWS || !Bound(node) || !Bound(node->src[0]) ||
      !Bound(node->src[1])) {
    return Rejected("not a bound set_rows node");
  }
  const ggml_tensor* values = node->src[0];
  const ggml_tensor* ids = node->src[1];
  const bool types = (values->type == GGML_TYPE_F32 &&
                      (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16 ||
                       node->type == GGML_TYPE_BF16)) ||
                     (values->type == GGML_TYPE_F16 && node->type == GGML_TYPE_F16) ||
                     (values->type == GGML_TYPE_BF16 && node->type == GGML_TYPE_BF16);
  if (!types || (ids->type != GGML_TYPE_I32 && ids->type != GGML_TYPE_I64)) {
    return Rejected(
        "set_rows of F32 into float rows, or same-type F16/BF16 rows, at I32 or I64 indices");
  }
  if (AnyEmpty({node, values, ids}) || !AllSane({node, values, ids})) {
    return Rejected("set_rows on an empty or unmeasurable tensor");
  }
  // ggml_set_rows's shape (ggml.c): a row of values per index, the ids'
  // channels and samples broadcast over the values'.
  if (values->ne[0] != node->ne[0] || values->ne[1] != ids->ne[0] || ids->ne[3] != 1 ||
      values->ne[2] % ids->ne[1] != 0 || values->ne[3] % ids->ne[2] != 0 ||
      node->ne[2] != values->ne[2] || node->ne[3] != values->ne[3]) {
    return Rejected("set_rows whose shape does not follow from its operands");
  }
  if (values->nb[0] != ggml_type_size(values->type) || node->nb[0] != ggml_type_size(node->type) ||
      ids->nb[0] != ggml_type_size(ids->type) || !ElementStrides(values) || !ElementStrides(node) ||
      !ElementStrides(ids)) {
    return Rejected("set_rows needs contiguous rows and whole-element strides");
  }
  // One thread per value, whose flat index the kernel splits with 32-bit
  // division (set-rows.cu:136-157, 188-189).
  if (std::cmp_greater(ggml_nelements(values), std::numeric_limits<std::uint32_t>::max())) {
    return Rejected("set_rows beyond the kernel's 32-bit indexing");
  }
  if (!Aligned(values, ggml_type_size(values->type)) ||
      !Aligned(node, ggml_type_size(node->type)) || !Aligned(ids, ggml_type_size(ids->type))) {
    return Rejected("set_rows operands at misaligned addresses");
  }
  if (!AllCurrent({node, values, ids}) || Overlap(node, values) || Overlap(node, ids)) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}

std::expected<void, KernelFailure> CheckSsmConv(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_SSM_CONV || !Bound(node) || !Bound(node->src[0]) ||
      !Bound(node->src[1])) {
    return Rejected("not a bound ssm_conv node");
  }
  const ggml_tensor* window = node->src[0];
  const ggml_tensor* weights = node->src[1];
  if (!IsF32(node) || !IsF32(window) || !IsF32(weights)) {
    return Rejected("ssm_conv is F32");
  }
  if (AnyEmpty({node, window, weights}) || !AllSane({node, window, weights})) {
    return Rejected("ssm_conv on an empty or unmeasurable tensor");
  }
  const std::int64_t conv = weights->ne[0];
  const std::int64_t channels = weights->ne[1];
  const std::int64_t tokens = node->ne[1];
  // ggml_ssm_conv's shape (ggml.c:5664-5690) and the launcher's kernel sizes
  // and 128-channel blocks (ssm-conv.cu:124-158).
  if (weights->ne[2] != 1 || weights->ne[3] != 1 || window->ne[3] != 1 || node->ne[3] != 1 ||
      window->ne[1] != channels || window->ne[0] != conv - 1 + tokens || node->ne[0] != channels ||
      node->ne[2] != window->ne[2]) {
    return Rejected("ssm_conv whose shape does not follow from its operands");
  }
  if (conv != 3 && conv != 4 && conv != 5 && conv != 9 && conv != 15) {
    return Rejected("ssm_conv takes kernels of 3, 4, 5, 9 or 15");
  }
  if (channels % 128 != 0) {
    return Rejected("ssm_conv takes channels in blocks of 128");
  }
  // Past 32 tokens the launcher runs ssm_conv_long_token_f32, whose blocks
  // each load conv - 1 + 32 columns of every row whatever tokens are left
  // (ssm-conv.cu:81-101): the last block reads up to 31 floats past the
  // window unless the tokens are whole 32-token blocks (RE-032).
  if (tokens > 32 && tokens % 32 != 0) {
    return Rejected(
        "ssm_conv past 32 tokens takes whole 32-token blocks (its last block loads past the "
        "window otherwise, RE-032)");
  }
  // Packed windows, contiguous weight rows, and every stride and index an
  // int (ssm-conv.cu:5-99, 181-184).
  if (!Packed(window) || weights->nb[0] != sizeof(float) || node->nb[0] != sizeof(float) ||
      !ElementStrides(weights) || !ElementStrides(node) || !StridesFitInt(weights) ||
      Span(window) > kInt32Max || Span(weights) > kInt32Max || Span(node) > kInt32Max ||
      std::cmp_greater(window->ne[2], kInt32Max) || channels / 128 > 65535 ||
      (tokens + 31) / 32 > 65535) {
    return Rejected("ssm_conv operands beyond the kernel's 32-bit indexing or grid");
  }
  // Bytes pass as int too.
  for (const ggml_tensor* tensor : {window, weights, node}) {
    for (int i = 0; i < 3; ++i) {
      if (tensor->nb[i] > kInt32Max) {
        return Rejected("ssm_conv strides beyond an int");
      }
    }
  }
  if (!Aligned(window, sizeof(float)) || !Aligned(weights, sizeof(float)) ||
      !Aligned(node, sizeof(float))) {
    return Rejected("ssm_conv operands at misaligned addresses");
  }
  if (!AllCurrent({node, window, weights}) || !Disjoint(node, window, /*in_place=*/false) ||
      !Disjoint(node, weights, /*in_place=*/false)) {
    return Rejected("a stale view, or an output overlapping an operand");
  }
  return {};
}

std::expected<void, KernelFailure> CheckGatedDeltaNet(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_GATED_DELTA_NET || !Bound(node)) {
    return Rejected("not a bound gated_delta_net node");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* g = node->src[3];
  const ggml_tensor* beta = node->src[4];
  const ggml_tensor* state = node->src[5];
  for (const ggml_tensor* tensor : {q, k, v, g, beta, state}) {
    if (!Bound(tensor) || !IsF32(tensor)) {
      return Rejected("gated_delta_net takes bound F32 operands");
    }
  }
  if (!IsF32(node) || AnyEmpty({node, q, k, v, g, beta, state}) ||
      !AllSane({node, q, k, v, g, beta, state})) {
    return Rejected("gated_delta_net on an empty or unmeasurable tensor");
  }
  const std::int64_t s = v->ne[0];
  const std::int64_t heads = v->ne[1];
  const std::int64_t tokens = v->ne[2];
  const std::int64_t seqs = v->ne[3];
  const std::int32_t snapshots = node->op_params[0];
  if (s != 16 && s != 32 && s != 64 && s != 128) {
    return Rejected("gated_delta_net takes heads of 16, 32, 64 or 128");
  }
  // ggml_gated_delta_net's shapes (ggml.c:6371-6420) and the launcher's
  // assertions (gated_delta_net.cu:238-273): query and key heads divide the
  // value heads, query and key sequences divide the value sequences.
  if (!ggml_are_same_shape(q, k) || q->ne[0] != s || q->ne[2] != tokens || heads % q->ne[1] != 0 ||
      seqs % q->ne[3] != 0 || (g->ne[0] != 1 && g->ne[0] != s) || g->ne[1] != heads ||
      g->ne[2] != tokens || g->ne[3] != seqs || beta->ne[0] != 1 || beta->ne[1] != heads ||
      beta->ne[2] != tokens || beta->ne[3] != seqs || state->ne[0] != s || state->ne[1] != s ||
      state->ne[2] != heads || state->ne[3] != seqs || snapshots < 1) {
    return Rejected("gated_delta_net whose shapes do not follow ggml_gated_delta_net's");
  }
  const auto rows = Product({tokens, seqs});
  const auto state_rows = Product({snapshots, s, seqs});
  if (!rows || !state_rows || node->ne[0] != s * heads ||
      std::cmp_not_equal(node->ne[1], *rows + *state_rows) || node->ne[2] != 1 ||
      node->ne[3] != 1 || !Packed(node)) {
    return Rejected("gated_delta_net writes the packed attention and state snapshots");
  }
  if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(v) || !ggml_are_same_stride(q, k) ||
      !Packed(g) || !Packed(beta) || !Packed(state) || !ElementStrides(q) || !ElementStrides(v)) {
    return Rejected("gated_delta_net needs contiguous rows and packed gate, beta and state");
  }
  // One block per value head, sequence and 4 value columns (y and z
  // bounded by 65,535); fast divisors of the query heads and the sequence
  // ratio (32-bit).
  if (seqs > 65535 || std::cmp_greater(heads, kInt32Max) ||
      std::cmp_greater(q->ne[1], std::numeric_limits<std::uint32_t>::max())) {
    return Rejected("gated_delta_net beyond its grid");
  }
  if (!Aligned(node, sizeof(float))) {
    return Rejected("gated_delta_net output at a misaligned address");
  }
  for (const ggml_tensor* tensor : {q, k, v, g, beta, state}) {
    if (!Aligned(tensor, sizeof(float)) || !Disjoint(node, tensor, /*in_place=*/false)) {
      return Rejected("gated_delta_net operands misaligned, or overlapping the output");
    }
  }
  if (!AllCurrent({node, q, k, v, g, beta, state})) {
    return Rejected("a stale view");
  }
  return {};
}

std::expected<void, KernelFailure> CheckLightningIndexer(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_LIGHTNING_INDEXER || !Bound(node)) {
    return Rejected("not a bound lightning_indexer node");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* w = node->src[2];
  const ggml_tensor* mask = node->src[3];
  if (!Bound(q) || !Bound(k) || !Bound(w) || !Bound(mask)) {
    return Rejected("lightning_indexer over unbound operands");
  }
  if (!IsF32(node) || !IsF32(q) || !IsF32(w) || k->type != GGML_TYPE_F16 ||
      mask->type != GGML_TYPE_F16) {
    return Rejected("lightning_indexer of F32 queries and weights over F16 keys and mask");
  }
  if (AnyEmpty({node, q, k, w, mask}) || !AllSane({node, q, k, w, mask})) {
    return Rejected("lightning_indexer on an empty or unmeasurable tensor");
  }
  // ggml_lightning_indexer's shapes (ggml.c:6428-6460) and the kernels the
  // launcher has (lightning-indexer.cu:504-666 at llama.cpp b12318).
  if (q->ne[0] != 128 || (q->ne[1] != 64 && q->ne[1] != 32) || k->ne[0] != 128 || k->ne[1] != 1 ||
      w->ne[0] != q->ne[1] || w->ne[1] != q->ne[2] || w->ne[2] != 1 || mask->ne[0] != k->ne[2] ||
      mask->ne[1] != q->ne[2] || mask->ne[2] != 1 || q->ne[3] != k->ne[3] || k->ne[3] != w->ne[3] ||
      w->ne[3] % mask->ne[3] != 0 || node->ne[0] != k->ne[2] || node->ne[1] != q->ne[2] ||
      node->ne[2] != 1 || node->ne[3] != q->ne[3]) {
    return Rejected("lightning_indexer whose shapes do not follow ggml_lightning_indexer's");
  }
  // Contiguous rows; the output neither transposed nor permuted; every
  // non-first stride of the queries and keys a multiple of 16 bytes
  // (lightning-indexer.cu:527-536, 696-705 at llama.cpp b12318).
  if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(ggml_fp16_t) || w->nb[0] != sizeof(float) ||
      mask->nb[0] != sizeof(ggml_fp16_t) || node->nb[0] != sizeof(float) ||
      node->nb[0] > node->nb[1] || node->nb[1] > node->nb[2] || node->nb[2] > node->nb[3] ||
      !AlignedEverywhere(q, 16) || !AlignedEverywhere(k, 16) || !ElementStrides(w) ||
      !ElementStrides(mask) || !ElementStrides(node) || !Aligned(w, sizeof(float)) ||
      !Aligned(mask, sizeof(ggml_fp16_t)) || !Aligned(node, sizeof(float))) {
    return Rejected("lightning_indexer needs contiguous, aligned rows");
  }
  // Extents pass as int; a block per 32 cells, batch row and stream.
  if (q->ne[2] > 65535 || q->ne[3] > 65535 ||
      k->ne[2] > static_cast<std::int64_t>(kInt32Max) - 64) {
    return Rejected("lightning_indexer beyond its grid");
  }
  if (!AllCurrent({node, q, k, w, mask})) {
    return Rejected("a stale view");
  }
  for (const ggml_tensor* tensor : {q, k, w, mask}) {
    if (!Disjoint(node, tensor, /*in_place=*/false)) {
      return Rejected("an output overlapping an operand");
    }
  }
  return {};
}

namespace {

// Upstream dsv4-hc.cu's dsv4_hc_comb_f32 has DSV4_HC = 4 fixed in its grid.
constexpr std::int64_t kStreams = 4;

std::expected<void, KernelFailure> CheckHcOperands(const ggml_tensor* node, ggml_op op,
                                                   std::initializer_list<const ggml_tensor*> in) {
  if (node == nullptr || node->op != op || !Bound(node)) {
    return Rejected("not a bound hyper-connection node");
  }
  for (const ggml_tensor* tensor : in) {
    if (!Bound(tensor) || !IsF32(tensor) || ggml_is_empty(tensor) || !AllSane({tensor}) ||
        !ElementStrides(tensor) || !Aligned(tensor, sizeof(float)) || !Current(tensor) ||
        !Disjoint(node, tensor, /*in_place=*/false)) {
      return Rejected("hyper-connection operands: bound, aligned F32, apart from the output");
    }
  }
  if (!IsF32(node) || ggml_is_empty(node) || !AllSane({node}) || !ElementStrides(node) ||
      !Aligned(node, sizeof(float)) || !Current(node)) {
    return Rejected("a hyper-connection writes aligned F32");
  }
  return {};
}

}  // namespace

std::expected<void, KernelFailure> CheckHcComb(const ggml_tensor* node) {
  if (node == nullptr) {
    return Rejected("not a node");
  }
  const ggml_tensor* mixes = node->src[0];
  const ggml_tensor* scale = node->src[1];
  const ggml_tensor* base = node->src[2];
  if (auto checked = CheckHcOperands(node, GGML_OP_DSV4_HC_COMB, {mixes, scale, base}); !checked) {
    return checked;
  }
  constexpr std::int64_t kMix = (2 + kStreams) * kStreams;
  if (mixes->ne[0] != kMix || mixes->ne[2] != 1 || mixes->ne[3] != 1 || scale->ne[0] < 3 ||
      base->ne[0] != kMix || node->ne[0] != kStreams || node->ne[1] != kStreams ||
      node->ne[2] != mixes->ne[1] || node->ne[3] != 1 || node->op_params[1] <= 0) {
    return Rejected("hc_comb whose shapes do not follow ggml_dsv4_hc_comb's");
  }
  if (mixes->ne[1] / 256 >= static_cast<std::int64_t>(kInt32Max)) {
    return Rejected("hc_comb beyond its grid");
  }
  return {};
}

std::expected<void, KernelFailure> CheckHcPre(const ggml_tensor* node) {
  if (node == nullptr) {
    return Rejected("not a node");
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* weights = node->src[1];
  if (auto checked = CheckHcOperands(node, GGML_OP_DSV4_HC_PRE, {x, weights}); !checked) {
    return checked;
  }
  const std::int64_t streams = x->ne[1];
  if (streams < 1 || x->ne[3] != 1 || weights->ne[0] != streams || weights->ne[1] != x->ne[2] ||
      weights->ne[2] != 1 || weights->ne[3] != 1 || node->ne[0] != x->ne[0] ||
      node->ne[1] != x->ne[2] || node->ne[2] != 1 || node->ne[3] != 1) {
    return Rejected("hc_pre whose shapes do not follow ggml_dsv4_hc_pre's");
  }
  if (node->op_params[1] != 0 || detail::ParamF32(node, 0) != 1.0f) {
    return Rejected("hc_pre parameters unsupported");
  }
  const auto threads = Product({x->ne[0], x->ne[2]});
  if (!threads || *threads / 256 >= kInt32Max) {
    return Rejected("hc_pre beyond its grid");
  }
  return {};
}

std::expected<void, KernelFailure> CheckHcPost(const ggml_tensor* node) {
  if (node == nullptr) {
    return Rejected("not a node");
  }
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* residual = node->src[1];
  const ggml_tensor* post = node->src[2];
  const ggml_tensor* comb = node->src[3];
  if (auto checked = CheckHcOperands(node, GGML_OP_DSV4_HC_POST, {x, residual, post, comb});
      !checked) {
    return checked;
  }
  const std::int64_t embd = x->ne[0];
  const std::int64_t tokens = x->ne[1];
  const std::int64_t streams = residual->ne[1];
  if (streams < 1 || x->ne[2] != 1 || x->ne[3] != 1 || residual->ne[0] != embd ||
      residual->ne[2] != tokens || residual->ne[3] != 1 || post->ne[0] != streams ||
      post->ne[1] != tokens || post->ne[2] != 1 || post->ne[3] != 1 || comb->ne[0] != streams ||
      comb->ne[1] != streams || comb->ne[2] != tokens || comb->ne[3] != 1 || node->ne[0] != embd ||
      node->ne[1] != streams || node->ne[2] != tokens || node->ne[3] != 1) {
    return Rejected("hc_post whose shapes do not follow ggml_dsv4_hc_post's");
  }
  const auto threads = Product({embd, streams, tokens});
  if (!threads || *threads / 256 >= kInt32Max) {
    return Rejected("hc_post beyond its grid");
  }
  return {};
}

namespace {

std::expected<void, KernelFailure> CheckFlashAttnMmaGroup(const ggml_tensor* node, bool group2) {
  // Native plans fund contiguous KV storage; indexed KV needs its own contract.
  if (node != nullptr && node->src[5] != nullptr) {
    return Rejected("indexed KV rows are unsupported by native flash attention");
  }

  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node) ||
      !Bound(node->src[0]) || !Bound(node->src[1]) || !Bound(node->src[2]) ||
      !Bound(node->src[3])) {
    return Rejected("not a bound, masked flash_attn_ext node");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const ggml_tensor* sinks = node->src[4];
  // D512 also takes F16 Q (experimental: the Q-head's RN F16 rows, which the
  // kernel otherwise rounds from F32 itself).
  const bool q_type = IsF32(q) || (q->type == GGML_TYPE_F16 && q->ne[0] == 512);
  if (!q_type || !IsF32(node) || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
      mask->type != GGML_TYPE_F16 || (sinks != nullptr && (!Bound(sinks) || !IsF32(sinks)))) {
    return Rejected("F32 (or D512 F16) Q, F16 K, V and mask, optional F32 sinks, into F32");
  }
  // op_params: scale, max_bias, logit_softcap, precision, n_kv_max
  // (ggml.c:5534-5575).
  const float softcap = ParamF32(node, 2);
  const float scale = ParamF32(node, 0);
  const bool cap_valid =
      softcap == 0.0f ||
      (group2 && softcap > 0.0f && softcap < std::numeric_limits<float>::infinity() &&
       scale > 0.0f && scale < std::numeric_limits<float>::infinity() &&
       scale / softcap < std::numeric_limits<float>::infinity());
  if (ParamF32(node, 1) != 0.0f || !cap_valid || node->op_params[4] < 0) {
    return Rejected("no ALiBi; finite positive softcap only on D256/GQA2");
  }
  const std::int64_t d = q->ne[0];
  if ((d != 256 && d != 512) || k->ne[0] != d || v->ne[0] != d) {
    return Rejected("head dimensions 256 or 512, the same for Q, K and V");
  }
  std::initializer_list<const ggml_tensor*> operands = {node, q, k, v, mask};
  if (AnyEmpty(operands) || !AllSane(operands) || (sinks != nullptr && !AllSane({sinks}))) {
    return Rejected("flash attention on an empty or unmeasurable tensor");
  }
  // Shapes (ggml_flash_attn_ext, ggml.c:5502-5545): K and V alike, query
  // heads a multiple of KV heads, one mask for every head.
  if (!ggml_are_same_shape(k, v) || q->ne[3] != k->ne[3] || q->ne[2] % k->ne[2] != 0 ||
      mask->ne[2] != 1 || q->ne[3] % mask->ne[3] != 0 || mask->ne[0] < k->ne[1] ||
      mask->ne[1] < q->ne[1] || node->ne[0] != d || node->ne[1] != q->ne[2] ||
      node->ne[2] != q->ne[1] || node->ne[3] != q->ne[3]) {
    return Rejected("flash attention whose shapes do not follow ggml_flash_attn_ext's");
  }
  if (sinks != nullptr && (sinks->ne[0] != q->ne[2] || ggml_nelements(sinks) != q->ne[2] ||
                           sinks->nb[0] != sizeof(float) || !Aligned(sinks, sizeof(float)))) {
    return Rejected("one F32 sink per query head");
  }
  // The query heads a tile: 2 (group2), 4 for a group of 3 or 4 (K2), 8
  // above that (fattn.cu switch_ncols2).
  const std::int64_t ratio = q->ne[2] / k->ne[2];
  const std::int64_t non_group2_tile = ratio > 4 ? 8 : 4;
  const std::int64_t tile_group = group2 ? 2 : non_group2_tile;
  // The kernel reads a whole tile group of sinks from each group's first
  // query head, past the last head when the heads per KV head are not a
  // multiple of the tile group (fattn-mma-f16.cuh:1402, 1889; the Q loads
  // and output writes are bounded there, the sinks are not).
  if (sinks != nullptr && ratio % tile_group != 0) {
    return Rejected("sinks need a whole tile group of query heads per KV head");
  }
  // Only the 8-group D512 cases have an F16-Q copy (fattn_mma_d512_q16.cu).
  if (q->type == GGML_TYPE_F16 && tile_group != 8) {
    return Rejected("F16 Q only at a query-head group above 4");
  }
  if (group2 &&
      (d != 256 || sinks != nullptr || node->op_params[4] != 0 || !(ParamF32(node, 0) > 0.0f) ||
       !(ParamF32(node, 0) < std::numeric_limits<float>::infinity()))) {
    return Rejected("group2 MMA requires D256, positive finite scale, no sinks or sparse gather");
  }
  // The GQA-grouped kernels (fattn.cu:218-268): padded cells, a query-head
  // group of 2 (group2) or above 2 (tiles of 4 or 8), and 16-byte strides
  // everywhere.
  if (k->ne[1] % 256 != 0 || (group2 ? ratio != 2 : ratio <= 2)) {
    return Rejected("padded cells and the compiled query-head group ratio are required");
  }
  if (q->nb[0] != ggml_type_size(q->type) || k->nb[0] != sizeof(ggml_fp16_t) ||
      v->nb[0] != sizeof(ggml_fp16_t) || mask->nb[0] != sizeof(ggml_fp16_t) ||
      !AlignedEverywhere(q, 16) || !AlignedEverywhere(k, 16) || !AlignedEverywhere(v, 16) ||
      !AlignedEverywhere(mask, 16) || !Packed(node) || !Aligned(node, 16)) {
    return Rejected("contiguous rows at 16-byte strides, and a packed output");
  }
  // The kernel takes extents, Q's strides and the others' first three as
  // int (fattn-mma-f16.cuh:1766-1787), and indexes the output in int.
  if (Span(node) > kInt32Max || Span(q) > kInt32Max / ggml_type_size(q->type) ||
      k->nb[2] > kInt32Max / static_cast<std::uint64_t>(std::max<std::int64_t>(1, k->ne[2] - 1)) ||
      v->nb[2] > kInt32Max / static_cast<std::uint64_t>(std::max<std::int64_t>(1, v->ne[2] - 1))) {
    return Rejected("flash attention beyond the kernel's output/Q/head 32-bit indexing");
  }
  for (const ggml_tensor* tensor : {q, k, v, mask}) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
      // A head or sequence axis of extent 1 is only ever indexed at 0 (the
      // mask's by head % ne[2] and sequence % ne[3]), so its stride, which
      // a long mask's whole rows make large, never enters the arithmetic.
      const bool unused_stride = i >= 2 && tensor->ne[i] == 1;
      if (std::cmp_greater(tensor->ne[i], kInt32Max) ||
          ((tensor == q || i < 3) && !unused_stride && tensor->nb[i] > kInt32Max)) {
        return Rejected("flash attention beyond the kernel's 32-bit extents and strides");
      }
    }
  }
  if (!AllCurrent(operands) || (sinks != nullptr && !AllCurrent({sinks}))) {
    return Rejected("a stale view");
  }
  for (const ggml_tensor* tensor : {q, k, v, mask}) {
    if (!Disjoint(node, tensor, /*in_place=*/false)) {
      return Rejected("an output overlapping an operand");
    }
  }
  if (sinks != nullptr && Overlap(node, sinks)) {
    return Rejected("an output overlapping the sinks");
  }
  return {};
}

}  // namespace

std::expected<void, KernelFailure> CheckFlashAttnMma(const ggml_tensor* node) {
  return CheckFlashAttnMmaGroup(node, false);
}
std::expected<void, KernelFailure> CheckFlashAttnMmaGqa2(const ggml_tensor* node) {
  return CheckFlashAttnMmaGroup(node, true);
}

void MarkDsv4HcaTokentile(ggml_tensor* node, std::uint32_t first) {
  static_assert(sizeof(first) == sizeof(node->op_params[kDsv4HcaFirstParam]));
  std::memcpy(&node->op_params[kDsv4HcaFirstParam], &first, sizeof(first));
  node->op_params[kDsv4HcaTagParam] = kDsv4HcaTag;
}

std::expected<void, KernelFailure> CheckDsv4HcaTokentile(const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnMma(node); !checked) return checked;
  const auto* q = node->src[0];
  const auto* kv = node->src[1];
  const auto* mask = node->src[3];
  const auto* sinks = node->src[4];
  if (node->op_params[kDsv4HcaTagParam] != kDsv4HcaTag ||
      LlmpOpOf(mask) != LlmpOp::kDsv4SparseMask || LlmpOpInt(mask, 1) != 1) {
    return Rejected("ds4 HCA requires an explicitly vouched causal count-mask graph");
  }
  if (auto checked = CheckDsv4SparseMask(mask); !checked) return checked;
  const auto raw = LlmpOpInt(mask, 0);
  const auto compressed = kv->ne[1] - raw;
  const auto tokens = q->ne[1];
  std::uint32_t first = 0;
  std::memcpy(&first, &node->op_params[kDsv4HcaFirstParam], sizeof(first));
  if (q->ne[0] != 512 || q->ne[2] != 64 || q->ne[3] != 1 || tokens > 4096 || kv->ne[2] != 1 ||
      kv->ne[3] != 1 || kv->data != node->src[2]->data || !ggml_are_same_stride(kv, node->src[2]) ||
      raw < tokens + 127 || raw > 1048576 || compressed < 1 || compressed > 32768 ||
      static_cast<std::uint64_t>(first) + static_cast<std::uint64_t>(tokens) > 1048576 ||
      (static_cast<std::uint64_t>(first) + static_cast<std::uint64_t>(tokens)) / 128 >
          static_cast<std::uint64_t>(compressed) ||
      node->op_params[4] != 128 + compressed || node->op_params[kFlashAttnSparseParam] != 1 ||
      node->op_params[kFlashAttnWideSparseParam] != 0 ||
      ParamF32(node, 0) != 0.04419417306780815F || node->op_params[3] != GGML_PREC_F32 ||
      sinks == nullptr || !Packed(sinks) ||
      q->nb[1] != std::size_t{64} * 512 * ggml_type_size(q->type) ||
      q->nb[2] != 512 * ggml_type_size(q->type) || q->nb[3] != ggml_nbytes(q) ||
      kv->nb[1] != 512 * sizeof(ggml_fp16_t) || mask->ne[0] != kv->ne[1] || mask->ne[1] != tokens) {
    return Rejected("ds4 HCA needs bounded D512/G64 canonical ring/count layout and scale");
  }
  if (Overlap(q, kv) || Overlap(q, sinks) || Overlap(kv, sinks)) {
    return Rejected("ds4 HCA inputs must have disjoint backed ranges");
  }
  return {};
}

std::expected<void, KernelFailure> CheckFlashAttnMmaCommon(const ggml_tensor* node) {
  // Native plans fund contiguous KV storage; indexed KV needs its own contract.
  if (node != nullptr && node->src[5] != nullptr) {
    return Rejected("indexed KV rows are unsupported by native flash attention");
  }

  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node) ||
      !Bound(node->src[0]) || !Bound(node->src[1]) || !Bound(node->src[2])) {
    return Rejected("not a bound flash_attn_ext node");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* sinks = node->src[4];
  if (!IsF32(q) || !IsF32(node) || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
      (sinks != nullptr && (!Bound(sinks) || !IsF32(sinks)))) {
    return Rejected("F32 Q, F16 K and V, optional F32 sinks, into F32");
  }
  // Sinks: one F32 a query head; the kernel reads each group's from its
  // first head (sinks_f[jc % ncols2], RE-030), bounded only for a whole
  // multiple of 8 query heads per KV head.
  if (sinks != nullptr &&
      (k->ne[2] <= 0 || (q->ne[2] / k->ne[2]) % 8 != 0 || sinks->ne[0] != q->ne[2] ||
       ggml_nelements(sinks) != q->ne[2] || sinks->nb[0] != sizeof(float) ||
       !Aligned(sinks, sizeof(float)) || !AllSane({sinks}) || !AllCurrent({sinks}) ||
       !Disjoint(node, sinks, false))) {
    return Rejected("sinks: one current F32 a query head, 8k query heads per KV head");
  }
  const float scale = ParamF32(node, 0);
  const float softcap = ParamF32(node, 2);
  const auto head = q->ne[0];
  const bool cap_valid = softcap == 0.0f || (head == 128 && std::isfinite(softcap) &&
                                             softcap > 0.0f && std::isfinite(scale / softcap));
  if (!std::isfinite(scale) || scale <= 0 || ParamF32(node, 1) != 0.0f || !cap_valid ||
      node->op_params[4] != 0) {
    return Rejected("no ALiBi, no sparse bound, and finite positive softcap at D128 only");
  }
  const auto value_head = v->ne[0];
  if ((head != 64 && head != 72 && head != 80 && head != 96 && head != 112 && head != 128 &&
       head != 192 && head != 256) ||
      k->ne[0] != head ||
      (head == 192 ? (value_head != 128 && value_head != 192) : value_head != head)) {
    return Rejected("compiled common head dimensions, Q/K widths and the compiled V width");
  }
  // D256 is compiled for one query head a KV head only (MLA-MHA: the
  // expanded MLA prompt form; grouped D256 has its own recipes).
  if (head == 256 && (k->ne[2] <= 0 || q->ne[2] != k->ne[2])) {
    return Rejected("common D256 MMA takes one query head per KV head");
  }
  std::initializer_list<const ggml_tensor*> operands = {node, q, k, v};
  if (AnyEmpty(operands) || !AllSane(operands)) {
    return Rejected("flash attention on an empty or unmeasurable tensor");
  }
  // A whole number of query heads per KV head, one sample.
  if ((k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[3] != v->ne[3]) ||
      q->ne[2] % k->ne[2] != 0 || q->ne[3] != 1 || k->ne[3] != 1 || node->ne[0] != value_head ||
      node->ne[1] != q->ne[2] || node->ne[2] != q->ne[1] || node->ne[3] != 1) {
    return Rejected("multi-head attention whose shapes do not follow ggml_flash_attn_ext's");
  }
  if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(ggml_fp16_t) ||
      v->nb[0] != sizeof(ggml_fp16_t) || !AlignedEverywhere(q, 16) || !AlignedEverywhere(k, 16) ||
      !AlignedEverywhere(v, 16) || !Packed(node) || !Aligned(node, 16)) {
    return Rejected("contiguous rows at 16-byte strides, and a packed output");
  }
  if (Span(node) > kInt32Max || Span(q) > kInt32Max / ggml_type_size(q->type) ||
      k->nb[2] > kInt32Max / static_cast<std::uint64_t>(std::max<std::int64_t>(1, k->ne[2] - 1)) ||
      v->nb[2] > kInt32Max / static_cast<std::uint64_t>(std::max<std::int64_t>(1, v->ne[2] - 1))) {
    return Rejected("flash attention beyond the kernel's output/Q/head 32-bit indexing");
  }
  for (const ggml_tensor* tensor : {q, k, v}) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
      if (std::cmp_greater(tensor->ne[i], kInt32Max) ||
          ((tensor == q || i < 3) && tensor->nb[i] > kInt32Max)) {
        return Rejected("flash attention beyond the kernel's 32-bit extents and strides");
      }
    }
  }
  if (const auto* mask = node->src[3]) {
    if (!Bound(mask) || mask->type != GGML_TYPE_F16 || !AllSane({mask}) || !AllCurrent({mask}) ||
        !Packed(mask) || !Aligned(mask, 4) || mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1] ||
        mask->ne[2] != 1 || mask->ne[3] != 1 || mask->nb[1] % 4 != 0 || Span(mask) > kInt32Max ||
        !Disjoint(node, mask, false))
      return Rejected("common-head attention needs a current disjoint packed F16 additive mask");
  }
  if (!AllCurrent(operands)) {
    return Rejected("a stale view");
  }
  for (const ggml_tensor* tensor : {q, k, v}) {
    if (!Disjoint(node, tensor, /*in_place=*/false)) {
      return Rejected("an output overlapping an operand");
    }
  }
  return {};
}

// XM2's FA2-class prefill (fa2_prefill.h): head sizes 64, 96, 128 and 256 with V
// as wide as K, any GQA ratio, optional per-head sinks, an optional F16 mask of
// any pattern, K/V cells a whole number of 128-cell tiles, and 16-byte rows.
std::expected<void, KernelFailure> CheckFlashAttnFa2(const ggml_tensor* node) {
  if (node != nullptr && node->src[5] != nullptr) {
    return Rejected("indexed KV rows are unsupported by native flash attention");
  }
  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node) ||
      !Bound(node->src[0]) || !Bound(node->src[1]) || !Bound(node->src[2])) {
    return Rejected("not a bound flash_attn_ext node");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* sinks = node->src[4];
  if ((q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) ||
      (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_BF16 &&
       node->type != GGML_TYPE_F16) ||
      k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) {
    return Rejected("F32/F16 Q, F16 K and V, into F32/BF16/F16");
  }
  if (sinks != nullptr && (!Bound(sinks) || !IsF32(sinks) || sinks->ne[0] != q->ne[2] ||
                           ggml_nelements(sinks) != q->ne[2] || sinks->nb[0] != sizeof(float) ||
                           !Aligned(sinks, sizeof(float)) || !AllSane({sinks}) ||
                           !AllCurrent({sinks}) || !Disjoint(node, sinks, false))) {
    return Rejected("sinks: one current F32 a query head");
  }
  const float scale = ParamF32(node, 0);
  const float softcap = ParamF32(node, 2);
  if (!std::isfinite(scale) || scale <= 0 || ParamF32(node, 1) != 0.0f || !std::isfinite(softcap) ||
      softcap < 0.0f ||
      (softcap > 0.0f && (!std::isfinite(scale / softcap) || !std::isfinite(1.0f / softcap))) ||
      node->op_params[4] != 0) {
    return Rejected("no ALiBi, finite non-negative softcap, and no sparse bound");
  }
  const auto head = q->ne[0];
  if ((head != 64 && head != 96 && head != 128 && head != 256 && head != 512) || k->ne[0] != head ||
      v->ne[0] != head) {
    return Rejected("FA2 prefill head sizes 64, 96, 128, 256 and 512, V as wide as K");
  }
  std::initializer_list<const ggml_tensor*> operands = {node, q, k, v};
  if (AnyEmpty(operands) || !AllSane(operands)) {
    return Rejected("flash attention on an empty or unmeasurable tensor");
  }
  if ((k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[3] != v->ne[3]) || k->ne[2] <= 0 ||
      q->ne[2] % k->ne[2] != 0 || q->ne[3] < 1 || k->ne[3] != q->ne[3] || node->ne[0] != head ||
      node->ne[1] != q->ne[2] || node->ne[2] != q->ne[1] || node->ne[3] != q->ne[3]) {
    // Several images (ne[3], slice IMGB): independent attentions, image i's
    // queries over image i's keys (no broadcast of K/V over images).
    return Rejected("multi-head attention whose shapes do not follow ggml_flash_attn_ext's");
  }
  if (q->ne[3] > 65535) return Rejected("FA2 prefill beyond its grid's z extent");
  if (node->src[3] != nullptr && k->ne[1] % 128 != 0) {
    return Rejected("FA2 prefill with a mask reads whole 128-cell key tiles");
  }
  // Grid y: the query heads (attention), the 64-row query tiles (classification).
  if (q->ne[2] > 65535 || (q->ne[1] + 63) / 64 > 65535) {
    return Rejected("FA2 prefill beyond its grid's y extent");
  }
  const std::size_t q_elem = q->type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float);
  if (q->nb[0] != q_elem || k->nb[0] != sizeof(ggml_fp16_t) || v->nb[0] != sizeof(ggml_fp16_t) ||
      !AlignedEverywhere(q, 16) || !AlignedEverywhere(k, 16) || !AlignedEverywhere(v, 16) ||
      !Packed(node) || !Aligned(node, 16)) {
    return Rejected("contiguous rows at 16-byte strides, and a packed output");
  }
  for (const ggml_tensor* tensor : {q, k, v, node}) {
    for (const std::int64_t dim : tensor->ne) {
      if (std::cmp_greater(dim, kInt32Max)) {
        return Rejected("flash attention beyond the kernel's 32-bit extents");
      }
    }
  }
  if (const auto* mask = node->src[3]) {
    const ggml_tensor* mroot = mask;
    while (mroot->view_src != nullptr) mroot = mroot->view_src;
    const bool elided_decision =
        LlmpOpOf(mroot) == LlmpOp::kDecisionMask && mask->data == nullptr &&
        DecisionMaskFits(mroot) && mroot->src[0] != nullptr && mroot->src[1] != nullptr &&
        Bound(mroot->src[0]) && Bound(mroot->src[1]) &&
        AllCurrent({mroot->src[0], mroot->src[1]}) && Disjoint(node, mroot->src[0], false) &&
        Disjoint(node, mroot->src[1], false);
    if (mask->type != GGML_TYPE_F16 || !AllSane({mask}) || !AllCurrent({mask}) ||
        mask->nb[0] != sizeof(ggml_fp16_t) || mask->nb[1] % 16 != 0 || mask->ne[0] < k->ne[1] ||
        mask->ne[1] < q->ne[1] || mask->ne[2] != 1 ||
        (mask->ne[3] != 1 && (mask->ne[3] != q->ne[3] || mask->nb[3] % 16 != 0)) ||
        (!elided_decision && (!Bound(mask) || !Aligned(mask, 16) || !Disjoint(node, mask, false))))
      return Rejected("FA2 prefill needs a current disjoint F16 mask at 16-byte rows");
  }
  if (!AllCurrent(operands)) {
    return Rejected("a stale view");
  }
  for (const ggml_tensor* tensor : {q, k, v}) {
    if (!Disjoint(node, tensor, /*in_place=*/false)) {
      return Rejected("an output overlapping an operand");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckFlashAttnFa2Out(const ggml_tensor* fa2,
                                                        const ggml_tensor* conv) {
  if (auto checked = CheckFlashAttnFa2(fa2); !checked) return checked;
  if (fa2->type != GGML_TYPE_F32 || conv == nullptr || !Bound(conv) || !AllSane({conv}) ||
      !AllCurrent({conv})) {
    return Rejected("FA2 half-output fusion requires F32 FA2 and a bound output conversion");
  }
  const bool is_bf16_op = LlmpOpOf(conv) == LlmpOp::kBf16;
  const bool is_cpy_op =
      conv->op == GGML_OP_CPY && (conv->type == GGML_TYPE_BF16 || conv->type == GGML_TYPE_F16);
  if (is_bf16_op) {
    if (auto checked = CheckBf16(conv); !checked) return checked;
  } else if (is_cpy_op) {
    if (auto checked = CheckConvert(conv); !checked) return checked;
  } else {
    return Rejected("FA2 half-output fusion requires llmp.bf16 or ggml.convert to BF16/F16");
  }
  const ggml_tensor* src = conv->src[0];
  if (src == nullptr || !Packed(src) || !Packed(conv) || !Aligned(conv, 16) ||
      ggml_nelements(src) != ggml_nelements(fa2) || ggml_nelements(conv) != ggml_nelements(fa2)) {
    return Rejected("FA2 half-output fusion requires packed matching-count tensors");
  }
  const ggml_tensor* root = src;
  std::size_t byte_offs = 0;
  while (root->view_src != nullptr) {
    byte_offs += root->view_offs;
    root = root->view_src;
  }
  if (root != fa2 || byte_offs != 0) {
    return Rejected("FA2 half-output conversion must read the FA2 output from offset 0");
  }
  for (int i = 0; i < 5; ++i) {
    if (fa2->src[i] != nullptr && !Disjoint(conv, fa2->src[i], /*in_place=*/false)) {
      return Rejected("FA2 half-output overlaps an FA2 input");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckFlashAttnFa2F16Q(const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnFa2(node); !checked) return checked;
  const ggml_tensor* q = node->src[0];
  if (q->type != GGML_TYPE_F32 || q->nb[0] != sizeof(float) || q->nb[1] % 32 != 0 ||
      q->nb[2] % 32 != 0 || q->nb[3] % 32 != 0) {
    return Rejected("FA2 packed-F16 Q requires F32 Q descriptor with 32-byte strides");
  }
  const ggml_tensor* root = q;
  std::size_t byte_offs = 0;
  while (root->view_src != nullptr) {
    byte_offs += root->view_offs;
    root = root->view_src;
  }
  if ((byte_offs % 32U) != 0U || !Bound(root) || !Aligned(root, 16)) {
    return Rejected("FA2 packed-F16 Q requires 32-byte aligned offset from bound root");
  }
  return {};
}

std::expected<void, KernelFailure> CheckFlashAttnFa2F16QOut(const ggml_tensor* fa2,
                                                            const ggml_tensor* conv) {
  if (auto checked = CheckFlashAttnFa2F16Q(fa2); !checked) return checked;
  return CheckFlashAttnFa2Out(fa2, conv);
}

bool FlashAttnFa2AnalyticalMaskEligible(const ggml_tensor* mask) {
  if (mask == nullptr || mask->ne[3] != 1) return false;
  const ggml_tensor* root = mask;
  std::size_t byte_offs = 0;
  while (root->view_src != nullptr) {
    byte_offs += root->view_offs;
    root = root->view_src;
  }
  if (LlmpOpOf(root) == LlmpOp::kDecisionMask) {
    return byte_offs == 0 && DecisionMaskFits(root);
  }
  if (LlmpOpOf(root) != LlmpOp::kCausalMask || !CausalMaskFits(root)) return false;
  if (mask->type != root->type || mask->ne[0] != root->ne[0] || mask->nb[0] != root->nb[0] ||
      mask->nb[1] != root->nb[1] || mask->nb[1] == 0 || (byte_offs % mask->nb[1]) != 0) {
    return false;
  }
  const std::int64_t row_off = static_cast<std::int64_t>(byte_offs / mask->nb[1]);
  return row_off >= 0 && row_off <= root->ne[1];
}

std::expected<void, KernelFailure> CheckFlashAttnMmaMla(const ggml_tensor* node) {
  // Native plans fund contiguous KV storage; indexed KV needs its own contract.
  if (node != nullptr && node->src[5] != nullptr) {
    return Rejected("indexed KV rows are unsupported by native flash attention");
  }

  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node) ||
      !Bound(node->src[0]) || !Bound(node->src[1]) || !Bound(node->src[2]) ||
      !Bound(node->src[3])) {
    return Rejected("not a bound flash_attn_ext node with a mask");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  if (!IsF32(q) || (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16) ||
      k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || node->src[4] != nullptr) {
    return Rejected("F32 Q, F16 K and V into F32 or F16, without sinks");
  }
  if (!std::isfinite(ParamF32(node, 0)) || ParamF32(node, 0) <= 0 || ParamF32(node, 1) != 0.0f ||
      ParamF32(node, 2) != 0.0f || node->op_params[4] != 0) {
    return Rejected("no ALiBi, no logit soft-capping and no sparse bound");
  }
  // Head 576 (fattn.cu `case 576`) and NoPE 512 read V from K's tile; head 320 (`case 320`) reads
  // V through its own strides and groups 32 query heads to a tile.
  const bool shape_576 = q->ne[0] == 576 && k->ne[0] == 576 && v->ne[0] == 512;
  const bool shape_512 = q->ne[0] == 512 && k->ne[0] == 512 && v->ne[0] == 512;
  const bool shape_320 = q->ne[0] == 320 && k->ne[0] == 320 && v->ne[0] == 256;
  if (!shape_576 && !shape_512 && !shape_320) {
    return Rejected(
        "absorbed MLA is Q and K of 576 with V of 512, Q/K/V of 512 (NoPE), or Q and K of 320 "
        "with V of 256");
  }
  if (node->type == GGML_TYPE_F16) {
    const std::int64_t max_f16_rows = shape_512 ? 65535 : 4;
    if (k->ne[2] != 1 || q->ne[1] < 1 || q->ne[1] > max_f16_rows || q->ne[2] < 1 ||
        q->ne[2] > 65535 || v->data != k->data || v->nb[0] != k->nb[0] || v->nb[1] != k->nb[1]) {
      return Rejected(
          "F16 output on absorbed MLA requires the split-KV/FA2 path (1 KV head, V prefix view of "
          "K, <= 65535 rows for NoPE 512 or <= 4 rows for 576/320)");
    }
  }
  const bool v_is_k_view = shape_576 || shape_512;
  if (!shape_512 && k->ne[1] % 256 != 0) {
    return Rejected(
        "the absorbed-MLA kernels take cells in multiples of 256 (upstream selects them only over "
        "padded cells)");
  }
  std::initializer_list<const ggml_tensor*> operands = {node, q, k, v};
  if (AnyEmpty(operands) || !AllSane(operands)) {
    return Rejected("flash attention on an empty or unmeasurable tensor");
  }
  if ((k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[3] != v->ne[3]) ||
      q->ne[2] % k->ne[2] != 0 || q->ne[3] != 1 || k->ne[3] != 1 || (shape_512 && k->ne[2] != 1) ||
      node->ne[0] != v->ne[0] || node->ne[1] != q->ne[2] || node->ne[2] != q->ne[1] ||
      node->ne[3] != 1) {
    return Rejected("multi-head attention whose shapes do not follow ggml_flash_attn_ext's");
  }
  if (shape_320 && (q->ne[2] / k->ne[2]) % 32 != 0) {
    return Rejected("the 320-wide kernel groups 32 query heads a tile (fattn.cu's case 320)");
  }
  // The 576-wide and NoPE 512 kernels read V from K's tile: V is K's first 512 columns,
  // cell for cell, head for head.
  if (v_is_k_view && (v->data != k->data || v->nb[0] != k->nb[0] || v->nb[1] != k->nb[1] ||
                      (k->ne[2] > 1 && v->nb[2] != k->nb[2]))) {
    return Rejected("the 576/512-wide MLA kernel reads V from K: V must be a view of K's cells");
  }
  if (!v_is_k_view && (v->nb[0] != sizeof(ggml_fp16_t) || !AlignedEverywhere(v, 16))) {
    return Rejected("the 320-wide kernel reads V's contiguous rows at 16-byte strides");
  }
  if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(ggml_fp16_t) || !AlignedEverywhere(q, 16) ||
      !AlignedEverywhere(k, 16) || !Packed(node) || !Aligned(node, 16)) {
    return Rejected("contiguous rows at 16-byte strides, and a packed output");
  }
  if (Span(node) > kInt32Max || Span(q) > kInt32Max / ggml_type_size(q->type) ||
      k->nb[2] > kInt32Max / static_cast<std::uint64_t>(std::max<std::int64_t>(1, k->ne[2] - 1))) {
    return Rejected("flash attention beyond the kernel's output/Q/head 32-bit indexing");
  }
  if (!v_is_k_view &&
      v->nb[2] > kInt32Max / static_cast<std::uint64_t>(std::max<std::int64_t>(1, v->ne[2] - 1))) {
    return Rejected("flash attention beyond the kernel's V head 32-bit indexing");
  }
  for (const ggml_tensor* tensor : {q, k, v}) {
    if (tensor == v && v_is_k_view) continue;  // a view of K's cells, bounded by K's
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
      if (std::cmp_greater(tensor->ne[i], kInt32Max) ||
          ((tensor == q || i < 3) && tensor->nb[i] > kInt32Max)) {
        return Rejected("flash attention beyond the kernel's 32-bit extents and strides");
      }
    }
  }
  if (!Bound(mask) || mask->type != GGML_TYPE_F16 || !AllSane({mask}) || !AllCurrent({mask}) ||
      mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
      Span(mask) > kInt32Max || !Disjoint(node, mask, false)) {
    return Rejected("MLA attention needs a current disjoint F16 additive mask");
  }
  const bool mask_aligned =
      shape_512 ? (mask->nb[0] == sizeof(ggml_fp16_t) && Aligned(mask, sizeof(ggml_fp16_t)) &&
                   mask->nb[1] % sizeof(ggml_fp16_t) == 0)
                : (Packed(mask) && Aligned(mask, 4) && mask->nb[1] % 4 == 0);
  if (!mask_aligned) {
    return Rejected("MLA attention mask layout or alignment is unsupported");
  }
  if (!AllCurrent(operands)) {
    return Rejected("a stale view");
  }
  // V is its own tensor at 320 (at 576 a view inside K's cells, covered by K's check).
  for (const ggml_tensor* tensor : {q, k, v}) {
    if (!Disjoint(node, tensor, /*in_place=*/false)) {
      return Rejected("an output overlapping an operand");
    }
  }
  return {};
}

std::expected<void, KernelFailure> CheckFlashAttnMma128(const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnMmaCommon(node); !checked) return checked;
  if (ParamF32(node, 2) != 0.0f) return Rejected("D128 MHA requires zero logit softcap");
  if (node->src[0]->ne[0] != 128 || node->src[0]->ne[2] != node->src[1]->ne[2])
    return Rejected("D128 MHA requires one query head per KV head");
  return {};
}

bool RmsNormMulF16Pairs(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* copy) {
  if (norm == nullptr || mul == nullptr || copy == nullptr || norm->op != GGML_OP_RMS_NORM ||
      mul->op != GGML_OP_MUL || copy->op != GGML_OP_CPY || copy->src[0] != mul ||
      (mul->src[0] != norm && mul->src[1] != norm))
    return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const ggml_tensor* half = copy->src[1];
  // Rows of x, a [width] weight shared by every row, packed F32 product rows
  // and packed F16 rows of the same shape.
  return x != nullptr && weight != nullptr && half != nullptr && x->type == GGML_TYPE_F32 &&
         weight->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
         half->type == GGML_TYPE_F16 && ggml_is_contiguous(half) && ggml_is_contiguous(mul) &&
         ggml_are_same_shape(half, mul) && ggml_are_same_shape(mul, norm) &&
         x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 && x->ne[2] == 1 &&
         x->ne[3] == 1 && x->ne[1] >= 1 && x->ne[1] <= INT32_MAX && x->ne[0] >= 1 &&
         x->ne[0] <= INT32_MAX - 1024 && weight->ne[0] == x->ne[0] &&
         ggml_nelements(weight) == weight->ne[0] && weight->nb[0] == sizeof(float);
}

std::expected<void, KernelFailure> CheckRmsNormMulF16(const ggml_tensor* norm,
                                                      const ggml_tensor* mul,
                                                      const ggml_tensor* copy) {
  if (auto checked = CheckRmsNormMul(norm, mul); !checked) return checked;
  if (auto checked = CheckConvert(copy); !checked) return checked;
  if (!RmsNormMulF16Pairs(norm, mul, copy))
    return Rejected("llmp.rms_norm_mul_f16 converts packed 2-D norm rows times a row weight");
  // Each block writes its F16 row while others still read theirs: the F16
  // rows share no byte with any operand.
  const ggml_tensor* half = copy->src[1];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (detail::Overlap(half, norm->src[0]) || detail::Overlap(half, weight) ||
      detail::Overlap(half, mul))
    return Rejected("llmp.rms_norm_mul_f16's F16 rows overlap an operand");
  return {};
}

bool RmsNormMulBf16Pairs(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* bf16) {
  if (norm == nullptr || mul == nullptr || bf16 == nullptr || norm->op != GGML_OP_RMS_NORM ||
      mul->op != GGML_OP_MUL || LlmpOpOf(bf16) != LlmpOp::kBf16 || bf16->src[0] != mul ||
      (mul->src[0] != norm && mul->src[1] != norm))
    return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  return x != nullptr && weight != nullptr && x->type == GGML_TYPE_F32 &&
         weight->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
         bf16->type == GGML_TYPE_BF16 && ggml_is_contiguous(bf16) && ggml_is_contiguous(mul) &&
         ggml_are_same_shape(bf16, mul) && ggml_are_same_shape(mul, norm) &&
         x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 && x->ne[2] == 1 &&
         x->ne[3] == 1 && x->ne[1] >= 1 && x->ne[1] <= INT32_MAX && x->ne[0] >= 1 &&
         x->ne[0] <= INT32_MAX - 1024 && weight->ne[0] == x->ne[0] &&
         ggml_nelements(weight) == weight->ne[0] && weight->nb[0] == sizeof(float);
}

std::expected<void, KernelFailure> CheckRmsNormMulBf16(const ggml_tensor* norm,
                                                       const ggml_tensor* mul,
                                                       const ggml_tensor* bf16) {
  if (auto checked = CheckRmsNormMul(norm, mul); !checked) return checked;
  if (auto checked = CheckBf16(bf16); !checked) return checked;
  if (!RmsNormMulBf16Pairs(norm, mul, bf16))
    return Rejected("llmp.rms_norm_mul_bf16 converts packed 2-D norm rows times a row weight");
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (detail::Overlap(bf16, norm->src[0]) || detail::Overlap(bf16, weight) ||
      detail::Overlap(bf16, mul))
    return Rejected("llmp.rms_norm_mul_bf16's BF16 rows overlap an operand");
  return {};
}

bool RmsNormMulQ8Pairs(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* q8) {
  if (norm == nullptr || mul == nullptr || q8 == nullptr || norm->op != GGML_OP_RMS_NORM ||
      mul->op != GGML_OP_MUL || LlmpOpOf(q8) != LlmpOp::kQuantizeQ8 || q8->src[0] != mul ||
      (mul->src[0] == norm) == (mul->src[1] == norm))
    return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  return x != nullptr && weight != nullptr && x->type == GGML_TYPE_F32 &&
         weight->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 &&
         mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_are_same_shape(mul, norm) &&
         x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 && x->ne[2] == 1 &&
         x->ne[3] == 1 && x->ne[1] >= 1 && x->ne[1] <= 65535 && x->ne[0] >= 32 &&
         x->ne[0] % 32 == 0 && x->ne[0] <= INT32_MAX - 1024 && weight->ne[0] == x->ne[0] &&
         ggml_nelements(weight) == weight->ne[0] && weight->nb[0] == sizeof(float);
}

std::expected<void, KernelFailure> CheckRmsNormMulQ8(const ggml_tensor* norm,
                                                     const ggml_tensor* mul,
                                                     const ggml_tensor* q8) {
  if (auto checked = CheckRmsNormMul(norm, mul); !checked) return checked;
  if (auto checked = CheckQuantizeQ8(q8); !checked) return checked;
  if (!RmsNormMulQ8Pairs(norm, mul, q8))
    return Rejected("llmp.rms_norm_mul_q8 quantizes packed 2-D F32 norm rows (width % 32 == 0)");
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (detail::Overlap(q8, x) || detail::Overlap(q8, weight) || detail::Overlap(q8, mul) ||
      detail::Overlap(mul, weight) ||
      (detail::Overlap(mul, x) && (mul->data != x->data || mul->nb[1] != x->nb[1])))
    return Rejected("llmp.rms_norm_mul_q8 outputs overlap an operand");
  return {};
}

bool AddRmsNormMulQ8Pairs(const ggml_tensor* add, const ggml_tensor* norm, const ggml_tensor* mul,
                          const ggml_tensor* q8) {
  if (add == nullptr || norm == nullptr || add->op != GGML_OP_ADD ||
      !RmsNormMulQ8Pairs(norm, mul, q8))
    return false;
  const ggml_tensor* x = norm->src[0];
  while (x != nullptr && x->op == GGML_OP_RESHAPE && x->view_offs == 0 && x->view_src != nullptr)
    x = x->view_src;
  if (x != add) return false;
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  return a != nullptr && b != nullptr && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
         add->type == GGML_TYPE_F32 && ggml_is_contiguous(add) && ggml_are_same_shape(a, add) &&
         ggml_are_same_shape(b, add) && add->ne[0] == norm->ne[0] &&
         ggml_nelements(add) == ggml_nelements(norm) && add->ne[2] == 1 && add->ne[3] == 1 &&
         a->nb[0] == sizeof(float) && a->nb[1] % sizeof(float) == 0 && b->nb[0] == sizeof(float) &&
         b->nb[1] % sizeof(float) == 0;
}

std::expected<void, KernelFailure> CheckAddRmsNormMulQ8(const ggml_tensor* add,
                                                        const ggml_tensor* norm,
                                                        const ggml_tensor* mul,
                                                        const ggml_tensor* q8) {
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckRmsNormMulQ8(norm, mul, q8); !checked) return checked;
  if (!AddRmsNormMulQ8Pairs(add, norm, mul, q8))
    return Rejected("llmp.add_rms_norm_mul_q8 requires packed 2-D F32 add into norm+q8");
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const auto bad_overlap = [](const ggml_tensor* dst, const ggml_tensor* src) {
    if (!detail::Overlap(dst, src)) return false;
    return dst->data != src->data || dst->nb[1] != src->nb[1];
  };
  if (bad_overlap(add, a) || bad_overlap(add, b) || detail::Overlap(add, weight) ||
      detail::Overlap(add, mul) || detail::Overlap(add, q8) || detail::Overlap(q8, a) ||
      detail::Overlap(q8, b) || bad_overlap(mul, a) || bad_overlap(mul, b))
    return Rejected("llmp.add_rms_norm_mul_q8 outputs overlap an operand");
  return {};
}

bool AddRmsNormMulPairs(const ggml_tensor* add, const ggml_tensor* norm, const ggml_tensor* mul) {
  if (add == nullptr || norm == nullptr || mul == nullptr || add->op != GGML_OP_ADD ||
      norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
      (mul->src[0] != norm && mul->src[1] != norm))
    return false;
  const ggml_tensor* x = norm->src[0];
  while (x != nullptr && x->op == GGML_OP_RESHAPE && x->view_offs == 0 && x->view_src != nullptr)
    x = x->view_src;
  if (x != add) return false;
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (a == nullptr || b == nullptr || weight == nullptr || a->type != GGML_TYPE_F32 ||
      b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || weight->type != GGML_TYPE_F32 ||
      mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_is_contiguous(mul) ||
      !ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) ||
      !ggml_are_same_shape(mul, norm) || add->ne[0] != norm->ne[0] ||
      ggml_nelements(add) != ggml_nelements(norm) || norm->ne[2] != 1 || norm->ne[3] != 1 ||
      norm->ne[1] < 1 || norm->ne[1] > INT32_MAX || norm->ne[0] < 1 ||
      norm->ne[0] > INT32_MAX - 1024 || weight->ne[0] != norm->ne[0] ||
      ggml_nelements(weight) != weight->ne[0] || weight->nb[0] != sizeof(float))
    return false;
  if (add->ne[2] > 1 || add->ne[3] > 1) return ggml_is_contiguous(a) && ggml_is_contiguous(b);
  return a->nb[0] == sizeof(float) && a->nb[1] % sizeof(float) == 0 && b->nb[0] == sizeof(float) &&
         b->nb[1] % sizeof(float) == 0;
}

std::expected<void, KernelFailure> CheckAddRmsNormMul(const ggml_tensor* add,
                                                      const ggml_tensor* norm,
                                                      const ggml_tensor* mul) {
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckRmsNormMul(norm, mul); !checked) return checked;
  if (!AddRmsNormMulPairs(add, norm, mul))
    return Rejected("llmp.add_rms_norm_mul requires packed 2-D F32 add into rms_norm_mul");
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  // Each block processes one row independently, reading a/b before __syncthreads()
  // and writing mul after, so exact same-pointer same-stride reuse of a or b is safe.
  const auto bad_overlap = [](const ggml_tensor* dst, const ggml_tensor* src) {
    if (!detail::Overlap(dst, src)) return false;
    return dst->data != src->data || dst->nb[1] != src->nb[1];
  };
  if (bad_overlap(add, a) || bad_overlap(add, b) || detail::Overlap(add, weight) ||
      detail::Overlap(add, mul) || detail::Overlap(mul, weight) || bad_overlap(mul, a) ||
      bad_overlap(mul, b))
    return Rejected("llmp.add_rms_norm_mul outputs overlap an operand");
  return {};
}

namespace {

bool AlignedViewOffs16(const ggml_tensor* t) {
  std::size_t total_offs = 0;
  for (const ggml_tensor* cur = t; cur != nullptr; cur = cur->view_src) {
    total_offs += cur->view_offs;
  }
  return (total_offs & 15U) == 0;
}

}  // namespace

bool RmsNormVec256Pairs(const ggml_tensor* norm) {
  if (norm == nullptr || norm->op != GGML_OP_RMS_NORM || norm->type != GGML_TYPE_F32) return false;
  const ggml_tensor* x = norm->src[0];
  return x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(norm) &&
         ggml_are_same_shape(norm, x) && x->nb[0] == sizeof(float) && (x->nb[1] & 15U) == 0 &&
         AlignedViewOffs16(x) && x->ne[2] == 1 && x->ne[3] == 1 && x->ne[1] >= 1 &&
         x->ne[1] <= INT32_MAX && x->ne[0] > 1024 && x->ne[0] <= 8192 && (x->ne[0] & 3) == 0;
}

std::expected<void, KernelFailure> CheckRmsNormVec256(const ggml_tensor* norm) {
  if (auto checked = CheckRmsNorm(norm); !checked) return checked;
  if (!RmsNormVec256Pairs(norm))
    return Rejected("llmp.rms_norm_vec256 requires 16-byte-aligned 2-D F32 width 1028..8192");
  const ggml_tensor* x = norm->src[0];
  if (!detail::Aligned(x, 16) || !detail::Aligned(norm, 16))
    return Rejected("llmp.rms_norm_vec256 requires 16-byte aligned operands");
  if (detail::Overlap(norm, x) && (norm->data != x->data || norm->nb[1] != x->nb[1]))
    return Rejected("llmp.rms_norm_vec256 output partially overlaps input");
  return {};
}

bool RmsNormMulVec256Pairs(const ggml_tensor* norm, const ggml_tensor* mul) {
  if (norm == nullptr || mul == nullptr || norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
      (mul->src[0] == norm) == (mul->src[1] == norm))
    return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  return x != nullptr && weight != nullptr && x->type == GGML_TYPE_F32 &&
         weight->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 &&
         mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_are_same_shape(mul, norm) &&
         x->nb[0] == sizeof(float) && (x->nb[1] & 15U) == 0 && AlignedViewOffs16(x) &&
         x->ne[2] == 1 && x->ne[3] == 1 && x->ne[1] >= 1 && x->ne[1] <= INT32_MAX &&
         x->ne[0] > 1024 && x->ne[0] <= 8192 && (x->ne[0] & 3) == 0 && weight->ne[0] == x->ne[0] &&
         ggml_nelements(weight) == weight->ne[0] && weight->nb[0] == sizeof(float) &&
         AlignedViewOffs16(weight);
}

std::expected<void, KernelFailure> CheckRmsNormMulVec256(const ggml_tensor* norm,
                                                         const ggml_tensor* mul) {
  if (auto checked = CheckRmsNormMul(norm, mul); !checked) return checked;
  if (!RmsNormMulVec256Pairs(norm, mul))
    return Rejected("llmp.rms_norm_mul_vec256 requires 16-byte-aligned 2-D F32 width 1028..8192");
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (!detail::Aligned(x, 16) || !detail::Aligned(weight, 16) || !detail::Aligned(mul, 16))
    return Rejected("llmp.rms_norm_mul_vec256 requires 16-byte aligned operands");
  if (detail::Overlap(mul, weight) ||
      (detail::Overlap(mul, x) && (mul->data != x->data || mul->nb[1] != x->nb[1])))
    return Rejected("llmp.rms_norm_mul_vec256 output overlaps an operand");
  return {};
}

bool AddRmsNormMulBf16Pairs(const ggml_tensor* add, const ggml_tensor* norm, const ggml_tensor* mul,
                            const ggml_tensor* bf16) {
  if (add == nullptr || norm == nullptr || add->op != GGML_OP_ADD ||
      !RmsNormMulBf16Pairs(norm, mul, bf16))
    return false;
  const ggml_tensor* x = norm->src[0];
  while (x != nullptr && x->op == GGML_OP_RESHAPE && x->view_offs == 0 && x->view_src != nullptr)
    x = x->view_src;
  if (x != add) return false;
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  if (a == nullptr || b == nullptr || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
      add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_are_same_shape(a, add) ||
      !ggml_are_same_shape(b, add) || add->ne[0] != norm->ne[0] ||
      ggml_nelements(add) != ggml_nelements(norm))
    return false;
  if (add->ne[2] > 1 || add->ne[3] > 1) return ggml_is_contiguous(a) && ggml_is_contiguous(b);
  return a->nb[0] == sizeof(float) && a->nb[1] % sizeof(float) == 0 && b->nb[0] == sizeof(float) &&
         b->nb[1] % sizeof(float) == 0;
}

std::expected<void, KernelFailure> CheckAddRmsNormMulBf16(const ggml_tensor* add,
                                                          const ggml_tensor* norm,
                                                          const ggml_tensor* mul,
                                                          const ggml_tensor* bf16) {
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckRmsNormMulBf16(norm, mul, bf16); !checked) return checked;
  if (!AddRmsNormMulBf16Pairs(add, norm, mul, bf16))
    return Rejected("llmp.add_rms_norm_mul_bf16 requires packed 2-D F32 add into norm+bf16");
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const auto bad_overlap = [](const ggml_tensor* dst, const ggml_tensor* src) {
    if (!detail::Overlap(dst, src)) return false;
    return dst->data != src->data || dst->nb[1] != src->nb[1];
  };
  if (bad_overlap(add, a) || bad_overlap(add, b) || detail::Overlap(add, weight) ||
      detail::Overlap(add, mul) || detail::Overlap(add, bf16) || detail::Overlap(bf16, a) ||
      detail::Overlap(bf16, b) || bad_overlap(mul, a) || bad_overlap(mul, b))
    return Rejected("llmp.add_rms_norm_mul_bf16 outputs overlap an operand");
  return {};
}

bool AddRmsNormMulF16Pairs(const ggml_tensor* add, const ggml_tensor* norm, const ggml_tensor* mul,
                           const ggml_tensor* copy) {
  if (add == nullptr || norm == nullptr || add->op != GGML_OP_ADD ||
      !RmsNormMulF16Pairs(norm, mul, copy))
    return false;
  const ggml_tensor* x = norm->src[0];
  while (x != nullptr && x->op == GGML_OP_RESHAPE && x->view_offs == 0 && x->view_src != nullptr)
    x = x->view_src;
  if (x != add) return false;
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  if (a == nullptr || b == nullptr || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
      add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_are_same_shape(a, add) ||
      !ggml_are_same_shape(b, add) || add->ne[0] != norm->ne[0] ||
      ggml_nelements(add) != ggml_nelements(norm))
    return false;
  if (add->ne[2] > 1 || add->ne[3] > 1) return ggml_is_contiguous(a) && ggml_is_contiguous(b);
  return a->nb[0] == sizeof(float) && a->nb[1] % sizeof(float) == 0 && b->nb[0] == sizeof(float) &&
         b->nb[1] % sizeof(float) == 0;
}

std::expected<void, KernelFailure> CheckAddRmsNormMulF16(const ggml_tensor* add,
                                                         const ggml_tensor* norm,
                                                         const ggml_tensor* mul,
                                                         const ggml_tensor* copy) {
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckRmsNormMulF16(norm, mul, copy); !checked) return checked;
  if (!AddRmsNormMulF16Pairs(add, norm, mul, copy))
    return Rejected("llmp.add_rms_norm_mul_f16 requires packed 2-D F32 add into norm+f16");
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const ggml_tensor* half = copy->src[1];
  const auto bad_overlap = [](const ggml_tensor* dst, const ggml_tensor* src) {
    if (!detail::Overlap(dst, src)) return false;
    return dst->data != src->data || dst->nb[1] != src->nb[1];
  };
  if (bad_overlap(add, a) || bad_overlap(add, b) || detail::Overlap(add, weight) ||
      detail::Overlap(add, mul) || detail::Overlap(add, half) || detail::Overlap(half, a) ||
      detail::Overlap(half, b) || detail::Overlap(half, weight) || detail::Overlap(half, mul) ||
      detail::Overlap(mul, weight) || bad_overlap(mul, a) || bad_overlap(mul, b))
    return Rejected("llmp.add_rms_norm_mul_f16 outputs overlap an operand");
  return {};
}

std::optional<int> BlockMixQueryIndex(const ggml_tensor* mix, const ggml_tensor* src) {
  if (mix == nullptr || src == nullptr || LlmpOpOf(mix) != LlmpOp::kBlockMix) return std::nullopt;
  const std::int64_t w = mix->ne[0];
  const std::int64_t q = mix->ne[1];
  const std::int64_t rows = mix->ne[2];
  if (q < 1 || q > 4) return std::nullopt;
  if (src == mix) {
    return q == 1 ? std::optional<int>(0) : std::nullopt;
  }
  const ggml_tensor* cur = src;
  if (cur->op == GGML_OP_CONT) {
    if (cur->src[0] == nullptr || cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) ||
        cur->ne[0] != w || cur->ne[1] != rows || cur->ne[2] != 1 || cur->ne[3] != 1) {
      return std::nullopt;
    }
    cur = cur->src[0];
    if (cur == mix) {
      return q == 1 ? std::optional<int>(0) : std::nullopt;
    }
  }
  if (cur->type != GGML_TYPE_F32 || cur->ne[0] != w || cur->ne[1] != rows || cur->ne[2] != 1 ||
      cur->ne[3] != 1 || cur->nb[0] != sizeof(float)) {
    return std::nullopt;
  }
  if (rows > 1 && cur->nb[1] != mix->nb[2]) return std::nullopt;
  std::size_t offs = 0;
  const ggml_tensor* root = cur;
  while (root->view_src != nullptr) {
    offs += root->view_offs;
    root = root->view_src;
    if (root == mix) break;
  }
  if (root != mix) return std::nullopt;
  if (mix->nb[1] == 0 || (offs % mix->nb[1]) != 0) return std::nullopt;
  const std::size_t idx = offs / mix->nb[1];
  if (idx >= static_cast<std::size_t>(q)) return std::nullopt;
  return static_cast<int>(idx);
}

std::expected<void, KernelFailure> CheckBlockMixRmsNorm(std::span<const ggml_tensor* const> nodes,
                                                        bool emit_mix, bool emit_f32_with_bf16) {
  if (nodes.size() < 2) {
    return Rejected("llmp.block_mix_rms_norm requires a block_mix node and its norm group(s)");
  }
  const ggml_tensor* mix = nodes[0];
  if (auto checked = CheckBlockMix(mix); !checked) return checked;
  const std::int64_t w = mix->ne[0];
  const int q = static_cast<int>(mix->ne[1]);
  const std::int64_t rows = mix->ne[2];

  std::array<const ggml_tensor*, 4> weights{};
  std::array<const ggml_tensor*, 4> f32_outs{};
  std::array<const ggml_tensor*, 4> bf16_outs{};
  std::size_t idx = 1;
  for (int k = 0; k < q; ++k) {
    if (idx >= nodes.size() || nodes[idx] == nullptr || nodes[idx]->op != GGML_OP_RMS_NORM) {
      return Rejected("llmp.block_mix_rms_norm missing rms_norm for query");
    }
    const ggml_tensor* norm = nodes[idx++];
    if (auto checked = CheckRmsNorm(norm); !checked) return checked;
    const auto q_idx = BlockMixQueryIndex(mix, norm->src[0]);
    if (!q_idx || *q_idx != k) {
      return Rejected("llmp.block_mix_rms_norm norm input does not match block_mix query");
    }
    if (norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm) || norm->ne[0] != w ||
        norm->ne[1] != rows || norm->ne[2] != 1 || norm->ne[3] != 1) {
      return Rejected("llmp.block_mix_rms_norm requires packed 2-D F32 rms_norm");
    }
    const ggml_tensor* mul = nullptr;
    if (idx < nodes.size() && nodes[idx] != nullptr && nodes[idx]->op == GGML_OP_MUL) {
      mul = nodes[idx++];
      if (auto checked = CheckRmsNormMul(norm, mul); !checked) return checked;
      const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
      if (weight == nullptr || weight->type != GGML_TYPE_F32 || weight->ne[0] != w ||
          ggml_nelements(weight) != w || weight->nb[0] != sizeof(float) ||
          mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
          !ggml_are_same_shape(mul, norm)) {
        return Rejected("llmp.block_mix_rms_norm requires 1-D F32 weight and packed F32 mul");
      }
      weights[static_cast<std::size_t>(k)] = weight;
    }
    const ggml_tensor* bf16 = nullptr;
    if (mul != nullptr && idx < nodes.size() && nodes[idx] != nullptr &&
        LlmpOpOf(nodes[idx]) == LlmpOp::kBf16) {
      bf16 = nodes[idx++];
      if (auto checked = CheckRmsNormMulBf16(norm, mul, bf16); !checked) return checked;
    }
    const ggml_tensor* f32_out = mul != nullptr ? mul : norm;
    if (bf16 == nullptr || emit_f32_with_bf16) {
      f32_outs[static_cast<std::size_t>(k)] = f32_out;
    }
    bf16_outs[static_cast<std::size_t>(k)] = bf16;
  }
  if (idx != nodes.size()) {
    return Rejected("llmp.block_mix_rms_norm has trailing unconsumed nodes");
  }

  std::array<const ggml_tensor*, 7> inputs{};
  std::size_t n_inputs = 0;
  inputs[n_inputs++] = mix->src[0];
  inputs[n_inputs++] = mix->src[1];
  if (mix->src[2] != nullptr) inputs[n_inputs++] = mix->src[2];
  for (int k = 0; k < q; ++k) {
    if (weights[static_cast<std::size_t>(k)] != nullptr) {
      inputs[n_inputs++] = weights[static_cast<std::size_t>(k)];
    }
  }

  std::array<const ggml_tensor*, 9> outputs{};
  std::size_t n_outputs = 0;
  if (emit_mix) outputs[n_outputs++] = mix;
  for (int k = 0; k < q; ++k) {
    if (f32_outs[static_cast<std::size_t>(k)] != nullptr) {
      outputs[n_outputs++] = f32_outs[static_cast<std::size_t>(k)];
    }
    if (bf16_outs[static_cast<std::size_t>(k)] != nullptr) {
      outputs[n_outputs++] = bf16_outs[static_cast<std::size_t>(k)];
    }
  }
  for (std::size_t oi = 0; oi < n_outputs; ++oi) {
    for (std::size_t ii = 0; ii < n_inputs; ++ii) {
      if (detail::Overlap(outputs[oi], inputs[ii])) {
        const bool same_partial = mix->src[2] != nullptr && inputs[ii] == mix->src[2] &&
                                  outputs[oi] != mix && outputs[oi]->type == GGML_TYPE_F32 &&
                                  outputs[oi]->data == inputs[ii]->data &&
                                  outputs[oi]->nb[1] == inputs[ii]->nb[1];
        if (!same_partial) {
          return Rejected("llmp.block_mix_rms_norm output overlaps an operand");
        }
      }
    }
    for (std::size_t oj = oi + 1; oj < n_outputs; ++oj) {
      if (detail::Overlap(outputs[oi], outputs[oj])) {
        return Rejected("llmp.block_mix_rms_norm outputs overlap each other");
      }
    }
  }
  return {};
}

bool AddSoftplusMulPairs(const ggml_tensor* add, const ggml_tensor* sp, const ggml_tensor* mul) {
  if (add == nullptr || sp == nullptr || mul == nullptr || add->op != GGML_OP_ADD ||
      sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS ||
      mul->op != GGML_OP_MUL || sp->src[0] != add || (mul->src[0] != sp && mul->src[1] != sp))
    return false;
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const ggml_tensor* c = mul->src[0] == sp ? mul->src[1] : mul->src[0];
  if (a == nullptr || b == nullptr || c == nullptr || c == sp || c == add) return false;
  if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32 ||
      add->type != GGML_TYPE_F32 || sp->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32)
    return false;
  if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(c) ||
      !ggml_is_contiguous(add) || !ggml_is_contiguous(sp) || !ggml_is_contiguous(mul))
    return false;
  if (!ggml_are_same_shape(a, add) || !ggml_are_same_shape(add, sp) ||
      !ggml_are_same_shape(sp, mul))
    return false;
  const bool b_ok =
      ggml_are_same_shape(b, a) || (b->ne[0] == a->ne[0] && ggml_nelements(b) == b->ne[0]);
  const bool c_ok =
      ggml_are_same_shape(c, a) || (c->ne[0] == a->ne[0] && ggml_nelements(c) == c->ne[0]);
  return b_ok && c_ok && ggml_nelements(mul) > 0 && ggml_nelements(mul) <= INT32_MAX - 255 &&
         mul->ne[0] > 0 && mul->ne[0] <= INT32_MAX;
}

std::expected<void, KernelFailure> CheckAddSoftplusMul(const ggml_tensor* add,
                                                       const ggml_tensor* sp,
                                                       const ggml_tensor* mul) {
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckUnary(sp); !checked) return checked;
  if (auto checked = CheckBinary(mul, GGML_OP_MUL); !checked) return checked;
  if (!AddSoftplusMulPairs(add, sp, mul))
    return Rejected("llmp.add_softplus_mul requires contiguous F32 add + softplus + mul");
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const ggml_tensor* c = mul->src[0] == sp ? mul->src[1] : mul->src[0];
  if (detail::Overlap(mul, b) || detail::Overlap(mul, c) ||
      (detail::Overlap(mul, a) && mul->data != a->data))
    return Rejected("llmp.add_softplus_mul output overlaps an operand");
  return {};
}

std::optional<Strided2dF32> CollapseStrided2dF32(const ggml_tensor* t) {
  if (t == nullptr || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return std::nullopt;
  int dims = 0;
  std::int64_t ne[4] = {1, 1, 1, 1};
  std::size_t nb[4] = {sizeof(float), 0, 0, 0};
  for (int d = 0; d < 4; ++d) {
    if (t->ne[d] > 1) {
      if (dims > 0 && t->nb[d] == static_cast<std::size_t>(ne[dims - 1]) * nb[dims - 1]) {
        ne[dims - 1] *= t->ne[d];
      } else {
        ne[dims] = t->ne[d];
        nb[dims] = t->nb[d];
        ++dims;
      }
    }
  }
  if (dims != 2 || nb[0] != sizeof(float) || (nb[1] % sizeof(float)) != 0 ||
      nb[1] < static_cast<std::size_t>(ne[0]) * sizeof(float))
    return std::nullopt;
  return Strided2dF32{.row_elems = ne[0], .rows = ne[1], .pitch = nb[1]};
}

std::optional<Strided3dF32> MatchStrided3dF32(const ggml_tensor* t) {
  if (t == nullptr || t->type != GGML_TYPE_F32 || t->ne[3] != 1) return std::nullopt;
  const std::int64_t head_dim = t->ne[0];
  const std::int64_t heads = t->ne[1];
  const std::int64_t rows = t->ne[2];
  if (head_dim <= 0 || (head_dim & 3) != 0 || heads <= 0 || rows <= 0) return std::nullopt;
  if (t->nb[0] != sizeof(float) || (t->view_offs & 15U) != 0) return std::nullopt;
  const std::size_t head_bytes = static_cast<std::size_t>(head_dim) * sizeof(float);
  if (t->nb[1] < head_bytes || (t->nb[1] & 15U) != 0 || (t->nb[2] & 15U) != 0) return std::nullopt;
  if (rows > 1 && t->nb[2] < static_cast<std::size_t>(heads) * t->nb[1]) return std::nullopt;
  return Strided3dF32{.head_dim = head_dim,
                      .heads = heads,
                      .rows = rows,
                      .head_stride = t->nb[1],
                      .row_stride = t->nb[2]};
}

bool SigmoidMulPairs(const ggml_tensor* sig, const ggml_tensor* mul) {
  if (sig == nullptr || mul == nullptr || sig->op != GGML_OP_UNARY ||
      ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL ||
      (mul->src[0] != sig && mul->src[1] != sig))
    return false;
  const ggml_tensor* g = sig->src[0];
  const ggml_tensor* x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
  if (g == nullptr || x == nullptr || g->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
      sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
      !ggml_is_contiguous(mul) || !ggml_are_same_shape(x, mul) || ggml_nelements(mul) <= 0 ||
      ggml_nelements(mul) > INT32_MAX)
    return false;
  if (ggml_is_contiguous(g) && ggml_are_same_shape(g, x)) return true;
  return (CollapseStrided2dF32(g).has_value() || MatchStrided3dF32(g).has_value()) &&
         ggml_nelements(g) == ggml_nelements(x);
}

std::expected<void, KernelFailure> CheckSigmoidMul(const ggml_tensor* sig, const ggml_tensor* mul) {
  if (sig == nullptr || mul == nullptr)
    return Rejected("llmp.sigmoid_mul requires sigmoid and mul nodes");
  const ggml_tensor* g = sig->src[0];
  if (g != nullptr && ggml_is_contiguous(g)) {
    if (auto checked = CheckUnary(sig); !checked) return checked;
  } else {
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        !detail::IsF32(sig) || !detail::IsF32(g) || !detail::Bound(g) || !detail::AllSane({g}) ||
        !detail::Current(g) || !detail::Aligned(g, sizeof(float)))
      return Rejected("llmp.sigmoid_mul strided gate requires a bound aligned F32 view");
  }
  if (auto checked = CheckBinary(mul, GGML_OP_MUL); !checked) return checked;
  if (!SigmoidMulPairs(sig, mul))
    return Rejected("llmp.sigmoid_mul requires contiguous or 2D-strided F32 sigmoid and mul");
  const ggml_tensor* x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
  if (detail::Overlap(mul, g) || detail::Overlap(mul, x))
    return Rejected("llmp.sigmoid_mul output overlaps an operand");
  return {};
}

bool SigmoidMulBf16Pairs(const ggml_tensor* sig, const ggml_tensor* mul, const ggml_tensor* bf16) {
  return SigmoidMulPairs(sig, mul) && bf16 != nullptr && LlmpOpOf(bf16) == LlmpOp::kBf16 &&
         bf16->src[0] == mul && bf16->type == GGML_TYPE_BF16 && ggml_is_contiguous(bf16) &&
         ggml_are_same_shape(bf16, mul);
}

std::expected<void, KernelFailure> CheckSigmoidMulBf16(const ggml_tensor* sig,
                                                       const ggml_tensor* mul,
                                                       const ggml_tensor* bf16) {
  if (auto checked = CheckSigmoidMul(sig, mul); !checked) return checked;
  if (auto checked = CheckBf16(bf16); !checked) return checked;
  if (!SigmoidMulBf16Pairs(sig, mul, bf16))
    return Rejected("llmp.sigmoid_mul_bf16 requires sigmoid_mul followed by llmp.bf16");
  const ggml_tensor* g = sig->src[0];
  const ggml_tensor* x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
  if (detail::Overlap(bf16, g) || detail::Overlap(bf16, x))
    return Rejected("llmp.sigmoid_mul_bf16 output overlaps an operand");
  return {};
}

bool DualRmsNormConcatBf16Pairs(const ggml_tensor* dual, const ggml_tensor* bf16) {
  return dual != nullptr && bf16 != nullptr && LlmpOpOf(dual) == LlmpOp::kDualRmsNormConcat &&
         LlmpOpOf(bf16) == LlmpOp::kBf16 && bf16->src[0] == dual && bf16->type == GGML_TYPE_BF16 &&
         ggml_is_contiguous(bf16) && ggml_are_same_shape(bf16, dual);
}

std::expected<void, KernelFailure> CheckDualRmsNormConcatBf16(const ggml_tensor* dual,
                                                              const ggml_tensor* bf16) {
  if (auto checked = CheckDualRmsNormConcat(dual); !checked) return checked;
  if (auto checked = CheckBf16(bf16); !checked) return checked;
  if (!DualRmsNormConcatBf16Pairs(dual, bf16))
    return Rejected(
        "llmp.dual_rms_norm_concat_bf16 requires llmp.dual_rms_norm_concat followed by llmp.bf16");
  if (detail::Overlap(bf16, dual->src[0]) || detail::Overlap(bf16, dual->src[1]))
    return Rejected("llmp.dual_rms_norm_concat_bf16 output overlaps an operand");
  return {};
}

std::expected<void, KernelFailure> CheckBlockMixDualRmsNormConcat(const ggml_tensor* mix,
                                                                  const ggml_tensor* dual,
                                                                  const ggml_tensor* bf16) {
  if (auto checked = CheckBlockMix(mix); !checked) return checked;
  if (auto checked = CheckDualRmsNormConcat(dual); !checked) return checked;
  if (mix->src[1]->ne[1] != 1)
    return Rejected("llmp.block_mix_dual_rms_norm_concat requires q == 1");
  const ggml_tensor* x = dual->src[0];
  const ggml_tensor* m = dual->src[1];
  const bool m_is_mix = (m == mix) || (m->view_src == mix && m->view_offs == 0);
  if (!m_is_mix || m->ne[0] != mix->ne[0] || m->ne[1] != mix->ne[2] || x->ne[0] != mix->ne[0] ||
      x->ne[1] != mix->ne[2])
    return Rejected("llmp.block_mix_dual_rms_norm_concat requires dual->src[1] to be mix output");
  if (detail::Overlap(mix, x))
    return Rejected("llmp.block_mix_dual_rms_norm_concat mix output overlaps x");
  const ggml_tensor* norm_out = dual;
  if (bf16 != nullptr) {
    if (auto checked = CheckDualRmsNormConcatBf16(dual, bf16); !checked) return checked;
    norm_out = bf16;
  }
  if (detail::Overlap(norm_out, mix) || detail::Overlap(norm_out, mix->src[0]) ||
      detail::Overlap(norm_out, mix->src[1]) ||
      (mix->src[2] != nullptr && detail::Overlap(norm_out, mix->src[2])) ||
      detail::Overlap(norm_out, x))
    return Rejected("llmp.block_mix_dual_rms_norm_concat norm output overlaps an operand or mix");
  return {};
}

bool RmsNormScaleMulBf16Pairs(const ggml_tensor* norm, const ggml_tensor* scale,
                              const ggml_tensor* mul, const ggml_tensor* bf16) {
  if (norm == nullptr || scale == nullptr || mul == nullptr || bf16 == nullptr ||
      norm->op != GGML_OP_RMS_NORM || scale->op != GGML_OP_SCALE || mul->op != GGML_OP_MUL ||
      LlmpOpOf(bf16) != LlmpOp::kBf16 || scale->src[0] != norm ||
      (mul->src[0] != scale && mul->src[1] != scale) || bf16->src[0] != mul)
    return false;
  float factor = 0.0f;
  float bias = 0.0f;
  std::memcpy(&factor, scale->op_params, sizeof(float));
  std::memcpy(&bias, reinterpret_cast<const char*>(scale->op_params) + sizeof(float),
              sizeof(float));
  if (!std::isfinite(factor) || bias != 0.0f) return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* weight = mul->src[0] == scale ? mul->src[1] : mul->src[0];
  return x != nullptr && weight != nullptr && x->type == GGML_TYPE_F32 &&
         weight->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 &&
         mul->type == GGML_TYPE_F32 && bf16->type == GGML_TYPE_BF16 && ggml_is_contiguous(bf16) &&
         ggml_is_contiguous(mul) && ggml_are_same_shape(bf16, mul) &&
         ggml_are_same_shape(mul, scale) && ggml_are_same_shape(scale, norm) &&
         x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 && x->ne[2] == 1 &&
         x->ne[3] == 1 && x->ne[1] >= 1 && x->ne[1] <= INT32_MAX && x->ne[0] >= 1 &&
         x->ne[0] <= INT32_MAX - 1024 && weight->ne[0] == x->ne[0] &&
         ggml_nelements(weight) == weight->ne[0] && weight->nb[0] == sizeof(float);
}

std::expected<void, KernelFailure> CheckRmsNormScaleMulBf16(const ggml_tensor* norm,
                                                            const ggml_tensor* scale,
                                                            const ggml_tensor* mul,
                                                            const ggml_tensor* bf16) {
  if (auto checked = CheckRmsNorm(norm); !checked) return checked;
  if (auto checked = CheckScale(scale); !checked) return checked;
  if (auto checked = CheckBinary(mul, GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckBf16(bf16); !checked) return checked;
  if (!RmsNormScaleMulBf16Pairs(norm, scale, mul, bf16))
    return Rejected("llmp.rms_norm_scale_mul_bf16 fuses packed 2-D norm, scale, mul, and BF16");
  const ggml_tensor* weight = mul->src[0] == scale ? mul->src[1] : mul->src[0];
  if (detail::Overlap(bf16, norm->src[0]) || detail::Overlap(bf16, weight))
    return Rejected("llmp.rms_norm_scale_mul_bf16's BF16 rows overlap an operand");
  return {};
}

bool ConcatRowsPairs(std::span<const ggml_tensor* const> nodes, bool bf16) {
  const std::size_t min_nodes = 2;
  const std::size_t max_nodes = bf16 ? 8 : 7;
  if (nodes.size() < min_nodes || nodes.size() > max_nodes) return false;
  const std::size_t concats = bf16 ? nodes.size() - 1 : nodes.size();
  if (!bf16) {
    for (std::size_t k = 0; k < concats; ++k) {
      if (IsInPlaceContiguousDim1Concat(nodes[k])) return false;
    }
  }
  const ggml_tensor* first = nodes[0];
  if (first == nullptr || first->op != GGML_OP_CONCAT || first->op_params[0] != 1 ||
      !ggml_is_contiguous(first) || first->ne[2] != 1 || first->ne[3] != 1)
    return false;
  const ggml_type elem_type = first->type;
  if (bf16) {
    if (elem_type != GGML_TYPE_F32) return false;
  } else if (elem_type != GGML_TYPE_F32 && elem_type != GGML_TYPE_BF16) {
    return false;
  }
  const std::int64_t width = first->ne[0];
  if (width < 1 || width > INT32_MAX) return false;
  const auto leaf_ok = [&](const ggml_tensor* t) {
    return t != nullptr && t->type == elem_type && ggml_is_contiguous(t) && t->ne[0] == width &&
           t->ne[1] >= 1 && t->ne[2] == 1 && t->ne[3] == 1;
  };
  if (!leaf_ok(first->src[0]) || !leaf_ok(first->src[1])) return false;
  std::int64_t total_rows = first->src[0]->ne[1] + first->src[1]->ne[1];
  for (std::size_t k = 1; k < concats; ++k) {
    const ggml_tensor* c = nodes[k];
    if (c == nullptr || c->op != GGML_OP_CONCAT || c->op_params[0] != 1 || c->type != elem_type ||
        !ggml_is_contiguous(c) || c->ne[0] != width || c->ne[2] != 1 || c->ne[3] != 1 ||
        c->src[0] != nodes[k - 1] || !leaf_ok(c->src[1]))
      return false;
    total_rows += c->src[1]->ne[1];
  }
  const ggml_tensor* last_concat = nodes[concats - 1];
  if (total_rows != last_concat->ne[1] || total_rows > INT32_MAX) return false;
  if (bf16) {
    const ggml_tensor* b = nodes.back();
    if (b == nullptr || LlmpOpOf(b) != LlmpOp::kBf16 || b->src[0] != last_concat ||
        b->type != GGML_TYPE_BF16 || !ggml_is_contiguous(b) || !ggml_are_same_shape(b, last_concat))
      return false;
  }
  return true;
}

std::expected<void, KernelFailure> CheckConcatRows(std::span<const ggml_tensor* const> nodes,
                                                   bool bf16) {
  if (!ConcatRowsPairs(nodes, bf16))
    return Rejected("llmp.concat_rows/bf16 requires a contiguous 2-D dim-1 F32/BF16 concat chain");
  const std::size_t concats = bf16 ? nodes.size() - 1 : nodes.size();
  for (std::size_t k = 0; k < concats; ++k) {
    if (auto checked = CheckConcat(nodes[k]); !checked) return checked;
  }
  if (bf16) {
    if (auto checked = CheckBf16(nodes.back()); !checked) return checked;
  }
  const ggml_tensor* dst = nodes.back();
  if (detail::Overlap(dst, nodes[0]->src[0]))
    return Rejected("llmp.concat_rows/bf16 output overlaps a source segment");
  for (std::size_t k = 0; k < concats; ++k) {
    if (detail::Overlap(dst, nodes[k]->src[1]))
      return Rejected("llmp.concat_rows/bf16 output overlaps a source segment");
  }
  return {};
}

bool NormAddNormBf16Pairs(const ggml_tensor* norm1, const ggml_tensor* mul1,
                          const ggml_tensor* add1, const ggml_tensor* norm2,
                          const ggml_tensor* mul2, const ggml_tensor* bf16) {
  if (norm1 == nullptr || mul1 == nullptr || add1 == nullptr || norm2 == nullptr ||
      norm1->op != GGML_OP_RMS_NORM || mul1->op != GGML_OP_MUL || add1->op != GGML_OP_ADD ||
      (mul1->src[0] != norm1 && mul1->src[1] != norm1) ||
      (add1->src[0] != mul1 && add1->src[1] != mul1) || norm2->src[0] != add1 ||
      !RmsNormMulBf16Pairs(norm2, mul2, bf16))
    return false;
  const ggml_tensor* x1 = norm1->src[0];
  const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
  const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
  return x1 != nullptr && w1 != nullptr && res != nullptr && x1->type == GGML_TYPE_F32 &&
         w1->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 && add1->type == GGML_TYPE_F32 &&
         ggml_is_contiguous(add1) && ggml_are_same_shape(x1, add1) &&
         ggml_are_same_shape(res, add1) && x1->nb[0] == sizeof(float) &&
         x1->nb[1] % sizeof(float) == 0 && res->nb[0] == sizeof(float) &&
         res->nb[1] % sizeof(float) == 0 && w1->ne[0] == x1->ne[0] &&
         ggml_nelements(w1) == w1->ne[0] && w1->nb[0] == sizeof(float);
}

std::expected<void, KernelFailure> CheckNormAddNormBf16(
    const ggml_tensor* norm1, const ggml_tensor* mul1, const ggml_tensor* add1,
    const ggml_tensor* norm2, const ggml_tensor* mul2, const ggml_tensor* bf16) {
  if (auto checked = CheckRmsNorm(norm1); !checked) return checked;
  if (auto checked = CheckBinary(mul1, GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckBinary(add1, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckRmsNormMulBf16(norm2, mul2, bf16); !checked) return checked;
  if (!NormAddNormBf16Pairs(norm1, mul1, add1, norm2, mul2, bf16))
    return Rejected("llmp.norm_add_norm_bf16 requires packed 2-D F32 post-norm add into pre-norm");
  const ggml_tensor* x1 = norm1->src[0];
  const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
  const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
  const ggml_tensor* w2 = mul2->src[0] == norm2 ? mul2->src[1] : mul2->src[0];
  if (detail::Overlap(add1, x1) || detail::Overlap(add1, w1) || detail::Overlap(add1, res) ||
      detail::Overlap(add1, w2) || detail::Overlap(add1, bf16) || detail::Overlap(bf16, x1) ||
      detail::Overlap(bf16, w1) || detail::Overlap(bf16, res) || detail::Overlap(bf16, w2))
    return Rejected("llmp.norm_add_norm_bf16 outputs overlap an operand");
  return {};
}

bool NormAddNormF32Pairs(std::span<const ggml_tensor* const> nodes) {
  const bool has_f16 = !nodes.empty() && nodes.back() != nullptr && nodes.back()->op == GGML_OP_CPY;
  const std::size_t base_n = nodes.size() - (has_f16 ? 1 : 0);
  const bool scaled = base_n == 6;
  if (base_n != 5 && !scaled) return false;
  const ggml_tensor* norm1 = nodes[0];
  const ggml_tensor* mul1 = nodes[1];
  const ggml_tensor* add1 = nodes[2];
  const ggml_tensor* scale_mul = scaled ? nodes[3] : nullptr;
  const ggml_tensor* norm2 = nodes[scaled ? 4 : 3];
  const ggml_tensor* mul2 = nodes[scaled ? 5 : 4];
  const ggml_tensor* copy = has_f16 ? nodes.back() : nullptr;
  if (norm1 == nullptr || mul1 == nullptr || add1 == nullptr || norm2 == nullptr ||
      mul2 == nullptr || norm1->op != GGML_OP_RMS_NORM || mul1->op != GGML_OP_MUL ||
      add1->op != GGML_OP_ADD || (mul1->src[0] != norm1 && mul1->src[1] != norm1) ||
      (add1->src[0] != mul1 && add1->src[1] != mul1) || norm2->op != GGML_OP_RMS_NORM ||
      mul2->op != GGML_OP_MUL || (mul2->src[0] != norm2 && mul2->src[1] != norm2))
    return false;
  if (has_f16) {
    const ggml_tensor* half = copy->src[1];
    if (copy->src[0] != mul2 || half == nullptr || half->type != GGML_TYPE_F16 ||
        !ggml_is_contiguous(half) || !ggml_are_same_shape(half, mul2))
      return false;
  }
  const ggml_tensor* out1 = add1;
  if (scaled) {
    if (scale_mul == nullptr || scale_mul->op != GGML_OP_MUL ||
        (scale_mul->src[0] != add1 && scale_mul->src[1] != add1))
      return false;
    const ggml_tensor* sc = scale_mul->src[0] == add1 ? scale_mul->src[1] : scale_mul->src[0];
    if (sc == nullptr || sc->type != GGML_TYPE_F32 || ggml_nelements(sc) != 1 ||
        scale_mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale_mul) ||
        !ggml_are_same_shape(scale_mul, add1))
      return false;
    out1 = scale_mul;
  }
  if (norm2->src[0] != out1) return false;
  const ggml_tensor* x1 = norm1->src[0];
  const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
  const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
  const ggml_tensor* w2 = mul2->src[0] == norm2 ? mul2->src[1] : mul2->src[0];
  return x1 != nullptr && w1 != nullptr && res != nullptr && w2 != nullptr &&
         x1->type == GGML_TYPE_F32 && w1->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 &&
         add1->type == GGML_TYPE_F32 && w2->type == GGML_TYPE_F32 && mul2->type == GGML_TYPE_F32 &&
         x1->ne[2] == 1 && x1->ne[3] == 1 && ggml_is_contiguous(add1) && ggml_is_contiguous(mul2) &&
         ggml_are_same_shape(x1, add1) && ggml_are_same_shape(res, add1) &&
         ggml_are_same_shape(mul2, add1) && x1->nb[0] == sizeof(float) &&
         x1->nb[1] % sizeof(float) == 0 && res->nb[0] == sizeof(float) &&
         res->nb[1] % sizeof(float) == 0 && w1->ne[0] == x1->ne[0] &&
         ggml_nelements(w1) == w1->ne[0] && w1->nb[0] == sizeof(float) && w2->ne[0] == x1->ne[0] &&
         ggml_nelements(w2) == w2->ne[0] && w2->nb[0] == sizeof(float);
}

std::expected<void, KernelFailure> CheckNormAddNormF32(std::span<const ggml_tensor* const> nodes) {
  if (!NormAddNormF32Pairs(nodes))
    return Rejected("llmp.norm_add_norm_f32 requires packed 2-D F32 post-norm add into pre-norm");
  const bool has_f16 = nodes.back()->op == GGML_OP_CPY;
  const bool scaled = (nodes.size() - (has_f16 ? 1 : 0)) == 6;
  const ggml_tensor* norm1 = nodes[0];
  const ggml_tensor* mul1 = nodes[1];
  const ggml_tensor* add1 = nodes[2];
  const ggml_tensor* scale_mul = scaled ? nodes[3] : nullptr;
  const ggml_tensor* norm2 = nodes[scaled ? 4 : 3];
  const ggml_tensor* mul2 = nodes[scaled ? 5 : 4];
  const ggml_tensor* copy = has_f16 ? nodes.back() : nullptr;
  if (auto checked = CheckRmsNorm(norm1); !checked) return checked;
  if (auto checked = CheckBinary(mul1, GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckBinary(add1, GGML_OP_ADD); !checked) return checked;
  if (scaled) {
    if (auto checked = CheckBinary(scale_mul, GGML_OP_MUL); !checked) return checked;
  }
  if (auto checked = CheckRmsNormMul(norm2, mul2); !checked) return checked;
  if (has_f16) {
    if (auto checked = CheckConvert(copy); !checked) return checked;
  }
  const ggml_tensor* x1 = norm1->src[0];
  const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
  const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
  const ggml_tensor* sc = nullptr;
  if (scaled) {
    sc = scale_mul->src[0] == add1 ? scale_mul->src[1] : scale_mul->src[0];
  }
  const ggml_tensor* out1 = scaled ? scale_mul : add1;
  const ggml_tensor* w2 = mul2->src[0] == norm2 ? mul2->src[1] : mul2->src[0];
  const ggml_tensor* half = has_f16 ? copy->src[1] : nullptr;
  // In-place exact aliasing (out1 == res or out1 == x1; mul2 == x1 or mul2 == res)
  // is safe because x1 and res are read before out1/mul2 are written and never
  // re-read after; reject partial overlaps and any overlap with weights/scale/each other.
  const auto safe_alias = [](const ggml_tensor* dst, const ggml_tensor* src) {
    return !detail::Overlap(dst, src) ||
           (dst->data == src->data && ggml_is_contiguous(src) && ggml_are_same_shape(dst, src));
  };
  if (!safe_alias(out1, x1) || !safe_alias(out1, res) || detail::Overlap(out1, w1) ||
      detail::Overlap(out1, w2) || (sc != nullptr && detail::Overlap(out1, sc)) ||
      detail::Overlap(out1, mul2) || !safe_alias(mul2, x1) || !safe_alias(mul2, res) ||
      detail::Overlap(mul2, w1) || detail::Overlap(mul2, w2) ||
      (sc != nullptr && detail::Overlap(mul2, sc)) ||
      (half != nullptr &&
       (detail::Overlap(half, x1) || detail::Overlap(half, w1) || detail::Overlap(half, res) ||
        detail::Overlap(half, w2) || (sc != nullptr && detail::Overlap(half, sc)) ||
        detail::Overlap(half, out1) || detail::Overlap(half, mul2))))
    return Rejected("llmp.norm_add_norm_f32 outputs overlap an operand");
  return {};
}

bool BatchBf16ToF32Entry(const ggml_tensor* copy) {
  if (copy == nullptr || copy->op != GGML_OP_CPY || copy->src[0] == nullptr ||
      copy->src[1] == nullptr)
    return false;
  const ggml_tensor* src = copy->src[0];
  const ggml_tensor* dst = copy->src[1];
  const std::int64_t n = ggml_nelements(src);
  return src->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(src) &&
         ggml_is_contiguous(dst) && ggml_are_same_shape(src, dst) && n >= 1 && n <= 16384;
}

std::expected<void, KernelFailure> CheckBatchBf16ToF32(std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() < 2 || nodes.size() > kBatchBf16ToF32Max)
    return Rejected("llmp.batch_bf16_to_f32 takes 2 to 128 small contiguous BF16->F32 converts");
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (!BatchBf16ToF32Entry(nodes[i]))
      return Rejected("llmp.batch_bf16_to_f32 entry is not a small contiguous BF16->F32 convert");
    if (auto checked = CheckConvert(nodes[i]); !checked) return checked;
    const ggml_tensor* dst = nodes[i]->src[1];
    for (std::size_t j = 0; j < nodes.size(); ++j) {
      if (detail::Overlap(dst, nodes[j]->src[0]))
        return Rejected("llmp.batch_bf16_to_f32 output overlaps a source");
      if (i != j && detail::Overlap(dst, nodes[j]->src[1]))
        return Rejected("llmp.batch_bf16_to_f32 outputs overlap each other");
    }
  }
  return {};
}

bool SoftcapPairs(std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() != 3 && nodes.size() != 4) return false;
  const auto* x = nodes.front() ? nodes.front()->src[0] : nullptr;
  if (!x || !IsF32(x) || !ggml_is_contiguous(x) || ggml_nelements(x) % 4 ||
      ggml_nelements(x) > INT32_MAX)
    return false;
  const auto* prev = x;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const auto* n = nodes[i];
    if (!n || n->src[0] != prev || !IsF32(n) || !ggml_is_contiguous(n) ||
        !ggml_are_same_shape(x, n))
      return false;
    if (i + 2 == nodes.size()) {
      if (n->op != GGML_OP_UNARY || ggml_get_unary_op(n) != GGML_UNARY_OP_TANH) return false;
    } else if (n->op != GGML_OP_SCALE || ParamF32(n, 1) != 0 || !std::isfinite(ParamF32(n, 0)))
      return false;
    prev = n;
  }
  return true;
}

std::expected<void, KernelFailure> CheckSoftcap(std::span<const ggml_tensor* const> nodes) {
  if (!SoftcapPairs(nodes)) return Rejected("expected packed F32 scales around tanh");
  for (const auto* n : nodes) {
    if (auto r = n->op == GGML_OP_SCALE ? CheckScale(n) : CheckUnary(n); !r) return r;
  }
  const auto* x = nodes.front()->src[0];
  if (!Disjoint(nodes.back(), x, true)) return Rejected("partial softcap overlap");
  return {};
}

bool NormRopePairs(const ggml_tensor* norm, const ggml_tensor* rope, const ggml_tensor* scale) {
  if (!norm || !rope || norm->op != GGML_OP_RMS_NORM || rope->op != GGML_OP_ROPE ||
      rope->src[0] != norm || !rope->src[1] || rope->src[2] ||
      rope->op_params[2] != GGML_ROPE_TYPE_NEOX || ParamF32(rope, 7) != 0.0f ||
      rope->op_params[11] || rope->op_params[12] || rope->op_params[13] || rope->op_params[14])
    return false;
  const auto* x = norm->src[0];
  if (!x || !IsF32(x) || !IsF32(norm) || !IsF32(rope) || !ggml_are_same_shape(x, rope) ||
      // A complete set of NeoX pairs per warp, with at most eight values per lane.
      x->ne[0] < 64 || x->ne[0] > 256 || x->ne[0] % 64 || x->ne[0] != rope->op_params[1] ||
      x->nb[0] != sizeof(float) || !ggml_is_contiguous(rope) || ggml_nrows(x) > INT32_MAX ||
      !std::isfinite(ParamF32(rope, 5)) || ParamF32(rope, 5) <= 0 ||
      !std::isfinite(ParamF32(rope, 6)) || !std::isfinite(ParamF32(rope, 8)))
    return false;
  return !scale || (scale->op == GGML_OP_SCALE && scale->src[0] == rope && IsF32(scale) &&
                    ggml_are_same_shape(rope, scale) && ggml_is_contiguous(scale) &&
                    std::isfinite(ParamF32(scale, 0)) && ParamF32(scale, 1) == 0.0f);
}

std::expected<void, KernelFailure> CheckNormRope(const ggml_tensor* norm, const ggml_tensor* rope,
                                                 const ggml_tensor* scale) {
  if (!NormRopePairs(norm, rope, scale))
    return Rejected("requires unweighted full-width F32 NeoX rotation");
  if (auto r = CheckRmsNorm(norm); !r) return r;
  if (auto r = CheckRope(rope); !r) return r;
  if (scale) {
    if (auto r = CheckScale(scale); !r) return r;
  }
  const auto* dst = scale ? scale : rope;
  if (Overlap(dst, norm->src[0]) || Overlap(dst, rope->src[1]))
    return Rejected("norm/RoPE output overlaps a source");
  return {};
}

bool GemmaNormRopeScalePairs(const ggml_tensor* norm, const ggml_tensor* mul,
                             const ggml_tensor* rope, const ggml_tensor* scale) {
  if (norm == nullptr || mul == nullptr || rope == nullptr || scale == nullptr ||
      norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE ||
      scale->op != GGML_OP_SCALE || (mul->src[0] != norm && mul->src[1] != norm) ||
      rope->src[0] != mul || scale->src[0] != rope || rope->src[2] != nullptr)
    return false;
  const int mode = rope->op_params[2];
  if ((mode & ~GGML_ROPE_TYPE_NEOX) != 0) return false;
  float ext_factor = 0.0f;
  std::memcpy(&ext_factor, rope->op_params + 7, sizeof(float));
  float s = 0.0f;
  float b = 0.0f;
  std::memcpy(&s, scale->op_params + 0, sizeof(float));
  std::memcpy(&b, scale->op_params + 1, sizeof(float));
  if (ext_factor != 0.0f || !std::isfinite(s) || b != 0.0f) return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (x == nullptr || w == nullptr || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
      scale->type != GGML_TYPE_F32 || !ggml_are_same_shape(scale, rope) ||
      !ggml_are_same_shape(rope, x) || x->ne[0] < 4 || x->ne[0] > 512 || (x->ne[0] % 4) != 0 ||
      rope->op_params[1] != x->ne[0] || rope->op_params[11] != 0 || rope->op_params[12] != 0 ||
      !ggml_is_contiguous(scale) || w->ne[0] != x->ne[0] || ggml_nelements(w) != w->ne[0] ||
      w->nb[0] != sizeof(float) || x->nb[0] != sizeof(float))
    return false;
  if (x->data != nullptr && w->data != nullptr && scale->data != nullptr) {
    if (!detail::AlignedEverywhere(x, 16) || !detail::AlignedEverywhere(w, 16) ||
        !detail::AlignedEverywhere(scale, 16))
      return false;
    if (!detail::Disjoint(scale, x, /*in_place=*/true) || detail::Overlap(scale, w) ||
        (rope->src[1] != nullptr && rope->src[1]->data != nullptr &&
         detail::Overlap(scale, rope->src[1])))
      return false;
  }
  return true;
}

std::expected<void, KernelFailure> CheckGemmaNormRopeScale(const ggml_tensor* norm,
                                                           const ggml_tensor* mul,
                                                           const ggml_tensor* rope,
                                                           const ggml_tensor* scale) {
  if (auto checked = CheckGemmaNormRope(norm, mul, rope); !checked) return checked;
  if (auto checked = CheckScale(scale); !checked) return checked;
  if (!GemmaNormRopeScalePairs(norm, mul, rope, scale))
    return Rejected("llmp.rms_norm_mul_rope_scale requires packed F32 norm/rope into scalar scale");
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (!detail::AlignedEverywhere(x, 16) || !detail::AlignedEverywhere(w, 16) ||
      !detail::AlignedEverywhere(scale, 16))
    return Rejected("llmp.rms_norm_mul_rope_scale requires 16-byte aligned operands");
  if (!detail::Disjoint(scale, x, /*in_place=*/true) || detail::Overlap(scale, w) ||
      detail::Overlap(scale, rope->src[1]))
    return Rejected("llmp.rms_norm_mul_rope_scale output overlaps an operand");
  return {};
}

bool NormAddNormScaleBf16Pairs(const ggml_tensor* norm1, const ggml_tensor* mul1,
                               const ggml_tensor* add1, const ggml_tensor* norm2,
                               const ggml_tensor* scale2, const ggml_tensor* mul2,
                               const ggml_tensor* bf16) {
  if (norm1 == nullptr || mul1 == nullptr || add1 == nullptr || norm2 == nullptr ||
      norm1->op != GGML_OP_RMS_NORM || mul1->op != GGML_OP_MUL || add1->op != GGML_OP_ADD ||
      (mul1->src[0] != norm1 && mul1->src[1] != norm1) ||
      (add1->src[0] != mul1 && add1->src[1] != mul1) || norm2->src[0] != add1 ||
      !RmsNormScaleMulBf16Pairs(norm2, scale2, mul2, bf16))
    return false;
  const ggml_tensor* x1 = norm1->src[0];
  const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
  const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
  return x1 != nullptr && w1 != nullptr && res != nullptr && x1->type == GGML_TYPE_F32 &&
         w1->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 && add1->type == GGML_TYPE_F32 &&
         ggml_is_contiguous(add1) && ggml_are_same_shape(x1, add1) &&
         ggml_are_same_shape(res, add1) && x1->nb[0] == sizeof(float) &&
         x1->nb[1] % sizeof(float) == 0 && res->nb[0] == sizeof(float) &&
         res->nb[1] % sizeof(float) == 0 && w1->ne[0] == x1->ne[0] &&
         ggml_nelements(w1) == w1->ne[0] && w1->nb[0] == sizeof(float);
}

std::expected<void, KernelFailure> CheckNormAddNormScaleBf16(
    const ggml_tensor* norm1, const ggml_tensor* mul1, const ggml_tensor* add1,
    const ggml_tensor* norm2, const ggml_tensor* scale2, const ggml_tensor* mul2,
    const ggml_tensor* bf16) {
  if (auto checked = CheckRmsNorm(norm1); !checked) return checked;
  if (auto checked = CheckBinary(mul1, GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckBinary(add1, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckRmsNormScaleMulBf16(norm2, scale2, mul2, bf16); !checked) return checked;
  if (!NormAddNormScaleBf16Pairs(norm1, mul1, add1, norm2, scale2, mul2, bf16))
    return Rejected("llmp.norm_add_norm_scale_bf16 requires packed 2-D F32 post-norm add");
  const ggml_tensor* x1 = norm1->src[0];
  const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
  const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
  const ggml_tensor* w2 = mul2->src[0] == scale2 ? mul2->src[1] : mul2->src[0];
  if (detail::Overlap(add1, x1) || detail::Overlap(add1, w1) || detail::Overlap(add1, res) ||
      detail::Overlap(add1, w2) || detail::Overlap(add1, bf16) || detail::Overlap(bf16, x1) ||
      detail::Overlap(bf16, w1) || detail::Overlap(bf16, res) || detail::Overlap(bf16, w2))
    return Rejected("llmp.norm_add_norm_scale_bf16 outputs overlap an operand");
  return {};
}

bool ParallelPostNormPairs(std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() != 8 && nodes.size() != 9 && nodes.size() != 12) return false;
  const ggml_tensor* dn_norm = nodes[0];
  const ggml_tensor* dn_mul = nodes[1];
  const ggml_tensor* rt_norm = nodes[2];
  const ggml_tensor* rt_mul = nodes[3];
  const ggml_tensor* rt_add = nodes[4];
  const ggml_tensor* p_norm = nodes[5];
  const ggml_tensor* p_mul = nodes[6];
  const ggml_tensor* p_add = nodes[7];
  if (dn_norm == nullptr || dn_mul == nullptr || rt_norm == nullptr || rt_mul == nullptr ||
      rt_add == nullptr || p_norm == nullptr || p_mul == nullptr || p_add == nullptr)
    return false;
  const bool rt_add_inputs = (rt_add->src[0] == dn_mul && rt_add->src[1] == rt_mul) ||
                             (rt_add->src[0] == rt_mul && rt_add->src[1] == dn_mul);
  if (dn_norm->op != GGML_OP_RMS_NORM || dn_mul->op != GGML_OP_MUL ||
      (dn_mul->src[0] != dn_norm && dn_mul->src[1] != dn_norm) || rt_norm->op != GGML_OP_RMS_NORM ||
      rt_mul->op != GGML_OP_MUL || (rt_mul->src[0] != rt_norm && rt_mul->src[1] != rt_norm) ||
      rt_add->op != GGML_OP_ADD || !rt_add_inputs || p_norm->op != GGML_OP_RMS_NORM ||
      p_norm->src[0] != rt_add || p_mul->op != GGML_OP_MUL ||
      (p_mul->src[0] != p_norm && p_mul->src[1] != p_norm) || p_add->op != GGML_OP_ADD ||
      (p_add->src[0] != p_mul && p_add->src[1] != p_mul))
    return false;
  const ggml_tensor* x_dn = dn_norm->src[0];
  const ggml_tensor* w_dn = dn_mul->src[0] == dn_norm ? dn_mul->src[1] : dn_mul->src[0];
  const ggml_tensor* x_rt = rt_norm->src[0];
  const ggml_tensor* w_rt = rt_mul->src[0] == rt_norm ? rt_mul->src[1] : rt_mul->src[0];
  const ggml_tensor* w_p = p_mul->src[0] == p_norm ? p_mul->src[1] : p_mul->src[0];
  const ggml_tensor* res = p_add->src[0] == p_mul ? p_add->src[1] : p_add->src[0];
  const auto mat_ok = [&](const ggml_tensor* t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_are_same_shape(t, p_add) &&
           t->nb[0] == sizeof(float) && t->nb[1] % 16 == 0;
  };
  const auto wt_ok = [&](const ggml_tensor* w) {
    return w != nullptr && w->type == GGML_TYPE_F32 && w->ne[0] == p_add->ne[0] &&
           ggml_nelements(w) == w->ne[0] && w->nb[0] == sizeof(float);
  };
  if (p_add->type != GGML_TYPE_F32 || !ggml_is_contiguous(p_add) || p_add->ne[2] != 1 ||
      p_add->ne[3] != 1 || p_add->ne[1] < 1 || p_add->ne[1] > INT32_MAX || p_add->ne[0] < 1 ||
      (p_add->ne[0] & 3) != 0 || p_add->ne[0] > 16384 || !mat_ok(x_dn) || !mat_ok(x_rt) ||
      !mat_ok(res) || !wt_ok(w_dn) || !wt_ok(w_rt) || !wt_ok(w_p))
    return false;
  if (nodes.size() >= 9) {
    const ggml_tensor* sc_mul = nodes[8];
    if (sc_mul == nullptr || sc_mul->op != GGML_OP_MUL ||
        (sc_mul->src[0] != p_add && sc_mul->src[1] != p_add) || sc_mul->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(sc_mul) || !ggml_are_same_shape(sc_mul, p_add))
      return false;
    const ggml_tensor* sc = sc_mul->src[0] == p_add ? sc_mul->src[1] : sc_mul->src[0];
    if (sc == nullptr || sc->type != GGML_TYPE_F32 || ggml_nelements(sc) != 1 ||
        !ggml_is_contiguous(sc))
      return false;
    if (nodes.size() == 12) {
      if (nodes[9] == nullptr || nodes[9]->src[0] != sc_mul ||
          !RmsNormMulBf16Pairs(nodes[9], nodes[10], nodes[11]))
        return false;
    }
  }
  return true;
}

std::expected<void, KernelFailure> CheckParallelPostNorm(
    std::span<const ggml_tensor* const> nodes) {
  if (!ParallelPostNormPairs(nodes))
    return Rejected("llmp.parallel_post_norm requires packed 2-D F32 parallel post-norm chain");
  if (auto checked = CheckRmsNorm(nodes[0]); !checked) return checked;
  if (auto checked = CheckBinary(nodes[1], GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckRmsNorm(nodes[2]); !checked) return checked;
  if (auto checked = CheckBinary(nodes[3], GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckBinary(nodes[4], GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckRmsNorm(nodes[5]); !checked) return checked;
  if (auto checked = CheckBinary(nodes[6], GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckBinary(nodes[7], GGML_OP_ADD); !checked) return checked;
  if (nodes.size() >= 9) {
    if (auto checked = CheckBinary(nodes[8], GGML_OP_MUL); !checked) return checked;
  }
  if (nodes.size() == 12) {
    if (auto checked = CheckRmsNormMulBf16(nodes[9], nodes[10], nodes[11]); !checked)
      return checked;
  }
  const ggml_tensor* out_h = nodes.size() >= 9 ? nodes[8] : nodes[7];
  const ggml_tensor* out_b = nodes.size() == 12 ? nodes[11] : nullptr;
  const ggml_tensor* x_dn = nodes[0]->src[0];
  const ggml_tensor* w_dn = nodes[1]->src[0] == nodes[0] ? nodes[1]->src[1] : nodes[1]->src[0];
  const ggml_tensor* x_rt = nodes[2]->src[0];
  const ggml_tensor* w_rt = nodes[3]->src[0] == nodes[2] ? nodes[3]->src[1] : nodes[3]->src[0];
  const ggml_tensor* w_p = nodes[6]->src[0] == nodes[5] ? nodes[6]->src[1] : nodes[6]->src[0];
  const ggml_tensor* res = nodes[7]->src[0] == nodes[6] ? nodes[7]->src[1] : nodes[7]->src[0];
  const ggml_tensor* sc = nullptr;
  if (nodes.size() >= 9) {
    sc = nodes[8]->src[0] == nodes[7] ? nodes[8]->src[1] : nodes[8]->src[0];
  }
  const ggml_tensor* w_nx = nullptr;
  if (nodes.size() == 12) {
    w_nx = nodes[10]->src[0] == nodes[9] ? nodes[10]->src[1] : nodes[10]->src[0];
  }
  const auto bad_dst = [&](const ggml_tensor* dst) {
    return detail::Overlap(dst, x_dn) || detail::Overlap(dst, w_dn) || detail::Overlap(dst, x_rt) ||
           detail::Overlap(dst, w_rt) || detail::Overlap(dst, w_p) || detail::Overlap(dst, res) ||
           (sc != nullptr && detail::Overlap(dst, sc)) ||
           (w_nx != nullptr && detail::Overlap(dst, w_nx));
  };
  if (bad_dst(out_h) || (out_b != nullptr && (bad_dst(out_b) || detail::Overlap(out_h, out_b))))
    return Rejected("llmp.parallel_post_norm outputs overlap an operand");
  const auto aligned16 = [](const ggml_tensor* t) {
    return (reinterpret_cast<std::uintptr_t>(t->data) & 15U) == 0;
  };
  if (!detail::AlignedEverywhere(x_dn, 16) || !detail::AlignedEverywhere(x_rt, 16) ||
      !detail::AlignedEverywhere(res, 16) || !aligned16(w_dn) || !aligned16(w_rt) ||
      !aligned16(w_p) || !aligned16(out_h) || (w_nx != nullptr && !aligned16(w_nx)) ||
      (out_b != nullptr && (reinterpret_cast<std::uintptr_t>(out_b->data) & 7U) != 0))
    return Rejected("llmp.parallel_post_norm requires 16-byte aligned operands");
  return {};
}

bool NormAddDualNormBf16Pairs(std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() != 10) return false;
  if (!NormAddNormBf16Pairs(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5]) ||
      !NormAddNormScaleBf16Pairs(nodes[0], nodes[1], nodes[2], nodes[6], nodes[7], nodes[8],
                                 nodes[9]))
    return false;
  const ggml_tensor* x1 = nodes[0]->src[0];
  const ggml_tensor* add1 = nodes[2];
  const ggml_tensor* res = add1->src[0] == nodes[1] ? add1->src[1] : add1->src[0];
  return (add1->ne[0] & 3) == 0 && add1->ne[0] <= 16384 && x1->nb[1] % 16 == 0 &&
         res->nb[1] % 16 == 0;
}

std::expected<void, KernelFailure> CheckNormAddDualNormBf16(
    std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() != 10) return Rejected("llmp.norm_add_dual_norm_bf16 requires 10 nodes");
  if (auto checked =
          CheckNormAddNormBf16(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5]);
      !checked)
    return checked;
  if (auto checked = CheckNormAddNormScaleBf16(nodes[0], nodes[1], nodes[2], nodes[6], nodes[7],
                                               nodes[8], nodes[9]);
      !checked)
    return checked;
  if (!NormAddDualNormBf16Pairs(nodes))
    return Rejected("llmp.norm_add_dual_norm_bf16 requires aligned vectorized 2-D F32 operands");
  const ggml_tensor* x1 = nodes[0]->src[0];
  const ggml_tensor* w1 = nodes[1]->src[0] == nodes[0] ? nodes[1]->src[1] : nodes[1]->src[0];
  const ggml_tensor* add1 = nodes[2];
  const ggml_tensor* res = add1->src[0] == nodes[1] ? add1->src[1] : add1->src[0];
  const ggml_tensor* wd = nodes[4]->src[0] == nodes[3] ? nodes[4]->src[1] : nodes[4]->src[0];
  const ggml_tensor* wr = nodes[8]->src[0] == nodes[7] ? nodes[8]->src[1] : nodes[8]->src[0];
  if (detail::Overlap(nodes[5], nodes[9]) || detail::Overlap(nodes[5], wr) ||
      detail::Overlap(nodes[9], wd))
    return Rejected("llmp.norm_add_dual_norm_bf16 outputs overlap");
  const auto aligned16 = [](const ggml_tensor* t) {
    return (reinterpret_cast<std::uintptr_t>(t->data) & 15U) == 0;
  };
  if (!detail::AlignedEverywhere(x1, 16) || !detail::AlignedEverywhere(res, 16) || !aligned16(w1) ||
      !aligned16(wd) || !aligned16(wr) || !aligned16(add1) ||
      (reinterpret_cast<std::uintptr_t>(nodes[5]->data) & 7U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(nodes[9]->data) & 7U) != 0)
    return Rejected("llmp.norm_add_dual_norm_bf16 requires 16-byte aligned operands");
  return {};
}

bool RmsNormMulMoeQuantizePairs(const ggml_tensor* norm, const ggml_tensor* mul,
                                const ggml_tensor* quantize) {
  if (norm == nullptr || mul == nullptr || quantize == nullptr || norm->op != GGML_OP_RMS_NORM ||
      mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm) ||
      LlmpOpOf(quantize) != LlmpOp::kMoeQuantize || quantize->src[0] != mul)
    return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const auto k = x != nullptr ? x->ne[0] : 0;
  return x != nullptr && w != nullptr && x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
         mul->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1 &&
         x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && (k % 16 == 0) && k > 0 && k <= 8192 &&
         w->ne[0] == k && ggml_nelements(w) == k && w->nb[0] == sizeof(float);
}

std::expected<void, KernelFailure> CheckRmsNormMulMoeQuantize(const ggml_tensor* norm,
                                                              const ggml_tensor* mul,
                                                              const ggml_tensor* quantize) {
  if (auto checked = CheckRmsNorm(norm); !checked) return checked;
  if (auto checked = CheckBinary(mul, GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckMoeQuantize(quantize); !checked) return checked;
  if (!RmsNormMulMoeQuantizePairs(norm, mul, quantize))
    return Rejected("llmp.rms_norm_mul_moe_quantize requires packed 2-D F32 norm into quantize");
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (!detail::AlignedEverywhere(x, 16) || (reinterpret_cast<std::uintptr_t>(w->data) & 15U) != 0)
    return Rejected("llmp.rms_norm_mul_moe_quantize requires 16-byte aligned operands");
  if (detail::Overlap(quantize, x) || detail::Overlap(quantize, w))
    return Rejected("llmp.rms_norm_mul_moe_quantize output overlaps an operand");
  return {};
}

bool RmsNormMulRopeScaledPairs(const ggml_tensor* norm, const ggml_tensor* mul,
                               const ggml_tensor* rope) {
  if (norm == nullptr || mul == nullptr || rope == nullptr || norm->op != GGML_OP_RMS_NORM ||
      mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm) ||
      rope->op != GGML_OP_ROPE || rope->src[0] != mul)
    return false;
  const int mode = rope->op_params[2];
  if (mode != 0 && mode != GGML_ROPE_TYPE_NEOX) return false;
  float ext_factor = 0.0f;
  std::memcpy(&ext_factor, rope->op_params + 7, sizeof(float));
  const bool llama3 = ext_factor < 0.0f && rope->op_params[4] > 0;
  const bool proportional = rope->op_params[11] != 0;
  const bool unrounded_yarn = rope->op_params[12] != 0;
  if (unrounded_yarn || (!llama3 && !proportional && ext_factor > 0.0f) ||
      rope->op_params[13] != 0 || rope->op_params[14] != 0)
    return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (x == nullptr || w == nullptr || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
      mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32)
    return false;
  const auto d = x->ne[0];
  const int n_dims = rope->op_params[1];
  const int n_offs = rope->op_params[15];
  if (n_dims <= 0 || (n_dims & 1) != 0 || n_offs < 0 || n_offs + n_dims > d) return false;
  return d > 0 && (d & 3) == 0 && d <= 4096 && x->view_offs % 16 == 0 &&
         x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && x->nb[2] % 16 == 0 &&
         x->nb[3] % 16 == 0 && w->ne[0] == d && ggml_nelements(w) == d &&
         w->nb[0] == sizeof(float) && x->ne[0] == rope->ne[0] && x->ne[1] == rope->ne[1] &&
         x->ne[2] == rope->ne[2] && x->ne[3] == rope->ne[3];
}

std::expected<void, KernelFailure> CheckRmsNormMulRopeScaled(const ggml_tensor* norm,
                                                             const ggml_tensor* mul,
                                                             const ggml_tensor* rope) {
  if (auto checked = CheckRmsNorm(norm); !checked) return checked;
  if (auto checked = CheckBinary(mul, GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckRopeExt(rope); !checked) return checked;
  if (!RmsNormMulRopeScaledPairs(norm, mul, rope))
    return Rejected("llmp.rms_norm_mul_rope_scaled requires F32 scaled rope over norm*weight");
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  if (!detail::AlignedEverywhere(x, 16) || (reinterpret_cast<std::uintptr_t>(w->data) & 15U) != 0)
    return Rejected("llmp.rms_norm_mul_rope_scaled requires 16-byte aligned operands");
  const bool exact_inplace = rope->data == x->data && rope->nb[1] == x->nb[1] &&
                             rope->nb[2] == x->nb[2] && rope->nb[3] == x->nb[3];
  if (detail::Overlap(rope, w) || (detail::Overlap(rope, x) && !exact_inplace))
    return Rejected("llmp.rms_norm_mul_rope_scaled output overlaps an operand");
  return {};
}

std::expected<void, KernelFailure> CheckRopeScaledF16(const ggml_tensor* rope) {
  if (auto checked = CheckRopeExt(rope); !checked) return checked;
  const int mode = rope->op_params[2];
  if (mode != 0 && mode != GGML_ROPE_TYPE_NEOX)
    return Rejected("llmp.rope_scaled.f16 requires NORMAL or NEOX rotation");
  const ggml_tensor* x = rope->src[0];
  if (rope->type != GGML_TYPE_F32 || rope->nb[0] != sizeof(float) || (rope->nb[1] & 3U) != 0U ||
      (rope->nb[2] & 3U) != 0U || (rope->nb[3] & 3U) != 0U || detail::Overlap(rope, x)) {
    return Rejected("llmp.rope_scaled.f16 requires disjoint F32 output descriptor");
  }
  return {};
}

std::expected<void, KernelFailure> CheckRmsNormMulRopeScaledF16(const ggml_tensor* norm,
                                                                const ggml_tensor* mul,
                                                                const ggml_tensor* rope) {
  if (auto checked = CheckRmsNormMulRopeScaled(norm, mul, rope); !checked) return checked;
  const ggml_tensor* x = norm->src[0];
  if (rope->type != GGML_TYPE_F32 || rope->nb[0] != sizeof(float) || (rope->nb[1] & 3U) != 0U ||
      (rope->nb[2] & 3U) != 0U || (rope->nb[3] & 3U) != 0U || detail::Overlap(rope, x)) {
    return Rejected("llmp.rms_norm_mul_rope_scaled.f16 requires disjoint F32 output descriptor");
  }
  return {};
}

bool LayerNormAffinePairs(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* add) {
  if (norm == nullptr || mul == nullptr || add == nullptr || norm->op != GGML_OP_NORM ||
      mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD ||
      (mul->src[0] == norm) == (mul->src[1] == norm) ||
      (add->src[0] == mul) == (add->src[1] == mul))
    return false;
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const ggml_tensor* b = add->src[0] == mul ? add->src[1] : add->src[0];
  if (x == nullptr || w == nullptr || b == nullptr || x->type != GGML_TYPE_F32 ||
      w->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32)
    return false;
  const auto d = x->ne[0];
  return d > 0 && (d & 3) == 0 && d <= 16384 && x->ne[2] == 1 && x->ne[3] == 1 &&
         ggml_are_same_shape(norm, x) && ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
         w->ne[0] == d && ggml_nelements(w) == d && ggml_is_contiguous(w) && b->ne[0] == d &&
         ggml_nelements(b) == d && ggml_is_contiguous(b) && add->ne[0] == d &&
         add->ne[1] == x->ne[1] && add->ne[2] == 1 && add->ne[3] == 1;
}

std::expected<void, KernelFailure> CheckLayerNormAffine(const ggml_tensor* norm,
                                                        const ggml_tensor* mul,
                                                        const ggml_tensor* add) {
  if (norm == nullptr || norm->op != GGML_OP_NORM || !detail::Bound(norm) ||
      !detail::Bound(norm->src[0]) || !detail::AllSane({norm, norm->src[0]}))
    return Rejected("llmp.layer_norm_affine requires a bound norm node");
  float eps = 0.0f;
  std::memcpy(&eps, norm->op_params, sizeof(float));
  if (!std::isfinite(eps) || eps < 0.0f)
    return Rejected("llmp.layer_norm_affine requires finite non-negative eps");
  if (auto checked = CheckBinary(mul, GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (!LayerNormAffinePairs(norm, mul, add))
    return Rejected("llmp.layer_norm_affine requires packed 2D F32 norm*w+b with d%4==0");
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const ggml_tensor* b = add->src[0] == mul ? add->src[1] : add->src[0];
  if (!detail::AllCurrent({x, norm, mul, add, w, b}))
    return Rejected("llmp.layer_norm_affine uses a stale view");
  if (!detail::AlignedEverywhere(x, 16) || !detail::AlignedEverywhere(add, 16) ||
      (reinterpret_cast<std::uintptr_t>(w->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(b->data) & 15U) != 0)
    return Rejected("llmp.layer_norm_affine requires 16-byte aligned operands");
  const bool exact_inplace = add->data == x->data;
  if (detail::Overlap(add, w) || detail::Overlap(add, b) ||
      (detail::Overlap(add, x) && !exact_inplace))
    return Rejected("llmp.layer_norm_affine output overlaps an operand");
  return {};
}

bool AddBiasGeluErfPairs(const ggml_tensor* add, const ggml_tensor* gelu) {
  if (add == nullptr || gelu == nullptr || add->op != GGML_OP_ADD || gelu->op != GGML_OP_UNARY ||
      ggml_get_unary_op(gelu) != GGML_UNARY_OP_GELU_ERF)
    return false;
  const ggml_tensor* g_in = gelu->src[0];
  while (g_in != nullptr && g_in->op == GGML_OP_RESHAPE && g_in->view_src != nullptr)
    g_in = g_in->view_src;
  if (g_in != add) return false;
  const ggml_tensor* x = add->src[0];
  const ggml_tensor* b = add->src[1];
  if (x == nullptr || b == nullptr || x->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
      gelu->type != GGML_TYPE_F32)
    return false;
  const auto d = x->ne[0];
  return d > 0 && (d & 3) == 0 && x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
         ggml_is_contiguous(gelu) && b->ne[0] == d && ggml_nelements(b) == d &&
         ggml_is_contiguous(b) && ggml_nelements(gelu) == ggml_nelements(x);
}

std::expected<void, KernelFailure> CheckAddBiasGeluErf(const ggml_tensor* add,
                                                       const ggml_tensor* gelu) {
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckUnary(gelu); !checked) return checked;
  if (!AddBiasGeluErfPairs(add, gelu))
    return Rejected("llmp.add_bias_gelu_erf requires packed 2D F32 x + 1D bias -> gelu_erf");
  const ggml_tensor* x = add->src[0];
  const ggml_tensor* b = add->src[1];
  if (!detail::AlignedEverywhere(x, 16) || !detail::AlignedEverywhere(gelu, 16) ||
      (reinterpret_cast<std::uintptr_t>(b->data) & 15U) != 0)
    return Rejected("llmp.add_bias_gelu_erf requires 16-byte aligned operands");
  const bool exact_inplace = gelu->data == x->data;
  if (detail::Overlap(gelu, b) || (detail::Overlap(gelu, x) && !exact_inplace))
    return Rejected("llmp.add_bias_gelu_erf output overlaps an operand");
  return {};
}

bool MulMatCublasBiasPairs(const ggml_tensor* mm, const ggml_tensor* add) {
  if (mm == nullptr || add == nullptr || add->op != GGML_OP_ADD ||
      (add->src[0] != mm && add->src[1] != mm))
    return false;
  const bool is_gemm_bf16 = LlmpOpOf(mm) == LlmpOp::kGemmBf16;
  if (!is_gemm_bf16 && (mm->op != GGML_OP_MUL_MAT || mm->op_params[0] == GGML_PREC_F32))
    return false;
  const ggml_tensor* w = mm->src[0];
  const ggml_tensor* x = mm->src[1];
  const ggml_tensor* b = add->src[0] == mm ? add->src[1] : add->src[0];
  if (w == nullptr || x == nullptr || b == nullptr || mm->type != GGML_TYPE_F32 ||
      b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32)
    return false;
  if (is_gemm_bf16) {
    if (w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_BF16) return false;
  } else {
    if ((w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) || x->type != GGML_TYPE_F32)
      return false;
  }
  if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || add->ne[2] != 1 ||
      add->ne[3] != 1)
    return false;
  const auto m = w->ne[1];
  const auto n = x->ne[1];
  const auto k = w->ne[0];
  return m > 0 && (m & 3) == 0 && n >= 16 && k > 0 && x->ne[0] == k && mm->ne[0] == m &&
         mm->ne[1] == n && add->ne[0] == m && add->ne[1] == n && b->ne[0] == m &&
         ggml_nelements(b) == m && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
         ggml_is_contiguous(b) && ggml_is_contiguous(add) && detail::AlignedEverywhere(w, 16) &&
         detail::AlignedEverywhere(x, 16) && detail::AlignedEverywhere(add, 16) &&
         detail::Aligned(b, 16);
}

std::expected<void, KernelFailure> CheckMulMatCublasBias(const ggml_tensor* mm,
                                                         const ggml_tensor* add,
                                                         const ggml_tensor* cont) {
  if (mm != nullptr && LlmpOpOf(mm) == LlmpOp::kGemmBf16) {
    if (auto checked = CheckGemmBf16(mm); !checked) return checked;
  } else {
    if (auto checked = CheckMulMatCublasOperands(mm); !checked) return checked;
  }
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (!MulMatCublasBiasPairs(mm, add))
    return Rejected(
        "llmp.mul_mat_cublas_bias requires packed 2D F16/BF16 W * F32/BF16 X + 1D F32 bias");
  const ggml_tensor* w = mm->src[0];
  const ggml_tensor* x = mm->src[1];
  const ggml_tensor* b = add->src[0] == mm ? add->src[1] : add->src[0];
  if (!detail::AlignedEverywhere(w, 16) || !detail::AlignedEverywhere(x, 16) ||
      !detail::AlignedEverywhere(add, 16) || (reinterpret_cast<std::uintptr_t>(b->data) & 15U) != 0)
    return Rejected("llmp.mul_mat_cublas_bias requires 16-byte aligned operands");
  if (detail::Overlap(add, w) || detail::Overlap(add, x) || detail::Overlap(add, b))
    return Rejected("llmp.mul_mat_cublas_bias output overlaps an operand");
  if (cont != nullptr) {
    if (w->type != GGML_TYPE_F16 || x->type != GGML_TYPE_F32)
      return Rejected("llmp.mul_mat_cublas_bias fused cont requires F16 W and F32 X");
    if (cont->op != GGML_OP_CONT || !detail::Bound(cont) || cont->src[0] == nullptr ||
        !detail::Bound(cont->src[0]) || detail::AnyEmpty({cont, cont->src[0]}) ||
        !detail::AllSane({cont, cont->src[0]}) || !detail::AllCurrent({cont, cont->src[0]}))
      return Rejected("llmp.mul_mat_cublas_bias fused cont requires bound non-empty cont node");
    const ggml_tensor* src = cont->src[0];
    const auto root_of = [](const ggml_tensor* p) {
      while (p != nullptr && p->view_src != nullptr) p = p->view_src;
      return p;
    };
    if (src->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 || src->ne[3] <= 0 ||
        src->ne[3] != cont->ne[3] || src->ne[0] <= 0 || (src->ne[0] & 3) != 0 ||
        src->nb[0] != sizeof(float) || (src->nb[1] % 16) != 0 || (src->nb[2] % 16) != 0 ||
        (src->nb[3] % 16) != 0 || src->ne[0] != cont->ne[0] || src->ne[1] != cont->ne[1] ||
        src->ne[2] != cont->ne[2] || !ggml_is_contiguous(cont) || !detail::Fits32(src) ||
        (reinterpret_cast<std::uintptr_t>(src->data) & 15U) != 0 || root_of(cont) != root_of(x) ||
        ggml_nelements(cont) != ggml_nelements(x))
      return Rejected("llmp.mul_mat_cublas_bias fused cont must be 4D dim0-contiguous F32 -> X");
    if (detail::Overlap(add, src))
      return Rejected("llmp.mul_mat_cublas_bias output overlaps fused cont source");
  }
  return {};
}

bool AddVec4Pairs(const ggml_tensor* add) {
  if (add == nullptr || add->op != GGML_OP_ADD || add->src[0] == nullptr ||
      add->src[1] == nullptr || add->type != GGML_TYPE_F32 || add->src[0]->type != GGML_TYPE_F32 ||
      add->src[1]->type != GGML_TYPE_F32)
    return false;
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  if (a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1] || a->ne[2] != b->ne[2] ||
      a->ne[3] != b->ne[3] || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
      !ggml_is_contiguous(add))
    return false;
  const auto n = ggml_nelements(add);
  return n >= 1024 && (n & 3) == 0;
}

std::expected<void, KernelFailure> CheckAddVec4(const ggml_tensor* add) {
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (!AddVec4Pairs(add))
    return Rejected("llmp.add_vec4 requires contiguous same-shape F32 tensors with n%4==0");
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  if ((reinterpret_cast<std::uintptr_t>(a->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(b->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(add->data) & 15U) != 0)
    return Rejected("llmp.add_vec4 requires 16-byte aligned operands");
  return {};
}

bool BiasGeluMulMatBiasPairs(const ggml_tensor* add1, const ggml_tensor* gelu,
                             const ggml_tensor* mm, const ggml_tensor* add2) {
  if (!AddBiasGeluErfPairs(add1, gelu) || !MulMatCublasBiasPairs(mm, add2)) return false;
  const ggml_tensor* mm_x = mm->src[1];
  while (mm_x != nullptr && mm_x->op == GGML_OP_RESHAPE && mm_x->view_src != nullptr)
    mm_x = mm_x->view_src;
  if (mm_x != nullptr && LlmpOpOf(mm_x) == LlmpOp::kBf16 && mm_x->src[0] != nullptr) {
    mm_x = mm_x->src[0];
    while (mm_x != nullptr && mm_x->op == GGML_OP_RESHAPE && mm_x->view_src != nullptr)
      mm_x = mm_x->view_src;
  }
  return mm_x == gelu && add1->src[0]->ne[0] == mm->src[0]->ne[0] &&
         add1->src[0]->ne[1] == mm->src[1]->ne[1];
}

std::expected<void, KernelFailure> CheckBiasGeluMulMatBias(const ggml_tensor* add1,
                                                           const ggml_tensor* gelu,
                                                           const ggml_tensor* mm,
                                                           const ggml_tensor* add2) {
  if (auto checked = CheckAddBiasGeluErf(add1, gelu); !checked) return checked;
  if (auto checked = CheckMulMatCublasBias(mm, add2); !checked) return checked;
  if (!BiasGeluMulMatBiasPairs(add1, gelu, mm, add2))
    return Rejected(
        "llmp.bias_gelu_mul_mat_bias operands do not form bias+gelu_erf -> F16 GEMM+bias");
  const ggml_tensor* x = add1->src[0];
  const ggml_tensor* b1 = add1->src[1];
  const ggml_tensor* b2 = add2->src[0] == mm ? add2->src[1] : add2->src[0];
  if (detail::Overlap(add2, x) || detail::Overlap(add2, b1) || detail::Overlap(b2, x) ||
      detail::Overlap(b2, b1))
    return Rejected("llmp.bias_gelu_mul_mat_bias output or second bias overlaps first operands");
  return {};
}

bool Copy3dF16Pairs(const ggml_tensor* cont, const ggml_tensor* cpy) {
  if (cont == nullptr || cpy == nullptr || cont->op != GGML_OP_CONT || cpy->op != GGML_OP_CPY)
    return false;
  const ggml_tensor* x = cont->src[0];
  const ggml_tensor* c_in = cpy->src[0];
  while (c_in != nullptr && c_in->op == GGML_OP_RESHAPE && c_in->view_src != nullptr)
    c_in = c_in->view_src;
  if (c_in != cont || x == nullptr || x->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 ||
      cpy->type != GGML_TYPE_F16)
    return false;
  if (x->ne[3] <= 0 || x->ne[3] != cont->ne[3]) return false;
  const auto ne0 = x->ne[0];
  return ne0 > 0 && (ne0 & 3) == 0 && x->nb[0] == sizeof(float) && (x->nb[1] % 16) == 0 &&
         (x->nb[2] % 16) == 0 && (x->nb[3] % 16) == 0 && x->ne[0] == cont->ne[0] &&
         x->ne[1] == cont->ne[1] && x->ne[2] == cont->ne[2] && ggml_is_contiguous(cont) &&
         ggml_is_contiguous(cpy) && ggml_nelements(cpy) == ggml_nelements(cont);
}

std::expected<void, KernelFailure> CheckCopy3dF16(const ggml_tensor* cont, const ggml_tensor* cpy) {
  if (cont == nullptr || cpy == nullptr || !detail::Bound(cont) || !detail::Bound(cont->src[0]) ||
      !detail::Bound(cpy) || detail::AnyEmpty({cont->src[0], cont, cpy}) ||
      !detail::AllSane({cont, cont->src[0], cpy}))
    return Rejected("llmp.copy3d_f16 requires bound non-empty cont and cpy nodes");
  if (!Copy3dF16Pairs(cont, cpy))
    return Rejected("llmp.copy3d_f16 requires 3D dim0-contiguous F32 cont -> packed F16 cpy");
  const ggml_tensor* x = cont->src[0];
  if (!detail::Fits32(x)) return Rejected("llmp.copy3d_f16 exceeds 32-bit kernel extent bounds");
  if ((reinterpret_cast<std::uintptr_t>(x->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(cpy->data) & 7U) != 0)
    return Rejected("llmp.copy3d_f16 requires 16-byte aligned source and 8-byte aligned dst");
  if (!detail::AllCurrent({x, cont, cpy}) || detail::Overlap(cpy, x))
    return Rejected("llmp.copy3d_f16 output overlaps source or uses stale view");
  return {};
}

bool MulMatTransposedWPairs(const ggml_tensor* cont, const ggml_tensor* mul) {
  if (cont == nullptr || mul == nullptr || cont->op != GGML_OP_CONT || mul->op != GGML_OP_MUL_MAT ||
      mul->src[0] != cont || cont->src[0] == nullptr || mul->src[1] == nullptr) {
    return false;
  }
  if (Tf32Product(mul)) return false;
  std::int32_t hint = 0;
  std::memcpy(&hint, &mul->op_params[1], sizeof(hint));
  if (hint != GGML_HINT_NONE) return false;
  const ggml_tensor* w = cont->src[0];
  const ggml_tensor* x = mul->src[1];
  // Never read the elided cont buffer through mul->src[1] (e.g. MatMul(cont, cont)).
  if (detail::Root(x) == cont) return false;
  if (w->type != cont->type ||
      (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F32)) {
    return false;
  }
  if (mul->op_params[0] != GGML_PREC_UNDEFINED &&
      (w->type != GGML_TYPE_F32 || mul->op_params[0] != GGML_PREC_F32)) {
    return false;
  }
  const bool x_ok =
      x->type == GGML_TYPE_F32 || (x->type == GGML_TYPE_F16 && w->type == GGML_TYPE_F16);
  if (!x_ok || mul->type != GGML_TYPE_F32 || !Packed(cont) || !Packed(mul)) return false;
  if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] != 1) return false;
  if (w->ne[0] != cont->ne[0] || w->ne[1] != cont->ne[1] || w->ne[2] != cont->ne[2] ||
      w->ne[3] != cont->ne[3]) {
    return false;
  }
  if (x->ne[0] != w->ne[0] || x->ne[1] <= 0 || x->ne[2] <= 0 || x->ne[3] != 1) return false;
  if (w->ne[2] != x->ne[2] && w->ne[2] != 1) return false;
  if (mul->ne[0] != w->ne[1] || mul->ne[1] != x->ne[1] || mul->ne[2] != x->ne[2] ||
      mul->ne[3] != 1) {
    return false;
  }
  const std::size_t elem = ggml_type_size(w->type);
  if (elem == 0 || w->nb[1] != elem || w->nb[0] < static_cast<std::size_t>(w->ne[1]) * elem ||
      (w->nb[0] % elem) != 0 || (w->nb[2] % elem) != 0 || (w->nb[3] % elem) != 0) {
    return false;
  }
  const std::size_t x_elem = ggml_type_size(x->type);
  if (x_elem == 0 || x->nb[0] != x_elem || (x->nb[1] % x_elem) != 0 || (x->nb[2] % x_elem) != 0 ||
      (x->nb[3] % x_elem) != 0) {
    return false;
  }
  const bool direct_x = (w->type == GGML_TYPE_F32) || (x->type == GGML_TYPE_F16);
  if (direct_x && x->ne[1] > 1 && x->nb[1] < static_cast<std::size_t>(x->ne[0]) * x_elem) {
    return false;
  }
  constexpr std::int64_t kMaxInt32 = std::numeric_limits<std::int32_t>::max();
  if (w->ne[0] > kMaxInt32 || w->ne[1] > kMaxInt32 || x->ne[1] > kMaxInt32 ||
      x->ne[2] > kMaxInt32 || static_cast<std::int64_t>(w->nb[0] / elem) > kMaxInt32 ||
      (direct_x && x->ne[1] > 1 && static_cast<std::int64_t>(x->nb[1] / x_elem) > kMaxInt32)) {
    return false;
  }
  const auto w_elems = Product({w->ne[0], w->ne[1], w->ne[2]});
  const auto x_elems = Product({x->ne[0], x->ne[1], x->ne[2]});
  const auto mul_elems = Product({mul->ne[0], mul->ne[1], mul->ne[2]});
  constexpr std::uint64_t kObjectMax =
      static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
  if (!w_elems || !x_elems || !mul_elems || *w_elems > kObjectMax / sizeof(float) ||
      *x_elems > kObjectMax / sizeof(float) || *mul_elems > kObjectMax / sizeof(float)) {
    return false;
  }
  if (!direct_x && ggml_is_contiguous(x)) {
    const std::uint64_t threads = (*x_elems % 4 == 0) ? (*x_elems / 4) : *x_elems;
    if ((threads + 255) / 256 > kInt32Max) return false;
  }
  return true;
}

std::expected<void, KernelFailure> CheckMulMatTransposedW(const ggml_tensor* cont,
                                                          const ggml_tensor* mul) {
  if (cont == nullptr || mul == nullptr || !detail::Bound(cont->src[0]) ||
      !detail::Bound(mul->src[1]) || !detail::Bound(mul) ||
      detail::AnyEmpty({cont->src[0], mul->src[1], mul}) ||
      !detail::AllSane({cont->src[0], mul->src[1], mul})) {
    return Rejected("llmp.mul_mat_transposed_w requires bound non-empty weight, input and output");
  }
  if (!MulMatTransposedWPairs(cont, mul)) {
    return Rejected("llmp.mul_mat_transposed_w requires transposed-01 dense weight Cont + MatMul");
  }
  const ggml_tensor* w = cont->src[0];
  const ggml_tensor* x = mul->src[1];
  const std::size_t elem = ggml_type_size(w->type);
  const std::size_t x_elem = ggml_type_size(x->type);
  if (!detail::Aligned(w, elem) || !detail::Aligned(x, x_elem) ||
      !detail::Aligned(mul, sizeof(float))) {
    return Rejected("llmp.mul_mat_transposed_w operands are misaligned");
  }
  if (!detail::AllCurrent({w, x, mul}) || detail::Overlap(mul, w) || detail::Overlap(mul, x)) {
    return Rejected("llmp.mul_mat_transposed_w output overlaps operand or uses stale view");
  }
  return {};
}

bool TransposeAddTransposePairs(const ggml_tensor* t1, const ggml_tensor* add,
                                const ggml_tensor* t2) {
  if (t1 == nullptr || add == nullptr || t2 == nullptr || t1->op != GGML_OP_CONT ||
      add->op != GGML_OP_ADD || t2->op != GGML_OP_CONT)
    return false;
  const auto unwrap = [](const ggml_tensor* p) {
    while (p != nullptr && p->op == GGML_OP_RESHAPE && p->view_src != nullptr) p = p->view_src;
    return p;
  };
  const bool src0_is_t1 = unwrap(add->src[0]) == t1;
  const bool src1_is_t1 = unwrap(add->src[1]) == t1;
  if (src0_is_t1 == src1_is_t1) return false;
  const ggml_tensor* x = t1->src[0];
  const ggml_tensor* res = src0_is_t1 ? add->src[1] : add->src[0];
  const ggml_tensor* y = t2->src[0];
  if (x == nullptr || res == nullptr || y == nullptr || x->type != GGML_TYPE_F32 ||
      t1->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
      y->type != GGML_TYPE_F32 || t2->type != GGML_TYPE_F32)
    return false;
  const auto batch = x->ne[3];
  if (batch <= 0 || batch > 65535 || t1->ne[3] != batch || add->ne[3] != batch || y->ne[2] != 1 ||
      y->ne[3] != batch || t2->ne[2] != 1 || t2->ne[3] != batch)
    return false;
  const auto c = x->ne[0];
  std::int64_t r = 0;
  if (x->ne[2] == 1) {
    r = x->ne[1];
    if (x->nb[1] != sizeof(float)) return false;
  } else if (x->ne[1] == 1) {
    r = x->ne[2];
    if (x->nb[2] != sizeof(float)) return false;
  } else if (x->ne[1] > 1 && x->ne[2] > 1 && x->nb[1] == sizeof(float) &&
             x->nb[2] == static_cast<std::size_t>(x->ne[1]) * sizeof(float)) {
    r = x->ne[1] * x->ne[2];
  } else {
    return false;
  }
  const auto plane = c * r;
  const auto total = plane * batch;
  if (c <= 0 || r <= 0 || c > 65535LL * 32LL || std::cmp_greater(r, kInt32Max) ||
      x->nb[0] != static_cast<std::size_t>(r) * sizeof(float) ||
      (batch > 1 && x->nb[3] != static_cast<std::size_t>(plane) * sizeof(float)))
    return false;
  if (!ggml_is_contiguous(t1) || !ggml_is_contiguous(res) || !ggml_is_contiguous(add) ||
      ggml_nelements(t1) != total || ggml_nelements(res) != total || ggml_nelements(add) != total ||
      !ggml_are_same_shape(res, add))
    return false;
  const ggml_tensor* y_base = unwrap(y->view_src);
  if (y_base != add || y->view_offs != 0 || y->ne[0] != r || y->ne[1] != c ||
      y->nb[1] != sizeof(float) || y->nb[0] != static_cast<std::size_t>(c) * sizeof(float) ||
      (batch > 1 && y->nb[3] != static_cast<std::size_t>(plane) * sizeof(float)))
    return false;
  return t2->ne[0] == r && t2->ne[1] == c && t2->ne[3] == batch && ggml_is_contiguous(t2);
}

std::expected<void, KernelFailure> CheckTransposeAddTranspose(const ggml_tensor* t1,
                                                              const ggml_tensor* add,
                                                              const ggml_tensor* t2) {
  if (t1 == nullptr || add == nullptr || t2 == nullptr || !detail::Bound(t1) ||
      !detail::Bound(t1->src[0]) || !detail::Bound(add) || !detail::Bound(t2) ||
      !detail::Bound(t2->src[0]) || !detail::AllSane({t1, t1->src[0], add, t2, t2->src[0]}))
    return Rejected("llmp.transpose_add_transpose requires bound cont/add/cont nodes");
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (!TransposeAddTransposePairs(t1, add, t2))
    return Rejected("llmp.transpose_add_transpose requires 2D F32 transpose -> add -> transpose");
  const auto unwrap = [](const ggml_tensor* p) {
    while (p != nullptr && p->op == GGML_OP_RESHAPE && p->view_src != nullptr) p = p->view_src;
    return p;
  };
  const ggml_tensor* x = t1->src[0];
  const ggml_tensor* res = unwrap(add->src[0]) == t1 ? add->src[1] : add->src[0];
  if (!detail::AllCurrent({x, t1, res, add, t2->src[0], t2}))
    return Rejected("llmp.transpose_add_transpose uses a stale view");
  if (detail::Overlap(add, x) || (detail::Overlap(add, res) && add->data != res->data) ||
      detail::Overlap(t2, x) || detail::Overlap(t2, res) || detail::Overlap(t2, add))
    return Rejected("llmp.transpose_add_transpose outputs overlap operands");
  return {};
}

bool MlpGeluF16Pairs(const ggml_tensor* fc1, const ggml_tensor* add1, const ggml_tensor* gelu,
                     const ggml_tensor* fc2, const ggml_tensor* add2) {
  if (!MulMatCublasBiasPairs(fc1, add1) || !MulMatCublasBiasPairs(fc2, add2)) return false;
  if (fc1->src[0]->type != fc2->src[0]->type) return false;
  const bool bf16_weights = fc1->src[0]->type == GGML_TYPE_BF16;
  if (gelu == nullptr || gelu->op != GGML_OP_UNARY ||
      (ggml_get_unary_op(gelu) != GGML_UNARY_OP_GELU &&
       !(bf16_weights && ggml_get_unary_op(gelu) == GGML_UNARY_OP_GELU_ERF)))
    return false;
  const ggml_tensor* g_in = gelu->src[0];
  while (g_in != nullptr && g_in->op == GGML_OP_RESHAPE && g_in->view_src != nullptr)
    g_in = g_in->view_src;
  const ggml_tensor* mm_x = fc2->src[1];
  while (mm_x != nullptr && mm_x->op == GGML_OP_RESHAPE && mm_x->view_src != nullptr)
    mm_x = mm_x->view_src;
  if (mm_x != nullptr && LlmpOpOf(mm_x) == LlmpOp::kBf16 && mm_x->src[0] != nullptr) {
    mm_x = mm_x->src[0];
    while (mm_x != nullptr && mm_x->op == GGML_OP_RESHAPE && mm_x->view_src != nullptr)
      mm_x = mm_x->view_src;
  }
  return add1->src[0] == fc1 && g_in == add1 && mm_x == gelu && ggml_is_contiguous(gelu) &&
         ggml_nelements(gelu) == ggml_nelements(fc1) && fc1->ne[0] == fc2->src[0]->ne[0] &&
         fc1->ne[1] == fc2->src[1]->ne[1];
}

std::expected<void, KernelFailure> CheckMlpGeluF16(
    const ggml_tensor* fc1, const ggml_tensor* add1, const ggml_tensor* gelu,
    const ggml_tensor* fc2, const ggml_tensor* add2, const ggml_tensor* ln_res,
    const ggml_tensor* ln_norm, const ggml_tensor* ln_mul, const ggml_tensor* ln_add) {
  if (auto checked = CheckMulMatCublasBias(fc1, add1); !checked) return checked;
  if (auto checked = CheckUnary(gelu); !checked) return checked;
  if (auto checked = CheckMulMatCublasBias(fc2, add2); !checked) return checked;
  if (!MlpGeluF16Pairs(fc1, add1, gelu, fc2, add2))
    return Rejected("llmp.mlp_gelu_f16 operands do not form F16 fc1+bias+gelu_tanh -> fc2+bias");
  const ggml_tensor* x = fc1->src[1];
  const ggml_tensor* w1 = fc1->src[0];
  const ggml_tensor* b1 = add1->src[1];
  const ggml_tensor* w2 = fc2->src[0];
  const ggml_tensor* b2 = add2->src[0] == fc2 ? add2->src[1] : add2->src[0];
  if (detail::Overlap(add2, x) || detail::Overlap(add2, w1) || detail::Overlap(add2, b1) ||
      detail::Overlap(fc1, b1) || detail::Overlap(fc1, w2) || detail::Overlap(fc1, b2) ||
      detail::Overlap(fc1, add2) || detail::Overlap(b2, x) || detail::Overlap(b2, w1) ||
      detail::Overlap(b2, b1))
    return Rejected("llmp.mlp_gelu_f16 operands or scratch buffers overlap");
  const bool any_ln =
      ln_res != nullptr || ln_norm != nullptr || ln_mul != nullptr || ln_add != nullptr;
  if (any_ln) {
    if (w1->type != GGML_TYPE_F16 || x->type != GGML_TYPE_F32)
      return Rejected("llmp.mlp_gelu_f16 fused add_layer_norm requires F16 W and F32 X");
    if (ln_res == nullptr || ln_norm == nullptr || ln_mul == nullptr || ln_add == nullptr)
      return Rejected("llmp.mlp_gelu_f16 fused add_layer_norm requires all four norm nodes");
    if (auto checked = CheckAddLayerNormAffine(ln_res, ln_norm, ln_mul, ln_add); !checked)
      return checked;
    const auto root_of = [](const ggml_tensor* p) {
      while (p != nullptr && p->view_src != nullptr) p = p->view_src;
      return p;
    };
    if (root_of(ln_add) != root_of(x) || ggml_nelements(ln_add) != ggml_nelements(x))
      return Rejected("llmp.mlp_gelu_f16 fused add_layer_norm output does not feed fc1");
    if (detail::Overlap(ln_res, w1) || detail::Overlap(ln_res, b1) || detail::Overlap(ln_res, w2) ||
        detail::Overlap(ln_res, b2) || detail::Overlap(ln_res, fc1) ||
        detail::Overlap(ln_res, add2))
      return Rejected("llmp.mlp_gelu_f16 fused residual output overlaps MLP operands/outputs");
  }
  return {};
}

bool MulMatF16VecBiasPairs(const ggml_tensor* mm, const ggml_tensor* add) {
  if (mm == nullptr || add == nullptr || mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD)
    return false;
  const auto unwrap = [](const ggml_tensor* p) {
    while (p != nullptr && p->op == GGML_OP_RESHAPE && p->view_src != nullptr) p = p->view_src;
    return p;
  };
  const bool src0_is_mm = unwrap(add->src[0]) == mm;
  const bool src1_is_mm = unwrap(add->src[1]) == mm;
  if (src0_is_mm == src1_is_mm) return false;
  const ggml_tensor* w = mm->src[0];
  const ggml_tensor* x = mm->src[1];
  const ggml_tensor* b = src0_is_mm ? add->src[1] : add->src[0];
  if (w == nullptr || x == nullptr || b == nullptr || w->type != GGML_TYPE_F16 ||
      x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
      add->type != GGML_TYPE_F32)
    return false;
  if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) return false;
  const auto m = w->ne[1];
  const auto n = x->ne[1];
  const auto k = w->ne[0];
  return m > 0 && n >= 1 && n <= 8 && k > 0 && (k % 8) == 0 && x->ne[0] == k && mm->ne[0] == m &&
         mm->ne[1] == n && add->ne[0] == m && ggml_nelements(add) == m * n && b->ne[0] == m &&
         ggml_nelements(b) == m && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
         ggml_is_contiguous(b) && ggml_is_contiguous(add);
}

std::expected<void, KernelFailure> CheckMulMatF16VecBias(const ggml_tensor* mm,
                                                         const ggml_tensor* add) {
  if (auto checked = CheckMulMatVecFRows(mm); !checked) return checked;
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (!MulMatF16VecBiasPairs(mm, add))
    return Rejected("llmp.mul_mat_f16_vec_bias requires packed 2D F16 W * F32 X (1..8) + 1D bias");
  const auto unwrap = [](const ggml_tensor* p) {
    while (p != nullptr && p->op == GGML_OP_RESHAPE && p->view_src != nullptr) p = p->view_src;
    return p;
  };
  const ggml_tensor* w = mm->src[0];
  const ggml_tensor* x = mm->src[1];
  const ggml_tensor* b = unwrap(add->src[0]) == mm ? add->src[1] : add->src[0];
  if ((reinterpret_cast<std::uintptr_t>(w->data) % 16) != 0 ||
      (reinterpret_cast<std::uintptr_t>(x->data) % 16) != 0)
    return Rejected("llmp.mul_mat_f16_vec_bias requires 16-byte aligned weights and input");
  if (detail::Overlap(add, w) || detail::Overlap(add, x) || detail::Overlap(add, b))
    return Rejected("llmp.mul_mat_f16_vec_bias output overlaps an operand");
  return {};
}

bool AddLayerNormAffinePairs(const ggml_tensor* res_add, const ggml_tensor* norm,
                             const ggml_tensor* mul, const ggml_tensor* add) {
  return AddLayerNormAffinePairs(res_add, norm, mul, add, nullptr, nullptr);
}

bool AddLayerNormAffinePairs(const ggml_tensor* res_add, const ggml_tensor* norm,
                             const ggml_tensor* mul, const ggml_tensor* add,
                             const ggml_tensor* scale_mul, const ggml_tensor* bf16_out) {
  if (!AddVec4Pairs(res_add) || !LayerNormAffinePairs(norm, mul, add)) return false;
  const ggml_tensor* x = norm->src[0];
  while (x != nullptr && x->op == GGML_OP_RESHAPE && x->view_src != nullptr) x = x->view_src;
  if (x != res_add || ggml_nelements(res_add) != ggml_nelements(norm->src[0])) return false;
  if (scale_mul != nullptr) {
    if (scale_mul->op != GGML_OP_MUL || scale_mul->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(scale_mul) ||
        (res_add->src[0] != scale_mul && res_add->src[1] != scale_mul))
      return false;
    const ggml_tensor* s0 = scale_mul->src[0];
    const ggml_tensor* s1 = scale_mul->src[1];
    if (s0 == nullptr || s1 == nullptr || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(s0) || !ggml_is_contiguous(s1))
      return false;
    const std::int64_t cols = norm->src[0]->ne[0];
    const std::int64_t total = ggml_nelements(res_add);
    const bool s0_full = ggml_nelements(s0) == total && s0->ne[0] == cols && s1->ne[0] == cols &&
                         ggml_nelements(s1) == cols;
    const bool s1_full = ggml_nelements(s1) == total && s1->ne[0] == cols && s0->ne[0] == cols &&
                         ggml_nelements(s0) == cols;
    if (!s0_full && !s1_full) return false;
  }
  if (bf16_out != nullptr) {
    if (LlmpOpOf(bf16_out) != LlmpOp::kBf16 || bf16_out->type != GGML_TYPE_BF16 ||
        !ggml_is_contiguous(bf16_out) || ggml_nelements(bf16_out) != ggml_nelements(add))
      return false;
    const ggml_tensor* b_in = bf16_out->src[0];
    while (b_in != nullptr && b_in->op == GGML_OP_RESHAPE && b_in->view_src != nullptr)
      b_in = b_in->view_src;
    if (b_in != add) return false;
  }
  return true;
}

std::expected<void, KernelFailure> CheckAddLayerNormAffine(const ggml_tensor* res_add,
                                                           const ggml_tensor* norm,
                                                           const ggml_tensor* mul,
                                                           const ggml_tensor* add) {
  return CheckAddLayerNormAffine(res_add, norm, mul, add, nullptr, nullptr);
}

std::expected<void, KernelFailure> CheckAddLayerNormAffine(
    const ggml_tensor* res_add, const ggml_tensor* norm, const ggml_tensor* mul,
    const ggml_tensor* add, const ggml_tensor* scale_mul, const ggml_tensor* bf16_out) {
  if (auto checked = CheckAddVec4(res_add); !checked) return checked;
  if (auto checked = CheckLayerNormAffine(norm, mul, add); !checked) return checked;
  if (scale_mul != nullptr) {
    if (auto checked = CheckBinary(scale_mul, GGML_OP_MUL); !checked) return checked;
  }
  if (bf16_out != nullptr) {
    if (auto checked = CheckBf16(bf16_out); !checked) return checked;
    if ((reinterpret_cast<std::uintptr_t>(bf16_out->data) & 7U) != 0)
      return Rejected("llmp.add_layer_norm_affine BF16 output requires 8-byte alignment");
  }
  if (!AddLayerNormAffinePairs(res_add, norm, mul, add, scale_mul, bf16_out))
    return Rejected("llmp.add_layer_norm_affine requires packed F32 add -> layer_norm_affine");
  const ggml_tensor* a = res_add->src[0];
  const ggml_tensor* b = res_add->src[1];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const ggml_tensor* bias = add->src[0] == mul ? add->src[1] : add->src[0];
  const ggml_tensor* y_out = bf16_out != nullptr ? bf16_out : add;
  if (detail::Overlap(res_add, y_out) || detail::Overlap(res_add, w) ||
      detail::Overlap(res_add, bias) || detail::Overlap(y_out, a) || detail::Overlap(y_out, b))
    return Rejected("llmp.add_layer_norm_affine outputs overlap operands");
  if (scale_mul != nullptr) {
    const std::int64_t total = ggml_nelements(res_add);
    const ggml_tensor* sx =
        ggml_nelements(scale_mul->src[0]) == total ? scale_mul->src[0] : scale_mul->src[1];
    const ggml_tensor* sg = sx == scale_mul->src[0] ? scale_mul->src[1] : scale_mul->src[0];
    if ((reinterpret_cast<std::uintptr_t>(sx->data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(sg->data) & 15U) != 0)
      return Rejected("llmp.add_layer_norm_affine scale operands require 16-byte alignment");
    if (!detail::Disjoint(res_add, sx, true) || detail::Overlap(res_add, sg) ||
        detail::Overlap(y_out, sx) || detail::Overlap(y_out, sg))
      return Rejected("llmp.add_layer_norm_affine outputs overlap scale operands");
  }
  return {};
}

bool QkvCublasF16Pairs(const ggml_tensor* q_mm, const ggml_tensor* q_add, const ggml_tensor* k_mm,
                       const ggml_tensor* v_mm, const ggml_tensor* v_add) {
  if (!MulMatCublasBiasPairs(q_mm, q_add) || !MulMatCublasBiasPairs(v_mm, v_add)) return false;
  if (k_mm == nullptr || k_mm->op != GGML_OP_MUL_MAT) return false;
  const ggml_tensor* kw = k_mm->src[0];
  const ggml_tensor* kx = k_mm->src[1];
  if (kw == nullptr || kx == nullptr || kw->type != GGML_TYPE_F16 || kx->type != GGML_TYPE_F32 ||
      k_mm->type != GGML_TYPE_F32)
    return false;
  if (kw->ne[2] != 1 || kw->ne[3] != 1 || kx->ne[2] != 1 || kx->ne[3] != 1 ||
      !ggml_is_contiguous(kw) || !ggml_is_contiguous(kx) || !ggml_is_contiguous(k_mm))
    return false;
  return kx == q_mm->src[1] && v_mm->src[1] == q_mm->src[1];
}

std::expected<void, KernelFailure> CheckQkvCublasF16(
    const ggml_tensor* q_mm, const ggml_tensor* q_add, const ggml_tensor* k_mm,
    const ggml_tensor* v_mm, const ggml_tensor* v_add, const ggml_tensor* k_cpy,
    const ggml_tensor* v_cpy, const ggml_tensor* ln_res, const ggml_tensor* ln_norm,
    const ggml_tensor* ln_mul, const ggml_tensor* ln_add) {
  if (auto checked = CheckMulMatCublasBias(q_mm, q_add); !checked) return checked;
  if (auto checked = CheckMulMatCublasOperands(k_mm); !checked) return checked;
  if (auto checked = CheckMulMatCublasBias(v_mm, v_add); !checked) return checked;
  if (!QkvCublasF16Pairs(q_mm, q_add, k_mm, v_mm, v_add))
    return Rejected("llmp.qkv_cublas_f16 requires shared-input F16 Q(+bias), K, V(+bias) GEMMs");
  const ggml_tensor* x = q_mm->src[1];
  const ggml_tensor* qb = q_add->src[0] == q_mm ? q_add->src[1] : q_add->src[0];
  const ggml_tensor* vb = v_add->src[0] == v_mm ? v_add->src[1] : v_add->src[0];
  if (detail::Overlap(q_add, k_mm) || detail::Overlap(q_add, v_add) ||
      detail::Overlap(k_mm, v_add) || detail::Overlap(q_add, k_mm->src[0]) ||
      detail::Overlap(q_add, v_mm->src[0]) || detail::Overlap(q_add, vb) ||
      detail::Overlap(k_mm, x) || detail::Overlap(k_mm, v_mm->src[0]) ||
      detail::Overlap(k_mm, vb) || detail::Overlap(v_add, qb))
    return Rejected("llmp.qkv_cublas_f16 outputs overlap operands");
  if ((k_cpy != nullptr) != (v_cpy != nullptr))
    return Rejected("llmp.qkv_cublas_f16 F16 K/V output requires both k_cpy and v_cpy");
  if (k_cpy != nullptr) {
    const auto check_cpy = [&](const ggml_tensor* cpy, const ggml_tensor* prod) -> bool {
      if (!Bound(cpy) || cpy->op != GGML_OP_CPY || cpy->type != GGML_TYPE_F16 ||
          !ggml_is_contiguous(cpy) || !Aligned(cpy, 16) || cpy->src[0] == nullptr ||
          !ggml_is_contiguous(cpy->src[0]) || cpy->src[0]->type != GGML_TYPE_F32 ||
          ggml_nelements(cpy) != ggml_nelements(prod) || !AllSane({cpy}) || !AllCurrent({cpy}))
        return false;
      const ggml_tensor* root = cpy->src[0];
      while (root->view_src != nullptr) root = root->view_src;
      const ggml_tensor* prod_root = prod;
      while (prod_root->view_src != nullptr) prod_root = prod_root->view_src;
      return root == prod_root;
    };
    if (!check_cpy(k_cpy, k_mm) || !check_cpy(v_cpy, v_add))
      return Rejected("llmp.qkv_cublas_f16 F16 K/V copies must be packed aligned F16 views of K/V");
    const std::array<const ggml_tensor*, 9> ops{x,  q_mm->src[0], qb,   k_mm->src[0], v_mm->src[0],
                                                vb, q_add,        k_mm, v_add};
    for (const ggml_tensor* out_t : {k_cpy, v_cpy}) {
      for (const ggml_tensor* op_t : ops) {
        if (detail::Overlap(out_t, op_t))
          return Rejected("llmp.qkv_cublas_f16 F16 K/V output overlaps operand");
      }
    }
    if (detail::Overlap(k_cpy, v_cpy))
      return Rejected("llmp.qkv_cublas_f16 F16 K and V outputs overlap");
  }
  const bool any_ln =
      ln_res != nullptr || ln_norm != nullptr || ln_mul != nullptr || ln_add != nullptr;
  if (any_ln) {
    if (ln_res == nullptr || ln_norm == nullptr || ln_mul == nullptr || ln_add == nullptr)
      return Rejected("llmp.qkv_cublas_f16 fused add_layer_norm requires all four norm nodes");
    if (auto checked = CheckAddLayerNormAffine(ln_res, ln_norm, ln_mul, ln_add); !checked)
      return checked;
    const auto root_of = [](const ggml_tensor* p) {
      while (p != nullptr && p->view_src != nullptr) p = p->view_src;
      return p;
    };
    if (root_of(ln_add) != root_of(x) || ggml_nelements(ln_add) != ggml_nelements(x))
      return Rejected("llmp.qkv_cublas_f16 fused add_layer_norm output does not feed QKV");
    const std::array<const ggml_tensor*, 10> check_ops{
        q_mm->src[0], qb, k_mm->src[0], v_mm->src[0], vb, q_add, k_mm, v_add, k_cpy, v_cpy};
    for (const ggml_tensor* op_t : check_ops) {
      if (op_t != nullptr && detail::Overlap(ln_res, op_t))
        return Rejected("llmp.qkv_cublas_f16 fused residual output overlaps QKV operands/outputs");
    }
  }
  return {};
}

bool ClampBf16Pairs(const ggml_tensor* clamp, const ggml_tensor* bf16) {
  if (clamp == nullptr || bf16 == nullptr || clamp->op != GGML_OP_CLAMP ||
      LlmpOpOf(bf16) != LlmpOp::kBf16)
    return false;
  const ggml_tensor* x = clamp->src[0];
  const ggml_tensor* b_in = bf16->src[0];
  while (b_in != nullptr && b_in->op == GGML_OP_RESHAPE && b_in->view_src != nullptr)
    b_in = b_in->view_src;
  if (x == nullptr || b_in != clamp || x->type != GGML_TYPE_F32 || clamp->type != GGML_TYPE_F32 ||
      bf16->type != GGML_TYPE_BF16)
    return false;
  if (!ggml_is_contiguous(x) || !ggml_is_contiguous(clamp) || !ggml_is_contiguous(bf16))
    return false;
  const auto n = ggml_nelements(bf16);
  return n > 0 && (n & 3) == 0 && ggml_nelements(x) == n && ggml_nelements(clamp) == n;
}

std::expected<void, KernelFailure> CheckClampBf16(const ggml_tensor* clamp,
                                                  const ggml_tensor* bf16) {
  if (auto checked = CheckClamp(clamp); !checked) return checked;
  if (auto checked = CheckBf16(bf16); !checked) return checked;
  if (!ClampBf16Pairs(clamp, bf16))
    return Rejected("llmp.clamp_bf16 requires contiguous F32 clamp -> llmp.bf16 with n%4==0");
  const ggml_tensor* x = clamp->src[0];
  if ((reinterpret_cast<std::uintptr_t>(x->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(bf16->data) & 7U) != 0)
    return Rejected("llmp.clamp_bf16 requires 16-byte aligned src and 8-byte aligned dst");
  if (detail::Overlap(bf16, x)) return Rejected("llmp.clamp_bf16 output overlaps source");
  return {};
}

bool ClampRmsNormPairs(const ggml_tensor* clamp, const ggml_tensor* norm, const ggml_tensor* mul) {
  if (clamp == nullptr || norm == nullptr || clamp->op != GGML_OP_CLAMP ||
      norm->op != GGML_OP_RMS_NORM)
    return false;
  const ggml_tensor* x = clamp->src[0];
  const ggml_tensor* n_in = norm->src[0];
  while (n_in != nullptr && n_in->op == GGML_OP_RESHAPE && n_in->view_src != nullptr)
    n_in = n_in->view_src;
  if (x == nullptr || n_in != clamp || x->type != GGML_TYPE_F32 || clamp->type != GGML_TYPE_F32 ||
      norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(clamp) ||
      !ggml_is_contiguous(norm))
    return false;
  const auto total = ggml_nelements(norm);
  if (total <= 0 || ggml_nelements(x) != total || ggml_nelements(clamp) != total ||
      norm->ne[0] <= 0 || total % norm->ne[0] != 0)
    return false;
  if (mul != nullptr) {
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
        !ggml_are_same_shape(mul, norm))
      return false;
    const ggml_tensor* w =
        mul->src[0] == norm ? mul->src[1] : (mul->src[1] == norm ? mul->src[0] : nullptr);
    if (w == nullptr || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != norm->ne[0] || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1)
      return false;
  }
  return true;
}

std::expected<void, KernelFailure> CheckClampRmsNorm(const ggml_tensor* clamp,
                                                     const ggml_tensor* norm,
                                                     const ggml_tensor* mul) {
  if (auto checked = CheckClamp(clamp); !checked) return checked;
  if (mul != nullptr) {
    if (auto checked = CheckRmsNormMul(norm, mul); !checked) return checked;
  } else {
    if (auto checked = CheckRmsNorm(norm); !checked) return checked;
  }
  if (!ClampRmsNormPairs(clamp, norm, mul))
    return Rejected("llmp.clamp_rms_norm requires contiguous F32 clamp -> rms_norm [-> mul]");
  const ggml_tensor* out = mul != nullptr ? mul : norm;
  const ggml_tensor* x = clamp->src[0];
  if (detail::Overlap(out, x) && out->data != x->data)
    return Rejected("llmp.clamp_rms_norm output partially overlaps source");
  if (mul != nullptr) {
    const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (detail::Overlap(out, w)) return Rejected("llmp.clamp_rms_norm output overlaps weight");
  }
  return {};
}

bool GluClampBf16Pairs(const ggml_tensor* gate_clamp, const ggml_tensor* up_clamp,
                       const ggml_tensor* glu, const ggml_tensor* out_clamp,
                       const ggml_tensor* bf16) {
  if (glu == nullptr || out_clamp == nullptr || bf16 == nullptr || glu->op != GGML_OP_GLU ||
      out_clamp->op != GGML_OP_CLAMP || LlmpOpOf(bf16) != LlmpOp::kBf16)
    return false;
  if ((gate_clamp == nullptr) != (up_clamp == nullptr)) return false;
  if (glu->src[0] == nullptr || glu->src[1] == nullptr || glu->op_params[1] != 0) return false;
  const auto glu_op = ggml_get_glu_op(glu);
  if (glu_op != GGML_GLU_OP_GEGLU && glu_op != GGML_GLU_OP_SWIGLU) return false;
  auto unwrap = [](const ggml_tensor* t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_src != nullptr) t = t->view_src;
    return t;
  };
  if (unwrap(out_clamp->src[0]) != glu || unwrap(bf16->src[0]) != out_clamp) return false;
  const ggml_tensor* g_src = glu->src[0];
  const ggml_tensor* u_src = glu->src[1];
  if (gate_clamp != nullptr) {
    if (gate_clamp->op != GGML_OP_CLAMP || up_clamp->op != GGML_OP_CLAMP || gate_clamp == up_clamp)
      return false;
    const ggml_tensor* g_in = unwrap(glu->src[0]);
    const ggml_tensor* u_in = unwrap(glu->src[1]);
    if (g_in == gate_clamp && u_in == up_clamp) {
      g_src = gate_clamp->src[0];
      u_src = up_clamp->src[0];
    } else if (g_in == up_clamp && u_in == gate_clamp) {
      g_src = up_clamp->src[0];
      u_src = gate_clamp->src[0];
    } else {
      return false;
    }
  }
  if (g_src == nullptr || u_src == nullptr || g_src->type != GGML_TYPE_F32 ||
      u_src->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
      out_clamp->type != GGML_TYPE_F32 || bf16->type != GGML_TYPE_BF16)
    return false;
  if (!ggml_is_contiguous(g_src) || !ggml_is_contiguous(u_src) || !ggml_is_contiguous(glu) ||
      !ggml_is_contiguous(out_clamp) || !ggml_is_contiguous(bf16))
    return false;
  const auto n = ggml_nelements(bf16);
  return n > 0 && (n & 3) == 0 && ggml_nelements(g_src) == n && ggml_nelements(u_src) == n &&
         ggml_nelements(glu) == n && ggml_nelements(out_clamp) == n;
}

std::expected<void, KernelFailure> CheckGluClampBf16(const ggml_tensor* gate_clamp,
                                                     const ggml_tensor* up_clamp,
                                                     const ggml_tensor* glu,
                                                     const ggml_tensor* out_clamp,
                                                     const ggml_tensor* bf16) {
  if (gate_clamp != nullptr) {
    if (auto checked = CheckClamp(gate_clamp); !checked) return checked;
    if (auto checked = CheckClamp(up_clamp); !checked) return checked;
  }
  if (auto checked = CheckClamp(out_clamp); !checked) return checked;
  if (auto checked = CheckBf16(bf16); !checked) return checked;
  if (!GluClampBf16Pairs(gate_clamp, up_clamp, glu, out_clamp, bf16))
    return Rejected("llmp.glu_clamp_bf16 requires contiguous F32 GLU + clamp + BF16 with n%4==0");
  auto unwrap = [](const ggml_tensor* t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_src != nullptr) t = t->view_src;
    return t;
  };
  const ggml_tensor* g_src = glu->src[0];
  const ggml_tensor* u_src = glu->src[1];
  if (gate_clamp != nullptr) {
    g_src = (unwrap(glu->src[0]) == gate_clamp) ? gate_clamp->src[0] : up_clamp->src[0];
    u_src = (unwrap(glu->src[1]) == up_clamp) ? up_clamp->src[0] : gate_clamp->src[0];
  }
  if (!Bound(g_src) || !Bound(u_src) || !AllSane({g_src, u_src}) || !AllCurrent({g_src, u_src}))
    return Rejected("llmp.glu_clamp_bf16 requires bound sane sources");
  if ((reinterpret_cast<std::uintptr_t>(g_src->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(u_src->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(bf16->data) & 7U) != 0)
    return Rejected("llmp.glu_clamp_bf16 requires 16-byte aligned sources and 8-byte aligned dst");
  if (detail::Overlap(bf16, g_src) || detail::Overlap(bf16, u_src))
    return Rejected("llmp.glu_clamp_bf16 output overlaps source");
  return {};
}

bool RopeNdPairs(std::span<const ggml_tensor* const> ropes, const ggml_tensor* cont,
                 const ggml_tensor* lead) {
  if (ropes.size() < 2 || ropes.size() > 4) return false;
  const ggml_tensor* r0 = ropes[0];
  if (r0 == nullptr || r0->op != GGML_OP_ROPE || r0->src[2] != nullptr) return false;
  const ggml_tensor* x = r0->src[0];
  if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[3] != 1 ||
      x->ne[0] <= 0 || (x->ne[0] % 2) != 0 || x->ne[1] <= 0 || x->ne[2] <= 0)
    return false;
  const std::int32_t mode = r0->op_params[2];
  if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) return false;
  if (lead != nullptr) {
    if (lead != x || lead->op != GGML_OP_CONT || lead->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(lead) || lead->src[0] == nullptr || mode != GGML_ROPE_TYPE_NORMAL)
      return false;
    const ggml_tensor* lsrc = lead->src[0];
    if (lsrc->type != GGML_TYPE_F32 || lsrc->ne[0] != x->ne[0] || lsrc->ne[1] != x->ne[1] ||
        lsrc->ne[2] != x->ne[2] || lsrc->ne[3] != 1 || lsrc->nb[2] != sizeof(float) ||
        (lsrc->nb[0] % sizeof(float)) != 0 || (lsrc->nb[1] % sizeof(float)) != 0 ||
        lsrc->nb[0] < static_cast<std::size_t>(lsrc->ne[2]) * sizeof(float) ||
        lsrc->nb[1] < static_cast<std::size_t>(lsrc->ne[0]) * lsrc->nb[0] ||
        ((lsrc->ne[2] + 31) / 32) > 65535 || ((lsrc->ne[0] + 31) / 32) > 65535)
      return false;
  }
  const float base = detail::ParamF32(r0, 5);
  if (base <= 0.0f) return false;
  std::int64_t expected_offset = 0;
  for (std::size_t a = 0; a < ropes.size(); ++a) {
    const ggml_tensor* r = ropes[a];
    if (r == nullptr || r->op != GGML_OP_ROPE || r->src[2] != nullptr) return false;
    if (a > 0 && r->src[0] != ropes[a - 1]) return false;
    const ggml_tensor* p = r->src[1];
    if (p == nullptr || r->type != GGML_TYPE_F32 || p->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(r) || !ggml_is_contiguous(p) || !ggml_are_same_shape(r, x) ||
        p->ne[0] != x->ne[2])
      return false;
    const std::int32_t adims = r->op_params[1];
    const std::int32_t off = r->op_params[15];
    if (r->op_params[2] != mode || adims <= 0 || (adims % 2) != 0 || r->op_params[11] != 0 ||
        off != expected_offset)
      return false;
    if (detail::ParamF32(r, 5) != base || detail::ParamF32(r, 6) <= 0.0f ||
        detail::ParamF32(r, 7) != 0.0f || detail::ParamF32(r, 8) != 1.0f)
      return false;
    expected_offset += adims;
  }
  if (expected_offset != x->ne[0]) return false;
  if (cont != nullptr) {
    if (cont->op == GGML_OP_CPY && cont->type == GGML_TYPE_F16 && ggml_is_contiguous(cont) &&
        cont->src[0] != nullptr) {
      const ggml_tensor* base_t = cont->src[0];
      while (base_t != nullptr &&
             (base_t->op == GGML_OP_RESHAPE ||
              (base_t->op == GGML_OP_VIEW && ggml_is_contiguous(base_t))) &&
             base_t->view_offs == 0 && base_t->view_src != nullptr)
        base_t = base_t->view_src;
      return base_t == ropes.back() && ggml_nelements(cont) == ggml_nelements(x);
    }
    if (cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
        cont->src[0] == nullptr ||
        (cont->src[0]->op != GGML_OP_PERMUTE && cont->src[0]->op != GGML_OP_VIEW) ||
        cont->src[0]->view_offs != 0)
      return false;
    const ggml_tensor* perm = cont->src[0];
    const ggml_tensor* base_t = perm->view_src;
    while (base_t != nullptr && base_t != ropes.back() && base_t->view_offs == 0 &&
           base_t->view_src != nullptr)
      base_t = base_t->view_src;
    if (base_t != ropes.back()) return false;
    // Permute({0, 2, 1, 3}) of [D, H, N, 1] -> [D, N, H, 1].
    if (perm->ne[0] != x->ne[0] || perm->ne[1] != x->ne[2] || perm->ne[2] != x->ne[1] ||
        perm->ne[3] != 1 || perm->nb[0] != sizeof(float) ||
        perm->nb[1] != static_cast<std::size_t>(x->ne[0] * x->ne[1]) * sizeof(float) ||
        perm->nb[2] != static_cast<std::size_t>(x->ne[0]) * sizeof(float) ||
        cont->ne[0] != perm->ne[0] || cont->ne[1] != perm->ne[1] || cont->ne[2] != perm->ne[2] ||
        cont->ne[3] != 1)
      return false;
  }
  return true;
}

bool Rope2dPairs(const ggml_tensor* r1, const ggml_tensor* r2, const ggml_tensor* cont) {
  const std::array<const ggml_tensor*, 2> ropes{r1, r2};
  return RopeNdPairs(ropes, cont, nullptr);
}

std::expected<void, KernelFailure> CheckRopeNd(std::span<const ggml_tensor* const> ropes,
                                               const ggml_tensor* cont, const ggml_tensor* lead) {
  if (ropes.size() < 2 || ropes.size() > 4)
    return Rejected("llmp.rope_2d requires 2 to 4 contiguous RoPE axes [-> permute+cont]");
  if (lead != nullptr) {
    if (auto checked = CheckCont(lead); !checked) return std::unexpected(checked.error());
  }
  for (const ggml_tensor* r : ropes) {
    if (auto checked = CheckRopeExt(r); !checked) return checked;
  }
  if (cont != nullptr) {
    if (cont->op == GGML_OP_CPY) {
      if (auto checked = CheckConvert(cont); !checked) return std::unexpected(checked.error());
    } else {
      if (auto checked = CheckCont(cont); !checked) return std::unexpected(checked.error());
    }
  }
  if (!RopeNdPairs(ropes, cont, lead))
    return Rejected(
        "llmp.rope_2d requires back-to-back contiguous multi-axis RoPE [-> permute+cont]");
  const ggml_tensor* out = cont != nullptr ? cont : ropes.back();
  const ggml_tensor* x = ropes[0]->src[0];
  if (lead != nullptr) {
    if (detail::Overlap(out, lead->src[0]))
      return Rejected("llmp.rope_2d transposed-input output overlaps source");
  } else {
    if (cont != nullptr && detail::Overlap(out, x))
      return Rejected("llmp.rope_2d transposed output overlaps source");
    if (cont == nullptr && detail::Overlap(out, x) && out->data != x->data)
      return Rejected("llmp.rope_2d output partially overlaps source");
  }
  for (const ggml_tensor* r : ropes) {
    if (detail::Overlap(out, r->src[1]))
      return Rejected("llmp.rope_2d output overlaps position tensor");
  }
  return {};
}

std::expected<void, KernelFailure> CheckRope2d(const ggml_tensor* r1, const ggml_tensor* r2,
                                               const ggml_tensor* cont) {
  const std::array<const ggml_tensor*, 2> ropes{r1, r2};
  return CheckRopeNd(ropes, cont, nullptr);
}

bool AddBf16Pairs(const ggml_tensor* add, const ggml_tensor* bf16) {
  if (add == nullptr || bf16 == nullptr || add->op != GGML_OP_ADD ||
      LlmpOpOf(bf16) != LlmpOp::kBf16 || add->src[0] == nullptr || add->src[1] == nullptr)
    return false;
  const ggml_tensor* src_t = bf16->src[0];
  while (src_t != nullptr && src_t->op == GGML_OP_RESHAPE && src_t->view_offs == 0 &&
         src_t->view_src != nullptr)
    src_t = src_t->view_src;
  if (src_t != add) return false;
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
      bf16->type != GGML_TYPE_BF16 || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
      !ggml_is_contiguous(add) || !ggml_is_contiguous(bf16))
    return false;
  if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(add, a) ||
      ggml_nelements(bf16) != ggml_nelements(a))
    return false;
  const std::int64_t n = ggml_nelements(bf16);
  return n > 0 && (n % 4) == 0;
}

std::expected<void, KernelFailure> CheckAddBf16(const ggml_tensor* add, const ggml_tensor* bf16) {
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (auto checked = CheckBf16(bf16); !checked) return checked;
  if (!AddBf16Pairs(add, bf16))
    return Rejected("llmp.add_bf16 requires contiguous equal-shape F32 add -> BF16 (n % 4 == 0)");
  if ((reinterpret_cast<std::uintptr_t>(add->src[0]->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(add->src[1]->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(bf16->data) & 7U) != 0)
    return Rejected(
        "llmp.add_bf16 requires 16-byte aligned F32 inputs and 8-byte aligned BF16 dst");
  if (detail::Overlap(bf16, add->src[0]) || detail::Overlap(bf16, add->src[1]))
    return Rejected("llmp.add_bf16 output overlaps source");
  return {};
}

bool MulAddPairs(const ggml_tensor* mul, const ggml_tensor* add) {
  if (mul == nullptr || add == nullptr || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD ||
      mul->src[0] == nullptr || mul->src[1] == nullptr || add->src[0] == nullptr ||
      add->src[1] == nullptr)
    return false;
  if (add->src[0] != mul && add->src[1] != mul) return false;
  const ggml_tensor* a = mul->src[0];
  const ggml_tensor* b = mul->src[1];
  const ggml_tensor* c = add->src[0] == mul ? add->src[1] : add->src[0];
  if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32 ||
      mul->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
      !ggml_is_contiguous(b) || !ggml_is_contiguous(c) || !ggml_is_contiguous(mul) ||
      !ggml_is_contiguous(add))
    return false;
  if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, c) || !ggml_are_same_shape(add, a))
    return false;
  const std::int64_t n = ggml_nelements(add);
  return n > 0 && (n % 4) == 0;
}

std::expected<void, KernelFailure> CheckMulAdd(const ggml_tensor* mul, const ggml_tensor* add) {
  if (auto checked = CheckBinary(mul, GGML_OP_MUL); !checked) return checked;
  if (auto checked = CheckBinary(add, GGML_OP_ADD); !checked) return checked;
  if (!MulAddPairs(mul, add))
    return Rejected("llmp.mul_add requires contiguous equal-shape F32 mul -> add (n % 4 == 0)");
  const ggml_tensor* a = mul->src[0];
  const ggml_tensor* b = mul->src[1];
  const ggml_tensor* c = add->src[0] == mul ? add->src[1] : add->src[0];
  if ((reinterpret_cast<std::uintptr_t>(a->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(b->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(c->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(add->data) & 15U) != 0)
    return Rejected("llmp.mul_add requires 16-byte aligned F32 operands");
  for (const ggml_tensor* s : {a, b, c}) {
    if (add->data != s->data && detail::Overlap(add, s))
      return Rejected("llmp.mul_add output partially overlaps source");
  }
  return {};
}

bool ConcatSwiGluBf16Pairs(const ggml_tensor* glu, const ggml_tensor* cat,
                           const ggml_tensor* bf16) {
  if (glu == nullptr || cat == nullptr || bf16 == nullptr || glu->op != GGML_OP_GLU ||
      cat->op != GGML_OP_CONCAT || LlmpOpOf(bf16) != LlmpOp::kBf16 || cat->op_params[0] != 0 ||
      glu->op_params[0] != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 || glu->src[0] == nullptr ||
      glu->src[1] == nullptr || cat->src[0] == nullptr || cat->src[1] == nullptr)
    return false;
  auto unwrap = [](const ggml_tensor* t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 && t->view_src != nullptr)
      t = t->view_src;
    return t;
  };
  if (unwrap(cat->src[1]) != glu || unwrap(bf16->src[0]) != cat) return false;
  const ggml_tensor* a = cat->src[0];
  const ggml_tensor* g = glu->src[0];
  const ggml_tensor* u = glu->src[1];
  if (a->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 ||
      glu->type != GGML_TYPE_F32 || cat->type != GGML_TYPE_F32 || bf16->type != GGML_TYPE_BF16 ||
      !ggml_is_contiguous(a) || !ggml_is_contiguous(glu) || !ggml_is_contiguous(cat) ||
      !ggml_is_contiguous(bf16))
    return false;
  if (g->nb[0] != sizeof(float) || u->nb[0] != sizeof(float) || (g->nb[1] & 15U) != 0 ||
      (u->nb[1] & 15U) != 0 || !ggml_are_same_shape(g, u) || !ggml_are_same_shape(glu, g))
    return false;
  if (a->ne[2] != 1 || a->ne[3] != 1 || g->ne[2] != 1 || g->ne[3] != 1 || cat->ne[2] != 1 ||
      cat->ne[3] != 1 || a->ne[1] != g->ne[1] || cat->ne[1] != a->ne[1] ||
      cat->ne[0] != a->ne[0] + g->ne[0] || ggml_nelements(bf16) != ggml_nelements(cat))
    return false;
  return a->ne[0] > 0 && (a->ne[0] % 4) == 0 && g->ne[0] > 0 && (g->ne[0] % 4) == 0 && a->ne[1] > 0;
}

std::expected<void, KernelFailure> CheckConcatSwiGluBf16(const ggml_tensor* glu,
                                                         const ggml_tensor* cat,
                                                         const ggml_tensor* bf16) {
  if (auto checked = CheckConcat(cat); !checked) return checked;
  if (auto checked = CheckBf16(bf16); !checked) return checked;
  if (!ConcatSwiGluBf16Pairs(glu, cat, bf16))
    return Rejected("llmp.concat_swiglu_bf16 requires SwiGLU -> dim-0 Concat -> BF16 (ne0 % 4==0)");
  const ggml_tensor* a = cat->src[0];
  const ggml_tensor* g = glu->src[0];
  const ggml_tensor* u = glu->src[1];
  if (!Bound(g) || !Bound(u) || !AllSane({g, u}) || !AllCurrent({g, u}))
    return Rejected("llmp.concat_swiglu_bf16 requires bound current gate/up tensors");
  if ((reinterpret_cast<std::uintptr_t>(a->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(g->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(u->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(bf16->data) & 7U) != 0)
    return Rejected("llmp.concat_swiglu_bf16 requires 16-byte aligned F32 inputs and 8B BF16 dst");
  if (detail::Overlap(bf16, a) || detail::Overlap(bf16, g) || detail::Overlap(bf16, u))
    return Rejected("llmp.concat_swiglu_bf16 output overlaps source");
  return {};
}

bool ConcatVec4Eligible(const ggml_tensor* cat) {
  if (cat == nullptr || cat->op != GGML_OP_CONCAT || cat->src[0] == nullptr ||
      cat->src[1] == nullptr || IsInPlaceContiguousDim1Concat(cat))
    return false;
  const int dim = cat->op_params[0];
  if (dim != 0 && dim != 1 && dim != 2) return false;
  const ggml_tensor* a = cat->src[0];
  const ggml_tensor* b = cat->src[1];
  if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || cat->type != GGML_TYPE_F32 ||
      !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(cat))
    return false;
  if (dim == 0) {
    return a->ne[0] > 0 && (a->ne[0] % 4) == 0 && b->ne[0] > 0 && (b->ne[0] % 4) == 0 &&
           ggml_nelements(cat) > 0;
  }
  const std::int64_t a_plane = dim == 1 ? (a->ne[0] * a->ne[1]) : (a->ne[0] * a->ne[1] * a->ne[2]);
  const std::int64_t b_plane = dim == 1 ? (b->ne[0] * b->ne[1]) : (b->ne[0] * b->ne[1] * b->ne[2]);
  return a_plane > 0 && (a_plane % 4) == 0 && b_plane > 0 && (b_plane % 4) == 0 &&
         ggml_nelements(cat) > 0;
}

std::expected<void, KernelFailure> CheckConcatVec4(const ggml_tensor* cat) {
  if (auto checked = CheckConcat(cat); !checked) return checked;
  if (!ConcatVec4Eligible(cat))
    return Rejected(
        "llmp.concat_vec4 requires contiguous F32 dim 0/1/2 concat with plane % 4 == 0");
  if ((reinterpret_cast<std::uintptr_t>(cat->src[0]->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(cat->src[1]->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(cat->data) & 15U) != 0)
    return Rejected("llmp.concat_vec4 requires 16-byte aligned F32 operands");
  return {};
}

bool LnModShiftPairs(const ggml_tensor* ln, const ggml_tensor* shift_add, const ggml_tensor* bf16) {
  if (ln == nullptr || shift_add == nullptr || LlmpOpOf(ln) != LlmpOp::kLayerNormModulateSplit ||
      ln->type != GGML_TYPE_F32 || shift_add->op != GGML_OP_ADD ||
      shift_add->type != GGML_TYPE_F32 || shift_add->src[0] == nullptr ||
      shift_add->src[1] == nullptr)
    return false;
  auto unwrap = [](const ggml_tensor* t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 && t->view_src != nullptr)
      t = t->view_src;
    return t;
  };
  const ggml_tensor* s0 = unwrap(shift_add->src[0]);
  const ggml_tensor* s1 = unwrap(shift_add->src[1]);
  if (s0 != ln && s1 != ln) return false;
  const ggml_tensor* shift = (s0 == ln) ? shift_add->src[1] : shift_add->src[0];
  const ggml_tensor* x = ln->src[0];
  const bool shift_ok = ggml_nelements(shift) == ggml_nelements(x) ||
                        (shift->ne[0] == x->ne[0] && ggml_nelements(shift) == x->ne[0]);
  if (x == nullptr || x->type != GGML_TYPE_F32 || x->ne[0] != kModulateRowWidth ||
      !ggml_is_contiguous(x) || !ggml_is_contiguous(ln) || !ggml_is_contiguous(shift_add) ||
      !ggml_is_contiguous(shift) || shift->type != GGML_TYPE_F32 || !shift_ok ||
      ggml_nelements(shift_add) != ggml_nelements(x))
    return false;
  if (bf16 != nullptr) {
    if (LlmpOpOf(bf16) != LlmpOp::kBf16 || bf16->type != GGML_TYPE_BF16 ||
        !ggml_is_contiguous(bf16) || unwrap(bf16->src[0]) != shift_add ||
        ggml_nelements(bf16) != ggml_nelements(x))
      return false;
  }
  return true;
}

std::expected<void, KernelFailure> CheckLnModShift(const ggml_tensor* ln,
                                                   const ggml_tensor* shift_add,
                                                   const ggml_tensor* bf16) {
  if (auto checked = CheckLayerNormModulateSplit(ln); !checked) return checked;
  if (auto checked = CheckBinary(shift_add, GGML_OP_ADD); !checked) return checked;
  if (bf16 != nullptr) {
    if (auto checked = CheckBf16(bf16); !checked) return checked;
  }
  if (!LnModShiftPairs(ln, shift_add, bf16))
    return Rejected(
        "llmp.ln_mod_shift requires 4096-wide LayerNormModulateSplit + shift [-> BF16]");
  auto unwrap = [](const ggml_tensor* t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 && t->view_src != nullptr)
      t = t->view_src;
    return t;
  };
  const ggml_tensor* shift =
      (unwrap(shift_add->src[0]) == ln) ? shift_add->src[1] : shift_add->src[0];
  const ggml_tensor* out = bf16 != nullptr ? bf16 : shift_add;
  const std::uintptr_t out_align = bf16 != nullptr ? 7U : 15U;
  if ((reinterpret_cast<std::uintptr_t>(ln->src[0]->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(ln->src[1]->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(ln->src[2]->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(shift->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(out->data) & out_align) != 0)
    return Rejected("llmp.ln_mod_shift requires aligned operands");
  for (const ggml_tensor* src :
       std::array<const ggml_tensor*, 4>{ln->src[0], ln->src[1], ln->src[2], shift}) {
    if (detail::Overlap(out, src)) return Rejected("llmp.ln_mod_shift output overlaps source");
  }
  return {};
}

bool MulAddLnModShiftPairs(const ggml_tensor* mul, const ggml_tensor* res_add,
                           const ggml_tensor* ln, const ggml_tensor* shift_add,
                           const ggml_tensor* bf16) {
  if (!MulAddPairs(mul, res_add) || !LnModShiftPairs(ln, shift_add, bf16)) return false;
  auto unwrap = [](const ggml_tensor* t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 && t->view_src != nullptr)
      t = t->view_src;
    return t;
  };
  return unwrap(ln->src[0]) == res_add && ggml_nelements(res_add) == ggml_nelements(ln->src[0]);
}

std::expected<void, KernelFailure> CheckMulAddLnModShift(const ggml_tensor* mul,
                                                         const ggml_tensor* res_add,
                                                         const ggml_tensor* ln,
                                                         const ggml_tensor* shift_add,
                                                         const ggml_tensor* bf16) {
  if (auto checked = CheckMulAdd(mul, res_add); !checked) return checked;
  if (auto checked = CheckLnModShift(ln, shift_add, bf16); !checked) return checked;
  if (!MulAddLnModShiftPairs(mul, res_add, ln, shift_add, bf16))
    return Rejected("llmp.mul_add_ln_mod_shift requires MulAdd -> LnModShift [-> BF16]");
  const ggml_tensor* out = bf16 != nullptr ? bf16 : shift_add;
  if (detail::Overlap(out, res_add) || detail::Overlap(out, mul->src[0]) ||
      detail::Overlap(out, mul->src[1]))
    return Rejected("llmp.mul_add_ln_mod_shift output overlaps residual or mul operands");
  const ggml_tensor* carry = res_add->src[0] == mul ? res_add->src[1] : res_add->src[0];
  if (detail::Overlap(out, carry))
    return Rejected("llmp.mul_add_ln_mod_shift output overlaps carry");
  auto unwrap = [](const ggml_tensor* t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 && t->view_src != nullptr)
      t = t->view_src;
    return t;
  };
  const ggml_tensor* shift =
      (unwrap(shift_add->src[0]) == ln) ? shift_add->src[1] : shift_add->src[0];
  if (detail::Overlap(res_add, ln->src[1]) || detail::Overlap(res_add, ln->src[2]) ||
      detail::Overlap(res_add, shift))
    return Rejected("llmp.mul_add_ln_mod_shift residual output overlaps modulation or shift input");
  return {};
}

namespace {

const ggml_tensor* UnwrapContigReshape(const ggml_tensor* t) {
  while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 && t->src[0] != nullptr)
    t = t->src[0];
  return t;
}

bool Split1dBiasAdd(const ggml_tensor* add, std::int64_t rows, const ggml_tensor*& in_out,
                    const ggml_tensor*& bias_out) {
  if (add == nullptr || add->op != GGML_OP_ADD || add->src[0] == nullptr ||
      add->src[1] == nullptr || !ggml_is_contiguous(add))
    return false;
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  if (a->type != add->type || b->type != add->type || !ggml_is_contiguous(a) ||
      !ggml_is_contiguous(b))
    return false;
  const auto match_pair = [&](const ggml_tensor* x, const ggml_tensor* bias) {
    return x->ne[0] > 0 && x->ne[1] == rows && x->ne[2] == 1 && x->ne[3] == 1 &&
           bias->ne[0] == x->ne[0] && bias->ne[1] == 1 && bias->ne[2] == 1 && bias->ne[3] == 1 &&
           ggml_are_same_shape(add, x);
  };
  if (match_pair(a, b)) {
    in_out = a;
    bias_out = b;
    return true;
  }
  if (match_pair(b, a)) {
    in_out = b;
    bias_out = a;
    return true;
  }
  return false;
}

}  // namespace

std::optional<QkvBiasRopeNodes> ParseQkvBiasRope(std::span<const ggml_tensor* const> nodes) {
  if (nodes.size() < 2 || nodes.size() > 7) return std::nullopt;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i] == nullptr) return std::nullopt;
    for (std::size_t j = i + 1; j < nodes.size(); ++j) {
      if (nodes[i] == nodes[j]) return std::nullopt;
    }
  }
  std::array<bool, 7> used{};
  auto find_in = [&](const ggml_tensor* t) -> std::optional<std::size_t> {
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      if (!used[i] && nodes[i] == t) return i;
    }
    return std::nullopt;
  };
  QkvBiasRopeNodes parsed{};
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i]->op == GGML_OP_ROPE) {
      if (parsed.q_rope == nullptr) {
        parsed.q_rope = nodes[i];
        used[i] = true;
      } else if (parsed.k_rope == nullptr) {
        parsed.k_rope = nodes[i];
        used[i] = true;
      } else {
        return std::nullopt;
      }
    }
  }
  if (parsed.q_rope == nullptr) return std::nullopt;
  auto trace_branch = [&](const ggml_tensor* rope, const ggml_tensor*& conv,
                          const ggml_tensor*& add, const ggml_tensor*& in,
                          const ggml_tensor*& bias) -> bool {
    const ggml_tensor* cur = UnwrapContigReshape(rope->src[0]);
    if (cur == nullptr) return false;
    if (const auto ci = find_in(cur); ci && nodes[*ci]->op == GGML_OP_CPY) {
      conv = nodes[*ci];
      used[*ci] = true;
      cur = UnwrapContigReshape(conv->src[0]);
      if (cur == nullptr) return false;
    }
    if (const auto ai = find_in(cur); ai && nodes[*ai]->op == GGML_OP_ADD) {
      add = nodes[*ai];
      used[*ai] = true;
      if (!Split1dBiasAdd(add, rope->ne[2], in, bias)) return false;
      return true;
    }
    in = cur;
    bias = nullptr;
    return true;
  };
  if (!trace_branch(parsed.q_rope, parsed.q_conv, parsed.q_add, parsed.q_in, parsed.q_bias))
    return std::nullopt;
  if (parsed.k_rope != nullptr &&
      !trace_branch(parsed.k_rope, parsed.k_conv, parsed.k_add, parsed.k_in, parsed.k_bias))
    return std::nullopt;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (used[i]) continue;
    if (nodes[i]->op != GGML_OP_ADD || parsed.v_add != nullptr) return std::nullopt;
    parsed.v_add = nodes[i];
    used[i] = true;
    if (!Split1dBiasAdd(parsed.v_add, parsed.q_rope->ne[2], parsed.v_in, parsed.v_bias))
      return std::nullopt;
  }
  const std::array<const ggml_tensor*, 4> inters{parsed.q_add, parsed.q_conv, parsed.k_add,
                                                 parsed.k_conv};
  const std::array<const ggml_tensor*, 6> leaves{parsed.q_in,   parsed.k_in,   parsed.v_in,
                                                 parsed.q_bias, parsed.k_bias, parsed.v_bias};
  for (const ggml_tensor* inter : inters) {
    if (inter == nullptr) continue;
    for (const ggml_tensor* leaf : leaves) {
      if (leaf == inter) return std::nullopt;
    }
  }
  return parsed;
}

bool QkvBiasRopePairs(std::span<const ggml_tensor* const> nodes) {
  const auto parsed = ParseQkvBiasRope(nodes);
  if (!parsed) return false;
  const auto check_rope_branch = [&](const ggml_tensor* rope, const ggml_tensor* conv,
                                     const ggml_tensor* add, const ggml_tensor* in) -> bool {
    if (rope == nullptr || rope->op != GGML_OP_ROPE || rope->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(rope) || rope->ne[3] != 1 || rope->ne[0] <= 0 ||
        (rope->ne[0] % 2) != 0 || rope->ne[1] <= 0 || rope->ne[2] <= 0)
      return false;
    const ggml_tensor* x = rope->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        !ggml_are_same_shape(rope, x))
      return false;
    const ggml_tensor* pos = rope->src[1];
    if (pos == nullptr || pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) ||
        pos->ne[0] != rope->ne[2])
      return false;
    const std::int32_t n_dims = rope->op_params[1];
    const std::int32_t mode = rope->op_params[2];
    const std::int32_t n_offs = rope->op_params[15];
    if ((mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_NORMAL) || n_dims <= 0 ||
        (n_dims % 2) != 0 || n_offs < 0 || (n_offs % 2) != 0 || n_offs + n_dims > rope->ne[0] ||
        rope->op_params[11] != 0 || rope->op_params[12] != 0)
      return false;
    const float freq_base = detail::ParamF32(rope, 5);
    const float freq_scale = detail::ParamF32(rope, 6);
    if (!std::isfinite(freq_base) || !(freq_base > 0.0f) || !std::isfinite(freq_scale) ||
        !(freq_scale > 0.0f) || detail::ParamF32(rope, 7) != 0.0f ||
        detail::ParamF32(rope, 8) != 1.0f)
      return false;
    if (const ggml_tensor* freqs = rope->src[2]; freqs != nullptr) {
      if (freqs->type != GGML_TYPE_F32 || !ggml_is_contiguous(freqs) ||
          freqs->ne[0] != (n_dims / 2))
        return false;
    }
    const ggml_type expect_in = conv != nullptr ? GGML_TYPE_F16 : GGML_TYPE_F32;
    if (conv != nullptr) {
      if (conv->op != GGML_OP_CPY || conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
          conv->src[0] == nullptr || conv->src[0]->type != GGML_TYPE_F16 ||
          !ggml_is_contiguous(conv->src[0]) || ggml_nelements(conv) != ggml_nelements(rope))
        return false;
    }
    if (add != nullptr) {
      if (add->type != expect_in || in->ne[0] != rope->ne[0] * rope->ne[1]) return false;
    } else {
      if (in == nullptr || in->type != expect_in || !ggml_is_contiguous(in) ||
          ggml_nelements(in) != ggml_nelements(rope))
        return false;
    }
    return true;
  };
  if (!check_rope_branch(parsed->q_rope, parsed->q_conv, parsed->q_add, parsed->q_in)) return false;
  const ggml_tensor* qr = parsed->q_rope;
  if (parsed->k_rope != nullptr) {
    if (!check_rope_branch(parsed->k_rope, parsed->k_conv, parsed->k_add, parsed->k_in))
      return false;
    const ggml_tensor* kr = parsed->k_rope;
    if (kr->ne[0] != qr->ne[0] || kr->ne[2] != qr->ne[2] || kr->src[1] != qr->src[1] ||
        kr->src[2] != qr->src[2] || kr->op_params[1] != qr->op_params[1] ||
        kr->op_params[2] != qr->op_params[2] || kr->op_params[15] != qr->op_params[15] ||
        detail::ParamF32(kr, 5) != detail::ParamF32(qr, 5) ||
        detail::ParamF32(kr, 6) != detail::ParamF32(qr, 6))
      return false;
  }
  if (parsed->v_add != nullptr) {
    if ((parsed->v_add->type != GGML_TYPE_F16 && parsed->v_add->type != GGML_TYPE_F32) ||
        parsed->v_in->ne[0] > 0x7FFFFFFF)
      return false;
  }
  const std::int64_t rows = qr->ne[2];
  const std::int64_t head_dim = qr->ne[0];
  const std::int64_t pairs = qr->op_params[1] / 2;
  const std::int64_t threads = std::clamp<std::int64_t>(((pairs + 31) / 32) * 32, 32, 256);
  const std::int64_t q_blocks = qr->ne[1] * rows;
  const std::int64_t k_blocks = parsed->k_rope != nullptr ? parsed->k_rope->ne[1] * rows : 0;
  const std::int64_t v_blocks_per_row =
      parsed->v_add != nullptr ? ((parsed->v_in->ne[0] + (threads * 2) - 1) / (threads * 2)) : 0;
  const std::int64_t total_blocks = q_blocks + k_blocks + (v_blocks_per_row * rows);
  if (head_dim > 0x7FFFFFFF || total_blocks <= 0 || total_blocks > 0x7FFFFFFF) return false;
  return true;
}

std::expected<void, KernelFailure> CheckQkvBiasRope(std::span<const ggml_tensor* const> nodes) {
  const auto parsed = ParseQkvBiasRope(nodes);
  if (!parsed) return Rejected("llmp.qkv_bias_rope requires 2 to 7 matched Q/K/V bias/rope nodes");
  for (const ggml_tensor* n : nodes) {
    if (n->op == GGML_OP_ADD) {
      if (auto checked = CheckBinary(n, GGML_OP_ADD); !checked) return checked;
    } else if (n->op == GGML_OP_CPY) {
      if (auto checked = CheckConvert(n); !checked) return std::unexpected(checked.error());
    } else if (n->op == GGML_OP_ROPE) {
      if (auto checked = CheckRopeExt(n); !checked) return checked;
    }
  }
  if (!QkvBiasRopePairs(nodes))
    return Rejected("llmp.qkv_bias_rope operands do not satisfy fused bias+rope geometry");
  const ggml_tensor* q_out = parsed->q_rope;
  const ggml_tensor* k_out = parsed->k_rope;
  const ggml_tensor* v_out = parsed->v_add;
  if (k_out != nullptr && detail::Overlap(q_out, k_out))
    return Rejected("llmp.qkv_bias_rope Q and K outputs overlap");
  if (v_out != nullptr && detail::Overlap(q_out, v_out))
    return Rejected("llmp.qkv_bias_rope Q and V outputs overlap");
  if (k_out != nullptr && v_out != nullptr && detail::Overlap(k_out, v_out))
    return Rejected("llmp.qkv_bias_rope K and V outputs overlap");
  const std::array<const ggml_tensor*, 3> outs{q_out, k_out, v_out};
  const std::array<const ggml_tensor*, 5> shared_in{parsed->q_rope->src[1], parsed->q_rope->src[2],
                                                    parsed->q_bias, parsed->k_bias, parsed->v_bias};
  for (const ggml_tensor* out : outs) {
    if (out == nullptr) continue;
    for (const ggml_tensor* s : shared_in) {
      if (s != nullptr && detail::Overlap(out, s))
        return Rejected("llmp.qkv_bias_rope output overlaps pos/freq/bias input");
    }
  }
  const auto check_in_alias = [&](const ggml_tensor* out, const ggml_tensor* own_in,
                                  bool allow_inplace, const ggml_tensor* other1,
                                  const ggml_tensor* other2) -> std::expected<void, KernelFailure> {
    if (out == nullptr) return {};
    if (own_in != nullptr && detail::Overlap(out, own_in) &&
        (!allow_inplace || out->data != own_in->data))
      return Rejected("llmp.qkv_bias_rope output overlaps its own input");
    if (other1 != nullptr && detail::Overlap(out, other1))
      return Rejected("llmp.qkv_bias_rope output overlaps another branch's input");
    if (other2 != nullptr && detail::Overlap(out, other2))
      return Rejected("llmp.qkv_bias_rope output overlaps another branch's input");
    return {};
  };
  if (auto ok = check_in_alias(q_out, parsed->q_in, parsed->q_conv == nullptr, parsed->k_in,
                               parsed->v_in);
      !ok)
    return ok;
  if (auto ok = check_in_alias(k_out, parsed->k_in, parsed->k_conv == nullptr, parsed->q_in,
                               parsed->v_in);
      !ok)
    return ok;
  if (auto ok = check_in_alias(v_out, parsed->v_in, true, parsed->q_in, parsed->k_in); !ok)
    return ok;
  return {};
}

}  // namespace llmp::kernels::ggml
