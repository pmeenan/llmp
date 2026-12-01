// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "kernels/ggml/attention_f32.h"

#include <array>
#include <cmath>
#include <utility>

#include "kernels/ggml/validate_util.h"
namespace llmp::kernels::ggml {
std::expected<AttentionF32Plan, KernelFailure> CheckAttentionF32(const ggml_tensor* node) {
  using namespace detail;
  if (!Bound(node) || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node->src[0]) ||
      !Bound(node->src[1]) || !Bound(node->src[2]) || !Bound(node->src[3]) || node->src[4])
    return Rejected("F32 attention requires Q/K/V and the original additive mask, without sinks");
  const auto* q = node->src[0];
  const auto* k = node->src[1];
  const auto* v = node->src[2];
  const auto* mask = node->src[3];
  for (const auto* t : {node, q, k, v, mask}) {
    if (!IsF32(t) || !AllSane({t}) || !AllCurrent({t}) || !Aligned(t, 4) || !ElementStrides(t) ||
        Span(t) > kInt32Max)
      return Rejected("F32 attention requires current bounded whole-element operands");
    // Scalar cpy uses int64 offsets; this stronger span bound also funds its
    // int dimensions, stride division, and ceil(elements / 64) grid.
    for (int i = 0; i < GGML_MAX_DIMS; ++i)
      if (std::cmp_greater(t->ne[i], kInt32Max) || t->nb[i] > kInt32Max)
        return Rejected("F32 attention exceeds the pinned conversion integer domain");
  }
  if (!Packed(q) || !Packed(node) || !Aligned(q, 16) || !Aligned(node, 16) || q->ne[0] != 128 ||
      k->ne[0] != 128 || !ggml_are_same_shape(k, v) || q->ne[2] != k->ne[2] || q->ne[3] != 1 ||
      k->ne[3] != 1 || node->ne[0] != 128 || node->ne[1] != q->ne[2] || node->ne[2] != q->ne[1] ||
      node->ne[3] != 1 || mask->ne[0] != k->ne[1] || mask->ne[1] != q->ne[1] || mask->ne[2] != 1 ||
      mask->ne[3] != 1)
    return Rejected("F32 D128 attention requires one MHA sample and the complete real mask");
  if (!std::isfinite(ParamF32(node, 0)) || ParamF32(node, 1) != 0 || ParamF32(node, 2) != 0 ||
      node->op_params[4] != 0)
    return Rejected("F32 D128 attention has no ALiBi, softcap or sparse bound");
  for (const auto* t : {q, k, v, mask})
    if (!Disjoint(node, t, false)) return Rejected("attention output overlaps an input");
  AttentionF32Plan plan;
  plan.cells = (static_cast<std::uint64_t>(k->ne[1]) + 255) / 256 * 256;
  plan.rows = (static_cast<std::uint64_t>(q->ne[1]) + 63) / 64 * 64;
  // Bound products before constructing GGML descriptors or doing pointer
  // arithmetic. The padded K/V also meet the existing D128 head stride check.
  if (plan.cells > kInt32Max / 256 / static_cast<std::uint64_t>(k->ne[2]) ||
      plan.cells > kInt32Max / 2 / plan.rows)
    return Rejected("padded attention exceeds the kernel's byte/stride domain");
  plan.kv_bytes = plan.cells * 256 * static_cast<std::uint64_t>(k->ne[2]);
  plan.mask_bytes = plan.cells * plan.rows * 2;
  plan.packing_bytes = (2 * plan.kv_bytes) + plan.mask_bytes;
  return plan;
}

std::expected<void, KernelFailure> CheckAttentionF32D64(const ggml_tensor* node) {
  using namespace detail;
  if (!Bound(node) || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node->src[0]) ||
      !Bound(node->src[1]) || !Bound(node->src[2]) || node->src[4])
    return Rejected("F32 D64 attention requires Q/K/V and optional F32 mask, without sinks");
  const auto* q = node->src[0];
  const auto* k = node->src[1];
  const auto* v = node->src[2];
  const auto* mask = node->src[3];
  if (mask && !Bound(mask)) return Rejected("F32 D64 attention mask is unbound");
  for (const auto* t : {node, q, k, v, mask}) {
    if (!t) continue;
    if (!IsF32(t) || !AllSane({t}) || !AllCurrent({t}) || !Aligned(t, 4) || !ElementStrides(t) ||
        Span(t) > kInt32Max)
      return Rejected("F32 D64 attention requires current bounded whole-element F32 operands");
    for (int i = 0; i < GGML_MAX_DIMS; ++i)
      if (std::cmp_greater(t->ne[i], kInt32Max) || t->nb[i] > kInt32Max)
        return Rejected("F32 D64 attention exceeds integer stride domain");
  }
  if (!Packed(q) || !Packed(node) || !Aligned(q, 16) || !Aligned(node, 16) || q->ne[0] != 64 ||
      k->ne[0] != 64 || v->ne[0] != 64 || v->ne[1] != k->ne[1] || v->ne[2] != k->ne[2] ||
      q->ne[2] <= 0 || k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0 || q->ne[3] != 1 ||
      k->ne[3] != 1 || v->ne[3] != 1 || node->ne[0] != 64 || node->ne[1] != q->ne[2] ||
      node->ne[2] != q->ne[1] || node->ne[3] != 1)
    return Rejected("F32 D64 attention requires D=64 Q/K/V with compatible GQA heads");
  if (mask &&
      (mask->ne[0] != k->ne[1] || mask->ne[1] != q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1))
    return Rejected("F32 D64 attention mask shape must be [nk, nq, 1, 1]");
  const float scale = ParamF32(node, 0);
  if (!std::isfinite(scale) || scale <= 0.0F || ParamF32(node, 1) != 0 || ParamF32(node, 2) != 0 ||
      node->op_params[4] != 0)
    return Rejected("F32 D64 attention has no ALiBi, softcap or sparse bound");
  for (const auto* t : {q, k, v, mask})
    if (t && !Disjoint(node, t, false)) return Rejected("attention output overlaps an input");
  return {};
}

std::expected<void, KernelFailure> CheckAttentionF16KvD64(const ggml_tensor* node) {
  using namespace detail;
  if (!Bound(node) || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node->src[0]) ||
      !Bound(node->src[1]) || !Bound(node->src[2]) || node->src[3] || node->src[4])
    return Rejected("F16-KV D64 attention requires F32 Q, F16 K/V, without mask or sinks");
  const auto* q = node->src[0];
  const auto* k = node->src[1];
  const auto* v = node->src[2];
  if (!IsF32(node) || !IsF32(q) || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16)
    return Rejected("F16-KV D64 attention requires F32 Q/output and F16 K/V");
  for (const auto* t : {node, q, k, v}) {
    if (!AllSane({t}) || !AllCurrent({t}) || !Packed(t) || !Aligned(t, 16) || Span(t) > kInt32Max)
      return Rejected("F16-KV D64 attention requires packed 16-byte aligned bounded operands");
  }
  if (q->ne[0] != 64 || q->ne[1] != 1 || k->ne[0] != 64 || v->ne[0] != 64 || k->ne[1] <= 0 ||
      v->ne[1] != k->ne[1] || v->ne[2] != k->ne[2] || q->ne[2] <= 0 || q->ne[2] > 32 ||
      k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0 || q->ne[3] != 1 || k->ne[3] != 1 ||
      v->ne[3] != 1 || node->ne[0] != 64 || node->ne[1] != q->ne[2] || node->ne[2] != 1 ||
      node->ne[3] != 1)
    return Rejected("F16-KV D64 attention requires single-query D=64 Q/K/V with <=32 heads");
  const float scale = ParamF32(node, 0);
  if (!std::isfinite(scale) || scale <= 0.0F || ParamF32(node, 1) != 0 || ParamF32(node, 2) != 0 ||
      node->op_params[4] != 0)
    return Rejected("F16-KV D64 attention has no ALiBi, softcap or sparse bound");
  for (const auto* t : {q, k, v})
    if (!Disjoint(node, t, false)) return Rejected("attention output overlaps an input");
  return {};
}

std::expected<void, KernelFailure> CheckAttentionTf32(const ggml_tensor* node) {
  return CheckAttentionTf32(node, nullptr);
}

std::expected<void, KernelFailure> CheckAttentionTf32(const ggml_tensor* node,
                                                      const ggml_tensor* bf16_out) {
  using namespace detail;
  if (!Bound(node) || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node->src[0]) ||
      !Bound(node->src[1]) || !Bound(node->src[2]) || node->src[4])
    return Rejected("TF32 attention requires Q/K/V and optional F32 mask, without sinks");
  const auto* q = node->src[0];
  const auto* k = node->src[1];
  const auto* v = node->src[2];
  const auto* mask = node->src[3];
  if (mask && !Bound(mask)) return Rejected("TF32 attention mask is unbound");
  for (const auto* t : {node, q, k, v, mask}) {
    if (!t) continue;
    if (!IsF32(t) || !AllSane({t}) || !AllCurrent({t}) || !Aligned(t, 4) || !ElementStrides(t) ||
        Span(t) > kInt32Max)
      return Rejected("TF32 attention requires current bounded whole-element F32 operands");
    for (int i = 0; i < GGML_MAX_DIMS; ++i)
      if (std::cmp_greater(t->ne[i], kInt32Max) || t->nb[i] > kInt32Max)
        return Rejected("TF32 attention exceeds integer stride domain");
  }
  const auto d = q->ne[0];
  const bool supported_d = d >= 64 && d <= 128 && (d % 8) == 0;
  if (!supported_d || !Packed(q) || !Packed(node) || !Aligned(q, 16) || !Aligned(node, 16) ||
      k->ne[0] != d || v->ne[0] != d || v->ne[1] != k->ne[1] || v->ne[2] != k->ne[2] ||
      q->ne[2] <= 0 || k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0 || q->ne[3] <= 0 ||
      k->ne[3] != q->ne[3] || v->ne[3] != q->ne[3] || node->ne[0] != d || node->ne[1] != q->ne[2] ||
      node->ne[2] != q->ne[1] || node->ne[3] != q->ne[3])
    return Rejected("TF32 attention requires supported D and compatible MHA/GQA shapes");
  if (mask && (mask->ne[0] != k->ne[1] || mask->ne[1] != q->ne[1] || mask->ne[2] != 1 ||
               (mask->ne[3] != 1 && mask->ne[3] != q->ne[3])))
    return Rejected("TF32 attention mask shape must be [nk, nq, 1, 1|batch]");
  const float scale = ParamF32(node, 0);
  if (!std::isfinite(scale) || scale <= 0.0F || ParamF32(node, 1) != 0 || ParamF32(node, 2) != 0 ||
      node->op_params[4] != 0)
    return Rejected("TF32 attention has no ALiBi, softcap or sparse bound");
  const auto* out_t = bf16_out != nullptr ? bf16_out : node;
  if (bf16_out != nullptr) {
    if (!Bound(bf16_out) || bf16_out->type != GGML_TYPE_BF16 || !Packed(bf16_out) ||
        !Aligned(bf16_out, 8) || !AllSane({bf16_out}) || !AllCurrent({bf16_out}) ||
        ggml_nelements(bf16_out) != ggml_nelements(node))
      return Rejected("TF32 attention fused BF16 output must be packed aligned BF16 of same size");
    const ggml_tensor* b_in = bf16_out->src[0];
    while (b_in != nullptr && b_in->op == GGML_OP_RESHAPE && b_in->view_src != nullptr)
      b_in = b_in->view_src;
    if (b_in != node) return Rejected("TF32 attention fused BF16 output must consume attention");
  }
  for (const auto* t : {q, k, v, mask})
    if (t && !Disjoint(out_t, t, false)) return Rejected("attention output overlaps an input");
  return {};
}
}  // namespace llmp::kernels::ggml
