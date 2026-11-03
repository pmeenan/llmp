// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/outa.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>

#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {

bool Dsv4OutAWeightType(ggml_type type) {
  return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
         type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
         type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_IQ4_NL;
}

bool Dsv4OutAShape(std::uint64_t per, std::uint64_t o_rank, std::uint64_t groups,
                   std::uint64_t head_dim, std::uint64_t heads, std::uint64_t rows,
                   const Dsv4OutAParams& p) {
  if (per == 0 || o_rank == 0 || groups == 0 || head_dim == 0 || heads == 0 ||
      head_dim > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
      per > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
      rows < static_cast<std::uint64_t>(kDsv4OutAMinRows) ||
      rows > static_cast<std::uint64_t>(kDsv4OutAMaxRows)) {
    return false;
  }
  if (per % head_dim != 0 || heads != (per / head_dim) * groups) {
    return false;
  }
  if (p.dims == 0 || p.dims > head_dim || p.dims % 2 != 0 || p.offset != head_dim - p.dims) {
    return false;
  }
  constexpr std::uint64_t max_elems = static_cast<std::uint64_t>(INT64_MAX) / sizeof(float);
  if (per > max_elems / o_rank || per * o_rank > max_elems / groups) {
    return false;
  }
  if (head_dim > max_elems / heads || head_dim * heads > max_elems / rows) {
    return false;
  }
  const auto padded_rows =
      static_cast<std::uint64_t>(Dsv4OutARows(static_cast<std::int64_t>(rows)));
  if (o_rank > max_elems / groups || o_rank * groups > max_elems / padded_rows) {
    return false;
  }
  if (o_rank * groups * padded_rows > static_cast<std::uint64_t>(INT32_MAX)) {
    return false;
  }
  if (p.original_context < 0 || !std::isfinite(p.base) || p.base <= 0 || !std::isfinite(p.scale) ||
      p.scale <= 0 || !std::isfinite(p.extension) || p.extension < 0 ||
      !std::isfinite(p.attention) || !std::isfinite(p.beta_fast) || !std::isfinite(p.beta_slow)) {
    return false;
  }
  return p.extension == 0 ||
         (p.original_context > 0 && p.beta_fast > 0 && p.beta_slow > 0 && p.base != 1);
}

bool Dsv4OutALegacyShape(std::uint64_t per, std::uint64_t o_rank, std::uint64_t groups,
                         std::uint64_t head_dim, std::uint64_t heads, std::uint64_t rows,
                         const Dsv4OutAParams& p) {
  constexpr std::uint64_t kLegacyBlockElements = 32;
  constexpr std::uint64_t kLegacyPer = 128 * kLegacyBlockElements;
  constexpr std::uint64_t kLegacyRank = 8 * 128;
  constexpr std::uint64_t kLegacyGroups = 8;
  constexpr std::uint64_t kLegacyHeadDim = 16 * kLegacyBlockElements;
  constexpr std::uint32_t kLegacyRotary = 2 * kLegacyBlockElements;
  return per % kLegacyBlockElements == 0 && per == kLegacyPer && o_rank == kLegacyRank &&
         groups == kLegacyGroups && head_dim == kLegacyHeadDim &&
         heads * head_dim == groups * per && p.dims == kLegacyRotary &&
         p.offset + p.dims == head_dim && Dsv4OutAShape(per, o_rank, groups, head_dim, heads, rows, p);
}

bool Dsv4OutALegacy(const ggml_tensor* w, const ggml_tensor* x, const ggml_tensor* pos,
                    const Dsv4OutAParams& p) {
  return w != nullptr && x != nullptr && pos != nullptr && w->type == GGML_TYPE_Q8_0 &&
         w->ne[0] > 0 && w->ne[1] > 0 && w->ne[2] > 0 && w->ne[3] == 1 && x->ne[0] > 0 &&
         x->ne[1] > 0 && x->ne[2] > 0 && detail::Aligned(x, 16) && Dsv4OutAFits(w, x, pos, p) &&
         Dsv4OutALegacyShape(static_cast<std::uint64_t>(w->ne[0]),
                             static_cast<std::uint64_t>(w->ne[1]),
                             static_cast<std::uint64_t>(w->ne[2]),
                             static_cast<std::uint64_t>(x->ne[0]),
                             static_cast<std::uint64_t>(x->ne[1]),
                             static_cast<std::uint64_t>(x->ne[2]), p);
}

bool Dsv4OutAFits(const ggml_tensor* w, const ggml_tensor* x, const ggml_tensor* pos,
                  const Dsv4OutAParams& p) {
  if (w == nullptr || x == nullptr || pos == nullptr || !Dsv4OutAWeightType(w->type) ||
      !detail::IsF32(x) || pos->type != GGML_TYPE_I32) {
    return false;
  }
  if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16 &&
      w->ne[0] % 32 != 0) {
    return false;
  }
  if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] != 1 || x->ne[0] <= 0 ||
      x->ne[1] <= 0 || x->ne[2] <= 0 || x->ne[3] != 1 || pos->ne[0] != x->ne[2] ||
      pos->ne[1] != 1 || pos->ne[2] != 1 || pos->ne[3] != 1 || !detail::Packed(w) ||
      !detail::Packed(x) || !detail::Packed(pos)) {
    return false;
  }
  return Dsv4OutAShape(static_cast<std::uint64_t>(w->ne[0]), static_cast<std::uint64_t>(w->ne[1]),
                       static_cast<std::uint64_t>(w->ne[2]), static_cast<std::uint64_t>(x->ne[0]),
                       static_cast<std::uint64_t>(x->ne[1]), static_cast<std::uint64_t>(x->ne[2]),
                       p);
}

std::expected<void, KernelFailure> CheckDsv4OutA(const ggml_tensor* node) {
  if (LlmpOpOf(node) != LlmpOp::kDsv4OutA || !detail::Bound(node) || !detail::Bound(node->src[0]) ||
      !detail::Bound(node->src[1]) || !detail::Bound(node->src[2])) {
    return detail::Rejected("not a bound DeepSeek output-A node");
  }
  for (std::size_t i = 3; i < GGML_MAX_SRC; ++i) {
    if (node->src[i] != nullptr) {
      return detail::Rejected("DeepSeek output-A takes only weights, heads and positions");
    }
  }
  const auto* w = node->src[0];
  const auto* x = node->src[1];
  const auto* pos = node->src[2];
  const auto p = Dsv4OutAParamsOf(node);
  if (!Dsv4OutAFits(w, x, pos, p) || !detail::IsF32(node) || node->ne[0] != w->ne[1] * w->ne[2] ||
      node->ne[1] != Dsv4OutARows(x->ne[2]) || node->ne[2] != 1 || node->ne[3] != 1 ||
      !detail::Packed(node) || !detail::AllSane({node, w, x, pos}) ||
      !detail::AllCurrent({node, w, x, pos})) {
    return detail::Rejected("DeepSeek output-A requires bounded packed disjoint F32 output");
  }
  const std::size_t w_align =
      (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_Q4_1 || w->type == GGML_TYPE_Q5_1) ? 4 : 2;
  if (!detail::Aligned(node, 4) || !detail::Aligned(w, w_align) || !detail::Aligned(x, 4) ||
      !detail::Aligned(pos, alignof(std::int32_t)) || !detail::Disjoint(node, w, false) ||
      !detail::Disjoint(node, x, false) || !detail::Disjoint(node, pos, false)) {
    return detail::Rejected("DeepSeek output-A requires bounded packed disjoint F32 output");
  }
  return {};
}

}  // namespace llmp::kernels::ggml
