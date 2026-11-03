// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/qhead.h"

#include <cmath>
#include <cstddef>
#include <expected>

#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {

namespace {
// Root allocation capacity is proved by lowering. Every view must additionally
// fit its immediate parent and retain the current address before submission.
bool Backed(const ggml_tensor* t) {
  for (; t != nullptr; t = t->view_src) {
    const auto extent = detail::Extent(t);
    if (!detail::Bound(t) || !extent) return false;
    if (t->view_src != nullptr) {
      const auto parent = detail::Extent(t->view_src);
      const auto address = reinterpret_cast<std::uintptr_t>(t->view_src->data);
      if (!detail::Bound(t->view_src) || !parent || t->view_offs > *parent ||
          *extent > *parent - t->view_offs || address > UINT64_MAX - t->view_offs ||
          reinterpret_cast<std::uintptr_t>(t->data) != address + t->view_offs)
        return false;
    }
  }
  return true;
}
}  // namespace

bool Dsv4QHeadLegacy(std::uint64_t width, std::uint64_t heads, std::uint64_t rows,
                     const Dsv4QHeadParams& p) {
  constexpr std::uint64_t kLegacyBlockThreads = 256;
  constexpr std::uint64_t kLegacyElementsPerThread = 2;
  constexpr std::uint64_t kLegacyWidth = kLegacyBlockThreads * kLegacyElementsPerThread;
  constexpr std::uint32_t kLegacyRotary = 64;
  return width % kLegacyBlockThreads == 0 && width == kLegacyWidth && heads == 64 && rows >= 16 &&
         rows <= 8192 && p.dims == kLegacyRotary && std::uint64_t{p.offset} + p.dims == width;
}

bool Dsv4QHeadShape(std::uint64_t width, std::uint64_t heads, std::uint64_t rows,
                    const Dsv4QHeadParams& p) {
  constexpr std::uint64_t max = INT64_MAX / sizeof(float);
  if (width == 0 || heads == 0 || rows == 0 || width > max / heads || width * heads > max / rows ||
      p.dims == 0 || p.dims > INT32_MAX || p.dims % 2 != 0 || p.offset % 2 != 0 ||
      std::uint64_t{p.offset} + p.dims != width)
    return false;
  if (!std::isfinite(p.eps) || p.eps < 0 || p.original_context < 0 || !std::isfinite(p.base) ||
      p.base <= 0 || !std::isfinite(p.scale) || p.scale <= 0 || !std::isfinite(p.extension) ||
      p.extension < 0 || !std::isfinite(p.attention) || !std::isfinite(p.beta_fast) ||
      !std::isfinite(p.beta_slow)) {
    return false;
  }
  return p.extension == 0 ||
         (p.original_context > 0 && p.beta_fast > 0 && p.beta_slow > 0 && p.base != 1);
}

bool Dsv4QHeadFits(const ggml_tensor* x, const ggml_tensor* positions, const Dsv4QHeadParams& p) {
  return detail::IsF32(x) && positions != nullptr && positions->type == GGML_TYPE_I32 &&
         x->ne[0] > 0 && x->ne[1] > 0 && x->ne[2] > 0 && x->ne[3] == 1 &&
         Dsv4QHeadShape(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                        static_cast<std::uint64_t>(x->ne[2]), p) &&
         positions->ne[0] == x->ne[2] && positions->ne[1] == 1 && positions->ne[2] == 1 &&
         positions->ne[3] == 1 && detail::Packed(x) && detail::Packed(positions);
}

std::expected<void, KernelFailure> CheckDsv4QHead(const ggml_tensor* node) {
  if (LlmpOpOf(node) != LlmpOp::kDsv4QHead || !detail::Bound(node) ||
      !detail::Bound(node->src[0]) || !detail::Bound(node->src[1])) {
    return detail::Rejected("not a bound RMS/RoPE Q-head node");
  }
  for (std::size_t i = 2; i < GGML_MAX_SRC; ++i) {
    if (node->src[i] != nullptr) {
      return detail::Rejected("RMS/RoPE Q-head takes only Q and positions");
    }
  }
  const auto* x = node->src[0];
  const auto* positions = node->src[1];
  if (!Dsv4QHeadFits(x, positions, Dsv4QHeadParamsOf(node)) ||
      (!detail::IsF32(node) &&
       (node->type != GGML_TYPE_F16 ||
        !Dsv4QHeadLegacy(static_cast<std::uint64_t>(x->ne[0]), static_cast<std::uint64_t>(x->ne[1]),
                         static_cast<std::uint64_t>(x->ne[2]), Dsv4QHeadParamsOf(node)))) ||
      !ggml_are_same_shape(node, x) || !detail::Packed(node) ||
      !detail::AllSane({node, x, positions}) || !Backed(node) || !Backed(x) || !Backed(positions) ||
      !detail::Aligned(node, sizeof(float)) || !detail::Aligned(x, alignof(float)) ||
      !detail::Aligned(positions, alignof(std::int32_t)) || !detail::Disjoint(node, x, false) ||
      !detail::Disjoint(node, positions, false)) {
    return detail::Rejected("RMS/RoPE Q-head requires bounded contiguous disjoint F32 outputs");
  }
  return {};
}

}  // namespace llmp::kernels::ggml
