// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/conv2d_tiled.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
std::expected<Conv2dTilePlan, KernelFailure> CheckConv2dTiledF32(const ggml_tensor* node,
                                                                 std::uint64_t budget) {
  if (node == nullptr || node->op != GGML_OP_CONV_2D || node->src[0] == nullptr ||
      node->src[1] == nullptr)
    return detail::Rejected("tiled convolution requires valid conv2d operands");
  const auto* w = node->src[0];
  const auto* x = node->src[1];
  const auto* bias = node->src[2];
  const bool bf16_w = w->type == GGML_TYPE_BF16;
  const bool bf16_b = bias != nullptr && bias->type == GGML_TYPE_BF16;
  const auto round = [](std::uint64_t n) { return (n + 255) & ~std::uint64_t{255}; };
  if (bf16_w || bf16_b) {
    if ((w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) || !ggml_is_contiguous(w) ||
        x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(node) || !detail::Bound(node) || !detail::Bound(w) ||
        !detail::Bound(x) || !detail::AllSane({node, w, x}) || detail::AnyEmpty({node, w, x}) ||
        !detail::AllCurrent({node, w, x}) || !detail::Aligned(w, ggml_type_size(w->type)) ||
        !detail::Aligned(x, sizeof(float)) || !detail::Aligned(node, sizeof(float)) ||
        !detail::Disjoint(node, w, false) || !detail::Disjoint(node, x, false))
      return detail::Rejected("tiled BF16 convolution requires contiguous F32/BF16 operands");
    const auto* p = node->op_params;
    if (w->ne[0] != 3 || w->ne[1] != 3 || p[0] != 1 || p[1] != 1 || p[2] != 1 || p[3] != 1 ||
        p[4] != 1 || p[5] != 1 ||
        !std::ranges::all_of(std::span(node->op_params).subspan(6),
                             [](auto v) { return v == 0; }) ||
        x->ne[2] != w->ne[2] || node->ne[0] != x->ne[0] || node->ne[1] != x->ne[1] ||
        node->ne[2] != w->ne[3] || node->ne[3] != x->ne[3])
      return detail::Rejected("tiled BF16 convolution requires 3x3, stride/dilation1, padding1");
    if (bias != nullptr &&
        ((bias->type != GGML_TYPE_F32 && bias->type != GGML_TYPE_BF16) ||
         !ggml_is_contiguous(bias) || ggml_nelements(bias) != node->ne[2] || !detail::Bound(bias) ||
         !detail::AllSane({bias}) || detail::AnyEmpty({bias}) || !detail::AllCurrent({bias}) ||
         !detail::Aligned(bias, ggml_type_size(bias->type)) ||
         !detail::Disjoint(node, bias, false)))
      return detail::Rejected("tiled convolution bias is not F32/BF16 [Co] apart from output");
    const auto ci = static_cast<std::uint64_t>(w->ne[2]);
    const auto co = static_cast<std::uint64_t>(w->ne[3]);
    const auto width = static_cast<std::uint64_t>(node->ne[0]);
    const auto height = static_cast<std::uint64_t>(node->ne[1]);
    if (ci < 16 || (ci % 16) != 0 || width < 2 || (width % 2) != 0 || co == 0 || height == 0 ||
        node->ne[3] <= 0 || ci > static_cast<std::uint64_t>(INT32_MAX) / 9 || co > INT32_MAX ||
        width > INT32_MAX || height > INT32_MAX)
      return detail::Rejected("tiled BF16 convolution shape unsupported by implicit kernel");
    const std::uint64_t w_krsc_bytes = round(co * ci * 9ULL * sizeof(std::uint16_t));
    budget = std::min(budget, kConv2dTileBudget);
    if (w_krsc_bytes > budget)
      return detail::Rejected("tiled BF16 convolution weight scratch exceeds tile budget");
    const auto batches = static_cast<std::uint64_t>(node->ne[3]);
    return Conv2dTilePlan{.rows = height,
                          .columns_bytes = 0,
                          .product_bytes = 0,
                          .scratch = w_krsc_bytes,
                          .stripes = batches,
                          .launches = 1 + batches};
  }
  if (auto valid = CheckConv2dF32(node); !valid) return std::unexpected(valid.error());
  if (w->ne[0] != 3 || w->ne[1] != 3 || node->op_params[2] != 1 || node->op_params[3] != 1)
    return detail::Rejected("tiled F32 convolution requires 3x3, stride/dilation1, padding1");
  // Its bias, where lowered with one (a third source): an F32 [Co].
  if (bias != nullptr && (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
                          ggml_nelements(bias) != node->ne[2] || !detail::AllSane({bias}) ||
                          !detail::Disjoint(node, bias, false)))
    return detail::Rejected("tiled convolution bias is not an F32 [Co] apart from its output");
  // Pinned im2col casts IC*KH*KW to int before choosing its block width.
  // cuBLAS also takes K/M/N as int. The common spatial check bounds all
  // original byte spans before these derived products are formed.
  const auto k = static_cast<std::uint64_t>(w->ne[2]) * 9;
  const auto width = static_cast<std::uint64_t>(node->ne[0]);
  const auto height = static_cast<std::uint64_t>(node->ne[1]);
  const auto channels = static_cast<std::uint64_t>(node->ne[2]);
  if (k > static_cast<std::uint64_t>(INT32_MAX) || channels > INT32_MAX || height > INT32_MAX ||
      width > INT32_MAX)
    return detail::Rejected("tiled convolution exceeds im2col/cuBLAS integer operands");
  const auto bytes = [&](std::uint64_t rows) {
    // All operands are bounded by the validated spatial spans; even the
    // expanded nine-tap columns fit uint64_t. Rounding is included per draw.
    return round(4 * width * rows * k) + (2 * round(4 * width * rows * channels));
  };
  budget = std::min(budget, kConv2dTileBudget);
  if (bytes(1) > budget) return detail::Rejected("one convolution row exceeds paid tile workspace");
  std::uint64_t lo = 1;
  std::uint64_t hi = std::min(height, static_cast<std::uint64_t>(INT32_MAX) / width);
  while (lo < hi) {
    const auto mid = lo + ((hi - lo + 1) / 2);
    if (bytes(mid) <= budget)
      lo = mid;
    else
      hi = mid - 1;
  }
  const auto stripes = ((height + lo - 1) / lo) * static_cast<std::uint64_t>(node->ne[3]);
  // Every stripe queues im2col, one product, a packed transpose and a
  // pitched copy; the bias, where it has one, in the scatter.
  if (stripes > UINT64_MAX / 4) return detail::Rejected("tiled convolution launch count overflow");
  return Conv2dTilePlan{.rows = lo,
                        .columns_bytes = round(4 * width * lo * k),
                        .product_bytes = round(4 * width * lo * channels),
                        .scratch = bytes(lo),
                        .stripes = stripes,
                        .launches = stripes * 4};
}
}  // namespace llmp::kernels::ggml
