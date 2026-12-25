// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/sinkhorn_corridor.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <utility>

#include "ggml.h"
#include "kernels/device/mxfp8_cutlass.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {

namespace {

constexpr std::uint64_t kAlignBytes = 256;

std::optional<std::uint64_t> Round256(std::uint64_t bytes) {
  if (bytes > std::numeric_limits<std::uint64_t>::max() - (kAlignBytes - 1)) {
    return std::nullopt;
  }
  return ((bytes + kAlignBytes - 1) / kAlignBytes) * kAlignBytes;
}

bool Backed(const ggml_tensor* t) {
  for (; t != nullptr; t = t->view_src) {
    const auto extent = detail::Extent(t);
    if (!detail::Bound(t) || !extent) return false;
    if (t->view_src != nullptr) {
      const auto parent = detail::Extent(t->view_src);
      const auto address = reinterpret_cast<std::uintptr_t>(t->view_src->data);
      if (!detail::Bound(t->view_src) || !parent || t->view_offs > *parent ||
          *extent > *parent - t->view_offs || address > UINT64_MAX - t->view_offs ||
          reinterpret_cast<std::uintptr_t>(t->data) != address + t->view_offs) {
        return false;
      }
    }
  }
  return true;
}

bool StridedF32MatrixOr3D(const ggml_tensor* t, std::int64_t ne0, std::int64_t ne1,
                          std::int64_t ne2) {
  return detail::IsF32(t) && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 &&
         t->ne[3] == 1 && t->nb[0] == sizeof(float) && detail::ElementStrides(t) &&
         t->nb[1] >= static_cast<std::size_t>(ne0) * sizeof(float) &&
         (ne2 == 1 || t->nb[2] >= t->nb[1] * static_cast<std::size_t>(ne1));
}

}  // namespace

std::optional<SinkhornCorridorLayout> SinkhornCorridorShape(
    std::uint64_t width, std::uint64_t streams, std::uint64_t rows, bool has_post, bool f16_normed,
    bool dual_normed, bool bf16_h_out, std::uint32_t mxfp8_normed, bool shifted) {
  if (shifted && (has_post || f16_normed || dual_normed || mxfp8_normed != 0)) return std::nullopt;
  constexpr std::uint64_t kMaxF32Elems =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / sizeof(float);
  const std::uint32_t max_mxfp8 = dual_normed ? 4U : 2U;
  if (width == 0 || streams != kSinkhornCorridorStreams || rows == 0 ||
      (f16_normed && dual_normed) || (!has_post && bf16_h_out) || mxfp8_normed > max_mxfp8 ||
      (mxfp8_normed != 0U && (width % 128ULL) != 0ULL) ||
      width > static_cast<std::uint64_t>(detail::kInt32Max) / streams ||
      rows > static_cast<std::uint64_t>(detail::kInt32Max)) {
    return std::nullopt;
  }
  std::uint64_t flat = 0;
  std::uint64_t norm_elems = 0;
  if (__builtin_mul_overflow(width, streams, &flat) ||
      flat > static_cast<std::uint64_t>(detail::kInt32Max) || flat > kMaxF32Elems / rows ||
      __builtin_mul_overflow(width, rows, &norm_elems)) {
    return std::nullopt;
  }
  const std::uint64_t mixes = kSinkhornCorridorMixes;
  std::uint64_t h_aligned = 0;
  if (has_post) {
    const std::uint64_t h_elem_bytes = bf16_h_out ? sizeof(std::uint16_t) : sizeof(float);
    const auto rounded = Round256(flat * rows * h_elem_bytes);
    if (!rounded) return std::nullopt;
    h_aligned = *rounded;
  }
  const bool replace_primary = mxfp8_normed == 1U;
  const bool replace_dual_f16 = dual_normed && mxfp8_normed == 3U;
  const bool mxfp8_replace = replace_primary || replace_dual_f16;
  const bool mxfp8_additive = mxfp8_normed == 2U || mxfp8_normed == 4U;
  const std::uint64_t norm_elem_bytes = f16_normed ? sizeof(std::uint16_t) : sizeof(float);
  const auto normed_aligned =
      replace_primary ? std::optional<std::uint64_t>{0} : Round256(norm_elems * norm_elem_bytes);
  const auto normed_f16_aligned = (dual_normed && !replace_dual_f16)
                                      ? Round256(norm_elems * sizeof(std::uint16_t))
                                      : std::optional<std::uint64_t>{0};
  const device::mxfp8::RowsLayout mxfp8_rows{.k = width, .rows = rows};
  const auto normed_mxfp8_aligned =
      mxfp8_normed != 0U ? Round256(mxfp8_rows.bytes()) : std::optional<std::uint64_t>{0};
  const auto post_aligned = Round256(streams * rows * sizeof(float));
  const auto comb_aligned = Round256(streams * streams * rows * sizeof(float));
  if (!normed_aligned || !normed_f16_aligned || !normed_mxfp8_aligned || !post_aligned ||
      !comb_aligned) {
    return std::nullopt;
  }
  const std::uint64_t normed_off = h_aligned;
  std::uint64_t normed_f16_off = 0;
  std::uint64_t normed_mxfp8_off = 0;
  std::uint64_t normed_mxfp8_scales_off = 0;
  std::uint64_t cursor = 0;
  std::uint64_t post_off = 0;
  std::uint64_t comb_off = 0;
  std::uint64_t total = 0;
  if (__builtin_add_overflow(normed_off, *normed_aligned, &cursor)) {
    return std::nullopt;
  }
  if (dual_normed && !replace_dual_f16) {
    normed_f16_off = cursor;
    if (__builtin_add_overflow(normed_f16_off, *normed_f16_aligned, &cursor)) {
      return std::nullopt;
    }
  }
  if (mxfp8_normed != 0U) {
    normed_mxfp8_off = cursor;
    if (__builtin_add_overflow(normed_mxfp8_off, mxfp8_rows.scales(), &normed_mxfp8_scales_off) ||
        __builtin_add_overflow(normed_mxfp8_off, *normed_mxfp8_aligned, &cursor)) {
      return std::nullopt;
    }
  }
  post_off = cursor;
  if (__builtin_add_overflow(post_off, *post_aligned, &comb_off) ||
      __builtin_add_overflow(comb_off, *comb_aligned, &total) ||
      (shifted && __builtin_add_overflow(total, *post_aligned, &total)) ||
      total > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
      total / sizeof(float) > static_cast<std::uint64_t>(detail::kInt32Max)) {
    return std::nullopt;
  }
  return SinkhornCorridorLayout{.width = width,
                                .streams = streams,
                                .mixes = mixes,
                                .rows = rows,
                                .has_post = has_post,
                                .f16_normed = f16_normed,
                                .dual_normed = dual_normed,
                                .bf16_h_out = bf16_h_out,
                                .mxfp8_normed = mxfp8_replace,
                                .dual_mxfp8_normed = mxfp8_additive,
                                .h_off = 0,
                                .normed_off = normed_off,
                                .normed_f16_off = normed_f16_off,
                                .normed_mxfp8_off = normed_mxfp8_off,
                                .normed_mxfp8_scales_off = normed_mxfp8_scales_off,
                                .post_off = post_off,
                                .comb_off = comb_off,
                                .next_pre_off = shifted ? total - *post_aligned : 0,
                                .output_bytes = total};
}

bool SinkhornCorridorWeightType(ggml_type type) {
  return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

ggml_tensor* SinkhornCorridorInitCompact(ggml_context* context, ggml_tensor* x, ggml_tensor* fn,
                                         ggml_tensor* scale, ggml_tensor* base, ggml_tensor* norm,
                                         const SinkhornCorridorParams& params) {
  const std::uint32_t max_mxfp8 = params.f16_normed == 2U ? 4U : 2U;
  if (params.bf16_h_out != 0U || params.f16_normed > 2U || params.mxfp8_normed > max_mxfp8) {
    return nullptr;
  }
  ggml_tensor* node = SinkhornCorridorInit(context, x, fn, scale, base, norm, params);
  if (node == nullptr || params.mxfp8_normed == 0U) {
    return node;
  }
  if (node->data != nullptr) {
    return nullptr;
  }
  const auto layout = SinkhornCorridorShape(
      static_cast<std::uint64_t>(x->ne[0]), params.streams, static_cast<std::uint64_t>(x->ne[2]),
      /*has_post=*/false, params.f16_normed == 1U, params.f16_normed == 2U, /*bf16_h_out=*/false,
      params.mxfp8_normed);
  if (!layout) {
    return nullptr;
  }
  node->ne[0] = static_cast<std::int64_t>(layout->output_bytes / sizeof(float));
  node->nb[1] = static_cast<std::size_t>(layout->output_bytes);
  node->nb[2] = static_cast<std::size_t>(layout->output_bytes);
  node->nb[3] = static_cast<std::size_t>(layout->output_bytes);
  return node;
}

ggml_tensor* SinkhornCorridorPostCompact(ggml_context* context, ggml_tensor* y,
                                         ggml_tensor* residual, ggml_tensor* post_in,
                                         ggml_tensor* comb_in, ggml_tensor* fn, ggml_tensor* scale,
                                         ggml_tensor* base, ggml_tensor* norm,
                                         const SinkhornCorridorParams& params, ggml_tensor* y_add) {
  const std::uint32_t max_mxfp8 = params.f16_normed == 2U ? 4U : 2U;
  if (params.bf16_h_out > 1U || params.f16_normed > 2U || params.mxfp8_normed > max_mxfp8) {
    return nullptr;
  }
  ggml_tensor* node = SinkhornCorridorPost(context, y, residual, post_in, comb_in, fn, scale, base,
                                           norm, params, y_add);
  if (node == nullptr || (params.bf16_h_out == 0U && params.mxfp8_normed == 0U)) {
    return node;
  }
  if (node->data != nullptr) {
    return nullptr;
  }
  const auto layout = SinkhornCorridorShape(
      static_cast<std::uint64_t>(residual->ne[0]), params.streams,
      static_cast<std::uint64_t>(residual->ne[2]), /*has_post=*/true, params.f16_normed == 1U,
      params.f16_normed == 2U, params.bf16_h_out == 1U, params.mxfp8_normed);
  if (!layout) {
    return nullptr;
  }
  node->ne[0] = static_cast<std::int64_t>(layout->output_bytes / sizeof(float));
  node->nb[1] = static_cast<std::size_t>(layout->output_bytes);
  node->nb[2] = static_cast<std::size_t>(layout->output_bytes);
  node->nb[3] = static_cast<std::size_t>(layout->output_bytes);
  return node;
}

std::expected<void, KernelFailure> CheckSinkhornCorridor(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kSinkhornCorridor || !detail::Bound(node)) {
    return detail::Rejected("not a bound Sinkhorn corridor node");
  }
  const auto params = SinkhornCorridorParamsOf(node);
  const bool has_post = params.has_post != 0U;
  const std::uint32_t max_mxfp8 = params.f16_normed == 2U ? 4U : 2U;
  if ((params.has_post != 0U && params.has_post != 1U) || params.f16_normed > 2U ||
      params.bf16_h_out > 1U || (!has_post && params.bf16_h_out != 0U) ||
      params.mxfp8_normed > max_mxfp8 || params.streams != kSinkhornCorridorStreams ||
      params.iterations == 0 || params.iterations > static_cast<std::uint32_t>(detail::kInt32Max) ||
      !std::isfinite(params.rms_eps) || params.rms_eps <= 0.0F || !std::isfinite(params.hc_eps) ||
      params.hc_eps < 0.0F) {
    return detail::Rejected(
        "Sinkhorn corridor parameters require 4 streams and finite positive eps");
  }
  const bool f16_normed = params.f16_normed == 1U;
  const bool dual_normed = params.f16_normed == 2U;
  const bool bf16_h_out = params.bf16_h_out == 1U;
  const bool has_y_add = has_post && node->src[8] != nullptr;
  const bool shifted = !has_post && node->src[5] != nullptr;
  int expected_src = shifted ? 6 : 5;
  if (has_y_add) {
    expected_src = 9;
  } else if (has_post) {
    expected_src = 8;
  }
  for (int i = 0; i < expected_src; ++i) {
    if (!detail::Bound(node->src[i])) {
      return detail::Rejected("unbound Sinkhorn corridor source operand");
    }
  }
  for (int i = expected_src; i < GGML_MAX_SRC; ++i) {
    if (node->src[i] != nullptr) {
      return detail::Rejected("unexpected extra source operand on Sinkhorn corridor");
    }
  }

  const ggml_tensor* x = has_post ? node->src[1] : node->src[0];
  const ggml_tensor* fn = has_post ? node->src[4] : node->src[1];
  const ggml_tensor* scale = has_post ? node->src[5] : node->src[2];
  const ggml_tensor* base = has_post ? node->src[6] : node->src[3];
  const ggml_tensor* norm = has_post ? node->src[7] : node->src[4];

  if (x->ne[0] <= 0 || x->ne[1] != kSinkhornCorridorStreams || x->ne[2] <= 0 || x->ne[3] != 1) {
    return detail::Rejected("Sinkhorn corridor expects 4-stream [W, 4, T] activations");
  }
  const auto width = static_cast<std::uint64_t>(x->ne[0]);
  const auto rows = static_cast<std::uint64_t>(x->ne[2]);
  const auto layout = SinkhornCorridorShape(width, params.streams, rows, has_post, f16_normed,
                                            dual_normed, bf16_h_out, params.mxfp8_normed, shifted);
  if (!layout) {
    return detail::Rejected("Sinkhorn corridor extents exceed addressable bounds");
  }
  const std::size_t node_align = params.mxfp8_normed != 0U ? 256U : sizeof(float);
  if (!detail::IsF32(node) || !detail::Packed(node) ||
      node->ne[0] != static_cast<std::int64_t>(layout->output_bytes / sizeof(float)) ||
      node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1 ||
      !detail::Aligned(node, node_align) || !Backed(node)) {
    return detail::Rejected("Sinkhorn corridor output must match packed aligned blob layout");
  }

  auto check_packed_f32 = [](const ggml_tensor* t, std::int64_t ne0, std::int64_t ne1,
                             std::int64_t ne2) {
    return detail::IsF32(t) && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 &&
           t->ne[3] == 1 && detail::Packed(t) && detail::Aligned(t, sizeof(float)) && Backed(t);
  };
  const auto w_i64 = static_cast<std::int64_t>(width);
  const auto r_i64 = static_cast<std::int64_t>(rows);
  const auto flat_i64 = static_cast<std::int64_t>(width * params.streams);
  const auto mix_i64 = static_cast<std::int64_t>(layout->mixes);

  if (shifted && (!check_packed_f32(node->src[5], 4, r_i64, 1) || fn->type != GGML_TYPE_F32))
    return detail::Rejected("shifted Sinkhorn requires packed previous mix and F32 projection");
  const bool x_ok = (detail::IsF32(x) || (has_post && x->type == GGML_TYPE_BF16)) &&
                    x->ne[0] == w_i64 && x->ne[1] == 4 && x->ne[2] == r_i64 && x->ne[3] == 1 &&
                    detail::Packed(x) && detail::Aligned(x, ggml_type_size(x->type)) && Backed(x);
  if (!x_ok || !SinkhornCorridorWeightType(fn->type) || fn->ne[0] != flat_i64 ||
      fn->ne[1] != mix_i64 || fn->ne[2] != 1 || fn->ne[3] != 1 || !detail::Packed(fn) ||
      !detail::Aligned(fn, ggml_type_size(fn->type)) || !Backed(fn) ||
      !check_packed_f32(scale, 3, 1, 1) || !check_packed_f32(base, mix_i64, 1, 1) ||
      !check_packed_f32(norm, w_i64, 1, 1)) {
    return detail::Rejected("Sinkhorn corridor operands do not match packed F32 / weight contract");
  }
  if (fn->type != GGML_TYPE_F32 &&
      static_cast<std::uint64_t>(fn->ne[0]) >
          (static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) /
           ggml_type_size(fn->type)) /
              static_cast<std::uint64_t>(fn->ne[1])) {
    return detail::Rejected("Sinkhorn corridor weight extent overflows signed byte offset");
  }

  if (has_post) {
    const ggml_tensor* y = node->src[0];
    const ggml_tensor* post_in = node->src[2];
    const ggml_tensor* comb_in = node->src[3];
    const auto y_shape_ok = [&](const ggml_tensor* t) {
      return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && t->ne[0] == w_i64 &&
             t->ne[1] == r_i64 && t->ne[2] == 1 && t->ne[3] == 1 && detail::Packed(t) &&
             detail::Aligned(t, ggml_type_size(t->type)) && Backed(t);
    };
    const bool y_ok = y_shape_ok(y) && (!has_y_add || y_shape_ok(node->src[8]));
    if (!y_ok || !StridedF32MatrixOr3D(post_in, 4, r_i64, 1) ||
        !StridedF32MatrixOr3D(comb_in, 4, 4, r_i64) || !detail::Aligned(post_in, sizeof(float)) ||
        !detail::Aligned(comb_in, sizeof(float)) || !Backed(post_in) || !Backed(comb_in)) {
      return detail::Rejected("Sinkhorn corridor post operands do not match shape/stride contract");
    }
  }

  if (params.mxfp8_normed != 0U) {
    const std::size_t x_align = ggml_type_size(x->type) * 4U;
    const std::size_t fn_align = ggml_type_size(fn->type) * 4U;
    if (!detail::Aligned(x, x_align) || !detail::Aligned(fn, fn_align) ||
        !detail::Aligned(norm, 16U)) {
      return detail::Rejected("Sinkhorn corridor MXFP8 mode requires vec4-aligned operands");
    }
    if (has_post) {
      const ggml_tensor* y = node->src[0];
      if (!detail::Aligned(y, ggml_type_size(y->type) * 4U) ||
          (has_y_add && !detail::Aligned(node->src[8], ggml_type_size(node->src[8]->type) * 4U))) {
        return detail::Rejected("Sinkhorn corridor MXFP8 mode requires vec4-aligned post inputs");
      }
    }
  }

  for (int i = 0; i < expected_src; ++i) {
    if (!detail::Disjoint(node, node->src[i], false)) {
      return detail::Rejected("Sinkhorn corridor output must not overlap input operands");
    }
  }
  return {};
}

}  // namespace llmp::kernels::ggml
