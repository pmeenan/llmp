// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/kv_fp8.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <numeric>
#include <vector>

#include "ggml.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

using detail::Aligned;
using detail::AlignedEverywhere;
using detail::AllCurrent;
using detail::AllSane;
using detail::AnyEmpty;
using detail::Bound;
using detail::Disjoint;
using detail::ElementStrides;
using detail::IsF32;
using detail::kInt32Max;
using detail::Overlap;
using detail::Packed;
using detail::ParamF32;
using detail::Rejected;
using detail::Span;

}  // namespace

std::expected<void, KernelFailure> CheckFlashAttnVecFp8(const ggml_tensor* node) {
  if (node != nullptr && node->src[5] != nullptr) {
    return Rejected("indexed KV rows are unsupported by FP8 vector flash attention");
  }
  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node)) {
    return Rejected("not a bound flash_attn_ext node");
  }
  if (IsMlaFp8Split(node)) {
    return Rejected("FP8 vector attention does not accept split-precision MLA state");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const ggml_tensor* sinks = node->src[4];
  if (!Bound(q) || !Bound(k) || !Bound(v) || !Bound(mask)) {
    return Rejected("FP8 attention over bound Q, K, V and mask");
  }
  if (sinks != nullptr && (!Bound(sinks) || !IsF32(sinks))) {
    return Rejected("FP8 attention with bound F32 sinks");
  }
  if (!IsF32(q) || !IsF32(node) || k->type != GGML_TYPE_I8 || v->type != GGML_TYPE_I8 ||
      mask->type != GGML_TYPE_F16) {
    return Rejected("FP8 attention takes F32 Q, E4M3 (I8) K and V, F16 mask, and writes F32");
  }
  if (AnyEmpty({node, q, k, v, mask}) || !AllSane({node, q, k, v, mask}) ||
      (sinks != nullptr && !AllSane({sinks}))) {
    return Rejected("FP8 attention over an empty or unmeasurable tensor");
  }
  const std::int64_t head = q->ne[0];
  if (head != 64 && head != 128 && head != 256 && head != 512) {
    return Rejected("FP8 vector attention supports head sizes 64, 128, 256 and 512");
  }
  if (k->ne[0] != head || v->ne[0] != head || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
      !ggml_are_same_shape(k, v) || q->ne[2] % k->ne[2] != 0 || node->ne[0] != head ||
      node->ne[1] != q->ne[2] || node->ne[2] != q->ne[1] || node->ne[3] != 1) {
    return Rejected("FP8 vector attention shapes do not follow from its operands");
  }
  if (sinks != nullptr && (sinks->ne[0] != q->ne[2] || ggml_nelements(sinks) != q->ne[2] ||
                           sinks->nb[0] != sizeof(float) || !Aligned(sinks, sizeof(float)))) {
    return Rejected("one F32 sink per query head");
  }
  if (k->ne[1] <= 0 || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 ||
      mask->ne[3] != 1 || !ggml_is_contiguous(mask)) {
    return Rejected("FP8 attention requires contiguous F16 mask covering KV cells and query rows");
  }
  const float scale = ParamF32(node, 0);
  const float softcap = ParamF32(node, 2);
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const bool cap_valid =
      softcap == 0.0F || (softcap > 0.0F && softcap < kInf && scale / softcap < kInf);
  if (!(scale > 0.0F) || !(scale < kInf) || ParamF32(node, 1) != 0.0F || !cap_valid ||
      node->op_params[3] != GGML_PREC_F32) {
    return Rejected(
        "FP8 attention requires positive finite scale, valid softcap, no ALiBi, F32 precision");
  }
  if (q->nb[0] != sizeof(float) || k->nb[0] != 1 || v->nb[0] != 1 || !Packed(node) ||
      !Aligned(q, 4) || !Aligned(k, 2) || !Aligned(v, 2) || !Aligned(mask, 2) ||
      !Aligned(node, 4) || q->nb[1] % sizeof(float) != 0 || q->nb[2] % sizeof(float) != 0 ||
      k->nb[1] % 2 != 0 || k->nb[2] % 2 != 0 || v->nb[1] % 2 != 0 || v->nb[2] % 2 != 0 ||
      q->ne[2] > 65535 || q->ne[1] > 65535 || static_cast<std::uint64_t>(k->ne[1]) > kInt32Max) {
    return Rejected("FP8 attention operand alignment, strides or extents unsupported");
  }
  if (!AllCurrent({node, q, k, v, mask}) || (sinks != nullptr && !AllCurrent({sinks}))) {
    return Rejected("FP8 attention operand is stale");
  }
  if (Overlap(node, q) || Overlap(node, k) || Overlap(node, v) || Overlap(node, mask) ||
      (sinks != nullptr && Overlap(node, sinks))) {
    return Rejected("FP8 attention output overlaps an operand");
  }
  return {};
}

std::expected<void, KernelFailure> CheckFlashAttnMlaFp8(const ggml_tensor* node) {
  if (node != nullptr && node->src[5] != nullptr) {
    return Rejected("indexed KV rows are unsupported by FP8 MLA flash attention");
  }
  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !Bound(node)) {
    return Rejected("not a bound flash_attn_ext node");
  }
  if (!IsMlaFp8Split(node)) {
    return Rejected("FP8 MLA attention requires explicit split-precision MLA layout");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  if (!Bound(q) || !Bound(k) || !Bound(v) || !Bound(mask) || node->src[4] != nullptr) {
    return Rejected("FP8 MLA attention requires bound Q, K, V, mask and no sinks");
  }
  if (!IsF32(q) || !IsF32(node) || k->type != GGML_TYPE_I8 || v->type != GGML_TYPE_I8 ||
      mask->type != GGML_TYPE_F16) {
    return Rejected("FP8 MLA attention takes F32 Q, E4M3 (I8) K/V, F16 mask, and writes F32");
  }
  if (AnyEmpty({node, q, k, v, mask}) || !AllSane({node, q, k, v, mask})) {
    return Rejected("FP8 MLA attention over an empty or unmeasurable tensor");
  }
  const bool shape_576 = q->ne[0] == 576 && k->ne[0] == 576 && v->ne[0] == 512;
  const bool shape_320 = q->ne[0] == 320 && k->ne[0] == 320 && v->ne[0] == 256;
  if (!shape_576 && !shape_320) {
    return Rejected("FP8 MLA attention supports D576/512 and D320/256");
  }
  if (q->ne[1] < 1 || q->ne[1] > 4 || k->ne[2] != 1 || v->ne[2] != 1 || q->ne[3] != 1 ||
      k->ne[3] != 1 || v->ne[3] != 1 || v->ne[1] != k->ne[1] || q->ne[2] <= 0 ||
      q->ne[2] > 65535 || k->ne[1] <= 0 || static_cast<std::uint64_t>(k->ne[1]) > kInt32Max ||
      node->ne[0] != v->ne[0] || node->ne[1] != q->ne[2] || node->ne[2] != q->ne[1] ||
      node->ne[3] != 1) {
    return Rejected("FP8 MLA attention shapes unsupported");
  }
  if (v->data != k->data || v->nb[0] != k->nb[0] || v->nb[1] != k->nb[1]) {
    return Rejected("FP8 MLA attention requires V to be a prefix view of K");
  }
  if (mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
      mask->nb[0] != sizeof(ggml_fp16_t) || !Aligned(mask, sizeof(ggml_fp16_t)) ||
      mask->nb[1] % sizeof(ggml_fp16_t) != 0) {
    return Rejected("FP8 MLA attention requires F16 mask covering KV cells and query rows");
  }
  const float scale = ParamF32(node, 0);
  if (!(scale > 0.0F) || !std::isfinite(scale) || ParamF32(node, 1) != 0.0F ||
      ParamF32(node, 2) != 0.0F || node->op_params[3] != GGML_PREC_F32 ||
      node->op_params[4] != 0) {
    return Rejected("FP8 MLA attention requires positive finite scale, no ALiBi/softcap/sparse");
  }
  const std::uint64_t expected_cell_bytes =
      MlaFp8CellBytes(static_cast<std::uint64_t>(v->ne[0]),
                      static_cast<std::uint64_t>(q->ne[0] - v->ne[0]));
  if (q->nb[0] != sizeof(float) || !Aligned(q, sizeof(float)) || q->nb[1] % sizeof(float) != 0 ||
      q->nb[2] % sizeof(float) != 0 || k->nb[0] != 1 || !Aligned(k, 16) ||
      k->nb[1] != expected_cell_bytes || !Packed(node) || !Aligned(node, 8)) {
    return Rejected("FP8 MLA attention operand alignment or split-precision stride unsupported");
  }
  if (k->view_src == nullptr) {
    return Rejected("FP8 MLA attention requires K to be a view over a split-precision cache");
  }
  const ggml_tensor* k_root = k->view_src;
  std::uint64_t k_offs = k->view_offs;
  while (k_root->view_src != nullptr) {
    if (k_offs > std::numeric_limits<std::uint64_t>::max() - k_root->view_offs) {
      return Rejected("FP8 MLA attention view offset overflow");
    }
    k_offs += k_root->view_offs;
    k_root = k_root->view_src;
  }
  const auto k_cells = static_cast<std::uint64_t>(k->ne[1]);
  if (k_root->type != GGML_TYPE_I8 || !ggml_is_contiguous(k_root) ||
      static_cast<std::uint64_t>(k_root->ne[0]) != expected_cell_bytes ||
      k_root->nb[1] != expected_cell_bytes || k_offs % expected_cell_bytes != 0 ||
      k_cells > std::numeric_limits<std::uint64_t>::max() / expected_cell_bytes ||
      k_offs > std::numeric_limits<std::uint64_t>::max() - (k_cells * expected_cell_bytes) ||
      k_offs + (k_cells * expected_cell_bytes) > ggml_nbytes(k_root)) {
    return Rejected("FP8 MLA attention backing cache does not cover full split-precision cells");
  }
  if (!AllCurrent({node, q, k, v, mask}) || Overlap(node, q) || Overlap(node, k) ||
      Overlap(node, mask)) {
    return Rejected("FP8 MLA attention operand stale or overlapping");
  }
  return {};
}

std::expected<void, KernelFailure> CheckSetRowsFp8(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_SET_ROWS || !Bound(node)) {
    return Rejected("not a bound set_rows node");
  }
  const ggml_tensor* values = node->src[0];
  const ggml_tensor* ids = node->src[1];
  if (!Bound(values) || !Bound(ids) || !IsF32(values) ||
      (ids->type != GGML_TYPE_I64 && ids->type != GGML_TYPE_I32) || node->type != GGML_TYPE_I8) {
    return Rejected("FP8 set_rows takes F32 values, I32/I64 ids, and writes E4M3 (I8)");
  }
  if (AnyEmpty({node, values, ids}) || !AllSane({node, values, ids})) {
    return Rejected("FP8 set_rows over an empty or unmeasurable tensor");
  }
  if (values->ne[0] != node->ne[0] || values->ne[2] != node->ne[2] ||
      values->ne[3] != node->ne[3] || ids->ne[0] != values->ne[1] || ids->ne[3] != 1 ||
      values->ne[2] % ids->ne[1] != 0 || values->ne[3] % ids->ne[2] != 0) {
    return Rejected("FP8 set_rows shapes disagree");
  }
  if (values->nb[0] != sizeof(float) || !ElementStrides(values) || !ElementStrides(ids) ||
      !Aligned(values, sizeof(float)) || !Aligned(ids, ggml_type_size(ids->type)) ||
      node->nb[0] != 1 || node->nb[1] != static_cast<std::size_t>(node->ne[0]) ||
      !AllCurrent({node, values, ids})) {
    return Rejected("FP8 set_rows strides, alignment or currency invalid");
  }
  if (Overlap(node, values) || Overlap(node, ids)) {
    return Rejected("FP8 set_rows destination overlaps an operand");
  }
  const std::uint64_t total = static_cast<std::uint64_t>(ggml_nelements(values));
  if (total == 0 || total > static_cast<std::uint64_t>(UINT32_MAX)) {
    return Rejected("FP8 set_rows element count out of range");
  }
  return {};
}

bool Fp8KvDecodeStridesValid(std::array<std::uint64_t, 4> ne, std::array<std::uint64_t, 4> nb) {
  if (nb[0] != 1) return false;
  const std::uint64_t row_bytes = ne[0];
  if (row_bytes == 0) return false;
  constexpr auto kMaxStride =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  bool contiguous = true;
  std::uint64_t logical_stride = row_bytes;
  struct Axis {
    std::uint64_t ne;
    std::uint64_t nb;
  };
  std::array<Axis, 3> live{};
  std::size_t live_count = 0;
  for (std::size_t d = 1; d < 4; ++d) {
    if (ne[d] == 0) return false;
    const std::uint64_t stride = nb[d];
    if (stride > kMaxStride) return false;
    if (ne[d] <= 1) continue;
    if (contiguous) {
      if (stride != logical_stride) {
        contiguous = false;
      } else if (__builtin_mul_overflow(logical_stride, ne[d], &logical_stride)) {
        return false;
      }
    }
    live[live_count++] = {.ne = ne[d], .nb = stride};
  }
  if (contiguous) return true;
  if (row_bytes % 2 != 0) return false;

  std::sort(live.begin(), live.begin() + static_cast<std::ptrdiff_t>(live_count),
            [](const Axis& a, const Axis& b) { return a.nb < b.nb; });

  std::uint64_t extent = row_bytes;
  for (std::size_t i = 0; i < live_count; ++i) {
    if (live[i].nb < row_bytes) return false;
    std::uint64_t step = 0;
    if (__builtin_mul_overflow(live[i].ne - 1, live[i].nb, &step) ||
        __builtin_add_overflow(extent, step, &extent) || extent > kMaxStride) {
      return false;
    }
  }

  // Fast path O(1): ascending-stride bounding-interval check.
  bool non_overlapping_boxes = true;
  std::uint64_t occupied_end = row_bytes;
  for (std::size_t i = 0; i < live_count; ++i) {
    if (live[i].nb < occupied_end) {
      non_overlapping_boxes = false;
      break;
    }
    occupied_end += (live[i].ne - 1) * live[i].nb;
  }
  if (non_overlapping_boxes) return true;

  // Fast exact path for 2 live interleaved axes: if gcd(s0, s1) >= row_bytes
  // and either n0 <= s1 / g or n1 <= s0 / g, every distinct pair (a, b) maps to
  // a distinct multiple of g, so all rows are separated by >= g >= row_bytes.
  if (live_count == 2) {
    const std::uint64_t g = std::gcd(live[0].nb, live[1].nb);
    if (g >= row_bytes && (live[0].ne <= live[1].nb / g || live[1].ne <= live[0].nb / g)) {
      return true;
    }
  }

  // General exact fallback for interleaved 2- or 3-axis layouts when total row
  // count is bounded: sort row byte offsets and check adjacent spacing.
  constexpr std::uint64_t kMaxExactRows = 65536;
  std::uint64_t total_rows = 1;
  for (std::size_t i = 0; i < live_count; ++i) {
    if (__builtin_mul_overflow(total_rows, live[i].ne, &total_rows) || total_rows > kMaxExactRows) {
      return false;
    }
  }
  std::vector<std::uint64_t> offsets;
  offsets.reserve(static_cast<std::size_t>(total_rows));
  const std::uint64_t n0 = live_count >= 1 ? live[0].ne : 1;
  const std::uint64_t n1 = live_count >= 2 ? live[1].ne : 1;
  const std::uint64_t n2 = live_count >= 3 ? live[2].ne : 1;
  const std::uint64_t s0 = live_count >= 1 ? live[0].nb : 0;
  const std::uint64_t s1 = live_count >= 2 ? live[1].nb : 0;
  const std::uint64_t s2 = live_count >= 3 ? live[2].nb : 0;
  for (std::uint64_t i2 = 0; i2 < n2; ++i2) {
    const std::uint64_t base2 = i2 * s2;
    for (std::uint64_t i1 = 0; i1 < n1; ++i1) {
      const std::uint64_t base1 = base2 + (i1 * s1);
      for (std::uint64_t i0 = 0; i0 < n0; ++i0) {
        offsets.push_back(base1 + (i0 * s0));
      }
    }
  }
  std::sort(offsets.begin(), offsets.end());
  for (std::size_t k = 1; k < offsets.size(); ++k) {
    if (offsets[k] - offsets[k - 1] < row_bytes) {
      return false;
    }
  }
  return true;
}

std::expected<void, KernelFailure> CheckKvDecodeFp8F16(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CPY || !Bound(node)) {
    return Rejected("not a bound cpy node");
  }
  if (IsMlaFp8Split(node)) {
    return Rejected("plain FP8 KV decode does not accept split-precision MLA state");
  }
  const ggml_tensor* src = node->src[0];
  const ggml_tensor* dst = node->src[1];
  if (!Bound(src) || !Bound(dst) || src->type != GGML_TYPE_I8 || dst->type != GGML_TYPE_F16 ||
      node->type != GGML_TYPE_F16 || node->view_src != dst || node->view_offs != 0) {
    return Rejected("FP8 KV decode expects E4M3 (I8) source into F16 destination");
  }
  if (AnyEmpty({src, dst, node}) || !AllSane({src, dst, node}) ||
      !ggml_are_same_shape(src, dst) || src->nb[0] != 1 || !Packed(dst)) {
    return Rejected("FP8 KV decode requires matching source and packed F16 destination");
  }
  if (!Fp8KvDecodeStridesValid(
          {static_cast<std::uint64_t>(src->ne[0]), static_cast<std::uint64_t>(src->ne[1]),
           static_cast<std::uint64_t>(src->ne[2]), static_cast<std::uint64_t>(src->ne[3])},
          {src->nb[0], src->nb[1], src->nb[2], src->nb[3]})) {
    return Rejected(
        "FP8 KV decode strided source requires even row width and non-overlapping strides");
  }
  if (!AllCurrent({src, dst, node}) || Overlap(dst, src)) {
    return Rejected("FP8 KV decode operand stale or overlapping");
  }
  const std::uint64_t elements = static_cast<std::uint64_t>(ggml_nelements(src));
  if (elements == 0 || elements % 2 != 0 || elements > static_cast<std::uint64_t>(kInt32Max)) {
    return Rejected("FP8 KV decode element count must be positive, even, and <= INT32_MAX");
  }
  if (!Aligned(dst, 4)) {
    return Rejected("FP8 KV decode requires 4-byte aligned F16 output");
  }
  return {};
}

std::expected<void, KernelFailure> CheckMlaKvDecodeFp8F16(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_CPY || !Bound(node)) {
    return Rejected("not a bound cpy node");
  }
  if (!IsMlaFp8Split(node)) {
    return Rejected("MLA FP8 KV decode requires explicit split-precision MLA layout");
  }
  const ggml_tensor* src = node->src[0];
  const ggml_tensor* dst = node->src[1];
  if (!Bound(src) || !Bound(dst) || src->type != GGML_TYPE_I8 || dst->type != GGML_TYPE_F16 ||
      node->type != GGML_TYPE_F16 || node->view_src != dst || node->view_offs != 0) {
    return Rejected("MLA FP8 KV decode expects split-precision E4M3 (I8) source into F16 dst");
  }
  if (AnyEmpty({src, dst, node}) || !AllSane({src, dst, node}) ||
      !ggml_are_same_shape(src, dst) || !Packed(dst) || src->ne[3] != 1) {
    return Rejected("MLA FP8 KV decode requires matching shapes and packed F16 destination");
  }
  const std::uint64_t kd = static_cast<std::uint64_t>(src->ne[0]);
  const bool single_3d =
      src->ne[1] == 1 && src->ne[2] == 1 && src->nb[1] == kd && src->nb[2] > kd;
  const bool is_2d = src->ne[2] == 1 && !single_3d;
  const bool is_3d = src->ne[1] == 1 && src->ne[2] >= 1;
  if (!is_2d && !is_3d) {
    return Rejected("MLA FP8 KV decode expects [kd, cells] or [kd, 1, cells] layout");
  }
  const std::uint64_t cell_stride = is_2d ? src->nb[1] : src->nb[2];
  const std::uint64_t cells = static_cast<std::uint64_t>(is_2d ? src->ne[1] : src->ne[2]);
  const bool valid_geom =
      (kd == 576 && cell_stride == MlaFp8CellBytes(512, 64)) ||
      (kd == 320 && cell_stride == MlaFp8CellBytes(256, 64)) ||
      (kd == 512 && cell_stride == MlaFp8CellBytes(512, 0)) ||
      (kd == 256 && cell_stride == MlaFp8CellBytes(256, 0));
  if (!valid_geom || src->nb[0] != 1 || cells == 0 || cells > static_cast<std::uint64_t>(kInt32Max)) {
    return Rejected("MLA FP8 KV decode unsupported cell geometry or stride");
  }
  if (src->view_src == nullptr) {
    return Rejected("MLA FP8 KV decode requires a view over a split-precision cache buffer");
  }
  const ggml_tensor* root = src->view_src;
  std::uint64_t total_offs = src->view_offs;
  while (root->view_src != nullptr) {
    if (total_offs > std::numeric_limits<std::uint64_t>::max() - root->view_offs) {
      return Rejected("MLA FP8 KV decode view offset overflow");
    }
    total_offs += root->view_offs;
    root = root->view_src;
  }
  if (root->type != GGML_TYPE_I8 || !ggml_is_contiguous(root) ||
      static_cast<std::uint64_t>(root->ne[0]) != cell_stride || root->nb[1] != cell_stride ||
      total_offs % cell_stride != 0 ||
      cells > std::numeric_limits<std::uint64_t>::max() / cell_stride ||
      total_offs > std::numeric_limits<std::uint64_t>::max() - (cells * cell_stride) ||
      total_offs + (cells * cell_stride) > ggml_nbytes(root)) {
    return Rejected("MLA FP8 KV decode backing buffer does not cover full split-precision cells");
  }
  if (!Aligned(src, 16) || !Aligned(dst, 4) || !AllCurrent({src, dst, node}) || Overlap(dst, src)) {
    return Rejected("MLA FP8 KV decode alignment, currency, or overlap check failed");
  }
  return {};
}

}  // namespace llmp::kernels::ggml
