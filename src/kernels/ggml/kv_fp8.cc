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
  if (!IsF32(q) || (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16) ||
      k->type != GGML_TYPE_I8 || v->type != GGML_TYPE_I8 || mask->type != GGML_TYPE_F16) {
    return Rejected(
        "FP8 MLA attention takes F32 Q, E4M3 (I8) K/V, F16 mask, and writes F32 or F16");
  }
  if (AnyEmpty({node, q, k, v, mask}) || !AllSane({node, q, k, v, mask})) {
    return Rejected("FP8 MLA attention over an empty or unmeasurable tensor");
  }
  const bool shape_576 = q->ne[0] == 576 && k->ne[0] == 576 && v->ne[0] == 512;
  const bool shape_512 = q->ne[0] == 512 && k->ne[0] == 512 && v->ne[0] == 512;
  const bool shape_320 = q->ne[0] == 320 && k->ne[0] == 320 && v->ne[0] == 256;
  if (!shape_576 && !shape_512 && !shape_320) {
    return Rejected("FP8 MLA attention supports D576/512, NoPE D512/512, and D320/256");
  }
  const std::int64_t max_rows = shape_512 ? 65535 : 64;
  if (q->ne[1] < 1 || q->ne[1] > max_rows || k->ne[2] != 1 || v->ne[2] != 1 || q->ne[3] != 1 ||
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

namespace {

// Exact O(log m) minimum of min((x * a) % m, m - ((x * a) % m)) over 1 <= x <= limit,
// for 0 <= a < m, m > 0, limit >= 1. Uses a unimodular lattice basis reduction
// (Euclidean / Stern-Brocot step) with O(1) memory and zero overflow.
std::uint64_t MinModDistance(std::uint64_t a, std::uint64_t m, std::uint64_t limit) {
  a %= m;
  if (a == 0) return 0;
  std::uint64_t x_p = 1;
  std::uint64_t r_p = a;
  std::uint64_t x_n = 0;
  std::uint64_t r_n = m;
  std::uint64_t best = a;
  while (true) {
    if (r_n > r_p) {
      const std::uint64_t k = std::min(r_n / r_p, (limit - x_n) / x_p);
      if (k == 0) break;
      x_n += k * x_p;
      r_n -= k * r_p;
      if (r_n == 0) return 0;
      best = std::min(best, r_n);
    } else {
      const std::uint64_t k = std::min(r_p / r_n, (limit - x_p) / x_n);
      if (k == 0) break;
      x_p += k * x_n;
      r_p -= k * r_n;
      if (r_p == 0) return 0;
      best = std::min(best, r_p);
    }
  }
  return best;
}

// Exact O(log s0) disjointness check for two live axes with row_bytes <= s0 <= s1,
// n0 >= 2, n1 >= 2, and (n0 - 1) * s0 + (n1 - 1) * s1 + row_bytes <= INT64_MAX.
bool TwoAxisRowsDisjoint(std::uint64_t row_bytes, std::uint64_t n0, std::uint64_t s0,
                         std::uint64_t n1, std::uint64_t s1) {
  const std::uint64_t span0 = (n0 - 1) * s0;
  // Fast path: axis 1 does not interleave with axis 0's bounding interval.
  if (s1 >= span0 + row_bytes) return true;
  // Fast path: GCD separation when at least one axis stays within one period.
  const std::uint64_t g = std::gcd(s0, s1);
  if (g >= row_bytes && (n0 <= s1 / g || n1 <= s0 / g)) return true;

  // All distinct pairs (a1, b1) != (a2, b2) are separated by >= row_bytes iff
  // for every 1 <= db <= n1 - 1 and 0 <= k <= n0 - 1, |db * s1 - k * s0| >= row_bytes.
  // For db <= m_full (where db * s1 < span0), the nearest valid multiples of s0
  // bracket db * s1 on both sides, so the distance is min((db * s1) % s0, s0 - (db * s1) % s0).
  const std::uint64_t m_full = std::min(n1 - 1, (span0 - 1) / s1);
  if (m_full > 0 && MinModDistance(s1 % s0, s0, m_full) < row_bytes) {
    return false;
  }
  // For db >= m_full + 1, db * s1 >= span0, so the nearest valid multiple of s0 is
  // always span0 = (n0 - 1) * s0, and distance db * s1 - span0 increases with db.
  const std::uint64_t next_db = m_full + 1;
  if (next_db <= n1 - 1 && (next_db * s1) - span0 < row_bytes) {
    return false;
  }
  return true;
}

__int128 FloorDivI128(__int128 num, __int128 den) {
  const __int128 q = num / den;
  const __int128 r = num % den;
  return (r < 0) ? (q - 1) : q;
}

__int128 CeilDivI128(__int128 num, __int128 den) {
  const __int128 q = num / den;
  const __int128 r = num % den;
  return (r > 0) ? (q + 1) : q;
}

// Exact O(1)-memory disjointness check for 3 live axes when n_b * n_c exceeds
// the stack-array plane limit. Preconditions: row_bytes >= 2, n_{a,b,c} >= 2,
// s_{a,b,c} >= row_bytes, and
// row_bytes + (n_a - 1) * s_a + (n_b - 1) * s_b + (n_c - 1) * s_c <= INT64_MAX.
bool ThreeAxisRowsDisjointBounded(std::uint64_t row_bytes, std::uint64_t n_a, std::uint64_t s_a,
                                  std::uint64_t n_b, std::uint64_t s_b, std::uint64_t n_c,
                                  std::uint64_t s_c) {
  // Two distinct rows (a, b, c) and (a', b', c') overlap iff there exists
  // (da, db, dc) != (0, 0, 0) with |da| < n_a, |db| < n_b, |dc| < n_c and
  // |da * s_a + db * s_b + dc * s_c| < row_bytes.
  // Pick the outer loop axis (c) to minimize the number of dc iterations.
  const std::uint64_t max_a_span = ((n_a - 1) * s_a) + row_bytes;
  const std::uint64_t span_b = (n_b - 1) * s_b;
  const std::uint64_t span_c = (n_c - 1) * s_c;
  const std::uint64_t max_dc_c = std::min(n_c - 1, (span_b + max_a_span - 1) / s_c);
  const std::uint64_t max_dc_b = std::min(n_b - 1, (span_c + max_a_span - 1) / s_b);
  if (max_dc_b < max_dc_c) {
    std::swap(n_b, n_c);
    std::swap(s_b, s_c);
  }
  const std::uint64_t max_dc = std::min(max_dc_c, max_dc_b);

  // Case dc == 0: exact O(log s) two-axis check on (a, b).
  const bool ab_disjoint = (s_a <= s_b) ? TwoAxisRowsDisjoint(row_bytes, n_a, s_a, n_b, s_b)
                                        : TwoAxisRowsDisjoint(row_bytes, n_b, s_b, n_a, s_a);
  if (!ab_disjoint) return false;

  // Case 1 <= dc <= max_dc (dc < 0 covered by sign symmetry; dc > max_dc cannot
  // satisfy |dc * s_c + db * s_b| < max_a_span for any db >= -(n_b - 1)).
  const __int128 limit = static_cast<__int128>(max_a_span - 1);
  const __int128 sb_i128 = static_cast<__int128>(s_b);
  const __int128 sc_i128 = static_cast<__int128>(s_c);
  const __int128 max_db = static_cast<__int128>(n_b - 1);

  for (std::uint64_t dc = 1; dc <= max_dc; ++dc) {
    const __int128 base = static_cast<__int128>(dc) * sc_i128;
    const __int128 db_lo = std::max(-max_db, CeilDivI128(-limit - base, sb_i128));
    const __int128 db_hi = std::min(max_db, FloorDivI128(limit - base, sb_i128));
    for (__int128 db = db_lo; db <= db_hi; ++db) {
      const __int128 delta = base + (db * sb_i128);
      const std::uint64_t delta_abs = static_cast<std::uint64_t>(delta < 0 ? -delta : delta);
      const std::uint64_t q = delta_abs / s_a;
      const std::uint64_t r = delta_abs % s_a;
      if ((q < n_a && r < row_bytes) || (q + 1 < n_a && (s_a - r) < row_bytes)) {
        return false;
      }
    }
  }
  return true;
}

bool Fp8KvDecodeStridesValidUncached(std::array<std::uint64_t, 4> ne,
                                     std::array<std::uint64_t, 4> nb) {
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

  // Exact O(log s) zero-allocation check for 2 live interleaved axes.
  if (live_count == 2) {
    return TwoAxisRowsDisjoint(row_bytes, live[0].ne, live[0].nb, live[1].ne, live[1].nb);
  }

  // 3 live axes: if the outermost axis does not overlap the (0, 1) plane's
  // bounding interval, reduce directly to the exact 2-axis check.
  const std::uint64_t n0 = live[0].ne;
  const std::uint64_t n1 = live[1].ne;
  const std::uint64_t n2 = live[2].ne;
  const std::uint64_t s0 = live[0].nb;
  const std::uint64_t s1 = live[1].nb;
  const std::uint64_t s2 = live[2].nb;
  const std::uint64_t occupied_end_01 = row_bytes + ((n0 - 1) * s0) + ((n1 - 1) * s1);
  if (s2 >= occupied_end_01) {
    return TwoAxisRowsDisjoint(row_bytes, n0, s0, n1, s1);
  }
  // If axis 0 fits strictly inside each (1, 2) block and the (1, 2) blocks are
  // disjoint, all 3 axes are disjoint.
  const std::uint64_t block0 = row_bytes + ((n0 - 1) * s0);
  if (s1 >= block0 && TwoAxisRowsDisjoint(block0, n1, s1, n2, s2)) {
    return true;
  }

  // Zero-heap exact modulo-stride plane-residue check for 3 live axes:
  // pick the axis with the largest extent as the periodic axis (n_a, s_a) so
  // the remaining two axes form the fewest planes P = n_b * n_c.
  std::size_t max_axis = 0;
  if (live[1].ne > live[max_axis].ne) max_axis = 1;
  if (live[2].ne > live[max_axis].ne) max_axis = 2;
  const std::size_t axis_b = (max_axis == 0) ? 1 : 0;
  const std::size_t axis_c = (max_axis == 2) ? 1 : 2;
  const std::uint64_t n_a = live[max_axis].ne;
  const std::uint64_t s_a = live[max_axis].nb;
  const std::uint64_t n_b = live[axis_b].ne;
  const std::uint64_t s_b = live[axis_b].nb;
  const std::uint64_t n_c = live[axis_c].ne;
  const std::uint64_t s_c = live[axis_c].nb;

  constexpr std::uint64_t kMaxExact3AxisPlanes = 1024;
  std::uint64_t plane_count = 0;
  if (__builtin_mul_overflow(n_b, n_c, &plane_count) || plane_count > kMaxExact3AxisPlanes) {
    return ThreeAxisRowsDisjointBounded(row_bytes, n_a, s_a, n_b, s_b, n_c, s_c);
  }

  struct PlaneOffset {
    std::uint64_t rem;
    std::uint64_t off;
  };
  std::array<PlaneOffset, kMaxExact3AxisPlanes> planes{};
  std::size_t count = 0;
  for (std::uint64_t ic = 0; ic < n_c; ++ic) {
    const std::uint64_t base_c = ic * s_c;
    for (std::uint64_t ib = 0; ib < n_b; ++ib) {
      const std::uint64_t off = base_c + (ib * s_b);
      planes[count++] = {.rem = off % s_a, .off = off};
    }
  }
  std::sort(planes.begin(), planes.begin() + static_cast<std::ptrdiff_t>(count),
            [](const PlaneOffset& lhs, const PlaneOffset& rhs) {
              return lhs.rem < rhs.rem || (lhs.rem == rhs.rem && lhs.off < rhs.off);
            });

  // Fast sufficient check: if every circular residue gap is >= row_bytes, no
  // two planes can produce overlapping rows for any n_a.
  bool all_gaps_disjoint = true;
  for (std::size_t k = 0; k < count; ++k) {
    const std::uint64_t gap = (k + 1 < count) ? (planes[k + 1].rem - planes[k].rem)
                                              : ((s_a - planes[k].rem) + planes[0].rem);
    if (gap < row_bytes) {
      all_gaps_disjoint = false;
      break;
    }
  }
  if (all_gaps_disjoint) return true;

  // Exact sliding-window check over pairs whose forward modular distance is
  // < row_bytes: two planes with offset difference delta = q * s_a + r overlap
  // iff (q < n_a && r < row_bytes) || (q + 1 < n_a && s_a - r < row_bytes).
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t step = 1; step < count; ++step) {
      const std::size_t j = (i + step) % count;
      const std::uint64_t fwd = (j > i) ? (planes[j].rem - planes[i].rem)
                                        : ((s_a - planes[i].rem) + planes[j].rem);
      if (fwd >= row_bytes) break;
      const std::uint64_t off_a = planes[i].off;
      const std::uint64_t off_b = planes[j].off;
      const std::uint64_t delta = (off_a <= off_b) ? (off_b - off_a) : (off_a - off_b);
      const std::uint64_t q = delta / s_a;
      const std::uint64_t r = delta % s_a;
      if ((q < n_a && r < row_bytes) || (q + 1 < n_a && (s_a - r) < row_bytes)) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

bool Fp8KvDecodeStridesValid(std::array<std::uint64_t, 4> ne, std::array<std::uint64_t, 4> nb) {
  struct CacheEntry {
    std::array<std::uint64_t, 4> ne{};
    std::array<std::uint64_t, 4> nb{};
    bool valid = false;
    bool populated = false;
  };
  thread_local std::array<CacheEntry, 4> cache{};
  thread_local std::size_t next_slot = 0;
  for (const auto& entry : cache) {
    if (entry.populated && entry.ne == ne && entry.nb == nb) {
      return entry.valid;
    }
  }
  const bool valid = Fp8KvDecodeStridesValidUncached(ne, nb);
  cache[next_slot] = {.ne = ne, .nb = nb, .valid = valid, .populated = true};
  next_slot = (next_slot + 1) % cache.size();
  return valid;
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
  const std::uint64_t elements = static_cast<std::uint64_t>(ggml_nelements(src));
  if (elements == 0 || elements % 2 != 0 || elements > static_cast<std::uint64_t>(kInt32Max)) {
    return Rejected("FP8 KV decode element count must be positive, even, and <= INT32_MAX");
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
