// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/fattn_owner_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>

#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {
using detail::Rejected;
constexpr std::int64_t kIndexMax = std::numeric_limits<std::int32_t>::max();

// Bound the address chain without an arbitrary parent allocation size or depth
// limit. Floyd traversal detects cycles; every real view must lie in its parent.
bool CurrentView(const ggml_tensor* t, std::size_t min_align, bool allow_i8 = false) {
  const auto* slow = t;
  const auto* fast = t;
  while (fast && fast->view_src) {
    slow = slow->view_src;
    fast = fast->view_src->view_src;
    if (slow == fast) return false;
  }
  const auto valid_type = [allow_i8](ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_F32 || (allow_i8 && type == GGML_TYPE_I8);
  };
  for (; t; t = t->view_src) {
    if (!t->data || !valid_type(t->type) ||
        reinterpret_cast<std::uintptr_t>(t->data) % min_align != 0)
      return false;
    const auto bytes = detail::Extent(t);
    if (!bytes) return false;
    if (const auto* parent = t->view_src) {
      if (!parent->data || !valid_type(parent->type)) return false;
      const auto parent_bytes = detail::Extent(parent);
      std::uintptr_t address = 0;
      if (!parent_bytes || t->view_offs > *parent_bytes || *bytes > *parent_bytes - t->view_offs ||
          __builtin_add_overflow(reinterpret_cast<std::uintptr_t>(parent->data), t->view_offs,
                                 &address) ||
          address != reinterpret_cast<std::uintptr_t>(t->data))
        return false;
    }
  }
  return true;
}

bool Shape(const ggml_tensor* t, ggml_type type, std::array<std::uint64_t, 4> ne,
           std::array<std::uint64_t, 4> nb, std::size_t min_align) {
  if (!t || t->type != type || !CurrentView(t, min_align)) return false;
  for (std::size_t i = 0; i < ne.size(); ++i)
    if (t->ne[i] <= 0 || std::cmp_not_equal(t->ne[i], ne[i]) || (ne[i] != 1 && t->nb[i] != nb[i]) ||
        std::cmp_greater(t->nb[i], kIndexMax))
      return false;
  const auto bytes = detail::Extent(t);
  return bytes && static_cast<std::int64_t>(*bytes) <= kIndexMax;
}
}  // namespace

std::expected<void, KernelFailure> CheckOwnerCommonShape(const OwnerCommonShape& s) {
  const auto cohort = s.cohort == 0 ? s.owners : s.cohort;
  if (!OwnerCohortCarrierValid(cohort, s.owners, s.offset))
    return Rejected("owner common attention has invalid carrier cohort/offset");
  if (!OwnerCommonHeadSupported(s.kd, s.vd))
    return Rejected("owner common attention has unsupported head dimension");
  if (!std::isfinite(s.softcap) || s.softcap < 0.0F)
    return Rejected("owner common attention requires a finite nonnegative softcap");
  // A score scale other than 1 multiplies the queries (the MMA kernel's
  // scale_h2, the runtime kernel's score), as GGML's own attention does;
  // with a softcap the MMA kernel applies the cap after the product with
  // the queries unscaled, so the two do not combine.
  if (!std::isfinite(s.scale) || s.scale <= 0.0F || (s.scale != 1.0F && s.softcap != 0.0F))
    return Rejected("owner common attention takes a finite positive scale, 1 with a softcap");
  const auto q_heads = s.q_heads != 0 ? s.q_heads : s.heads;
  if (s.owners < 1 || s.owners > 4 || !s.rows || !q_heads || !s.kv_heads ||
      q_heads % s.kv_heads != 0 || !s.cells || s.rows > kIndexMax - 31 || q_heads > kIndexMax ||
      s.kv_heads > kIndexMax || s.cells > kIndexMax - 255)
    return Rejected("owner common attention has invalid carrier, GQA or padded extents");

  if (s.mma_compiled) {
    if (!OwnerCommonMmaCompiled(s.kd, s.vd, s.cells, s.softcap))
      return Rejected("owner common MMA has no compiled head/softcap specialization");
    if (s.cells % 256 != 0) return Rejected("owner common MMA requires 256-padded KV cells");
    if (s.bounded_roots) {
      for (std::size_t o = 0; std::cmp_less(o, s.owners); ++o) {
        if (s.kv_cells[o] <= 0 || std::cmp_greater(s.kv_cells[o], s.cells) ||
            s.kv_cells[o] % 256 != 0)
          return Rejected("owner common MMA bounded roots require 256-aligned actual widths");
      }
    } else {
      for (std::size_t o = 0; std::cmp_less(o, s.owners); ++o) {
        if (s.kv_cells[o] != 0 && std::cmp_not_equal(s.kv_cells[o], s.cells))
          return Rejected("owner common MMA unbounded roots require full padded KV width");
      }
    }
  } else {
    if (s.cells > 512)
      return Rejected("owner common runtime fallback is bounded to at most 512 KV cells");
    if (s.bounded_roots) {
      for (std::size_t o = 0; std::cmp_less(o, s.owners); ++o) {
        if (s.kv_cells[o] <= 0 || std::cmp_greater(s.kv_cells[o], s.cells))
          return Rejected("owner common runtime bounded roots require valid actual widths");
      }
    } else {
      for (std::size_t o = 0; std::cmp_less(o, s.owners); ++o) {
        if (s.kv_cells[o] != 0 && std::cmp_not_equal(s.kv_cells[o], s.cells))
          return Rejected("owner common runtime unbounded roots require full padded KV width");
      }
    }
  }

  // Every executed Q/output, cache and mask fits the signed byte offsets in
  // pinned kernel expressions. Parent backing is independently checked and
  // need not fit this executed-view bound. Checked multiplication avoids overflow.
  const auto fits = [](std::initializer_list<std::uint64_t> factors) {
    std::uint64_t bytes = 1;
    for (const auto f : factors) {
      if (f == 0 || f > kIndexMax / bytes) return false;
      bytes *= f;
    }
    return true;
  };
  const auto mask_rows = (s.rows + 31) / 32 * 32;
  if (!fits({static_cast<std::uint64_t>(s.kd), static_cast<std::uint64_t>(s.rows),
             static_cast<std::uint64_t>(q_heads), static_cast<std::uint64_t>(s.owners), 4}) ||
      !fits({static_cast<std::uint64_t>(s.vd), static_cast<std::uint64_t>(s.rows),
             static_cast<std::uint64_t>(q_heads), static_cast<std::uint64_t>(s.owners), 4}) ||
      !fits({static_cast<std::uint64_t>(s.kd), static_cast<std::uint64_t>(s.kv_heads),
             static_cast<std::uint64_t>(s.cells), 2}) ||
      !fits({static_cast<std::uint64_t>(s.vd), static_cast<std::uint64_t>(s.kv_heads),
             static_cast<std::uint64_t>(s.cells), 2}) ||
      !fits({static_cast<std::uint64_t>(s.cells), static_cast<std::uint64_t>(mask_rows),
             static_cast<std::uint64_t>(s.owners), 2}))
    return Rejected("owner common attention exceeds signed byte indexing");
  if (s.mma_compiled) {
    const std::int64_t columns = s.rows <= 8 ? 8 : 32;
    const std::int64_t query_tiles = (s.rows + columns - 1) / columns;
    const std::int64_t tiles = query_tiles * q_heads * s.owners;
    const std::int64_t max_kv_tiles = s.cells / 64;
    if (tiles <= 0 || tiles > kIndexMax / 100 || max_kv_tiles > (kIndexMax + 1) / (tiles + 1))
      return Rejected("owner common MMA exceeds signed stream-K iteration arithmetic");
  }
  return {};
}

std::expected<void, KernelFailure> CheckFlashAttnOwnersCommon(const FlashAttnOwners& in) {
  if (in.owner_count < 1 || in.owner_count > in.k.size())
    return Rejected("owner common attention requires 1 to 4 owners");
  if (!in.q || !in.mask || !in.k[0] || !in.v[0] || !in.output || in.output->view_src)
    return Rejected("owner common attention requires valid operands and unaliased output");

  OwnerCommonShape s{
      .head = in.q->ne[0],
      .kd = in.q->ne[0],
      .vd = in.v[0]->ne[0],
      .cells = in.mask->ne[0],
      .batch = 256,
      .rows = in.q->ne[1],
      .q_heads = in.q->ne[2],
      .heads = in.q->ne[2],
      .kv_heads = in.k[0]->ne[2],
      .owners = in.owner_count,
      .cohort = in.logical_cohort == 0 ? in.owner_count : in.logical_cohort,
      .offset = in.owner_offset,
      .scale = in.scale,
      .softcap = in.logit_softcap,
      .bounded_roots = in.bounded_roots,
  };
  for (std::size_t o = 0; o < in.owner_count; ++o) {
    if (!in.k[o] || !in.v[o] || in.k[o]->ne[1] != in.v[o]->ne[1])
      return Rejected("owner common attention requires matching actual K/V widths");
    s.kv_cells[o] = in.k[o]->ne[1];
  }
  s.mma_compiled = OwnerCommonMmaCompiled(s.kd, s.vd, s.cells, s.softcap);
  if (s.mma_compiled && s.bounded_roots) {
    for (std::size_t o = 0; o < in.owner_count; ++o) {
      if (s.kv_cells[o] <= 0 || s.kv_cells[o] > s.cells || s.kv_cells[o] % 256 != 0) {
        s.mma_compiled = false;
        break;
      }
    }
  }

  if (auto checked = CheckOwnerCommonShape(s); !checked) return checked;
  // Sinks (F4a): the MMA tile reads a tile's heads' sinks from its first
  // head (sinks_f[column % group]); the plan's group divides the GQA ratio
  // (PlanFlashAttnOwnersCommon), so every read is a real head's. The
  // runtime fallback has no sink term and refuses them.
  if (in.sinks != nullptr) {
    if (!s.mma_compiled) return Rejected("owner common attention sinks need the MMA kernel");
    if (s.rows != 1 &&
        !OwnerCommonMqaMultiRowEligible(s.kd, s.vd, s.rows, s.q_heads, s.kv_heads, s.softcap))
      return Rejected("owner common attention sinks are qualified at decode only");
    if (!Shape(
            in.sinks, GGML_TYPE_F32, {static_cast<std::uint64_t>(s.q_heads), 1, 1, 1},
            {4, static_cast<std::uint64_t>(s.q_heads) * 4,
             static_cast<std::uint64_t>(s.q_heads) * 4, static_cast<std::uint64_t>(s.q_heads) * 4},
            4))
      return Rejected("owner common attention sinks must be a dense F32 vector of query heads");
    if (detail::Overlap(in.output, in.sinks))
      return Rejected("owner common attention output overlaps its sinks");
  }

  const std::size_t align = s.mma_compiled ? 16 : 4;
  const std::size_t f16_align = s.mma_compiled ? 16 : 2;

  const auto qr_in = static_cast<std::uint64_t>(s.kd * s.q_heads * 4);
  const auto qr_out = static_cast<std::uint64_t>(s.vd * s.q_heads * 4);
  const auto kr = static_cast<std::uint64_t>(s.kd * s.kv_heads * 2);
  const auto vr = static_cast<std::uint64_t>(s.vd * s.kv_heads * 2);
  const auto padded_mr = static_cast<std::uint64_t>((s.rows + 31) / 32 * 32);
  const bool exact_mask = in.mask->ne[1] == 1 && OwnerCommonExactDecodeMaskSupported(
                                                     s.kd, s.vd, s.rows, s.q_heads, s.kv_heads,
                                                     s.softcap, in.sinks != nullptr);
  const auto mr = exact_mask ? std::uint64_t{1} : padded_mr;

  if (!Shape(in.q, GGML_TYPE_F32,
             {static_cast<std::uint64_t>(s.kd), static_cast<std::uint64_t>(s.rows),
              static_cast<std::uint64_t>(s.q_heads), static_cast<std::uint64_t>(s.owners)},
             {4, qr_in, static_cast<std::uint64_t>(s.kd * 4),
              qr_in * static_cast<std::uint64_t>(s.rows)},
             align) ||
      !Shape(in.output, GGML_TYPE_F32,
             {static_cast<std::uint64_t>(s.vd), static_cast<std::uint64_t>(s.q_heads),
              static_cast<std::uint64_t>(s.rows), static_cast<std::uint64_t>(s.owners)},
             {4, static_cast<std::uint64_t>(s.vd * 4), qr_out,
              qr_out * static_cast<std::uint64_t>(s.rows)},
             align) ||
      !Shape(
          in.mask, GGML_TYPE_F16,
          {static_cast<std::uint64_t>(s.cells), mr, 1, static_cast<std::uint64_t>(s.owners)},
          {2, static_cast<std::uint64_t>(s.cells) * 2, static_cast<std::uint64_t>(s.cells) * mr * 2,
           static_cast<std::uint64_t>(s.cells) * mr * 2},
          f16_align))
    return Rejected("owner common attention requires current packed Q/mask/output views");

  std::array<const ggml_tensor*, 10> reads{in.q, in.mask};
  for (std::size_t o = 0; o < 4; ++o) {
    if (o >= in.owner_count) {
      if (in.k[o] || in.v[o]) return Rejected("owner common attention has inactive roots");
      continue;
    }
    const auto actual = static_cast<std::uint64_t>(s.kv_cells[o]);
    if (!Shape(
            in.k[o], GGML_TYPE_F16,
            {static_cast<std::uint64_t>(s.kd), actual, static_cast<std::uint64_t>(s.kv_heads), 1},
            {2, kr, static_cast<std::uint64_t>(s.kd * 2), kr * actual}, f16_align) ||
        !Shape(
            in.v[o], GGML_TYPE_F16,
            {static_cast<std::uint64_t>(s.vd), actual, static_cast<std::uint64_t>(s.kv_heads), 1},
            {2, vr, static_cast<std::uint64_t>(s.vd * 2), vr * actual}, f16_align))
      return Rejected("owner common attention requires current cell-major cache views");
    reads[2 + o] = in.k[o];
    reads[6 + o] = in.v[o];
  }

  for (const auto* read : reads)
    if (read && detail::Overlap(in.output, read))
      return Rejected("owner common attention output overlaps a real operand");
  for (std::size_t a = 0; a < in.owner_count; ++a)
    for (std::size_t b = a + 1; b < in.owner_count; ++b)
      for (const auto* x : {in.k[a], in.v[a]})
        for (const auto* y : {in.k[b], in.v[b]})
          if (detail::Overlap(x, y)) return Rejected("owner common attention cache owners overlap");
  return {};
}

std::expected<FlashAttnOwners, KernelFailure> FlashAttnOwnersCommonFromNode(ggml_tensor* node) {
  if (!node || LlmpOpOf(node) != LlmpOp::kFlashAttnOwners || node->view_src)
    return Rejected("not a valid owner carrier node");
  for (int i = 6; i < 8; ++i)
    if (LlmpOpInt(node, i) != 0) return Rejected("owner common MMA has unknown parameters");
  // Slot 5: the score scale, zero for 1 (FlashAttnOwnersNode).
  const float scale = LlmpOpInt(node, 5) == 0 ? 1.0F : LlmpOpFloat(node, 5);
  const auto count = LlmpOpInt(node, 1);
  if (count < 0 || count > 3) return Rejected("owner common MMA has invalid root count");
  FlashAttnOwners in{
      .q = node->src[0],
      .mask = node->src[1],
      .output = node,
      .logical_cohort = static_cast<std::uint32_t>(LlmpOpInt(node, 0)),
      .owner_count = count == 0 ? 4U : static_cast<std::uint32_t>(count),
      .owner_offset = static_cast<std::uint32_t>(LlmpOpInt(node, 2)),
      .logit_softcap = LlmpOpFloat(node, 3),
      .bounded_roots = LlmpOpInt(node, 4) != 0,
      .scale = scale,
  };
  static_assert(GGML_MAX_SRC == 12);
  for (std::size_t o = 0; o < 4; ++o) {
    in.k[o] = node->src[2 + o];
    in.v[o] = node->src[6 + o];
  }
  in.sinks = node->src[10];
  if (node->src[11] != nullptr) return Rejected("owner common MMA has an unknown source");
  if (auto checked = CheckFlashAttnOwnersCommon(in); !checked)
    return std::unexpected(checked.error());
  return in;
}

std::expected<void, KernelFailure> CheckFlashAttnOwnersCommonNode(const ggml_tensor* node) {
  auto in = FlashAttnOwnersCommonFromNode(const_cast<ggml_tensor*>(node));
  if (!in) return std::unexpected(in.error());
  return {};
}

std::expected<FlashAttnOwners, KernelFailure> FlashAttnOwnersMlaFromNode(ggml_tensor* node) {
  if (!node || LlmpOpOf(node) != LlmpOp::kFlashAttnOwners || node->view_src)
    return Rejected("not a valid owner MLA carrier node");
  for (int i = 6; i < 8; ++i)
    if (LlmpOpInt(node, i) != 0) return Rejected("owner MLA decode has unknown parameters");
  const float scale = LlmpOpInt(node, 5) == 0 ? 1.0F : LlmpOpFloat(node, 5);
  const auto count = LlmpOpInt(node, 1);
  if (count < 0 || count > 3) return Rejected("owner MLA decode has invalid root count");
  const auto owners = count == 0 ? 4U : static_cast<std::uint32_t>(count);
  const auto cohort = static_cast<std::uint32_t>(LlmpOpInt(node, 0));
  const auto offset = static_cast<std::uint32_t>(LlmpOpInt(node, 2));
  const float softcap = LlmpOpFloat(node, 3);
  const auto bounded = LlmpOpInt(node, 4);
  if (bounded != 0 && bounded != 1) return Rejected("owner MLA decode has invalid bounded flag");
  if (!OwnerCohortCarrierValid(cohort == 0 ? owners : cohort, owners, offset))
    return Rejected("owner MLA decode has invalid cohort partition");
  if (softcap != 0.0F || !std::isfinite(scale) || scale <= 0.0F)
    return Rejected("owner MLA decode requires zero softcap and finite positive scale");
  if (node->src[10] != nullptr || node->src[11] != nullptr)
    return Rejected("owner MLA decode does not support sinks or extra sources");

  FlashAttnOwners in{
      .q = node->src[0],
      .mask = node->src[1],
      .output = node,
      .logical_cohort = cohort == 0 ? owners : cohort,
      .owner_count = owners,
      .owner_offset = offset,
      .logit_softcap = softcap,
      .bounded_roots = bounded != 0,
      .scale = scale,
  };
  for (std::size_t o = 0; o < 4; ++o) {
    in.k[o] = node->src[2 + o];
    in.v[o] = node->src[6 + o];
  }
  if (!in.q || !in.mask || !in.k[0] || !in.v[0])
    return Rejected("owner MLA decode requires valid Q, mask, and K/V operands");

  const std::int64_t kd = in.q->ne[0];
  const std::int64_t rows = in.q->ne[1];
  const std::int64_t heads = in.q->ne[2];
  const std::int64_t vd = in.v[0]->ne[0];
  const std::int64_t cells = in.mask->ne[0];
  const std::int64_t mask_rows = in.mask->ne[1];
  const bool shape_576 = kd == 576 && vd == 512;
  const bool shape_512 = kd == 512 && vd == 512;
  const bool shape_320 = kd == 320 && vd == 256;
  if ((!shape_576 && !shape_512 && !shape_320) || rows < 1 || rows > 8 || heads < 1 ||
      in.q->ne[3] != static_cast<std::int64_t>(owners) || cells <= 0 || mask_rows < rows ||
      in.mask->ne[2] != 1 || in.mask->ne[3] != static_cast<std::int64_t>(owners)) {
    return Rejected("owner MLA decode shape is unsupported");
  }
  if (in.q->type != GGML_TYPE_F32 || in.mask->type != GGML_TYPE_F16 ||
      in.output->type != GGML_TYPE_F32) {
    return Rejected("owner MLA decode requires F32 Q/output and F16 mask");
  }
  if (!CurrentView(in.q, sizeof(float)) || in.q->nb[0] != sizeof(float) ||
      in.q->nb[1] % sizeof(float) != 0 || in.q->nb[2] % sizeof(float) != 0 ||
      in.q->nb[3] % sizeof(float) != 0) {
    return Rejected("owner MLA decode Q view or alignment is invalid");
  }
  if (!CurrentView(in.mask, sizeof(ggml_fp16_t)) || in.mask->nb[0] != sizeof(ggml_fp16_t) ||
      in.mask->nb[1] % sizeof(ggml_fp16_t) != 0 || in.mask->nb[3] % sizeof(ggml_fp16_t) != 0) {
    return Rejected("owner MLA decode mask view or alignment is invalid");
  }
  const auto out_row_bytes = static_cast<std::uint64_t>(vd) * static_cast<std::uint64_t>(heads) * 4;
  if (!Shape(in.output, GGML_TYPE_F32,
             {static_cast<std::uint64_t>(vd), static_cast<std::uint64_t>(heads),
              static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(owners)},
             {4, static_cast<std::uint64_t>(vd) * 4, out_row_bytes,
              out_row_bytes * static_cast<std::uint64_t>(rows)},
             8)) {
    return Rejected("owner MLA decode output must be contiguous 8-byte-aligned F32");
  }
  if (detail::Overlap(in.output, in.q) || detail::Overlap(in.output, in.mask)) {
    return Rejected("owner MLA decode output overlaps Q or mask");
  }
  const bool fp8_kv = in.k[0]->type == GGML_TYPE_I8;
  const std::uint64_t expected_fp8_cell =
      fp8_kv ? MlaFp8CellBytes(static_cast<std::uint64_t>(vd), static_cast<std::uint64_t>(kd - vd))
             : 0U;
  for (std::size_t o = 0; o < 4; ++o) {
    if (o >= owners) {
      if (in.k[o] != nullptr || in.v[o] != nullptr)
        return Rejected("owner MLA decode has non-null inactive root");
      continue;
    }
    const ggml_tensor* ko = in.k[o];
    const ggml_tensor* vo = in.v[o];
    const bool valid_type =
        fp8_kv ? (ko != nullptr && vo != nullptr && ko->type == GGML_TYPE_I8 &&
                  vo->type == GGML_TYPE_I8 && ko->nb[0] == 1 && ko->nb[1] == expected_fp8_cell)
               : (ko != nullptr && vo != nullptr && ko->type == GGML_TYPE_F16 &&
                  vo->type == GGML_TYPE_F16 && ko->nb[0] == sizeof(ggml_fp16_t) &&
                  ko->nb[1] % 16 == 0);
    if (!valid_type || ko->ne[0] != kd || vo->ne[0] != vd || ko->ne[1] <= 0 || ko->ne[1] > cells ||
        vo->ne[1] != ko->ne[1] || ko->ne[2] != 1 || vo->ne[2] != 1 || ko->ne[3] != 1 ||
        vo->ne[3] != 1 || vo->data != ko->data || vo->nb[0] != ko->nb[0] ||
        vo->nb[1] != ko->nb[1] || !CurrentView(ko, 16, fp8_kv) || !CurrentView(vo, 16, fp8_kv)) {
      return Rejected(
          "owner MLA decode requires 16-byte-aligned F16 or split-precision FP8 absorbed K/V "
          "prefix "
          "views");
    }
    if (detail::Overlap(in.output, ko) || detail::Overlap(in.output, vo)) {
      return Rejected("owner MLA decode output overlaps an owner K/V cache");
    }
  }
  return in;
}

std::expected<void, KernelFailure> CheckFlashAttnOwnersMlaNode(const ggml_tensor* node) {
  auto in = FlashAttnOwnersMlaFromNode(const_cast<ggml_tensor*>(node));
  if (!in) return std::unexpected(in.error());
  return {};
}

}  // namespace llmp::kernels::ggml
