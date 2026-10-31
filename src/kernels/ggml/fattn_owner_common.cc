// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/fattn_owner_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {
using detail::Rejected;
constexpr std::uint64_t kIndexMax = std::numeric_limits<std::int32_t>::max();
// Bound the address chain without an arbitrary parent allocation size or depth
// limit. Floyd traversal detects cycles; every real view must lie in its parent.
bool CurrentView(const ggml_tensor* t) {
  const auto* slow = t;
  const auto* fast = t;
  while (fast && fast->view_src) {
    slow = slow->view_src;
    fast = fast->view_src->view_src;
    if (slow == fast) return false;
  }
  for (; t; t = t->view_src) {
    if (!t->data || (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) ||
        reinterpret_cast<std::uintptr_t>(t->data) % 16 != 0)
      return false;
    const auto bytes = detail::Extent(t);
    if (!bytes) return false;
    if (const auto* parent = t->view_src) {
      if (!parent->data || (parent->type != GGML_TYPE_F16 && parent->type != GGML_TYPE_F32))
        return false;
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
           std::array<std::uint64_t, 4> nb) {
  if (!t || t->type != type || !CurrentView(t)) return false;
  for (std::size_t i = 0; i < ne.size(); ++i)
    if (t->ne[i] <= 0 || static_cast<std::uint64_t>(t->ne[i]) != ne[i] ||
        (ne[i] != 1 && t->nb[i] != nb[i]) || t->nb[i] > kIndexMax)
      return false;
  const auto bytes = detail::Extent(t);
  return bytes && *bytes <= kIndexMax;
}
}  // namespace
std::expected<void, KernelFailure> CheckOwnerCommonShape(const OwnerCommonShape& s) {
  // These are actual pinned MMA specializations. Softcap is compiled only for
  // D128/256/512 by the shared process_tile implementation.
  switch (s.head) {
    case 64:
    case 80:
    case 96:
    case 112:
    case 128:
    case 192:
    case 256:
    case 512:
      break;
    default:
      return Rejected("owner common MMA has no compiled head specialization");
  }
  if (!std::isfinite(s.softcap) || s.softcap < 0 ||
      (s.softcap != 0 && s.head != 128 && s.head != 256 && s.head != 512))
    return Rejected("owner common MMA requires a compiled finite nonnegative softcap");
  if (s.owners < 1 || s.owners > 4 || !s.rows || !s.heads || !s.kv_heads ||
      s.heads % s.kv_heads != 0 || !s.cells || s.cells % 256 != 0 || s.rows > kIndexMax - 31 ||
      s.heads > kIndexMax || s.kv_heads > kIndexMax || s.cells > kIndexMax - 255)
    return Rejected("owner common MMA has invalid carrier, GQA or padded extents");
  // Every executed Q/output, cache and mask fits the signed byte offsets in
  // pinned kernel expressions. Parent backing is independently checked and
  // need not fit this executed-view bound. Checked division avoids overflow.
  const auto fits = [](std::initializer_list<std::uint64_t> factors) {
    std::uint64_t bytes = 1;
    for (const auto f : factors) {
      if (f == 0 || f > kIndexMax / bytes) return false;
      bytes *= f;
    }
    return true;
  };
  const auto mask_rows = (s.rows + 31) / 32 * 32;
  if (!fits({s.head, s.rows, s.heads, s.owners, 4}) || !fits({s.head, s.kv_heads, s.cells, 2}) ||
      !fits({s.cells, mask_rows, s.owners, 2}))
    return Rejected("owner common MMA exceeds the pinned signed byte indexing");
  return {};
}
std::expected<void, KernelFailure> CheckFlashAttnOwnersCommon(const FlashAttnOwners& in) {
  if (!in.q || !in.mask || !in.k[0] || !in.output || in.bounded_roots ||
      in.logical_cohort != in.owner_count || in.owner_offset != 0 || in.output->view_src)
    return Rejected("owner common MMA requires a whole equal-width physical carrier");
  const OwnerCommonShape s{.head = static_cast<std::uint64_t>(in.q->ne[0]),
                           .rows = static_cast<std::uint64_t>(in.q->ne[1]),
                           .heads = static_cast<std::uint64_t>(in.q->ne[2]),
                           .kv_heads = static_cast<std::uint64_t>(in.k[0]->ne[2]),
                           .cells = static_cast<std::uint64_t>(in.mask->ne[0]),
                           .owners = in.owner_count,
                           .softcap = in.logit_softcap};
  if (auto checked = CheckOwnerCommonShape(s); !checked) return checked;
  const auto qr = s.head * s.heads * 4, kr = s.head * s.kv_heads * 2;
  const auto mr = (s.rows + 31) / 32 * 32;
  if (!Shape(in.q, GGML_TYPE_F32, {s.head, s.rows, s.heads, s.owners},
             {4, qr, s.head * 4, qr * s.rows}) ||
      !Shape(in.output, GGML_TYPE_F32, {s.head, s.heads, s.rows, s.owners},
             {4, s.head * 4, qr, qr * s.rows}) ||
      !Shape(in.mask, GGML_TYPE_F16, {s.cells, mr, 1, s.owners},
             {2, s.cells * 2, s.cells * mr * 2, s.cells * mr * 2}))
    return Rejected("owner common MMA requires current packed Q/mask/output views");
  std::array<const ggml_tensor*, 10> reads{in.q, in.mask};
  for (std::size_t o = 0; o < 4; ++o) {
    if (o >= in.owner_count) {
      if (in.k[o] || in.v[o]) return Rejected("owner common MMA has inactive roots");
      continue;
    }
    for (const auto* kv : {in.k[o], in.v[o]})
      if (!Shape(kv, GGML_TYPE_F16, {s.head, s.cells, s.kv_heads, 1},
                 {2, kr, s.head * 2, kr * s.cells}))
        return Rejected("owner common MMA requires equal-width current cell-major cache views");
    reads[2 + o] = in.k[o];
    reads[6 + o] = in.v[o];
  }
  for (const auto* read : reads)
    if (read && detail::Overlap(in.output, read))
      return Rejected("owner common MMA output overlaps a real operand");
  for (std::size_t a = 0; a < in.owner_count; ++a)
    for (std::size_t b = a + 1; b < in.owner_count; ++b)
      for (const auto* x : {in.k[a], in.v[a]})
        for (const auto* y : {in.k[b], in.v[b]})
          if (detail::Overlap(x, y)) return Rejected("owner common MMA cache owners overlap");
  return {};
}
std::expected<FlashAttnOwners, KernelFailure> FlashAttnOwnersCommonFromNode(ggml_tensor* node) {
  if (!node || LlmpOpOf(node) != LlmpOp::kFlashAttnOwners || node->view_src ||
      LlmpOpInt(node, 2) != 0 || LlmpOpInt(node, 4) != 0)
    return Rejected("not a whole equal-width owner carrier");
  for (int i = 5; i < 8; ++i)
    if (LlmpOpInt(node, i) != 0) return Rejected("owner common MMA has unknown parameters");
  const auto count = LlmpOpInt(node, 1);
  if (count < 0 || count > 3) return Rejected("owner common MMA has invalid root count");
  FlashAttnOwners in{.q = node->src[0],
                     .mask = node->src[1],
                     .output = node,
                     .logical_cohort = static_cast<std::uint32_t>(LlmpOpInt(node, 0)),
                     .owner_count = count == 0 ? 4U : static_cast<std::uint32_t>(count),
                     .logit_softcap = LlmpOpFloat(node, 3)};
  for (std::size_t o = 0; o < 4; ++o) {
    in.k[o] = node->src[2 + o];
    in.v[o] = node->src[6 + o];
  }
  if (auto checked = CheckFlashAttnOwnersCommon(in); !checked)
    return std::unexpected(checked.error());
  return in;
}
}  // namespace llmp::kernels::ggml
