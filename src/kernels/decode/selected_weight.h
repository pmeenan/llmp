// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_DECODE_SELECTED_WEIGHT_H_
#define LLMP_KERNELS_DECODE_SELECTED_WEIGHT_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "kernels/common/selected_operation.h"
#include "kernels/common/tensor_ref.h"
#include "kernels/decode/products.h"

namespace llmp::kernels::decode::detail {
using Failure = kernels::KernelFailure;
inline std::unexpected<Failure> RefuseWeight(const char* text) {
  return std::unexpected(Failure{.detail = text});
}
inline bool NativeType(StorageType type, const format::TensorFormat& f) {
  switch (f.encoding) {
    case format::Encoding::kBF16:
      return type == StorageType::kBF16;
    case format::Encoding::kF16:
      return type == StorageType::kF16;
    case format::Encoding::kQ8_0:
      return type == StorageType::kQ8_0;
    case format::Encoding::kNvfp4:
      return type == StorageType::kNvfp4;
    case format::Encoding::kQ1_0:
      return type == StorageType::kQ1_0;
    case format::Encoding::kIQ1_M:
      return type == StorageType::kIq1M;
    case format::Encoding::kTQ1_0:
      return type == StorageType::kTq1_0;
    case format::Encoding::kTQ2_0:
      return type == StorageType::kTq2_0;
    case format::Encoding::kQ8_1:
      return type == StorageType::kQ8_1;
    case format::Encoding::kQ8_K:
      return type == StorageType::kQ8_K;
    default:
      return false;
  }
}
inline bool NativeType(const TensorRef& t, const format::TensorFormat& f) {
  return t && NativeType(t.facts().type, f);
}
struct WeightGeometry {
  format::TensorFormat format{};
  format::TensorFormat stored_format{};
  std::array<TensorRef, format::PartList::kMax> parts{};
  std::array<format::PartRole, format::PartList::kMax> roles{};
  std::array<StorageType, format::PartList::kMax> types{};
  std::array<std::array<std::int64_t, 4>, format::PartList::kMax> ne{};
  std::array<std::array<std::uint64_t, 4>, format::PartList::kMax> nb{};
  std::size_t count = 0;
  bool regrouped = false;

  SelectedRowRange Range(std::uint64_t m) const {
    const std::uint64_t rows = format.shape.ne[1];
    return regrouped ? SelectedRowRange{.matrix = 0, .first = m * rows, .rows = rows}
                     : SelectedRowRange{.matrix = m, .first = 0, .rows = rows};
  }
};
inline std::expected<WeightGeometry, Failure> WeightOf(const SelectedOperand& w) {
  const auto& logical = w.desc.format;
  const auto& stored = w.regrouped_weight ? w.regrouped_weight->stored_format : logical;
  const auto decoder = DecoderOf(stored);
  const auto logical_decoder = DecoderOf(logical);
  const auto extents = format::PartsOf(stored);
  if (auto ok = format::Validate(logical); !ok)
    return RefuseWeight("selected decoder weight format or index range is unsupported");
  if (!decoder || !logical_decoder || *decoder != *logical_decoder || !extents ||
      stored.shape.ne[0] >= (1ULL << 30) || stored.shape.ne[1] >= (1ULL << 31) ||
      stored.shape.ne[0] % DecoderKMultiple(*decoder))
    return RefuseWeight("selected decoder weight format or index range is unsupported");

  if (w.regrouped_weight) {
    if (!w.desc.is_view() || w.desc.view_offset != 0 ||
        (!ir::RowAddressable(stored) && !ir::Fp8BlockRegroupable(stored, logical.shape)))
      return RefuseWeight(
          "regrouped weight view offset must be 0 and stored format must be row addressable");
    if (logical.encoding != stored.encoding || logical.layout != stored.layout ||
        logical.params != stored.params || logical.shape.ne[0] != stored.shape.ne[0] ||
        logical.shape.ne[1] == 0 || format::Matrices(stored) != 1)
      return RefuseWeight("regrouped weight format attributes or matrices mismatch");
    const std::uint64_t logical_matrices = format::Matrices(logical);
    std::uint64_t total_rows = 0;
    if (__builtin_mul_overflow(logical.shape.ne[1], logical_matrices, &total_rows) ||
        total_rows != stored.shape.ne[1] ||
        w.regrouped_weight->logical_matrices.size() != logical_matrices)
      return RefuseWeight("regrouped weight row count or logical matrices count mismatch");
    for (std::uint64_t m = 0; m < logical_matrices; ++m) {
      const SelectedRowRange expected{
          .matrix = 0, .first = m * logical.shape.ne[1], .rows = logical.shape.ne[1]};
      if (w.regrouped_weight->logical_matrices[m] != expected)
        return RefuseWeight("regrouped weight row range mismatch");
    }
  } else {
    if (ir::UnitBytes(logical) == 0 && w.desc.is_view())
      return RefuseWeight("an unauthenticated multipart weight view cannot be read directly");
  }

  const bool native = w.parts.empty();
  if ((native && (extents->size() != 1 || (*extents)[0].role != format::PartRole::kData ||
                  !ir::IsContiguous(w.desc))) ||
      (!native && w.parts.size() != extents->size()))
    return RefuseWeight("selected decoder needs every physical weight part exactly once");

  if (native && w.regrouped_weight) {
    const TensorRef physical = w.regrouped_weight->stored_tensor;
    if (!w.tensor || !physical || w.tensor.facts().data != physical.facts().data ||
        w.tensor.facts().bytes != physical.facts().bytes)
      return RefuseWeight("regrouped native weight physical storage mismatch");
    for (std::size_t d = 0; d < 4; ++d) {
      if (std::cmp_not_equal(w.tensor.facts().ne[d], logical.shape.ne[d]))
        return RefuseWeight("regrouped native weight logical dimensions mismatch");
    }
  }

  WeightGeometry g;
  g.format = logical;
  g.stored_format = stored;
  g.regrouped = w.regrouped_weight.has_value();
  g.count = extents->size();
  for (std::size_t i = 0; i < g.count; ++i) {
    const auto& e = (*extents)[i];
    TensorRef t = (native && w.regrouped_weight) ? w.regrouped_weight->stored_tensor : w.tensor;
    if (!native) {
      const auto at = std::ranges::find(w.parts, e.role, &SelectedPart::role);
      if (at == w.parts.end() || std::ranges::count(w.parts, e.role, &SelectedPart::role) != 1)
        return RefuseWeight("selected decoder weight part missing or duplicated");
      t = at->tensor;
    }
    if (!t) return RefuseWeight("selected decoder weight part physical extent differs");
    const auto facts = t.facts();
    if (!facts.contiguous || facts.bytes < e.bytes || facts.bytes > e.readable)
      return RefuseWeight("selected decoder weight part physical extent differs");
    if (native) {
      if (!NativeType(facts.type, stored))
        return RefuseWeight("selected decoder native scalar type differs");
      for (std::size_t d = 0; d < 4; ++d)
        if (std::cmp_not_equal(facts.ne[d], stored.shape.ne[d]))
          return RefuseWeight("selected decoder native weight dimensions differ");
    } else if (facts.type != StorageType::kI8 &&
               (e.role != format::PartRole::kTensorScale || facts.type != StorageType::kF32)) {
      return RefuseWeight("selected decoder raw weight part has the wrong scalar type");
    }
    g.parts[i] = t;
    g.roles[i] = e.role;
    g.types[i] = facts.type;
    g.ne[i] = facts.ne;
    g.nb[i] = facts.nb;
  }
  return g;
}
inline std::expected<std::array<DevicePart, format::PartList::kMax>, Failure> BindWeightParts(
    const WeightGeometry& g) {
  std::array<DevicePart, format::PartList::kMax> parts{};
  for (std::size_t i = 0; i < g.count; ++i) {
    if (!g.parts[i])
      return RefuseWeight("selected decoder weight binding or physical geometry changed");
    const auto t = g.parts[i].facts();
    if (t.type != g.types[i] || t.ne != g.ne[i] || t.nb != g.nb[i] || !t.current || !t.extent ||
        t.data == nullptr)
      return RefuseWeight("selected decoder weight binding or physical geometry changed");
    const auto address = AddressOf(t);
    if (t.bytes > UINT64_MAX - address)
      return RefuseWeight("selected decoder weight address overflows");
    parts[i] = {g.roles[i], t.data, t.bytes};
  }
  // Every stored matrix is checked before any kernel can be queued.
  for (std::uint64_t m = 0; m < format::Matrices(g.stored_format); ++m) {
    if (auto operand = OperandOf({g.stored_format, std::span(parts).first(g.count), m}); !operand)
      return std::unexpected(Failure{.detail = operand.error()});
  }
  for (std::uint64_t m = 0; m < format::Matrices(g.format); ++m) {
    const auto range = g.Range(m);
    auto operand = OperandOf({g.stored_format, std::span(parts).first(g.count), range.matrix});
    if (!operand || range.rows == 0 || range.first > operand->rows ||
        range.rows > operand->rows - range.first)
      return RefuseWeight("selected decoder weight matrix row range is out of bounds");
  }
  return parts;
}
}  // namespace llmp::kernels::decode::detail
#endif
