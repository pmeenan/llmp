// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_IMPORT_PART_SLICER_H_
#define LLMP_IMPORT_PART_SLICER_H_
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "format/tensor_format.h"
namespace llmp::import {
// One rank owns [skip, skip + width) in every period of the source.
struct PartStripes {
  std::uint64_t period = 0, skip = 0, width = 0, bytes = 0, readable = 0;
  // FITQ sign vectors round up to a full word independently per matrix.
  std::uint64_t source_stride = 0, local_stride = 0;
  template <typename Emit>
  bool Visit(std::uint64_t at, std::span<const std::byte> payload, Emit emit) const {
    if (!period || at > bytes || payload.size() > bytes - at) return false;
    const auto end = at + payload.size();
    const auto stride = source_stride ? source_stride : bytes;
    for (auto matrix = at / stride; matrix * stride < end; ++matrix) {
      auto base = matrix * stride;
      auto first = (std::max(at, base) - base) / period;
      for (auto i = first; i < stride / period && base + i * period < end; ++i) {
        auto start = base + i * period + skip;
        auto lo = std::max(at, start), hi = std::min(end, start + width);
        if (lo < hi && !emit(matrix * local_stride + i * width + (lo - start),
                             payload.subspan(lo - at, hi - lo)))
          return false;
      }
    }
    return true;
  }
};
std::optional<PartStripes> SlicePartStripes(const format::TensorFormat& global,
                                            format::PartRole role, std::uint8_t dim,
                                            std::uint32_t rank, std::uint32_t ways,
                                            std::uint8_t stacked = 1);
// Input may include the source's readable tail. Output always includes a fresh
// zero tail sized for the local format.
std::optional<std::vector<std::byte>> SlicePartBytes(const format::TensorFormat& global,
                                                     format::PartRole role,
                                                     std::span<const std::byte> src,
                                                     std::uint8_t dim, std::uint32_t rank,
                                                     std::uint32_t ways, std::uint8_t stacked = 1);
}  // namespace llmp::import
#endif
