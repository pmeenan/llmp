// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/part_slicer.h"

#include <algorithm>
#include <cstring>
namespace llmp::import {
std::optional<PartStripes> SlicePartStripes(const format::TensorFormat& global,
                                            format::PartRole role, std::uint8_t dim,
                                            std::uint32_t rank, std::uint32_t ways,
                                            std::uint8_t stacked) {
  using enum format::PartRole;
  using enum format::Layout;
  if (rank >= ways || !stacked || (stacked > 1 && global.stacked > 1 && stacked != global.stacked))
    return {};
  auto f = global;
  if (dim == 1) f.stacked = std::max(stacked, f.stacked);
  auto local = format::SliceFormat(f, dim, ways);
  if (!local) return {};
  // This copier emits one contiguous stripe per row. Even if a future
  // format supports repacking, it cannot split codes from their scales
  // or reconstruct a trellis ring across ranks here.
  if (ways > 1 && dim == 0 &&
      (f.layout == kRowInterleaved ||
       (f.layout == kSplit && f.encoding == format::Encoding::kFitqTrellis &&
        local->shape.ne[0] % 256 != 0)))
    return {};
  auto whole = format::PartsOf(global);
  if (!whole) return {};
  auto a = whole->Find(role), b = format::PartsOf(*local)->Find(role);
  if (!a || !b) return {};

  if (ways == 1 ||
      (dim < 2 &&
       (role == kTensorScale || role == kCodebookMarker ||
        (dim == 1 && (role == kInputSigns || role == kInputOrder)) ||
        (dim == 0 && (role == kOutputSigns ||
                      (role == kBlockScales && f.encoding == format::Encoding::kFitqTrellis)))))) {
    if (a->bytes != b->bytes) return {};
    return PartStripes{a->bytes, 0, a->bytes, a->bytes, b->readable};
  }
  // Count the physical rows intersected by the cut. Each contributes one
  // contiguous stripe per band, including when the tile grid is transposed.
  const auto& ne = f.shape.ne;
  std::uint64_t stripes = dim == 3 ? 1 : ne[3];
  if (dim < 2) {
    stripes *= ne[2];
    if (dim == 1) stripes *= f.stacked;
    if (f.layout == kFitqTiles && (role == kInputSigns || role == kOutputSigns)) {
      auto bands = dim == 1 ? f.stacked : 1U;
      auto width = local->shape.ne.at(dim) / bands / 8;
      return PartStripes{width * ways,
                         width * rank,
                         width,
                         a->bytes,
                         b->readable,
                         a->bytes / (ne[2] * ne[3]),
                         b->bytes / (ne[2] * ne[3])};
    }
    if (role == kCodes &&
        (f.layout == kExl3Tiles ||
         (f.layout == kFitqTiles && f.params.fitq_code != format::FitqCode::kPlain8))) {
      bool transposed = f.layout == kExl3Tiles || f.params.fitq_input_major;
      if (transposed && dim == 1) stripes *= ne[0] / 16;
      if (!transposed && dim == 0) stripes *= ne[1] / 16;
    } else if (dim == 0 && role != kInputSigns && role != kInputOrder) {
      if (f.layout == kTfq6Tiles)
        stripes *= ne[1] / 128;
      else if (f.layout == kScaleAtoms && role == kBlockScales)
        stripes *= (ne[1] + 127) / 128;
      else if (f.encoding == format::Encoding::kFp8Scaled && role == kBlockScales)
        stripes *= format::Fp8ScaleShapeOf(f)->ne[1];
      else
        stripes *= ne[1];
    }
  }
  if (!stripes || a->bytes % ways || a->bytes / ways != b->bytes || b->bytes % stripes) return {};
  auto width = b->bytes / stripes;
  return PartStripes{width * ways, width * rank, width, a->bytes, b->readable};
}
std::optional<std::vector<std::byte>> SlicePartBytes(const format::TensorFormat& global,
                                                     format::PartRole role,
                                                     std::span<const std::byte> src,
                                                     std::uint8_t dim, std::uint32_t rank,
                                                     std::uint32_t ways, std::uint8_t stacked) {
  auto stripes = SlicePartStripes(global, role, dim, rank, ways, stacked);
  auto original = format::PartsOf(global);
  if (!original) return {};
  auto a = original->Find(role);
  if (!a || (src.size() != a->bytes && src.size() != a->readable)) return {};
  if (!stripes) return {};
  std::vector<std::byte> out(stripes->readable);
  if (!stripes->Visit(0, src.first(a->bytes),
                      [&](std::uint64_t offset, std::span<const std::byte> piece) {
                        std::memcpy(out.data() + offset, piece.data(), piece.size());
                        return true;
                      }))
    return {};
  return out;
}
}  // namespace llmp::import
