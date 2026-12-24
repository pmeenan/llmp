// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/expert_slab.h"

#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <vector>

#include "engine/support.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"

namespace llmp::engine {

namespace {

using support::Error;
using support::Round;

}  // namespace

std::expected<LayerSlabs, std::string> ExpertSlabsOf(const artifact::Artifact& artifact,
                                                     std::uint64_t alignment) {
  LayerSlabs out;
  const auto arrays = artifact.expert_arrays();
  out.places.assign(artifact.groups().size(), GroupPlace::kDevice);
  out.pitch.assign(arrays.size(), 0);
  out.variable_stride.assign(arrays.size(), false);
  std::map<std::uint32_t, std::vector<std::uint32_t>> layers;
  for (std::uint32_t i = 0; i < arrays.size(); ++i) layers[arrays[i].layer].push_back(i);
  if (alignment == 0 || alignment % 16 != 0)
    return Error("expert slab alignment is not a positive multiple of 16");
  std::vector<bool> covered(artifact.groups().size(), false);
  for (const auto& [layer, list] : layers) {
    const auto& first = arrays[list.front()];
    if (!artifact.Selected(artifact.groups()[first.first_group].shard)) continue;
    bool heterogeneous = false;
    for (const auto index : list) {
      const auto& array = arrays[index];
      if (array.first_group != first.first_group || array.count != first.count)
        return Error(std::format("layer {}'s expert arrays differ in groups or experts", layer));
      if (array.is_heterogeneous()) heterogeneous = true;
    }
    const auto g = first.first_group;
    if (g >= artifact.groups().size() || first.count > artifact.groups().size() - g)
      return Error(std::format("layer {}'s expert arrays name missing groups", layer));
    const auto slice_quantum =
        [](const format::TensorFormat& fmt,
           format::PartRole part) -> std::expected<std::uint64_t, std::string> {
      const bool trellis =
          format::IsTrellisTiles(fmt.layout) &&
          (part == format::PartRole::kCodes || part == format::PartRole::kInputSigns ||
           part == format::PartRole::kOutputSigns || part == format::PartRole::kCodebookMarker ||
           part == format::PartRole::kBlockScales);
      const bool split =
          trellis ||
          ((fmt.layout == format::Layout::kSplit || fmt.layout == format::Layout::kScaleAtoms ||
            fmt.layout == format::Layout::kPermutedSplit) &&
           (part == format::PartRole::kCodes || part == format::PartRole::kBlockScales ||
            part == format::PartRole::kTensorScale || part == format::PartRole::kBiases ||
            part == format::PartRole::kZeros || part == format::PartRole::kInputOrder));
      if (!format::Validate(fmt) || fmt.shape.rank != 2 ||
          (!split &&
           (part != format::PartRole::kData || !format::IsSinglePartBlockOrDense(fmt.layout))))
        return Error("native expert slab needs a valid single-part block or split-part slice");
      if (split) return std::uint64_t{16};
      const auto block = format::BlockBytes(fmt.encoding);
      if (!block) return Error("native expert slice has no block geometry");
      return *block;
    };
    const auto combine = [](std::uint64_t current,
                            std::uint64_t block) -> std::optional<std::uint64_t> {
      if (block == 0 ||
          current / std::gcd(current, block) > std::numeric_limits<std::uint64_t>::max() / block)
        return std::nullopt;
      return std::lcm(current, block);
    };
    // Check if all group stored bytes match (if not, emit a variable-stride slab even when
    // slice formats happen to match).
    const auto stored0 = artifact.groups()[g].stored.value();
    for (std::uint32_t e = 0; e < first.count; ++e) {
      if (artifact.groups()[g + e].stored.value() != stored0) heterogeneous = true;
    }
    if (!heterogeneous) {
      std::uint64_t quantum = alignment;
      for (const auto index : list) {
        const auto& array = arrays[index];
        if (!array.format)
          return Error("native expert slab needs a valid single-part block or split-part slice");
        const auto block = slice_quantum(*array.format, array.part);
        if (!block) return Error(block.error());
        const auto next = combine(quantum, *block);
        if (!next) return Error("expert slab block alignment overflows");
        quantum = *next;
      }
      if (stored0 > std::numeric_limits<std::uint64_t>::max() - (quantum - 1))
        return Error(std::format("layer {}'s expert pitch overflows", layer));
      const SlabSpec slab{.first_group = g,
                          .count = first.count,
                          .stride = Round(stored0, quantum),
                          .alignment = alignment};
      for (const auto index : list) out.pitch[index] = slab.stride;
      for (std::uint32_t e = 0; e < slab.count; ++e) {
        if (slab.first_group + e < covered.size()) covered[slab.first_group + e] = true;
      }
      out.slabs.push_back(slab);
    } else {
      std::vector<std::uint64_t> strides(first.count, 0);
      for (std::uint32_t e = 0; e < first.count; ++e) {
        std::uint64_t quantum = alignment;
        for (const auto index : list) {
          const auto& array = arrays[index];
          if (!array.is_heterogeneous() && !array.format)
            return Error("native expert slab needs a valid single-part block or split-part slice");
          const auto block = slice_quantum(array.slice_format_at(e), array.part);
          if (!block) return Error(block.error());
          const auto next = combine(quantum, *block);
          if (!next) return Error("expert slab block alignment overflows");
          quantum = *next;
        }
        const auto stored_e = artifact.groups()[g + e].stored.value();
        if (stored_e > std::numeric_limits<std::uint64_t>::max() - (quantum - 1))
          return Error(std::format("layer {}'s expert pitch overflows", layer));
        strides[e] = Round(stored_e, quantum);
        if (g + e < covered.size()) covered[g + e] = true;
      }
      for (const auto index : list) out.variable_stride[index] = true;
      out.slabs.push_back(SlabSpec{.first_group = g,
                                   .count = first.count,
                                   .stride = 0,
                                   .alignment = alignment,
                                   .strides = std::move(strides)});
    }
  }
  for (std::size_t g = 0; g < out.places.size(); ++g) {
    if (!artifact.Selected(artifact.groups()[g].shard)) {
      out.places[g] = GroupPlace::kNone;
      continue;
    }
    if (artifact.groups()[g].kind != artifact::GroupKind::kExpert) continue;
    if (!covered[g]) return Error(std::format("expert group {} is in no slab", g));
    out.places[g] = GroupPlace::kNone;
  }
  return out;
}

}  // namespace llmp::engine
