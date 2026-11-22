// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_COMPONENTS_SPATIAL_STREAM_H_
#define LLMP_COMPONENTS_SPATIAL_STREAM_H_

#include "components/spatial.h"

namespace llmp::components {
// Shared adapters for definitions that reuse their stream arithmetic in a WHCN graph.
// Definitions choose layouts; the compiler never infers them from a component name.
enum class SpatialStreamLayout { kWhcn, kChannelRows, kChannelFirst };
std::expected<SpatialValue, std::string> EmitSpatialStream(SpatialFragment& f,
                                                           SpatialStreamLayout input,
                                                           SpatialStreamLayout output,
                                                           bool auxiliary_channel_rows = false);
template <SpatialStreamLayout Input = SpatialStreamLayout::kWhcn,
          SpatialStreamLayout Output = Input, bool AuxiliaryChannelRows = false>
std::expected<SpatialValue, std::string> EmitSpatialStream(SpatialFragment& fragment) {
  return EmitSpatialStream(fragment, Input, Output, AuxiliaryChannelRows);
}

SpatialShape CarrySpatialShape(const ComponentDef& def, SpatialShape source_shape);
std::vector<double> ToChannelRows(std::span<const double> whcn, SpatialShape s);
std::vector<double> FromChannelRows(std::span<const double> rows, SpatialShape s);
// Validate extents, then optionally bind role-ordered reference weights.
std::expected<SpatialShape, std::string> ValidateSpatialReference(SpatialRefIO& io);
std::expected<RefIO, std::string> PrepareSpatialReference(SpatialRefIO& io);
std::expected<void, std::string> RunSpatialStreamReference(SpatialRefIO& io, bool channel_rows,
                                                           bool auxiliary_channel_rows);
// A reference of several images (io.shape.images > 1) run image by image:
// each image's input, its plane of the auxiliary and the carry where their
// images match the input's (else the whole operand, shared), outputs
// concatenated image after image. One image runs `run` as is.
std::expected<void, std::string> RunPerImageReference(
    SpatialRefIO& io, const std::function<std::expected<void, std::string>(SpatialRefIO&)>& run);
template <bool ChannelRows = true, bool AuxiliaryChannelRows = false>
std::expected<void, std::string> RunSpatialStreamReference(SpatialRefIO& io) {
  return RunSpatialStreamReference(io, ChannelRows, AuxiliaryChannelRows);
}
}  // namespace llmp::components
#endif  // LLMP_COMPONENTS_SPATIAL_STREAM_H_
