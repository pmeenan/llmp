// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_ENGINE_STEP_INPUTS_H_
#define LLMP_ENGINE_STEP_INPUTS_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>

#include "engine/injected_rows.h"
#include "kernels/common/step_program.h"
#include "planner/step_shape.h"

namespace llmp::engine::step_inputs {

// Canonical host staging shared by ordinary steps and internal commits.
std::expected<void, std::string> WriteRows(std::span<std::byte> out,
                                           std::span<const std::int32_t> values);
// `spans`: a spans mask's segment's bidirectional spans (kernels::
// InputSlot::spans; ir/op.h kMaskBuild's q_end), in its rows.
std::expected<void, std::string> WriteComputed(const kernels::InputSlot& input,
                                               const planner::StepShape& shape,
                                               std::span<std::byte> out,
                                               std::span<const RowSpan> spans = {});

// Injected rows' inputs (components/step.h kEmbeds, kEmbedRows, kSpanEnds)
// from each segment's injected rows and spans (SegmentWork's, in the
// shape's segment order): a segment's values, its other rows zero; each
// step row's row of the embedding's rows then the embeds segments' values;
// a segment's rows' last seen positions.
std::expected<void, std::string> WriteEmbeds(std::span<const InjectedRows> injected,
                                             std::uint32_t rows, std::span<std::byte> out);
std::expected<void, std::string> WriteEmbedRows(
    const planner::StepShape& shape, std::span<const std::span<const InjectedRows>> injected,
    std::span<std::byte> out);
std::expected<void, std::string> WriteSpanEnds(const planner::Segment& segment,
                                               std::span<const RowSpan> spans,
                                               std::span<std::byte> out);
// Joined additive per-layer injected rows (kernels::InputKind::kLayerEmbeds,
// F32 [width, total_rows]): copies slice `layer_index` of each segment's
// injected rows into its prompt positions, leaving all other rows zero.
std::expected<void, std::string> WriteLayerEmbeds(
    const planner::StepShape& shape, std::span<const std::span<const InjectedRows>> injected,
    std::uint32_t layer_index, std::span<std::byte> out);

// A positions input (kernels::InputKind::kPositions): its `sections` copies
// one after another, each the rows of its segment (or, joined, of every
// segment in order) at their rotary positions under each segment's rotary
// map (`rotary`, SegmentWork's, in the shape's segment order; RotaryGrid),
// a one-section input every row's cell whatever its map.
std::expected<void, std::string> WritePositions(
    const kernels::InputSlot& input, const planner::StepShape& shape,
    std::span<const std::span<const RotaryGrid>> rotary, std::span<std::byte> out,
    std::span<const std::span<const std::uint32_t>> packed_lengths = {},
    std::span<const std::span<const std::int32_t>> explicit_positions = {});

// A block-positions input (kernels::InputKind::kBlockPositions): its `sections`
// copies one after another, each the `read` blocks' first cells
// ((first_block + i) * block, with first_block = past / block when
// `step_window` is set, else 0) at their rotary positions under the segment's
// rotary map (`rotary`), or the cell itself when the map is empty or
// `sections <= 1`.
std::expected<void, std::string> WriteBlockPositions(
    const kernels::InputSlot& input, const planner::StepShape& shape,
    std::span<const std::span<const RotaryGrid>> rotary, std::span<std::byte> out);

// Per-row sequence bounds (kernels::InputKind::kSequenceBounds, I32 [2, rows]):
// writes [start, end) for every step row, splitting packed stateless segments
// by `packed_lengths[s]` and using the full segment range otherwise.
std::expected<void, std::string> WriteSequenceBounds(
    const planner::StepShape& shape, std::span<const std::span<const std::uint32_t>> packed_lengths,
    std::span<std::byte> out);

// Explicit sparse readout row indices (kernels::InputKind::kOutputRows):
// segment-local indices in [0, segment.rows) mapped into joined step rows.
std::expected<void, std::string> WriteOutputRows(
    const planner::StepShape& shape,
    std::span<const std::span<const std::int32_t>> explicit_output_rows, std::span<std::byte> out);

// Decision attention 1D tag pairs (I32 [2, count]), padded with -1 owner_id
// for trailing unused elements if the slot is wider than `tags`.
std::expected<void, std::string> WriteDecisionTags(std::span<const std::int32_t> tags,
                                                   std::uint64_t expected_pairs,
                                                   std::span<std::byte> out);

// Selected candidate label token IDs (I32 [expected_count]).
std::expected<void, std::string> WriteLabelIds(std::span<const std::int32_t> ids,
                                               std::uint64_t expected_count,
                                               std::span<std::byte> out);

}  // namespace llmp::engine::step_inputs

#endif  // LLMP_ENGINE_STEP_INPUTS_H_
