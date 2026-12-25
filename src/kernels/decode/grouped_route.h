// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A grouped product's worklist built on the device from the router's IDs, for
// resident experts (every expert's parts at a fixed pitch from expert 0's):
// no host round trip, so the preparation and the product capture into a
// graph. CUDA builds only.
//
// One block counts each expert's pairs, compacts the experts that have any
// into `groups` slots in ascending expert order (slot c's descriptor is
// expert e's operand: expert 0's with each part pointer moved e times its
// pitch; `offsets[c]` its first sorted pair), and scatters every pair to its
// expert's run: `pair_rows` the pair's input row (its token, or its slot
// with one input row a slot), `pair_out` its output row (its slot). Unused
// slots get an empty run and a zero descriptor, which the grouped template
// skips. Pairs within an expert's run are in no fixed order; the grouped
// product is row-invariant, so its outputs do not depend on it. An ID outside
// [0, experts) drops its pair: its output row, when `y` is given, is zeroed.
// The compaction is a block-wide scan (each thread a run of experts).
#ifndef LLMP_KERNELS_DECODE_GROUPED_ROUTE_H_
#define LLMP_KERNELS_DECODE_GROUPED_ROUTE_H_

#include <cstdint>

#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"

namespace llmp::kernels::decode {

inline constexpr std::uint32_t kMaxResidentExperts = 4096;
// Above this pair count (with work_counts scratch supplied), route preparation
// runs multi-CTA histogram and scatter passes around the expert compaction.
inline constexpr std::uint32_t kMultiCtaRouteMinPairs = 4096;

struct ResidentRoute {
  Operand first{};               // expert 0's operand
  std::uint64_t data_pitch = 0;  // bytes an expert, for each non-null pointer
  std::uint64_t scales_pitch = 0;
  std::uint64_t tensor_scale_pitch = 0;
  std::uint64_t biases_pitch = 0;
  std::uint64_t input_order_pitch = 0;  // kAffinePermuted's input order (D-133)
  std::uint32_t experts = 0;            // at most kMaxResidentExperts
  const std::int32_t* ids = nullptr;    // [used, tokens] I32
  std::uint64_t ids_stride = 0;         // elements between tokens' IDs
  std::uint32_t used = 0;
  std::uint32_t tokens = 0;
  bool per_slot_input = false;        // input rows are slots, not tokens
  std::uint32_t groups = 0;           // min(experts, used * tokens)
  Operand* descriptors = nullptr;     // [groups]
  std::int32_t* offsets = nullptr;    // [groups + 1]
  std::int32_t* pair_rows = nullptr;  // [used * tokens]
  std::int32_t* pair_out = nullptr;   // [used * tokens]
  // The product's output: pair p's row at y + p · y_stride, its first
  // `y_outputs` values; null: dropped pairs' rows are left as they are.
  // When `y_bf16` is set, `y` is null and `y_bf16` holds BF16 elements.
  float* y = nullptr;
  void* y_bf16 = nullptr;
  std::uint64_t y_stride = 0;
  std::uint32_t y_outputs = 0;
  // A second weight over the same route (fused.mul_mat_id_glu's up, Q35FUSE):
  // slot c's descriptor at second_descriptors[c], expert e's operand made as
  // the first weight's from second_first and the second pitches; null: none.
  Operand* second_descriptors = nullptr;
  Operand second_first{};
  std::uint64_t second_data_pitch = 0;
  std::uint64_t second_scales_pitch = 0;
  std::uint64_t second_tensor_scale_pitch = 0;
  std::uint64_t second_biases_pitch = 0;
  std::uint64_t second_input_order_pitch = 0;
  // Optional compacted tile-descriptor table (tile_descs[0..*tile_count - 1],
  // capacity MaxGroupedTiles(used * tokens, groups, tile_m)) for zero-empty-CTA
  // grouped pipe launches. Both pointers must be set together with tile_m > 0.
  GroupedTileDesc* tile_descs = nullptr;
  std::uint32_t* tile_count = nullptr;
  std::uint32_t tile_m = 0;
  // Optional per-expert F32 scalar scale for the second weight (ungated kRelu2
  // up_scale, length `experts`), compacted slot-for-slot into `second_scales_out`
  // (length `groups`). Both pointers must be set together or both null.
  const float* second_scale_src = nullptr;
  float* second_scales_out = nullptr;
  const float* gate_scale_src = nullptr;
  float* gate_scales_out = nullptr;
  // Optional device scratch of 2 * experts I32 entries used by the multi-CTA
  // histogram + scatter path when used * tokens > kMultiCtaRouteMinPairs.
  std::int32_t* work_counts = nullptr;
  // Optional active-expert index table ([groups] U32): slot c holds the
  // expert index e assigned to slot c, or UINT32_MAX for unused slots.
  // When populated by PrepareResidentRoute, PrepareResidentDescriptorsOnly
  // can rebuild another weight's descriptors over the same route in 1 launch.
  std::uint32_t* active_experts = nullptr;
  // Optional third weight over the same route (e.g. a paired down_proj sharing
  // gate_up's route): slot c's descriptor at third_descriptors[c], built from
  // third_first and the third pitches in the same launch as the first/second
  // weights; null: none.
  Operand* third_descriptors = nullptr;
  Operand third_first{};
  std::uint64_t third_data_pitch = 0;
  std::uint64_t third_scales_pitch = 0;
  std::uint64_t third_tensor_scale_pitch = 0;
  std::uint64_t third_biases_pitch = 0;
  std::uint64_t third_input_order_pitch = 0;
  // Optional dropped-row output zeroing for the third weight: pair p's row at
  // third_y + p * third_y_stride (or third_y_bf16), its first third_y_outputs
  // values; null: none.
  float* third_y = nullptr;
  void* third_y_bf16 = nullptr;
  std::uint64_t third_y_stride = 0;
  std::uint32_t third_y_outputs = 0;
};

// Queues the preparation on `stream`; refuses, with nothing queued, sizes the
// kernel cannot index or null buffers.
Status PrepareResidentRoute(const ResidentRoute& route, Stream stream);

// Rebuilds `route.descriptors` from `route.active_experts` (and zeroes dropped
// output rows if `route.offsets[route.groups] < used * tokens`), reusing the
// offsets, pair_out, and tile table already prepared for the same `ids`.
Status PrepareResidentDescriptorsOnly(const ResidentRoute& route, Stream stream);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_GROUPED_ROUTE_H_
