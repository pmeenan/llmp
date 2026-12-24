// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_PLANNER_LOCAL_STEP_H_
#define LLMP_PLANNER_LOCAL_STEP_H_
#include "components/step.h"
#include "planner/partition.h"

namespace llmp::planner {
// Partition assigns new tensor IDs. Keep the semantic bindings of each
// surviving leaf and resolve outputs from the placement map, never by order.
inline std::expected<components::StepGraph, std::string> LocalStep(
    const components::StepGraph& whole, DeviceGraph& device, std::span<const PlacedTensor> outputs,
    bool local_side_rows = false) {
  if (!whole.owner_products.empty())
    return std::unexpected("partition does not bind owner products");
  components::StepGraph local{
      .graph = std::move(device.graph), .inputs = {}, .weights = {}, .state = {}};
  for (const auto& leaf : device.leaves) {
    if (leaf.slice.row_offset && !local_side_rows)
      return std::unexpected("partition needs side row rebasing");
    auto bind = [&](const auto& source, auto& dest) {
      for (const auto& binding : source) {
        if (binding.tensor != leaf.source) continue;
        dest.push_back(binding);
        dest.back().tensor = leaf.local;
      }
    };
    bind(whole.inputs, local.inputs);
    bind(whole.weights, local.weights);
    bind(whole.state, local.state);
  }
  auto output = [&](ir::TensorId source, ir::TensorId& target) {
    if (!source.valid()) return true;
    bool found = false;
    for (const auto& placed : outputs) {
      if (placed.source != source) continue;
      // Only the output owner reads back a result. Peers still run every collective.
      found = true;
      if (placed.device != device.device) continue;
      target = placed.local;
      return true;
    }
    return found;
  };
  if (!output(whole.logits, local.logits) || !output(whole.greedy, local.greedy) ||
      !output(whole.sampled, local.sampled) || !output(whole.hidden, local.hidden) ||
      !output(whole.features, local.features) || !output(whole.confidence, local.confidence))
    return std::unexpected("partition missing rank-local step output");
  for (const auto& save : whole.saves) {
    if (std::ranges::none_of(outputs, [&](const auto& placed) {
          return placed.source == save.tensor && placed.device == device.device;
        }))
      continue;
    auto& bound = local.saves.emplace_back(save);
    bound.tensor = {};
    bound.rows = {};
    for (const auto& placed : outputs)
      if (placed.source == save.tensor && placed.device == device.device)
        bound.tensor = placed.local;
    for (const auto& leaf : device.leaves)
      if (leaf.source == save.rows) bound.rows = leaf.local;
    if (!bound.tensor.valid() || !bound.rows.valid())
      return std::unexpected("partition missing rank-local commit save or store indices");
  }
  return local;
}
}  // namespace llmp::planner
#endif
