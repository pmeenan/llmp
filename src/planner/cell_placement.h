// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_PLANNER_CELL_PLACEMENT_H_
#define LLMP_PLANNER_CELL_PLACEMENT_H_

#include <algorithm>
#include <cstdint>
#include <expected>
#include <set>
#include <string>

#include "artifact/artifact.h"
#include "planner/partition.h"

namespace llmp::planner {

// The cut between equal head counts need not bisect the row range.
inline std::expected<StageModel, std::string> CellModelOf(
    const artifact::Artifact& source, const spec::ModelSpec& spec, std::uint16_t stage,
    std::span<const components::BoundTensor> tensors) {
  auto model = ModelOf(spec, stage, tensors);
  if (!model || source.cells().empty()) return model;
  for (const auto& in : model->instances.side) {
    if (in.def->kind != "side.ngram") continue;
    auto& table = model->roles.at(in.index).at(0);
    auto id = source.FindResource(table.name);
    if (!id) continue;
    const auto& resource = source.resources()[*id];
    if (!resource.is_external()) continue;
    const auto& ref = source.external_tables()[*resource.external_table];
    if (ref.segments.size() == 2)
      table.side_cut = ref.segments[1].first_row;
    else if (ref.segments.size() == 1 && resource.slice)
      table.side_cut =
          resource.slice->band ? ref.segments[0].first_row : ref.segments[0].valid_rows;
  }
  return model;
}
inline std::expected<std::map<std::string, artifact::TensorSliceRecord>, std::string> LocalSlices(
    const StageModel& model, const Assignment& assignment, std::uint32_t device_id) {
  std::map<std::string, artifact::TensorSliceRecord> local;
  std::set<std::string> whole;
  const auto& devices = assignment.topology.devices;
  auto member = std::ranges::find_if(devices, [&](const auto& d) { return d.id == device_id; });
  if (member == devices.end()) return std::unexpected("unknown topology device");
  const auto rank = static_cast<std::uint32_t>(member - devices.begin());
  const auto& instances = model.instances;
  std::vector<const components::Instance*> ordered;
  if (instances.embedding) ordered.push_back(&*instances.embedding);
  for (const auto& in : instances.side) ordered.push_back(&in);
  if (instances.mixing) ordered.push_back(&*instances.mixing);
  for (const auto& layer : instances.layers)
    for (const auto& in : layer) ordered.push_back(&in);
  if (instances.final_norm) ordered.push_back(&*instances.final_norm);
  if (instances.output) ordered.push_back(&*instances.output);
  for (const auto* instance : ordered) {
    const auto& in = *instance;
    auto p = assignment.Find(in.index);
    if (!p) return std::unexpected("missing component placement");
    if (!std::ranges::contains(p->devices, device_id)) continue;
    if (p->option == kWhole) {
      for (const auto& weight : in.ref->weights) whole.insert(weight.tensor);
      continue;
    }
    if (p->devices.size() != 2 || p->option >= in.def->splits.size())
      return std::unexpected("invalid component placement");
    for (const auto& weight : in.ref->weights) {
      auto role = components::RoleIndex(*in.def, weight.role);
      if (!role) return std::unexpected("missing placement role");
      bool sliced = false;
      for (auto split : in.def->splits[p->option].weights) {
        if (split.role != *role || split.dim == 0xff) continue;
        sliced = true;
        if (split.dim > 2 ||
            (split.dim == 2 && weight.experts && p->split != components::SplitKind::kExperts))
          return std::unexpected("unsupported split axis for " + weight.tensor);
        artifact::TensorSliceRecord request{
            .dim = split.dim, .band = rank, .bands = 2, .stacked = split.stacked};
        auto [it, added] = local.emplace(weight.tensor, request);
        if (!added && it->second != request)
          return std::unexpected("incompatible shared tensor cuts");
      }
      if (!sliced) whole.insert(weight.tensor);
    }
  }
  // A shared leaf uses a view for its split readers, in either reader order.
  for (const auto& name : whole) local.erase(name);
  return local;
}

// Bands and expert halves follow topology rank, even for reversed stages.
inline std::expected<std::string, std::string> CellClosure(const artifact::Artifact& artifact,
                                                           const StageModel& model,
                                                           const Assignment& assignment,
                                                           std::uint32_t device) {
  std::string mask(artifact.cells().size(), '1');
  auto cuts = LocalSlices(model, assignment, device);
  if (!cuts) return std::unexpected(cuts.error());
  // A dense cell may also contain the shared FFN of an expert split.
  // Keep both bands when any member is consumed whole on this device.
  std::vector<bool> whole(assignment.per_layer.size());
  std::vector<bool> whole_experts(whole.size()), ep(whole.size()), non_ep(whole.size());
  for (const auto& a : artifact.expert_arrays()) {
    if (a.layer >= whole.size()) return std::unexpected("unknown expert layer");
    auto cut = cuts->find(a.name);
    if (cut != cuts->end() && cut->second.dim == 2)
      ep[a.layer] = true;
    else
      non_ep[a.layer] = true;
    if (ep[a.layer] && non_ep[a.layer]) return std::unexpected("incompatible expert ownership");
    if (cut == cuts->end() || cut->second.dim == 2) whole_experts[a.layer] = true;
  }
  for (const auto& r : artifact.resources()) {
    if (r.is_external()) continue;
    auto cut = cuts->find(r.name);
    if (cut != cuts->end() && r.band_dim == cut->second.dim) continue;
    const auto& c = artifact.cells()[artifact.groups()[r.group].shard];
    if (c.band && c.layer && *c.layer < whole.size()) whole[*c.layer] = true;
  }
  for (std::size_t i = 0; i < mask.size(); ++i) {
    const auto& cell = artifact.cells()[i];
    if (!cell.layer) continue;
    auto layer = *cell.layer;
    if (layer >= assignment.stage_of_layer.size() || layer >= assignment.per_layer.size() ||
        assignment.stage_of_layer[layer] >= assignment.stages.size())
      return std::unexpected("unknown cell layer");
    const auto& devices = assignment.stages[assignment.stage_of_layer[layer]];
    auto member = std::ranges::find(devices, device);
    if (member == devices.end()) {
      mask[i] = '0';
      continue;
    }
    if (devices.size() != 2) continue;
    const auto& topology = assignment.topology.devices;
    const auto local = static_cast<std::uint32_t>(
        std::ranges::find_if(topology, [&](const auto& d) { return d.id == device; }) -
        topology.begin());
    if (cell.expert_half && ep[layer] && *cell.expert_half != local) mask[i] = '0';
    if (cell.band && !(cell.expert_half ? whole_experts[layer] : whole[layer]) &&
        *cell.band != local)
      mask[i] = '0';
  }
  if (auto ok = artifact.RequireCells(mask); !ok) return std::unexpected(ok.error());
  return mask;
}

inline std::expected<artifact::Artifact, std::string> ActivateCells(
    const std::filesystem::path& path, const artifact::Artifact& source, const StageModel& model,
    const Assignment& assignment, std::uint32_t rank) {
  if (!assignment.placement_sha256 || rank >= 2 || assignment.topology.devices.size() != 2)
    return std::unexpected("invalid paired assignment");
  auto mask = CellClosure(source, model, assignment, assignment.topology.devices[rank].id);
  if (!mask) return std::unexpected(mask.error());
  artifact::ArtifactPartition part;
  part.base_model_id = source.id();
  part.assignment_sha256 = base::ToHex(*assignment.placement_sha256);
  part.rank = rank;
  part.world_size = 2;
  auto add = [&](const ComponentPlacement& p) {
    part.choices.push_back({p.component, p.option, p.devices});
  };
  if (assignment.embedding) add(*assignment.embedding);
  for (const auto& p : assignment.side) add(p);
  if (assignment.mixing) add(*assignment.mixing);
  for (const auto& layer : assignment.per_layer)
    for (const auto& p : layer) add(p);
  if (assignment.final_norm) add(*assignment.final_norm);
  if (assignment.output) add(*assignment.output);
  auto local = LocalSlices(model, assignment, assignment.topology.devices[rank].id);
  if (!local) return std::unexpected(local.error());
  auto stripes = *local;
  std::erase_if(stripes, [&](const auto& item) {
    return item.second.dim == 2 && source.FindExpertArray(item.first);
  });
  auto result = artifact::Artifact::Open(path, {.expected_id = source.id(),
                                                .expected_content = source.content_digest(),
                                                .selected = *mask,
                                                .activation = std::move(part),
                                                .local_slices = std::move(stripes)});
  if (!result) return std::unexpected(result.error().ToString());
  for (const auto& [name, cut] : *local) {
    auto resource = result->FindResource(name);
    auto array = result->FindExpertArray(name);
    if (!resource && !array) return std::unexpected("missing split weight " + name);
    if (cut.dim == 2 && array) {
      const auto& a = result->expert_arrays()[*array];
      if (a.slice || a.count * 2 != a.global_expert_count || a.first_expert != rank * a.count)
        return std::unexpected("missing expert half for " + name);
      continue;
    }
    const auto& slice =
        resource ? result->resources()[*resource].slice : result->expert_arrays()[*array].slice;
    if (!slice || slice->dim != cut.dim || slice->band != cut.band || slice->bands != cut.bands ||
        slice->stacked != cut.stacked)
      return std::unexpected("missing matching slice for " + name);
  }
  return std::move(*result);
}
}  // namespace llmp::planner
#endif
