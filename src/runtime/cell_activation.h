// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_RUNTIME_CELL_ACTIVATION_H_
#define LLMP_RUNTIME_CELL_ACTIVATION_H_

#include <memory>

#include "planner/cell_placement.h"

namespace llmp::runtime {
// The prepared model is shared between builds. Only the build owns these
// activated views, including the one handed to the drafter's pager.
struct CellStage {
  std::shared_ptr<const artifact::Artifact> view;
  std::filesystem::path path;
  const spec::ModelSpec* model = nullptr;
  const spec::Source* source = nullptr;
};

inline std::expected<void, std::string> ActivateStages(CellStage& target, CellStage& draft,
                                                       const std::string& placement, bool paired,
                                                       std::optional<std::uint32_t> rank) {
  auto activate = [&](CellStage& stage, std::uint16_t index) -> std::expected<void, std::string> {
    auto& view = stage.view;
    if (!view || view->partition() || view->cells().empty()) return {};
    if (!paired || !rank || placement == "single") {
      if (placement != "auto" && placement != "single")
        return std::unexpected("paired placement requires a collective");
      return view->RequireCells(std::string(view->cells().size(), '1'));
    }
    // Drafters run whole on both ranks. Their borrowed bindings belong to
    // the target and cannot be resolved against the drafter's tensors.
    if (index != 0) return view->RequireCells(std::string(view->cells().size(), '1'));
    if (!stage.model || !stage.source || index >= stage.model->stages.size())
      return std::unexpected("missing cell stage model");
    auto model = planner::CellModelOf(*view, *stage.model, index, stage.source->tensors);
    if (!model) return std::unexpected(model.error());
    auto plan = planner::ResolvePlacement(*model,
                                          {.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                                           .links = {{1, 0, 25e9, 2e-6}},
                                           .prefer_columns = placement != "ep2"},
                                          {.mode = placement}, view->index_digest());
    if (!plan) return std::unexpected(plan.error());
    auto local = planner::ActivateCells(stage.path, *view, *model, *plan, *rank);
    if (!local) return std::unexpected(local.error());
    view = std::make_shared<const artifact::Artifact>(std::move(*local));
    return {};
  };
  if (!target.view) return std::unexpected("missing target artifact");
  if (auto ok = activate(target, 0); !ok) return ok;
  if (auto ok = activate(draft, 1); !ok) return ok;
  const auto& part = target.view->partition();
  if ((part && (!paired || (rank && part->rank != *rank))) ||
      (draft.view && draft.view->partition() &&
       (!paired || !part || draft.view->partition()->rank != part->rank ||
        draft.view->partition()->world_size != 2)))
    return std::unexpected("partitioned artifacts require a dev_pair target");
  return {};
}
}  // namespace llmp::runtime
#endif
