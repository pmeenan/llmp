// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The component engine's parts of a composite pipeline served by
// EnginePipeline (runtime/engine_pipeline.h; docs/engine-components.md,
// "Composite pipelines"): from an installed v1 composition to its admitted
// stage graph (ReadPipelineAdmission), its token stage as the LLM its
// component artifact serves (ComponentLlmBuild, under that artifact's own
// resolved settings), and its typed stages compiled by the spatial
// compiler and lowered by the device backend over their components'
// weights. CUDA builds only (llmp_runtime_serving).

#ifndef LLMP_RUNTIME_COMPONENT_BUILD_PIPELINE_H_
#define LLMP_RUNTIME_COMPONENT_BUILD_PIPELINE_H_

#include <cstdint>

#include "config/node_config.h"
#include "engine/paged_node.h"
#include "runtime/component_build.h"
#include "runtime/engine_pipeline.h"

namespace llmp::runtime {

struct PipelineBuildOptions {
  // The token stage's LLM build (the Server's, as for any LLM).
  ComponentBuildOptions token{};
  // Its settings' resolution (ResolveSettings).
  bool plain = false;
  bool trained_max_context = false;
  // The typed stages' construction metadata: paid under the node's startup
  // execution cap (the Server's), grown within it.
  std::uint64_t startup_cap = 0;
  StartupReaderLoan reader{};
};

// `entry`'s composite pipeline (entry.composition in `roles.installed`),
// made at its Setup.
EnginePipelineBuild ComponentPipelineBuild(engine::PagedNode& node,
                                           const config::RuntimeRoles& roles,
                                           const config::ModelEntry& entry, int index,
                                           PipelineBuildOptions options);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_COMPONENT_BUILD_PIPELINE_H_
