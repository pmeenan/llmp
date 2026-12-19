# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# The engine (docs/engine.md, docs/runtime-serving.md), above the kernels in
# the layers, in two libraries (D-096 as amended for M3.6):
#
# - llmp_engine_core, in every build profile: the paged node that composes
#   the providers, the resource core and the lanes on one GPU
#   (paged_node.h), and the vendor-free skeleton every model runner is built
#   from: its weights' paging (paged_weights.h), its conversation state,
#   spill and verify snapshot (live_state.h, checkpoint_file.h), its own
#   memory (runner_memory.h), what its plans hold (plan_account.h), prefill
#   lookahead, the request cohort, the shared slot lifecycle derived from
#   the stages' state contracts (slot_lifecycle.h), Qwen3.8's n-gram
#   rows (ple_rows.h), and the one model runner over step programs
#   (model_runner.h: step_runs.h, plan_cache.h, coverage.h) with its wave
#   composer (wave_composer.h), prefill orchestrator (prefill.h) and
#   decoding modes with any number of drafters (decoding.h), and the step
#   source of a model made of components (component_source.h: a spec's
#   steps planned over a kernel source's registry and lowered by it,
#   kernels/common/lower.h).
#   It reaches the device only through the providers, the device runtime
#   (providers/device_runtime.h) and the paging kernels (kernels/paging/),
#   and names no kernel library. It links no device backend: a program
#   links the CUDA one (llmp_engine does) or the fake device runtime and
#   the host paging kernels (llmp_fake_device_backend), never both.
#   The expert slabs (expert_slab.h) are the core's too.
# - llmp_engine, CUDA builds only: the runners' device backend and the
#   kernel memory it binds (device_backend.h), made through the build's
#   kernel set, which it registers (kernels/compose). It is not given
#   CUDA's headers and names no kernel library (docs/portability.md).
#   llmp-runtime links it, and so do the paged harnesses and their tests.
add_library(llmp_engine_core STATIC paged_node.cc paged_node_regions.cc paged_node_accounting.cc paged_node_requests.cc
                                      paged_weights.cc live_state.cc live_state_sharing.cc checkpoint_file.cc
                                      request_cohort.cc slot_lifecycle.cc ple_rows.cc runner_memory.cc
                                      plan_account.cc plan_share.cc file_transfers.cc coverage.cc program_lifecycle.cc step_runs.cc step_source.cc model_runner.cc runner_owner.cc
                                      step_transaction.cc step_inputs.cc
                                      wave_composer.cc prefill.cc adaptive_draft.cc decoding.cc component_source.cc graph_plan.cc
                                      prompt_wave.cc batch_inventory.cc batch_resources.cc execution_contract.cc
                                      supplemental_run.cc model_runner_routed.cc staged_execution.cc
                                      expert_slab.cc)
target_include_directories(llmp_engine_core PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_engine_core PUBLIC llmp_scheduler llmp_memory llmp_storage
                                              llmp_device_memory llmp_artifact llmp_model
                                              llmp_step_common llmp_components llmp_planner
                                              llmp_spec
                                       PRIVATE llmp_base llmp_platform llmp_warnings)

# The fake device backend for programs that run the engine core on the
# host (its tests, in every profile).
add_library(llmp_fake_device_backend INTERFACE)
target_link_libraries(llmp_fake_device_backend INTERFACE llmp_fake_device_runtime llmp_fake_kernel_set
                                                         llmp_host_paging_kernels)

if(LLMP_CUDA)
  add_library(llmp_engine STATIC device_backend.cc)
  target_include_directories(llmp_engine PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(llmp_engine PUBLIC llmp_engine_core llmp_scheduler llmp_memory llmp_storage
                                             llmp_device_runtime llmp_kernel_set
                                             llmp_paging_kernels
                                             llmp_artifact llmp_model llmp_tokenizer
                                             llmp_chat
                                      PRIVATE llmp_base llmp_platform llmp_warnings)
endif()
