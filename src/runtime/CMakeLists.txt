# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# The node runtime process (/usr/libexec/llmp/llmp-runtime once
# packaged, D-063): startup, readiness and stop (runtime.h), the serving
# commands' arguments (commands.h), a prefill's chunks (prefill.h), the
# start's memory guard (memory_guard.h),
# a chat cohort's state-capacity policy (cohort_capacity.h) and schedule
# (cohort_schedule.h), when pressure from outside has it trim
# (pressure_trim.h), the physical memory policy (memory_policy.h), room
# for a swap (swap_room.h), the chat route's HTTP, requests, binding,
# server, watchdog and memory-derived limits (http.h, api.h, binding.h, api_server.h, watchdog.h, intake_limits.h;
# D-097, D-102), each model's settings in three layers and their
# calibration on the machine (model_settings.h, calibration.h; D-103),
# hang recovery's ladder (hang_ladder.h, D-102), the vision models' fit memo (fit_memo.h), the
# `/metrics` snapshot and its Prometheus text (metrics.h, D-044), a request's
# breakdown of where its time went (request_breakdown.h, M6 S2) and the
# retained-state index, its release ledger and their serving side (retention_index.h,
# retention_release.h, retention_serving.h, D-055), the entry spill store and its
# durable manifest (spill_store.h, durable_record.h, D-055, D-105 as amended) and the explicit warm
# jobs' state machine (warm_jobs.h, D-041), all vendor-free.
add_library(llmp_pair STATIC pair_protocol.cc step_record.cc pair_link.cc pair_conductor.cc pair_follower.cc)
target_include_directories(llmp_pair PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_pair PUBLIC llmp_config llmp_platform PRIVATE llmp_warnings)

add_library(llmp_runtime STATIC runtime.cc commands.cc http.cc api.cc
                api_chat.cc api_wire.cc api_fim.cc api_gemini.cc api_messages.cc api_responses.cc api_systemone.cc api_embeddings.cc decision_record.cc api_media.cc api_video_jobs.cc api_openapi.cc api_output.cc
                api_server.cc api_files.cc api_connection.cc api_realtime.cc silero_vad.cc api_stream.cc api_dispatch.cc stream_encoder.cc reasoning_sig.cc grammar_constraint.cc approvals.cc binding.cc fit_memo.cc media_worker.cc
                                  calibration.cc cohort_capacity.cc
                                  completion_tokens.cc component_admission.cc numerical_evidence.cc hang_ladder.cc intake_limits.cc
                                  durable_record.cc entry_meta.cc spill_store.cc memory_guard.cc model_index_cache.cc model_settings.cc stored_binding_bound.cc image_stage.cc
                                  memory_policy.cc metrics.cc node_diagnostics.cc prefix_key.cc prefill.cc pressure_trim.cc request_breakdown.cc retention_index.cc retention_release.cc retention_serving.cc runtime_tuning_store.cc swap_room.cc
                                  vision_input.cc audio_input.cc voice.cc warm_jobs.cc watchdog.cc pdf_extract.cc)
target_include_directories(llmp_runtime PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_runtime PUBLIC llmp_pair llmp_artifact llmp_base llmp_chat llmp_config llmp_grammar llmp_memory llmp_platform
                                            llmp_tls llmp_tokenizer
                      PRIVATE llmp_openssl llmp_build_info llmp_report llmp_device_probe llmp_model
                              llmp_json llmp_sampling llmp_spec llmp_components llmp_planner llmp_scheduler llmp_warnings)
llmp_add_std_pch(llmp_runtime)

# An LLM's conversations over the engine core (serving.h's Llm, llm.cc) and
# the one serving adapter per pipeline kind over the shared runner
# (serving.h, engine_image.h; D-107), in every build profile: they name
# no kernel library and link no device backend, so the tests run them on
# the fake one.
add_library(llmp_runtime_llm STATIC pair_serving.cc adaptive_draft_prior.cc llm.cc media_key.cc service_request.cc llm_prompt.cc llm_generation.cc llm_mixed.cc llm_policy.cc llm_retention.cc entry_spill.cc command_support.cc component_domain.cc llm_execution.cc reclaim_policy.cc engine_decision_llm.cc engine_embedding.cc engine_image.cc engine_pipeline.cc engine_speech.cc whisper_spec.cc engine_vision.cc snapshot_store.cc component_bindings.cc kernel_autotune.cc)
target_include_directories(llmp_runtime_llm PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_runtime_llm PUBLIC llmp_runtime llmp_engine_core llmp_sampling
                                                llmp_chat llmp_tokenizer llmp_spec llmp_components
                      PRIVATE llmp_base llmp_json llmp_platform llmp_warnings)
llmp_add_std_pch(llmp_runtime_llm)

# The serving commands themselves (serving.h, D-096): the configured models
# on the engine's paged node, in CUDA builds; elsewhere a refusal.
if(LLMP_CUDA)
  add_library(llmp_runtime_serving STATIC pair_service.cc serving.cc serving_diagnostics.cc serving_memory.cc serving_swap.cc
                                          serving_trace.cc serving_warm.cc service_backend.cc service_classification.cc service_cohort.cc
                                          component_build.cc component_build_pipeline.cc component_build_vision.cc component_image_build.cc engine_video.cc serve_commands.cc
                                          serve_api.cc)
  target_link_libraries(llmp_runtime_serving PUBLIC llmp_runtime llmp_runtime_llm llmp_engine
                                                      llmp_sampling
                        PRIVATE llmp_base llmp_build_info llmp_management llmp_platform
                                llmp_warnings)
  if(TARGET llmp_roce)
    target_link_libraries(llmp_runtime_serving PRIVATE llmp_roce)
    target_compile_definitions(llmp_runtime_serving PRIVATE LLMP_HAVE_ROCE=1)
  endif()
  llmp_add_std_pch(llmp_runtime_serving)
else()
  add_library(llmp_runtime_serving STATIC serving_none.cc)
  target_link_libraries(llmp_runtime_serving PUBLIC llmp_runtime PRIVATE llmp_warnings)
endif()

add_executable(llmp-runtime main.cc)
target_link_libraries(llmp-runtime PRIVATE llmp_runtime llmp_runtime_serving llmp_platform
                                             llmp_warnings)
if(LLMP_CUDA)
  # cuBLAS, linked dynamically (D-076), from lib/llmp two levels above the
  # runtime: /usr/lib/llmp when packaged (packaging/CMakeLists.txt), and
  # here build/<preset>/lib/llmp, hard links to the SDK's libraries.
  target_link_options(llmp-runtime PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../../lib/llmp")
  set(cublas_dir "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/lib")
  file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/lib/llmp")
  foreach(library IN ITEMS libcublas.so.13 libcublasLt.so.13)
    file(REAL_PATH "${cublas_dir}/${library}" resolved)
    file(CREATE_LINK "${resolved}" "${PROJECT_BINARY_DIR}/lib/llmp/${library}" COPY_ON_ERROR)
  endforeach()
endif()
