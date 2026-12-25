# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

llmp_test_link_options()

# Unit tests of llmpalooza's modules, one GoogleTest executable per module
# (docs/architecture.md#testing). Every test carries the `unit` label.

add_executable(qwen38_vocab_test qwen38_vocab_test.cc)
target_link_libraries(qwen38_vocab_test PRIVATE llmp_draft_vocab_contract)
llmp_gtest(qwen38_vocab_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(fitq_format_test fitq_format_test.cc)
target_link_libraries(fitq_format_test PRIVATE llmp_format llmp_reference_kernels llmp_import
                                               llmp_artifact llmp_base)
llmp_gtest(fitq_format_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(tfq6_format_test tfq6_format_test.cc)
target_link_libraries(tfq6_format_test PRIVATE llmp_format llmp_reference_kernels llmp_import
                                               llmp_artifact llmp_base)
llmp_gtest(tfq6_format_test TEST_PREFIX unit. PROPERTIES LABELS unit)

if(LLMP_CUDA)
  add_executable(tfq6_gpu_test tfq6_gpu_test.cc)
  target_include_directories(tfq6_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(tfq6_gpu_test PRIVATE llmp_decode_selected llmp_decode_kernels
                                              llmp_cuda_device_runtime llmp_reference_kernels
                                              llmp_format llmp_import llmp_base)
  llmp_gpu_gtest(tfq6_gpu_test DISCRETE ALL)
endif()

add_executable(qwen38_reference_test qwen38_reference_test.cc)
target_link_libraries(qwen38_reference_test PRIVATE llmp_vocab_reference llmp_base)
llmp_gtest(qwen38_reference_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The suite-process main that `models` suites run under (llmp_gpu_gtest,
# tests/support/gtest_main.cc): its exit codes and LLMP_TEST_CASES, run by
# suite_run_check.cmake (suite_run_test's cases fail and skip on purpose).
if(NOT CMAKE_CROSSCOMPILING)
  add_executable(suite_run_test suite_run_test.cc)
  target_link_libraries(suite_run_test PRIVATE llmp_test_main llmp_test_expected llmp_warnings)
  add_test(NAME unit.SuiteRunMain
           COMMAND "${CMAKE_COMMAND}" "-DEXE=$<TARGET_FILE:suite_run_test>"
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/suite_run_check.cmake")
  set_tests_properties(unit.SuiteRunMain PROPERTIES LABELS unit)
endif()

add_executable(cli_test cli_test.cc)
target_link_libraries(cli_test PRIVATE llmp_cli llmp_surface_versions)
target_compile_definitions(cli_test PRIVATE "LLMP_TEST_PROJECT_VERSION=\"${PROJECT_VERSION}\"")
llmp_gtest(cli_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(cli_run_mcp_test cli_run_mcp_test.cc)
target_link_libraries(cli_run_mcp_test PRIVATE llmp_cli llmp_mcp_lib llmp_platform llmp_json
                                               llmp_base)
llmp_gtest(cli_run_mcp_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(cli_service_doctor_test cli_service_doctor_test.cc)
target_link_libraries(cli_service_doctor_test PRIVATE llmp_cli llmp_json llmp_base)
target_compile_definitions(cli_service_doctor_test PRIVATE "LLMP_TEST_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")
llmp_gtest(cli_service_doctor_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(cli_top_smoke_test cli_top_smoke_test.cc)
target_link_libraries(cli_top_smoke_test PRIVATE llmp_cli llmp_json llmp_base)
llmp_gtest(cli_top_smoke_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(management_install_test management_install_test.cc)
target_link_libraries(management_install_test PRIVATE llmp_cli llmp_import llmp_install
                                                      llmp_management llmp_config llmp_base
                                                      llmp_json llmp_openssl)
# Each test archives into its own temporary root, and the archive writer's
# host-local mutex is one file per archive root (F71, docs/model-archive.md):
# these tests run in parallel with each other, another CTest run and a live
# archive write.
llmp_gtest(management_install_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(mcp_media_test mcp_media_test.cc)
target_link_libraries(mcp_media_test PRIVATE llmp_cli llmp_base llmp_json)
llmp_gtest(mcp_media_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Header inspection and orientation of the images FFmpeg decodes (MediaIn).
add_executable(media_header_test media_header_test.cc)
target_link_libraries(media_header_test PRIVATE llmp_base)
llmp_gtest(media_header_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# MediaIn: the FFmpeg decoders against the media reference's goldens, or the
# core profile's refusals (one binary, either profile).
add_executable(media_decode_test media_decode_test.cc)
target_include_directories(media_decode_test PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
target_link_libraries(media_decode_test PRIVATE llmp_chat llmp_base)
llmp_gtest(media_decode_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT_MODIFICATION "LLMP_TEST_DATA=set:${CMAKE_CURRENT_SOURCE_DIR}/data")

add_executable(media_intake_test media_intake_test.cc)
target_link_libraries(media_intake_test PRIVATE llmp_chat llmp_base llmp_test_safetensors)
llmp_gtest(media_intake_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# Chat image decoding and vision preprocessing against Pillow (slice P3a).
# Audio on the host (slice P4): WAV decode, the resampler, windows, frames.
add_executable(audio_test audio_test.cc)
target_link_libraries(audio_test PRIVATE llmp_chat)
llmp_gtest(audio_test TEST_PREFIX unit. PROPERTIES LABELS unit)
# Host audio against its references on the Sparks (slice P4's goldens).
add_executable(audio_reference_test audio_reference_test.cc)
target_include_directories(audio_reference_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(audio_reference_test PRIVATE llmp_chat llmp_base llmp_json llmp_test_golden)
llmp_gtest(audio_reference_test TEST_PREFIX unit. PROPERTIES LABELS "unit\;models")

# What a models test says when a published v1 artifact is absent
# (tests/support/v1_frozen.h AbsentPublished: skip, or fail on an unknown name).
add_executable(v1_frozen_test v1_frozen_test.cc)
target_link_libraries(v1_frozen_test PRIVATE llmp_test_v1_frozen)
llmp_gtest(v1_frozen_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT_MODIFICATION "LLMP_TEST_DATA=set:${CMAKE_CURRENT_SOURCE_DIR}/data")

add_executable(video_sample_test video_sample_test.cc)
target_link_libraries(video_sample_test PRIVATE llmp_chat llmp_base)
llmp_gtest(video_sample_test TEST_PREFIX unit. PROPERTIES LABELS unit)
# Video against transformers' Gemma4VideoProcessor (P5, bounds.json G1/G2):
# the committed clips as unit tests; every clip and the fitted frames from
# <models>/references/m35-p5 under the models label.
add_executable(video_reference_test video_reference_test.cc)
target_include_directories(video_reference_test PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
target_link_libraries(video_reference_test PRIVATE llmp_chat llmp_base llmp_json llmp_test_v1_frozen)
llmp_gtest(video_reference_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT_MODIFICATION "LLMP_TEST_DATA=set:${CMAKE_CURRENT_SOURCE_DIR}/data")
add_executable(video_reference_models_test video_reference_test.cc)
target_compile_definitions(video_reference_models_test PRIVATE LLMP_VIDEO_REFERENCE_MODELS)
target_include_directories(video_reference_models_test PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
target_link_libraries(video_reference_models_test PRIVATE llmp_chat llmp_base llmp_json
                                                         llmp_test_v1_frozen)
llmp_gtest(video_reference_models_test TEST_PREFIX unit. PROPERTIES LABELS models
             ENVIRONMENT_MODIFICATION "LLMP_TEST_DATA=set:${CMAKE_CURRENT_SOURCE_DIR}/data")
add_executable(image_preprocess_test image_preprocess_test.cc)
target_include_directories(image_preprocess_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(image_preprocess_test PRIVATE llmp_chat llmp_base llmp_json llmp_test_golden)
llmp_gtest(image_preprocess_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(base_test base_test.cc)
target_link_libraries(base_test PRIVATE llmp_report llmp_base)
llmp_gtest(base_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(trace_test trace_test.cc)
target_link_libraries(trace_test PRIVATE llmp_base llmp_json)
llmp_gtest(trace_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(platform_test platform_test.cc)
target_link_libraries(platform_test PRIVATE llmp_platform)
llmp_gtest(platform_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# Deterministic replacement races around the production filesystem opens.
add_executable(private_files_test private_files_test.cc)
target_link_libraries(private_files_test PRIVATE llmp_platform)
target_link_options(private_files_test PRIVATE "LINKER:--wrap=openat,--wrap=open,--wrap=__openat_2,--wrap=__open_2")
llmp_gtest(private_files_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The CUDA provider, apart from its device queries, which need a GPU
# (smoke.doctor in tests/smoke).
if(LLMP_CUDA)
  add_executable(cuda_test cuda_test.cc)
  target_link_libraries(cuda_test PRIVATE llmp_cuda_probe)
  llmp_gtest(cuda_test TEST_PREFIX unit. PROPERTIES LABELS unit)
endif()

add_executable(mdns_test mdns_test.cc)
target_link_libraries(mdns_test PRIVATE llmp_platform)
llmp_gtest(mdns_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The node configuration. Tests that need scratch trees (here and in
# platform_test) put them in the build tree, whose parents no other user
# shares, and remote runs map it (LLMP_TEST_SCRATCH).
add_executable(config_test config_test.cc)
target_link_libraries(config_test PRIVATE llmp_config llmp_platform)
llmp_gtest(config_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(tls_test tls_test.cc)
target_link_libraries(tls_test PRIVATE llmp_tls llmp_runtime llmp_cli llmp_config llmp_openssl)
target_compile_definitions(tls_test PRIVATE
  "LLMP_TEST_CERTBOT_HOOK=\"${PROJECT_SOURCE_DIR}/packaging/certbot-deploy-hook\"")
llmp_gtest(tls_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The runtime's startup steps and the process services it relies on, and a
# prefill's chunks.
add_executable(runtime_test runtime_test.cc)
target_link_libraries(runtime_test PRIVATE llmp_runtime llmp_platform)
llmp_gtest(runtime_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# A model's settings in three layers (D-103): sources, precedence, refused
# and ignored overrides, the reasoning markers, the listing.
add_executable(model_settings_test model_settings_test.cc)
target_link_libraries(model_settings_test PRIVATE llmp_runtime llmp_config llmp_test_artifact_writer)
llmp_gtest(model_settings_test TEST_PREFIX unit. WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
             PROPERTIES LABELS unit)

# The one mechanical LLM serving policy uses admitted component/backend facts;
# no device provider or numerical grant is supplied by these value-only tests.
add_executable(llm_policy_test llm_policy_test.cc)
target_link_libraries(llm_policy_test PRIVATE llmp_runtime_llm llmp_fake_device_backend)
llmp_gtest(llm_policy_test TEST_PREFIX unit. PROPERTIES LABELS unit)
# The speech frame loop's host choices and the codec's chunks (P6a-2g).
add_executable(speech_frames_test speech_frames_test.cc)
target_link_libraries(speech_frames_test PRIVATE llmp_runtime_llm llmp_fake_device_backend)
llmp_gtest(speech_frames_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Chat startup transactions use real tokenizer/template readers on a fake node.
add_executable(chat_startup_test chat_startup_test.cc)
target_link_libraries(chat_startup_test PRIVATE llmp_runtime_llm llmp_engine_core
                                                llmp_fake_step_source llmp_fake_device_backend
                                                llmp_test_artifact_writer llmp_platform)
llmp_gtest(chat_startup_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
             ENVIRONMENT_MODIFICATION "LLMP_TEST_DATA=set:${CMAKE_CURRENT_SOURCE_DIR}/data")

# The calibration record (D-103): its format, key, atomic write and trusted
# read, and what a model's first uses measure.
add_executable(calibration_test calibration_test.cc)
target_link_libraries(calibration_test PRIVATE llmp_runtime)
llmp_gtest(calibration_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The media worker (slice P5b): videos fitted off the driver.
add_executable(media_worker_test media_worker_test.cc)
target_link_libraries(media_worker_test PRIVATE llmp_runtime)
llmp_gtest(media_worker_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# A chat cohort's state-capacity policy: who waits, fails, is preempted.
add_executable(cohort_capacity_test cohort_capacity_test.cc)
target_link_libraries(cohort_capacity_test PRIVATE llmp_runtime)
llmp_gtest(cohort_capacity_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(cohort_policy_test cohort_policy_test.cc)
target_link_libraries(cohort_policy_test PRIVATE llmp_scheduler)
llmp_gtest(cohort_policy_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(cohort_schedule_test cohort_schedule_test.cc)
target_link_libraries(cohort_schedule_test PRIVATE llmp_scheduler)
llmp_gtest(cohort_schedule_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# When pressure on memory from outside has the runtime trim: its target,
# hysteresis and back-off, from readings of the test's own.
add_executable(pressure_trim_test pressure_trim_test.cc)
target_link_libraries(pressure_trim_test PRIVATE llmp_runtime)
llmp_gtest(pressure_trim_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The registered kernel set on the fake one: the CPU-only guardrail that
# backends are made with no kernel library named.
add_executable(device_backend_test device_backend_test.cc)
target_link_libraries(device_backend_test PRIVATE llmp_fake_kernel_set llmp_step_common
                                                  llmp_fake_device_runtime)
llmp_gtest(device_backend_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Physical memory modes (dedicated node pool + shared-machine mode).
add_executable(memory_modes_test memory_modes_test.cc)
target_link_libraries(memory_modes_test PRIVATE llmp_engine_core llmp_fake_device_backend llmp_runtime)
llmp_gtest(memory_modes_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# D-102's hang ladder: what is and is not a hang, its rungs and its last
# resort, on a clock of the test's own.
add_executable(hang_ladder_test hang_ladder_test.cc)
target_link_libraries(hang_ladder_test PRIVATE llmp_runtime)
llmp_gtest(hang_ladder_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The `/metrics` snapshot (D-044): its Prometheus 0.0.4 text, bounded
# labels, counters across a swap and a yield, and the driver's handoff.
add_executable(metrics_test metrics_test.cc request_breakdown_test.cc)
target_link_libraries(metrics_test PRIVATE llmp_runtime)
llmp_gtest(metrics_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The entry spill store and the spill write budget (D-055 as amended
# 2026-12-17): dedupe, quarantine, integrity, races, punching and restart.
add_executable(spill_store_test spill_store_test.cc)
target_link_libraries(spill_store_test PRIVATE llmp_runtime llmp_memory llmp_platform llmp_base)
llmp_gtest(spill_store_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# Room for a swap's incoming model: reclaimed in whole extents and checked
# again, against a ledger whose charge moves in whole extents.
add_executable(swap_room_test swap_room_test.cc)
target_link_libraries(swap_room_test PRIVATE llmp_runtime)
llmp_gtest(swap_room_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(warm_jobs_test warm_jobs_test.cc)
target_link_libraries(warm_jobs_test PRIVATE llmp_runtime llmp_base)
llmp_gtest(warm_jobs_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# A swap's displacement record: its log text and trace events (no GPU;
# the serving library is built only with CUDA).
if(LLMP_CUDA)
  add_executable(serving_trace_test serving_trace_test.cc)
  target_link_libraries(serving_trace_test PRIVATE llmp_runtime_serving)
  llmp_gtest(serving_trace_test TEST_PREFIX unit. PROPERTIES LABELS unit)
endif()

# Voice cloning's seam (C7): refusal without bound encoders, the voice
# cache's key, invalidation and trimming, over recording test encoders.
add_executable(voice_test voice_test.cc)
target_link_libraries(voice_test PRIVATE llmp_runtime)
llmp_gtest(voice_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# EmbeddingGemma-2 mapping, pooling/normalization, and /v1/embeddings API (EMB).
add_executable(embedding_test embedding_test.cc)
target_link_libraries(embedding_test PRIVATE llmp_runtime llmp_runtime_llm llmp_engine_core
                                             llmp_fake_step_source llmp_fake_device_backend
                                             llmp_ggml_tensors llmp_reference_kernels llmp_spec
                                             llmp_json llmp_platform)
llmp_gtest(embedding_test TEST_PREFIX unit. TEST_FILTER "EmbeddingModelsTest.*" PROPERTIES LABELS models)
llmp_gtest(embedding_test TEST_PREFIX unit. TEST_FILTER "-EmbeddingModelsTest.*" PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The chat route (D-097): requests and their bounds, the bind resolution and
# Host guard, and the server over real loopback sockets with a fake backend.
add_executable(silero_vad_test silero_vad_test.cc)
target_link_libraries(silero_vad_test PRIVATE llmp_runtime llmp_test_golden)
target_compile_definitions(silero_vad_test PRIVATE
    LLMP_VAD_CLIP="${PROJECT_SOURCE_DIR}/docs/experiments/m35-p4-audio/inputs/lights.wav")
llmp_gtest(silero_vad_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(rerank_moderate_test rerank_moderate_test.cc)
target_link_libraries(rerank_moderate_test PRIVATE llmp_runtime)
llmp_gtest(rerank_moderate_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(api_test api_test.cc api_tools_test.cc stream_encoder_test.cc image_wave_policy_test.cc)
target_compile_definitions(api_test PRIVATE
    LLMP_VAD_CLIP="${PROJECT_SOURCE_DIR}/docs/experiments/m35-p4-audio/inputs/lights.24k.wav")
target_link_libraries(api_test PRIVATE llmp_runtime llmp_catalog llmp_spec llmp_json llmp_test_audio)
# DocIn-2b: the PDF routes' end-to-end tests run the real llmp-pdf when the
# pdf module is built (they skip otherwise: read a Skipped result, RE-053).
set(api_test_environment "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
    "LLMP_TEST_DATA=${CMAKE_CURRENT_SOURCE_DIR}/data")
if(TARGET llmp-pdf)
  list(APPEND api_test_environment "LLMP_PDF_PROGRAM=$<TARGET_FILE:llmp-pdf>")
endif()
# One property value: the list's semicolons escaped.
string(REPLACE ";" "\\;" api_test_environment "${api_test_environment}")
llmp_gtest(api_test TEST_PREFIX unit. PROPERTIES LABELS unit ENVIRONMENT "${api_test_environment}")

add_executable(api_gemini_fim_test api_gemini_fim_test.cc)
target_link_libraries(api_gemini_fim_test PRIVATE llmp_runtime llmp_chat llmp_tokenizer llmp_json)
llmp_gtest(api_gemini_fim_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The concrete Llm loops and lifecycle use the real runner on the fake device.
add_executable(llm_scores_test llm_scores_test.cc)
target_link_libraries(llm_scores_test PRIVATE llmp_runtime_llm llmp_engine_core
                                              llmp_fake_step_source llmp_fake_device_backend
                                              llmp_platform)
llmp_gtest(llm_scores_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
             ENVIRONMENT_MODIFICATION "LLMP_TEST_DATA=set:${CMAKE_CURRENT_SOURCE_DIR}/data")

# The resource core: the catalog and the memory manager's policy, on no
# vendor SDK (D-026).
add_executable(catalog_test catalog_test.cc)
target_link_libraries(catalog_test PRIVATE llmp_catalog llmp_base llmp_fake_providers)
llmp_gtest(catalog_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(memory_test memory_test.cc)
target_link_libraries(memory_test PRIVATE llmp_memory llmp_catalog)
llmp_gtest(memory_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# D-050 adversarial matrix rows moved to M5: suballocation holes / pinned
# slabs / padded tails and dynamic capacity-loss injection.
add_executable(d050_matrix_test d050_matrix_test.cc)
target_link_libraries(d050_matrix_test PRIVATE llmp_memory llmp_catalog llmp_paged_programs
                                               llmp_scheduler llmp_fake_providers)
llmp_gtest(d050_matrix_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(admission_test admission_test.cc)
target_link_libraries(admission_test PRIVATE llmp_scheduler)
llmp_gtest(admission_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# D-048's lanes, completion board and task trees, with real threads.
add_executable(lanes_test lanes_test.cc)
target_link_libraries(lanes_test PRIVATE llmp_scheduler)
llmp_gtest(lanes_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The scheduler thread's turn loop and its lanes over the fake providers:
# deterministic turns, and threaded lost-wakeup and memory-ordering stress.
add_executable(scheduler_test scheduler_test.cc)
target_link_libraries(scheduler_test PRIVATE llmp_scheduler llmp_fake_providers)
llmp_gtest(scheduler_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The runtime wake (docs/experiments/runtime-wake/): the device lanes on
# their own threads over the fake device, which completes fences when the
# test chooses; lost wakeups, the backstop, the relay and shutdown. Its
# backstop and relay tests bound latencies in milliseconds, so the whole
# executable carries the `timing` label too (its tests are listed when
# CTest runs, so the label cannot pick single tests).
add_executable(wake_test wake_test.cc)
target_link_libraries(wake_test PRIVATE llmp_scheduler llmp_fake_providers)
llmp_gtest(wake_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;timing")

# The D-081 page-in path, its evictions and kernel jobs' leases, over the
# fake providers: deterministic turns and a threaded stress.
add_executable(pagein_test pagein_test.cc)
target_link_libraries(pagein_test PRIVATE llmp_scheduler llmp_fake_providers)
llmp_gtest(pagein_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# BP-S3's acquisition (tests/support/paged_programs.h) over the fake
# providers: two models under one budget, each evicting only the other's
# weights.
add_executable(acquire_test acquire_test.cc)
target_link_libraries(acquire_test PRIVATE llmp_paged_programs llmp_scheduler
                                           llmp_fake_providers)
llmp_gtest(acquire_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# A request's lease (M3's lease per request; paged_programs.h
# RequestProgram) over the fake providers: steps under one lease, eviction
# refused and swaps waiting while it is held, release at its end or after a
# cancelled request's step drains, and kept for good when a step is unproven.
add_executable(held_lease_test held_lease_test.cc)
target_link_libraries(held_lease_test PRIVATE llmp_paged_programs llmp_scheduler llmp_engine_core
                                               llmp_fake_providers)
llmp_gtest(held_lease_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Storage and whole reads, on the fake and on io_uring with a real file.
add_executable(storage_test storage_test.cc)
target_link_libraries(storage_test PRIVATE llmp_fake_providers llmp_storage llmp_platform)
llmp_gtest(storage_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The providers' shared rules, on the deterministic fakes.
add_executable(checked_test checked_test.cc)
llmp_gtest(checked_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(device_memory_test device_memory_test.cc)
target_link_libraries(device_memory_test PRIVATE llmp_fake_providers)
llmp_gtest(device_memory_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The retained-backing replay's trace reader, reference and candidate
# designs (benchmarks/retained_backing/), on the address-only fake.
add_executable(rb_replay_test rb_replay_test.cc)
target_link_libraries(rb_replay_test PRIVATE llmp_retained_backing)
llmp_gtest(rb_replay_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(long_context_tasks_test long_context_tasks_test.cc)
target_link_libraries(long_context_tasks_test PRIVATE llmp_long_context_tasks)
llmp_gtest(long_context_tasks_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(device_execution_test device_execution_test.cc)
target_link_libraries(device_execution_test PRIVATE llmp_fake_providers)
llmp_gtest(device_execution_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The CUDA device-memory and device-execution providers against a real
# device: label `gpu`, and `gpu-discrete` too, so on a Spark and on a
# discrete GPU the build targets (D-082).
if(LLMP_CUDA)
  add_executable(cuda_device_execution_test cuda_device_execution_test.cc)
  target_include_directories(cuda_device_execution_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(cuda_device_execution_test PRIVATE llmp_cuda_device_memory)
  llmp_gtest(cuda_device_execution_test TEST_PREFIX unit. PROPERTIES LABELS unit)

  # The scheduler and its lanes over io_uring, CUDA host VMM and CUDA
  # streams.
  add_executable(cuda_lanes_test cuda_lanes_test.cc)
  target_link_libraries(cuda_lanes_test PRIVATE llmp_scheduler llmp_cuda_device_memory)
  llmp_gpu_gtest(cuda_lanes_test DISCRETE ALL
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # The D-081 page-in path over io_uring, a host-VMM landing zone and
  # device VMM, the same on both classes (D-082). Each test runs both
  # instantiations (the VMM work on the device lane or its own).
  # Coalesced restores (CudaCoalescing, BP-P1) are verified on the GB10
  # only so far.
  # Write-back (CudaWriteBack) is verified on the GB10 only so far.
  add_executable(cuda_pagein_test cuda_pagein_test.cc)
  target_include_directories(cuda_pagein_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(cuda_pagein_test PRIVATE llmp_format llmp_scheduler llmp_cuda_device_memory)
  llmp_gpu_gtest(cuda_pagein_test
                   DISCRETE "*/CudaPageIn.LandedLoadsReachDeviceVmmAndReloadIdentically/*"
                            "*/CudaPageIn.CancellingWithLoadsInFlightDrainsThem/*"
                            "*/CudaPageIn.CancellingDuringACopyWaitsForItsFence/*"
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # BP-S3's paged node (tests/support/paged_node.h) on a GB10: two models
  # on their own streams alternating under one budget, through one zone and
  # one shared workspace. The sleeping-steps test bounds lags in
  # milliseconds and CPU use in cores (label `timing`).
  add_executable(cuda_paged_node_test cuda_paged_node_test.cc)
  target_include_directories(cuda_paged_node_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(cuda_paged_node_test PRIVATE llmp_paged_node llmp_fake_providers)
  llmp_gpu_gtest(cuda_paged_node_test
                   TIMING "*/CudaPagedNodeSleep.RequestStepsSleepBetweenAndLoseNoCompletion/*"
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # Decode graphs (D-090) on a GB10: a small GGML plan captured through the
  # launch context replays bit for bit, also after full swaps that page its
  # model back in at its pinned places; refused captures leave the context
  # as it was; a graph is one operation in its stream (RE-029).
  add_executable(cuda_graph_test cuda_graph_test.cc)
  target_include_directories(cuda_graph_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(cuda_graph_test PRIVATE llmp_paged_node llmp_ggml_kernels llmp_decode_selected)
  llmp_gpu_gtest(cuda_graph_test
                   TIMING "CudaConditionalGraphTest.PipelinedConditionalGraphEliminatesInterStepGap"
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  add_executable(live_state_test live_state_test.cc)
  target_link_libraries(live_state_test PRIVATE llmp_runtime llmp_engine)
  llmp_gpu_gtest(live_state_test
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # Qwen3.8's n-gram rows read on demand (engine/ple_rows.h): the read
  # plan on the host, and the reads and the gather kernel on a GB10.
  add_executable(ple_rows_test ple_rows_test.cc)
  target_include_directories(ple_rows_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(ple_rows_test PRIVATE llmp_engine llmp_fake_providers)
  llmp_gpu_gtest(ple_rows_test
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # With a test-only kernel that spins, then copies: VMM changes while it
  # reads through an aliased place (D-146).
  add_executable(cuda_device_memory_test cuda_device_memory_test.cc ../support/spin_copy.cu)
  target_include_directories(cuda_device_memory_test PRIVATE "${PROJECT_SOURCE_DIR}")
  set_target_properties(cuda_device_memory_test PROPERTIES
                        CUDA_ARCHITECTURES "${LLMP_CUDA_KERNEL_ARCHITECTURES}")
  target_link_libraries(cuda_device_memory_test PRIVATE llmp_cuda_device_memory llmp_storage)
  llmp_gpu_gtest(cuda_device_memory_test DISCRETE ALL
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # The device runtime (providers/device_runtime.h), the engine's only way
  # to the device besides the providers and its kernels: opening the
  # device, its facts, copies and fills, timing marks and recorded work. It
  # links the paging kernels, whose CUDA units bring the CUDA runtime's
  # static library to the link, as the engine's kernels do.
  if(TARGET llmp_roce)
    add_executable(cuda_collective_test cuda_collective_test.cc)
    target_include_directories(cuda_collective_test SYSTEM PRIVATE
                               "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
    target_link_libraries(cuda_collective_test PRIVATE llmp_roce llmp_paging_kernels)
    llmp_gpu_gtest(cuda_collective_test DISCRETE ALL)
  endif()

  add_executable(device_runtime_test device_runtime_test.cc)
  target_include_directories(device_runtime_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(device_runtime_test PRIVATE llmp_device_runtime llmp_paging_kernels)
  llmp_gpu_gtest(device_runtime_test DISCRETE ALL)

  # The pinned-host registry inside cuda_device_runtime.cc: the test
  # includes that translation unit to reach its file-local registry, so it
  # links the runtime's dependencies and not llmp_cuda_device_runtime.
  add_executable(cuda_pinned_registry_test cuda_pinned_registry_test.cc)
  target_include_directories(cuda_pinned_registry_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(cuda_pinned_registry_test PRIVATE llmp_cuda_device_memory
                        llmp_paging_kernels)
  llmp_gpu_gtest(cuda_pinned_registry_test DISCRETE ALL)
endif()

# The executed-plan recording's JSON lines (tests/support/plan_record.h),
# which docs/experiments/backend-proof-p2/plan_compare.py reads.
add_executable(plan_record_test plan_record_test.cc)
target_link_libraries(plan_record_test PRIVATE llmp_plan_record llmp_plan_record_sample)
llmp_gtest(plan_record_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# General JSON as untrusted input (base/json.h).
add_executable(json_test json_test.cc)
target_link_libraries(json_test PRIVATE llmp_json llmp_chat llmp_base)
llmp_gtest(json_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The tokenizer and chat fixtures, the pinned chat templates and the truth
# tables (tests/unit/data), copied into the build tree so that remote runs
# map them (LLMP_TEST_DATA).
set(tokenizer_data "${CMAKE_CURRENT_BINARY_DIR}/data")
file(GLOB_RECURSE tokenizer_data_files RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/data"
     CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/data/*.json"
     "${CMAKE_CURRENT_SOURCE_DIR}/data/*.jinja" "${CMAKE_CURRENT_SOURCE_DIR}/data/*_truth.txt")
foreach(file IN LISTS tokenizer_data_files)
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/data/${file}" "${tokenizer_data}/${file}" COPYONLY)
endforeach()

# Shared exact host-mask interval construction and existing validation contract.
add_executable(host_mask_test host_mask_test.cc)
target_link_libraries(host_mask_test PRIVATE llmp_model)
llmp_gtest(host_mask_test TEST_PREFIX unit. PROPERTIES LABELS unit)

if(LLMP_CUDA)
  add_executable(component_startup_gpu_test component_startup_gpu_test.cc)
  target_link_libraries(component_startup_gpu_test PRIVATE llmp_runtime_serving llmp_test_artifact_writer)
  llmp_gpu_gtest(component_startup_gpu_test)
  add_executable(gemma_norm_gpu_test gemma_norm_gpu_test.cc)
  target_include_directories(gemma_norm_gpu_test SYSTEM PRIVATE
      "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(gemma_norm_gpu_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(gemma_norm_gpu_test)
  add_executable(gemma4_serving_gpu_test gemma4_serving_gpu_test.cc)
  target_link_libraries(gemma4_serving_gpu_test PRIVATE llmp_runtime_serving llmp_test_v1_frozen)
  llmp_gpu_gtest(gemma4_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}"
                               "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Qwen single-slot serving screens on the published v1 artifacts.
  add_executable(qwen38_engine_serving_gpu_test qwen38_engine_serving_gpu_test.cc)
  target_link_libraries(qwen38_engine_serving_gpu_test PRIVATE llmp_ggml_kernels llmp_runtime_serving
                                                               llmp_test_v1_frozen)
  llmp_gpu_gtest(qwen38_engine_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # DeepSeek V4's serving domain and automatic envelope, and its published
  # v1 artifacts' frozen heads, state and spill.
  add_executable(dsv4_engine_target_gpu_test dsv4_engine_target_gpu_test.cc)
  target_link_libraries(dsv4_engine_target_gpu_test PRIVATE llmp_engine_core llmp_runtime_serving
                                                            llmp_test_v1_frozen)
  llmp_gpu_gtest(dsv4_engine_target_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # DeepSeek V4 Flash through the server on the shared engine: the plain-token
  # oracle, DSpark's joined waves and features, four slots' speculative waves,
  # prefill lookahead on and off, peer forks sharing compressed blocks (R3e3),
  # the fixed prompt's head, and every program
  # its automatic serving build lowers binding the complete expert domain.
  add_executable(dsv4_engine_serving_gpu_test dsv4_engine_serving_gpu_test.cc)
  target_include_directories(dsv4_engine_serving_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(dsv4_engine_serving_gpu_test PRIVATE llmp_runtime_serving llmp_json
                                                             llmp_test_golden llmp_test_v1_frozen)
  llmp_gpu_gtest(dsv4_engine_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # GLM-5.3-Flash EXL3 + DFlash2 through the server on the shared engine:
  # zero missing/unqualified numerical qualifications, greedy sanity, and
  # DFlash2 speculative decode parity vs plain decode (skips cleanly if
  # staged artifacts are absent).
  add_executable(glm53_models_gpu_test glm53_models_gpu_test.cc)
  target_link_libraries(glm53_models_gpu_test PRIVATE llmp_runtime_serving llmp_json
                                                      llmp_test_v1_frozen)
  llmp_gpu_gtest(glm53_models_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  add_executable(image_generation_gpu_test image_generation_gpu_test.cc)
  target_link_libraries(image_generation_gpu_test PRIVATE llmp_ggml_kernels llmp_runtime_serving llmp_test_v1_frozen)
  llmp_gpu_gtest(image_generation_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  add_executable(image_serving_gpu_test image_serving_gpu_test.cc)
  target_link_libraries(image_serving_gpu_test PRIVATE llmp_runtime_serving llmp_test_v1_frozen)
  llmp_gpu_gtest(image_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  add_executable(ming_image_gpu_test ming_image_gpu_test.cc)
  target_link_libraries(ming_image_gpu_test PRIVATE llmp_runtime_serving)
  llmp_gpu_gtest(ming_image_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  add_executable(minimax_h3_gpu_test minimax_h3_gpu_test.cc)
  target_link_libraries(minimax_h3_gpu_test PRIVATE llmp_runtime_serving)
  llmp_gpu_gtest(minimax_h3_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Gemma 2 and Gemma 3 on the shared engine through the server: heads,
  # state, spill, restart, the near-8K context and the swap transactions.
  add_executable(gemma_engine_serving_gpu_test gemma_engine_serving_gpu_test.cc)
  target_link_libraries(gemma_engine_serving_gpu_test PRIVATE llmp_runtime_serving
                                                              llmp_test_golden llmp_test_v1_frozen)
  llmp_gpu_gtest(gemma_engine_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Native v1 admission: approved Gemma3/26/31 against their frozen digests.
  add_executable(gemma_native_v1_serving_gpu_test gemma_native_v1_serving_gpu_test.cc)
  target_link_libraries(gemma_native_v1_serving_gpu_test PRIVATE llmp_runtime_serving
                                                                 llmp_test_v1_frozen)
  llmp_gpu_gtest(gemma_native_v1_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Dense decoder canaries (Llama 3.2 1B Q8_0 and Q4_K_M, Qwen2.5 0.5B FP16
  # and EXL3 4.0) served on the shared engine under kDefaultServingRecipe.
  add_executable(dense_decoder_serving_gpu_test dense_decoder_serving_gpu_test.cc)
  target_link_libraries(dense_decoder_serving_gpu_test PRIVATE llmp_runtime_serving
                                                               llmp_test_v1_frozen
                                                               llmp_test_golden)
  llmp_gpu_gtest(dense_decoder_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # T6a-4: chat-route logprobs against the literal route's rows, on both
  # backend paths, three formats of the small dense canaries.
  add_executable(chat_logprobs_serving_gpu_test chat_logprobs_serving_gpu_test.cc)
  target_link_libraries(chat_logprobs_serving_gpu_test PRIVATE llmp_runtime_serving
                                                               llmp_test_v1_frozen)
  llmp_gpu_gtest(chat_logprobs_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # `/metrics`' counting hooks (D-044) on real weights: A→B→A chat turns
  # through the node backend, every count against what each turn served.
  add_executable(metrics_serving_gpu_test metrics_serving_gpu_test.cc)
  target_link_libraries(metrics_serving_gpu_test PRIVATE llmp_runtime_serving llmp_test_v1_frozen)
  llmp_gpu_gtest(metrics_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # M6 P4b, P4c: concurrent cohorts on real weights: two co-resident models'
  # lanes overlapped through the node backend, each output its model's alone.
  add_executable(concurrent_serving_gpu_test concurrent_serving_gpu_test.cc)
  target_link_libraries(concurrent_serving_gpu_test PRIVATE llmp_runtime_serving
                                                            llmp_test_v1_frozen)
  llmp_gpu_gtest(concurrent_serving_gpu_test MODELS
                   TIMING "*/OverlapTiming.TimingOverlappedAgainstTimeSliced/*"
                          "ConcurrentServingGpu.TimingCoResidentSwitchSkip"
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # M6 F48: the pipelined decode step through the serving cohort on Llama 3.2
  # 1B (history copies off): claimed at C1 and C4, outputs as unpipelined.
  add_executable(pipelined_serving_gpu_test pipelined_serving_gpu_test.cc)
  target_link_libraries(pipelined_serving_gpu_test PRIVATE llmp_runtime_serving
                                                           llmp_test_v1_frozen)
  llmp_gpu_gtest(pipelined_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # M6 R4: retention entries end to end on Llama 3.2 1B (a prompt that
  # fills whole state extents publishes, claims and is found next turn);
  # R5b2b: forks from entries that outlived their branch, one process per
  # model group (the dense canaries, GLM-4.7-Flash, Qwen3.8).
  add_executable(retention_serving_gpu_test retention_serving_gpu_test.cc)
  target_link_libraries(retention_serving_gpu_test PRIVATE llmp_runtime_serving
                                                           llmp_test_v1_frozen)
  llmp_gpu_gtest(retention_serving_gpu_test MODELS
                   GROUPS "DenseDecoderEntryForkGpu=*/EntryForkGpu.*/llama*:*/EntryForkGpu.*/qwen2*"
                          "DenseDecoderEntrySpillGpu=*/EntrySpillGpu.*/llama*:*/EntrySpillGpu.*/qwen2*"
                          "EntrySpillGpu.Glm47=*/EntrySpillGpu.*/glm_4_7_flash_q8_0"
                          "EntryForkGpu.Glm47=*/EntryForkGpu.*/glm_4_7_flash_q8_0"
                          "EntryForkGpu.Qwen38=*/EntryForkGpu.*/qwen38_gguf:*/EntrySwapRoomGpu.*/qwen38_gguf"
                          "EntrySpillGpu.Qwen38=*/EntrySpillGpu.*/qwen38_gguf"
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # A composite pipeline on the server (runtime/engine_pipeline.h): the
  # published Qwen2.5 0.5B FP16 artifact as a speech-shaped composition's
  # token stage and a trivial typed table lookup (the generic runner's
  # fixture, not a model claim), batched and swapped with the plain LLM.
  add_executable(pipeline_serving_gpu_test pipeline_serving_gpu_test.cc)
  target_link_libraries(pipeline_serving_gpu_test PRIVATE llmp_runtime_serving
                                                          llmp_test_v1_frozen
                                                          llmp_test_artifact_writer)
  llmp_gpu_gtest(pipeline_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Gemma 4 E4B audio's quality gates against transformers (P4b,
  # bounds-p4b.json): teacher-forced scores and transcription WER.
  add_executable(audio_quality_gpu_test audio_quality_gpu_test.cc)
  target_include_directories(audio_quality_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(audio_quality_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_chat
                                                       llmp_json llmp_test_golden
                                                       llmp_test_v1_frozen)
  llmp_gpu_gtest(audio_quality_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Gemma 4 E4B with its vision and audio towers as one model (AUDIO-3):
  # the E4B vision tower's gate, one image and one clip teacher-forced
  # against transformers, the mixed prompt's exact invariants.
  add_executable(media_mixed_gpu_test media_mixed_gpu_test.cc)
  target_include_directories(media_mixed_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(media_mixed_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_chat
                                                     llmp_json llmp_test_golden
                                                     llmp_test_v1_frozen)
  llmp_gpu_gtest(media_mixed_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Gemma 4 E4B served with its audio tower (P4b): chat input_audio,
  # /v1/audio/transcriptions, audio batched beside text.
  add_executable(audio_serving_gpu_test audio_serving_gpu_test.cc)
  target_include_directories(audio_serving_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(audio_serving_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_chat
                                                       llmp_json llmp_test_golden
                                                       llmp_test_v1_frozen)
  llmp_gpu_gtest(audio_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # EmbeddingGemma-2 real-weight GPU import, batched execution & HF comparison (EMB).
  add_executable(embedding_retrieval_gpu_test embedding_retrieval_gpu_test.cc)
  target_link_libraries(embedding_retrieval_gpu_test PRIVATE llmp_runtime_serving llmp_json
                                                            llmp_test_artifact_writer)
  llmp_gpu_gtest(embedding_retrieval_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  add_executable(embedding_gemma2_gpu_test embedding_gemma2_gpu_test.cc)
  target_include_directories(embedding_gemma2_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(embedding_gemma2_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_json)
  llmp_gpu_gtest(embedding_gemma2_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Gemma 4 E4B's audio tower on the GPU against HF transformers (P4): the
  # archived mmproj imported with --component audio, its stage run alone.
  add_executable(audio_encoder_gpu_test audio_encoder_gpu_test.cc)
  target_include_directories(audio_encoder_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(audio_encoder_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_chat
                                                       llmp_json llmp_test_golden
                                                       llmp_test_v1_frozen llmp_test_artifact_writer)
  llmp_gpu_gtest(audio_encoder_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # The Qwen3-TTS 12 Hz codec decoder on the GPU against qwen-tts (P6a-1).
  add_executable(qwen3_tts_codec_gpu_test qwen3_tts_codec_gpu_test.cc)
  target_include_directories(qwen3_tts_codec_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(qwen3_tts_codec_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_json
                                                         llmp_test_golden llmp_test_v1_frozen
                                                         llmp_test_artifact_writer)
  llmp_gpu_gtest(qwen3_tts_codec_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # The Qwen3-TTS talker's teacher-forced first codes against qwen-tts (P6a-2c).
  add_executable(qwen3_tts_talker_gpu_test qwen3_tts_talker_gpu_test.cc)
  target_include_directories(qwen3_tts_talker_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(qwen3_tts_talker_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_json
                                                          llmp_test_golden llmp_test_v1_frozen)
  llmp_gpu_gtest(qwen3_tts_talker_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # The Qwen3-TTS code predictor's teacher-forced codes 1..15 against qwen-tts (P6a-2d).
  add_executable(qwen3_tts_predictor_gpu_test qwen3_tts_predictor_gpu_test.cc)
  target_include_directories(qwen3_tts_predictor_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(qwen3_tts_predictor_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_json llmp_chat
                                                             llmp_test_golden llmp_test_v1_frozen
                                                             llmp_test_artifact_writer)
  llmp_gpu_gtest(qwen3_tts_predictor_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Qwen3-TTS 0.6B CustomVoice end to end: talker, predictor and codec in one
  # speech pipeline, its waveforms for the end-to-end and ASR gates (P6a-2g).
  add_executable(qwen3_tts_speech_gpu_test qwen3_tts_speech_gpu_test.cc)
  target_include_directories(qwen3_tts_speech_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(qwen3_tts_speech_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_json
                                                          llmp_chat llmp_test_golden)
  llmp_gpu_gtest(qwen3_tts_speech_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Qwen3-TTS Base speaker encoder, voice cloning, and 1.7B variants (P6a-Base).
  add_executable(qwen3_tts_base_gpu_test qwen3_tts_base_gpu_test.cc)
  target_include_directories(qwen3_tts_base_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(qwen3_tts_base_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_json
                                                        llmp_chat llmp_test_golden)
  llmp_gpu_gtest(qwen3_tts_base_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Whisper-large-v3-turbo end to end on /v1/audio/transcriptions (slice WH).
  add_executable(whisper_gpu_test whisper_gpu_test.cc)
  target_include_directories(whisper_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(whisper_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_chat
                                                 llmp_test_golden)
  llmp_gpu_gtest(whisper_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Kokoro-82M end to end on /v1/audio/speech (slice P6c).
  add_executable(kokoro_gpu_test kokoro_gpu_test.cc)
  target_include_directories(kokoro_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(kokoro_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_chat
                                                llmp_test_golden)
  llmp_gpu_gtest(kokoro_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Breeze-TTS-2 end to end on /v1/audio/speech (slice P6b).
  add_executable(breeze_tts_gpu_test breeze_tts_gpu_test.cc)
  target_include_directories(breeze_tts_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(breeze_tts_gpu_test PRIVATE llmp_cli llmp_runtime_serving llmp_chat
                                                    llmp_test_golden)
  llmp_gpu_gtest(breeze_tts_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Gemma 3's SigLIP tower on the GPU against llama.cpp mtmd's encoder rows (P3a).
  add_executable(vision_encoder_gpu_test vision_encoder_gpu_test.cc)
  target_include_directories(vision_encoder_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_encoder_gpu_test PRIVATE llmp_runtime_serving llmp_chat llmp_json
                                                        llmp_test_golden llmp_test_v1_frozen
                                                        llmp_test_artifact_writer)
  llmp_gpu_gtest(vision_encoder_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # D-129's vision LLM (P3a-2): Gemma 3 4B QAT with its SigLIP tower served
  # as one model, images through the chat route's path against mtmd.
  add_executable(vision_serving_gpu_test vision_serving_gpu_test.cc)
  target_include_directories(vision_serving_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_serving_gpu_test PRIVATE llmp_runtime_serving llmp_chat llmp_json
                                                        llmp_test_golden llmp_test_v1_frozen)
  # MediaIn's WebP and HEIC inputs end to end (data/media).
  target_compile_definitions(vision_serving_gpu_test PRIVATE
      "LLMP_MEDIA_IMAGES=\"${CMAKE_CURRENT_SOURCE_DIR}/data/media/inputs/images\"")
  # DocIn-2c: a PDF's pages reach the model as images (the PDF fixtures; the
  # test is given llmp-pdf by its environment, skips without it, and finds the
  # reference pages in <models dir>/references/m35-docin2c/reference).
  target_compile_definitions(vision_serving_gpu_test PRIVATE
      "LLMP_DOCPAGE_PDFS=\"${CMAKE_CURRENT_SOURCE_DIR}/data/pdf\"")
  set(vision_serving_environment "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                                 "LLMP_TEST_DATA=${tokenizer_data}")
  if(TARGET llmp-pdf)
    list(APPEND vision_serving_environment "LLMP_PDF_PROGRAM=$<TARGET_FILE:llmp-pdf>")
  endif()
  llmp_gpu_gtest(vision_serving_gpu_test MODELS
                   ENVIRONMENT ${vision_serving_environment})
  # Multi-section rotary positions (P3b-1a): Qwen3.8-27B with mtmd's encoder
  # rows injected at their grids, teacher-forced against mtmd.
  add_executable(mrope_gpu_test mrope_gpu_test.cc)
  target_include_directories(mrope_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(mrope_gpu_test PRIVATE llmp_runtime_serving llmp_json llmp_test_golden
                                               llmp_test_v1_frozen)
  llmp_gpu_gtest(mrope_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Qwen3-VL's tower (P3b-1b): the qwen3vl_merger mmproj against mtmd's rows,
  # then served with Qwen3.8-27B through the chat route's path.
  add_executable(vision_qwen_gpu_test vision_qwen_gpu_test.cc)
  target_include_directories(vision_qwen_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_qwen_gpu_test PRIVATE llmp_runtime_serving llmp_chat llmp_json
                                                     llmp_test_golden llmp_test_v1_frozen
                                                     llmp_test_artifact_writer)
  llmp_gpu_gtest(vision_qwen_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Pixtral (Mistral Small 4) and Llama 4 Scout vision towers (P3b-2-VISION).
  add_executable(vision_pixtral_llama4_gpu_test vision_pixtral_llama4_gpu_test.cc)
  target_include_directories(vision_pixtral_llama4_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_pixtral_llama4_gpu_test PRIVATE llmp_runtime_serving llmp_chat
                                                               llmp_json llmp_test_golden
                                                               llmp_test_v1_frozen
                                                               llmp_test_artifact_writer)
  llmp_gpu_gtest(vision_pixtral_llama4_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # C-RADIO vision tower (Nemotron 3.5 Super VL, F13-Nemotron-VL).
  add_executable(vision_radio_gpu_test vision_radio_gpu_test.cc)
  target_include_directories(vision_radio_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_radio_gpu_test PRIVATE llmp_runtime_serving llmp_chat
                                                      llmp_json llmp_test_golden
                                                      llmp_test_v1_frozen
                                                      llmp_test_artifact_writer)
  llmp_gpu_gtest(vision_radio_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Inkling 2 vision tower (thinkingmachines/Inkling-2-Mini, INK-VISION).
  add_executable(vision_inkling_gpu_test vision_inkling_gpu_test.cc)
  target_include_directories(vision_inkling_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_inkling_gpu_test PRIVATE llmp_runtime_serving llmp_chat
                                                        llmp_json llmp_test_golden
                                                        llmp_test_v1_frozen
                                                        llmp_test_artifact_writer)
  llmp_gpu_gtest(vision_inkling_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Muse Glimmer 1.5 ViT-G/14 vision tower non-square 560x840 parity vs HF.
  add_executable(vision_muse15_gpu_test vision_muse15_gpu_test.cc)
  target_include_directories(vision_muse15_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_muse15_gpu_test PRIVATE llmp_runtime_serving llmp_chat
                                                       llmp_json llmp_test_golden
                                                       llmp_test_v1_frozen
                                                       llmp_test_artifact_writer)
  llmp_gpu_gtest(vision_muse15_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Qwen3-Omni DeepStack vision tower + thinker E2E (Cloudflare/clef-omni, C8J).
  add_executable(vision_qwen_omni_gpu_test vision_qwen_omni_gpu_test.cc)
  target_include_directories(vision_qwen_omni_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_qwen_omni_gpu_test PRIVATE llmp_runtime_serving llmp_chat
                                                          llmp_json llmp_test_golden
                                                          llmp_test_v1_frozen
                                                          llmp_test_artifact_writer)
  llmp_gpu_gtest(vision_qwen_omni_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # D-129's vision LLM for Gemma 4 (P3a-3): 26B-A4B and 31B with their
  # gemma4v towers, images through the chat route's path against mtmd.
  add_executable(vision_serving_gemma4_gpu_test vision_serving_gemma4_gpu_test.cc)
  target_include_directories(vision_serving_gemma4_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(vision_serving_gemma4_gpu_test PRIVATE llmp_runtime_serving llmp_chat
                                                              llmp_json llmp_test_golden
                                                              llmp_test_v1_frozen)
  llmp_gpu_gtest(vision_serving_gemma4_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Gemma 4 with its assistant as the drafter: published v1 artifacts against
  # the frozen digests (tests/support/v1_frozen.h).
  add_executable(gemma_assistant_v1_gpu_test gemma_assistant_v1_gpu_test.cc)
  target_link_libraries(gemma_assistant_v1_gpu_test PRIVATE llmp_runtime_serving
                                                            llmp_test_v1_frozen)
  llmp_gpu_gtest(gemma_assistant_v1_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")
  # Weight files across real switches between Gemma 2 and Gemma 3: only the
  # resident model's shards open (engine/paged_node.h SetActive).
  add_executable(weight_files_serving_gpu_test weight_files_serving_gpu_test.cc)
  target_link_libraries(weight_files_serving_gpu_test PRIVATE llmp_runtime_serving llmp_artifact
                                                              llmp_test_v1_frozen)
  llmp_gpu_gtest(weight_files_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
endif()

# The native tokenizer (M3) on synthetic vocabularies, in every profile.
add_executable(tokenizer_test tokenizer_test.cc)
target_link_libraries(tokenizer_test PRIVATE llmp_tokenizer)
llmp_gtest(tokenizer_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(tokenizer_assets_test tokenizer_assets_test.cc)
target_link_libraries(tokenizer_assets_test PRIVATE llmp_runtime llmp_tokenizer llmp_config
                                                   llmp_test_artifact_writer)
llmp_gtest(tokenizer_assets_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The chat renderers against their references' text (D-067), and JSON as
# Python prints it.
add_executable(tool_calls_test tool_calls_test.cc)
target_link_libraries(tool_calls_test PRIVATE llmp_chat llmp_json)
llmp_gtest(tool_calls_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(tool_grammar_test tool_grammar_test.cc)
target_link_libraries(tool_grammar_test PRIVATE llmp_chat llmp_json)
llmp_gtest(tool_grammar_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Qwen3-TTS's talker prompt (P6a-2e): its layout, and under the models label
# every P6a clip's rows from the archived checkpoint's tokenizer against
# upstream's (the standing forced truth on the Sparks).
add_executable(speech_prompt_test speech_prompt_test.cc)
target_link_libraries(speech_prompt_test PRIVATE llmp_chat llmp_json llmp_base)
llmp_gtest(speech_prompt_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(kokoro_g2p_test kokoro_g2p_test.cc)
target_link_libraries(kokoro_g2p_test PRIVATE llmp_chat llmp_json llmp_base)
llmp_gtest(kokoro_g2p_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(speech_prompt_models_test speech_prompt_test.cc)
target_compile_definitions(speech_prompt_models_test PRIVATE LLMP_SPEECH_PROMPT_MODELS)
target_include_directories(speech_prompt_models_test PRIVATE "${PROJECT_SOURCE_DIR}/tests"
                                                             "${PROJECT_SOURCE_DIR}/tests/support")
target_link_libraries(speech_prompt_models_test PRIVATE llmp_chat llmp_tokenizer llmp_json
                                                        llmp_base llmp_test_golden llmp_test_v1_frozen)
llmp_gtest(speech_prompt_models_test TEST_PREFIX unit. PROPERTIES LABELS models)
add_executable(chat_test chat_test.cc)
add_executable(retention_index_test retention_index_test.cc)
target_link_libraries(retention_index_test PRIVATE llmp_runtime llmp_base)
llmp_gtest(retention_index_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(retention_release_test retention_release_test.cc)
target_link_libraries(retention_release_test PRIVATE llmp_runtime llmp_base)
llmp_gtest(retention_release_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(retention_serving_test retention_serving_test.cc)
target_link_libraries(retention_serving_test PRIVATE llmp_runtime llmp_base)
llmp_gtest(retention_serving_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(turn_reuse_test turn_reuse_test.cc)
target_link_libraries(turn_reuse_test PRIVATE llmp_runtime llmp_chat llmp_tokenizer llmp_base)
llmp_gtest(turn_reuse_test TEST_PREFIX unit. PROPERTIES LABELS unit
           ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")
target_link_libraries(chat_test PRIVATE llmp_chat llmp_json llmp_base)
llmp_gtest(chat_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# Python's str case operations (chat/pycase.h) against Python 3.12 over
# every code point, and against Jinja2's title filter.
add_executable(pycase_test pycase_test.cc)
target_link_libraries(pycase_test PRIVATE llmp_chat llmp_json llmp_tokenizer llmp_base)
llmp_gtest(pycase_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# The Jinja-subset interpreter: snippets against transformers' text,
# provenance, and its bounds under hostile templates.
add_executable(jinja_test jinja_test.cc)
target_link_libraries(jinja_test PRIVATE llmp_chat llmp_json llmp_base)
llmp_gtest(jinja_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# Choosing a template's renderer (hash, probe, interpreter), interpreted
# rendering with its marked control tokens; and the real-template corpus
# against transformers (label `models`: the corpus lives on the Sparks).
add_executable(chat_template_test chat_template_test.cc)
target_link_libraries(chat_template_test PRIVATE llmp_chat llmp_json llmp_base)
llmp_gtest(chat_template_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")
# The actual approved Gemma2 template remains interpreted, including its
# system refusal and the end-of-turn stop from the kept GGUF metadata.
add_executable(gemma2_chat_assets_test gemma2_chat_assets_test.cc)
target_link_libraries(gemma2_chat_assets_test PRIVATE llmp_runtime llmp_chat llmp_model llmp_base
                                                      llmp_test_v1_frozen)
llmp_gtest(gemma2_chat_assets_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models")

add_executable(chat_corpus_test chat_corpus_test.cc)
target_link_libraries(chat_corpus_test PRIVATE llmp_chat llmp_json llmp_base)
llmp_gtest(chat_corpus_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models"
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# chat_template_kwargs: the variables a template reads, what the chat route
# takes and refuses (slice CTK), and each pinned template's renderings under
# each kwarg against transformers (docs/experiments/m35-ctk/golden/).
add_executable(chat_kwargs_test chat_kwargs_test.cc)
target_include_directories(chat_kwargs_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(chat_kwargs_test PRIVATE llmp_chat llmp_json llmp_base)
llmp_gtest(chat_kwargs_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")
add_executable(chat_kwargs_golden_test chat_kwargs_golden_test.cc)
target_include_directories(chat_kwargs_golden_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(chat_kwargs_golden_test PRIVATE llmp_chat llmp_tokenizer llmp_json llmp_base
                                                      llmp_test_golden)
llmp_gtest(chat_kwargs_golden_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models"
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# gpt-oss's harmony template through the interpreter, and the GGUF
# tokenizer, against transformers (docs/experiments/m35-gpt-oss-120b/golden/).
add_executable(gpt_oss_chat_test gpt_oss_chat_test.cc)
target_include_directories(gpt_oss_chat_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(gpt_oss_chat_test PRIVATE llmp_chat llmp_tokenizer llmp_json llmp_base
                                                llmp_test_golden)
llmp_gtest(gpt_oss_chat_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models"
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# GLM-4.7-Flash's chat template through the interpreter, and the GGUF
# tokenizer, against transformers (docs/experiments/m35-glm-4-7-flash/golden/).
add_executable(glm_chat_test glm_chat_test.cc)
target_include_directories(glm_chat_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(glm_chat_test PRIVATE llmp_chat llmp_tokenizer llmp_json llmp_base
                                            llmp_test_golden llmp_test_v1_frozen)
llmp_gtest(glm_chat_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models"
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# The tokenizer and renderers against the references' token IDs on the real
# vocabularies, and NFC against UCD's NormalizationTest: label `models` too,
# since the files live on the Sparks.
add_executable(tokenizer_models_test tokenizer_models_test.cc)
target_link_libraries(tokenizer_models_test PRIVATE llmp_chat llmp_tokenizer llmp_json llmp_base
                                                    llmp_test_v1_frozen)
llmp_gtest(tokenizer_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models"
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# Greedy and seeded sampling (execution/sampling.h).
add_executable(adaptive_wave_mode_test adaptive_wave_mode_test.cc)
target_link_libraries(adaptive_wave_mode_test PRIVATE llmp_execution)
llmp_gtest(adaptive_wave_mode_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(draft_schedule_test draft_schedule_test.cc)
target_link_libraries(draft_schedule_test PRIVATE llmp_execution)
llmp_gtest(draft_schedule_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(confidence_budget_test confidence_budget_test.cc)
target_link_libraries(confidence_budget_test PRIVATE llmp_execution)
llmp_gtest(confidence_budget_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(sampling_test sampling_test.cc)
target_link_libraries(sampling_test PRIVATE llmp_sampling llmp_tripwire_metrics)
llmp_gtest(sampling_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(cross_history_test cross_history_test.cc)
target_link_libraries(cross_history_test PRIVATE llmp_sampling)
llmp_gtest(cross_history_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The implementation registry and plans (D-053), on fake declarations, and
# the capabilities selection reads (D-108).
add_executable(execution_test execution_test.cc)
target_link_libraries(execution_test PRIVATE llmp_execution)
llmp_gtest(execution_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(ggml_measured_ranks_test ggml_measured_ranks_test.cc)
target_link_libraries(ggml_measured_ranks_test PRIVATE llmp_execution)
llmp_gtest(ggml_measured_ranks_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Tensor formats (D-108): encodings, layouts and the size rule.
add_executable(format_test format_test.cc format_slice_test.cc)
target_link_libraries(format_test PRIVATE llmp_format)
llmp_gtest(format_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The CPU reference decoders (D-108), against GGML's dequantization and
# hand-computed values.
add_executable(reference_decode_test reference_decode_test.cc)
target_link_libraries(reference_decode_test PRIVATE llmp_reference_kernels llmp_ggml_base)
llmp_gtest(reference_decode_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The device decoders' geometry (kernels/decode/operand.h) against the
# format layer's, in every profile.
add_executable(grouped_worklist_test grouped_worklist_test.cc)
target_link_libraries(grouped_worklist_test PRIVATE llmp_step_common llmp_fake_device_backend)
llmp_gtest(grouped_worklist_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(q8_state_test q8_state_test.cc)
target_link_libraries(q8_state_test PRIVATE llmp_components llmp_reference_kernels llmp_spec
                                           llmp_model llmp_artifact llmp_json llmp_ggml_tensors
                                           llmp_fake_device_backend llmp_base)
llmp_gtest(q8_state_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(decode_test decode_test.cc)
target_link_libraries(decode_test PRIVATE llmp_format llmp_reference_kernels)
llmp_gtest(decode_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The graph IR (D-107): the builder's shape rules, the verifier, the
# canonical digest and the decompositions' structure.
add_executable(ir_test ir_test.cc)
target_link_libraries(ir_test PRIVATE llmp_ir)
llmp_gtest(ir_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The reference executor of op set v1 against hand values and independent
# formulas, composite ops against their decompositions, simulated devices.
add_executable(reference_exec_test reference_exec_test.cc)
target_link_libraries(reference_exec_test PRIVATE llmp_reference_kernels llmp_ir llmp_sampling)
llmp_gtest(reference_exec_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The media operations (I1): the reference executor's definitions and their
# decompositions against upstream PyTorch and transformers
# (docs/experiments/m35-media-ops/golden/, tools/reference/media_ops_golden.py,
# loaded through support/golden.h).
# gpt-oss's YaRN rotation (rounded and unrounded correction ranges) in the
# reference executor against transformers' frequencies
# (docs/experiments/m35-gpt-oss-120b/golden/, tools/reference/
# gpt_oss_yarn_golden.py; its provenance names the archived config, so
# `models`).
add_executable(gpt_oss_rope_test gpt_oss_rope_test.cc)
target_include_directories(gpt_oss_rope_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(gpt_oss_rope_test PRIVATE llmp_reference_kernels llmp_ir llmp_format llmp_base
                                                llmp_json llmp_test_golden)
llmp_gtest(gpt_oss_rope_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models")

add_executable(ir_media_ops_test ir_media_ops_test.cc)
target_include_directories(ir_media_ops_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(ir_media_ops_test PRIVATE llmp_reference_kernels llmp_ir llmp_format llmp_base
                                                llmp_json llmp_test_golden)
llmp_gtest(ir_media_ops_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# D-068's shape contracts: state representations and composed contexts
# (model_test), and request programs planned from them and driven through
# admission, the ledgers and the catalog over the fake device-memory
# provider (shapes_test), in every profile.
add_executable(model_test model_test.cc)
target_link_libraries(model_test PRIVATE llmp_model)
llmp_gtest(model_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# State contracts (model/state_contract.h): each family's state reproduced
# byte for byte from contracts against the M3 layouts in closed form, a
# verify's saves, representations and the kept layout's identity.
add_executable(state_contract_test state_contract_test.cc)
target_link_libraries(state_contract_test PRIVATE llmp_model)
llmp_gtest(state_contract_test TEST_PREFIX unit. PROPERTIES LABELS unit)


add_executable(shapes_test shapes_test.cc)
target_link_libraries(shapes_test PRIVATE llmp_execution llmp_scheduler llmp_fake_providers)
llmp_gtest(shapes_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# GGML tensor descriptors over llmpalooza memory, in every profile, and GGML's
# CUDA launchers and the cuBLAS path under llmpalooza's launch context on a
# real device (label `gpu`, so only on a Spark). On a discrete GPU the
# build targets (`gpu-discrete`, D-082), the launchers' smoke: identical
# results across cudaMalloc, device VMM and host VMM, and the launch
# context's rules. The plan, operation and cuBLAS tests compare with GB10
# records and stay GB10-only.
add_executable(ggml_tensors_test ggml_tensors_test.cc)
target_link_libraries(ggml_tensors_test PRIVATE llmp_ggml_tensors)
llmp_gtest(ggml_tensors_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Generic graph planning, activation placement and lane/KV controls.
add_executable(ggml_graph_test ggml_graph_test.cc)
target_link_libraries(ggml_graph_test PRIVATE llmp_ggml_tensors)
llmp_gtest(ggml_graph_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# A runner's plan cache (engine/plan_cache.h) and prefill lookahead
# (engine/prefill_lookahead.h), host-only, in every profile.
add_executable(plan_cache_test plan_cache_test.cc)
target_link_libraries(plan_cache_test PRIVATE llmp_engine_core llmp_fake_device_backend)
llmp_gtest(plan_cache_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The engine core (engine/CMakeLists.txt) on the fake device backend, in
# every profile: the device runtime over host memory and the paging
# kernels as host loops (providers/fake/fake_device_runtime.h,
# kernels/paging/host_paging.cc), the core's live state on a paged node
# over them (live_state_test.cc, as on a GB10 above), the request cohort's
# host-only rules, releasing a partly created region (paged_node.h
# ReleaseMapped) and the expert slab's pages (paged_weights.h LayOutSlab).
add_executable(fake_device_runtime_test fake_device_runtime_test.cc)
target_link_libraries(fake_device_runtime_test PRIVATE llmp_fake_device_backend)
llmp_gtest(fake_device_runtime_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(live_state_fake_test live_state_test.cc)
target_link_libraries(live_state_fake_test PRIVATE llmp_runtime llmp_engine_core
                                                   llmp_fake_device_backend)
# Its fault injection (an unproven copy's recovery) needs the fake device.
target_compile_definitions(live_state_fake_test PRIVATE LLMP_TEST_FAKE_DEVICE=1)
llmp_gtest(live_state_fake_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The shared slot lifecycle with a target and two drafters' state.
add_executable(slot_lifecycle_test slot_lifecycle_test.cc)
target_link_libraries(slot_lifecycle_test PRIVATE llmp_engine_core llmp_fake_device_backend
                                                  llmp_platform)
llmp_gtest(slot_lifecycle_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The one model runner, its wave composer and prefill orchestrator over a
# fake step source (tests/support/fake_step_source.h).
add_executable(step_transaction_test step_transaction_test.cc)
target_link_libraries(step_transaction_test PRIVATE llmp_engine_core llmp_fake_device_backend)
llmp_gtest(step_transaction_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit)

add_executable(model_runner_test model_runner_test.cc)
target_link_libraries(model_runner_test PRIVATE llmp_engine_core llmp_fake_step_source
                                                llmp_fake_device_backend llmp_platform
                                                llmp_test_artifact_writer llmp_ggml_tensors)
llmp_gtest(model_runner_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# Decoding modes with two drafters (a cascade and alternatives), verify,
# accept and rollback, over the same fake step source.
add_executable(decoding_test decoding_test.cc)
target_link_libraries(decoding_test PRIVATE llmp_engine_core llmp_fake_step_source
                                            llmp_fake_device_backend llmp_platform)
llmp_gtest(decoding_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# An anchored drafter over its target's frozen state and tapped features
# (Gemma 4's assistant's decoding), the features' sources and the computed
# inputs the runner stages, over the same fake step source.
add_executable(compound_routed_test compound_routed_test.cc)
target_link_libraries(compound_routed_test PRIVATE llmp_engine_core llmp_fake_step_source
                                                 llmp_fake_device_backend llmp_test_artifact_writer)
llmp_gtest(compound_routed_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(prompt_wave_test prompt_wave_test.cc)
target_link_libraries(prompt_wave_test PRIVATE llmp_engine_core llmp_fake_step_source
                                                   llmp_fake_device_backend llmp_platform)
llmp_gtest(prompt_wave_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(anchored_drafter_test anchored_drafter_test.cc)
target_link_libraries(anchored_drafter_test PRIVATE llmp_engine_core llmp_fake_step_source
                                                    llmp_fake_device_backend llmp_platform)
llmp_gtest(anchored_drafter_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The LLM serving adapter over the shared runner (runtime/serving.h):
# Llm's conversations, waves, speculation with two drafters, spills, turn
# checkpoints, recovery and kept conversations in a file a stage (D-105's
# record version 2), over the same fake step source.
add_executable(execution_contract_test execution_contract_test.cc)
target_link_libraries(execution_contract_test PRIVATE llmp_engine_core llmp_warnings)
llmp_gtest(execution_contract_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(llm_prompt_sessions_test llm_prompt_sessions_test.cc)
target_link_libraries(llm_prompt_sessions_test PRIVATE llmp_runtime_llm llmp_engine_core
                                                       llmp_fake_step_source llmp_fake_device_backend
                                                       llmp_platform)
llmp_gtest(llm_prompt_sessions_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(snapshot_store_test snapshot_store_test.cc)
target_link_libraries(snapshot_store_test PRIVATE llmp_runtime_llm llmp_engine_core
                                                    llmp_fake_step_source llmp_fake_device_backend
                                                    llmp_platform llmp_warnings)
llmp_gtest(snapshot_store_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(engine_image_test engine_image_test.cc)
target_link_libraries(engine_image_test PRIVATE llmp_runtime_llm llmp_fake_device_backend
                                                llmp_test_artifact_writer)
llmp_gtest(engine_image_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The composite pipeline runner (runtime/engine_pipeline.h): a real Llm token
# stage and StagedExecution typed stage on the fake device, joined batches,
# the tap edge's consumer half and the lifecycle as one model.
add_executable(engine_pipeline_test engine_pipeline_test.cc)
target_link_libraries(engine_pipeline_test PRIVATE llmp_runtime_llm llmp_engine_core
                                                   llmp_fake_step_source llmp_fake_device_backend
                                                   llmp_test_artifact_writer llmp_ggml_tensors
                                                   llmp_platform)
llmp_gtest(engine_pipeline_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(engine_llm_test engine_llm_test.cc)
target_link_libraries(engine_llm_test PRIVATE llmp_runtime_llm llmp_engine_core
                                              llmp_fake_step_source llmp_fake_device_backend
                                              llmp_platform)
llmp_gtest(engine_llm_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The entry spill's refusal and corruption paths on the fake backend (M6
# R5b2d): a real entry store under the scratch directory (direct I/O).
add_executable(entry_spill_test entry_spill_test.cc)
target_link_libraries(entry_spill_test PRIVATE llmp_runtime_llm llmp_runtime llmp_engine_core
                                               llmp_fake_step_source llmp_fake_device_backend
                                               llmp_memory llmp_platform)
llmp_gtest(entry_spill_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(llm_serving_test llm_serving_test.cc)
target_link_libraries(llm_serving_test PRIVATE llmp_runtime_llm llmp_engine_core
                                               llmp_fake_step_source llmp_fake_device_backend
                                               llmp_platform)
llmp_gtest(llm_serving_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# Weight files open only while their model is active (engine/paged_node.h
# SetActive, scheduler/files.h): artifacts written for the test
# paged on the fake device backend, the process's descriptors counted.
add_executable(weight_files_test weight_files_test.cc)
target_link_libraries(weight_files_test PRIVATE llmp_engine_core llmp_fake_device_backend
                                                llmp_platform llmp_test_artifact_writer)
llmp_gtest(weight_files_test TEST_PREFIX unit.fake. WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
             PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(request_cohort_test request_cohort_test.cc)
target_link_libraries(request_cohort_test PRIVATE llmp_engine_core llmp_fake_device_backend)
llmp_gtest(request_cohort_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Models' own workspaces (M6, D-144): disjoint ranges, growth, release
# ordering and provider refusals on the fake device.
add_executable(workspace_backing_test workspace_backing_test.cc)
target_link_libraries(workspace_backing_test PRIVATE llmp_engine_core llmp_fake_device_backend)
llmp_gtest(workspace_backing_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(release_mapped_test release_mapped_test.cc)
target_link_libraries(release_mapped_test PRIVATE llmp_engine_core llmp_fake_device_backend
                                                llmp_test_artifact_writer)
llmp_gtest(release_mapped_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Same source, explicit measurement invocation only; never a CTest timing gate.
add_executable(weights_ordinal_screen release_mapped_test.cc)
target_compile_definitions(weights_ordinal_screen PRIVATE LLMP_WEIGHT_ORDINAL_SCREEN=1)
target_link_libraries(weights_ordinal_screen PRIVATE llmp_engine_core llmp_fake_device_backend
                      llmp_test_artifact_writer llmp_test_main llmp_test_expected llmp_warnings)
llmp_test_executable(weights_ordinal_screen)


add_executable(slab_layout_test slab_layout_test.cc)
target_link_libraries(slab_layout_test PRIVATE llmp_engine_core llmp_fake_device_backend)
llmp_gtest(slab_layout_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(ggml_validate_test ggml_validate_test.cc)
add_executable(gemma_norm_test gemma_norm_test.cc)
target_link_libraries(gemma_norm_test PRIVATE llmp_ggml_tensors)
llmp_gtest(gemma_norm_test TEST_PREFIX unit. PROPERTIES LABELS unit)
target_link_libraries(ggml_validate_test PRIVATE llmp_ggml_tensors)
llmp_gtest(ggml_validate_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The checks of the operations DeepSeek V4 Flash and Qwen3.8 Flash add
# (kernels/ggml/validate_ext.h), in every profile.
add_executable(ggml_ext_validate_test ggml_ext_validate_test.cc)
target_link_libraries(ggml_ext_validate_test PRIVATE llmp_ggml_tensors)
llmp_gtest(ggml_ext_validate_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(gemma_moe_test gemma_moe_test.cc)
target_link_libraries(gemma_moe_test PRIVATE llmp_ggml_tensors)
llmp_gtest(gemma_moe_test TEST_PREFIX unit. PROPERTIES LABELS unit)

if(LLMP_CUDA)
  add_executable(gemma_moe_gpu_test gemma_moe_gpu_test.cc)
  target_include_directories(gemma_moe_gpu_test SYSTEM PRIVATE
                            "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(gemma_moe_gpu_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(gemma_moe_gpu_test)

  add_executable(ggml_kernels_test ggml_kernels_test.cc)
  target_include_directories(ggml_kernels_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(ggml_kernels_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(ggml_kernels_test
                   DISCRETE GgmlMemoryTest.HostAndDeviceVmmMatchCudaMallocBitForBit
                            GgmlKernelsTest.LaunchesUseTheProvidersContextAndStreamOrder
                            GgmlKernelsTest.AnUnknownSubmissionFaultsTheContext
                            GgmlKernelsTest.AnErrorPendingOnTheThreadRefusesOneContext
                            GgmlKernelsTest.WhatDoesNotFitIsRefusedAndALaunchErrorIsAFault)

  # The module's implementation identities follow every one of its source
  # files (src/kernels/ggml/module_digest.cmake). A script on the build
  # host, so it runs in every CUDA profile without a GPU.
  get_property(module_names GLOBAL PROPERTY LLMP_GGML_MODULE_NAMES)
  add_test(NAME unit.GgmlModuleDigest
           COMMAND ${CMAKE_COMMAND} "-DBASE=${PROJECT_SOURCE_DIR}/src/kernels/ggml"
                   "-DNAMES=${module_names}"
                   "-DGENERATED=${PROJECT_BINARY_DIR}/src/kernels/ggml/module_digest.cc"
                   "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/module_digest"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/ggml_module_digest_test.cmake)
  set_tests_properties(unit.GgmlModuleDigest PROPERTIES LABELS unit)

  # The remaining operations of the FP16 bridge's recorded plan. The test
  # records each launch through tests/support's launch recorder, which wraps
  # the CUDA runtime's entry points at link time, and compares it with the
  # recorded plan.
  add_executable(ggml_ops_test ggml_ops_test.cc)
  target_include_directories(ggml_ops_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(ggml_ops_test PRIVATE llmp_kernel_set llmp_ggml_kernels llmp_cuda_device_memory
                                              llmp_launch_recorder llmp_plan_record_sample
                                              llmp_sampling llmp_paging_kernels)
  llmp_gpu_gtest(ggml_ops_test)

  # The GGML operations the native EXL3 plan adds (casts, the BF16
  # embedding, the forced vector attention): exact against the host or
  # close to FP64, launching what exl3-op-plan.json records.
  add_executable(ggml_exl3_ops_test ggml_exl3_ops_test.cc)
  target_include_directories(ggml_exl3_ops_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(ggml_exl3_ops_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                   llmp_launch_recorder)
  # On a discrete GPU too (`gpu-discrete`, D-082): the over-read probe and
  # the host checks; the casts, embedding and attention hold to launches
  # recorded on a GB10.
  llmp_gpu_gtest(ggml_exl3_ops_test
                   DISCRETE GgmlExl3OpsTest.OperationsReadAndWriteOnlyTheirTensors
                            GgmlExl3OpsTest.AttentionChecksRefuseWhatTheLauncherWouldNotTake)

  # The operations DeepSeek V4 Flash and Qwen3.8 Flash add
  # (kernels/ggml/ops_ext.h), against FP64 references within upstream's
  # test-backend-ops bounds, at small cases of the models' shapes.
  add_executable(ggml_ext_ops_test ggml_ext_ops_test.cc)
  target_include_directories(ggml_ext_ops_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(ggml_ext_ops_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  # On a discrete GPU too (`gpu-discrete`, D-082): the cases that check
  # against an FP64 or host reference, or skip with their reason where the
  # operation is GB10- or Blackwell-only. Excepted: the ones that hold the
  # GB10's own schedule or recipe (column-group bits, the D2R product, the
  # funded Gemma attention specializations, the GB10 timing screen).
  llmp_gpu_gtest(ggml_ext_ops_test DISCRETE ALL
                   DISCRETE_EXCEPT GgmlExtOpsTest.WideTileProductsInColumnGroupsMatchTheReference
                                   GgmlExtOpsTest.RawQ2D2rPreservesItsOwnCapturedProductAndPlansAllScratch
                                   GgmlExtOpsTest.GemmaLocalAttentionPreservesIndependentRingMasksAndPlansScratch
                                   GgmlExtOpsTest.Gemma2SoftcapUsesFundedSpecializationsAndMatchesFp64
                                   GgmlExtOpsTest.ScheduleProductsCrossFamilyScreen)
  # GGML's vector flash attention reads its queries only after the kernel
  # that wrote them finished, under programmatic dependent launch (X3,
  # RE-069): a slow test-only PDL producer, then the attention, bit for bit
  # against the same attention once the queries are in place.
  add_executable(ggml_pdl_order_gpu_test ggml_pdl_order_gpu_test.cc ../support/pdl_slow_copy.cu)
  target_include_directories(ggml_pdl_order_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}")
  target_include_directories(ggml_pdl_order_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  get_target_property(pdl_architectures llmp_ggml_kernels CUDA_ARCHITECTURES)
  set_target_properties(ggml_pdl_order_gpu_test PROPERTIES CUDA_ARCHITECTURES "${pdl_architectures}")
  target_link_libraries(ggml_pdl_order_gpu_test PRIVATE llmp_ggml_kernels llmp_decode_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(ggml_pdl_order_gpu_test)

  # Qwen3.8's formats: llmpalooza's MXFP8 and NVFP4-row operations
  # (kernels/ggml/llmp_ops.h), GGML's NVFP4 expert products over repacked
  # ModelOpt weights, and QSA's attention shape, against FP64 references.
  add_executable(qwen38_ops_test qwen38_ops_test.cc)
  target_include_directories(qwen38_ops_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(qwen38_ops_test PRIVATE llmp_decode_kernels llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(qwen38_ops_test)

  add_executable(fitq_gpu_test fitq_gpu_test.cc)
  target_include_directories(fitq_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(fitq_gpu_test PRIVATE llmp_decode_kernels llmp_reference_kernels
                                              llmp_format llmp_engine)
  llmp_gpu_gtest(fitq_gpu_test DISCRETE FitqGpuTest.AllCodesA8GemvAndMma
                                        FitqGpuTest.A16GemvAndBf16MmaParity
                                        FitqGpuTest.PackedRowsFullAndShortRings
                                        FitqGpuTest.HeterogeneousMixedCodeMoeAndGraphCapture
                                        FitqGpuTest.VariableSlabLayoutCoalescesAndAligns
                                        FitqGpuTest.NonMultipleOf32BlockDimAndRotIn1BlockA8
                                        FitqGpuTest.MoeDistinctPerExpertSignsAndMixedA16
                                        FitqGpuTest.RotOutSubBlocksAndLauncherValidation)

  add_executable(fitq_e2e_test fitq_e2e_test.cc)
  target_include_directories(fitq_e2e_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(fitq_e2e_test PRIVATE llmp_decode_kernels llmp_reference_kernels
                                              llmp_import llmp_artifact llmp_engine
                                              llmp_format llmp_base llmp_cuda_device_memory)
  llmp_gpu_gtest(fitq_e2e_test DISCRETE FitqE2eTest.RegistryContainsOnlyExpectedFitqDeclarations
                                        FitqE2eTest.MixedCodeArtifactWriteReopenSlabAndPlannedExecution
                                        FitqE2eTest.GroupedSharedInSignsMixedA16ValidationAndGraphCapture
                                        FitqE2eTest.VectorMatrixRowInvarianceAndRowsThroughLowerBindRun)

  # A speculative verify's row-invariant products (D-092), the drafter's
  # argmax and the snapshot's range copies, against GGML's own one-column
  # launches bit for bit.
  add_executable(spec_rows_test spec_rows_test.cc)
  target_include_directories(spec_rows_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(spec_rows_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                               llmp_paging_kernels)
  llmp_gpu_gtest(spec_rows_test)

  # DeepSeek V4's fast plan (kernels/ggml/llmp_ops.h, mqa_fast.cu; D-085's
  # note): the vector products against GGML's MMVQ, every launch
  # configuration, the routing, combination, hyper-connection pre-mix and
  # compressor against FP64, and what their checks refuse.
  add_executable(dsv4_fast_test dsv4_fast_test.cc)
  target_include_directories(dsv4_fast_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(dsv4_fast_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(dsv4_fast_test)

  add_executable(qwen38_quant_head_test qwen38_quant_head_test.cc)
  target_include_directories(qwen38_quant_head_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(qwen38_quant_head_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                       llmp_test_v1_frozen)
  llmp_gpu_gtest(qwen38_quant_head_test MODELS)

  # The fast plan's ds4 prefill stage mechanisms (docs/experiments/
  # ds4-prefill-stages): each against the launches it replaces, byte for
  # byte, with its selection, refusals and registry declaration.
  add_executable(dsv4_stages_test dsv4_stages_test.cc)
  target_include_directories(dsv4_stages_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(dsv4_stages_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(dsv4_stages_test)

  # The block decoders under the product templates (kernels/decode,
  # D-108): every decoder under every template against the CPU reference
  # decode and an F64 product, row invariance, refusals and the
  # registry's declarations; on the GB10 and the discrete GPUs (D-082).
  add_executable(grouped_prepared_gpu_test grouped_prepared_gpu_test.cc)
  target_link_libraries(grouped_prepared_gpu_test PRIVATE llmp_ggml_kernels llmp_decode_kernels llmp_engine
                                                        llmp_test_artifact_writer)
  llmp_gpu_gtest(grouped_prepared_gpu_test
                DISCRETE PreparedGroupedGpu.TokenRowsUseOnlySelectedExpertsAndReplayChangedRouting
                         PreparedGroupedGpu.RoutedRowsPreserveOriginalSlotsAndRepeatedContributions)

  add_executable(grouped_binding_test grouped_binding_test.cc)
  target_link_libraries(grouped_binding_test PRIVATE llmp_decode_kernels)
  # CPU-only, but it links the decode kernels and so cuBLAS, which qemu-user
  # (and a workstation without the SDK's cuBLAS on its loader path) cannot
  # load: tests are read from its sources and run where GPU tests run.
  llmp_gpu_gtest(grouped_binding_test)

  add_executable(decode_gpu_test decode_gpu_test.cc)
  target_include_directories(decode_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(decode_gpu_test PRIVATE llmp_decode_selected llmp_reference_kernels
                                              llmp_ggml_kernels llmp_cublas)
  llmp_gpu_gtest(decode_gpu_test DISCRETE ALL
                   TIMING "DecodeGpuTest.Nvfp4SmallMCancelGuardSingleOutputRepairFast"
                          "DecodeGpuTest.Nvfp4SmallMExceptionOverflowTileLocalFast"
                          "DecodeGpuTest.Nvfp4SmallMMixedTinyPrescaledFast"
                          "DecodeGpuTest.Nvfp4SmallMTileLocalF32OverflowFast")

  # Block-quantized KV caches (kernels/ggml/kv_quant.h): the quantizing
  # stores byte for byte against the reference encoder, the quantized vector
  # attention against the reference executor, their checks and capabilities;
  # on a discrete GPU too (D-082).
  # XM4: the fused FP8 GEMM forms against GGML's GLU and the separate add.
  add_executable(fp8_glu_gpu_test fp8_glu_gpu_test.cc)
  target_include_directories(fp8_glu_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(fp8_glu_gpu_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                 llmp_decode_kernels)
  llmp_gpu_gtest(fp8_glu_gpu_test DISCRETE ALL)

  # NV4P: the declared-W4A4 NVFP4 GEMM in the decode module against
  # llmp.nvfp4.gemm.cutlass, its fused and prepared forms (sm_121a; the
  # declarations elsewhere).
  add_executable(fp4_gemm_gpu_test fp4_gemm_gpu_test.cc)
  target_include_directories(fp4_gemm_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(fp4_gemm_gpu_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                  llmp_decode_kernels)
  llmp_gpu_gtest(fp4_gemm_gpu_test DISCRETE ALL)

  # XM1: the block-FP8 sibling products' shared quantization through the
  # real planner, decode source and step program (sm_121a; skips elsewhere).
  add_executable(fp8_shared_gpu_test fp8_shared_gpu_test.cc)
  target_include_directories(fp8_shared_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(fp8_shared_gpu_test PRIVATE llmp_ggml_kernels llmp_engine llmp_runner_kernels
                                                    llmp_components llmp_spec llmp_cuda_device_memory
                                                    llmp_decode_kernels)
  llmp_cublas_runpath(fp8_shared_gpu_test)
  llmp_gpu_gtest(fp8_shared_gpu_test DISCRETE ALL)

  add_executable(fp8_moe_gpu_test fp8_moe_gpu_test.cc)
  target_include_directories(fp8_moe_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(fp8_moe_gpu_test PRIVATE llmp_decode_kernels llmp_decode_selected
                                                 llmp_cuda_device_memory)
  llmp_cublas_runpath(fp8_moe_gpu_test)
  llmp_gpu_gtest(fp8_moe_gpu_test DISCRETE ALL)

  add_executable(kv_quant_gpu_test kv_quant_gpu_test.cc)
  target_include_directories(kv_quant_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(kv_quant_gpu_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                  llmp_reference_kernels)
  llmp_gpu_gtest(kv_quant_gpu_test DISCRETE ALL)

  # The format layer's first proof (D-108): Qwen3.8's native NVFP4 and
  # MXFP8 tensors, one layer's worth of each product shape, through the
  # decoders against the CPU reference, with device memory checked; meant
  # for the discrete sm_86 target. The artifact's root comes from
  # LLMP_QWEN38_PROOF_ARTIFACT, by default the published v1 store's ModelOpt
  # import; without it it skips.
  add_executable(qwen38_decode_proof_test qwen38_decode_proof_test.cc)
  target_include_directories(qwen38_decode_proof_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(qwen38_decode_proof_test PRIVATE llmp_decode_kernels
                                                         llmp_reference_kernels llmp_artifact
                                                         llmp_test_v1_frozen)
  llmp_gpu_gtest(qwen38_decode_proof_test MODELS DISCRETE ALL
                   ENVIRONMENT "CUDA_MODULE_LOADING=EAGER")

  # Llmpalooza's fusions of Qwen3.8's hyper-connection and MoE-output nodes
  # (kernels/ggml/llmp_ops.h) against the GGML nodes they replace, bit for
  # bit, and against FP64 references.
  add_executable(qwen38_fused_test qwen38_fused_test.cc)
  target_include_directories(qwen38_fused_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(qwen38_fused_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(qwen38_fused_test)

  add_executable(kda_gpu_test kda_gpu_test.cc)
  target_include_directories(kda_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(kda_gpu_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(kda_gpu_test TIMING "KdaGpuTest.StrongDecayPrefillBenchH64D128")

  # Qwen3.8's fast path (kernels/ggml/llmp_ops.h, D-085): the MXFP8
  # tensor-core products, the fused hyper-connections, routing, Gated
  # DeltaNet and QSA kernels, against FP64 references and exact host
  # selections, and what their checks refuse.
  add_executable(qwen38_fast_test qwen38_fast_test.cc)
  target_include_directories(qwen38_fast_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(qwen38_fast_test PRIVATE llmp_kernel_set llmp_ggml_kernels llmp_cuda_device_memory
                                               llmp_device_runtime llmp_engine_core llmp_platform)
  llmp_gpu_gtest(qwen38_fast_test
                 DISCRETE
                 Qwen38FastTest.GdnOwnerCohortsMatchEachOwnersOwnKernelsBitForBit
                 Qwen38FastTest.GdnOwnersStepNormGateMatchesUnfusedBitForBit)

  # Real native construction funders, failure teardown and retained-plan transfer.
  add_executable(ggml_step_program_gpu_test ggml_step_program_gpu_test.cc)
  target_link_libraries(ggml_step_program_gpu_test PRIVATE llmp_engine llmp_ggml_kernels
                                                        llmp_platform)
  llmp_gpu_gtest(ggml_step_program_gpu_test DISCRETE ALL)

  # Qwen3.8's routed experts over the CUTLASS layout (kernels/ggml/
  # moe_layout.h): the conversion, routing, CUTLASS's grouped GEMM, the
  # prefill path against GGML's MMQ path and FP64, decode's vector products.
  add_executable(qwen38_moe_test qwen38_moe_test.cc)
  target_include_directories(qwen38_moe_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(qwen38_moe_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(qwen38_moe_test)


  add_executable(ggml_cublas_test ggml_cublas_test.cc)
  target_include_directories(ggml_cublas_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(ggml_cublas_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                 llmp_decode_selected llmp_planner
                                                 llmp_reference_kernels llmp_exl3_kernels)
  # The crossover benchmark asserts a measured speedup and nothing else.
  llmp_gpu_gtest(ggml_cublas_test TIMING "GgmlCublasTest.PrefillDequantCublasCrossoverBenchmark")

  # llmp.gemm.bf16_lt's GB10 pins build under the SDK's cuBLASLt (D5).
  add_executable(ggml_pinned_lt_gpu_test ggml_pinned_lt_gpu_test.cc)
  target_include_directories(ggml_pinned_lt_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(ggml_pinned_lt_gpu_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(ggml_pinned_lt_gpu_test)
endif()

# The artifact reader: strict JSON and hex digests, read planning on
# hand-built layouts, and Artifact::Open against filesystem edge cases.
add_executable(artifact_test artifact_test.cc)
target_link_libraries(artifact_test PRIVATE llmp_artifact)
llmp_gtest(artifact_test TEST_PREFIX unit. WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
             PROPERTIES LABELS unit ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The v1 artifact format (D-113) through the reader: valid artifacts the
# test-only writer makes (tests/support/artifact_writer.h), each rule refused
# with its reason, seeded document mutations, v1 compositions.
add_executable(artifact_v1_test artifact_v1_test.cc)
target_link_libraries(artifact_v1_test PRIVATE llmp_artifact llmp_test_artifact_writer)
llmp_gtest(artifact_v1_test TEST_PREFIX unit. WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
             PROPERTIES LABELS unit ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The kept GGUF metadata reader (artifact/gguf_metadata.h): values and each
# refusal on headers built in the test.
add_executable(gguf_metadata_test gguf_metadata_test.cc)
target_link_libraries(gguf_metadata_test PRIVATE llmp_artifact)
llmp_gtest(gguf_metadata_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The composition reader (D-089): each rule of the prototype's
# verify_composition on compositions built here, and the installed
# Qwen-Image-2.1 composition where the M3 store holds it (a Spark).
add_executable(composition_test composition_test.cc)
target_link_libraries(composition_test PRIVATE llmp_artifact)
llmp_gtest(composition_test TEST_PREFIX unit.
             PROPERTIES LABELS unit
                        ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The audio host preprocessing that earlier rounds wrote (support/audio_pipeline.h):
# test support until it is rebuilt against the reference processor.
add_executable(audio_pipeline_test audio_pipeline_test.cc)
target_link_libraries(audio_pipeline_test PRIVATE llmp_test_audio)
llmp_gtest(audio_pipeline_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(whisper_test whisper_test.cc)
target_link_libraries(whisper_test PRIVATE llmp_chat llmp_components llmp_engine_core llmp_import
                                           llmp_reference_kernels llmp_runtime_llm llmp_sampling
                                           llmp_spec)
llmp_gtest(whisper_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(image_pipeline_test image_pipeline_test.cc)
target_link_libraries(image_pipeline_test PRIVATE llmp_model)
llmp_gtest(image_pipeline_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Clef's JointSchemaHead oracle (support/clef_head_oracle.h, the IR graph on the
# reference executor) and record encoding; the real-checkpoint case compares
# with upstream PyTorch's values in the golden
# docs/experiments/m35-clef-decision-head-and-execution/golden/clef_head_golden.json
# (tools/reference/clef_head_golden.py), loaded through support/golden.h.
add_executable(clef_pipeline_test clef_pipeline_test.cc ../support/clef_reference.cc
                                  ../support/clef_head_oracle.cc)
target_include_directories(clef_pipeline_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(clef_pipeline_test PRIVATE llmp_reference_kernels llmp_ir llmp_format llmp_base
                                                 llmp_json llmp_test_golden llmp_test_safetensors)
llmp_gtest(clef_pipeline_test TEST_PREFIX unit. TEST_FILTER "-*RealCheckpoint*"
             PROPERTIES LABELS unit)
llmp_gtest(clef_pipeline_test TEST_PREFIX unit.
           TEST_FILTER "*RealCheckpoint*" PROPERTIES LABELS "unit\;models"
           ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# The decision head's components composed by the Clef mapping against
# upstream PyTorch's JointSchemaHead on the real heads (the 0g golden), with
# the lexical table borrowed; reads the archived checkpoints (models).
add_executable(decision_head_test decision_head_test.cc)
target_include_directories(decision_head_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(decision_head_test PRIVATE llmp_import llmp_components llmp_spec
                                                 llmp_reference_kernels llmp_ir llmp_format
                                                 llmp_base llmp_json llmp_test_golden)
llmp_gtest(decision_head_test TEST_PREFIX unit. TEST_FILTER "-*RealCheckpoint*"
           PROPERTIES LABELS unit)
llmp_gtest(decision_head_test TEST_PREFIX unit.
           TEST_FILTER "*RealCheckpoint*" PROPERTIES LABELS "unit\;models")

add_executable(decision_lm_head_test decision_lm_head_test.cc)
target_link_libraries(decision_lm_head_test PRIVATE llmp_spec llmp_components
                                                    llmp_reference_kernels llmp_ir llmp_format
                                                    llmp_tokenizer llmp_base llmp_json)
llmp_gtest(decision_lm_head_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The golden loader (support/golden.h): provenance, output digests and the
# archive's revision manifests, on a synthetic experiment tree and archive.
add_executable(golden_test golden_test.cc)
target_link_libraries(golden_test PRIVATE llmp_test_golden llmp_base)
llmp_gtest(golden_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(drafter_pipeline_test drafter_pipeline_test.cc "${PROJECT_SOURCE_DIR}/tests/support/drafter_pipeline.cc")
target_include_directories(drafter_pipeline_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(drafter_pipeline_test PRIVATE llmp_import llmp_components llmp_spec llmp_model llmp_reference_kernels llmp_ir llmp_format llmp_base llmp_json llmp_artifact llmp_test_safetensors)
llmp_gtest(drafter_pipeline_test TEST_PREFIX unit. TEST_FILTER "-*Archived*:*Live*"
             PROPERTIES LABELS unit)
llmp_gtest(drafter_pipeline_test TEST_PREFIX unit.
           TEST_FILTER "*Archived*:*Live*" PROPERTIES LABELS "unit\;models")

# The Qwen-Image-2.1 adapter (model/image_pipeline.h) over its frozen family
# (tests/support/image_family.h): schedule, tensor lists and binding, the
# VAE's plan, rotary tables, sinusoid and pixels; the published v1
# components bound where the v1 store holds them (a Spark).
add_executable(qwen_image_test qwen_image_test.cc)
target_link_libraries(qwen_image_test PRIVATE llmp_model llmp_spec llmp_artifact
                                              llmp_test_artifact_writer llmp_test_v1_frozen)
llmp_gtest(qwen_image_test TEST_PREFIX unit. TEST_FILTER "-QwenImage.InstalledComponentsBind"
           PROPERTIES LABELS unit)
llmp_gtest(qwen_image_test TEST_PREFIX unit.
           TEST_FILTER "QwenImage.InstalledComponentsBind" PROPERTIES LABELS "unit\;models")

# Image pipeline mappings and family specs (spec/image_family.h): the
# mapping's own rules, synthesis from source values, the profile a stored
# spec reads back as, and the frozen family's agreement with its approval.
add_executable(image_family_test image_family_test.cc)
target_link_libraries(image_family_test PRIVATE llmp_import llmp_runtime llmp_spec llmp_model
                                                llmp_test_artifact_writer llmp_test_v1_frozen)
llmp_gtest(image_family_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Mapping-owned finite image stage recipes expand into the ordinary stored
# graph, including request-local host ports through loop-carried aliases.
add_executable(stage_recipe_test stage_recipe_test.cc)
target_link_libraries(stage_recipe_test PRIVATE llmp_import)
llmp_gtest(stage_recipe_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(ming_transformer_test ming_transformer_test.cc)
target_link_libraries(ming_transformer_test PRIVATE llmp_import)
llmp_gtest(ming_transformer_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(minimax_h3_test minimax_h3_test.cc)
target_link_libraries(minimax_h3_test PRIVATE llmp_base llmp_chat llmp_model llmp_spec llmp_runtime)
llmp_gtest(minimax_h3_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(ming_vae_test ming_vae_test.cc)
target_link_libraries(ming_vae_test PRIVATE llmp_import)
llmp_gtest(ming_vae_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(engram_token_map_test engram_token_map_test.cc)
target_link_libraries(engram_token_map_test PRIVATE llmp_import llmp_components llmp_base)
llmp_gtest(engram_token_map_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(dsv41_components_test dsv41_components_test.cc)
target_link_libraries(dsv41_components_test PRIVATE llmp_import llmp_planner llmp_components
                                                    llmp_spec llmp_base)
llmp_gtest(dsv41_components_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(external_engram_test external_engram_test.cc)
target_link_libraries(external_engram_test PRIVATE llmp_import llmp_artifact llmp_engine_core
                                                   llmp_fake_providers llmp_base)
llmp_gtest(external_engram_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The locked ExLlamaV3 subset: the device context's sizes and the
# launchers' host checks in every profile; the kernels' tables and lookups
# link in every CUDA profile, and on a GB10 (label `gpu`) every kernel loads,
# the recorded ones use the P0 launch record's registers, and llmpalooza's
# launchers run each path of the native linear. On a discrete GPU the build
# targets (`gpu-discrete`, D-082) every GEMM kernel loads from its own SASS
# and the launchers and the native plan run; what compares with GB10 records
# (registers, cuBLASLt pins, recorded launches, upstream's GB10 choices)
# stays GB10-only.
add_executable(exl3_context_test exl3_context_test.cc)
target_link_libraries(exl3_context_test PRIVATE llmp_exl3)
llmp_gtest(exl3_context_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(exl3_validate_test exl3_validate_test.cc)
target_link_libraries(exl3_validate_test PRIVATE llmp_exl3)
llmp_gtest(exl3_validate_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(exl3_mixed_mul1_test exl3_mixed_mul1_test.cc)
target_link_libraries(exl3_mixed_mul1_test PRIVATE llmp_exl3 llmp_import llmp_components
                                                   llmp_reference_kernels llmp_artifact
                                                   llmp_runtime llmp_format llmp_base)
llmp_gtest(exl3_mixed_mul1_test TEST_PREFIX unit. PROPERTIES LABELS unit)

if(LLMP_CUDA)
  # The tables and instances alone (llmp_exl3_cuda), not the launchers:
  # this test runs in every CUDA profile, where CTest runs it to list its
  # tests, and so must load without cuBLAS (which the launchers link and
  # the workstation and qemu-user runs cannot find).
  add_executable(exl3_tables_test exl3_tables_test.cc)
  target_include_directories(exl3_tables_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(exl3_tables_test PRIVATE llmp_exl3 llmp_exl3_cuda)
  llmp_gtest(exl3_tables_test TEST_PREFIX unit. PROPERTIES LABELS unit)

  add_executable(decode_selected_grouped_test decode_selected_grouped_test.cc)
  target_link_libraries(decode_selected_grouped_test PRIVATE llmp_decode_selected llmp_planner
                                                           llmp_ggml_kernels)
  llmp_cublas_runpath(decode_selected_grouped_test)
  llmp_gtest(decode_selected_grouped_test TEST_PREFIX unit. PROPERTIES LABELS unit)

  add_executable(decode_selected_products_test decode_selected_products_test.cc)
  target_link_libraries(decode_selected_products_test PRIVATE llmp_ggml_kernels llmp_decode_selected
                                                             llmp_fake_providers llmp_planner)
  llmp_cublas_runpath(decode_selected_products_test)
  # The *GpuTest cases launch on the real device (QueryDeviceFacts), which the
  # no-GPU test presets hide behind the CUDA stub (RE-079).
  llmp_gtest(decode_selected_products_test TEST_PREFIX unit. TEST_FILTER "-*GpuTest.*"
             PROPERTIES LABELS unit)
  llmp_gtest(decode_selected_products_test TEST_PREFIX gpu.
             TEST_FILTER "*GpuTest.*" PROPERTIES LABELS "gpu\;gpu-discrete"
             RESOURCE_LOCK llmp_gpu)
  add_executable(routed_component_gpu_test routed_component_gpu_test.cc)
  target_link_libraries(routed_component_gpu_test PRIVATE llmp_ggml_kernels llmp_decode_selected llmp_engine
                                                         llmp_runner_kernels
                                                         llmp_test_artifact_writer)
  llmp_gpu_gtest(routed_component_gpu_test
                DISCRETE RoutedComponentGpu.RealSharedStepDiscoversOnlySelectedExpertsAndReplaysChangedRoutes
                         RoutedComponentGpu.MissingOwnerAndMisboundOrdinaryReaderRefuseBeforeAdmission
                         RoutedComponentGpu.OwnedBackendSealsAdapterIdentityAndRejectsLaterSubstitution)

  add_executable(decode_selected_rows_test decode_selected_rows_test.cc)
  target_link_libraries(decode_selected_rows_test PRIVATE llmp_ggml_kernels llmp_decode_selected llmp_engine
                                                         llmp_runtime llmp_test_artifact_writer)
  llmp_gpu_gtest(decode_selected_rows_test
                ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}"
                DISCRETE DecodeSelectedRows.CompletePartsKeepOriginalLogicalShapeAndBoundedPhysicalSlots
                         DecodeSelectedRows.MissingDuplicateGeometryAndUncheckedIdsRefuse
                         DecodeSelectedRows.LoweringRequiresTheDirectSideInputAndPagedComponent
                         DecodeSelectedRows.MisalignedOverlappingAndChangedPhysicalBindingsRefuse
                         DecodeSelectedRowsGpu.PagedPartsRemapAndReplayChangedIdsWithoutGrowingWeights
                         DecodeSelectedRowsGpu.IncompleteOrInconsistentTablePartsRefuseBeforePlanningOrReads)

  add_executable(exl3_selected_test exl3_selected_test.cc)
  target_link_libraries(exl3_selected_test PRIVATE llmp_ggml_kernels llmp_exl3_selected llmp_model llmp_spec llmp_engine
                                                 llmp_cuda_device_memory)
  # CUDA-linked descriptor controls: discover names from source without loading cuBLAS.
  llmp_gpu_gtest(exl3_selected_test
                   DISCRETE Exl3SelectedTest.AllCompletePinnedReconstructionsRetainFourPartsAndBoundScratch
                            Exl3SelectedTest.RefusesMissingDuplicateShortPartsAndWrongNumericalPath
                            Exl3SelectedTest.SharedGraphKeepsEveryWeightPartAndExactSelectedOperation
                            Exl3SelectedTest.ProfileIdentityAndGemvFactsAreExplicit
                            Exl3SelectedTest.UncapturedComponentSelectionIsExplicitAndKeyed
                            Exl3SelectedTest.AllProfilesCoverPackedPairsGemvAndReconstructionBoundaries
                            Exl3SelectedTest.RowTileCompanionsAreNotRowInvariantAndCoverOnlyPastSixteenRows
                            Exl3SelectedTest.TheGenericSourceTakesTheDevicesMeasuredCrossover
                            Exl3SelectedTest.PinnedUnfusedReconstructionRanksOnlyWhereTheCrossoverKeepsIt
                            Exl3SelectedTest.CapturedDecodeCallsReplayEqualToEagerAndLeaveTheLockAreaZero
                            Exl3SelectedTest.CapturedPersistentTablesSurviveBoundDestructionAndDifferentRebind)

  add_executable(exl3_kernels_test exl3_kernels_test.cc)
  target_link_libraries(exl3_kernels_test PRIVATE llmp_exl3_kernels)
  llmp_gpu_gtest(exl3_kernels_test DISCRETE Exl3KernelsGpuTest.EveryKernelLoadsFromTheDevicesSass)

  # The launchers, the linear's paths and the registry on a GB10: operands
  # in cudaMalloc memory and device VMM alike, every operand flush against
  # unmapped VMM granules (the over-read probe), and every refusal.
  add_executable(exl3_linear_test exl3_linear_test.cc)
  target_link_libraries(exl3_linear_test PRIVATE llmp_exl3_kernels llmp_cuda_device_memory
                                              llmp_cuda_device_runtime)

  add_executable(exl3_mxfp8_gpu_test exl3_mxfp8_gpu_test.cc)
  target_link_libraries(exl3_mxfp8_gpu_test PRIVATE llmp_exl3_kernels llmp_cuda_device_memory
                                                    llmp_cuda_device_runtime)
  llmp_gpu_gtest(exl3_mxfp8_gpu_test
                 DISCRETE Exl3Mxfp8GpuTest.RefusesUnsupportedCapabilities)

  add_executable(exl3_mixed_mul1_gpu_test exl3_mixed_mul1_gpu_test.cc)
  target_link_libraries(exl3_mixed_mul1_gpu_test PRIVATE llmp_exl3_selected llmp_exl3_kernels
                                                         llmp_reference_kernels
                                                         llmp_cuda_device_memory
                                                         llmp_cuda_device_runtime llmp_format
                                                         llmp_artifact)
  llmp_gpu_gtest(exl3_mixed_mul1_gpu_test
                 DISCRETE Exl3MixedMul1GpuTest.GemvMul1OneBitMatchesReference
                          Exl3MixedMul1GpuTest.MoeCoopMixedK2MatchesReferenceAndGraphCaptures
                          Exl3MixedMul1GpuTest.PromptMoeMixedK2MatchesReferenceAndGraphCaptures
                          Exl3MixedMul1GpuTest.RealMiaRoutedExpertK2TwoGemvMatchesReference
                          Exl3MixedMul1GpuTest.SelectedSourceMixedK2AndBatchedOutA)
  # On a discrete GPU too (`gpu-discrete`, D-082): the reconstruction GEMM runs
  # the GB10's pinned cuBLASLt algorithms there and cuBLASLt's own choice
  # elsewhere (RE-077).
  llmp_gpu_gtest(exl3_linear_test
                   DISCRETE Exl3LinearTest.TheRegistryBindsEachPathToItsOwnCalls
                            Exl3LinearTest.AReconstructionGemmRunsOnlyItsOwnPin
                            Exl3LinearTest.EveryPathIsExactAcrossMemoryKindsAndThePathsAgree
                            Exl3LinearTest.NoKernelReadsOrWritesOutsideItsOperands
                            Exl3LinearTest.RefusesGridsThatAreNotCoresident
                            Exl3LinearTest.NoTwoLiveContextsShareLockSlots
                            Exl3LinearTest.AFaultReturnsAsAFaultAndStopsTheContext
                            Exl3LinearTest.NoPackedKernelReadsOutsideItsOperandsAtTheFixturesShapes
                            Exl3LinearTest.TwoContextsAtTheCoresidentLimitBothComplete
                            Exl3ImplementationsTest.IdentitiesRecordTheLibraryAssertions)

  # The EXL3 trellis through the format layer (D-108): the module's
  # capabilities and Candidates(), ExLlamaV3's reconstruction kernels
  # against the CPU reference, and, where the published v1 fixtures are
  # installed (spark, spark-b), every fixture linear's weights and layer 0's products
  # through each candidate. On a discrete GPU too, all but the fixtures'
  # test, which runs the GB10's pinned reconstruction GEMMs.
  add_executable(exl3_trellis_test exl3_trellis_test.cc)
  target_link_libraries(exl3_trellis_test PRIVATE llmp_exl3_kernels llmp_reference_kernels
                                                  llmp_artifact llmp_cuda_device_memory
                                                  llmp_test_v1_frozen)
  llmp_gpu_gtest(exl3_trellis_test MODELS
                   DISCRETE Exl3TrellisSelectionTest.CandidatesFollowRowsRatesShapesAndDevices
                            Exl3TrellisTest.ReconstructionIsTheReferenceDecode
                            Exl3TrellisTest.LowBitPackedProductsMatchIndependentCpuDecode
                            Exl3TrellisTest.ThreeInstProductsAndCodebookControlsMatchCpuDecode
                            Exl3TrellisTest.McgHighRatesMultiGemmRowTilesMatchIndependentCpuDecode)

  # The module's implementation identities follow every one of its source
  # files (src/kernels/exl3/module_digest.cmake), checked as the GGML
  # module's are.
  get_property(exl3_module_names GLOBAL PROPERTY LLMP_EXL3_MODULE_NAMES)
  add_test(NAME unit.Exl3ModuleDigest
           COMMAND ${CMAKE_COMMAND} "-DBASE=${PROJECT_SOURCE_DIR}/src/kernels/exl3"
                   "-DNAMES=${exl3_module_names}"
                   "-DGENERATED=${PROJECT_BINARY_DIR}/src/kernels/exl3/module_digest.cc"
                   "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/exl3_module_digest"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/ggml_module_digest_test.cmake)
  set_tests_properties(unit.Exl3ModuleDigest PROPERTIES LABELS unit)
endif()

add_executable(gemma_moe_fusion_test gemma_moe_fusion_test.cc)
target_link_libraries(gemma_moe_fusion_test PRIVATE llmp_ggml_tensors llmp_artifact llmp_json)
llmp_gtest(gemma_moe_fusion_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")



# Paid stored-v1 bindings; CUDA builds also bind real implementation descriptors
# on the host, without provider setup, capture, model payload or GPU dispatch.
add_executable(component_bindings_test component_bindings_test.cc)
target_link_libraries(component_bindings_test PRIVATE llmp_runtime_llm llmp_components
                                                     llmp_test_artifact_writer)
if(LLMP_CUDA)
  target_compile_definitions(component_bindings_test PRIVATE LLMP_BINDING_CUDA=1)
  target_link_libraries(component_bindings_test PRIVATE llmp_ggml_kernels)
  llmp_cublas_runpath(component_bindings_test)
endif()
llmp_gtest(component_bindings_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The approved checkpoints as data (runtime/approvals.h): the table's rules;
# and against the published v1 store (LLMP_TEST_V1_STORE, by default the
# models directory's `artifacts`) every artifact and pairing admitted by
# its pinned spec digest, each pin the compiled profile's synthesis, and every
# family's default settings within its approval.
add_executable(approvals_test approvals_test.cc)
target_link_libraries(approvals_test PRIVATE llmp_runtime llmp_spec)
llmp_gtest(approvals_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(approvals_models_test approvals_models_test.cc)
target_link_libraries(approvals_models_test PRIVATE llmp_runtime llmp_json llmp_spec llmp_model
                                                     llmp_test_v1_frozen)
llmp_gtest(approvals_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models")

# Closed native-v1 admission over actual descriptor formats and stored specs.
add_executable(component_admission_test component_admission_test.cc)
target_link_libraries(component_admission_test PRIVATE llmp_runtime llmp_components llmp_json
                                                       llmp_import llmp_test_artifact_writer)
llmp_gtest(component_admission_test TEST_PREFIX unit. WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
             PROPERTIES LABELS unit ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# M5-10 model lifecycle: compact installed-model index cache, shallow startup
# scan, deferred background registration (503 + Retry-After), and on-demand
# detail/plan construction and idle drop inside F reservations.
add_executable(model_lifecycle_test model_lifecycle_test.cc)
target_link_libraries(model_lifecycle_test PRIVATE llmp_runtime llmp_catalog llmp_artifact
                                                   llmp_format llmp_test_artifact_writer)
llmp_gtest(model_lifecycle_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The model spec's canonical JSON, refusals and bound digest; the
# architecture mappings as data and applied to the Gemma tensor tables with
# their profiles' values (tests/support/families/gemma.h).
add_executable(spec_test spec_test.cc)
target_link_libraries(spec_test PRIVATE llmp_import llmp_spec llmp_components llmp_artifact llmp_json)
llmp_gtest(spec_test TEST_PREFIX unit.
             TEST_FILTER "-MappingTest.RealStagedFrontierGgufCheckpointsInspectHeaders:SpecTest.Mimo2RealCheckpointArchiveWhenPresent"
             PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")
llmp_gtest(spec_test TEST_PREFIX unit.
           TEST_FILTER "MappingTest.RealStagedFrontierGgufCheckpointsInspectHeaders:SpecTest.Mimo2RealCheckpointArchiveWhenPresent"
           PROPERTIES LABELS "unit\;models"
           ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# Qualification of M3.5 legacy fixtures and PrismML 1-bit / 2-bit Bonsai models.
add_executable(legacy_bonsai_qualification_test legacy_bonsai_qualification_test.cc)
target_link_libraries(legacy_bonsai_qualification_test PRIVATE llmp_import llmp_spec llmp_components llmp_artifact llmp_reference_kernels llmp_json)
llmp_gtest(legacy_bonsai_qualification_test TEST_PREFIX unit. TEST_FILTER "-*ModelsTest.*"
             PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")
llmp_gtest(legacy_bonsai_qualification_test TEST_PREFIX unit.
           TEST_FILTER "*ModelsTest.*" PROPERTIES LABELS "unit\;models"
           ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# The spec a v1 artifact or composition stores (spec/stored.h, D-113), on
# artifacts the test-only writer makes, and v0's goldens refused (D-118).
add_executable(spec_stored_test spec_stored_test.cc)
target_link_libraries(spec_stored_test PRIVATE llmp_spec llmp_artifact llmp_test_artifact_writer)
llmp_gtest(spec_stored_test TEST_PREFIX unit. WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
             PROPERTIES LABELS unit ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The specs the published Gemma 2, 3 and 4 v1 artifacts store, against their
# tensor tables'.
add_executable(spec_models_test spec_models_test.cc)
target_link_libraries(spec_models_test PRIVATE llmp_runtime llmp_spec llmp_model llmp_artifact
                                               llmp_json llmp_test_v1_frozen)
llmp_gtest(spec_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\;models"
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# The component catalog (components/): parameters, ValidateSpec on the
# Gemma specs and its refusals, each fragment run by the reference executor
# against its scalar reference, BuildStep, the stage layout against
# Gemma's closed-form layouts and the step's inputs against its host masks.
add_executable(components_test components_test.cc)
target_link_libraries(components_test PRIVATE llmp_components llmp_reference_kernels llmp_spec
                                              llmp_model llmp_artifact llmp_json)
llmp_gtest(components_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# Slice I3's injected rows: the step's inputs and span masks on the Gemma 3
# spec, their host staging, the span mask against the reference executor
# and llama.cpp's rule, and M-RoPE positions and rotations against
# transformers (golden docs/experiments/m35-i3-mrope/golden).
add_executable(injected_rows_test injected_rows_test.cc)
target_include_directories(injected_rows_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(injected_rows_test PRIVATE llmp_engine_core llmp_components
                                                 llmp_reference_kernels llmp_spec llmp_model
                                                 llmp_artifact llmp_json llmp_test_golden)
llmp_gtest(injected_rows_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")
if(LLMP_CUDA)
  add_executable(components_catalog_gpu_test components_catalog_gpu_test.cc)
  target_include_directories(components_catalog_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(components_catalog_gpu_test PRIVATE llmp_components llmp_planner
                                                            llmp_reference_kernels llmp_ggml_kernels
                                                            llmp_decode_selected llmp_cuda_device_memory)
  llmp_gpu_gtest(components_catalog_gpu_test)

  # The media operations (I1) planned, lowered and run on the GPU, as built
  # and decomposed, against the same upstream golden as ir_media_ops_test.
  add_executable(media_ops_gpu_test media_ops_gpu_test.cc)
  target_include_directories(media_ops_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(media_ops_gpu_test PRIVATE llmp_components llmp_planner
                                                   llmp_reference_kernels llmp_ggml_kernels
                                                   llmp_cuda_device_memory llmp_json
                                                   llmp_test_golden)
  target_include_directories(media_ops_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  llmp_gpu_gtest(media_ops_gpu_test)

  # Inkling 2's relative-position bias (llmp.relative_bias) and log scaling
  # (ggml_log) planned, lowered and run on the GPU against the reference
  # executor (INK-3).
  add_executable(relative_bias_gpu_test relative_bias_gpu_test.cc)
  target_include_directories(relative_bias_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(relative_bias_gpu_test PRIVATE llmp_components llmp_planner
                                                       llmp_reference_kernels llmp_ggml_kernels
                                                       llmp_cuda_device_memory)
  llmp_gpu_gtest(relative_bias_gpu_test)

  # Normalized Sylvester Walsh-Hadamard transform (Op::kFwht / llmp.fwht, F9c).
  add_executable(fwht_gpu_test fwht_gpu_test.cc)
  target_include_directories(fwht_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(fwht_gpu_test PRIVATE llmp_components llmp_planner llmp_reference_kernels
                                              llmp_ggml_kernels llmp_cuda_device_memory)
  llmp_gpu_gtest(fwht_gpu_test)

  # Fused biased attention (llmp.attn.biased, INK-6): FA2 MMA prefill,
  # split-KV 128-dim decode, and generic warp fallback against the reference
  # executor's explicit-scores decomposition.
  add_executable(biased_attn_gpu_test biased_attn_gpu_test.cc)
  target_include_directories(biased_attn_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(biased_attn_gpu_test PRIVATE llmp_components llmp_planner
                                                     llmp_reference_kernels llmp_ggml_kernels
                                                     llmp_cuda_device_memory)
  llmp_gpu_gtest(biased_attn_gpu_test)

  add_executable(decision_mask_gpu_test decision_mask_gpu_test.cc)
  target_include_directories(decision_mask_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(decision_mask_gpu_test PRIVATE llmp_components llmp_planner
                                                       llmp_reference_kernels llmp_ggml_kernels
                                                       llmp_cuda_device_memory)
  llmp_gpu_gtest(decision_mask_gpu_test)

  # Inkling 2's components on real weights against the INK-3 goldens (the
  # PR #51050 module classes' FP32 truth and BF16 spread).
  add_executable(inkling_golden_gpu_test inkling_golden_gpu_test.cc)
  target_include_directories(inkling_golden_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(inkling_golden_gpu_test PRIVATE llmp_components llmp_planner
                                                        llmp_reference_kernels llmp_ggml_kernels
                                                        llmp_decode_selected llmp_cuda_device_memory)
  llmp_gpu_gtest(inkling_golden_gpu_test MODELS)

  # The same rotation on the GPU (planned, lowered, run) against the same
  # golden.
  add_executable(gpt_oss_gpu_test gpt_oss_gpu_test.cc)
  target_include_directories(gpt_oss_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(gpt_oss_gpu_test PRIVATE llmp_components llmp_planner
                                                      llmp_reference_kernels llmp_ggml_kernels
                                                      llmp_cuda_device_memory llmp_json
                                                      llmp_test_golden)
  target_include_directories(gpt_oss_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  llmp_gpu_gtest(gpt_oss_gpu_test MODELS)

  # GLM-4.7-Flash's absorbed MLA attention (head 576, V a view of K) on the
  # device, planned and decomposed, against the reference executor (F5).
  add_executable(glm_mla_gpu_test glm_mla_gpu_test.cc)
  target_include_directories(glm_mla_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(glm_mla_gpu_test PRIVATE llmp_components llmp_planner
                                                 llmp_reference_kernels llmp_ggml_kernels
                                                 llmp_cuda_device_memory llmp_json)
  llmp_gpu_gtest(glm_mla_gpu_test MODELS)

  # GGML's soft_max on the device: a masked row wider than shared memory
  # (Gemma 4 E4B's decomposed long-context attention), against a
  # double-precision reference (F16e).
  add_executable(soft_max_gpu_test soft_max_gpu_test.cc)
  target_include_directories(soft_max_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(soft_max_gpu_test PRIVATE llmp_components llmp_planner
                                                  llmp_reference_kernels llmp_ggml_kernels
                                                  llmp_cuda_device_memory llmp_json)
  llmp_gpu_gtest(soft_max_gpu_test)
endif()

# Typed spatial component fragments use the common planner and CPU reference;
# no token phase or separate execution backend is introduced.
add_executable(components_spatial_test components_spatial_test.cc)
target_link_libraries(components_spatial_test PRIVATE llmp_import llmp_engine_core llmp_components
                     llmp_reference_kernels llmp_fake_device_backend llmp_test_expected)
llmp_gtest(components_spatial_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(vision_blocks_test vision_blocks_test.cc)
target_link_libraries(vision_blocks_test PRIVATE llmp_components llmp_reference_kernels
                     llmp_test_expected)
llmp_gtest(vision_blocks_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(audio_blocks_test audio_blocks_test.cc)
target_link_libraries(audio_blocks_test PRIVATE llmp_components llmp_reference_kernels
                     llmp_test_expected)
llmp_gtest(audio_blocks_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(codec_blocks_test codec_blocks_test.cc)
target_link_libraries(codec_blocks_test PRIVATE llmp_components llmp_reference_kernels
                     llmp_test_expected)
llmp_gtest(codec_blocks_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(summed_embedding_test summed_embedding_test.cc)
target_link_libraries(summed_embedding_test PRIVATE llmp_components llmp_reference_kernels
                     llmp_test_expected)
llmp_gtest(summed_embedding_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(affine_scalar_test affine_scalar_test.cc)
target_link_libraries(affine_scalar_test PRIVATE llmp_engine_core llmp_components
                     llmp_reference_kernels llmp_fake_device_backend llmp_test_expected)
llmp_gtest(affine_scalar_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(image_stage_test image_stage_test.cc)
target_link_libraries(image_stage_test PRIVATE llmp_import llmp_runtime llmp_components
                     llmp_reference_kernels llmp_test_expected)
llmp_gtest(image_stage_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The Qwen3.8 components (hyper-connections, Gated DeltaNet, QSA, the n-gram
# embedding, the MoE's hyper-connection form, the MTP drafter's input)
# against their references, verify saves and commits, the qwen4exp and
# qwen4exp-mtp mappings over every import's tensors and the steps they
# make; and the steps against today's unfused graph builder, node for node.
add_executable(components_qwen2_test components_qwen2_test.cc)
target_link_libraries(components_qwen2_test PRIVATE llmp_components llmp_spec llmp_model
                                                 llmp_planner llmp_ggml_tensors)
llmp_gtest(components_qwen2_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(components_qwen2_models_test components_qwen2_models_test.cc)
target_link_libraries(components_qwen2_models_test PRIVATE llmp_components llmp_spec llmp_model
                                                        llmp_artifact llmp_test_v1_frozen)
llmp_gtest(components_qwen2_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\;models")

add_executable(components_qwen38_test components_qwen38_test.cc)
target_link_libraries(components_qwen38_test PRIVATE llmp_components llmp_reference_kernels
                                                     llmp_spec llmp_model llmp_artifact llmp_json
                                                     llmp_import)
llmp_gtest(components_qwen38_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The Qwen3.8 mappings on the published v1 artifacts: each import's stored
# spec, the fixture's equal to it, the M3 runner's state layouts, the MTP
# drafter composed to its approval, every step kind built.
add_executable(components_qwen38_models_test components_qwen38_models_test.cc)
target_link_libraries(components_qwen38_models_test PRIVATE llmp_components llmp_spec llmp_model
                                                            llmp_artifact llmp_json llmp_runtime
                                                            llmp_import llmp_test_v1_frozen
                                                            llmp_draft_vocab_contract)
llmp_gtest(components_qwen38_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\;models")

# The DeepSeek V4 components (the Sinkhorn hyper-connections, MQA with its
# compressors and lightning indexer, the DeepSeek routers and clamped
# SwiGLU, the token-hash side input, the DSpark drafter's injected input and
# Markov head) against their references, the deepseek4 and dflash mappings
# over the fixture's tensors and the profiles' values
# (tests/support/families/dsv4.h), the steps they make and the injection run.
add_executable(components_dsv4_test components_dsv4_test.cc)
target_link_libraries(components_dsv4_test PRIVATE llmp_components llmp_reference_kernels
                                                   llmp_spec llmp_model llmp_artifact llmp_json)
llmp_gtest(components_dsv4_test TEST_PREFIX unit. PROPERTIES LABELS unit)
# The DeepSeek V4 mappings on the published v1 artifacts: the target's
# stored spec and its DSpark drafter's composition, the fixture's equal to
# them, the M3 runners' state layouts, every step kind built.
add_executable(components_dsv4_models_test components_dsv4_models_test.cc)
target_link_libraries(components_dsv4_models_test PRIVATE llmp_components llmp_reference_kernels
                                                          llmp_spec llmp_model
                                                          llmp_artifact llmp_json llmp_runtime
                                                          llmp_execution llmp_test_v1_frozen)
llmp_gtest(components_dsv4_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\;models")

# The planner (D-107): policies, patterns, selection, placement, lanes and
# plan keys on small graphs and a fake registry.
add_executable(owner_products_test owner_products_test.cc)
target_link_libraries(owner_products_test PRIVATE llmp_planner llmp_ir)
llmp_gtest(owner_products_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(planner_test planner_test.cc planner_report_test.cc)
target_link_libraries(planner_test PRIVATE llmp_planner llmp_ir)
llmp_gtest(planner_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Layout sinking (ir/layout.h) on the image pipeline's actual graphs at
# small widths: exact against the reference executor, with fewer copies.
add_executable(ir_layout_test ir_layout_test.cc)
target_link_libraries(ir_layout_test PRIVATE llmp_import llmp_components llmp_spec llmp_model
                                             llmp_reference_kernels llmp_ir llmp_test_expected)
llmp_gtest(ir_layout_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Partitioning (D-107): a small Gemma-like spec and a test routed-expert
# block partitioned by tensor, pipeline and expert parallelism over three
# to eight simulated devices against the unpartitioned graph; Assign's
# choices for described topologies and against a brute-force enumeration.
add_executable(planner_partition_test planner_partition_test.cc)
target_link_libraries(planner_partition_test PRIVATE llmp_planner llmp_components
                                                     llmp_reference_kernels llmp_spec llmp_artifact
                                                     llmp_json)
llmp_gtest(planner_partition_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# The planner on the Gemma 2 and Gemma 3 steps under each family's
# production recipe: its fusions, shared preparations and a sound placement
# at every setup shape.
add_executable(planner_gemma_test planner_gemma_test.cc)
target_link_libraries(planner_gemma_test PRIVATE llmp_planner llmp_components llmp_ggml_tensors
                                                 llmp_spec llmp_model llmp_artifact llmp_json)
llmp_gtest(planner_gemma_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# Bound ordinary dense owner recipes, without enabling a runtime path.
add_executable(ggml_owner_products_test ggml_owner_products_test.cc)
target_link_libraries(ggml_owner_products_test PRIVATE llmp_ggml_tensors llmp_planner
                                                     llmp_components llmp_spec llmp_model)
llmp_gtest(ggml_owner_products_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The GGML lowering (kernels/ggml/lower.h) of the Gemma 2 and Gemma 3 steps
# at every setup shape (every profile builds the lowering).
add_executable(ggml_spatial_test ggml_spatial_test.cc)
target_link_libraries(ggml_spatial_test PRIVATE llmp_import llmp_ggml_tensors llmp_engine_core llmp_components
                                               llmp_spec llmp_model)
llmp_gtest(ggml_spatial_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(ggml_lower_test ggml_lower_test.cc)
target_link_libraries(ggml_lower_test PRIVATE llmp_ggml_tensors llmp_planner llmp_components
                                              llmp_spec llmp_model llmp_artifact llmp_json)
llmp_gtest(ggml_lower_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# The GGML lowering of Gemma 4's steps (26B-A4B, 31B and their assistants)
# under each serving recipe the gemma4 mapping's policy gives, structurally,
# at every setup shape.
add_executable(ggml_lower_gemma4_test ggml_lower_gemma4_test.cc)
target_link_libraries(ggml_lower_gemma4_test PRIVATE llmp_ggml_tensors llmp_planner
                                                     llmp_components llmp_spec llmp_model
                                                     llmp_artifact llmp_json)
llmp_gtest(ggml_lower_gemma4_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${tokenizer_data}")

# The GGML lowering of Qwen3.8's steps (each import's target, plain and with
# the MTP drafter, and the drafter's passes) against today's builder's fast
# form, launch for launch, at the runner's setup shapes.
add_executable(ggml_lower_dsv4_test ggml_lower_dsv4_test.cc)
target_link_libraries(ggml_lower_dsv4_test PRIVATE llmp_ggml_tensors llmp_planner
                                                llmp_engine_core llmp_components llmp_spec
                                                llmp_model llmp_artifact llmp_json)
llmp_gtest(ggml_lower_dsv4_test TEST_PREFIX unit. PROPERTIES LABELS unit)
if(LLMP_CUDA)
  add_executable(ggml_lower_dsv4_gpu_test ggml_lower_dsv4_gpu_test.cc)
  # Independent original score producer: test-only, same device flags/targets.
  target_sources(ggml_lower_dsv4_gpu_test PRIVATE ../support/dsv4_score_original.cu)
  target_include_directories(ggml_lower_dsv4_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}")
  get_target_property(score_architectures llmp_ggml_kernels CUDA_ARCHITECTURES)
  set_target_properties(ggml_lower_dsv4_gpu_test PROPERTIES
                        CUDA_ARCHITECTURES "${score_architectures}")
  set_source_files_properties(../support/dsv4_score_original.cu PROPERTIES
                              COMPILE_OPTIONS "-use_fast_math;-extended-lambda")
  target_include_directories(ggml_lower_dsv4_gpu_test SYSTEM PRIVATE
      "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(ggml_lower_dsv4_gpu_test PRIVATE llmp_reference_kernels llmp_kernel_set llmp_ggml_kernels llmp_planner
                                                        llmp_components llmp_cuda_device_memory llmp_engine_core
                                                        llmp_device_runtime llmp_paging_kernels llmp_platform)
  llmp_gpu_gtest(ggml_lower_dsv4_gpu_test DISCRETE ALL)
  add_executable(hc_sinkhorn_gpu_test hc_sinkhorn_gpu_test.cc)
  target_include_directories(hc_sinkhorn_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_include_directories(hc_sinkhorn_gpu_test SYSTEM PRIVATE
      "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(hc_sinkhorn_gpu_test PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                     llmp_device_runtime llmp_platform)
  llmp_gpu_gtest(hc_sinkhorn_gpu_test DISCRETE ALL)
endif()
add_executable(ggml_lower_qwen38_test ggml_lower_qwen38_test.cc)
target_link_libraries(ggml_lower_qwen38_test PRIVATE llmp_ggml_tensors llmp_planner
                                                     llmp_components llmp_spec llmp_model
                                                     llmp_artifact llmp_json llmp_engine_core)
llmp_gtest(ggml_lower_qwen38_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The components' state contracts through the shared slot lifecycle on the
# fake device backend.
add_executable(components_state_test components_state_test.cc)
target_link_libraries(components_state_test PRIVATE llmp_components llmp_engine_core
                                                    llmp_fake_device_backend llmp_platform)
llmp_gtest(components_state_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The Gemma 2 and Gemma 3 components end to end on the installed artifacts,
# by the reference executor, against the served model (the server over the
# shared engine).
# The expert slabs (engine core), in every profile.
add_executable(expert_slab_test expert_slab_test.cc)
target_link_libraries(expert_slab_test PRIVATE llmp_engine_core llmp_fake_device_backend
                                               llmp_test_artifact_writer)
llmp_gtest(expert_slab_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
if(LLMP_CUDA)
  add_executable(masked_attention_gpu_test masked_attention_gpu_test.cc)
  target_link_libraries(masked_attention_gpu_test PRIVATE llmp_ggml_kernels llmp_engine llmp_runner_kernels
                                                          llmp_components llmp_spec)
  llmp_gpu_gtest(masked_attention_gpu_test MODELS)
  add_executable(image_spatial_gpu_test image_spatial_gpu_test.cc)
  target_link_libraries(image_spatial_gpu_test PRIVATE llmp_ggml_kernels llmp_import llmp_engine llmp_runner_kernels
                                                    llmp_components llmp_spec llmp_test_v1_frozen)
  llmp_gpu_gtest(image_spatial_gpu_test MODELS)
add_executable(image_timestep_gpu_test image_timestep_gpu_test.cc)
target_link_libraries(image_timestep_gpu_test PRIVATE llmp_ggml_kernels llmp_import llmp_engine llmp_runner_kernels
                                                    llmp_components llmp_spec llmp_test_v1_frozen)
llmp_gpu_gtest(image_timestep_gpu_test MODELS)

add_executable(image_whole_vae_gpu_test image_whole_vae_gpu_test.cc)
target_link_libraries(image_whole_vae_gpu_test PRIVATE llmp_ggml_kernels llmp_import llmp_engine llmp_runner_kernels
                                                    llmp_components llmp_spec llmp_test_v1_frozen)
llmp_gpu_gtest(image_whole_vae_gpu_test MODELS)

# BoundGraph::Run's run-time fusions on synthetic flow/decoder graphs
# against the reference executor (docs/experiments/m36-runtime-fusion).
add_executable(image_fusion_gpu_test image_fusion_gpu_test.cc)
target_include_directories(image_fusion_gpu_test SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
target_link_libraries(image_fusion_gpu_test PRIVATE llmp_import llmp_engine llmp_components llmp_spec
                                                    llmp_reference_kernels llmp_ggml_kernels
                                                    llmp_cuda_device_memory)
llmp_gpu_gtest(image_fusion_gpu_test)

# The image's planned kernels (llmp.image.*: the sectioned norm and
# rotation, the attention mask pack, the rotation table, the attention)
# against the reference executor's decompositions of their fused kinds.
add_executable(image_ops_gpu_test image_ops_gpu_test.cc)
target_include_directories(image_ops_gpu_test SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
target_link_libraries(image_ops_gpu_test PRIVATE llmp_reference_kernels llmp_ir llmp_ggml_kernels
                                                 llmp_cuda_device_memory)
llmp_gpu_gtest(image_ops_gpu_test)
endif()
if(LLMP_CUDA)
  add_executable(components_models_gpu_test components_models_gpu_test.cc)
  target_link_libraries(components_models_gpu_test PRIVATE llmp_runtime_serving llmp_components
                                                           llmp_reference_kernels llmp_spec
                                                           llmp_artifact llmp_test_v1_frozen)
  llmp_gpu_gtest(components_models_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # The Gemma 4 components end to end on the published 26B-A4B and 31B, by
  # the reference executor, against the served model.
  add_executable(components_gemma4_models_gpu_test components_gemma4_models_gpu_test.cc)
  target_link_libraries(components_gemma4_models_gpu_test PRIVATE llmp_runtime_serving
                                                                  llmp_components
                                                                  llmp_reference_kernels llmp_spec
                                                                  llmp_artifact llmp_test_v1_frozen
                                                                  llmp_test_golden)
  llmp_gpu_gtest(components_gemma4_models_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # The one model runner over the component step source and the GGML
  # lowering on the published v1 artifacts, a scripted run finite and exact
  # from one runner to the next.
  # Real Qwen2 FP16 fixture on the shared runner against the frozen bridge.
  add_executable(component_runner_qwen2_exl3_gpu_test component_runner_qwen2_exl3_gpu_test.cc)
  target_link_libraries(component_runner_qwen2_exl3_gpu_test PRIVATE llmp_ggml_kernels llmp_corpus_score llmp_engine llmp_exl3_selected
                                                                     llmp_runner_kernels llmp_runtime
                                                                     llmp_components llmp_spec
                                                                     llmp_artifact llmp_test_v1_frozen)
  llmp_gpu_gtest(component_runner_qwen2_exl3_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")

  add_executable(fp16_benchmark_gpu_test fp16_benchmark_gpu_test.cc)
  target_link_libraries(fp16_benchmark_gpu_test PRIVATE llmp_paged_runners llmp_base
                                                        llmp_test_v1_frozen)
  llmp_gpu_gtest(fp16_benchmark_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  add_executable(component_runner_qwen2_gpu_test component_runner_qwen2_gpu_test.cc)
  target_link_libraries(component_runner_qwen2_gpu_test PRIVATE llmp_corpus_score llmp_engine llmp_ggml_kernels
                                                                llmp_runner_kernels llmp_components llmp_spec
                                                                llmp_artifact llmp_test_v1_frozen)
  llmp_gpu_gtest(component_runner_qwen2_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
                               "LLMP_TEST_DATA=${tokenizer_data}")

  add_executable(component_runner_gpu_test component_runner_gpu_test.cc)
  target_link_libraries(component_runner_gpu_test PRIVATE llmp_engine llmp_ggml_kernels llmp_runtime
                                                          llmp_components llmp_spec llmp_artifact
                                                          llmp_test_v1_frozen)
  llmp_gpu_gtest(component_runner_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # The same on the Gemma 4 26B-A4B and 31B and their assistants' draft
  # passes, under each serving recipe the mapping's policy gives, and a
  # speculative verify's waves.
  add_executable(component_runner_gemma4_gpu_test component_runner_gemma4_gpu_test.cc)
  target_link_libraries(component_runner_gemma4_gpu_test PRIVATE llmp_engine llmp_runner_kernels
                                                                 llmp_runtime llmp_components
                                                                 llmp_spec llmp_artifact
                                                                 llmp_test_v1_frozen)
  llmp_gpu_gtest(component_runner_gemma4_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # A speculative verify's rows against the decodes they stand for, on the
  # sliding-window Gemma artifacts: llama.cpp's own batch sensitivity as the
  # bound, and the multi-row path's bit-exact invariants
  # (docs/experiments/m35-vq-verify-equivalence).
  add_executable(verify_equivalence_gpu_test verify_equivalence_gpu_test.cc)
  target_link_libraries(verify_equivalence_gpu_test PRIVATE llmp_cli llmp_engine llmp_runner_kernels
                                                            llmp_runtime llmp_components
                                                            llmp_spec llmp_artifact llmp_json
                                                            llmp_test_golden llmp_test_v1_frozen)
  llmp_gpu_gtest(verify_equivalence_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Drafterless history-copy speculation on the published v1 Gemmas: a greedy
  # owner's output is independent of its sampled peer's content and
  # reproducible (docs/experiments/m35-history-copy-drafts, section 10).
  add_executable(history_rows_gemma_gpu_test history_rows_gemma_gpu_test.cc)
  target_link_libraries(history_rows_gemma_gpu_test PRIVATE llmp_runtime_serving llmp_json
                                                            llmp_test_golden llmp_test_v1_frozen)
  llmp_gpu_gtest(history_rows_gemma_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # The Qwen3.8-27B MTP drafter's teacher-forced draft logits against the
  # committed llama.cpp golden (docs/experiments/m35-qwen38-27b-mtp).
  add_executable(qwen35_mtp_golden_gpu_test qwen35_mtp_golden_gpu_test.cc)
  target_include_directories(qwen35_mtp_golden_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
  target_link_libraries(qwen35_mtp_golden_gpu_test PRIVATE llmp_runtime_serving llmp_test_golden
                                                           llmp_json llmp_test_v1_frozen)
  llmp_gpu_gtest(qwen35_mtp_golden_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # The Qwen3.8-27B DFlash2 drafter's teacher-forced draft logits and selector
  # walks against the committed llama.cpp golden
  # (docs/experiments/m35-qwen38-27b-dflash2).
  add_executable(qwen38_dflash2_golden_gpu_test qwen38_dflash2_golden_gpu_test.cc)
  target_include_directories(qwen38_dflash2_golden_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
  target_link_libraries(qwen38_dflash2_golden_gpu_test PRIVATE llmp_runtime_serving llmp_test_golden
                                                               llmp_json llmp_test_v1_frozen)
  llmp_gpu_gtest(qwen38_dflash2_golden_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  # Fixed natural-corpus scoring through the owned shared target source.
  add_executable(qwen38_joined_score_gpu_test qwen38_joined_score_gpu_test.cc)
  target_link_libraries(qwen38_joined_score_gpu_test PRIVATE llmp_ggml_kernels llmp_corpus_score
    llmp_engine_core llmp_runtime_serving llmp_components llmp_spec llmp_artifact
    llmp_test_v1_frozen)
  # Captured-corpus diagnostic: invoke only with authenticated IDs and a paid
  # supervised owner, never automatically through all-model CTest discovery.
  target_link_libraries(qwen38_joined_score_gpu_test PRIVATE
    llmp_test_main llmp_test_expected llmp_warnings)
  llmp_test_executable(qwen38_joined_score_gpu_test)
  llmp_cublas_runpath(qwen38_joined_score_gpu_test)

  # Owned joined target/MTP state and changed-input capture qualification.
  add_executable(qwen38_joined_mtp_gpu_test qwen38_joined_mtp_gpu_test.cc)
  target_link_libraries(qwen38_joined_mtp_gpu_test PRIVATE llmp_ggml_kernels llmp_corpus_score
    llmp_engine_core llmp_runtime_serving llmp_components llmp_spec llmp_artifact
    llmp_test_v1_frozen)
  llmp_gpu_gtest(qwen38_joined_mtp_gpu_test MODELS
    ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # The same on the published v1 Qwen3.8 imports (the native ModelOpt one, a
  # GGUF quantization's) in the fast form, one at a time.
  add_executable(component_runner_qwen38_gpu_test component_runner_qwen38_gpu_test.cc)
  target_link_libraries(component_runner_qwen38_gpu_test PRIVATE llmp_engine llmp_runner_kernels
                                                                 llmp_components llmp_spec
                                                                 llmp_artifact llmp_runtime
                                                                 llmp_test_v1_frozen)
  # One process per artifact, whose cases share one loaded runner.
  llmp_gpu_gtest(component_runner_qwen38_gpu_test MODELS
                   GROUPS "ComponentRunnerQwen38Gpu.modelopt=*/ComponentRunnerQwen38Gpu.*/modelopt"
                          "ComponentRunnerQwen38Gpu.gguf=*/ComponentRunnerQwen38Gpu.*/gguf"
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # I2: the engine's hidden-state export on the real Clef-Flash backbone
  # (BF16 and Q4_K_M v1 artifacts) against transformers and llama.cpp
  # (goldens docs/experiments/m35-i2-hidden-export{,-gguf}/golden, generator
  # tools/reference/qwen35_hidden_golden.py, through support/golden.h).
  # Clef decisions served against upstream PyTorch on real Jev requests
  # (slice P1; the published decision composition in the v1 store).
  add_executable(rerank_moderate_gpu_test rerank_moderate_gpu_test.cc)
  target_link_libraries(rerank_moderate_gpu_test PRIVATE llmp_runtime_serving llmp_test_v1_frozen)
  llmp_gpu_gtest(rerank_moderate_gpu_test MODELS)

  add_executable(decision_serving_gpu_test decision_serving_gpu_test.cc)
  target_include_directories(decision_serving_gpu_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(decision_serving_gpu_test PRIVATE llmp_runtime_serving llmp_artifact
                                                          llmp_json llmp_test_golden
                                                          llmp_test_v1_frozen)
  llmp_gpu_gtest(decision_serving_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
  add_executable(hidden_export_gpu_test hidden_export_gpu_test.cc)
  target_link_libraries(hidden_export_gpu_test PRIVATE llmp_engine llmp_ggml_kernels llmp_runtime
                                                       llmp_runner_kernels llmp_components
                                                       llmp_spec llmp_artifact llmp_json
                                                       llmp_test_golden llmp_test_v1_frozen)
  llmp_gpu_gtest(hidden_export_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # INK-4b diagnosis: the Inkling artifact's stream after its first k visits
  # against the PR's captured hidden states (docs/experiments/m35-ink4/
  # README.md "INK-4b"; skipped without LLMP_INK_VISIT_*).
  add_executable(inkling_visit_gpu_test inkling_visit_gpu_test.cc)
  target_link_libraries(inkling_visit_gpu_test PRIVATE llmp_engine llmp_ggml_kernels llmp_runtime
                                                        llmp_runner_kernels llmp_components
                                                        llmp_spec llmp_artifact llmp_json)
  llmp_gpu_gtest(inkling_visit_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

  # I3: injected rows (an image's encoder rows, bidirectional) in Gemma 3
  # 4B QAT's prefill against llama.cpp's mtmd (golden docs/experiments/
  # m35-i3-embedding-injection/golden, generator tools/reference/
  # gemma3_mtmd_golden.py, through support/golden.h).
  add_executable(injected_rows_gpu_test injected_rows_gpu_test.cc)
  target_link_libraries(injected_rows_gpu_test PRIVATE llmp_engine llmp_ggml_kernels llmp_runtime
                                                       llmp_runner_kernels llmp_components
                                                       llmp_spec llmp_artifact llmp_json
                                                       llmp_test_golden llmp_test_v1_frozen)
  llmp_gpu_gtest(injected_rows_gpu_test MODELS
                   ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
endif()

# The general GGUF header parser (base/gguf.h) and the importer's container
# readers (import/): GGUF, safetensors with config.json, MLX, EXL3 and
# diffusers pipelines on files built in the test, every refusal, the
# quantizations, which reader claims what, and the mapping sources.
add_executable(import_test import_test.cc import_readers_test.cc)
target_link_libraries(import_test PRIVATE llmp_import llmp_components llmp_gguf llmp_spec llmp_json)
llmp_gtest(import_test TEST_PREFIX unit. TEST_FILTER "-ImportRealArchivesTest.*"
             PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
llmp_gtest(import_test TEST_PREFIX unit.
           TEST_FILTER "ImportRealArchivesTest.*"
           PROPERTIES LABELS "unit\;models"
           ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

# The clip mapping on the archived Gemma 3 mmproj (slice P3a).
add_executable(vision_mapping_test vision_mapping_test.cc)
target_link_libraries(vision_mapping_test PRIVATE llmp_reference_kernels llmp_import llmp_components llmp_gguf llmp_spec llmp_test_expected
                      llmp_json)
llmp_gtest(vision_mapping_test TEST_PREFIX unit. PROPERTIES LABELS "unit\;models")

# A vision LLM's contract (P3b-1b): grids from the encoder stage, the media
# chunk rule; the archived mmprojs.
add_executable(vision_contract_test vision_contract_test.cc)
target_link_libraries(vision_contract_test PRIVATE llmp_runtime_llm llmp_fake_device_backend llmp_import llmp_components
                                                   llmp_gguf llmp_spec)
llmp_gtest(vision_contract_test TEST_PREFIX unit. PROPERTIES LABELS "unit\;models")

# Closed native ModelOpt normalization and separately funded source control.
add_executable(import_modelopt_normalize_test import_modelopt_normalize_test.cc)
target_link_libraries(import_modelopt_normalize_test PRIVATE llmp_import llmp_components llmp_model llmp_artifact llmp_json)
llmp_gtest(import_modelopt_normalize_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The native Qwen3.8 MTP drafter import and its runtime declaration.
add_executable(import_modelopt_drafter_test import_modelopt_drafter_test.cc)
target_link_libraries(import_modelopt_drafter_test PRIVATE llmp_import llmp_runtime llmp_components llmp_model llmp_spec llmp_artifact llmp_base)
llmp_gtest(import_modelopt_drafter_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Closed native MLX target normalization and source control.
# gpt-oss-120b's archived GGUF normalized to its approved spec (F4; models).
add_executable(gpt_oss_models_test gpt_oss_models_test.cc)
target_link_libraries(gpt_oss_models_test PRIVATE llmp_import llmp_components llmp_model llmp_artifact
                                                  llmp_runtime llmp_json llmp_chat)
llmp_gtest(gpt_oss_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models")

# GLM-4.7-Flash's archived Q8_0 GGUF normalized to its approved spec (F5; models).
add_executable(glm_models_test glm_models_test.cc)
target_link_libraries(glm_models_test PRIVATE llmp_import llmp_components llmp_model llmp_artifact
                                              llmp_runtime llmp_json llmp_chat)
llmp_gtest(glm_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models")

# Gemma 4 E2B's and E4B's archived checkpoints normalized (F16; models).
add_executable(gemma4_small_models_test gemma4_small_models_test.cc)
target_link_libraries(gemma4_small_models_test PRIVATE llmp_import llmp_components llmp_model
                                                       llmp_artifact llmp_runtime llmp_json)
llmp_gtest(gemma4_small_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\\;models")

add_executable(import_mlx_normalize_test import_mlx_normalize_test.cc)
target_link_libraries(import_mlx_normalize_test PRIVATE llmp_import llmp_components llmp_model llmp_artifact llmp_runtime llmp_json)
if(LLMP_CUDA)
  target_link_libraries(import_mlx_normalize_test PRIVATE llmp_decode_selected llmp_cublaslt)
  target_compile_definitions(import_mlx_normalize_test PRIVATE LLMP_HAS_CUDA=1)
  llmp_cublas_runpath(import_mlx_normalize_test)
endif()
llmp_gtest(import_mlx_normalize_test TEST_PREFIX unit. TEST_FILTER "-*ModelsTest.*"
             PROPERTIES LABELS unit)
llmp_gtest(import_mlx_normalize_test TEST_PREFIX unit.
           TEST_FILTER "*ModelsTest.*" PROPERTIES LABELS "unit\;models")

# Native v1 drafter normalization, publication and target composition.
add_executable(import_drafter_normalize_test import_drafter_normalize_test.cc)
target_link_libraries(import_drafter_normalize_test PRIVATE llmp_cli llmp_import llmp_components llmp_model llmp_spec llmp_artifact llmp_runtime llmp_test_artifact_writer llmp_json llmp_base)
llmp_gtest(import_drafter_normalize_test TEST_PREFIX unit. TEST_FILTER "-*ModelsTest.*"
             PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${CMAKE_CURRENT_SOURCE_DIR}/data")
llmp_gtest(import_drafter_normalize_test TEST_PREFIX unit.
           TEST_FILTER "*ModelsTest.*" PROPERTIES LABELS "unit\;models"
           ENVIRONMENT "LLMP_TEST_DATA=${CMAKE_CURRENT_SOURCE_DIR}/data")

add_executable(import_modelopt_models_test import_modelopt_models_test.cc)
target_link_libraries(import_modelopt_models_test PRIVATE llmp_cli llmp_import llmp_components llmp_platform)
llmp_gtest(import_modelopt_models_test TEST_PREFIX unit. PROPERTIES LABELS models)

add_executable(import_indexed_parts_test import_indexed_parts_test.cc)
target_link_libraries(import_indexed_parts_test PRIVATE llmp_import)
llmp_gtest(import_indexed_parts_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(import_route_test import_route_test.cc)
target_link_libraries(import_route_test PRIVATE llmp_import llmp_reference_kernels)
llmp_gtest(import_route_test TEST_PREFIX unit.
             TEST_FILTER "-ImportRouteTest.CsfRealCheckpointBitExact"
             PROPERTIES LABELS unit)
llmp_gtest(import_route_test TEST_PREFIX unit.
           TEST_FILTER "ImportRouteTest.CsfRealCheckpointBitExact"
           PROPERTIES LABELS "unit\;models")

# The importer's routed-expert relayout into the scale-atom layout, decoded
# by the CPU references against its split sources.
add_executable(import_expert_relayout_test import_expert_relayout_test.cc)
target_link_libraries(import_expert_relayout_test PRIVATE llmp_import llmp_reference_kernels)
llmp_gtest(import_expert_relayout_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# The importer's parameter folds, chosen by the roles a stage binds.
add_executable(import_parameter_folds_test import_parameter_folds_test.cc)
target_link_libraries(import_parameter_folds_test PRIVATE llmp_import llmp_components llmp_spec)
llmp_gtest(import_parameter_folds_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(import_kv_b_split_test import_kv_b_split_test.cc)
target_link_libraries(import_kv_b_split_test PRIVATE llmp_import llmp_components llmp_spec)
llmp_gtest(import_kv_b_split_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Import-time BF16 folds and complete multipart value-head permutations.
add_executable(import_transforms_test import_transforms_test.cc)
target_link_libraries(import_transforms_test PRIVATE llmp_import llmp_base)
llmp_gtest(import_transforms_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_custom_target(transforms_test DEPENDS import_transforms_test
  COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE:import_transforms_test> ${CMAKE_CURRENT_BINARY_DIR}/transforms_test)

add_executable(import_normalize_test import_normalize_test.cc)
target_link_libraries(import_normalize_test PRIVATE llmp_import llmp_model llmp_json llmp_base)
llmp_gtest(import_normalize_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_DATA=${CMAKE_CURRENT_SOURCE_DIR}/data")

# The readers on the current models' checkpoints: the Gemma 2 and 3 source
# GGUFs' specs equal to their published v1 artifacts', the split GGUFs,
# Qwen3.8's ModelOpt checkpoint, Qwen-Image's pipeline against its v0
# components, the MLX checkpoint decoded against Qwen3.8's native one, the
# EXL3 fixtures against their v1 imports.
add_executable(import_models_test import_models_test.cc)
target_link_libraries(import_models_test PRIVATE llmp_cli llmp_import llmp_spec llmp_model
                                                 llmp_artifact llmp_reference_kernels
                                                 llmp_test_v1_frozen)
llmp_gtest(import_models_test TEST_PREFIX unit. PROPERTIES LABELS "unit\;models")

add_executable(image_reuse_test image_reuse_test.cc)
target_link_libraries(image_reuse_test PRIVATE llmp_cli llmp_import llmp_components llmp_spec llmp_artifact llmp_base)
llmp_gtest(image_reuse_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(import_writer_test import_writer_test.cc)
target_link_libraries(import_writer_test PRIVATE llmp_engine_core llmp_fake_device_backend llmp_cli llmp_runtime llmp_import llmp_components llmp_spec llmp_artifact llmp_base
                                          llmp_test_artifact_writer)
llmp_gtest(import_writer_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(import_adversarial_test import_adversarial_test.cc)
target_link_libraries(import_adversarial_test PRIVATE llmp_cli llmp_import llmp_components llmp_spec llmp_artifact llmp_base)
llmp_gtest(import_adversarial_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(corpus_score_test corpus_score_test.cc)
target_link_libraries(corpus_score_test PRIVATE llmp_corpus_score llmp_fake_step_source
                         llmp_fake_device_backend)
llmp_gtest(corpus_score_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(fusion_ranks_test fusion_ranks_test.cc)
target_link_libraries(fusion_ranks_test PRIVATE llmp_execution llmp_planner llmp_ggml_tensors)
llmp_gtest(fusion_ranks_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(m35_qualification_test m35_format_and_kernel_qualification_test.cc)
# Before its first gtest_discover_tests (the CUDA one below), which reads the emulator.
llmp_test_executable(m35_qualification_test)
target_link_libraries(m35_qualification_test PRIVATE
  llmp_ggml_tensors
  llmp_components
  llmp_planner
  llmp_reference_kernels
  llmp_format
  llmp_import
  llmp_spec
  llmp_ir
  llmp_json
  llmp_test_golden
  llmp_base)
if(LLMP_CUDA)
  target_compile_definitions(m35_qualification_test PRIVATE LLMP_HAS_CUDA_KERNEL_MODULES=1)
  target_include_directories(m35_qualification_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(m35_qualification_test PRIVATE llmp_decode_kernels llmp_exl3_kernels)
  llmp_cublas_runpath(m35_qualification_test)
  # The PQ2_0 GPU test reads a real Ternary-Bonsai tensor from the model archive: `models`.
  llmp_gtest(m35_qualification_test TEST_PREFIX gpu.
             TEST_FILTER "*GpuTest.*" PROPERTIES LABELS "gpu\;gpu-discrete\;models"
             RESOURCE_LOCK llmp_gpu)
endif()
llmp_gtest(m35_qualification_test TEST_PREFIX unit.
           TEST_FILTER "-*GpuTest.*:*RealWeightsTest.*" PROPERTIES LABELS unit)
# Archived GGUF tensors against ggml's own decoder: needs the model archive (`models`).
llmp_gtest(m35_qualification_test TEST_PREFIX unit.
           TEST_FILTER "*RealWeightsTest.*" PROPERTIES LABELS "unit\;models")

# The Inkling 2 loop mapping (slice INK-4b) over a header-only fixture of
# Inkling-2-Mini's tensor table and config: the importer's planning to a spec.
add_executable(inkling_mapping_test inkling_mapping_test.cc)
target_link_libraries(inkling_mapping_test PRIVATE llmp_import llmp_spec llmp_components llmp_model llmp_artifact llmp_json)
llmp_gtest(inkling_mapping_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(dspark_unified_test dspark_unified_test.cc)
target_link_libraries(dspark_unified_test PRIVATE llmp_import llmp_components llmp_reference_kernels
                                                  llmp_execution llmp_spec llmp_format llmp_base)
llmp_gtest(dspark_unified_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Wave 8 Slice 2: extended DeviceFacts, SM-saturation branch overlap, and
# bounded in-memory startup micro-tuner.
add_executable(kernel_autotune_test kernel_autotune_test.cc)
target_link_libraries(kernel_autotune_test PRIVATE llmp_runtime_llm llmp_engine_core
                                                   llmp_planner llmp_fake_device_backend)
llmp_gtest(kernel_autotune_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(runtime_tuning_store_test runtime_tuning_store_test.cc)
target_link_libraries(runtime_tuning_store_test PRIVATE llmp_runtime)
llmp_gtest(runtime_tuning_store_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# M5-03: deep artifact verification, standalone llmp-verify, importer hardening,
# and multi-threaded unified job reaper.
add_executable(artifact_verify_test artifact_verify_test.cc)
target_link_libraries(artifact_verify_test PRIVATE llmp_artifact llmp_cli llmp_platform
                                                   llmp_test_artifact_writer)
set(artifact_verify_env "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch"
    "LLMP_VERIFY_PROGRAM=$<TARGET_FILE:llmp-verify>")
string(REPLACE ";" "\\;" artifact_verify_env "${artifact_verify_env}")
llmp_gtest(artifact_verify_test TEST_PREFIX unit. PROPERTIES LABELS unit
           ENVIRONMENT "${artifact_verify_env}")

add_executable(import_hardening_test import_hardening_test.cc)
target_link_libraries(import_hardening_test PRIVATE llmp_import llmp_artifact llmp_base llmp_format
                                                    llmp_spec llmp_test_artifact_writer)
llmp_gtest(import_hardening_test TEST_PREFIX unit. PROPERTIES LABELS unit
           ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(platform_reaper_test platform_reaper_test.cc)
target_link_libraries(platform_reaper_test PRIVATE llmp_platform)
llmp_gtest(platform_reaper_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Slice M5-07a: XGrammar C++ core, -fno-exceptions, async compiler, byte-bounded
# compile cache, trigger-sequence matcher, and JSON Schema subset validator.
add_executable(grammar_test grammar_test.cc)
target_link_libraries(grammar_test PRIVATE llmp_grammar llmp_tokenizer llmp_json llmp_base)
llmp_gtest(grammar_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(api_responses_grammar_test api_responses_grammar_test.cc)
target_link_libraries(api_responses_grammar_test PRIVATE llmp_runtime llmp_grammar llmp_json llmp_base)
llmp_gtest(api_responses_grammar_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# M3.11 Step 7: separate-process Streamable HTTP /mcp server (llmp-mcp),
# bounded artifact handles, client config snippets, and SKILL.md generator.
add_executable(mcp_test mcp_test.cc)
target_link_libraries(mcp_test PRIVATE llmp_mcp_lib llmp_base llmp_json)
llmp_gtest(mcp_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Pre-M4 Stream D, Chunk D1: NemoChonk Tekken v15, MXFP4/MXFP8 importer, and
# declarative Mistral 5 mapping skeleton.
add_executable(nemochonk_d1_test nemochonk_d1_test.cc)
target_link_libraries(nemochonk_d1_test PRIVATE llmp_tokenizer llmp_chat llmp_import llmp_spec
                                                llmp_reference_kernels llmp_json llmp_base)
llmp_gtest(nemochonk_d1_test TEST_PREFIX unit. PROPERTIES LABELS unit)

# Pre-M4 Stream D, Chunk D2: shared NemoChonk components (wide.read/write,
# shortcut latent ffn.moe + clamped relu2, rectangular Householder-3
# attention.gdn + norm_before_gate=false + FP32 ReplaySSM, attention.dsa with
# UE8M0 ceiling scales + affine LayerNorm) and PackMxfp4Block import route.
add_executable(nemochonk_d2_test nemochonk_d2_test.cc)
target_link_libraries(nemochonk_d2_test PRIVATE llmp_components llmp_import llmp_ir llmp_base)
llmp_gtest(nemochonk_d2_test TEST_PREFIX unit. PROPERTIES LABELS unit)

if(LLMP_CUDA)
  add_executable(nemochonk_d2_gpu_test nemochonk_d2_gpu_test.cc)
  target_include_directories(nemochonk_d2_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(nemochonk_d2_gpu_test PRIVATE llmp_ggml_kernels llmp_base)
  llmp_gpu_gtest(nemochonk_d2_gpu_test DISCRETE ALL)

  add_executable(nemochonk_d4_gpu_test nemochonk_d4_gpu_test.cc)
  target_include_directories(nemochonk_d4_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(nemochonk_d4_gpu_test PRIVATE llmp_components llmp_planner
                                                      llmp_reference_kernels llmp_ggml_kernels
                                                      llmp_decode_selected llmp_cuda_device_memory
                                                      llmp_base)
  llmp_gpu_gtest(nemochonk_d4_gpu_test DISCRETE ALL)
endif()

if(LLMP_CUDA)
  add_executable(kernel_autotune_gpu_test kernel_autotune_gpu_test.cc)
  target_include_directories(kernel_autotune_gpu_test SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(kernel_autotune_gpu_test PRIVATE llmp_runtime_llm llmp_cuda_probe
                                                         llmp_device_runtime llmp_exl3_kernels
                                                         llmp_kernel_set llmp_ggml_kernels)
  llmp_gpu_gtest(kernel_autotune_gpu_test DISCRETE ALL
                   TIMING "KernelAutotuneGpuTest.RealStreamEventTimingPicksFasterFillWithinBudget")
endif()

add_executable(collective_schedule_test collective_schedule_test.cc)
target_link_libraries(collective_schedule_test PRIVATE llmp_collective)
llmp_gtest(collective_schedule_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(fake_collective_test fake_collective_test.cc)
target_link_libraries(fake_collective_test PRIVATE llmp_fake_providers)
llmp_gtest(fake_collective_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(artifact_partition_test artifact_partition_test.cc)
target_link_libraries(artifact_partition_test PRIVATE llmp_import llmp_test_artifact_writer)
llmp_gtest(artifact_partition_test TEST_PREFIX unit. PROPERTIES LABELS unit)
add_executable(part_slicer_test part_slicer_test.cc)
target_link_libraries(part_slicer_test PRIVATE llmp_import llmp_reference_kernels)
llmp_gtest(part_slicer_test TEST_PREFIX unit. PROPERTIES LABELS unit)

add_executable(sharded_step_test sharded_step_test.cc)
target_include_directories(sharded_step_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(sharded_step_test PRIVATE llmp_engine_core llmp_fake_device_backend
  llmp_fake_providers llmp_reference_kernels)
llmp_gtest(sharded_step_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit)

foreach(target IN ITEMS pair_protocol_test pair_conductor_test)
  add_executable(${target} ${target}.cc)
  target_link_libraries(${target} PRIVATE llmp_pair)
  llmp_gtest(${target} TEST_PREFIX unit. PROPERTIES LABELS unit)
endforeach()
add_executable(pair_spill_test pair_spill_test.cc)
target_link_libraries(pair_spill_test PRIVATE llmp_runtime llmp_memory llmp_platform llmp_base)
llmp_gtest(pair_spill_test TEST_PREFIX unit. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")
add_executable(pair_swap_test pair_swap_test.cc)
target_link_libraries(pair_swap_test PRIVATE llmp_runtime_llm llmp_engine_core
                                               llmp_fake_step_source llmp_fake_device_backend
                                               llmp_platform)
llmp_gtest(pair_swap_test TEST_PREFIX unit.fake. PROPERTIES LABELS unit
             ENVIRONMENT "LLMP_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/scratch")

add_executable(ggml_sharded_step_test ggml_sharded_step_test.cc)
target_include_directories(ggml_sharded_step_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(ggml_sharded_step_test PRIVATE llmp_ggml_tensors llmp_fake_providers llmp_reference_kernels)
llmp_gtest(ggml_sharded_step_test TEST_PREFIX unit. PROPERTIES LABELS unit)
