# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

llmp_test_link_options()

# Measurement harnesses: built with the rest, never run by CTest. Each
# prints aggregate tables that a report under docs/experiments/ records.

# Shared exact host mask formulas; CPU-only, no model or device acquisition.
add_executable(llmp_host_mask_probe host_mask_probe.cc)
target_link_libraries(llmp_host_mask_probe PRIVATE llmp_model llmp_warnings)

# Logit-row tripwire metrics (KL, top-1 margin, top-10 overlap) for the
# harnesses' drift checks; not part of the serving path.
add_library(llmp_tripwire_metrics STATIC tripwire_metrics.cc)
target_include_directories(llmp_tripwire_metrics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(llmp_tripwire_metrics PUBLIC llmp_sampling PRIVATE llmp_json llmp_warnings)

add_library(llmp_draft_vocab_contract STATIC qwen38_vocab.cc)
target_include_directories(llmp_draft_vocab_contract PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(llmp_draft_vocab_contract PRIVATE llmp_json llmp_chat
                                                       llmp_model llmp_tokenizer llmp_warnings)

add_library(llmp_vocab_reference STATIC qwen38_reference.cc)
target_include_directories(llmp_vocab_reference PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(llmp_vocab_reference PRIVATE llmp_base llmp_platform llmp_warnings)

# Offline selected-draft-head preparation with the pinned GGML quantizer.
add_executable(llmp_qwen38_quantize_head qwen38_quantize_head.cc)
target_link_libraries(llmp_qwen38_quantize_head PRIVATE llmp_ggml_base llmp_base llmp_warnings)

# llmpalooza's resampler output as files, for slice P4b's resampled-score
# re-gate (docs/experiments/m35-p4-audio).
add_executable(llmp_audio_resample_dump audio_resample_dump.cc)
target_link_libraries(llmp_audio_resample_dump PRIVATE llmp_chat llmp_warnings)

# D-048's lanes: wakeup latency against polling, lane throughput, and the
# completion board's round trip (docs/experiments/task-lanes/).
add_executable(llmp_lanes_bench lanes_bench.cc)
target_link_libraries(llmp_lanes_bench PRIVATE llmp_scheduler llmp_warnings)

# Host sampling's cost a draw at the served vocabularies (execution/sampling.h;
# docs/tokenizer.md#sampling).
add_executable(llmp_sampling_bench sampling_bench.cc)
target_link_libraries(llmp_sampling_bench PRIVATE llmp_sampling llmp_warnings)

# History-copy proposals replayed over recorded greedy transcripts
# (execution/history_drafts.h; docs/experiments/m35-history-copy-drafts/).
add_executable(llmp_history_copy_replay history_copy_replay.cc)
target_link_libraries(llmp_history_copy_replay PRIVATE llmp_sampling llmp_warnings)

# The whole-context history index's rebuild and decode-step costs
# (execution/history_drafts.h; docs/experiments/m35-hdraft-b/).
add_executable(llmp_history_index_bench history_index_bench.cc)
target_link_libraries(llmp_history_index_bench PRIVATE llmp_sampling llmp_warnings)

# How far exact repeats reach on a recorded agent workload: offline, CPU-only
# (docs/experiments/m35-hdraft/).
add_executable(llmp_history_reach history_reach.cc)
target_link_libraries(llmp_history_reach PRIVATE llmp_chat llmp_tokenizer llmp_json
                                                 llmp_base llmp_warnings)

# The tool-call sampler's host cost a generated token on the served
# vocabularies (chat/tool_sampling.h; docs/experiments/tool-sampling-speed/).
add_executable(llmp_tool_mask_bench tool_mask_bench.cc)
target_link_libraries(llmp_tool_mask_bench PRIVATE llmp_chat llmp_sampling llmp_tokenizer
                                                   llmp_json llmp_warnings)

# The importer's container readers, the reference decoder of what they
# describe, spec synthesis/validation/normalization/planning, and the v1
# artifact/composition readers as a fuzzing entry (import/, spec/, components/,
# planner/, artifact/; D-009, D-113): a driver over the files or corpus it is
# given (with optional --iterations=N and --corpus=DIR), or, built with
# -DLLMP_LIBFUZZER and -fsanitize=fuzzer, a libFuzzer target.
add_executable(llmp_import_fuzz import_fuzz.cc)
target_link_libraries(llmp_import_fuzz PRIVATE llmp_import llmp_planner llmp_components
                                               llmp_reference_kernels llmp_test_artifact_writer
                                               llmp_warnings)

# MediaIn's fuzz entry for the media decoders' boundary (media_fuzz.cc).
add_executable(llmp_media_fuzz media_fuzz.cc)
target_link_libraries(llmp_media_fuzz PRIVATE llmp_chat llmp_base llmp_warnings)
# One level under build/<preset>: FFmpeg's libraries in lib/llmp beside it.
target_link_options(llmp_media_fuzz PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

# DocIn-2b's fuzz entry for the PDF text extraction (pdf_fuzz.cc).
if(TARGET llmp_pdf_text)
  add_executable(llmp_pdf_fuzz pdf_fuzz.cc)
  target_link_libraries(llmp_pdf_fuzz PRIVATE llmp_pdf_text llmp_chat llmp_base llmp_warnings)
  target_link_options(llmp_pdf_fuzz PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")
endif()

# The retained-backing comparison's deterministic replay of the swap trace
# on the fake provider (docs/experiments/retained-backing/).
add_subdirectory(retained_backing)

# CPU-only frozen task construction/scoring; never loads a device or model.
add_library(llmp_long_context_tasks STATIC long_context_tasks.cc)
target_include_directories(llmp_long_context_tasks PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(llmp_long_context_tasks PUBLIC llmp_json PRIVATE llmp_warnings)
add_executable(llmp_long_context_task_prepare long_context_tasks_main.cc)
target_link_libraries(llmp_long_context_task_prepare PRIVATE llmp_long_context_tasks
                      llmp_artifact llmp_tokenizer llmp_chat llmp_base llmp_warnings)

# CPU-only arbitrary Gemma text/actual-template ID export; no device/model loading.
add_executable(llmp_gemma_tokenize gemma_tokenize.cc)
target_link_libraries(llmp_gemma_tokenize PRIVATE llmp_tokenizer llmp_chat
                                                llmp_base llmp_warnings)

# CPU-only: an artifact's chat rendering as serving tokenizes it, for the M6
# acceptance trace's token-array hashes (tools/m6_trace.py); no model execution.
add_executable(llmp_chat_render chat_render.cc)
target_link_libraries(llmp_chat_render PRIVATE llmp_runtime llmp_artifact llmp_tokenizer
                                               llmp_chat llmp_config llmp_base llmp_warnings)

# Storage queue depth and request size, direct into host VMM through the
# providers (docs/experiments/storage-queue/). Needs a CUDA device.
if(LLMP_CUDA)
  add_executable(llmp_kv_attention128_bench kv_attention128.cc)
  target_include_directories(llmp_kv_attention128_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_kv_attention128_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_kv_attention128_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gdn_gates_bench gdn_gates_bench.cc)
  target_include_directories(llmp_gdn_gates_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gdn_gates_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_gdn_gates_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gdn_chunked_bench gdn_chunked_bench.cc)
  target_include_directories(llmp_gdn_chunked_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gdn_chunked_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_gdn_chunked_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gdn_chunk_bench gdn_chunk_bench.cc)
  target_include_directories(llmp_gdn_chunk_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gdn_chunk_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_gdn_chunk_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gdn_gate_products_bench gdn_gate_products_bench.cc)
  target_include_directories(llmp_gdn_gate_products_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gdn_gate_products_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_gdn_gate_products_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gdn_history_bench gdn_history_bench.cc)
  target_include_directories(llmp_gdn_history_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gdn_history_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_gdn_history_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_qhead_bench qhead_bench.cc)
  target_include_directories(llmp_qhead_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_qhead_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_qhead_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_qsa_indexer_bench qsa_indexer_bench.cc)
  target_include_directories(llmp_qsa_indexer_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_qsa_indexer_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_qsa_indexer_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_qsa_preparation_bench qsa_preparation_bench.cc)
  target_include_directories(llmp_qsa_preparation_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_qsa_preparation_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_qsa_preparation_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_sinkhorn_bench sinkhorn_bench.cc)
  target_include_directories(llmp_sinkhorn_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_sinkhorn_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_sinkhorn_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_hc_full_preparation_bench hc_full_preparation_bench.cc)
  target_include_directories(llmp_hc_full_preparation_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_hc_full_preparation_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_hc_full_preparation_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_hc_reduce_bench hc_reduce_bench.cc)
  target_include_directories(llmp_hc_reduce_bench SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_hc_reduce_bench PRIVATE llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_hc_reduce_bench PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # Fused versus decomposed: one case planned with and without `disable
  # <pattern>` (docs/experiments/fusion-ranks/README.md).
  add_executable(llmp_fusion_ranks fusion_ranks.cc)
  target_include_directories(llmp_fusion_ranks SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_fusion_ranks PRIVATE llmp_engine llmp_ggml_kernels
    llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_fusion_ranks PRIVATE
    "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_turn_reuse turn_reuse.cc)
  target_link_libraries(llmp_turn_reuse PRIVATE llmp_runtime_serving llmp_base llmp_warnings)
  target_link_options(llmp_turn_reuse PRIVATE
                     "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  # Exact long-context swap controls without a second whole-state allocation.
  add_executable(llmp_gemma3_max_context gemma3_max_context.cc)
  target_link_libraries(llmp_gemma3_max_context PRIVATE llmp_runtime_serving llmp_base llmp_warnings)
  target_link_options(llmp_gemma3_max_context PRIVATE
                     "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  add_executable(llmp_swap_pager swap_pager.cc)
  target_link_libraries(llmp_swap_pager PRIVATE llmp_runtime_serving llmp_base llmp_warnings)
  target_link_options(llmp_swap_pager PRIVATE
                     "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  add_executable(llmp_long_swap long_swap.cc)
  target_link_libraries(llmp_long_swap PRIVATE llmp_runtime_serving llmp_base llmp_warnings)
  target_link_options(llmp_long_swap PRIVATE
                     "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  add_executable(llmp_storage_bench storage_bench.cc)
  target_link_libraries(llmp_storage_bench PRIVATE llmp_cuda_device_memory llmp_storage llmp_warnings)

  # Page-in throughput through the scheduler and its lanes: the landing
  # zone into device VMM against direct reads in place into host VMM
  # (D-081; docs/experiments/pagein-perf/).
  add_executable(llmp_pagein_bench pagein_bench.cc)
  target_include_directories(llmp_pagein_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_pagein_bench PRIVATE llmp_cuda_device_memory
                                                    llmp_scheduler llmp_storage llmp_warnings)

  # Which OS counters include VMM backing (docs/experiments/vmm-counters/).
  add_executable(llmp_vmm_counters vmm_counters.cc)
  target_include_directories(llmp_vmm_counters SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_vmm_counters PRIVATE llmp_cuda_device_memory llmp_warnings)

  # Host time per launch of RMSNorm-mul, for each implementation a plan can
  # select, through the launch context and around it (BP-F4 in backend-proof
  # P1; docs/experiments/launch-overhead/). Needs a GB10.
  add_executable(llmp_launch_bench launch_bench.cc)
  target_include_directories(llmp_launch_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_launch_bench PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                    llmp_warnings)
  # It links cuBLAS dynamically (D-076), found as the GPU tests find it.
  file(RELATIVE_PATH runtime "${CMAKE_CURRENT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/cublas")
  target_link_options(llmp_launch_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/${runtime}")

  # Family-neutral sparse-attention and paired expert preparation controls.
  add_executable(llmp_prefill_transfer_bench prefill_transfer_bench.cc)
  target_include_directories(llmp_prefill_transfer_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_prefill_transfer_bench PRIVATE llmp_ggml_kernels
                                                           llmp_warnings)
  target_link_options(llmp_prefill_transfer_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # XM2: prefill attention at served models' shapes (docs/experiments/m35-xm2/).
  add_executable(llmp_prefill_attention_bench prefill_attention_bench.cc)
  target_include_directories(llmp_prefill_attention_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_prefill_attention_bench PRIVATE llmp_ggml_kernels llmp_warnings)
  target_link_options(llmp_prefill_attention_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # K1: GGML's dense MMQ product across the step's row count, whole against
  # split launches, and its activation quantization alone
  # (docs/experiments/m35-k1-mmq-width/).
  add_executable(llmp_mmq_width_bench mmq_width_bench.cc mmq_width_quant.cu)
  get_target_property(mmq_width_architectures llmp_ggml_kernels CUDA_ARCHITECTURES)
  set_target_properties(llmp_mmq_width_bench PROPERTIES CUDA_ARCHITECTURES
                                                        "${mmq_width_architectures}")
  target_include_directories(llmp_mmq_width_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_mmq_width_bench PRIVATE llmp_ggml_kernels llmp_warnings)
  target_link_options(llmp_mmq_width_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # G6a: MXFP4 weights' tile products under Q8_1, FP4 and MXFP8 activations
  # at gpt-oss-120b's and DeepSeek V4's expert shapes
  # (docs/experiments/m35-g6a-mxfp8-mma/).
  add_executable(llmp_fp4_activation_bench fp4_activation_bench.cc)
  target_include_directories(llmp_fp4_activation_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_fp4_activation_bench PRIVATE llmp_ggml_kernels llmp_warnings)
  target_link_options(llmp_fp4_activation_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # BP-F1: GGML kernels with their operands in cudaMalloc, host VMM or device VMM
  # memory, one timing block per process (docs/experiments/backend-proof-p1/).
  # Finds the SDK's cuBLAS in build/<preset>/cublas, as the GPU tests do.
  add_executable(llmp_ggml_vmm_bench ggml_vmm_bench.cc)
  target_include_directories(llmp_ggml_vmm_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_ggml_vmm_bench PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                      llmp_warnings)
  target_link_options(llmp_ggml_vmm_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # llmp.vecq's launch configurations on the GGML encodings' product shapes
  # (kernels/ggml/vecq.h; docs/experiments/dsv4-decode/), against GGML's MMVQ.
  add_executable(llmp_vecq_bench vecq_bench.cc vecq_upstream.cu)
  get_target_property(vecq_architectures llmp_ggml_kernels CUDA_ARCHITECTURES)
  set_target_properties(llmp_vecq_bench PROPERTIES CUDA_ARCHITECTURES "${vecq_architectures}")
  target_include_directories(llmp_vecq_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_vecq_bench PRIVATE llmp_ggml_kernels llmp_decode_kernels
                                                  llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_vecq_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # Closed C2 ordinary-MMVQ preparation factor, operator-only/default-unmodified.
  add_executable(llmp_gemma31_mmvq_pair_bench EXCLUDE_FROM_ALL
                 gemma31_mmvq_pair_bench.cc gemma31_mmvq_pair.cu)
  target_include_directories(llmp_gemma31_mmvq_pair_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gemma31_mmvq_pair_bench PRIVATE llmp_ggml_kernels
                          llmp_cuda_device_memory llmp_warnings)
  set_target_properties(llmp_gemma31_mmvq_pair_bench PROPERTIES CUDA_ARCHITECTURES
                        "${LLMP_CUDA_KERNEL_ARCHITECTURES}")
  target_link_options(llmp_gemma31_mmvq_pair_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gemma_quant_bench gemma_quant.cc)
  target_include_directories(llmp_gemma_quant_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gemma_quant_bench PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                        llmp_warnings)
  target_link_options(llmp_gemma_quant_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gemma_geglu_quant_bench gemma_geglu_quant.cc)
  target_include_directories(llmp_gemma_geglu_quant_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gemma_geglu_quant_bench PRIVATE llmp_ggml_kernels
                          llmp_cuda_device_memory llmp_warnings)
  target_link_options(llmp_gemma_geglu_quant_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gemma_attention_bench gemma_attention.cc)
  target_include_directories(llmp_gemma_attention_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_gemma_attention_bench PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                        llmp_warnings)
  target_link_options(llmp_gemma_attention_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # Qwen3.8's small-column BF16 products, with their actual output types.
  add_executable(llmp_qwen38_gemm_tune qwen38_gemm_tune.cc)
  target_include_directories(llmp_qwen38_gemm_tune SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_qwen38_gemm_tune PRIVATE llmp_ggml_kernels llmp_warnings)
  target_link_options(llmp_qwen38_gemm_tune PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # The decode module's templates (kernels/decode, D-108) against the tuned
  # kernels they would someday replace, one Qwen3.8 shape each; the tuned
  # kernels run on a GB10 only.
  add_executable(llmp_decode_templates decode_templates.cc)
  target_include_directories(llmp_decode_templates SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_decode_templates PRIVATE llmp_ggml_kernels llmp_decode_kernels
                                                      llmp_planner llmp_warnings llmp_cublas)
  target_link_options(llmp_decode_templates PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # Shared selected-product metadata/dispatch regression screen; never CTest.
  add_executable(llmp_selected_product_rows selected_product_rows.cc)
  target_include_directories(llmp_selected_product_rows SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_selected_product_rows PRIVATE llmp_ggml_kernels llmp_decode_selected
                                                           llmp_warnings)
  target_link_options(llmp_selected_product_rows PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # GB10-only scheduling sweep, run only by explicit benchmark invocation.
  add_executable(llmp_qwen38_mxfp8_tune qwen38_mxfp8_tune.cc qwen38_mxfp8_tune_kernels.cu)
  target_include_directories(llmp_qwen38_mxfp8_tune SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_qwen38_mxfp8_tune PRIVATE llmp_ggml_kernels llmp_warnings)
  set_target_properties(llmp_qwen38_mxfp8_tune PROPERTIES CUDA_ARCHITECTURES
                        "${LLMP_CUDA_KERNEL_ARCHITECTURES}")
  set_source_files_properties(qwen38_mxfp8_tune_kernels.cu PROPERTIES COMPILE_OPTIONS "-Xptxas=-v")
  target_link_options(llmp_qwen38_mxfp8_tune PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_mxfp8_layout mxfp8_layout.cc)
  target_include_directories(llmp_mxfp8_layout SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_mxfp8_layout PRIVATE llmp_ggml_kernels llmp_warnings)
  target_link_options(llmp_mxfp8_layout PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # The FP16 swap fixture. Its binaries link the launch recorder themselves
  # (an object library, whose wrappers must be in the link).
  add_library(llmp_paged_runners STATIC fp16_runner.cc fp16_common.cc)
  target_include_directories(llmp_paged_runners SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_include_directories(llmp_paged_runners PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(llmp_paged_runners PUBLIC llmp_paged_node llmp_engine
                                                    llmp_ggml_kernels
                                                    llmp_scheduler llmp_cuda_device_memory
                                                    llmp_artifact llmp_model
                                                    llmp_plan_record llmp_storage
                                             PRIVATE llmp_warnings)

  # Kernel-level replays of attention and dense-FFN operands captured from
  # the retired M3 Gemma 4 runner (docs/experiments/gemma-attention-c4,
  # gemma-dense-ffn); they name no runner.
  add_executable(llmp_gemma_attention_replay gemma_attention_replay.cc)
  target_link_libraries(llmp_gemma_attention_replay PRIVATE llmp_ggml_kernels llmp_engine llmp_warnings)
  target_link_options(llmp_gemma_attention_replay PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")
  add_executable(llmp_gemma_attention_global_owner_replay gemma_attention_global_owner_replay.cc)
  target_link_libraries(llmp_gemma_attention_global_owner_replay PRIVATE llmp_ggml_kernels llmp_engine llmp_warnings)
  target_link_options(llmp_gemma_attention_global_owner_replay PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")
  # Explicit owner-root MMA operand proof only; no production selector.
  add_executable(llmp_owner_attention_corridor_bench owner_attention_corridor_bench.cc)
  target_include_directories(llmp_owner_attention_corridor_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_owner_attention_corridor_bench PRIVATE llmp_ggml_kernels llmp_warnings)
  target_link_options(llmp_owner_attention_corridor_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")
  # Flash attention's P·V accumulation at 32K-262K cells against an FP64
  # evaluation, and its speed (G4, docs/experiments/m35-g4-fa-accumulation/).
  add_executable(llmp_attention_precision attention_precision.cc)
  target_include_directories(llmp_attention_precision SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_attention_precision PRIVATE llmp_components llmp_planner
                        llmp_reference_kernels llmp_ggml_kernels llmp_cuda_device_memory
                        llmp_warnings)
  target_link_options(llmp_attention_precision PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")
  # The device's m16n8k16 F16-operand MMA rate, accumulating in F16 against
  # F32 (G4b).
  add_executable(llmp_mma_accum_rate mma_accum_rate.cu)
  set_target_properties(llmp_mma_accum_rate PROPERTIES CUDA_ARCHITECTURES
                                                       "${mmq_width_architectures}")
  add_executable(llmp_owner_attention_bench owner_attention_bench.cc)
  target_include_directories(llmp_owner_attention_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_owner_attention_bench PRIVATE llmp_ggml_kernels llmp_warnings)
  target_link_options(llmp_owner_attention_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_gemma_attention_owner_replay gemma_attention_owner_replay.cc)
  target_link_libraries(llmp_gemma_attention_owner_replay PRIVATE llmp_ggml_kernels llmp_engine llmp_warnings)
  target_link_options(llmp_gemma_attention_owner_replay PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")
  add_executable(llmp_gemma_dense_ffn_replay gemma_dense_ffn_replay.cc)
  target_link_libraries(llmp_gemma_dense_ffn_replay PRIVATE llmp_ggml_kernels llmp_engine llmp_warnings)
  target_link_options(llmp_gemma_dense_ffn_replay PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # Backend-proof P3, the per-linear sweep (BP-N5): every real projection of
  # an EXL3 fixture through llmpalooza's launchers at upstream's forced plans,
  # hashed for comparison with upstream's outputs
  # (docs/experiments/backend-proof-p3/). Finds the SDK's cuBLAS in
  # build/<preset>/cublas.
  add_executable(llmp_exl3_rate_screen exl3_rate_screen.cc)
  target_link_libraries(llmp_exl3_rate_screen PRIVATE llmp_exl3_kernels llmp_cuda_device_memory
                                                      llmp_warnings)
  target_link_options(llmp_exl3_rate_screen PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # The EXL3 GEMM's row tiles (shapes 1 to 7 of ExLlamaV3 v1.6.6) timed at
  # each shape's default grid, which calibrates DefaultGemmPlan's row-tile
  # costs (slice D2, docs/experiments/m35-d2-exllamav3/).
  add_executable(llmp_exl3_tile_screen exl3_tile_screen.cc)
  target_link_libraries(llmp_exl3_tile_screen PRIVATE llmp_exl3_kernels llmp_cuda_device_memory
                                                      llmp_warnings)
  target_link_options(llmp_exl3_tile_screen PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # Times every launch plan the generic EXL3 source could take for one
  # product at decode rows (GEMV configurations, GEMM shapes and grids)
  # against today's choice (slice D2f-1c, docs/experiments/m35-d2f1c/).
  add_executable(llmp_exl3_decode_screen exl3_decode_screen.cc)
  target_link_libraries(llmp_exl3_decode_screen PRIVATE llmp_exl3_kernels llmp_cuda_device_memory
                                                          llmp_warnings)
  target_link_options(llmp_exl3_decode_screen PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_exl3_linear_sweep exl3_linear_sweep.cc)
  target_link_libraries(llmp_exl3_linear_sweep PRIVATE llmp_exl3_kernels llmp_cuda_device_memory
                                                         llmp_artifact llmp_warnings)
  target_link_options(llmp_exl3_linear_sweep PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  add_executable(llmp_exl3_w4a_bench exl3_w4a_bench.cc)
  target_link_libraries(llmp_exl3_w4a_bench PRIVATE llmp_decode_kernels llmp_exl3_kernels llmp_cuda_device_memory
                                                    llmp_warnings)
  target_link_options(llmp_exl3_w4a_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # Why host VMM slowed BP-F1's products, and what the alternatives cost:
  # microkernels over each kind of memory, copies between them, and GGML
  # products with each buffer group placed separately
  # (docs/experiments/host-vmm-diagnosis/). Diagnostic, not a gate. Its
  # kernels are the GB10's alone, sm_121a in every profile: the diagnosis
  # is of the GB10's L2, so no discrete target builds them (D-082).
  add_executable(llmp_vmm_diag_bench vmm_diag_bench.cc vmm_diag_kernels.cu)
  target_include_directories(llmp_vmm_diag_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_vmm_diag_bench PRIVATE llmp_ggml_kernels llmp_cuda_device_memory
                                                      llmp_storage llmp_warnings)
  set_target_properties(llmp_vmm_diag_bench PROPERTIES CUDA_ARCHITECTURES
                        "${LLMP_CUDA_KERNEL_ARCHITECTURES}")
  target_link_options(llmp_vmm_diag_bench PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # The runtime wake: from a step's fence to the next step's launch, for
  # each candidate way of waiting, and the runtime's own path on the paged
  # node (docs/experiments/runtime-wake/). Its kernels read the GB10's
  # global timer: sm_121a only, as the host-VMM diagnosis's.
  add_executable(llmp_wake_bench wake_bench.cc wake_bench_kernels.cu)
  target_include_directories(llmp_wake_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_wake_bench PRIVATE llmp_paged_node llmp_warnings)
  set_target_properties(llmp_wake_bench PROPERTIES CUDA_ARCHITECTURES
                        "${LLMP_CUDA_KERNEL_ARCHITECTURES}")
  target_link_options(llmp_wake_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")

  # Dedicated benchmark and qualification harness for Humming (docs/experiments/m35-humming-screen/):
  # Evaluates Humming vs llmpalooza's native baselines (CUTLASS 79d, decode, GGML MXFP4).
  # SM120-family block-scaled MMA: built for the profile's block-scaled
  # targets (D-143), absent from a build without them.
  if(LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES)
    add_executable(llmp_humming_screen humming_screen.cc humming_screen_kernels.cu)
    target_include_directories(llmp_humming_screen PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}"
                               "${PROJECT_SOURCE_DIR}")
    target_include_directories(llmp_humming_screen SYSTEM PRIVATE
                               "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
    target_link_libraries(llmp_humming_screen PRIVATE
                          llmp_humming_headers
                          llmp_ggml_cutlass
                          llmp_ggml_kernels
                          llmp_decode_kernels
                          llmp_decode_selected
                          llmp_reference_kernels
                          llmp_cuda_device_memory
                          llmp_cuda_device_runtime
                          llmp_format
                          llmp_base
                          llmp_warnings)
    set_target_properties(llmp_humming_screen PROPERTIES CUDA_ARCHITECTURES
                          "${LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES}")
    target_compile_options(llmp_humming_screen PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -diag-suppress=177,550>)
    target_link_options(llmp_humming_screen PRIVATE
                        "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")
  endif()

  # R0: sharing immutable state by aliasing its extents' backing into a
  # branch's region, against today's copy (docs/state-block-sharing.md).
  add_executable(llmp_state_alias_bench state_alias_bench.cu)
  target_include_directories(llmp_state_alias_bench SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_state_alias_bench PRIVATE llmp_cuda_device_memory)
endif()

if(LLMP_CUDA)
  add_executable(llmp_prompt_token_bench prompt_token_bench.cc)
  target_link_libraries(llmp_prompt_token_bench PRIVATE llmp_runtime_serving llmp_warnings)
  target_link_options(llmp_prompt_token_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  # The same screen on the shared engine (M3.6's assistant gate); manual, never CTest.
  add_executable(llmp_model_layout_bench model_layout_bench.cc)
  target_link_libraries(llmp_model_layout_bench PRIVATE llmp_runtime_serving llmp_warnings)
  target_link_options(llmp_model_layout_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")
  add_executable(llmp_qwen38_draft_head_bench qwen38_draft_head_bench.cc)
  target_link_libraries(llmp_qwen38_draft_head_bench PRIVATE llmp_runtime_serving llmp_warnings)
  target_link_options(llmp_qwen38_draft_head_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")
  add_executable(llmp_gemma_engine_greedy gemma_engine_greedy.cc)
  target_link_libraries(llmp_gemma_engine_greedy PRIVATE llmp_runtime_serving llmp_warnings)
  target_link_options(llmp_gemma_engine_greedy PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")
  add_executable(llmp_mtp_teacher_forced mtp_teacher_forced.cc)
  target_link_libraries(llmp_mtp_teacher_forced PRIVATE llmp_runtime_serving llmp_warnings)
  target_include_directories(llmp_mtp_teacher_forced PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
  target_link_options(llmp_mtp_teacher_forced PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")
  add_executable(llmp_dflash_teacher_forced dflash_teacher_forced.cc)
  target_link_libraries(llmp_dflash_teacher_forced PRIVATE llmp_runtime_serving llmp_warnings)
  target_include_directories(llmp_dflash_teacher_forced PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
  target_link_options(llmp_dflash_teacher_forced PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  add_executable(llmp_qwen38_quality_diag qwen38_quality_diag.cc)
  target_include_directories(llmp_qwen38_quality_diag SYSTEM PRIVATE
    "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_qwen38_quality_diag PRIVATE llmp_runtime_serving llmp_cuda_device_memory llmp_base llmp_warnings)
  target_link_options(llmp_qwen38_quality_diag PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  # Shared reference-free quality tripwire harness (decode-against-prefill,
  # live-rollout sampler PIT/KS, and poison-on-remap diagnostic) that every
  # served LLM family runs unchanged (docs/experiments/m35-quality-tripwires/).
  add_executable(llmp_quality_tripwire quality_tripwire.cc)
  target_link_libraries(llmp_quality_tripwire PRIVATE llmp_runtime_serving llmp_tripwire_metrics
                                                      llmp_json llmp_base llmp_warnings)
  target_link_options(llmp_quality_tripwire PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  add_executable(llmp_encoder_bench encoder_bench.cc)
  target_include_directories(llmp_encoder_bench PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
  target_link_libraries(llmp_encoder_bench PRIVATE llmp_runtime_serving llmp_chat
                                                   llmp_test_artifact_writer llmp_base llmp_warnings)
  target_link_options(llmp_encoder_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")

  # Multi-row verify-equivalence (KL, max |dlogprob|, mean |dNLL|, argmax) and
  # linear verify cost-curve (plain_ms, c0, c1) qualification tool (M3.9 Wave 4).
  add_executable(llmp_verify_equiv_check verify_equiv_check.cc)
  target_link_libraries(llmp_verify_equiv_check PRIVATE llmp_runtime_serving llmp_json
                                                        llmp_base llmp_warnings)
  target_link_options(llmp_verify_equiv_check PRIVATE
                      "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../lib/llmp")
endif()

if(TARGET llmp_roce)
  add_executable(collective_bench collective_bench.cc sharded_step_kernels.cu)
  target_include_directories(collective_bench PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  set_target_properties(collective_bench PROPERTIES CUDA_ARCHITECTURES "${LLMP_CUDA_KERNEL_ARCHITECTURES}")
  target_link_libraries(collective_bench PRIVATE llmp_kernel_set llmp_step_common llmp_reference_kernels llmp_roce llmp_device_runtime llmp_warnings)
  target_link_options(collective_bench PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/../cublas")
endif()
