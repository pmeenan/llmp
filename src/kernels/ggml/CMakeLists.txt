# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# GGML-derived implementations (D-053; docs/backend-proof.md), over the
# locked GGML subset (third_party/sources.lock.json, component `ggml`).
#
#   llmp_ggml_tensors  GGML tensor descriptors over llmpalooza memory
#                        (tensors.h), the implementations' operand checks
#                        (validate.h), upstream's fusion gates (fusion.h),
#                        lowered step planning (plan_step.h), the module's
#                        capabilities (capabilities.h) and the lowering of planned IR
#                        (capabilities.h) and the lowering of planned IR
#                        steps (lower.h). Every profile.
#   llmp_ggml_kernels  the K-C launch context (launch.h), llmpalooza's cuBLAS
#                        handle (cublas.h), the operation implementations
#                        (ops.h, mul_mat_cublas.cu, fattn.cu) and llmpalooza's definitions
#                        of the ggml-cuda.cu symbols GGML's launchers use
#                        (ggml_support.cu), and the module's declarations
#                        in the implementation registry
#                        (implementations.h), the executor of planned
#                        graphs (executor.h), and the module as a kernel
#                        source of planned steps (step_program.h). CUDA
#                        builds only.
#                        The M3 models' operations add their checks
#                        (validate_ext.h) here and their implementations
#                        (ops_ext.h: ops_ext.cu, mul_mat_q.cu, mmvq_rows.cu,
#                        fattn_mma*.cu)
#                        to llmp_ggml_kernels.
# The device architectures the module's kernels build for: sm_121a as
# GGML's own units build (third_party/patches/ggml/0002) and the profile's
# discrete GPUs (D-082); a CPU build plans for the native profile's GB10,
# the device its planning tests model (capabilities.h CompiledFor).

if(LLMP_CUDA)
  set(architectures ${LLMP_CUDA_KERNEL_ARCHITECTURES})
  set(cutlass_architectures ${LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES})
else()
  set(architectures 121a-real)
  set(cutlass_architectures 121a-real)
endif()
list(JOIN architectures "," architecture_text)
list(JOIN cutlass_architectures "," cutlass_architecture_text)
add_library(llmp_ggml_tensors STATIC float_route.cc fusion.cc llmp_ops.cc
                                       tensors.cc validate.cc
                                       validate_ext.cc)
target_include_directories(llmp_ggml_tensors PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_sources(llmp_ggml_tensors PRIVATE weighted_reduce.cc topk_moe.cc)
target_sources(llmp_ggml_tensors PRIVATE topk_moe_fusion.cc graph_read_index.cc)
target_sources(llmp_ggml_tensors PRIVATE qhead.cc conv2d_tiled.cc attention_f32.cc)
target_sources(llmp_ggml_tensors PRIVATE hc_norm.cc sinkhorn_corridor.cc)
target_sources(llmp_ggml_tensors PRIVATE outa.cc)
target_sources(llmp_ggml_tensors PRIVATE norm_fused.cc set_rows_group.cc)
target_sources(llmp_ggml_tensors PRIVATE fattn_owner.cc fattn_owner_common.cc)
target_sources(llmp_ggml_tensors PRIVATE kv_quant.cc kv_fp8.cc)
# The module's capabilities (capabilities.h) and the lowering of planned IR
# steps onto GGML graphs (lower.h).
target_sources(llmp_ggml_tensors PRIVATE collective.cc capabilities.cc lower.cc history_bounds.cc)
set_source_files_properties(capabilities.cc PROPERTIES COMPILE_DEFINITIONS
  "LLMP_GGML_CUDA_ARCHITECTURES=\"${architecture_text}\";LLMP_BLOCK_SCALED_MMA_ARCHITECTURES=\"${cutlass_architecture_text}\"")
target_link_libraries(llmp_ggml_tensors PUBLIC llmp_base llmp_ggml_base llmp_execution
                                                 llmp_model llmp_planner llmp_components
                                                 llmp_step_common
                                          # cutlass/version.h only (llmp_ops.cc pins the
                                          # version the CUTLASS expert layout was written
                                          # against), in every profile
                                          PRIVATE llmp_cutlass_headers llmp_warnings)

if(LLMP_CUDA)
  # Reuse the already locked MIT im2col TU with the existing upstream target's
  # exact flags/architectures. SOURCE_DIR belongs to the validated prepared
  # GGML component; this file is part of the module's build identity below.
  get_target_property(ggml_project_dir llmp_ggml_cuda SOURCE_DIR)
  target_sources(llmp_ggml_cuda PRIVATE
    "${ggml_project_dir}/../ggml/src/ggml-cuda/im2col.cu"
    # The media ops' zero and reflection padding (ggml.pad, ggml.pad_reflect_1d; I1).
    "${ggml_project_dir}/../ggml/src/ggml-cuda/pad.cu"
    "${ggml_project_dir}/../ggml/src/ggml-cuda/pad_reflect_1d.cu"
    # The routed experts' bias rows (ggml.add_id; F4, gpt-oss's expert biases).
    "${ggml_project_dir}/../ggml/src/ggml-cuda/add-id.cu")
  # cuBLAS, the SDK's pinned shared library, linked dynamically (D-076):
  # binaries record libcublas.so.13 and libcublasLt.so.13, which
  # libcublas.so.13 finds beside itself (GNU ld on the Spark looks for it
  # when linking). The package ships
  # neither until a packaged binary links them; tests find them in
  # build/<preset>/cublas (llmp_gpu_gtest), hard links to the SDK's.
  set(cublas_dir "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/lib")
  add_library(llmp_cublas SHARED IMPORTED GLOBAL)
  set_target_properties(llmp_cublas PROPERTIES IMPORTED_LOCATION "${cublas_dir}/libcublas.so"
                                                 IMPORTED_SONAME libcublas.so.13)
  target_link_options(llmp_cublas INTERFACE "LINKER:-rpath-link,${cublas_dir}")
  # cuBLASLt too, whose version the handle checks (cublas.h).
  add_library(llmp_cublaslt SHARED IMPORTED GLOBAL)
  set_target_properties(llmp_cublaslt PROPERTIES IMPORTED_LOCATION "${cublas_dir}/libcublasLt.so"
                                                   IMPORTED_SONAME libcublasLt.so.13)
  file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/cublas")
  foreach(library IN ITEMS libcublas.so.13 libcublasLt.so.13)
    file(REAL_PATH "${cublas_dir}/${library}" resolved)
    file(CREATE_LINK "${resolved}" "${PROJECT_BINARY_DIR}/cublas/${library}" COPY_ON_ERROR)
  endforeach()

  # GGML's launchers and the standalone EXL3 input converter both use these
  # llmp-owned CUDA support symbols. Keep their owner below either execution
  # module, without pulling GGML's EXL3-selected dependency back into EXL3.
  add_library(llmp_ggml_support STATIC ggml_support.cu)
  get_target_property(ggml_support_includes llmp_ggml_cuda INTERFACE_INCLUDE_DIRECTORIES)
  get_target_property(ggml_support_definitions llmp_ggml_cuda INTERFACE_COMPILE_DEFINITIONS)
  target_include_directories(llmp_ggml_support PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_include_directories(llmp_ggml_support SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include"
                             ${ggml_support_includes})
  target_compile_definitions(llmp_ggml_support PRIVATE ${ggml_support_definitions})
  # Only GGML's common declarations/base are needed by this owner. Linking its
  # CUDA launcher archive here would put the support archive before the calls
  # that reference it in standalone consumers' static link order.
  target_link_libraries(llmp_ggml_support PRIVATE llmp_ggml_base llmp_base llmp_cublas
                                                 llmp_cuda_device_memory llmp_warnings)
  set_target_properties(llmp_ggml_support PROPERTIES CUDA_ARCHITECTURES "${architectures}")

  add_library(llmp_ggml_objects OBJECT conv2d_tiled.cu attention_f32.cu l2_prefetch.cu launch.cu ops.cu mul_mat_cublas.cu
                                         fattn.cu ops_ext.cu mul_mat_q.cu mul_mat_q2_d2r.cu hca_tokentile.cu mmvq_rows.cu fattn_mma.cu
                                         fattn_mma_common.cu fattn_mma_d128.cu fattn_mma_d192.cu fattn_mma_d256_gqa2.cu fattn_mma_d256.cu fattn_mma_d512.cu fattn_mma_d512_q16.cu fattn_mma_group4.cu fattn_mma_mla.cu fattn_mla_decode.cu mla_kv_prep.cu
                                         llmp_ops.cu llmp_ops_blockmix.cu llmp_ops_conv.cu
                                         llmp_fused.cu llmp_fused_gdn.cu llmp_fused_norm.cu llmp_fused_elem.cu
                                         llmp_moe.cu vecq.cu mqa_fast.cu mqa_sparse.cu
                                         qsa_sparse.cu gdn_chunked.cu kda.cu ssm_chunked.cu
                                         cublas.cc executor.cc implementations.cc
                                         step_program.cc)
  target_include_directories(llmp_ggml_objects PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_sources(llmp_ggml_objects PRIVATE ds4_product_raw.cu ds4_attention.cu)
  target_sources(llmp_ggml_objects PRIVATE weighted_reduce.cu topk_moe.cu)
  target_sources(llmp_ggml_objects PRIVATE qhead.cu)
  target_sources(llmp_ggml_objects PRIVATE collective.cu media_ops.cu)
  target_sources(llmp_ggml_objects PRIVATE hc_norm.cu hc_sinkhorn.cu engram_gate.cu sinkhorn.cu sinkhorn_corridor.cu)
  target_sources(llmp_ggml_objects PRIVATE mul_mat_q_glu.cu mxfp4_mxfp8_mma.cu q4k_q80_int8_mma.cu q5k_q6k_int8_mma.cu q2k_q3k_int8_mma.cu iq4_int8_mma.cu nvfp4_grouped_mma.cu)
  target_sources(llmp_ggml_objects PRIVATE outa.cu)
  target_sources(llmp_ggml_objects PRIVATE norm_fused.cu fattn_owner.cu fattn_owner_common.cu set_rows_group.cu)
  # XM2's FA2-class prefill attention: the glue here, its kernels (a port of
  # FlashAttention-2's forward, CuTe from CUTLASS) a unit of their own.
  target_sources(llmp_ggml_objects PRIVATE fa2_prefill.cu biased_attn.cu stateless_attn.cu)
  # Block-quantized KV caches (kv_quant.h): the quantized vector attention
  # and the quantizing cache stores.
  target_sources(llmp_ggml_objects PRIVATE fattn_vec_quant.cu kv_quant_store.cu kv_quant_rope.cu kv_fp8.cu)
  # Multi-stream wide residuals, rectangular Householder-N GDP, and DSA sparse MQA kernels.
  target_sources(llmp_ggml_objects PRIVATE wide_residual.cu gdp_householder.cu dsa_ops.cu)
  target_include_directories(llmp_ggml_objects SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  # CUTLASS's NVFP4 grouped GEMM for the routed experts (moe_cutlass.h) and
  # its MXFP8 GEMM for Qwen3.8's dense products (mxfp8_cutlass.h) and the
  # dense NVFP4 W4A4 GEMM (nvfp4_cutlass.h): units of
  # their own, device code for sm_121a only (the SM120 block-scaled kernels
  # build for no other target; a plan names them only on that device), with
  # the flags CUTLASS's examples build with.
  add_library(llmp_ggml_cutlass STATIC moe_cutlass.cu nvfp4_cutlass.cu)
  target_include_directories(llmp_ggml_cutlass PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(llmp_ggml_cutlass PUBLIC llmp_device_mxfp8 PRIVATE llmp_cutlass_headers)
  if(cutlass_architectures)
    set_target_properties(llmp_ggml_cutlass PROPERTIES CUDA_ARCHITECTURES "${cutlass_architectures}")
  else()
    # Narrow build without SM120-family archs: compile stubs only.
    set_target_properties(llmp_ggml_cutlass PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  # 20012: __host__ __device__ on a defaulted constructor, which CUTLASS's
  # SM100 tile scheduler declares.
  target_compile_options(llmp_ggml_cutlass PRIVATE --expt-relaxed-constexpr
                                                     --diag-suppress=20012)
  add_library(llmp_ggml_fa2 STATIC fa2_prefill_kernels.cu)
  target_include_directories(llmp_ggml_fa2 PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(llmp_ggml_fa2 PRIVATE llmp_cutlass_headers)
  set_target_properties(llmp_ggml_fa2 PROPERTIES CUDA_ARCHITECTURES "${architectures}"
                                                 CUDA_STANDARD 20)
  # FA2's own device flags (vllm-project/flash-attention CMakeLists.txt
  # VLLM_FA_GPU_FLAGS): --use_fast_math maps the softmax's exp2f to the bare
  # MUFU.EX2 the kernel was tuned with (XM2b).
  target_compile_options(llmp_ggml_fa2 PRIVATE --expt-relaxed-constexpr --use_fast_math)
  target_link_libraries(llmp_ggml_objects
                        PUBLIC llmp_ggml_tensors llmp_ggml_cuda llmp_ggml_support llmp_device_memory
                               llmp_cublas llmp_cublaslt llmp_execution llmp_ds4_d2r llmp_ds4_hca
                        # the NVIDIA driver, for ggml_support.cu's device queries
                        PRIVATE llmp_cuda_device_memory llmp_device_runtime llmp_warnings
                                llmp_ggml_cutlass llmp_ggml_fa2)
  set_target_properties(llmp_ggml_objects PROPERTIES CUDA_ARCHITECTURES "${architectures}")
  # What each implementation's identity records of the build (D-053): the
  # prepared GGML tree the build used, as the source receipt records it
  # (D-057), the SDK, the target, the device architectures, the build type
  # (NDEBUG, and with it GGML's device asserts) and any sanitizers.
  # A missing receipt, entry or digest fails configure: never an identity
  # without the tree.
  # The CUTLASS tree likewise, for the grouped GEMM's identity.
  get_property(sources GLOBAL PROPERTY LLMP_SOURCES_ENTRIES)
  set(ggml_tree "")
  set(cutlass_tree "")
  set(ds4_tree "")
  string(JSON count ERROR_VARIABLE error LENGTH "${sources}")
  if(NOT error AND count GREATER 0)
    # foreach(RANGE -1) would still run, for 0 and -1.
    math(EXPR last "${count} - 1")
    foreach(i RANGE ${last})
      string(JSON id ERROR_VARIABLE error GET "${sources}" ${i} id)
      if(NOT error AND id STREQUAL "ggml")
        string(JSON ggml_tree ERROR_VARIABLE error GET "${sources}" ${i} source_tree)
      elseif(NOT error AND id STREQUAL "cutlass")
        string(JSON cutlass_tree ERROR_VARIABLE error GET "${sources}" ${i} source_tree)
      elseif(NOT error AND id STREQUAL "ds4")
        string(JSON ds4_tree ERROR_VARIABLE error GET "${sources}" ${i} source_tree)
      endif()
    endforeach()
  endif()
  foreach(tree IN ITEMS ggml_tree cutlass_tree ds4_tree)
    string(LENGTH "${${tree}}" length)
    if(NOT length EQUAL 64 OR NOT ${tree} MATCHES "^[0-9a-f]+$")
      message(FATAL_ERROR "The source receipt has no ${tree} digest for the registry's identities")
    endif()
  endforeach()
  string(REPLACE ";" "+" sanitize "${LLMP_SANITIZE}")
  set_source_files_properties(implementations.cc PROPERTIES COMPILE_DEFINITIONS
    "LLMP_GGML_SOURCE_TREE=\"${ggml_tree}\";LLMP_CUTLASS_SOURCE_TREE=\"${cutlass_tree}\";LLMP_DS4_SOURCE_TREE=\"${ds4_tree}\";LLMP_GGML_SDK=\"${LLMP_SDK_IDENTITY}\";LLMP_GGML_TARGET=\"${LLMP_TARGET_TRIPLE}\";LLMP_GGML_CUDA_ARCHITECTURES=\"${architecture_text}\";LLMP_GGML_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\";LLMP_GGML_SANITIZE=\"${sanitize}\"")

  # And llmpalooza's own code in the module: every file in this directory, whose
  # digest a build-time command writes into a generated source
  # (module_digest.cmake). Editing any of them regenerates and recompiles
  # only that source. A file added here without being listed fails the next
  # build's configure (CONFIGURE_DEPENDS), so none escapes the identity;
  # editors' hidden, backup and autosave files (.x, x~, #x#, x.orig, x.rej)
  # are not sources and are skipped (as in ggml_module_digest_test.cmake).
  set(module_files measured_ranks.h ../device/cuda_smem_cache.cuh ../device/device_features.cuh ../device/float_formats.cuh ../device/mxfp8_cutlass.cu ../device/mxfp8_cutlass.h ../device/mxfp8_quant.cuh float_route.cc float_route.h CMakeLists.txt capabilities.cc capabilities.h recipe_entries.inc lower.cc lower.h history_bounds.cc step_program.cc
                   step_program.h cublas.cc cublas.h vecq.cu vecq.h rope_scaled.cuh binary_shift.h mqa_fast.cu mqa_sparse.cu
                   weighted_reduce.h weighted_reduce.cc weighted_reduce.cu
                   topk_moe.h topk_moe.cc topk_moe.cu
                   graph_read_index.h graph_read_index.cc topk_moe_fusion.h topk_moe_fusion.cc
                   qhead.h qhead.cc qhead.cu
                   collective.h collective.cc collective.cu media_ops.cu
                   hc_norm.h hc_norm.cc hc_norm.cu sinkhorn.h sinkhorn.cu sinkhorn_corridor.h sinkhorn_corridor.cc sinkhorn_corridor.cu
                   mul_mat_q_glu.cuh mul_mat_q_glu.cu mxfp4_mxfp8_mma.cuh mxfp4_mxfp8_mma.cu q4k_q80_int8_mma.cuh q4k_q80_int8_mma_common.cuh q4k_q80_int8_mma.cu q5k_q6k_int8_mma.cu q2k_q3k_int8_mma.cu iq4_int8_mma.cu
                   outa.h outa.cc outa.cu
                   norm_fused.h norm_fused.cc norm_fused.cu
                   set_rows_group.h set_rows_group.cc set_rows_group.cu
                   kv_quant.h kv_quant.cc kv_quant.cuh kv_quant_store.cu kv_quant_rope.cu
                   kv_fp8.h kv_fp8.cc kv_fp8.cu
                   wide_residual.h wide_residual.cu gdp_householder.h gdp_householder.cu
                   dsa_ops.h dsa_ops.cu
                   fattn_vec_plan.h fattn_vec_quant.cu
                   ds4_attention.h ds4_attention.cu
                   ds4_attention_core.cuh ds4_attention_core.json
                   ds4_attention_core.json.license
                   ds4_product_raw.h ds4_product_raw.cu
                   ds4_product_original.cuh
                   ds4_product_source.json ds4_product_source.json.license
                   hca_tokentile.cu
                   hc_sinkhorn.h hc_sinkhorn.cu engram_gate.h engram_gate.cu
                   executor.cc
                   executor.h fattn.cu fattn_mma.cu
                   fattn_mma.h fattn_mma_common.cu fattn_mma_d128.cu fattn_mma_d192.cu fattn_mma_d256_gqa2.cu fattn_mma_d256.cu fattn_mma_d512.cu fattn_mma_d512_q16.cu fattn_mma_group4.cu fattn_mma_mla.cu fattn_mla_decode.h fattn_mla_decode.cu mla_kv_prep.cu fattn_mma_q16.cuh
                   fattn_mma_shape.cuh fattn_mma_shape_body.cuh fattn_owner.h fattn_owner.cc fattn_owner.cu fattn_owner_common.h fattn_owner_common.cc fattn_owner_common.cu fattn_owner_kernel.cuh fattn_owner_partial_kernel.cuh fattn_owner_range.cuh fusion.cc
                   fusion.h ggml_support.cu ggml_support.h plan_step.h implementations.cc legacy_row_geometry.h
                   implementations.h llmp_fused.cu llmp_fused_common.cuh llmp_fused_gdn.cu llmp_fused_norm.cu llmp_fused_elem.cu gdn_chunked.cu kda.cu ssm_chunked.cu llmp_moe.cu llmp_ops.cc llmp_ops.cu llmp_ops_common.cuh llmp_ops_blockmix.cu llmp_ops_conv.cu
                   llmp_ops.h rounded_index_score.h l2_prefetch.h l2_prefetch.cu launch.cu launch.h scratch_stack.h
                   mmvq_rows.cu module_digest.cmake imrope_section.cuh rms_norm_order.cuh moe_cutlass.cu moe_cutlass.h moe_layout.h
                   nvfp4_grouped_mma.cuh nvfp4_grouped_mma.cu
                   mxfp8_cutlass.h mxfp8_quant.cuh nvfp4_cutlass.cu nvfp4_cutlass.h
                   conv2d_tiled.h conv2d_tiled.cc conv2d_tiled.cu mul_mat_cublas_internal.h
                   attention_f32.h attention_f32.cc attention_f32.cu
                   mul_mat_cublas.cu mul_mat_q.cu mul_mat_q2_d2r.cu ops.cu ops.h ops_ext.cu qsa_sparse.cu
                   ops_ext.h
                   tensors.cc tensors.h validate.cc validate.h validate_ext.cc validate_ext.h
                   validate_util.h shared_q8.h
                   fa2_prefill.h fa2_prefill.cu fa2_prefill_kernels.cu biased_attn.cu stateless_attn.cu fa2_kernel_traits.h fa2_utils.h
                   fa2_softmax.h fa2_mask.h fa2_namespace_config.h fa2_source.json fa2_source.json.license)
  file(GLOB present CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
       "${CMAKE_CURRENT_SOURCE_DIR}/[!.]*")
  foreach(name IN LISTS present)
    if(NOT name IN_LIST module_files AND NOT name MATCHES "(^#|~$|\\.orig$|\\.rej$)")
      message(FATAL_ERROR "src/kernels/ggml/${name} is not in module_files, so the "
                          "implementations' identity would not cover it")
    endif()
  endforeach()
  string(JOIN ":" module_names ${module_files})
  set_property(GLOBAL PROPERTY LLMP_GGML_MODULE_NAMES "${module_names}")
  list(TRANSFORM module_files PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" OUTPUT_VARIABLE module_paths)
  set(module_digest "${CMAKE_CURRENT_BINARY_DIR}/module_digest.cc")
  add_custom_command(
    OUTPUT "${module_digest}"
    COMMAND "${CMAKE_COMMAND}" "-DBASE=${CMAKE_CURRENT_SOURCE_DIR}" "-DNAMES=${module_names}"
            "-DOUTPUT=${module_digest}" -P "${CMAKE_CURRENT_SOURCE_DIR}/module_digest.cmake"
    DEPENDS ${module_paths}
    COMMENT "Hashing the GGML module's sources for its implementation identities (D-053)"
    VERBATIM)
  # The copy of upstream's cuBLAS path builds with the FP16 bridge's device
  # flag, as GGML's own files do (third_party/patches/ggml/0002), so that its
  # kernel's SASS compares with the bridge's. (NVCC's -O sets only the host
  # optimization level; device code is always -O3.)
  set_source_files_properties(mul_mat_cublas.cu PROPERTIES COMPILE_OPTIONS "-use_fast_math")
  # The vector flash-attention instance (fattn.cu) likewise, with the rest
  # of GGML's flags for its files, as GGML's own instance unit
  # (template-instances/fattn-vec-instance-f16-f16.cu) builds in the bridge.
  set_source_files_properties(fattn.cu PROPERTIES COMPILE_OPTIONS
                              "-use_fast_math;-extended-lambda")
  # Its quantized cases likewise, as GGML's own instance units build
  # (template-instances/fattn-vec-instance-q8_0-q8_0.cu and -q4_0-q4_0.cu);
  # and the fused RoPE quantizing store, whose rotation must compute as
  # rope.cu's does. The plain and grouped quantizing stores
  # (kv_quant_store.cu) keep the project's flags: their quantization is the
  # reference's, IEEE step by step (kv_quant.cuh).
  set_source_files_properties(fattn_vec_quant.cu kv_quant_rope.cu PROPERTIES COMPILE_OPTIONS
                              "-use_fast_math;-extended-lambda")
  # The units holding original ds4 numerical code (the output-A core and the
  # F16-Q copy of the token-tile HCA core) keep the pinned original CUDA
  # flags, as the locked ds4 targets do.
  set_source_files_properties(ds4_product_raw.cu PROPERTIES COMPILE_OPTIONS
                              "-O3;--use_fast_math;-lineinfo;-extended-lambda")
  set_source_files_properties(ds4_attention.cu PROPERTIES COMPILE_OPTIONS
                              "-O3;--use_fast_math;-lineinfo")
  # The M3 units that compile or launch GGML's kernels take GGML's device
  # flags too, as GGML's own files and instance units build
  # (third_party/patches/ggml/0002): the tensor-core flash-attention
  # instances and the sparse gather, the quantized products' host code, and
  # the other launchers' wrappers. Llmpalooza's fusions of GGML nodes
  # (llmp_fused*.cu) build with the same flags, so that their arithmetic
  # compiles as the nodes' does.
  set_source_files_properties(fattn_owner.cu fattn_owner_common.cu fattn_mma.cu fattn_mma_common.cu fattn_mma_d128.cu fattn_mma_d192.cu fattn_mma_d256_gqa2.cu fattn_mma_d256.cu fattn_mma_d512.cu fattn_mma_d512_q16.cu fattn_mma_group4.cu fattn_mma_mla.cu fattn_mla_decode.cu
                              mul_mat_q.cu mul_mat_q_glu.cu mxfp4_mxfp8_mma.cu q4k_q80_int8_mma.cu q5k_q6k_int8_mma.cu q2k_q3k_int8_mma.cu iq4_int8_mma.cu nvfp4_grouped_mma.cu mul_mat_q2_d2r.cu mmvq_rows.cu ops_ext.cu llmp_fused.cu llmp_fused_gdn.cu llmp_fused_norm.cu llmp_fused_elem.cu gdn_chunked.cu kda.cu ssm_chunked.cu llmp_moe.cu
                              vecq.cu mqa_fast.cu mqa_sparse.cu weighted_reduce.cu topk_moe.cu qhead.cu outa.cu hc_norm.cu sinkhorn.cu sinkhorn_corridor.cu PROPERTIES COMPILE_OPTIONS
                              "-use_fast_math;-extended-lambda")

  add_library(llmp_ggml_kernels STATIC)
  target_sources(llmp_ggml_kernels PRIVATE "${module_digest}")
  set_target_properties(llmp_ggml_kernels PROPERTIES CUDA_ARCHITECTURES "${architectures}")
  target_link_libraries(llmp_ggml_kernels PUBLIC llmp_ggml_objects)
endif()
