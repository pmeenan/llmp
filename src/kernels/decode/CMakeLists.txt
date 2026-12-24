# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Block decoders under shared product templates (D-108): a decoder per
# encoding and layout (decoders.cuh), the vector, GLU, matrix, grouped and
# rows templates over them (templates.cuh), one CUDA unit per encoding
# (decode_*.cu), the checked host launch (products.h) and the module's
# declarations in the implementation registry (implementations.h). CUDA
# builds only. Device code takes the format geometry from operand.h's
# local copies, which decode_test checks against the format layer.
if(LLMP_CUDA)
  add_library(llmp_decode_kernels STATIC decode_affine.cu decode_affine_bf16.cu
                                         decode_affine_grouped.cu decode_affine_pipe.cu
                                         decode_affine_zp_frac.cu decode_dense.cu decode_fitq_gemv.cu
                                         decode_fitq_mma.cu decode_fitq_moe.cu decode_fitq_rot.cu
                                         decode_fitq_rows.cu decode_fp8_moe.cu decode_iq1.cu decode_iq1_pipe.cu decode_pq2_pipe.cu decode_q8_0.cu decode_nvfp4.cu
                                         decode_mxfp8.cu decode_mixed.cu dequant_gemm.cc products.cc
                                         implementations.cc grouped_binding.cc grouped_route.cu i16_products.cu
                                         nvfp4_w4a8.cu nvfp4_w4a8_fp4.cu sm86_kernels.cu tfq6_moe.cu)
  # The declared-W4A4 input of the NVFP4 integer products (XM8c) computes
  # llmp.nvfp4.gemm.cutlass's activation codes, so it builds with GGML's
  # device flags as that quantization does (kernels/device/nvfp4_quantize.cuh).
  set_source_files_properties(nvfp4_w4a8_fp4.cu PROPERTIES COMPILE_OPTIONS "-use_fast_math")
  target_include_directories(llmp_decode_kernels PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_include_directories(llmp_decode_kernels SYSTEM PRIVATE
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  # The block-FP8 prefill GEMM (fp8_gemm.h, slice FP8P): CUTLASS's SM120
  # blockwise-scaled FP8 GEMM and its input quantization, a unit of its own
  # with device code for sm_121a only (a plan names it only on that device),
  # built with the flags CUTLASS's examples use.
  # fp8_glu.cu (XM4) computes GGML's GLU values as GGML's unary.cu does,
  # with its flags (-use_fast_math), before the same quantization.
  # fp4_gemm.cu and fp4_quant.cu (NV4P): the declared-W4A4 NVFP4 GEMM and its
  # input quantization, the latter with llmp_moe.cu's flags (-use_fast_math)
  # so that its codes and scales are llmp.nvfp4.gemm.cutlass's.
  add_library(llmp_decode_cutlass STATIC fp8_gemm.cu fp8_glu.cu fp4_gemm.cu fp4_quant.cu)
  set_source_files_properties(fp8_glu.cu fp4_quant.cu PROPERTIES COMPILE_OPTIONS "-use_fast_math")
  target_include_directories(llmp_decode_cutlass PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(llmp_decode_cutlass PRIVATE llmp_cutlass_headers)
  if(LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES)
    set_target_properties(llmp_decode_cutlass PROPERTIES
                          CUDA_ARCHITECTURES "${LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES}")
  else()
    # Narrow build without SM120-family archs: compile stubs only.
    set_target_properties(llmp_decode_cutlass PROPERTIES
                          CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  target_compile_options(llmp_decode_cutlass PRIVATE --expt-relaxed-constexpr
                                                     --diag-suppress=20012)
  target_link_libraries(llmp_decode_kernels PUBLIC llmp_execution llmp_format llmp_ir
                                            PRIVATE llmp_step_common llmp_warnings llmp_cublas
                                                    llmp_cublaslt llmp_decode_cutlass)
  # Only the packed IQ decoder TU reads ggml-common.h's MIT grid table.
  # Its include directory belongs to the prepared, validated component.
  get_target_property(ggml_project_dir llmp_ggml_base SOURCE_DIR)
  target_include_directories(llmp_decode_kernels SYSTEM PRIVATE
    "${ggml_project_dir}/../ggml/src")
  get_property(sources GLOBAL PROPERTY LLMP_SOURCES_ENTRIES)
  set(ggml_tree "")
  string(JSON count LENGTH "${sources}")
  if(count GREATER 0)
    math(EXPR last "${count} - 1")
    foreach(i RANGE ${last})
      string(JSON id GET "${sources}" ${i} id)
      if(id STREQUAL "ggml")
        string(JSON ggml_tree GET "${sources}" ${i} source_tree)
      endif()
    endforeach()
  endif()
  string(LENGTH "${ggml_tree}" tree_length)
  if(NOT tree_length EQUAL 64 OR NOT ggml_tree MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "The source receipt has no GGML tree for decode identities")
  endif()
  # Universal GPU-agnostic CUDA architectures (or narrow dev override, D-143).
  set_target_properties(llmp_decode_kernels PROPERTIES
                        CUDA_ARCHITECTURES "${LLMP_CUDA_KERNEL_ARCHITECTURES}")

  # What each implementation's identity records of the build (D-053).
  string(REPLACE ";" "+" sanitize "${LLMP_SANITIZE}")
  get_target_property(architectures llmp_decode_kernels CUDA_ARCHITECTURES)
  list(JOIN architectures "," architecture_text)
  list(JOIN LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES "," cutlass_architecture_text)
  set_source_files_properties(implementations.cc PROPERTIES COMPILE_DEFINITIONS
    "LLMP_DECODE_GGML_TREE=\"${ggml_tree}\";LLMP_DECODE_SDK=\"${LLMP_SDK_IDENTITY}\";LLMP_DECODE_TARGET=\"${LLMP_TARGET_TRIPLE}\";LLMP_DECODE_CUDA_ARCHITECTURES=\"${architecture_text}\";LLMP_BLOCK_SCALED_MMA_ARCHITECTURES=\"${cutlass_architecture_text}\";LLMP_DECODE_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\";LLMP_DECODE_SANITIZE=\"${sanitize}\"")

  # And llmpalooza's own code in the module: every file in this directory,
  # hashed at build time into a generated source (module_digest.cmake). A
  # file added here without being listed fails the next configure.
  set(module_files CMakeLists.txt affine_tiles.h decode_affine.cu decode_affine_bf16.cu
                   decode_affine_common.cuh decode_affine_grouped.cu decode_affine_pipe.cu
                   decode_affine_zp_frac.cu decode_dense.cu decode_fitq.h decode_fitq_gemv.cu decode_fitq_math.cuh decode_fitq_mma.cu decode_fitq_moe.cu decode_fitq_rot.cu decode_fitq_rows.cu decode_fp8_moe.cu decode_fp8_moe.h decode_iq1.cu decode_iq1_pipe.cu decode_pq2_pipe.cu decode_mixed.cu decode_mxfp8.cu decode_nvfp4.cu
                   decode_q8_0.cu decoders.cuh dequant_gemm.cc fp4_gemm.cu fp4_gemm.h fp4_quant.cu fp8_gemm.cu fp8_gemm.h fp8_glu.cu ../device/cuda_smem_cache.cuh ../device/device_features.cuh ../device/float_formats.cuh grouped_binding.cc grouped_binding.h grouped_route.cu grouped_route.h implementations.cc implementations.h launch.h
                   i16_products.h i16_products.cu module_digest.cmake nvfp4_w4a8.cu nvfp4_w4a8.h nvfp4_w4a8_fp4.cu nvfp4_w4a8_fp4.h ../device/nvfp4_quantize.cuh operand.h product_rows.h products.cc products.h selected_grouped.cc selected_grouped.h selected_products.cc selected_products.h selected_i16.cc selected_i16.h selected_fp8_rows.cc selected_fp8_rows.h selected_weight.h selected_rows.cc selected_rows.h selected_source.cc selected_source.h selected_tfq6.cc selected_tfq6.h sm86_kernels.cu sm86_kernels.h templates.cuh tfq6_common.cuh tfq6_moe.h tfq6_moe.cu)
  file(GLOB present CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
       "${CMAKE_CURRENT_SOURCE_DIR}/[!.]*")
  foreach(name IN LISTS present)
    if(NOT name IN_LIST module_files AND NOT name MATCHES "(^#|~$|\\.orig$|\\.rej$)")
      message(FATAL_ERROR "src/kernels/decode/${name} is not in module_files, so the "
                          "implementations' identity would not cover it")
    endif()
  endforeach()
  string(JOIN ":" module_names ${module_files})
  set_property(GLOBAL PROPERTY LLMP_DECODE_MODULE_NAMES "${module_names}")
  list(TRANSFORM module_files PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" OUTPUT_VARIABLE module_paths)
  set(module_digest "${CMAKE_CURRENT_BINARY_DIR}/module_digest.cc")
  add_custom_command(
    OUTPUT "${module_digest}"
    COMMAND "${CMAKE_COMMAND}" "-DBASE=${CMAKE_CURRENT_SOURCE_DIR}" "-DNAMES=${module_names}"
            "-DOUTPUT=${module_digest}" -P "${CMAKE_CURRENT_SOURCE_DIR}/module_digest.cmake"
    DEPENDS ${module_paths}
    COMMENT "Hashing the decode module's sources for its implementation identities (D-053)"
    VERBATIM)
  target_sources(llmp_decode_kernels PRIVATE "${module_digest}")
  # One optional operation source for the ordinary shared ordered program.
  add_library(llmp_decode_selected STATIC selected_rows.cc selected_grouped.cc selected_products.cc selected_i16.cc selected_fp8_rows.cc selected_source.cc selected_tfq6.cc)
  target_link_libraries(llmp_decode_selected PUBLIC llmp_decode_kernels llmp_step_common
                                               PRIVATE llmp_device_runtime llmp_warnings)
endif()
