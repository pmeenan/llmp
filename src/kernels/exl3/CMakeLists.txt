# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# ExLlamaV3-derived implementations (D-052, D-053; docs/backend-proof.md),
# over the locked ExLlamaV3 subset (third_party/sources.lock.json, component
# `exllamav3`, MIT).
#
#   llmp_exl3          the host checks of every launch (validate.h),
#                        upstream's GEMV choice (upstream_gemv.h), the
#                        launch contract (launch_contract.h) and the locked
#                        headers, for the host constants that size the
#                        kernels' device context (quant/exl3_devctx.cuh).
#                        Every profile.
#   llmp_exl3_kernels  llmpalooza's launchers (launch.h), which replace
#                        upstream's ATen host wrappers and keep
#                        launch_contract.h; the reconstruction GEMM on
#                        cuBLASLt (recon_gemm.h); the linear's paths
#                        (linear.h); and the module's declarations in the
#                        implementation registry (implementations.h). The
#                        kernels themselves are the component's
#                        (llmp_exl3_cuda: upstream's GEMM units and
#                        Llmpalooza's instances of the rest,
#                        llmp_exl3_kernels.h), built as the P0 reference
#                        was. CUDA builds only.
#   llmp_exl3_selected per-operation lowerings for the shared component engine.
add_library(llmp_exl3 STATIC upstream_gemv.cc validate.cc reconstruction_tuning.cc packed_tuning.cc)
target_include_directories(llmp_exl3 PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_exl3 PUBLIC llmp_exl3_headers llmp_execution PRIVATE llmp_warnings)

if(LLMP_CUDA)
  add_library(llmp_exl3_kernels STATIC implementations.cc launch.cc linear.cc mxfp8_recon.cu recon_gemm.cc pointer_table.cu input_conversion.cu)
  set_source_files_properties(mxfp8_recon.cu PROPERTIES COMPILE_OPTIONS
                              "--use_fast_math;--expt-relaxed-constexpr")
  target_include_directories(llmp_exl3_kernels SYSTEM PUBLIC
                             "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}/include")
  target_link_libraries(llmp_exl3_kernels
                        PUBLIC llmp_exl3 llmp_exl3_cuda llmp_device_memory llmp_cublaslt
                               llmp_execution
                        PRIVATE llmp_device_mxfp8 llmp_ggml_cuda llmp_ggml_support llmp_warnings)
  # What each implementation's identity records of the build (D-053): the
  # prepared ExLlamaV3 tree the build used, as the source receipt records
  # it (D-057), the SDK, the target, the kernels' device architectures, the
  # build type and any sanitizers. A missing receipt, entry or digest fails
  # configure: never an identity without the tree.
  get_property(sources GLOBAL PROPERTY LLMP_SOURCES_ENTRIES)
  set(exl3_tree "")
  set(cutlass_tree "")
  set(conversion_ggml_tree "")
  string(JSON count ERROR_VARIABLE error LENGTH "${sources}")
  if(NOT error AND count GREATER 0)
    math(EXPR last "${count} - 1")
    foreach(i RANGE ${last})
      string(JSON id ERROR_VARIABLE error GET "${sources}" ${i} id)
      if(NOT error AND id STREQUAL "ggml")
        string(JSON conversion_ggml_tree ERROR_VARIABLE error GET "${sources}" ${i} source_tree)
      endif()
      if(NOT error AND id STREQUAL "exllamav3")
        string(JSON exl3_tree ERROR_VARIABLE error GET "${sources}" ${i} source_tree)
      endif()
      if(NOT error AND id STREQUAL "cutlass")
        string(JSON cutlass_tree ERROR_VARIABLE error GET "${sources}" ${i} source_tree)
      endif()
    endforeach()
  endif()
  string(LENGTH "${exl3_tree}" length)
  if(NOT length EQUAL 64 OR NOT exl3_tree MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "The source receipt has no ExLlamaV3 tree digest for the registry's identities")
  endif()
  string(LENGTH "${cutlass_tree}" cutlass_tree_length)
  if(NOT cutlass_tree_length EQUAL 64 OR NOT cutlass_tree MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "The source receipt has no CUTLASS tree digest for the grouped MoE's identity")
  endif()
  string(LENGTH "${conversion_ggml_tree}" conversion_tree_length)
  if(NOT conversion_tree_length EQUAL 64 OR NOT conversion_ggml_tree MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "The EXL3 F32 input converter requires the actual GGML source identity")
  endif()
  target_compile_definitions(llmp_exl3_kernels PRIVATE
    "LLMP_EXL3_CONVERSION_GGML_TREE=\"${conversion_ggml_tree}\"")
  string(REPLACE ";" "+" sanitize "${LLMP_SANITIZE}")
  # The kernels' architectures as their target builds them: the profile's
  # CMAKE_CUDA_ARCHITECTURES (patch 0037; D-143).
  get_target_property(architectures llmp_exl3_cuda CUDA_ARCHITECTURES)
  if(NOT architectures)
    message(FATAL_ERROR "llmp_exl3_cuda names no CUDA architectures for the registry's identities")
  endif()
  list(JOIN architectures "," architecture_text)
  set_target_properties(llmp_exl3_kernels PROPERTIES CUDA_ARCHITECTURES "${architectures}")
  set_source_files_properties(implementations.cc PROPERTIES COMPILE_DEFINITIONS
    "LLMP_EXL3_SOURCE_TREE=\"${exl3_tree}\";LLMP_EXL3_SDK=\"${LLMP_SDK_IDENTITY}\";LLMP_EXL3_TARGET=\"${LLMP_TARGET_TRIPLE}\";LLMP_EXL3_CUDA_ARCHITECTURES=\"${architecture_text}\";LLMP_EXL3_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\";LLMP_EXL3_SANITIZE=\"${sanitize}\"")

  # And llmpalooza's own code in the module: every file in this directory,
  # hashed at build time into a generated source (module_digest.cmake), as
  # the GGML module does. A file added here without being listed fails the
  # next configure.
  set(module_files ../device/device_features.cuh ../device/mxfp8_cutlass.cu ../device/mxfp8_cutlass.h ../device/mxfp8_quant.cuh
                   CMakeLists.txt implementations.cc implementations.h launch.cc launch.h
                   launch_contract.h linear.cc linear.h mxfp8_recon.cu mxfp8_recon.h input_conversion.cu input_conversion.h module_digest.cmake pointer_table.cu pointer_table.h grouped_moe.cu grouped_moe.h heavy_moe.cu heavy_moe.h
                   recon_gemm.cc recon_gemm.h reconstruction_tuning.cc reconstruction_tuning.h upstream_gemv.cc upstream_gemv.h validate.cc
                   validate.h packed_tuning.cc packed_tuning.h selected_source.cc selected_source.h)
  file(GLOB present CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
       "${CMAKE_CURRENT_SOURCE_DIR}/[!.]*")
  foreach(name IN LISTS present)
    if(NOT name IN_LIST module_files AND NOT name MATCHES "(^#|~$|\\.orig$|\\.rej$)")
      message(FATAL_ERROR "src/kernels/exl3/${name} is not in module_files, so the "
                          "implementations' identity would not cover it")
    endif()
  endforeach()
  string(JOIN ":" module_names ${module_files})
  set_property(GLOBAL PROPERTY LLMP_EXL3_MODULE_NAMES "${module_names}")
  list(TRANSFORM module_files PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" OUTPUT_VARIABLE module_paths)
  set(module_digest "${CMAKE_CURRENT_BINARY_DIR}/module_digest.cc")
  add_custom_command(
    OUTPUT "${module_digest}"
    COMMAND "${CMAKE_COMMAND}" "-DBASE=${CMAKE_CURRENT_SOURCE_DIR}" "-DNAMES=${module_names}"
            "-DOUTPUT=${module_digest}" -P "${CMAKE_CURRENT_SOURCE_DIR}/module_digest.cmake"
    DEPENDS ${module_paths}
    COMMENT "Hashing the EXL3 module's sources for its implementation identities (D-053)"
    VERBATIM)
  target_sources(llmp_exl3_kernels PRIVATE "${module_digest}")

  # The grouped routed MoE product (grouped_moe.h, slice D2f-2b) and the fused
  # prefill MoE's heavy-expert tier (heavy_moe.h, slice D2f-2e): CUTLASS's
  # sm80 grouped GEMM, built for the kernels' architectures, in units of their
  # own with the flags CUTLASS's headers need.
  add_library(llmp_exl3_grouped STATIC grouped_moe.cu heavy_moe.cu)
  target_include_directories(llmp_exl3_grouped PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(llmp_exl3_grouped PRIVATE llmp_cutlass_headers llmp_execution)
  set_target_properties(llmp_exl3_grouped PROPERTIES CUDA_ARCHITECTURES "${architectures}")
  target_compile_options(llmp_exl3_grouped PRIVATE --expt-relaxed-constexpr)

  # Per-operation adapters to the shared component step engine; no model graph.
  add_library(llmp_exl3_selected STATIC selected_source.cc)
  target_link_libraries(llmp_exl3_selected PUBLIC llmp_exl3_kernels llmp_step_common
                                                 PRIVATE llmp_exl3_grouped llmp_warnings)
  target_compile_definitions(llmp_exl3_selected PRIVATE
    "LLMP_EXL3_CUTLASS_TREE=\"${cutlass_tree}\"")

endif()
