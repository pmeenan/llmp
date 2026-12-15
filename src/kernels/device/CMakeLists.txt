# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Shared device-layer kernels and CUTLASS block-scaled MXFP8 products, usable
# by both the GGML and EXL3 kernel modules without cross-module coupling.

if(LLMP_CUDA)
  set(cutlass_architectures ${LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES})
  add_library(llmp_device_mxfp8 STATIC mxfp8_cutlass.cu)
  target_include_directories(llmp_device_mxfp8 PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(llmp_device_mxfp8 PRIVATE llmp_cutlass_headers)
  if(cutlass_architectures)
    set_target_properties(llmp_device_mxfp8 PROPERTIES CUDA_ARCHITECTURES "${cutlass_architectures}")
  else()
    # Narrow build without SM120-family archs: compile stubs only.
    set_target_properties(llmp_device_mxfp8 PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  list(JOIN cutlass_architectures "," cutlass_architecture_text)
  target_compile_definitions(
      llmp_device_mxfp8 PRIVATE
      "LLMP_DEVICE_MXFP8_CUDA_ARCHITECTURES=\"${cutlass_architecture_text}\"")
  # 20012: __host__ __device__ on a defaulted constructor, which CUTLASS's
  # SM100 tile scheduler declares.
  target_compile_options(llmp_device_mxfp8 PRIVATE --expt-relaxed-constexpr
                                                   --diag-suppress=20012)
endif()
