// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// llmp.gemm.bf16_lt's pinned cuBLASLt algorithms (mul_mat_cublas.cu
// kGb10LtPins, the Qwen-Image pipeline's products at 1,024²) on a GB10
// (label `gpu`): every pin builds and passes cublasLtMatmulAlgoCheck under
// this process's cuBLASLt, for BF16 and F32 output, within the cuBLAS
// workspace the runtime lends. A pin that a cuBLAS update refuses, or a
// version check that no longer matches the build's (D5, D-131), would
// otherwise send those products to cublasGemmEx without a word.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <string>

#include "kernels/ggml/cublas.h"
#include "kernels/ggml/mul_mat_cublas_internal.h"

namespace {

namespace kg = llmp::kernels::ggml;

TEST(GgmlPinnedLtGpuTest, EveryGb10PinBuildsUnderThisCublasLt) {
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
  if (prop.major != 12 || prop.minor != 1 || prop.multiProcessorCount != 48) {
    GTEST_SKIP() << "the pins are the GB10's (sm_121, 48 SMs)";
  }
  const auto workspace = kg::CublasHandle::UpstreamWorkspace(prop.major * 100 + prop.minor * 10);
  const auto shapes = kg::internal::PinnedBf16GemmShapes();
  ASSERT_EQ(shapes.size(), 12U);
  for (const auto& shape : shapes) {
    for (const bool bf16_out : {true, false}) {
      SCOPED_TRACE(std::to_string(shape.columns) + "x" + std::to_string(shape.outputs) + "x" +
                   std::to_string(shape.inputs) + (bf16_out ? " BF16" : " F32"));
      EXPECT_TRUE(kg::internal::PinnedBf16GemmAccepted(shape.columns, shape.outputs, shape.inputs,
                                                       bf16_out, workspace.value()));
    }
  }
}

}  // namespace
