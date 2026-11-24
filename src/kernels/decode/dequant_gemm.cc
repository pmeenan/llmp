// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The affine prefill path's GEMM (launch.h's LaunchGemm, F11-2a): one
// cublasGemmEx with F32 compute and F32 output on a handle the step program
// lends (kernels/ggml/cublas.h owns it: its version pin, workspace, stream and
// default math mode, so no TF32). In cuBLAS's column-major terms A is the
// decoded weight slice (K x n, leading dimension K, transposed), B the
// converted input (K x m, leading dimension K) and C the output (n x m,
// leading dimension ldy), so that a slice of a wider output is written in place.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <format>
#include <limits>

#include "kernels/decode/launch.h"

namespace llmp::kernels::decode {

Status CheckGemm(const GemmArgs& a, Stream stream) {
  constexpr auto kInt = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  if (a.blas == nullptr) return std::unexpected("dequant gemm: no cuBLAS handle was lent");
  if ((a.y == nullptr) == (a.y_bf16 == nullptr))
    return std::unexpected("dequant gemm: exactly one of y or y_bf16 must be set");
  if (a.y_bf16 != nullptr && a.f16)
    return std::unexpected("dequant gemm: BF16 output requires BF16 activations");
  if (a.n == 0 || a.m == 0 || a.k == 0 || a.w == nullptr || a.x == nullptr || a.ldy < a.n ||
      a.ldy > kInt || a.n > kInt || a.m > kInt || a.k > kInt)
    return std::unexpected(
        std::format("dequant gemm: n {} m {} k {} ldy {} out of range", a.n, a.m, a.k, a.ldy));
  auto* handle = static_cast<cublasHandle_t>(a.blas);
  cudaStream_t bound = nullptr;
  if (cublasGetStream(handle, &bound) != CUBLAS_STATUS_SUCCESS ||
      bound != static_cast<cudaStream_t>(stream))
    return std::unexpected("dequant gemm: the lent cuBLAS handle is bound to another stream");
  return {};
}

Status LaunchGemm(const GemmArgs& a, Stream stream) {
  if (auto ok = CheckGemm(a, stream); !ok) return ok;
  auto* handle = static_cast<cublasHandle_t>(a.blas);
  const float alpha = 1.0F;
  const float beta = 0.0F;
  const cudaDataType_t element = a.f16 ? CUDA_R_16F : CUDA_R_16BF;
  const cudaDataType_t out_type = a.y_bf16 != nullptr ? CUDA_R_16BF : CUDA_R_32F;
  void* const out_ptr = a.y_bf16 != nullptr ? a.y_bf16 : static_cast<void*>(a.y);
  const cublasStatus_t status =
      cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(a.n), static_cast<int>(a.m),
                   static_cast<int>(a.k), &alpha, a.w, element, static_cast<int>(a.k), a.x, element,
                   static_cast<int>(a.k), &beta, out_ptr, out_type, static_cast<int>(a.ldy),
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (status != CUBLAS_STATUS_SUCCESS)
    return std::unexpected(
        std::format("dequant gemm: cublasGemmEx: {}", cublasGetStatusString(status)));
  return {};
}

}  // namespace llmp::kernels::decode
