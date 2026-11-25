// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_GGML_MUL_MAT_CUBLAS_INTERNAL_H_
#define LLMP_KERNELS_GGML_MUL_MAT_CUBLAS_INTERNAL_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/ggml/validate.h"
struct ggml_backend_cuda_context;
namespace llmp::kernels::ggml::internal {
// Only inside an admitted LaunchContext::Run. The caller has validated this
// exact plan/operands, the lent handle and disjoint simultaneously held scratch.
// Ordinary MulMatCublas retains its existing complete public preflight.
void LaunchPlannedMulMatCublas(ggml_backend_cuda_context& context, const CublasMulMat& plan,
                               ggml_tensor* node);
// Packed BF16 weights [k, m] times packed BF16 activations [k, n] into
// packed [m, n] (BF16 where `bf16_out`, else F32), with the GB10's pinned
// cuBLASLt algorithm for the shape (kGb10LtPins) and the lent cuBLAS
// workspace [ws_base, + ws_bytes); false (nothing launched) where it has
// none. Only inside an admitted LaunchContext::Run.
bool TryPinnedBf16Gemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                       std::size_t ws_bytes, int m, int n, int k, const void* weights,
                       const void* x, void* out, bool bf16_out);
// Packed BF16 weights [k, m] times packed BF16 activations [k, n] into packed
// [m, n] (BF16 or F32) via cuBLASLt heuristic (preferring sm_121 TMA kernels
// over sm_80 fallbacks on GB10 for prefill shapes). False launches nothing.
bool TryHeuristicBf16Gemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                          std::size_t ws_bytes, int m, int n, int k, const void* weights,
                          const void* x, void* out, bool bf16_out);
// Packed F16 weights [k, m] times packed F16 activations [k, n] into packed
// F32 [m, n] with optional F32 bias [m] via cuBLASLt heuristic (preferring
// sm_121 TMA kernels over sm_80 fallbacks on GB10). False launches nothing.
bool TryHeuristicF16Gemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                         std::size_t ws_bytes, int m, int n, int k, const void* weights,
                         const void* x, const void* bias_f32, void* out);
// Packed F16 weights [k, m] times packed F16 activations [k, n] into packed
// F16 [m, n] with optional F16 bias [m] via cuBLASLt heuristic (F32 compute).
bool TryHeuristicF16GemmOutF16(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                               std::size_t ws_bytes, int m, int n, int k, const void* weights,
                               const void* x, const void* bias_f16, void* out_f16);
// Packed F16 weights [k, m] times packed F16 activations [k, n] + F16 bias [m]
// -> GELU -> packed F16 [m, n] via cuBLASLt CUBLASLT_EPILOGUE_GELU_BIAS.
bool TryHeuristicF16GeluGemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                             std::size_t ws_bytes, int m, int n, int k, const void* weights,
                             const void* x, const void* bias_f16, void* out_f16);
// Packed BF16 weights [k, m] times packed BF16 activations [k, n] into packed
// F32 [m, n] with optional F32 bias [m] via cuBLASLt heuristic (preferring
// sm_121 TMA kernels over sm_80 fallbacks on GB10). False launches nothing.
bool TryHeuristicBf16BiasGemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                              std::size_t ws_bytes, int m, int n, int k, const void* weights,
                              const void* x, const void* bias_f32, void* out);
// Packed BF16 weights [k, m] times packed BF16 activations [k, n] + BF16 bias [m]
// -> GELU -> packed BF16 [m, n] via cuBLASLt CUBLASLT_EPILOGUE_GELU_BIAS.
bool TryHeuristicBf16GeluGemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                              std::size_t ws_bytes, int m, int n, int k, const void* weights,
                              const void* x, const void* bias_bf16, void* out_bf16);
// The GB10's pinned shapes (kGb10LtPins): `columns` activation rows,
// `outputs` weight rows, `inputs` the shared dimension.
struct PinnedBf16Shape {
  int columns = 0;
  int outputs = 0;
  int inputs = 0;
};
std::vector<PinnedBf16Shape> PinnedBf16GemmShapes();
// Whether this process's cuBLASLt builds the pinned algorithm for the shape
// as TryPinnedBf16Gemm does (its version is the build's CUBLAS_VERSION and
// cublasLtMatmulAlgoCheck accepts the nine attributes) with a workspace
// within `ws_bytes`. On the current device; for tests, so a cuBLAS update
// that refuses a pin cannot silently send the products to cublasGemmEx.
bool PinnedBf16GemmAccepted(int columns, int outputs, int inputs, bool bf16_out,
                            std::size_t ws_bytes);
}  // namespace llmp::kernels::ggml::internal
#endif  // LLMP_KERNELS_GGML_MUL_MAT_CUBLAS_INTERNAL_H_
