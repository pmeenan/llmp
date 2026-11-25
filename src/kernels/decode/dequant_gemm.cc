// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The affine prefill path's GEMM (launch.h's LaunchGemm, F11-2a): one
// cublasGemmEx with F32 compute and F32 output on a handle the step program
// lends (kernels/ggml/cublas.h owns it: its version pin, workspace, stream and
// default math mode, so no TF32). In cuBLAS's column-major terms A is the
// decoded weight slice (K x n, leading dimension K, transposed), B the
// converted input (K x m, leading dimension K) and C the output (n x m,
// leading dimension ldy), so that a slice of a wider output is written in place.

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <vector>

#include "kernels/decode/launch.h"

namespace llmp::kernels::decode {
namespace {

int DeviceComputeCapability(int device) {
  int major = 0;
  int minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    return 0;
  }
  return (major * 10) + minor;
}

struct LtCachedDequant {
  int device = -1;
  cublasLtHandle_t lt_h = nullptr;
  int m = 0;  // cuBLAS rows (a.n)
  int n = 0;  // cuBLAS cols (a.m)
  int k = 0;
  int ldd = 0;
  cudaDataType_t ab_type = CUDA_R_16BF;
  cudaDataType_t d_type = CUDA_R_32F;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;

  LtCachedDequant() = default;
  LtCachedDequant(const LtCachedDequant&) = delete;
  LtCachedDequant& operator=(const LtCachedDequant&) = delete;
  ~LtCachedDequant() {
    if (d != nullptr) (void)cublasLtMatrixLayoutDestroy(d);
    if (b != nullptr) (void)cublasLtMatrixLayoutDestroy(b);
    if (a != nullptr) (void)cublasLtMatrixLayoutDestroy(a);
    if (op != nullptr) (void)cublasLtMatmulDescDestroy(op);
  }
};

void BuildDequantHeuristic(int device, cublasLtHandle_t lt_h, cudaStream_t stream, int m, int n,
                           int k, int ldd, cudaDataType_t ab_type, cudaDataType_t d_type,
                           const void* a_ptr, const void* b_ptr, void* d_ptr,
                           LtCachedDequant& entry) {
  entry.device = device;
  entry.lt_h = lt_h;
  entry.m = m;
  entry.n = n;
  entry.k = k;
  entry.ldd = ldd;
  entry.ab_type = ab_type;
  entry.d_type = d_type;
  const cublasOperation_t transa = CUBLAS_OP_T;
  cublasStatus_t s = cublasLtMatmulDescCreate(&entry.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulDescSetAttribute(entry.op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                       sizeof(transa));
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.a, ab_type, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(m), k);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.b, ab_type, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(n), k);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.d, d_type, static_cast<std::uint64_t>(m),
                                   static_cast<std::uint64_t>(n), ldd);
  }
  if (s != CUBLAS_STATUS_SUCCESS) return;
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
  const std::size_t max_ws = 0;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof(max_ws));
  std::array<cublasLtMatmulHeuristicResult_t, 16> results{};
  int found = 0;
  s = cublasLtMatmulAlgoGetHeuristic(lt_h, entry.op, entry.a, entry.b, entry.d, entry.d, pref,
                                     static_cast<int>(results.size()), results.data(), &found);
  (void)cublasLtMatmulPreferenceDestroy(pref);
  if (s != CUBLAS_STATUS_SUCCESS || found <= 0) return;

  const auto count = std::min(static_cast<std::size_t>(found), results.size());
  std::size_t pick = results.size();

  // Outside CUDA graph capture, autotune Blackwell TMA (algo ID 67) candidates
  // once per unique (device, lt_h, m, n, k, ldd, ab_type, d_type) shape.
  // Restricting to algo ID 67 avoids Ampere cutlass_80 fallbacks on GB10.
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusActive;
  if (a_ptr != nullptr && b_ptr != nullptr && d_ptr != nullptr &&
      cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
      capture == cudaStreamCaptureStatusNone) {
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
      const float alpha = 1.0F;
      const float beta = 0.0F;
      float best_ms = 1e30F;
      bool gpu_warmed = false;
      bool has_tma = false;
      for (std::size_t i = 0; i < count; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize != 0) continue;
        int algo_id = 0;
        std::size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_ID,
                                                 &algo_id, sizeof(algo_id),
                                                 &sz) == CUBLAS_STATUS_SUCCESS &&
            algo_id == 67) {
          has_tma = true;
          break;
        }
      }
      for (std::size_t i = 0; i < count; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize != 0) continue;
        if (has_tma) {
          int algo_id = 0;
          std::size_t sz = 0;
          if (cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_ID,
                                                   &algo_id, sizeof(algo_id),
                                                   &sz) != CUBLAS_STATUS_SUCCESS ||
              algo_id != 67) {
            continue;
          }
        }
        const int warm_reps = gpu_warmed ? 1 : 8;
        bool warm_ok = true;
        for (int w = 0; w < warm_reps; ++w) {
          if (cublasLtMatmul(lt_h, entry.op, &alpha, a_ptr, entry.a, b_ptr, entry.b, &beta, d_ptr,
                             entry.d, d_ptr, entry.d, &results[i].algo, nullptr, 0,
                             stream) != CUBLAS_STATUS_SUCCESS) {
            warm_ok = false;
            break;
          }
        }
        if (!warm_ok) continue;
        gpu_warmed = true;
        if (cudaEventRecord(e0, stream) != cudaSuccess) continue;
        bool ok = true;
        for (int rep = 0; rep < 6; ++rep) {
          if (cublasLtMatmul(lt_h, entry.op, &alpha, a_ptr, entry.a, b_ptr, entry.b, &beta, d_ptr,
                             entry.d, d_ptr, entry.d, &results[i].algo, nullptr, 0,
                             stream) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        if (cudaEventRecord(e1, stream) != cudaSuccess || cudaEventSynchronize(e1) != cudaSuccess) {
          continue;
        }
        float ms = 0.0F;
        if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms > 0.0F && ms < best_ms) {
          best_ms = ms;
          pick = i;
        }
      }
    }
    if (e1 != nullptr) (void)cudaEventDestroy(e1);
    if (e0 != nullptr) (void)cudaEventDestroy(e0);
  }

  if (pick == results.size()) {
    for (std::size_t i = 0; i < count; ++i) {
      if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize != 0) continue;
      int algo_id = 0;
      std::size_t sz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id,
                                               sizeof(algo_id), &sz) == CUBLAS_STATUS_SUCCESS &&
          algo_id == 67) {
        pick = i;
        break;
      }
      if (pick == results.size()) pick = i;
    }
  }
  if (pick == results.size()) return;
  entry.algo = results[pick].algo;
  entry.valid = true;
}

bool TryLaunchHeuristicLtGemm(cublasHandle_t handle, cudaStream_t stream, int m, int n, int k,
                              int ldd, cudaDataType_t ab_type, cudaDataType_t d_type,
                              const void* a_ptr, const void* b_ptr, void* d_ptr) {
  if (n < 64) return false;
  const std::size_t out_elem_bytes = d_type == CUDA_R_32F ? 4U : 2U;
  if (reinterpret_cast<std::uintptr_t>(a_ptr) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(b_ptr) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(d_ptr) % 16 != 0 ||
      (static_cast<std::size_t>(ldd) * out_elem_bytes) % 16 != 0) {
    return false;
  }
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  thread_local int cached_device = -1;
  thread_local int cached_cc = 0;
  if (cached_device != device) {
    cached_device = device;
    cached_cc = DeviceComputeCapability(device);
  }
  if (cached_cc != 121) return false;

  thread_local std::vector<std::unique_ptr<LtCachedDequant>> cache;
  auto* lt_h = reinterpret_cast<cublasLtHandle_t>(handle);
  LtCachedDequant* entry = nullptr;
  for (const auto& item : cache) {
    if (item->device == device && item->lt_h == lt_h && item->m == m && item->n == n &&
        item->k == k && item->ldd == ldd && item->ab_type == ab_type && item->d_type == d_type) {
      entry = item.get();
      break;
    }
  }
  if (entry == nullptr) {
    if (cache.size() >= 256) cache.clear();
    auto created = std::make_unique<LtCachedDequant>();
    BuildDequantHeuristic(device, lt_h, stream, m, n, k, ldd, ab_type, d_type, a_ptr, b_ptr, d_ptr,
                          *created);
    cache.push_back(std::move(created));
    entry = cache.back().get();
  }
  if (!entry->valid) return false;
  const float alpha = 1.0F;
  const float beta = 0.0F;
  return cublasLtMatmul(lt_h, entry->op, &alpha, a_ptr, entry->a, b_ptr, entry->b, &beta, d_ptr,
                        entry->d, d_ptr, entry->d, &entry->algo, nullptr, 0,
                        stream) == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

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
  if (TryLaunchHeuristicLtGemm(handle, static_cast<cudaStream_t>(stream), static_cast<int>(a.n),
                               static_cast<int>(a.m), static_cast<int>(a.k),
                               static_cast<int>(a.ldy), element, out_type, a.w, a.x, out_ptr)) {
    return {};
  }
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
