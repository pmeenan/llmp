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
#include <compare>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <mutex>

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

struct Descriptors {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t d = nullptr;

  Descriptors() = default;
  Descriptors(const Descriptors&) = delete;
  Descriptors& operator=(const Descriptors&) = delete;
  Descriptors(Descriptors&&) = delete;
  Descriptors& operator=(Descriptors&&) = delete;
  ~Descriptors() {
    if (d != nullptr) (void)cublasLtMatrixLayoutDestroy(d);
    if (b != nullptr) (void)cublasLtMatrixLayoutDestroy(b);
    if (a != nullptr) (void)cublasLtMatrixLayoutDestroy(a);
    if (op != nullptr) (void)cublasLtMatmulDescDestroy(op);
  }
};

struct HeuristicKey {
  int device = -1;
  std::uintptr_t lt_h = 0;
  int m = 0;  // cuBLAS rows (a.n)
  int n = 0;  // cuBLAS cols (a.m)
  int k = 0;
  int ldd = 0;
  cudaDataType_t ab_type = CUDA_R_16BF;
  cudaDataType_t d_type = CUDA_R_32F;
  std::uint32_t align_a = 16;
  std::uint32_t align_b = 16;
  std::uint32_t align_d = 16;

  auto operator<=>(const HeuristicKey&) const = default;
};

struct CachedAlgo {
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
};

// One entry per distinct (device, handle, m, n, k, ldd, types, alignment):
// plain algorithm descriptors (no cuBLASLt handles to destroy at exit) and no
// arbitrary count cap (D-055).
struct HeuristicCache {
  std::mutex mutex;
  std::map<HeuristicKey, CachedAlgo> entries;
};

HeuristicCache& DequantHeuristics() {
  static HeuristicCache cache;
  return cache;
}

bool InitDescriptors(int m, int n, int k, int ldd, cudaDataType_t ab_type, cudaDataType_t d_type,
                     Descriptors& desc) {
  const cublasOperation_t transa = CUBLAS_OP_T;
  cublasStatus_t s = cublasLtMatmulDescCreate(&desc.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulDescSetAttribute(desc.op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                       sizeof(transa));
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&desc.a, ab_type, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(m), k);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&desc.b, ab_type, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(n), k);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&desc.d, d_type, static_cast<std::uint64_t>(m),
                                   static_cast<std::uint64_t>(n), ldd);
  }
  return s == CUBLAS_STATUS_SUCCESS;
}

// Picks the top valid heuristic candidate, preferring Blackwell TMA (algo ID 67)
// over Ampere cutlass_80 fallbacks without launching benchmark GEMMs on the
// serving thread.
std::size_t PickBestHeuristicAlgo(const std::array<cublasLtMatmulHeuristicResult_t, 16>& results,
                                  std::size_t count) {
  std::size_t pick = results.size();
  for (std::size_t i = 0; i < count; ++i) {
    if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize != 0) continue;
    int algo_id = 0;
    std::size_t sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id,
                                             sizeof(algo_id), &sz) == CUBLAS_STATUS_SUCCESS &&
        algo_id == 67) {
      return i;
    }
    if (pick == results.size()) pick = i;
  }
  return pick;
}

std::uint32_t PointerAlignment(std::uintptr_t addr) {
  const auto bits = static_cast<std::uint64_t>(addr);
  return static_cast<std::uint32_t>(
      bits == 0 ? 256U : std::clamp<std::uint64_t>(bits & (~bits + 1U), 16U, 256U));
}

CachedAlgo BuildDequantHeuristic(cublasLtHandle_t lt_h, const Descriptors& desc,
                                 std::uint32_t align_a, std::uint32_t align_b,
                                 std::uint32_t align_d) {
  CachedAlgo out{};
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return out;
  const std::size_t max_ws = 0;
  cublasStatus_t s = cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
  // cuBLASLt assumes 256-byte operands unless told otherwise; pass each
  // operand's own alignment (clamped to [16, 256]) so 256B-aligned A/B in
  // scratch are not downgraded when only D is 16B/64B-aligned.
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                             &align_a, sizeof(align_a));
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                             &align_b, sizeof(align_b));
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                             &align_d, sizeof(align_d));
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
                                             &align_d, sizeof(align_d));
  }
  std::array<cublasLtMatmulHeuristicResult_t, 16> results{};
  int found = 0;
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulAlgoGetHeuristic(lt_h, desc.op, desc.a, desc.b, desc.d, desc.d, pref,
                                       static_cast<int>(results.size()), results.data(), &found);
  }
  (void)cublasLtMatmulPreferenceDestroy(pref);
  if (s != CUBLAS_STATUS_SUCCESS || found <= 0) return out;

  const auto count = std::min(static_cast<std::size_t>(found), results.size());
  const std::size_t pick = PickBestHeuristicAlgo(results, count);
  if (pick == results.size()) return out;
  out.algo = results[pick].algo;
  out.valid = true;
  return out;
}

bool TryLaunchHeuristicLtGemm(cublasHandle_t handle, cudaStream_t stream, int m, int n, int k,
                              int ldd, cudaDataType_t ab_type, cudaDataType_t d_type,
                              const void* a_ptr, const void* b_ptr, void* d_ptr) {
  if (n < 64) return false;
  const std::size_t out_elem_bytes = d_type == CUDA_R_32F ? 4U : 2U;
  const auto a_addr = reinterpret_cast<std::uintptr_t>(a_ptr);
  const auto b_addr = reinterpret_cast<std::uintptr_t>(b_ptr);
  const auto d_addr = reinterpret_cast<std::uintptr_t>(d_ptr);
  if (a_addr % 16 != 0 || b_addr % 16 != 0 || d_addr % 16 != 0 ||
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

  const std::uint32_t align_a = PointerAlignment(a_addr);
  const std::uint32_t align_b = PointerAlignment(b_addr);
  const std::uint32_t align_d = PointerAlignment(d_addr);

  auto* lt_h = reinterpret_cast<cublasLtHandle_t>(handle);
  const HeuristicKey key{.device = device,
                         .lt_h = reinterpret_cast<std::uintptr_t>(lt_h),
                         .m = m,
                         .n = n,
                         .k = k,
                         .ldd = ldd,
                         .ab_type = ab_type,
                         .d_type = d_type,
                         .align_a = align_a,
                         .align_b = align_b,
                         .align_d = align_d};
  auto& cache = DequantHeuristics();
  CachedAlgo entry{};
  bool hit = false;
  {
    const std::scoped_lock lock(cache.mutex);
    if (const auto found = cache.entries.find(key); found != cache.entries.end()) {
      entry = found->second;
      hit = true;
    }
  }
  if (hit && !entry.valid) return false;

  Descriptors desc;
  if (!InitDescriptors(m, n, k, ldd, ab_type, d_type, desc)) return false;
  if (!hit) {
    entry = BuildDequantHeuristic(lt_h, desc, align_a, align_b, align_d);
    const std::scoped_lock lock(cache.mutex);
    cache.entries.emplace(key, entry);
  }
  if (!entry.valid) return false;
  const float alpha = 1.0F;
  const float beta = 0.0F;
  return cublasLtMatmul(lt_h, desc.op, &alpha, a_ptr, desc.a, b_ptr, desc.b, &beta, d_ptr, desc.d,
                        d_ptr, desc.d, &entry.algo, nullptr, 0, stream) == CUBLAS_STATUS_SUCCESS;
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
