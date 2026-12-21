// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GGML's cuBLAS matrix multiplication as a llmpalooza implementation (D-053,
// D-077; docs/backend-proof.md#dispatch-and-implementations-d-053): a
// recorded copy of ggml_cuda_mul_mat_cublas, ggml_cuda_mul_mat_cublas_impl
// and k_compute_batched_ptrs, which ggml-cuda.cu at llama.cpp b29c606e2
// keeps static. What differs from upstream:
//
// - The compute type is upstream's automatic choice; the
//   GGML_CUDA_CUBLAS_COMPUTE_TYPE environment switch is not read.
// - Every decision the launcher makes (conversions, output precision, the
//   cuBLAS entry point and its leading dimensions) comes from one host plan
//   (validate.h's CublasMulMat), made before launch, so the scratch bound
//   and the executed calls cannot disagree, and what upstream would assert
//   on or cuBLAS would refuse is refused before anything is queued.
// - Only F32 activations (or F16 activations of F16 weights, read
//   directly) and outputs and F16, BF16 or F32 weights, and only operands
//   upstream's ggml_cuda_mul_mat would route to cuBLAS.
// - Where upstream aborts on a failed pointer-array launch, the copy skips
//   the GEMM that would read the arrays; the run faults (launch.h).
//
// k_compute_batched_ptrs is upstream's text at global scope, so that its
// mangled name and SASS compare with the bridge's (docs/backend-proof.md,
// Tier E); this file builds with the bridge's -use_fast_math.

#include <cublasLt.h>
#include <cublas_v2.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/check.h"
#include "common.cuh"
#include "convert.cuh"
#include "execution/registry.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/mul_mat_cublas_internal.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/validate.h"
#include "mmf.cuh"
#include "mmvf.cuh"

// Upstream's kernel, unchanged.
// clang-format off
static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}
// clang-format on

namespace llmp::kernels::ggml {
namespace {

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

// Exact-FP32 small-M GEMM for memory-bandwidth-bound F32 projections (m <= 32,
// n > 32, k % 4 == 0, contiguous 16-byte-aligned W[m, k], X[n, k], Y[n, m]).
// Replaces cuBLAS's under-occupied 32x128 SIMT SGEMM (which activates only 8
// CTAs at m=24, n=1024) with 1 warp per token (8 warps/CTA = n/8 CTAs),
// staging W[m, 128] in shared memory and holding all 32 accumulators in
// registers (zero local-memory spills). Exact FP32 FMA and row-invariant
// across any batch size n.
constexpr int kSmallMF32Warps = 8;
__global__ void __launch_bounds__(kSmallMF32Warps * 32)
    SmallMF32GemmKernel(const float* __restrict__ w, const float* __restrict__ x,
                        float* __restrict__ y, int m, int n, int k) {
  extern __shared__ float4 smem4[];  // [m, 32] float4 (<= 16 KiB)
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int token = (static_cast<int>(blockIdx.x) * kSmallMF32Warps) + warp;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

  const int k4 = k >> 2;
  const auto* w4 = reinterpret_cast<const float4*>(w);
  const auto* x4 = reinterpret_cast<const float4*>(x) + (static_cast<std::size_t>(token) * k4);

  auto dot4 = [](float acc, float4 xv, float4 wv) {
    acc = fmaf(xv.x, wv.x, acc);
    acc = fmaf(xv.y, wv.y, acc);
    acc = fmaf(xv.z, wv.z, acc);
    acc = fmaf(xv.w, wv.w, acc);
    return acc;
  };

  for (int base4 = 0; base4 < k4; base4 += 32) {
    const int rem4 = min(32, k4 - base4);
    const int total_w4 = m * rem4;
    for (int idx = tid; idx < total_w4; idx += kSmallMF32Warps * 32) {
      const int r = idx / rem4;
      const int c = idx - (r * rem4);
      smem4[(r * 32) + c] = w4[(static_cast<std::size_t>(r) * k4) + base4 + c];
    }
    __syncthreads();

    if (token < n && lane < rem4) {
      const float4 xv = __ldcs(x4 + base4 + lane);
      if (m > 0) a0 = dot4(a0, xv, smem4[(0 * 32) + lane]);
      if (m > 1) a1 = dot4(a1, xv, smem4[(1 * 32) + lane]);
      if (m > 2) a2 = dot4(a2, xv, smem4[(2 * 32) + lane]);
      if (m > 3) a3 = dot4(a3, xv, smem4[(3 * 32) + lane]);
      if (m > 4) a4 = dot4(a4, xv, smem4[(4 * 32) + lane]);
      if (m > 5) a5 = dot4(a5, xv, smem4[(5 * 32) + lane]);
      if (m > 6) a6 = dot4(a6, xv, smem4[(6 * 32) + lane]);
      if (m > 7) a7 = dot4(a7, xv, smem4[(7 * 32) + lane]);
      if (m > 8) {
        b0 = dot4(b0, xv, smem4[(8 * 32) + lane]);
        if (m > 9) b1 = dot4(b1, xv, smem4[(9 * 32) + lane]);
        if (m > 10) b2 = dot4(b2, xv, smem4[(10 * 32) + lane]);
        if (m > 11) b3 = dot4(b3, xv, smem4[(11 * 32) + lane]);
        if (m > 12) b4 = dot4(b4, xv, smem4[(12 * 32) + lane]);
        if (m > 13) b5 = dot4(b5, xv, smem4[(13 * 32) + lane]);
        if (m > 14) b6 = dot4(b6, xv, smem4[(14 * 32) + lane]);
        if (m > 15) b7 = dot4(b7, xv, smem4[(15 * 32) + lane]);
      }
      if (m > 16) {
        c0 = dot4(c0, xv, smem4[(16 * 32) + lane]);
        if (m > 17) c1 = dot4(c1, xv, smem4[(17 * 32) + lane]);
        if (m > 18) c2 = dot4(c2, xv, smem4[(18 * 32) + lane]);
        if (m > 19) c3 = dot4(c3, xv, smem4[(19 * 32) + lane]);
        if (m > 20) c4 = dot4(c4, xv, smem4[(20 * 32) + lane]);
        if (m > 21) c5 = dot4(c5, xv, smem4[(21 * 32) + lane]);
        if (m > 22) c6 = dot4(c6, xv, smem4[(22 * 32) + lane]);
        if (m > 23) c7 = dot4(c7, xv, smem4[(23 * 32) + lane]);
      }
      if (m > 24) {
        d0 = dot4(d0, xv, smem4[(24 * 32) + lane]);
        if (m > 25) d1 = dot4(d1, xv, smem4[(25 * 32) + lane]);
        if (m > 26) d2 = dot4(d2, xv, smem4[(26 * 32) + lane]);
        if (m > 27) d3 = dot4(d3, xv, smem4[(27 * 32) + lane]);
        if (m > 28) d4 = dot4(d4, xv, smem4[(28 * 32) + lane]);
        if (m > 29) d5 = dot4(d5, xv, smem4[(29 * 32) + lane]);
        if (m > 30) d6 = dot4(d6, xv, smem4[(30 * 32) + lane]);
        if (m > 31) d7 = dot4(d7, xv, smem4[(31 * 32) + lane]);
      }
    }
    __syncthreads();
  }

  if (token < n) {
    float* y_row = y + (static_cast<std::size_t>(token) * m);
    auto reduce_store = [&](int r, float v) {
      if (r < m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffU, v, off);
        if (lane == 0) y_row[r] = v;
      }
    };
    reduce_store(0, a0);
    reduce_store(1, a1);
    reduce_store(2, a2);
    reduce_store(3, a3);
    reduce_store(4, a4);
    reduce_store(5, a5);
    reduce_store(6, a6);
    reduce_store(7, a7);
    if (m > 8) {
      reduce_store(8, b0);
      reduce_store(9, b1);
      reduce_store(10, b2);
      reduce_store(11, b3);
      reduce_store(12, b4);
      reduce_store(13, b5);
      reduce_store(14, b6);
      reduce_store(15, b7);
    }
    if (m > 16) {
      reduce_store(16, c0);
      reduce_store(17, c1);
      reduce_store(18, c2);
      reduce_store(19, c3);
      reduce_store(20, c4);
      reduce_store(21, c5);
      reduce_store(22, c6);
      reduce_store(23, c7);
    }
    if (m > 24) {
      reduce_store(24, d0);
      reduce_store(25, d1);
      reduce_store(26, d2);
      reduce_store(27, d3);
      reduce_store(28, d4);
      reduce_store(29, d5);
      reduce_store(30, d6);
      reduce_store(31, d7);
    }
  }
}

struct LtPinShape {
  int m_rows = 0;  // n in column-major cuBLAS (src1->ne[1])
  int n_cols = 0;  // m in column-major cuBLAS (src0->ne[1])
  int k = 0;       // k in column-major cuBLAS (src0->ne[0])
  std::array<std::uint64_t, 9> config{};
};

constexpr std::array<LtPinShape, 12> kGb10LtPins{{
    {4096, 4096, 4096, {67, 463, 1, 0, 0, 30, 35, 0, 0}},
    {4096, 12288, 4096, {67, 463, 1, 0, 0, 30, 35, 0, 0}},
    {4096, 4096, 12288, {67, 412, 1, 0, 0, 31, 35, 0, 0}},
    {4121, 4096, 4096, {67, 463, 1, 0, 0, 30, 35, 0, 0}},
    {4121, 12288, 4096, {67, 463, 1, 0, 0, 30, 35, 0, 0}},
    {4121, 4096, 12288, {67, 412, 1, 0, 0, 31, 35, 0, 0}},
    {4096, 4096, 64, {67, 409, 1, 0, 0, 68, 35, 0, 0}},
    {4096, 64, 4096, {21, 11, 3, 1, 0, 0, 19, 0, 0}},
    {25, 4096, 4096, {21, 11, 6, 1, 0, 0, 19, 0, 0}},
    {39, 4096, 4096, {21, 11, 3, 1, 0, 0, 19, 0, 0}},
    {39, 1024, 4096, {67, 314, 1, 0, 0, 29, 36, 0, 0}},
    {39, 12288, 4096, {67, 30, 1, 0, 0, 23, 35, 0, 0}},
}};

constexpr std::array<cublasLtMatmulAlgoConfigAttributes_t, 9> kLtAttributes{
    CUBLASLT_ALGO_CONFIG_ID,
    CUBLASLT_ALGO_CONFIG_TILE_ID,
    CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
    CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
    CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_STAGES_ID,
    CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
    CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};

struct LtCachedPin {
  int device = -1;
  cublasLtHandle_t lt_h = nullptr;
  int m = 0, n = 0, k = 0;
  cudaDataType_t d_type = CUDA_R_16BF;
  bool valid = false;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  cublasLtMatmulAlgo_t algo{};
  std::size_t workspace = 0;
  std::size_t max_ws = 0;

  LtCachedPin() = default;
  LtCachedPin(const LtCachedPin&) = delete;
  LtCachedPin& operator=(const LtCachedPin&) = delete;
  ~LtCachedPin() {
    if (d != nullptr) (void)cublasLtMatrixLayoutDestroy(d);
    if (b != nullptr) (void)cublasLtMatrixLayoutDestroy(b);
    if (a != nullptr) (void)cublasLtMatrixLayoutDestroy(a);
    if (op != nullptr) (void)cublasLtMatmulDescDestroy(op);
  }
};

struct LtPinCache {
  std::mutex mu;
  std::vector<std::unique_ptr<LtCachedPin>> entries;
};

const LtPinShape* FindPin(int m, int n, int k) {
  for (const LtPinShape& cand : kGb10LtPins) {
    if (cand.n_cols == m && cand.m_rows == n && cand.k == k) return &cand;
  }
  return nullptr;
}

// Builds `pin`'s algorithm for the shape into `entry` (valid when this
// process's cuBLASLt is the one the build compiled against, CUBLAS_VERSION,
// and accepts the nine pinned attributes). The pins were chosen under that
// cuBLASLt; another may refuse or reinterpret them.
void BuildPin(int device, cublasLtHandle_t lt_h, const LtPinShape& pin, int m, int n, int k,
              cudaDataType_t d_type, LtCachedPin& entry) {
  entry.device = device;
  entry.lt_h = lt_h;
  entry.m = m;
  entry.n = n;
  entry.k = k;
  entry.d_type = d_type;
  if (cublasLtGetVersion() != CUBLAS_VERSION) return;
  const cublasOperation_t transa = CUBLAS_OP_T;
  cublasStatus_t s = cublasLtMatmulDescCreate(&entry.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulDescSetAttribute(entry.op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                       sizeof(transa));
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.a, CUDA_R_16BF, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(m), k);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.b, CUDA_R_16BF, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(n), k);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.d, d_type, static_cast<std::uint64_t>(m),
                                   static_cast<std::uint64_t>(n), m);
  }
  if (s != CUBLAS_STATUS_SUCCESS) return;
  s = cublasLtMatmulAlgoInit(lt_h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, d_type,
                             d_type, static_cast<int>(pin.config[0]), &entry.algo);
  for (std::size_t i = 1; s == CUBLAS_STATUS_SUCCESS && i < kLtAttributes.size(); ++i) {
    std::size_t sz = 0;
    s = cublasLtMatmulAlgoConfigGetAttribute(&entry.algo, kLtAttributes[i], nullptr, 0, &sz);
    if (s != CUBLAS_STATUS_SUCCESS || sz == 0 || sz > sizeof(std::uint64_t)) {
      s = CUBLAS_STATUS_NOT_SUPPORTED;
      break;
    }
    const std::uint64_t val = pin.config[i];
    s = cublasLtMatmulAlgoConfigSetAttribute(&entry.algo, kLtAttributes[i], &val, sz);
  }
  cublasLtMatmulHeuristicResult_t checked{};
  if (s == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulAlgoCheck(lt_h, entry.op, entry.a, entry.b, entry.d, entry.d, &entry.algo,
                              &checked) == CUBLAS_STATUS_SUCCESS) {
    entry.workspace = checked.workspaceSize;
    entry.valid = true;
  }
}

bool TryLaunchPinnedLtGemm(int device, cublasHandle_t cublas_h, cudaStream_t stream, int sm_count,
                           std::uintptr_t ws_base, std::size_t ws_bytes, int m, int n, int k,
                           int lda, int ldb, int ldc, const void* a_ptr, const void* b_ptr,
                           void* d_ptr, cudaDataType_t d_type) {
  // cuBLASLt algorithms pinned on the GB10: its profile (IntegratedBlockScaledDevice)
  // and the SM count they were sized for; cublasLtMatmulAlgoCheck still vets each.
  if (!internal::IntegratedBlockScaledDevice(device) || sm_count != 48 || lda != k || ldb != k ||
      ldc != m)
    return false;
  if (reinterpret_cast<std::uintptr_t>(a_ptr) % 256 != 0 ||
      reinterpret_cast<std::uintptr_t>(b_ptr) % 256 != 0 ||
      reinterpret_cast<std::uintptr_t>(d_ptr) % 256 != 0) {
    return false;
  }
  const LtPinShape* pin = FindPin(m, n, k);
  if (pin == nullptr) return false;

  // Immortal heap-allocated cache: avoids calling cublasLt*Destroy inside
  // thread_local/static destructors during process exit / CUDA teardown.
  static auto* const cache = new LtPinCache();
  auto* lt_h = reinterpret_cast<cublasLtHandle_t>(cublas_h);
  const LtCachedPin* entry = nullptr;
  {
    std::lock_guard<std::mutex> lock(cache->mu);
    for (const auto& item : cache->entries) {
      if (item->device == device && item->lt_h == lt_h && item->m == m && item->n == n &&
          item->k == k && item->d_type == d_type) {
        entry = item.get();
        break;
      }
    }
    if (entry == nullptr) {
      auto created = std::make_unique<LtCachedPin>();
      BuildPin(device, lt_h, *pin, m, n, k, d_type, *created);
      cache->entries.push_back(std::move(created));
      entry = cache->entries.back().get();
    }
  }
  if (!entry->valid || entry->workspace > ws_bytes) return false;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  void* ws_ptr = entry->workspace > 0 ? reinterpret_cast<void*>(ws_base) : nullptr;
  return cublasLtMatmul(lt_h, entry->op, &alpha, a_ptr, entry->a, b_ptr, entry->b, &beta, d_ptr,
                        entry->d, d_ptr, entry->d, &entry->algo, ws_ptr, entry->workspace,
                        stream) == CUBLAS_STATUS_SUCCESS;
}

// Picks the top valid heuristic candidate, preferring Blackwell TMA (algo ID 67)
// over Ampere cutlass_80 fallbacks without launching benchmark GEMMs on the
// serving thread.
std::size_t PickBestHeuristicAlgo(const std::array<cublasLtMatmulHeuristicResult_t, 16>& results,
                                  std::size_t count, std::size_t max_ws) {
  std::size_t pick = results.size();
  for (std::size_t i = 0; i < count; ++i) {
    if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > max_ws) continue;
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

void BuildHeuristic(int device, cublasLtHandle_t lt_h, int m, int n, int k, cudaDataType_t d_type,
                    std::size_t max_ws, LtCachedPin& entry) {
  entry.device = device;
  entry.lt_h = lt_h;
  entry.m = m;
  entry.n = n;
  entry.k = k;
  entry.d_type = d_type;
  entry.max_ws = max_ws;
  const cublasOperation_t transa = CUBLAS_OP_T;
  cublasStatus_t s = cublasLtMatmulDescCreate(&entry.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulDescSetAttribute(entry.op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                       sizeof(transa));
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.a, CUDA_R_16BF, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(m), k);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.b, CUDA_R_16BF, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(n), k);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.d, d_type, static_cast<std::uint64_t>(m),
                                   static_cast<std::uint64_t>(n), m);
  }
  if (s != CUBLAS_STATUS_SUCCESS) return;
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof(max_ws));
  std::array<cublasLtMatmulHeuristicResult_t, 16> results{};
  int found = 0;
  s = cublasLtMatmulAlgoGetHeuristic(lt_h, entry.op, entry.a, entry.b, entry.d, entry.d, pref,
                                     static_cast<int>(results.size()), results.data(), &found);
  (void)cublasLtMatmulPreferenceDestroy(pref);
  if (s != CUBLAS_STATUS_SUCCESS || found <= 0) return;

  const auto count = std::min(static_cast<std::size_t>(found), results.size());
  const std::size_t pick = PickBestHeuristicAlgo(results, count, max_ws);
  if (pick == results.size()) return;
  entry.algo = results[pick].algo;
  entry.workspace = results[pick].workspaceSize;
  entry.valid = true;
}

bool TryLaunchHeuristicLtGemm(int device, cublasHandle_t cublas_h, cudaStream_t stream,
                              std::uintptr_t ws_base, std::size_t ws_bytes, int m, int n, int k,
                              const void* a_ptr, const void* b_ptr, void* d_ptr,
                              cudaDataType_t d_type) {
  // Measured on the GB10: its profile (IntegratedBlockScaledDevice).
  if (!internal::IntegratedBlockScaledDevice(device) || n < 256) return false;
  if (reinterpret_cast<std::uintptr_t>(a_ptr) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(b_ptr) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(d_ptr) % 16 != 0) {
    return false;
  }
  // Immortal heap-allocated cache (no count cap per D-055; avoids teardown race).
  static auto* const cache = new LtPinCache();
  auto* lt_h = reinterpret_cast<cublasLtHandle_t>(cublas_h);
  const LtCachedPin* entry = nullptr;
  {
    std::lock_guard<std::mutex> lock(cache->mu);
    for (const auto& item : cache->entries) {
      if (item->device == device && item->lt_h == lt_h && item->m == m && item->n == n &&
          item->k == k && item->d_type == d_type && item->max_ws == ws_bytes) {
        entry = item.get();
        break;
      }
    }
    if (entry == nullptr) {
      auto created = std::make_unique<LtCachedPin>();
      BuildHeuristic(device, lt_h, m, n, k, d_type, ws_bytes, *created);
      cache->entries.push_back(std::move(created));
      entry = cache->entries.back().get();
    }
  }
  if (!entry->valid || entry->workspace > ws_bytes) return false;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  void* ws_ptr = entry->workspace > 0 ? reinterpret_cast<void*>(ws_base) : nullptr;
  return cublasLtMatmul(lt_h, entry->op, &alpha, a_ptr, entry->a, b_ptr, entry->b, &beta, d_ptr,
                        entry->d, d_ptr, entry->d, &entry->algo, ws_ptr, entry->workspace,
                        stream) == CUBLAS_STATUS_SUCCESS;
}

// Local dequantization kernels for types unsupported by upstream GGML's CUDA convert table.
template <typename dst_t>
__global__ void DequantizeQ8_1Kernel(const block_q8_1* __restrict__ x, dst_t* __restrict__ y,
                                     int64_t k) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= k) return;
  const int64_t b = i / 32;
  const int lane = static_cast<int>(i % 32);
  const float d = __half2float(reinterpret_cast<const half*>(&x[b])[0]);
  y[i] = static_cast<dst_t>(d * static_cast<float>(x[b].qs[lane]));
}

template <typename dst_t>
void DequantizeQ8_1Cuda(const void* vx, dst_t* y, int64_t k, cudaStream_t stream) {
  if (k <= 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((k + kThreads - 1) / kThreads);
  DequantizeQ8_1Kernel<dst_t>
      <<<blocks, kThreads, 0, stream>>>(static_cast<const block_q8_1*>(vx), y, k);
}

template <typename dst_t>
__global__ void DequantizeQ8_KKernel(const block_q8_K* __restrict__ x, dst_t* __restrict__ y,
                                     int64_t k) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= k) return;
  const int64_t b = i / 256;
  const int idx = static_cast<int>(i % 256);
  const float d = x[b].d;
  y[i] = static_cast<dst_t>(d * static_cast<float>(x[b].qs[idx]));
}

template <typename dst_t>
void DequantizeQ8_KCuda(const void* vx, dst_t* y, int64_t k, cudaStream_t stream) {
  if (k <= 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((k + kThreads - 1) / kThreads);
  DequantizeQ8_KKernel<dst_t>
      <<<blocks, kThreads, 0, stream>>>(static_cast<const block_q8_K*>(vx), y, k);
}

template <typename dst_t>
__global__ void DequantizeTQ1_0Kernel(const block_tq1_0* __restrict__ x, dst_t* __restrict__ y,
                                      int64_t k) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= k) return;
  const int64_t b = i / 256;
  const int idx = static_cast<int>(i % 256);
  const float d = __half2float(x[b].d);
  const std::uint8_t pow3[5] = {1, 3, 9, 27, 27 * 3};
  std::uint8_t byte = 0;
  int n = 0;
  if (idx < 160) {
    n = idx / 32;
    byte = x[b].qs[idx % 32];
  } else if (idx < 240) {
    n = (idx - 160) / 16;
    byte = x[b].qs[32 + ((idx - 160) % 16)];
  } else {
    n = (idx - 240) / 4;
    byte = x[b].qh[(idx - 240) % 4];
  }
  const std::uint8_t q = static_cast<std::uint8_t>(byte * pow3[n]);
  const std::int32_t xi = static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
  y[i] = static_cast<dst_t>(static_cast<float>(xi) * d);
}

template <typename dst_t>
void DequantizeTQ1_0Cuda(const void* vx, dst_t* y, int64_t k, cudaStream_t stream) {
  if (k <= 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((k + kThreads - 1) / kThreads);
  DequantizeTQ1_0Kernel<dst_t>
      <<<blocks, kThreads, 0, stream>>>(static_cast<const block_tq1_0*>(vx), y, k);
}

template <typename dst_t>
__global__ void DequantizeTQ2_0Kernel(const block_tq2_0* __restrict__ x, dst_t* __restrict__ y,
                                      int64_t k) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= k) return;
  const int64_t b = i / 256;
  const int idx = static_cast<int>(i % 256);
  const float d = __half2float(x[b].d);
  const int j = (idx / 128) * 32;
  const int l = (idx % 128) / 32;
  const int m = idx % 32;
  const int8_t q = (x[b].qs[j + m] >> (l * 2)) & 3;
  y[i] = static_cast<dst_t>(static_cast<float>(q - 1) * d);
}

template <typename dst_t>
void DequantizeTQ2_0Cuda(const void* vx, dst_t* y, int64_t k, cudaStream_t stream) {
  if (k <= 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((k + kThreads - 1) / kThreads);
  DequantizeTQ2_0Kernel<dst_t>
      <<<blocks, kThreads, 0, stream>>>(static_cast<const block_tq2_0*>(vx), y, k);
}

// Upstream's batched_mul_mat_traits: the CUDA and cuBLAS types of each
// compute type, its unit scalars and its conversions.
template <ggml_type T>
struct Traits;

template <>
struct Traits<GGML_TYPE_F32> {
  using cuda_type = float;
  static constexpr cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
  static constexpr cudaDataType_t data_type = CUDA_R_32F;
  static const void* alpha() {
    static const float value = 1.0f;
    return &value;
  }
  static const void* beta() {
    static const float value = 0.0f;
    return &value;
  }
  static auto convert(ggml_type type) {
    if (auto c = ggml_get_to_fp32_cuda(type); c != nullptr) return c;
    switch (type) {
      case GGML_TYPE_TQ1_0:
        return &DequantizeTQ1_0Cuda<float>;
      case GGML_TYPE_TQ2_0:
        return &DequantizeTQ2_0Cuda<float>;
      case GGML_TYPE_Q8_1:
        return &DequantizeQ8_1Cuda<float>;
      case GGML_TYPE_Q8_K:
        return &DequantizeQ8_KCuda<float>;
      default:
        return static_cast<to_fp32_cuda_t>(nullptr);
    }
  }
  static auto convert_nc(ggml_type type) { return ggml_get_to_fp32_nc_cuda(type); }
};

template <>
struct Traits<GGML_TYPE_BF16> {
  using cuda_type = nv_bfloat16;
  static constexpr cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
  static constexpr cudaDataType_t data_type = CUDA_R_16BF;
  static const void* alpha() {
    static const float value = 1.0f;
    return &value;
  }
  static const void* beta() {
    static const float value = 0.0f;
    return &value;
  }
  static auto convert(ggml_type type) { return ggml_get_to_bf16_cuda(type); }
  static auto convert_nc(ggml_type type) { return ggml_get_to_bf16_nc_cuda(type); }
};

template <>
struct Traits<GGML_TYPE_F16> {
  using cuda_type = half;
  static constexpr cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
  static constexpr cudaDataType_t data_type = CUDA_R_16F;
  static const void* alpha() {
    static const half value = 1.0;
    return &value;
  }
  static const void* beta() {
    static const half value = 0.0;
    return &value;
  }
  static auto convert(ggml_type type) {
    if (auto c = ggml_get_to_fp16_cuda(type); c != nullptr) return c;
    switch (type) {
      case GGML_TYPE_TQ1_0:
        return &DequantizeTQ1_0Cuda<half>;
      case GGML_TYPE_TQ2_0:
        return &DequantizeTQ2_0Cuda<half>;
      case GGML_TYPE_Q8_1:
        return &DequantizeQ8_1Cuda<half>;
      case GGML_TYPE_Q8_K:
        return &DequantizeQ8_KCuda<half>;
      default:
        return static_cast<to_fp16_cuda_t>(nullptr);
    }
  }
  static auto convert_nc(ggml_type type) { return ggml_get_to_fp16_nc_cuda(type); }
};

// ggml_cuda_mul_mat_cublas's choice of compute type for non-quantized
// weights, without the environment switch.
ggml_type ComputeType(const ggml_tensor* node, int cc) {
  const ggml_tensor* src0 = node->src[0];
  ggml_type compute = src0->type;
  if (compute == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
    compute = GGML_TYPE_F32;
  } else if (compute == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
    if (GGML_CUDA_CC_IS_AMD(cc) && node->src[1]->ne[1] > 32) {
      compute = GGML_TYPE_F32;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && node->src[1]->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
      compute = GGML_TYPE_F32;
    }
  }
  if (node->op_params[0] == GGML_PREC_F32) {
    compute = GGML_TYPE_F32;
  }
  return compute;
}

// The impl's prefer_f32_output: whether cuBLAS writes F32 directly, and so
// accumulates in F32 (CUBLAS_COMPUTE_32F). Upstream accumulates F16 products
// in F16 and rounds their output to F16 on NVIDIA since Turing; on the GB10
// they accumulate and write F32 as BF16 products do (F11, 2026-11-13: a 70B
// F16 output head's logits so rounded cost Llama 3.3 AWQ ten times vLLM's
// distance from an FP32 forward of the same weights, and F32 output made
// Qwen2.5 FP16's prefill 7% faster there; docs/experiments/
// m35-f11-llama33-70b, section 8). Other NVIDIA parts keep upstream's choice
// until measured: GeForce tensor cores run F16 products with F32
// accumulation at half rate. The GB10 choice keys on its profile
// (`profile`: IntegratedBlockScaledDevice; the full-rate F32-accumulate
// tensor cores decide it, integrated memory is the queried fact that
// separates the measured device from the GeForce parts today).
bool F32Output(ggml_type compute, int cc, bool profile) {
  if (compute == GGML_TYPE_F16) {
    return cc == GGML_CUDA_CC_VOLTA || (GGML_CUDA_CC_IS_NVIDIA(cc) && profile) ||
           GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
  }
  if (compute == GGML_TYPE_BF16) {
    return !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
  }
  return false;
}

// Whether ggml_cuda_mul_mat routes the node to cuBLAS: none of MMVF (either
// way round) or MMF takes it, except that F32 weights never take MMF. MMVQ and MMQ take quantized
// weights only.
bool UpstreamSelectsCublas(const ggml_tensor* node, int cc, int warp_size) {
  const ggml_tensor* src0 = node->src[0];
  const ggml_tensor* src1 = node->src[1];
  if (src1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
    return true;
  }
  if (!ggml_is_contiguous(node) && node->ne[2] > 1 && node->ne[3] == 1) {
    return true;
  }
  const std::int64_t ne11 = src1->ne[1];
  // lower.cc's strided-batched F16 Tensor-Core GEMM override (e.g. MLA
  // W_kb/W_vb [512, 128, 64]), by the predicate it selects with.
  if (StridedBatchedF16Gemm(node)) {
    return true;
  }
  // Match lower.cc's D-126 TF32 cuBLAS routing for F16/BF16 weights under
  // GGML_PREC_F32 at M >= 17 (above MMVF's 8-column and MMF's 16-column caps;
  // MMF rejects Tf32Product).
  if (Tf32Product(node) && ne11 >= 17) {
    return true;
  }
  if (ggml_cuda_should_use_mmvf(src0, src1->type, node->type, cc, warp_size, ne11,
                                /*mul_mat_id=*/false)) {
    return false;
  }
  // When src0->ne[1] == 1 and ne11 > MMVF_MAX_BATCH_SIZE, upstream uses a
  // transposed vector product; ops.cu SelectMulMat routes it to cuBLAS here.
  // F32 weights never take MMF (TF32 MMA): ops.cu SelectMulMat.
  return src0->type == GGML_TYPE_F32 ||
         !ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb,
                                   static_cast<int>(ne11), /*mul_mat_id=*/false);
}

bool LaunchHeuristicStridedBatchedF16OutF16(ggml_backend_cuda_context& context,
                                            std::uintptr_t ws_base, std::size_t ws_bytes, int m,
                                            int n, int k, int lda, long long sma, int ldb,
                                            long long smb, int ldc, long long smc, int batch_count,
                                            const void* weights, const void* x, void* out_f16);

// ggml_cuda_mul_mat_cublas_impl, following `plan`.
template <ggml_type kCompute>
void Launch(ggml_backend_cuda_context& ctx, const CublasMulMat& plan, const ggml_tensor* src0,
            const ggml_tensor* src1, ggml_tensor* dst, std::uintptr_t lt_ws_base = 0,
            std::size_t lt_ws_bytes = 0) {
  using traits = Traits<kCompute>;
  using cuda_t = typename traits::cuda_type;

  const std::int64_t ne_dst = ggml_nelements(dst);
  cudaStream_t main_stream = ctx.stream();
  cublasHandle_t cublas_h = ctx.cublas_handle();

  // Pool blocks in upstream's order, returned as the launcher returns.
  ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
  ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());
  const auto operand = [main_stream](const ggml_tensor* src, CublasOperand how,
                                     ggml_cuda_pool_alloc<cuda_t>& alloc) -> const cuda_t* {
    if (how == CublasOperand::kDirect) {
      return static_cast<const cuda_t*>(src->data);
    }
    const std::int64_t elements = ggml_nelements(src);
    alloc.alloc(static_cast<std::size_t>(elements));
    if (how == CublasOperand::kConverted) {
      const auto convert = traits::convert(src->type);
      base::Check(convert != nullptr, "GGML converts every planned type");
      convert(src->data, alloc.get(), elements, main_stream);
    } else {
      const auto convert = traits::convert_nc(src->type);
      base::Check(convert != nullptr, "GGML converts every planned type");
      const auto size = static_cast<std::int64_t>(ggml_type_size(src->type));
      convert(src->data, alloc.get(), src->ne[0], src->ne[1], src->ne[2], src->ne[3],
              static_cast<std::int64_t>(src->nb[1]) / size,
              static_cast<std::int64_t>(src->nb[2]) / size,
              static_cast<std::int64_t>(src->nb[3]) / size, main_stream);
    }
    return alloc.get();
  };
  const cuda_t* src0_ptr = operand(src0, plan.weights, src0_alloc);
  const cuda_t* src1_ptr = operand(src1, plan.input, src1_alloc);

  ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
  char* dst_ptr = static_cast<char*>(dst->data);
  std::size_t nbd2 = dst->nb[2];
  std::size_t nbd3 = dst->nb[3];
  cublasComputeType_t cu_compute_type = traits::compute_type;
  cudaDataType_t cu_data_type = traits::data_type;
  const cudaDataType_t cu_data_type_a = traits::data_type;
  const cudaDataType_t cu_data_type_b = traits::data_type;
  const void* alpha = traits::alpha();
  const void* beta = traits::beta();
  // G5: a TF32 product (plan.tf32: the F32 compute type, F32 output).
  if constexpr (kCompute == GGML_TYPE_F32) {
    if (plan.tf32) cu_compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
  }
  const bool f16_dst = dst->type == GGML_TYPE_F16;
  if (f16_dst) {
    // F16 x F16 -> F16 with FP32 accumulation (CUBLAS_COMPUTE_32F), writing directly to dst->data.
    cu_compute_type = Traits<GGML_TYPE_F32>::compute_type;
    cu_data_type = CUDA_R_16F;
    alpha = Traits<GGML_TYPE_F32>::alpha();
    beta = Traits<GGML_TYPE_F32>::beta();
  } else if (plan.f32_output) {
    cu_compute_type = Traits<GGML_TYPE_F32>::compute_type;
    cu_data_type = Traits<GGML_TYPE_F32>::data_type;
    alpha = Traits<GGML_TYPE_F32>::alpha();
    beta = Traits<GGML_TYPE_F32>::beta();
  } else if constexpr (kCompute != GGML_TYPE_F32) {
    dst_ptr = reinterpret_cast<char*>(dst_temp.alloc(static_cast<std::size_t>(ne_dst)));
    nbd2 /= sizeof(float) / sizeof(cuda_t);
    nbd3 /= sizeof(float) / sizeof(cuda_t);
  }

  // cuBLAS takes its sizes as int: the plan checked that they fit.
  const int m = static_cast<int>(src0->ne[1]);
  const int n = static_cast<int>(src1->ne[1]);
  const int k = static_cast<int>(src0->ne[0]);
  const int lda = static_cast<int>(plan.s01);
  const int ldb = static_cast<int>(plan.s11);
  const std::size_t dst_el = ggml_type_size(dst->type);
  const int ldc = static_cast<int>(dst->nb[1] / dst_el);
  const std::int64_t ne12 = src1->ne[2];
  const std::int64_t ne13 = src1->ne[3];
  switch (plan.gemm) {
    case CublasGemm::kSgemm:
      if (plan.tf32) {
        // Sgemm's math follows the handle's mode, which stays default (exact
        // F32, G1); a TF32 product asks for TF32 per call.
        CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, src0_ptr,
                                  CUDA_R_32F, lda, src1_ptr, CUDA_R_32F, ldb, beta, dst_ptr,
                                  CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        break;
      }
      if constexpr (kCompute == GGML_TYPE_F32) {
        // Small-M F32 GEMMs (e.g. MoE router gates, m <= 256):
        // - For verify batches (n <= 32), run 8-column chunks through
        //   ggml_cuda_mul_mat_vec_f so C1/C2/C4 decode and speculative verify
        //   share the exact same F32 reduction tree as n <= 8 (mmvf) without
        //   1-ULP cuBLAS switches flipping top-k expert selection.
        // - For prefill batches (n > 1024), strip in 1024-column chunks so
        //   cuBLAS picks the same kernel across C1/C2/C4 prefill batches
        //   while still saturating wide GPUs (4x fewer launches and 4x higher
        //   SM occupancy than 256-column strips on m <= 256 router gates).
        // MMVF loads float2 from weights and input, requiring 8-byte alignment
        // on base pointers and row/channel/batch strides; 4-byte-aligned views
        // fall through to cublasSgemm.
        const auto aligned8 = [](const ggml_tensor* t) {
          return reinterpret_cast<std::uintptr_t>(t->data) % 8 == 0 && t->nb[1] % 8 == 0 &&
                 t->nb[2] % 8 == 0 && t->nb[3] % 8 == 0;
        };
        if (m <= 256 && n <= 32 && k % 2 == 0 && src0->type == GGML_TYPE_F32 &&
            src1->type == GGML_TYPE_F32 && plan.weights == CublasOperand::kDirect &&
            plan.input == CublasOperand::kDirect && lda == k && ldb == k && ldc == m &&
            src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) &&
            dst->nb[0] == sizeof(float) &&
            src0->nb[1] == static_cast<std::size_t>(lda) * sizeof(float) &&
            src1->nb[1] == static_cast<std::size_t>(ldb) * sizeof(float) &&
            dst->nb[1] == static_cast<std::size_t>(ldc) * sizeof(float) && aligned8(src0) &&
            aligned8(src1) && src0->ne[2] == 1 && src0->ne[3] == 1 && ne12 == 1 && ne13 == 1) {
          for (int col = 0; col < n; col += 8) {
            const int chunk = std::min(8, n - col);
            ggml_tensor x_chunk = *src1;
            x_chunk.ne[1] = chunk;
            x_chunk.data =
                const_cast<float*>(reinterpret_cast<const float*>(src1_ptr) +
                                   (static_cast<std::size_t>(col) * static_cast<std::size_t>(ldb)));
            ggml_tensor dst_chunk = *dst;
            dst_chunk.ne[1] = chunk;
            dst_chunk.data = reinterpret_cast<float*>(dst_ptr) +
                             (static_cast<std::size_t>(col) * static_cast<std::size_t>(ldc));
            ggml_cuda_mul_mat_vec_f(ctx, src0, &x_chunk, nullptr, &dst_chunk);
          }
          break;
        }
        const auto aligned16 = [](const void* p) {
          return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
        };
        if (m >= 1 && m <= 32 && n > 32 && k >= 128 && k % 4 == 0 && lda == k && ldb == k &&
            ldc == m && aligned16(src0_ptr) && aligned16(src1_ptr) && src0->ne[2] == 1 &&
            src0->ne[3] == 1 && ne12 == 1 && ne13 == 1) {
          const auto blocks = static_cast<unsigned>(
              (static_cast<std::uint64_t>(n) + kSmallMF32Warps - 1ULL) / kSmallMF32Warps);
          const std::size_t smem = static_cast<std::size_t>(m) * 128U * sizeof(float);
          SmallMF32GemmKernel<<<blocks, kSmallMF32Warps * 32, smem, ctx.stream()>>>(
              reinterpret_cast<const float*>(src0_ptr), reinterpret_cast<const float*>(src1_ptr),
              reinterpret_cast<float*>(dst_ptr), m, n, k);
          CUDA_CHECK(cudaGetLastError());
          break;
        }
        if (m <= 256 && n > 1024) {
          for (int col = 0; col < n; col += 1024) {
            const int chunk = std::min(1024, n - col);
            CUBLAS_CHECK(cublasSgemm(
                cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, chunk, k, static_cast<const float*>(alpha),
                reinterpret_cast<const float*>(src0_ptr), lda,
                reinterpret_cast<const float*>(src1_ptr) +
                    (static_cast<std::size_t>(col) * static_cast<std::size_t>(ldb)),
                ldb, static_cast<const float*>(beta),
                reinterpret_cast<float*>(dst_ptr) +
                    (static_cast<std::size_t>(col) * static_cast<std::size_t>(ldc)),
                ldc));
          }
          break;
        }
      }
      CUBLAS_CHECK(cublasSgemm(
          cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, static_cast<const float*>(alpha),
          reinterpret_cast<const float*>(src0_ptr), lda, reinterpret_cast<const float*>(src1_ptr),
          ldb, static_cast<const float*>(beta), reinterpret_cast<float*>(dst_ptr), ldc));
      break;
    case CublasGemm::kGemmEx:
      if constexpr (kCompute == GGML_TYPE_F16) {
        if (f16_dst && lt_ws_base != 0 && lda == k && ldb == k && ldc == m &&
            internal::TryHeuristicF16GemmOutF16(ctx, lt_ws_base, lt_ws_bytes, m, n, k, src0_ptr,
                                                src1_ptr, nullptr, dst_ptr)) {
          break;
        }
        if (!f16_dst && plan.f32_output && lt_ws_base != 0 && lda == k && ldb == k && ldc == m &&
            internal::TryHeuristicF16Gemm(ctx, lt_ws_base, lt_ws_bytes, m, n, k, src0_ptr, src1_ptr,
                                          nullptr, dst_ptr)) {
          break;
        }
      } else if constexpr (kCompute == GGML_TYPE_BF16) {
        if (plan.f32_output && lt_ws_base != 0 && lda == k && ldb == k && ldc == m &&
            internal::TryHeuristicBf16BiasGemm(ctx, lt_ws_base, lt_ws_bytes, m, n, k, src0_ptr,
                                               src1_ptr, nullptr, dst_ptr)) {
          break;
        }
      }
      CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, src0_ptr,
                                cu_data_type_a, lda, src1_ptr, cu_data_type_b, ldb, beta, dst_ptr,
                                cu_data_type, ldc, cu_compute_type, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      break;
    case CublasGemm::kGemmStridedBatchedEx: {
      // With a [0, 2, 1, 3] permutation and one channel, the matrix
      // strides come from dimension 3.
      const long long sma = src0->ne[2] == 1 ? plan.s03 : plan.s02;
      const long long smb = ne12 == 1 ? plan.s13 : plan.s12;
      const long long smc = dst->ne[2] == 1 ? static_cast<long long>(dst->nb[3] / dst_el)
                                            : static_cast<long long>(dst->nb[2] / dst_el);
      const int batch_count = static_cast<int>(ne12 * ne13);
      if constexpr (kCompute == GGML_TYPE_F16) {
        if (f16_dst && lt_ws_base != 0 &&
            LaunchHeuristicStridedBatchedF16OutF16(ctx, lt_ws_base, lt_ws_bytes, m, n, k, lda, sma,
                                                   ldb, smb, ldc, smc, batch_count, src0_ptr,
                                                   src1_ptr, dst_ptr)) {
          break;
        }
      }
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, src0_ptr, cu_data_type_a, lda, sma,
          src1_ptr, cu_data_type_b, ldb, smb, beta, dst_ptr, cu_data_type, ldc, smc, batch_count,
          cu_compute_type, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      break;
    }
    case CublasGemm::kGemmBatchedEx: {
      const std::int64_t ne23 = ne12 * ne13;
      ggml_cuda_pool_alloc<const void*> ptrs_src(ctx.pool(), static_cast<std::size_t>(2 * ne23));
      ggml_cuda_pool_alloc<void*> ptrs_dst(ctx.pool(), static_cast<std::size_t>(ne23));
      constexpr std::size_t src_type_size = sizeof(cuda_t);
      const dim3 block_dims(16, 16);
      const dim3 grid_dims(static_cast<unsigned>((ne13 + 15) / 16),
                           static_cast<unsigned>((ne12 + 15) / 16));
      k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
          src0_ptr, src1_ptr, dst_ptr, ptrs_src.get(), ptrs_dst.get(), ne12, ne13, ne23,
          static_cast<std::size_t>(plan.s02) * src_type_size,
          static_cast<std::size_t>(plan.s03) * src_type_size,
          static_cast<std::size_t>(plan.s12) * src_type_size,
          static_cast<std::size_t>(plan.s13) * src_type_size, nbd2, nbd3, ne12 / src0->ne[2],
          ne13 / src0->ne[3]);
      CUDA_CHECK(cudaGetLastError());
      if (internal::CudaErrorPending()) {
        // Upstream aborts here. The arrays may hold an earlier operation's
        // pointers, so the GEMM must not run; the run then faults.
        return;
      }
      CUBLAS_CHECK(cublasGemmBatchedEx(
          cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, ptrs_src.get(), cu_data_type_a, lda,
          ptrs_src.get() + ne23, cu_data_type_b, ldb, beta, ptrs_dst.get(), cu_data_type, ldc,
          static_cast<int>(ne23), cu_compute_type, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      break;
    }
  }

  // The compute-type output, converted to the node's F32.
  if (!f16_dst && cu_data_type != CUDA_R_32F) {
    const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(kCompute);
    to_fp32_cuda(dst_temp.get(), static_cast<float*>(dst->data), ne_dst, main_stream);
  }
}

void LaunchPlanned(ggml_backend_cuda_context& context, const CublasMulMat& plan, ggml_tensor* node,
                   std::uintptr_t lt_ws_base = 0, std::size_t lt_ws_bytes = 0) {
  switch (plan.compute) {
    case GGML_TYPE_F16:
      Launch<GGML_TYPE_F16>(context, plan, node->src[0], node->src[1], node, lt_ws_base,
                            lt_ws_bytes);
      break;
    case GGML_TYPE_BF16:
      Launch<GGML_TYPE_BF16>(context, plan, node->src[0], node->src[1], node, lt_ws_base,
                             lt_ws_bytes);
      break;
    default:
      Launch<GGML_TYPE_F32>(context, plan, node->src[0], node->src[1], node);
      break;
  }
}

}  // namespace

void internal::LaunchPlannedMulMatCublas(ggml_backend_cuda_context& context,
                                         const CublasMulMat& plan, ggml_tensor* node) {
  LaunchPlanned(context, plan, node);
}

bool internal::TryPinnedBf16Gemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                                 std::size_t ws_bytes, int m, int n, int k, const void* weights,
                                 const void* x, void* out, bool bf16_out) {
  const auto& device = ggml_cuda_info().devices[context.device];
  return TryLaunchPinnedLtGemm(context.device, context.cublas_handle(), context.stream(),
                               device.nsm, ws_base, ws_bytes, m, n, k, k, k, m, weights, x, out,
                               bf16_out ? CUDA_R_16BF : CUDA_R_32F);
}

bool internal::TryHeuristicBf16Gemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                                    std::size_t ws_bytes, int m, int n, int k, const void* weights,
                                    const void* x, void* out, bool bf16_out) {
  return TryLaunchHeuristicLtGemm(context.device, context.cublas_handle(), context.stream(),
                                  ws_base, ws_bytes, m, n, k, weights, x, out,
                                  bf16_out ? CUDA_R_16BF : CUDA_R_32F);
}

namespace {

struct LtCachedHalf {
  int device = -1;
  cublasLtHandle_t lt_h = nullptr;
  int m = 0;
  int n = 0;
  int k = 0;
  cudaDataType_t ab_type = CUDA_R_16F;
  bool with_bias = false;
  bool gelu_half_out = false;
  bool half_out = false;
  std::size_t max_ws = 0;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  cublasLtMatmulAlgo_t algo{};
  std::size_t workspace = 0;
  bool valid = false;
  std::mutex bias_mu;

  LtCachedHalf() = default;
  LtCachedHalf(const LtCachedHalf&) = delete;
  LtCachedHalf& operator=(const LtCachedHalf&) = delete;
  ~LtCachedHalf() {
    if (d != nullptr) (void)cublasLtMatrixLayoutDestroy(d);
    if (b != nullptr) (void)cublasLtMatrixLayoutDestroy(b);
    if (a != nullptr) (void)cublasLtMatrixLayoutDestroy(a);
    if (op != nullptr) (void)cublasLtMatmulDescDestroy(op);
  }
};

struct LtHalfCache {
  std::mutex mu;
  std::vector<std::unique_ptr<LtCachedHalf>> entries;
};

void BuildHalfHeuristic(int device, cublasLtHandle_t lt_h, int m, int n, int k,
                        cudaDataType_t ab_type, bool with_bias, bool gelu_half_out, bool half_out,
                        std::size_t max_ws, LtCachedHalf& entry) {
  entry.device = device;
  entry.lt_h = lt_h;
  entry.m = m;
  entry.n = n;
  entry.k = k;
  entry.ab_type = ab_type;
  entry.with_bias = with_bias;
  entry.gelu_half_out = gelu_half_out;
  entry.half_out = half_out;
  entry.max_ws = max_ws;
  const cublasOperation_t transa = CUBLAS_OP_T;
  cublasStatus_t s = cublasLtMatmulDescCreate(&entry.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulDescSetAttribute(entry.op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                       sizeof(transa));
  }
  if (s == CUBLAS_STATUS_SUCCESS && (with_bias || gelu_half_out)) {
    const cublasLtEpilogue_t ep =
        gelu_half_out ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
    const cudaDataType_t bias_type = (gelu_half_out || half_out) ? ab_type : CUDA_R_32F;
    s = cublasLtMatmulDescSetAttribute(entry.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    if (s == CUBLAS_STATUS_SUCCESS) {
      s = cublasLtMatmulDescSetAttribute(entry.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type,
                                         sizeof(bias_type));
    }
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
    s = cublasLtMatrixLayoutCreate(&entry.d, (gelu_half_out || half_out) ? ab_type : CUDA_R_32F,
                                   static_cast<std::uint64_t>(m), static_cast<std::uint64_t>(n), m);
  }
  if (s != CUBLAS_STATUS_SUCCESS) return;
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof(max_ws));
  std::array<cublasLtMatmulHeuristicResult_t, 16> results{};
  int found = 0;
  s = cublasLtMatmulAlgoGetHeuristic(lt_h, entry.op, entry.a, entry.b, entry.d, entry.d, pref,
                                     static_cast<int>(results.size()), results.data(), &found);
  (void)cublasLtMatmulPreferenceDestroy(pref);
  if (s != CUBLAS_STATUS_SUCCESS || found <= 0) return;

  const auto count = std::min(static_cast<std::size_t>(found), results.size());
  const std::size_t pick = PickBestHeuristicAlgo(results, count, max_ws);
  if (pick == results.size()) return;
  entry.algo = results[pick].algo;
  entry.workspace = results[pick].workspaceSize;
  entry.valid = true;
}

bool LaunchHeuristicHalf(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                         std::size_t ws_bytes, int m, int n, int k, cudaDataType_t ab_type,
                         const void* weights, const void* x, const void* bias_ptr, void* out,
                         bool gelu_half_out, bool half_out) {
  const auto& device = ggml_cuda_info().devices[context.device];
  const auto required_mma = ab_type == CUDA_R_16BF ? execution::kBf16Mma : execution::kF16Mma;
  if (!GGML_CUDA_CC_IS_NVIDIA(device.cc) || device.cc <= 0 ||
      (execution::FeaturesForArch(static_cast<std::uint32_t>(device.cc / 10)) & required_mma) ==
          0U ||
      n < 16) {
    return false;
  }
  if (gelu_half_out && bias_ptr == nullptr) return false;
  if (reinterpret_cast<std::uintptr_t>(weights) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(out) % 16 != 0) {
    return false;
  }
  if (bias_ptr != nullptr && reinterpret_cast<std::uintptr_t>(bias_ptr) % 16 != 0) {
    return false;
  }
  const bool with_bias = bias_ptr != nullptr;
  // Immortal heap-allocated cache (no count cap per D-055; avoids teardown race).
  static auto* const cache = new LtHalfCache();
  auto* lt_h = reinterpret_cast<cublasLtHandle_t>(context.cublas_handle());
  LtCachedHalf* entry = nullptr;
  {
    std::lock_guard<std::mutex> lock(cache->mu);
    for (const auto& item : cache->entries) {
      if (item->device == context.device && item->lt_h == lt_h && item->m == m && item->n == n &&
          item->k == k && item->ab_type == ab_type && item->with_bias == with_bias &&
          item->gelu_half_out == gelu_half_out && item->half_out == half_out &&
          item->max_ws == ws_bytes) {
        entry = item.get();
        break;
      }
    }
    if (entry == nullptr) {
      auto created = std::make_unique<LtCachedHalf>();
      BuildHalfHeuristic(context.device, lt_h, m, n, k, ab_type, with_bias, gelu_half_out, half_out,
                         ws_bytes, *created);
      cache->entries.push_back(std::move(created));
      entry = cache->entries.back().get();
    }
  }
  if (!entry->valid || entry->workspace > ws_bytes) return false;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  void* ws_ptr = entry->workspace > 0 ? reinterpret_cast<void*>(ws_base) : nullptr;
  if (with_bias) {
    std::lock_guard<std::mutex> bias_lock(entry->bias_mu);
    if (cublasLtMatmulDescSetAttribute(entry->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr,
                                       sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    return cublasLtMatmul(lt_h, entry->op, &alpha, weights, entry->a, x, entry->b, &beta, out,
                          entry->d, out, entry->d, &entry->algo, ws_ptr, entry->workspace,
                          context.stream()) == CUBLAS_STATUS_SUCCESS;
  }
  return cublasLtMatmul(lt_h, entry->op, &alpha, weights, entry->a, x, entry->b, &beta, out,
                        entry->d, out, entry->d, &entry->algo, ws_ptr, entry->workspace,
                        context.stream()) == CUBLAS_STATUS_SUCCESS;
}

struct LtCachedStridedHalf {
  int device = -1;
  cublasLtHandle_t lt_h = nullptr;
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  long long sma = 0;
  int ldb = 0;
  long long smb = 0;
  int ldc = 0;
  long long smc = 0;
  int batch_count = 0;
  std::size_t max_ws = 0;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  cublasLtMatmulAlgo_t algo{};
  std::size_t workspace = 0;
  bool valid = false;

  LtCachedStridedHalf() = default;
  LtCachedStridedHalf(const LtCachedStridedHalf&) = delete;
  LtCachedStridedHalf& operator=(const LtCachedStridedHalf&) = delete;
  ~LtCachedStridedHalf() {
    if (d != nullptr) (void)cublasLtMatrixLayoutDestroy(d);
    if (b != nullptr) (void)cublasLtMatrixLayoutDestroy(b);
    if (a != nullptr) (void)cublasLtMatrixLayoutDestroy(a);
    if (op != nullptr) (void)cublasLtMatmulDescDestroy(op);
  }
};

struct LtStridedHalfCache {
  std::mutex mu;
  std::vector<std::unique_ptr<LtCachedStridedHalf>> entries;
};

void BuildStridedHalfHeuristic(int device, cublasLtHandle_t lt_h, int m, int n, int k, int lda,
                               long long sma, int ldb, long long smb, int ldc, long long smc,
                               int batch_count, std::size_t max_ws, LtCachedStridedHalf& entry) {
  entry.device = device;
  entry.lt_h = lt_h;
  entry.m = m;
  entry.n = n;
  entry.k = k;
  entry.lda = lda;
  entry.sma = sma;
  entry.ldb = ldb;
  entry.smb = smb;
  entry.ldc = ldc;
  entry.smc = smc;
  entry.batch_count = batch_count;
  entry.max_ws = max_ws;
  const cublasOperation_t transa = CUBLAS_OP_T;
  cublasStatus_t s = cublasLtMatmulDescCreate(&entry.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatmulDescSetAttribute(entry.op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                       sizeof(transa));
  }
  const auto set_batch = [&](cublasLtMatrixLayout_t layout, long long stride) {
    const std::int64_t stride64 = stride;
    if (s == CUBLAS_STATUS_SUCCESS) {
      s = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count,
                                           sizeof(batch_count));
    }
    if (s == CUBLAS_STATUS_SUCCESS) {
      s = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &stride64, sizeof(stride64));
    }
  };
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.a, CUDA_R_16F, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(m), lda);
    set_batch(entry.a, sma);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.b, CUDA_R_16F, static_cast<std::uint64_t>(k),
                                   static_cast<std::uint64_t>(n), ldb);
    set_batch(entry.b, smb);
  }
  if (s == CUBLAS_STATUS_SUCCESS) {
    s = cublasLtMatrixLayoutCreate(&entry.d, CUDA_R_16F, static_cast<std::uint64_t>(m),
                                   static_cast<std::uint64_t>(n), ldc);
    set_batch(entry.d, smc);
  }
  if (s != CUBLAS_STATUS_SUCCESS) return;
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof(max_ws));
  std::array<cublasLtMatmulHeuristicResult_t, 16> results{};
  int found = 0;
  s = cublasLtMatmulAlgoGetHeuristic(lt_h, entry.op, entry.a, entry.b, entry.d, entry.d, pref,
                                     static_cast<int>(results.size()), results.data(), &found);
  (void)cublasLtMatmulPreferenceDestroy(pref);
  if (s != CUBLAS_STATUS_SUCCESS || found <= 0) return;

  const auto count = std::min(static_cast<std::size_t>(found), results.size());
  const std::size_t pick = PickBestHeuristicAlgo(results, count, max_ws);
  if (pick == results.size()) return;
  entry.algo = results[pick].algo;
  entry.workspace = results[pick].workspaceSize;
  entry.valid = true;
}

bool LaunchHeuristicStridedBatchedF16OutF16(ggml_backend_cuda_context& context,
                                            std::uintptr_t ws_base, std::size_t ws_bytes, int m,
                                            int n, int k, int lda, long long sma, int ldb,
                                            long long smb, int ldc, long long smc, int batch_count,
                                            const void* weights, const void* x, void* out_f16) {
  const auto& device = ggml_cuda_info().devices[context.device];
  if (!GGML_CUDA_CC_IS_NVIDIA(device.cc) || device.cc <= 0 ||
      (execution::FeaturesForArch(static_cast<std::uint32_t>(device.cc / 10)) &
       execution::kF16Mma) == 0U ||
      n < 16 || batch_count <= 0) {
    return false;
  }
  if (reinterpret_cast<std::uintptr_t>(weights) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(out_f16) % 16 != 0 || (lda % 8) != 0 || (ldb % 8) != 0 ||
      (ldc % 8) != 0 || (sma % 8) != 0 || (smb % 8) != 0 || (smc % 8) != 0) {
    return false;
  }
  // Immortal heap-allocated cache (no count cap per D-055; avoids teardown race).
  static auto* const cache = new LtStridedHalfCache();
  auto* lt_h = reinterpret_cast<cublasLtHandle_t>(context.cublas_handle());
  LtCachedStridedHalf* entry = nullptr;
  {
    std::lock_guard<std::mutex> lock(cache->mu);
    for (const auto& item : cache->entries) {
      if (item->device == context.device && item->lt_h == lt_h && item->m == m && item->n == n &&
          item->k == k && item->lda == lda && item->sma == sma && item->ldb == ldb &&
          item->smb == smb && item->ldc == ldc && item->smc == smc &&
          item->batch_count == batch_count && item->max_ws == ws_bytes) {
        entry = item.get();
        break;
      }
    }
    if (entry == nullptr) {
      auto created = std::make_unique<LtCachedStridedHalf>();
      BuildStridedHalfHeuristic(context.device, lt_h, m, n, k, lda, sma, ldb, smb, ldc, smc,
                                batch_count, ws_bytes, *created);
      cache->entries.push_back(std::move(created));
      entry = cache->entries.back().get();
    }
  }
  if (!entry->valid || entry->workspace > ws_bytes) return false;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  void* ws_ptr = entry->workspace > 0 ? reinterpret_cast<void*>(ws_base) : nullptr;
  return cublasLtMatmul(lt_h, entry->op, &alpha, weights, entry->a, x, entry->b, &beta, out_f16,
                        entry->d, out_f16, entry->d, &entry->algo, ws_ptr, entry->workspace,
                        context.stream()) == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

bool internal::TryHeuristicF16Gemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                                   std::size_t ws_bytes, int m, int n, int k, const void* weights,
                                   const void* x, const void* bias_f32, void* out) {
  return LaunchHeuristicHalf(context, ws_base, ws_bytes, m, n, k, CUDA_R_16F, weights, x, bias_f32,
                             out, /*gelu_half_out=*/false, /*half_out=*/false);
}

bool internal::TryHeuristicF16GemmOutF16(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                                         std::size_t ws_bytes, int m, int n, int k,
                                         const void* weights, const void* x, const void* bias_f16,
                                         void* out_f16) {
  return LaunchHeuristicHalf(context, ws_base, ws_bytes, m, n, k, CUDA_R_16F, weights, x, bias_f16,
                             out_f16, /*gelu_half_out=*/false, /*half_out=*/true);
}

bool internal::TryHeuristicF16GeluGemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                                       std::size_t ws_bytes, int m, int n, int k,
                                       const void* weights, const void* x, const void* bias_f16,
                                       void* out_f16) {
  return LaunchHeuristicHalf(context, ws_base, ws_bytes, m, n, k, CUDA_R_16F, weights, x, bias_f16,
                             out_f16, /*gelu_half_out=*/true, /*half_out=*/true);
}

bool internal::TryHeuristicBf16BiasGemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                                        std::size_t ws_bytes, int m, int n, int k,
                                        const void* weights, const void* x, const void* bias_f32,
                                        void* out) {
  return LaunchHeuristicHalf(context, ws_base, ws_bytes, m, n, k, CUDA_R_16BF, weights, x, bias_f32,
                             out, /*gelu_half_out=*/false, /*half_out=*/false);
}

bool internal::TryHeuristicBf16GeluGemm(ggml_backend_cuda_context& context, std::uintptr_t ws_base,
                                        std::size_t ws_bytes, int m, int n, int k,
                                        const void* weights, const void* x, const void* bias_bf16,
                                        void* out_bf16) {
  return LaunchHeuristicHalf(context, ws_base, ws_bytes, m, n, k, CUDA_R_16BF, weights, x,
                             bias_bf16, out_bf16, /*gelu_half_out=*/true, /*half_out=*/true);
}

std::vector<internal::PinnedBf16Shape> internal::PinnedBf16GemmShapes() {
  std::vector<PinnedBf16Shape> shapes;
  shapes.reserve(kGb10LtPins.size());
  for (const LtPinShape& pin : kGb10LtPins) {
    shapes.push_back({.columns = pin.m_rows, .outputs = pin.n_cols, .inputs = pin.k});
  }
  return shapes;
}

bool internal::PinnedBf16GemmAccepted(int columns, int outputs, int inputs, bool bf16_out,
                                      std::size_t ws_bytes) {
  const LtPinShape* pin = FindPin(outputs, columns, inputs);
  if (pin == nullptr) return false;
  cublasLtHandle_t lt_h = nullptr;
  if (cublasLtCreate(&lt_h) != CUBLAS_STATUS_SUCCESS) return false;
  bool accepted = false;
  {
    LtCachedPin entry;
    BuildPin(ggml_cuda_get_device(), lt_h, *pin, outputs, columns, inputs,
             bf16_out ? CUDA_R_16BF : CUDA_R_32F, entry);
    accepted = entry.valid && entry.workspace <= ws_bytes;
  }
  (void)cublasLtDestroy(lt_h);
  return accepted;
}

std::expected<CublasMulMat, KernelFailure> PlanMulMatCublas(const LaunchContext& launch,
                                                            const ggml_tensor* node) {
  if (auto checked = CheckMulMatCublasOperands(node); !checked) {
    return std::unexpected(checked.error());
  }
  // Read without a CUDA call: the table was read when the context was
  // created.
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!UpstreamSelectsCublas(node, device.cc, device.warp_size)) {
    return Rejected("upstream does not select cuBLAS for these operands");
  }
  const ggml_type compute = ComputeType(node, device.cc);
  const bool f32_out =
      F32Output(compute, device.cc, internal::IntegratedBlockScaledDevice(launch.device())) ||
      (compute != GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && !ggml_is_contiguous(node));
  return CheckMulMatCublas(node, compute, f32_out);
}

std::expected<void, KernelFailure> MulMatCublas(LaunchContext& launch, ggml_tensor* node) {
  ggml_tensor* target = node;
  auto plan = PlanMulMatCublas(launch, target);
  if (!plan) {
    return std::unexpected(plan.error());
  }
  if (launch.cublas() == nullptr) {
    // GGML would create a handle and a workspace of its own.
    return Rejected("the launch context lends no cuBLAS handle");
  }
  // The launch writes both workspaces while it reads the operands.
  for (const LaunchContext::Workspace workspace :
       {launch.workspace(), launch.cublas()->workspace()}) {
    if (auto clear = CheckClearOf(target, workspace.base, workspace.size.value()); !clear) {
      return clear;
    }
  }
  const auto lt = launch.cublas()->workspace();
  return launch.Run(base::Bytes(plan->scratch),
                    [&plan = *plan, target, lt](ggml_backend_cuda_context& context) {
                      LaunchPlanned(context, plan, target, lt.base, lt.size.value());
                    });
}

std::expected<CublasMulMat, KernelFailure> PlanMulMatCublasQ(const LaunchContext& launch,
                                                             const ggml_tensor* node) {
  if (auto checked = CheckMulMatCublasQOperands(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const ggml_type compute =
      node->op_params[0] == GGML_PREC_F32
          ? GGML_TYPE_F32
          : (fast_fp16_hardware_available(device.cc) ? GGML_TYPE_F16 : GGML_TYPE_F32);
  const ggml_type wtype = node->src[0]->type;
  const bool codebook_iq = wtype == GGML_TYPE_IQ1_S || wtype == GGML_TYPE_IQ2_XXS ||
                           wtype == GGML_TYPE_IQ2_XS || wtype == GGML_TYPE_IQ2_S ||
                           wtype == GGML_TYPE_IQ3_XXS || wtype == GGML_TYPE_IQ3_S;
  // Codebook IQ weights use FP32 accumulation (CUBLAS_COMPUTE_32F) for numerical
  // safety on large K reductions and direct F32 output without an F16 round-trip.
  const bool f32_out =
      codebook_iq ||
      F32Output(compute, device.cc, internal::IntegratedBlockScaledDevice(launch.device()));
  return CheckMulMatCublasQ(node, compute, f32_out);
}

std::expected<void, KernelFailure> MulMatCublasQ(LaunchContext& launch, ggml_tensor* target) {
  auto plan = PlanMulMatCublasQ(launch, target);
  if (!plan) {
    return std::unexpected(plan.error());
  }
  if (launch.cublas() == nullptr) {
    return Rejected("the launch context lends no cuBLAS handle");
  }
  for (const LaunchContext::Workspace workspace :
       {launch.workspace(), launch.cublas()->workspace()}) {
    if (auto clear = CheckClearOf(target, workspace.base, workspace.size.value()); !clear) {
      return clear;
    }
  }
  const auto lt = launch.cublas()->workspace();
  return launch.Run(base::Bytes(plan->scratch),
                    [&plan = *plan, target, lt](ggml_backend_cuda_context& context) {
                      LaunchPlanned(context, plan, target, lt.base, lt.size.value());
                    });
}

}  // namespace llmp::kernels::ggml
