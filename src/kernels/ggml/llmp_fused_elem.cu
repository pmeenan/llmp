// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// BF16 GEMV/GEMM, dequantization, LayerNorm/GELU/cuBLAS ViT fusions,
// TransposedW, Clamp, RoPE-ND/2D, Concat, QkvBiasRope, and IndexerSparseMask
// kernels and launchers (split from llmp_fused.cu).

#include <cooperative_groups.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

#include "base/bytes.h"
#include "common.cuh"
#include "convert.cuh"
#include "kernels/device/device_features.cuh"
#include "kernels/device/float_formats.cuh"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/imrope_section.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/ggml/moe_layout.h"
#include "kernels/ggml/mul_mat_cublas_internal.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/mxfp8_quant.cuh"
#include "kernels/ggml/norm_fused.h"
#include "kernels/ggml/rms_norm_order.cuh"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_util.h"
#include "providers/device_runtime.h"

#include "kernels/ggml/llmp_fused_common.cuh"

namespace llmp::kernels::ggml {
namespace {

// llmp.gemm.bf16's vector form (GemvBf16, up to kGemvBf16Columns
// columns): y[n, t] = W[k, n] · x[k, t], BF16 weights and activations, F32
// sums, F32 or BF16 out. Every 16-byte vector of a thread's share of its
// row is loaded before any arithmetic, so each thread keeps VPL loads in
// flight (TensorFold's lesson for these shapes: enough bytes in flight, not
// tensor cores). Two shapes (scratch microbenchmark, spark-b, 2026-09-28,
// cold weights; cuBLAS's gemv 36.0 and 31.6 us):
//   GemvBf16Rows   a warp a row, for short rows (the up product, k 320):
//                  29.2 us;
//   GemvBf16Split  a block of 256 two rows, 128 threads a row and a fixed
//                  reduction order, for long rows (the down product, k
//                  10,240): 31.3 us.
template <typename HalfT>
__device__ __forceinline__ float DotHalfx8(const uint4 a, const uint4 b, float sum) {
  if constexpr (std::is_same_v<HalfT, __half>) {
    const auto* pa = reinterpret_cast<const __half2*>(&a);
    const auto* pb = reinterpret_cast<const __half2*>(&b);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fa = __half22float2(pa[j]);
      const float2 fb = __half22float2(pb[j]);
      sum = fmaf(fa.x, fb.x, sum);
      sum = fmaf(fa.y, fb.y, sum);
    }
  } else {
    const auto* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const auto* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fa = __bfloat1622float2(pa[j]);
      const float2 fb = __bfloat1622float2(pb[j]);
      sum = fmaf(fa.x, fb.x, sum);
      sum = fmaf(fa.y, fb.y, sum);
    }
  }
  return sum;
}

template <typename Out>
__device__ __forceinline__ void StoreOut(Out* y, std::int64_t at, float v) {
  if constexpr (std::is_same_v<Out, float>) {
    y[at] = v;
  } else if constexpr (std::is_same_v<Out, __half>) {
    y[at] = __float2half_rn(v);
  } else {
    y[at] = __float2bfloat16(v);
  }
}

__device__ __forceinline__ std::uint64_t MakeL2EvictFirstPolicy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  std::uint64_t policy = 0ULL;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ uint4 LoadNoAllocEvictFirst128(const uint4* ptr, std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 out;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 "
      "{%0, %1, %2, %3}, [%4], %5;"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr), "l"(policy));
  return out;
#else
  (void)policy;
  return __ldg(ptr);
#endif
}

// Coherent variant (no .nc, memory clobber) so NVCC/ptxas never hoists
// LDG.E.*.CONSTANT ahead of ggml_cuda_pdl_sync() (RE-069, tools/pdl_audit.py).
__device__ __forceinline__ uint4 LoadCoherentNoAllocEvictFirst128(const uint4* ptr,
                                                                  std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 out;
  asm volatile(
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 "
      "{%0, %1, %2, %3}, [%4], %5;"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr), "l"(policy)
      : "memory");
  return out;
#else
  (void)policy;
  return *ptr;
#endif
}

// Coherent load without memory clobber for use after ggml_cuda_pdl_sync() and
// an initial LoadCoherentNoAllocEvictFirst128 anchor, letting ptxas freely
// pipeline LDG with FMA while keeping 0 PDL violations.
__device__ __forceinline__ uint4 LoadNoClobberEvictFirst128(const uint4* ptr,
                                                            std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 out;
  asm volatile(
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 "
      "{%0, %1, %2, %3}, [%4], %5;"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr), "l"(policy));
  return out;
#else
  (void)policy;
  return *ptr;
#endif
}

// Both are programmatic dependents (PDL): the first two weight vectors per
// thread are issued before the wait for the kernel before, which then only
// gates coherent x loads.
template <typename HalfT, int kCols, typename Out, bool kHcLo = false>
__global__ void __launch_bounds__(256)
    GemvBf16Rows(const uint4* __restrict__ w, const uint4* x, Out* y, int n, int k, int t,
                 float inv_hc = 1.0f) {
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int row = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) / 32);
  if (row >= n) {
    return;
  }
  const int vectors = k / 8;
  const uint4* wr = w + (static_cast<std::int64_t>(row) * vectors);
  const std::uint64_t evict_policy = MakeL2EvictFirstPolicy();
  uint4 cur_q{};
  uint4 nxt_q{};
  if (lane < vectors) {
    cur_q = LoadNoAllocEvictFirst128(wr + lane, evict_policy);
  }
  if (lane + 32 < vectors) {
    nxt_q = LoadNoAllocEvictFirst128(wr + lane + 32, evict_policy);
  }
  ggml_cuda_pdl_sync();
  float sum[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    sum[c] = 0.0f;
  }
  for (int v = lane; v < vectors; v += 32) {
    uint4 prefetch_q{};
    const int v_next2 = v + 64;
    if (v_next2 < vectors) {
      prefetch_q = LoadNoAllocEvictFirst128(wr + v_next2, evict_policy);
    }
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (kCols <= 2 || c < t) {
        const uint4 xv = x[(static_cast<std::int64_t>(c) * vectors) + v];
        sum[c] = DotHalfx8<HalfT>(cur_q, xv, sum[c]);
      }
    }
    cur_q = nxt_q;
    nxt_q = prefetch_q;
  }
  ggml_cuda_pdl_lc();
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols <= 2 || c < t) {
      sum[c] = WarpSum(sum[c]);
      if (lane == 0) {
        const float val = kHcLo ? Silu(sum[c] * inv_hc) : sum[c];
        StoreOut(y, (static_cast<std::int64_t>(c) * n) + row, val);
      }
    }
  }
}

// 1 row per 128-thread block (4 warps/row, exact same reduction order as the
// prior 2-rows/256-thread form) for 2x finer grid granularity and balanced SM
// utilization across arbitrary SM counts. When kPrefetch4 is true (small-N,
// deep-K decode shapes where n < sms * 8 && k >= 2048), widens the weight
// prefetch ring from 2 to 4 uint4s (64 B/thread in flight) while keeping the
// exact same per-thread accumulation order (D-092 row_invariant).
constexpr int kGemvSplitThreads = 128;
template <typename HalfT, int kCols, typename Out, bool kHcLo = false, bool kPrefetch4 = false>
__global__ void __launch_bounds__(kGemvSplitThreads)
    GemvBf16Split(const uint4* __restrict__ w, const uint4* x, Out* y, int n, int k, int t,
                  float inv_hc = 1.0f) {
  constexpr int kPer = kGemvSplitThreads;
  constexpr int kWarpsPer = kPer / 32;
  __shared__ float part[kCols][kWarpsPer];
  const int sub = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.x);
  if (row >= n) {
    return;
  }
  const int vectors = k / 8;
  const uint4* wr = w + (static_cast<std::int64_t>(row) * vectors);
  const std::uint64_t evict_policy = MakeL2EvictFirstPolicy();
  uint4 cur_q{};
  uint4 nxt_q{};
  uint4 q2{};
  uint4 q3{};
  if (sub < vectors) {
    cur_q = LoadNoAllocEvictFirst128(wr + sub, evict_policy);
  }
  if (sub + kPer < vectors) {
    nxt_q = LoadNoAllocEvictFirst128(wr + sub + kPer, evict_policy);
  }
  if constexpr (kPrefetch4) {
    if (sub + (2 * kPer) < vectors) {
      q2 = LoadNoAllocEvictFirst128(wr + sub + (2 * kPer), evict_policy);
    }
    if (sub + (3 * kPer) < vectors) {
      q3 = LoadNoAllocEvictFirst128(wr + sub + (3 * kPer), evict_policy);
    }
  }
  ggml_cuda_pdl_sync();
  float sum[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    sum[c] = 0.0f;
  }
  for (int v = sub; v < vectors; v += kPer) {
    uint4 prefetch_q{};
    const int v_next = v + ((kPrefetch4 ? 4 : 2) * kPer);
    if (v_next < vectors) {
      prefetch_q = LoadNoAllocEvictFirst128(wr + v_next, evict_policy);
    }
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (kCols <= 2 || c < t) {
        const uint4 xv = x[(static_cast<std::int64_t>(c) * vectors) + v];
        sum[c] = DotHalfx8<HalfT>(cur_q, xv, sum[c]);
      }
    }
    if constexpr (kPrefetch4) {
      cur_q = nxt_q;
      nxt_q = q2;
      q2 = q3;
      q3 = prefetch_q;
    } else {
      cur_q = nxt_q;
      nxt_q = prefetch_q;
    }
  }
  ggml_cuda_pdl_lc();
  const int warp = sub / 32;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols <= 2 || c < t) {
      sum[c] = WarpSum(sum[c]);
      if ((sub & 31) == 0) {
        part[c][warp] = sum[c];
      }
    }
  }
  __syncthreads();
  if (sub < t) {
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarpsPer; ++i) {
      total += part[sub][i];
    }
    const float val = kHcLo ? Silu(total * inv_hc) : total;
    StoreOut(y, (static_cast<std::int64_t>(sub) * n) + row, val);
  }
}

// Split-K partial reduction for tiny-N BF16/F16 GEMVs (n < sms): splits the
// K-vector range across `split_k` CTAs per output row so small matrices
// saturate all device SMs (queried from DeviceCapabilities / nsm).
template <typename HalfT, int kCols>
__global__ void __launch_bounds__(kGemvSplitThreads)
    GemvBf16SplitKPartKernel(const uint4* __restrict__ w, const uint4* x, float* __restrict__ part,
                             int n, int k, int t, int split_k) {
  constexpr int kPer = kGemvSplitThreads;
  constexpr int kWarpsPer = kPer / 32;
  __shared__ float sh_part[kCols][kWarpsPer];
  const int sub = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  if (row >= n || sk >= split_k) {
    return;
  }
  const int vectors = k / 8;
  const int v_beg = (vectors * sk) / split_k;
  const int v_end = (vectors * (sk + 1)) / split_k;
  const uint4* wr = w + (static_cast<std::int64_t>(row) * vectors);
  const std::uint64_t evict_policy = MakeL2EvictFirstPolicy();
  uint4 cur_q{};
  uint4 nxt_q{};
  if (v_beg + sub < v_end) {
    cur_q = LoadNoAllocEvictFirst128(wr + v_beg + sub, evict_policy);
  }
  if (v_beg + sub + kPer < v_end) {
    nxt_q = LoadNoAllocEvictFirst128(wr + v_beg + sub + kPer, evict_policy);
  }
  ggml_cuda_pdl_sync();
  float sum[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    sum[c] = 0.0f;
  }
  for (int v = v_beg + sub; v < v_end; v += kPer) {
    uint4 prefetch_q{};
    const int v_next = v + (2 * kPer);
    if (v_next < v_end) {
      prefetch_q = LoadNoAllocEvictFirst128(wr + v_next, evict_policy);
    }
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (kCols <= 2 || c < t) {
        const uint4 xv = x[(static_cast<std::int64_t>(c) * vectors) + v];
        sum[c] = DotHalfx8<HalfT>(cur_q, xv, sum[c]);
      }
    }
    cur_q = nxt_q;
    nxt_q = prefetch_q;
  }
  ggml_cuda_pdl_lc();
  const int warp = sub / 32;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols <= 2 || c < t) {
      sum[c] = WarpSum(sum[c]);
      if ((sub & 31) == 0) {
        sh_part[c][warp] = sum[c];
      }
    }
  }
  __syncthreads();
  if (sub < t) {
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarpsPer; ++i) {
      total += sh_part[sub][i];
    }
    part[(((static_cast<std::int64_t>(row) * split_k) + sk) * kCols) + sub] = total;
  }
}

template <int kCols, typename Out, bool kHcLo = false>
__global__ void __launch_bounds__(32)
    GemvBf16SplitKReduceKernel(const float* part, Out* y, int n, int t, int split_k,
                               float inv_hc = 1.0f) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= n) {
    return;
  }
  ggml_cuda_pdl_sync();
  const float* row_part = part + (static_cast<std::int64_t>(row) * split_k * kCols);
  float total = 0.0f;
  if (lane < t) {
    for (int sk = 0; sk < split_k; ++sk) {
      total += row_part[(sk * kCols) + lane];
    }
  }
  ggml_cuda_pdl_lc();
  if (lane < t) {
    const float val = kHcLo ? Silu(total * inv_hc) : total;
    StoreOut(y, (static_cast<std::int64_t>(lane) * n) + row, val);
  }
}

template <typename HalfT, int kCols, typename Out, bool kHcLo = false>
void LaunchGemvBf16Cols(const uint4* w, const uint4* x, Out* y, int n, int k, int t, float inv_hc,
                        int sms, ggml_backend_cuda_context& context) {
  cudaStream_t s = context.stream();
  const int vectors = k / 8;
  const auto rows_grid = static_cast<unsigned>((n + 7) / 8);
  const auto split_grid = static_cast<unsigned>(n);
  if (vectors <= 32 * 12) {
    ggml_cuda_kernel_launch(GemvBf16Rows<HalfT, kCols, Out, kHcLo>,
                            ggml_cuda_kernel_launch_params(dim3(rows_grid), dim3(256), 0, s), w, x,
                            y, n, k, t, inv_hc);
  } else {
    const int split_k = GemvBf16SplitK(n, k, sms);
    if (split_k > 1) {
      ggml_cuda_pool_alloc<float> partial(
          context.pool(), static_cast<std::size_t>(n) * static_cast<std::size_t>(split_k) * kCols);
      ggml_cuda_kernel_launch(
          GemvBf16SplitKPartKernel<HalfT, kCols>,
          ggml_cuda_kernel_launch_params(dim3(split_grid, static_cast<unsigned>(split_k)),
                                         dim3(kGemvSplitThreads), 0, s),
          w, x, partial.get(), n, k, t, split_k);
      ggml_cuda_kernel_launch(GemvBf16SplitKReduceKernel<kCols, Out, kHcLo>,
                              ggml_cuda_kernel_launch_params(dim3(split_grid), dim3(32), 0, s),
                              partial.get(), y, n, t, split_k, inv_hc);
      return;
    }
    if constexpr (kCols <= 2) {
      if (sms > 0 && n < sms * 8 && k >= 2048) {
        ggml_cuda_kernel_launch(
            GemvBf16Split<HalfT, kCols, Out, kHcLo, true>,
            ggml_cuda_kernel_launch_params(dim3(split_grid), dim3(kGemvSplitThreads), 0, s), w, x,
            y, n, k, t, inv_hc);
        return;
      }
    }
    ggml_cuda_kernel_launch(
        GemvBf16Split<HalfT, kCols, Out, kHcLo, false>,
        ggml_cuda_kernel_launch_params(dim3(split_grid), dim3(kGemvSplitThreads), 0, s), w, x, y, n,
        k, t, inv_hc);
  }
}

// Both kernels load W before ggml_cuda_pdl_sync, while the kernel before may
// still run: W must be resident before the step and written by no kernel
// of it. The lowering gives the vector form only a weight leaf (lower.cc,
// the hyper-connections' products); anything else takes GemmBf16's other
// paths.
template <typename HalfT, typename Out, bool kHcLo = false>
void LaunchGemvBf16As(const ggml_tensor* node, void* y_ptr, float inv_hc, int sms,
                      ggml_backend_cuda_context& context) {
  const auto* w = static_cast<const uint4*>(node->src[0]->data);
  const auto* x = static_cast<const uint4*>(node->src[1]->data);
  auto* y = static_cast<Out*>(y_ptr);
  const int k = static_cast<int>(node->src[0]->ne[0]);
  const int n = static_cast<int>(node->src[0]->ne[1]);
  const int t = static_cast<int>(node->src[1]->ne[1]);
  if (t <= 1) {
    LaunchGemvBf16Cols<HalfT, 1, Out, kHcLo>(w, x, y, n, k, t, inv_hc, sms, context);
  } else if (t == 2) {
    LaunchGemvBf16Cols<HalfT, 2, Out, kHcLo>(w, x, y, n, k, t, inv_hc, sms, context);
  } else if (t <= 4) {
    LaunchGemvBf16Cols<HalfT, 4, Out, kHcLo>(w, x, y, n, k, t, inv_hc, sms, context);
  } else {
    LaunchGemvBf16Cols<HalfT, 8, Out, kHcLo>(w, x, y, n, k, t, inv_hc, sms, context);
  }
}

void LaunchGemvBf16(const ggml_tensor* node, int sms, ggml_backend_cuda_context& context) {
  if (node->src[0]->type == GGML_TYPE_F16) {
    if (node->type == GGML_TYPE_F16) {
      LaunchGemvBf16As<__half, __half, false>(node, node->data, 1.0f, sms, context);
    } else {
      LaunchGemvBf16As<__half, float, false>(node, node->data, 1.0f, sms, context);
    }
  } else if (node->type == GGML_TYPE_BF16) {
    LaunchGemvBf16As<__nv_bfloat16, __nv_bfloat16, false>(node, node->data, 1.0f, sms, context);
  } else {
    LaunchGemvBf16As<__nv_bfloat16, float, false>(node, node->data, 1.0f, sms, context);
  }
}

// Fused decode/verify BF16/F16 hc_up GEMV + 4-stream HcMix epilogue (t <= 8).
// 128 threads/CTA (4 warps = 4 HC streams for 1 output column per CTA) so
// grid = width saturates device SMs (e.g. width=64 -> 64 CTAs on 48 SMs) with
// 4x lower per-warp register pressure and 1 warp per (stream, col).
template <typename HalfT, int kCols, bool kRoundedOut>
__global__ void __launch_bounds__(kGemvHcFoldThreads)
    GemvBf16HcFoldKernel(const uint4* w, const uint4* x, const HalfT* xn, void* __restrict__ y_raw,
                         int width, int k, int t) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int stream_id = static_cast<int>(threadIdx.x) >> 5;  // 0..3 = HC stream
  const int col = static_cast<int>(blockIdx.x);
  const int vectors = k / 8;
  const std::uint64_t evict_policy = MakeL2EvictFirstPolicy();
  const uint4* wr = w + (static_cast<std::int64_t>((stream_id * width) + col) * vectors);
  if (col < width && lane < vectors) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(wr + lane));
  }
  ggml_cuda_pdl_sync();
  uint4 cur_q = (col < width && lane < vectors)
                    ? (stream_id == 0 ? LoadCoherentNoAllocEvictFirst128(wr + lane, evict_policy)
                                      : LoadNoClobberEvictFirst128(wr + lane, evict_policy))
                    : make_uint4(0U, 0U, 0U, 0U);
  float sum[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    sum[c] = 0.0f;
  }
  if (col < width) {
    for (int v = lane; v < vectors; v += 32) {
      uint4 nxt_q{};
      const int v_next = v + 32;
      if (v_next < vectors) {
        nxt_q = LoadNoClobberEvictFirst128(wr + v_next, evict_policy);
      }
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (kCols <= 2 || c < t) {
          const uint4 xv = x[(static_cast<std::int64_t>(c) * vectors) + v];
          sum[c] = DotHalfx8<HalfT>(cur_q, xv, sum[c]);
        }
      }
      if (v_next < vectors) {
        cur_q = nxt_q;
      }
    }
  }
  __shared__ float g_smem[kCols][4];
  __shared__ float xn_smem[kCols][4];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols <= 2 || c < t) {
      const float g = WarpSum(sum[c]);
      if (col < width && lane == 0) {
        float g_half = 0.0f;
        if constexpr (std::is_same_v<HalfT, __half>) {
          g_half = __half2float(__float2half_rn(g));
        } else {
          g_half = __bfloat162float(__float2bfloat16(g));
        }
        const std::int64_t idx = ((static_cast<std::int64_t>(c) * 4 + stream_id) * width) + col;
        float v_xn = 0.0f;
        if constexpr (std::is_same_v<HalfT, __half>) {
          v_xn = __half2float(xn[idx]);
        } else {
          v_xn = __bfloat162float(xn[idx]);
        }
        g_smem[c][stream_id] = g_half;
        xn_smem[c][stream_id] = v_xn;
      }
    }
  }
  ggml_cuda_pdl_lc();
  __syncthreads();
  if (col < width && stream_id == 0 && lane < t) {
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      acc = fmaf(xn_smem[lane][s], Sigmoid(g_smem[lane][s]), acc);
    }
    acc *= 0.25f;
    const std::int64_t out_idx = (static_cast<std::int64_t>(lane) * width) + col;
    if constexpr (kRoundedOut) {
      if constexpr (std::is_same_v<HalfT, __half>) {
        static_cast<__half*>(y_raw)[out_idx] = __float2half_rn(acc);
      } else {
        static_cast<__nv_bfloat16*>(y_raw)[out_idx] = __float2bfloat16(acc);
      }
    } else {
      static_cast<float*>(y_raw)[out_idx] = acc;
    }
  }
}

}  // namespace

namespace {
template <typename HalfT>
__device__ __forceinline__ HalfT FloatToHalf(float v) {
  if constexpr (std::is_same_v<HalfT, __half>) {
    return __float2half_rn(v);
  } else {
    return __float2bfloat16(v);
  }
}

template <typename HalfT>
__global__ void __launch_bounds__(256)
    DequantAffineToHalfKernel(const std::uint8_t* __restrict__ codes,
                              const std::uint8_t* __restrict__ scales,
                              const std::uint8_t* __restrict__ biases, HalfT* __restrict__ out,
                              std::uint32_t k, std::uint32_t n, std::uint32_t bits,
                              std::uint32_t group, std::uint32_t scale_elem,
                              std::uint32_t zero_point, std::uint32_t row_bytes,
                              std::uint32_t scale_row_bytes, std::uint32_t bias_row_bytes) {
  const std::uint32_t segs_per_row = k >> 4U;
  const std::uint64_t total_segs = static_cast<std::uint64_t>(n) * segs_per_row;
  for (std::uint64_t idx = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       idx < total_segs; idx += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const std::uint32_t row = static_cast<std::uint32_t>(idx / segs_per_row);
    const std::uint32_t seg =
        static_cast<std::uint32_t>(idx - (static_cast<std::uint64_t>(row) * segs_per_row));
    const std::uint32_t g = (seg << 4U) / group;
    const std::uint64_t srow = static_cast<std::uint64_t>(row) * scale_row_bytes;
    float s = 0.0f;
    if (scale_elem == 3U) {
      s = __ldg(reinterpret_cast<const float*>(scales + srow + (g * 4U)));
    } else if (scale_elem == 2U) {
      const auto u = __ldg(reinterpret_cast<const unsigned short*>(scales + srow + (g * 2U)));
      s = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
    } else {
      const auto u = __ldg(reinterpret_cast<const unsigned short*>(scales + srow + (g * 2U)));
      s = __half2float(__ushort_as_half(u));
    }
    std::int32_t z = 0;
    float b = 0.0f;
    if (zero_point != 0U) {
      if (biases == nullptr) {
        z = static_cast<std::int32_t>(1U << (bits - 1U));
      } else {
        const std::uint8_t* z_base = biases + (static_cast<std::uint64_t>(row) * bias_row_bytes);
        if (bits == 4U) {
          const std::uint32_t zb = __ldg(z_base + (g >> 1U));
          z = static_cast<std::int32_t>((g & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U));
        } else if (bits == 8U) {
          z = static_cast<std::int32_t>(__ldg(z_base + g));
        } else {
          const std::uint64_t bit = static_cast<std::uint64_t>(g) * bits;
          const std::uint64_t byte_at = bit >> 3U;
          const std::uint32_t sh = static_cast<std::uint32_t>(bit & 7U);
          std::uint32_t raw = static_cast<std::uint32_t>(__ldg(z_base + byte_at)) >> sh;
          if (sh + bits > 8U) {
            raw |= static_cast<std::uint32_t>(__ldg(z_base + byte_at + 1U)) << (8U - sh);
          }
          z = static_cast<std::int32_t>(raw & ((1U << bits) - 1U));
        }
      }
    } else if (biases != nullptr) {
      const std::uint64_t brow = static_cast<std::uint64_t>(row) * bias_row_bytes;
      if (scale_elem == 3U) {
        b = __ldg(reinterpret_cast<const float*>(biases + brow + (g * 4U)));
      } else if (scale_elem == 2U) {
        const auto u = __ldg(reinterpret_cast<const unsigned short*>(biases + brow + (g * 2U)));
        b = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
      } else {
        const auto u = __ldg(reinterpret_cast<const unsigned short*>(biases + brow + (g * 2U)));
        b = __half2float(__ushort_as_half(u));
      }
    }
    float v[16];
    if (bits == 8U) {
      const auto* src = codes + (static_cast<std::uint64_t>(row) * row_bytes) + (seg * 16U);
      const uint4 c = __ldg(reinterpret_cast<const uint4*>(src));
      const std::uint32_t w[4] = {c.x, c.y, c.z, c.w};
      if (zero_point != 0U) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const std::uint32_t code = (w[i >> 2] >> (8 * (i & 3))) & 0xFFU;
          v[i] = s * static_cast<float>(static_cast<std::int32_t>(code) - z);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const std::uint32_t code = (w[i >> 2] >> (8 * (i & 3))) & 0xFFU;
          v[i] = fmaf(s, static_cast<float>(code), b);
        }
      }
    } else if (bits == 4U) {
      const auto* src = codes + (static_cast<std::uint64_t>(row) * row_bytes) + (seg * 8U);
      const uint2 c = __ldg(reinterpret_cast<const uint2*>(src));
      if (zero_point != 0U) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.x >> (8 * i)) & 0xFFU;
          v[2 * i] = s * static_cast<float>(static_cast<std::int32_t>(pair & 15U) - z);
          v[(2 * i) + 1] = s * static_cast<float>(static_cast<std::int32_t>(pair >> 4U) - z);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.y >> (8 * i)) & 0xFFU;
          v[8 + (2 * i)] = s * static_cast<float>(static_cast<std::int32_t>(pair & 15U) - z);
          v[8 + (2 * i) + 1] = s * static_cast<float>(static_cast<std::int32_t>(pair >> 4U) - z);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.x >> (8 * i)) & 0xFFU;
          v[2 * i] = fmaf(s, static_cast<float>(pair & 15U), b);
          v[(2 * i) + 1] = fmaf(s, static_cast<float>(pair >> 4U), b);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t pair = (c.y >> (8 * i)) & 0xFFU;
          v[8 + (2 * i)] = fmaf(s, static_cast<float>(pair & 15U), b);
          v[8 + (2 * i) + 1] = fmaf(s, static_cast<float>(pair >> 4U), b);
        }
      }
    } else {
      const auto* src = reinterpret_cast<const unsigned short*>(
          codes + (static_cast<std::uint64_t>(row) * row_bytes) +
          (static_cast<std::uint64_t>(seg) * 2U * bits));
      std::uint32_t w[4] = {0U, 0U, 0U, 0U};
      for (std::uint32_t i = 0; i < bits; ++i) {
        const std::uint32_t h = __ldg(src + i);
        w[i >> 1U] |= h << ((i & 1U) * 16U);
      }
      const std::uint32_t mask = (1U << bits) - 1U;
      if (zero_point != 0U) {
#pragma unroll
        for (std::uint32_t i = 0; i < 16U; ++i) {
          const std::uint32_t bit = i * bits;
          const std::uint32_t wi = bit >> 5U;
          const std::uint32_t sh = bit & 31U;
          std::uint32_t raw = w[wi] >> sh;
          if (sh + bits > 32U) raw |= w[wi + 1U] << (32U - sh);
          v[i] = s * static_cast<float>(static_cast<std::int32_t>(raw & mask) - z);
        }
      } else {
#pragma unroll
        for (std::uint32_t i = 0; i < 16U; ++i) {
          const std::uint32_t bit = i * bits;
          const std::uint32_t wi = bit >> 5U;
          const std::uint32_t sh = bit & 31U;
          std::uint32_t raw = w[wi] >> sh;
          if (sh + bits > 32U) raw |= w[wi + 1U] << (32U - sh);
          v[i] = fmaf(s, static_cast<float>(raw & mask), b);
        }
      }
    }
    HalfT packed[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      packed[i] = FloatToHalf<HalfT>(v[i]);
    }
    auto* dst = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(row) * k) + (seg << 4U));
    const auto* src_u4 = reinterpret_cast<const uint4*>(packed);
    dst[0] = src_u4[0];
    dst[1] = src_u4[1];
  }
}

}  // namespace

void DequantAffineWeightToHalf(const ggml_tensor* marker, const HcAffineWeightMeta& meta, void* dst,
                               bool is_f16, cudaStream_t s) {
  const auto* codes = static_cast<const std::uint8_t*>(marker->src[meta.codes_src]->data);
  const auto* scales = static_cast<const std::uint8_t*>(marker->src[meta.scales_src]->data);
  const auto* biases = meta.has_bias != 0
                           ? static_cast<const std::uint8_t*>(marker->src[meta.bias_src]->data)
                           : nullptr;
  const std::uint64_t total_segs = static_cast<std::uint64_t>(meta.n) * (meta.k >> 4U);
  const unsigned blocks =
      static_cast<unsigned>(std::min<std::uint64_t>((total_segs + 255U) / 256U, 65535U));
  if (is_f16) {
    DequantAffineToHalfKernel<__half>
        <<<blocks, 256, 0, s>>>(codes, scales, biases, static_cast<__half*>(dst), meta.k, meta.n,
                                meta.bits, meta.group, meta.scale_elem, meta.zero_point,
                                meta.row_bytes, meta.scale_row_bytes, meta.bias_row_bytes);
  } else {
    DequantAffineToHalfKernel<__nv_bfloat16>
        <<<blocks, 256, 0, s>>>(codes, scales, biases, static_cast<__nv_bfloat16*>(dst), meta.k,
                                meta.n, meta.bits, meta.group, meta.scale_elem, meta.zero_point,
                                meta.row_bytes, meta.scale_row_bytes, meta.bias_row_bytes);
  }
}

namespace {
template <typename HalfT>
__global__ void __launch_bounds__(256)
    HcFoldRoundWaveKernel(const float* __restrict__ src, HalfT* __restrict__ dst, std::int64_t n) {
  for (std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = FloatToHalf<HalfT>(src[i]);
  }
}

}  // namespace

void DequantGgmlWeightToHalf(const ggml_tensor* w, void* dst, bool is_f16, cudaStream_t s) {
  const std::int64_t ne = ggml_nelements(w);
  if (is_f16) {
    to_fp16_cuda_t conv = ggml_get_to_fp16_cuda(w->type);
    conv(w->data, static_cast<half*>(dst), ne, s);
  } else {
    to_bf16_cuda_t conv = ggml_get_to_bf16_cuda(w->type);
    conv(w->data, static_cast<nv_bfloat16*>(dst), ne, s);
  }
}

void LaunchHcFoldRoundWave(const float* src, void* dst, std::int64_t n, bool is_f16,
                           unsigned blocks, cudaStream_t s) {
  if (is_f16) {
    HcFoldRoundWaveKernel<__half><<<blocks, 256, 0, s>>>(src, static_cast<__half*>(dst), n);
  } else {
    HcFoldRoundWaveKernel<__nv_bfloat16>
        <<<blocks, 256, 0, s>>>(src, static_cast<__nv_bfloat16*>(dst), n);
  }
}

bool TryLaunchGemvBf16HcFold(const void* w_up_data, const void* lob_data, const void* xn_data,
                              void* y_data, int t, int width, int k, bool is_f16, bool rounded,
                              cudaStream_t s) {
  if (t > static_cast<int>(kGemvBf16Columns)) {
    return false;
  }
  const auto dispatch = [&]<typename HalfT>() {
    const auto grid = static_cast<unsigned>(width);
    const ggml_cuda_kernel_launch_params params(dim3(grid), dim3(kGemvHcFoldThreads), 0, s);
    const auto go = [&](auto kernel) {
      ggml_cuda_kernel_launch(kernel, params, static_cast<const uint4*>(w_up_data),
                              static_cast<const uint4*>(lob_data),
                              static_cast<const HalfT*>(xn_data), y_data, width, k, t);
    };
    if (rounded) {
      if (t <= 1) {
        go(GemvBf16HcFoldKernel<HalfT, 1, true>);
      } else if (t == 2) {
        go(GemvBf16HcFoldKernel<HalfT, 2, true>);
      } else if (t <= 4) {
        go(GemvBf16HcFoldKernel<HalfT, 4, true>);
      } else {
        go(GemvBf16HcFoldKernel<HalfT, 8, true>);
      }
    } else {
      if (t <= 1) {
        go(GemvBf16HcFoldKernel<HalfT, 1, false>);
      } else if (t == 2) {
        go(GemvBf16HcFoldKernel<HalfT, 2, false>);
      } else if (t <= 4) {
        go(GemvBf16HcFoldKernel<HalfT, 4, false>);
      } else {
        go(GemvBf16HcFoldKernel<HalfT, 8, false>);
      }
    }
  };
  if (is_f16) {
    dispatch.template operator()<__half>();
  } else {
    dispatch.template operator()<__nv_bfloat16>();
  }
  return true;
}

std::expected<void, KernelFailure> RunGemmBf16Quant(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGemmBf16Quant(node); !checked) {
    return checked;
  }
  if (launch.cublas() == nullptr) {
    return Refused("the launch context lends no cuBLAS handle");
  }
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const bool is_f16 = x->type == GGML_TYPE_F16;
  const bool out_half = node->type == x->type;
  if (is_f16 ? (ggml_get_to_fp16_cuda(w->type) == nullptr)
             : (ggml_get_to_bf16_cuda(w->type) == nullptr)) {
    return Refused("no GPU half dequantizer for quantized weight type");
  }
  const auto lt = launch.cublas()->workspace();
  if (auto clear = CheckClearOf(node, lt.base, lt.size.value()); !clear) {
    return clear;
  }
  auto scratch = PlanGemmBf16Quant(node);
  if (!scratch) return std::unexpected(scratch.error());
  const int k = static_cast<int>(w->ne[0]);
  const int n = static_cast<int>(w->ne[1]);
  const int m = static_cast<int>(x->ne[1]);
  const std::uint64_t scratch_bytes = *scratch;
  return launch.Run(base::Bytes(scratch_bytes),
                    [node, w, x, lt, k, n, m, is_f16, out_half,
                     scratch_bytes](ggml_backend_cuda_context& context) {
                      ggml_cuda_pool_alloc<std::uint8_t> pool(
                          context.pool(), static_cast<std::size_t>(scratch_bytes));
                      void* w_half = pool.get();
                      DequantGgmlWeightToHalf(w, w_half, is_f16, context.stream());
                      LaunchBf16GemmWave(context, lt.base, lt.size.value(), w_half, x->data,
                                         node->data, n, m, k, is_f16, out_half);
                    });
}

std::expected<void, KernelFailure> RunGemmBf16QuantHcFold(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckGemmBf16QuantHcFold(node); !checked) {
    return checked;
  }
  const ggml_tensor* w = node->src[0];
  const bool is_f16 = node->src[1]->type == GGML_TYPE_F16;
  if (is_f16 ? (ggml_get_to_fp16_cuda(w->type) == nullptr)
             : (ggml_get_to_bf16_cuda(w->type) == nullptr)) {
    return Refused("no GPU half dequantizer for quantized hc_fold weight type");
  }
  auto scratch = PlanGemmBf16QuantHcFold(node);
  if (!scratch) return std::unexpected(scratch.error());
  const int width = static_cast<int>(LlmpOpInt(node, 1));
  const int t = static_cast<int>(LlmpOpInt(node, 2));
  const bool rounded = LlmpOpInt(node, 3) == 1;
  const int k = static_cast<int>(w->ne[0]);
  const std::uint64_t scratch_bytes = *scratch;
  return launch.Run(
      base::Bytes(scratch_bytes),
      [node, w, width, t, rounded, k, is_f16, scratch_bytes](ggml_backend_cuda_context& context) {
        cudaStream_t s = context.stream();
        ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(),
                                                static_cast<std::size_t>(scratch_bytes));
        void* w_half = pool.get();
        DequantGgmlWeightToHalf(w, w_half, is_f16, s);
        LaunchBf16GemmHcFoldDispatch(w_half, node->src[1]->data, node->src[2]->data, node->data, t,
                                     width, k, is_f16, rounded, false, false, s);
      });
}

std::expected<std::uint64_t, KernelFailure> PlanGemvBf16HcLo(const LaunchContext& launch,
                                                             const ggml_tensor* mm,
                                                             const ggml_tensor* hc_lo) {
  if (auto checked = CheckGemvBf16HcLo(mm, hc_lo); !checked) {
    return std::unexpected(checked.error());
  }
  const int sms = ggml_cuda_info().devices[launch.device()].nsm;
  return GemvBf16SplitKScratchBytes(static_cast<int>(mm->src[0]->ne[1]),
                                    static_cast<int>(mm->src[0]->ne[0]),
                                    static_cast<int>(mm->src[1]->ne[1]), sms);
}

std::expected<void, KernelFailure> RunGemvBf16HcLo(LaunchContext& launch, ggml_tensor* mm,
                                                   ggml_tensor* hc_lo) {
  if (auto checked = CheckGemvBf16HcLo(mm, hc_lo); !checked) {
    return checked;
  }
  const float inv_hc = LlmpOpEps(hc_lo);
  const int sms = ggml_cuda_info().devices[launch.device()].nsm;
  const std::uint64_t scratch = GemvBf16SplitKScratchBytes(
      static_cast<int>(mm->src[0]->ne[1]), static_cast<int>(mm->src[0]->ne[0]),
      static_cast<int>(mm->src[1]->ne[1]), sms);
  return launch.Run(base::Bytes(scratch), [mm, hc_lo, inv_hc,
                                           sms](ggml_backend_cuda_context& context) {
    if (mm->src[0]->type == GGML_TYPE_F16) {
      LaunchGemvBf16As<__half, __half, true>(mm, hc_lo->data, inv_hc, sms, context);
    } else {
      LaunchGemvBf16As<__nv_bfloat16, __nv_bfloat16, true>(mm, hc_lo->data, inv_hc, sms, context);
    }
  });
}

std::expected<void, KernelFailure> RunGemmBf16HcFold(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGemmBf16HcFold(node); !checked) {
    return checked;
  }
  const int width = static_cast<int>(LlmpOpInt(node, 1));
  const int t = static_cast<int>(LlmpOpInt(node, 2));
  const bool rounded = LlmpOpInt(node, 3) == 1;
  const int k = static_cast<int>(node->src[0]->ne[0]);
  const bool is_f16 = node->src[0]->type == GGML_TYPE_F16;
  return launch.Run(
      base::Bytes(0), [node, width, t, rounded, k, is_f16](ggml_backend_cuda_context& context) {
        LaunchBf16GemmHcFoldDispatch(node->src[0]->data, node->src[1]->data, node->src[2]->data,
                                     node->data, t, width, k, is_f16, rounded, false, true,
                                     context.stream());
      });
}

std::expected<std::uint64_t, KernelFailure> PlanGemmBf16(const LaunchContext& launch,
                                                         const ggml_tensor* node) {
  if (auto checked = CheckGemmBf16(node); !checked) {
    return std::unexpected(checked.error());
  }
  if (!UsesGemvBf16Vector(node)) {
    return std::uint64_t{0};
  }
  const int sms = ggml_cuda_info().devices[launch.device()].nsm;
  return GemvBf16SplitKScratchBytes(static_cast<int>(node->src[0]->ne[1]),
                                    static_cast<int>(node->src[0]->ne[0]),
                                    static_cast<int>(node->src[1]->ne[1]), sms);
}

std::expected<void, KernelFailure> RunGemmBf16(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGemmBf16(node); !checked) {
    return checked;
  }
  if (UsesGemvBf16Vector(node)) {
    const int sms = ggml_cuda_info().devices[launch.device()].nsm;
    const std::uint64_t scratch = GemvBf16SplitKScratchBytes(
        static_cast<int>(node->src[0]->ne[1]), static_cast<int>(node->src[0]->ne[0]),
        static_cast<int>(node->src[1]->ne[1]), sms);
    return launch.Run(base::Bytes(scratch), [node, sms](ggml_backend_cuda_context& context) {
      LaunchGemvBf16(node, sms, context);
    });
  }
  if (node->src[0]->type == GGML_TYPE_BF16 && !GemmBf16Pinned(node)) {
    if (auto compact_result = TryRunBf16CompactMma(launch, node); compact_result.has_value()) {
      return *compact_result;
    }
  }
  if (launch.cublas() == nullptr) {
    return Refused("the launch context lends no cuBLAS handle");
  }
  // cuBLAS writes its workspace while it reads the operands.
  if (auto clear = CheckClearOf(node, launch.cublas()->workspace().base,
                                launch.cublas()->workspace().size.value());
      !clear) {
    return clear;
  }
  const auto lt = launch.cublas()->workspace();
  return launch.Run(base::Bytes(0), [node, lt](ggml_backend_cuda_context& context) {
    const ggml_tensor* weights = node->src[0];
    const ggml_tensor* x = node->src[1];
    const int k = static_cast<int>(weights->ne[0]);
    const int n = static_cast<int>(weights->ne[1]);
    const int t = static_cast<int>(x->ne[1]);
    const bool is_f16 = weights->type == GGML_TYPE_F16;
    if (!is_f16) {
      // llmp.gemm.bf16_lt: the pinned cuBLASLt algorithm where the shape has
      // one (the image's products).
      if (GemmBf16Pinned(node) &&
          internal::TryPinnedBf16Gemm(context, lt.base, lt.size.value(), n, t, k, weights->data,
                                      x->data, node->data, node->type == GGML_TYPE_BF16))
        return;
      if (internal::TryHeuristicBf16Gemm(context, lt.base, lt.size.value(), n, t, k, weights->data,
                                         x->data, node->data, node->type == GGML_TYPE_BF16))
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // ggml_cuda_mul_mat_cublas_impl's call for BF16/F16 weights with F32 output
    // (its lda and ldb the packed rows, ldc the output's), or BF16/F16 output.
    const cudaDataType_t in_type = is_f16 ? CUDA_R_16F : CUDA_R_16BF;
    const cudaDataType_t out = node->type == GGML_TYPE_BF16
                                   ? CUDA_R_16BF
                                   : (node->type == GGML_TYPE_F16 ? CUDA_R_16F : CUDA_R_32F);
    CUBLAS_CHECK(cublasGemmEx(context.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, n, t, k, &alpha,
                              weights->data, in_type, k, x->data, in_type, k, &beta, node->data,
                              out, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  });
}

namespace {

__global__ void Relu2Vec4Kernel(const float4* __restrict__ x, float4* __restrict__ y,
                                std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = x[i];
    const float a = v.x > 0.0f ? v.x : 0.0f;
    const float b = v.y > 0.0f ? v.y : 0.0f;
    const float c = v.z > 0.0f ? v.z : 0.0f;
    const float d = v.w > 0.0f ? v.w : 0.0f;
    y[i] = make_float4(a * a, b * b, c * c, d * d);
  }
}

__global__ void Relu2ScalarKernel(const float* __restrict__ x, float* __restrict__ y,
                                  std::int64_t n) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const float v = x[i];
    const float r = v > 0.0f ? v : 0.0f;
    y[i] = r * r;
  }
}

}  // namespace

std::expected<void, KernelFailure> RunRelu2(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckRelu2(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const std::int64_t n = ggml_nelements(node);
    const auto* x = static_cast<const float*>(node->src[0]->data);
    auto* y = static_cast<float*>(node->data);
    const bool vec4 = (n % 4 == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(y) & 15U) == 0U);
    if (vec4) {
      const std::int64_t n4 = n / 4;
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
      Relu2Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(reinterpret_cast<const float4*>(x),
                                                                 reinterpret_cast<float4*>(y), n4);
    } else {
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>((n + kThreads - 1) / kThreads, 65535));
      Relu2ScalarKernel<<<blocks, kThreads, 0, context.stream()>>>(x, y, n);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {

__global__ void LayerNormAffineVec4Kernel(const float* __restrict__ x, const float* __restrict__ w,
                                          const float* __restrict__ b, float* __restrict__ y,
                                          int cols, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int cols4 = cols >> 2;
  const auto* xr = reinterpret_cast<const float4*>(x + static_cast<std::int64_t>(row) * cols);
  auto* yr = reinterpret_cast<float4*>(y + static_cast<std::int64_t>(row) * cols);
  const auto* w4 = reinterpret_cast<const float4*>(w);
  const auto* b4 = reinterpret_cast<const float4*>(b);

  float sum = 0.0f;
  float sum_sq = 0.0f;
  float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const bool cached = cols4 <= 2 * kThreads;
  if (cached) {
    if (tid < cols4) {
      r0 = xr[tid];
      sum += r0.x + r0.y + r0.z + r0.w;
      sum_sq += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
    }
    if (tid + kThreads < cols4) {
      r1 = xr[tid + kThreads];
      sum += r1.x + r1.y + r1.z + r1.w;
      sum_sq += r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
    }
  } else {
    for (int i = tid; i < cols4; i += kThreads) {
      const float4 v = xr[i];
      sum += v.x + v.y + v.z + v.w;
      sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  sum = WarpSum(sum);
  sum_sq = WarpSum(sum_sq);
  __shared__ float s_sum[kThreads / 32];
  __shared__ float s_sq[kThreads / 32];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_sum[warp] = sum;
    s_sq[warp] = sum_sq;
  }
  __syncthreads();
  if (warp == 0) {
    float ts = lane < (kThreads / 32) ? s_sum[lane] : 0.0f;
    float tq = lane < (kThreads / 32) ? s_sq[lane] : 0.0f;
    ts = WarpSum(ts);
    tq = WarpSum(tq);
    if (lane == 0) {
      const float mean = ts / static_cast<float>(cols);
      const float var = fmaxf(0.0f, tq / static_cast<float>(cols) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  if (cached) {
    if (tid < cols4) {
      const float4 wv = w4[tid];
      const float4 bv = b4[tid];
      yr[tid] =
          make_float4((r0.x - mean) * inv_std * wv.x + bv.x, (r0.y - mean) * inv_std * wv.y + bv.y,
                      (r0.z - mean) * inv_std * wv.z + bv.z, (r0.w - mean) * inv_std * wv.w + bv.w);
    }
    if (tid + kThreads < cols4) {
      const int idx = tid + kThreads;
      const float4 wv = w4[idx];
      const float4 bv = b4[idx];
      yr[idx] =
          make_float4((r1.x - mean) * inv_std * wv.x + bv.x, (r1.y - mean) * inv_std * wv.y + bv.y,
                      (r1.z - mean) * inv_std * wv.z + bv.z, (r1.w - mean) * inv_std * wv.w + bv.w);
    }
  } else {
    for (int i = tid; i < cols4; i += kThreads) {
      const float4 v = xr[i];
      const float4 wv = w4[i];
      const float4 bv = b4[i];
      yr[i] =
          make_float4((v.x - mean) * inv_std * wv.x + bv.x, (v.y - mean) * inv_std * wv.y + bv.y,
                      (v.z - mean) * inv_std * wv.z + bv.z, (v.w - mean) * inv_std * wv.w + bv.w);
    }
  }
}

template <int kOutMode, bool kHasScale = false, int kBlockThreads = kThreads>
__global__ void AddLayerNormAffineVec4Kernel(
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ res, void* __restrict__ y, int cols,
    float eps, const float* __restrict__ scale = nullptr) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int cols4 = cols >> 2;
  const std::int64_t row_off = static_cast<std::int64_t>(row) * cols;
  const auto* ar = reinterpret_cast<const float4*>(a + row_off);
  const auto* br = reinterpret_cast<const float4*>(b + row_off);
  auto* rr = reinterpret_cast<float4*>(res + row_off);
  const auto* w4 = reinterpret_cast<const float4*>(w);
  const auto* b4 = reinterpret_cast<const float4*>(bias);
  const auto* s4 = reinterpret_cast<const float4*>(scale);

  const auto combine = [&](int idx) -> float4 {
    const float4 av = ar[idx];
    const float4 bv = br[idx];
    if constexpr (kHasScale) {
      const float4 sv = __ldg(s4 + idx);
      return make_float4(av.x * sv.x + bv.x, av.y * sv.y + bv.y, av.z * sv.z + bv.z,
                         av.w * sv.w + bv.w);
    } else {
      return make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    }
  };

  float sum = 0.0f;
  float sum_sq = 0.0f;
  float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const bool cached = cols4 <= 2 * kBlockThreads;
  if (cached) {
    if (tid < cols4) {
      r0 = combine(tid);
      rr[tid] = r0;
      sum += r0.x + r0.y + r0.z + r0.w;
      sum_sq += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
    }
    if (tid + kBlockThreads < cols4) {
      const int idx = tid + kBlockThreads;
      r1 = combine(idx);
      rr[idx] = r1;
      sum += r1.x + r1.y + r1.z + r1.w;
      sum_sq += r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
    }
  } else {
    for (int i = tid; i < cols4; i += kBlockThreads) {
      const float4 v = combine(i);
      rr[i] = v;
      sum += v.x + v.y + v.z + v.w;
      sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  sum = WarpSum(sum);
  sum_sq = WarpSum(sum_sq);
  __shared__ float s_sum[kBlockThreads / 32];
  __shared__ float s_sq[kBlockThreads / 32];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_sum[warp] = sum;
    s_sq[warp] = sum_sq;
  }
  __syncthreads();
  if (warp == 0) {
    float ts = lane < (kBlockThreads / 32) ? s_sum[lane] : 0.0f;
    float tq = lane < (kBlockThreads / 32) ? s_sq[lane] : 0.0f;
    ts = WarpSum(ts);
    tq = WarpSum(tq);
    if (lane == 0) {
      const float mean = ts / static_cast<float>(cols);
      const float var = fmaxf(0.0f, tq / static_cast<float>(cols) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  const auto store = [&](int idx, float4 rv) {
    const float4 wv = __ldg(w4 + idx);
    const float4 bv = __ldg(b4 + idx);
    const float y0 = (rv.x - mean) * inv_std * wv.x + bv.x;
    const float y1 = (rv.y - mean) * inv_std * wv.y + bv.y;
    const float y2 = (rv.z - mean) * inv_std * wv.z + bv.z;
    const float y3 = (rv.w - mean) * inv_std * wv.w + bv.w;
    if constexpr (kOutMode == 1) {
      auto* yh = reinterpret_cast<half2*>(y) + (row_off >> 1);
      yh[idx * 2 + 0] = __float22half2_rn(make_float2(y0, y1));
      yh[idx * 2 + 1] = __float22half2_rn(make_float2(y2, y3));
    } else if constexpr (kOutMode == 2) {
      const nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(y0, y1));
      const nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(y2, y3));
      uint2 packed;
      std::memcpy(&packed.x, &b0, sizeof(packed.x));
      std::memcpy(&packed.y, &b1, sizeof(packed.y));
      reinterpret_cast<uint2*>(y)[(row_off >> 2) + idx] = packed;
    } else {
      auto* yr = reinterpret_cast<float4*>(y) + (row_off >> 2);
      yr[idx] = make_float4(y0, y1, y2, y3);
    }
  };
  if (cached) {
    if (tid < cols4) store(tid, r0);
    if (tid + kBlockThreads < cols4) store(tid + kBlockThreads, r1);
  } else {
    for (int i = tid; i < cols4; i += kBlockThreads) store(i, rr[i]);
  }
}

__device__ __forceinline__ float GeluErf(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ float GeluTanh(float x) {
  constexpr float kSqrt2OverPi = 0.79788456080286535588f;
  constexpr float kCoeff = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

__global__ void AddBiasGeluTanhToF16Vec4Kernel(const float4* __restrict__ x,
                                               const float4* __restrict__ bias,
                                               half2* __restrict__ dst, std::int64_t n4,
                                               int cols4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = x[i];
    const float4 b = bias[i % cols4];
    dst[i * 2 + 0] = __float22half2_rn(make_float2(GeluTanh(v.x + b.x), GeluTanh(v.y + b.y)));
    dst[i * 2 + 1] = __float22half2_rn(make_float2(GeluTanh(v.z + b.z), GeluTanh(v.w + b.w)));
  }
}

__global__ void AddBiasGeluErfVec4Kernel(const float4* __restrict__ x,
                                         const float4* __restrict__ bias, float4* __restrict__ y,
                                         std::int64_t n4, int cols4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = x[i];
    const float4 b = bias[i % cols4];
    y[i] =
        make_float4(GeluErf(v.x + b.x), GeluErf(v.y + b.y), GeluErf(v.z + b.z), GeluErf(v.w + b.w));
  }
}

__global__ void AddBiasVec4Kernel(const float4* __restrict__ x, const float4* __restrict__ bias,
                                  float4* __restrict__ y, std::int64_t n4, int cols4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = x[i];
    const float4 b = bias[i % cols4];
    y[i] = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
  }
}

__global__ void AddVec4Kernel(const float4* __restrict__ a, const float4* __restrict__ b,
                              float4* __restrict__ y, std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 va = a[i];
    const float4 vb = b[i];
    y[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
  }
}

__global__ void F32ToF16Vec4Kernel(const float4* __restrict__ src, half2* __restrict__ dst,
                                   std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = src[i];
    dst[i * 2 + 0] = __float22half2_rn(make_float2(v.x, v.y));
    dst[i * 2 + 1] = __float22half2_rn(make_float2(v.z, v.w));
  }
}

__global__ void F32ToF16ScalarKernel(const float* __restrict__ src, half* __restrict__ dst,
                                     std::int64_t n) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    dst[i] = __float2half(src[i]);
  }
}

__global__ void F32ToBf16Vec4Kernel(const float4* __restrict__ src, nv_bfloat162* __restrict__ dst,
                                    std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = src[i];
    dst[i * 2 + 0] = __float22bfloat162_rn(make_float2(v.x, v.y));
    dst[i * 2 + 1] = __float22bfloat162_rn(make_float2(v.z, v.w));
  }
}

__global__ void F32ToBf16ScalarKernel(const float* __restrict__ src, nv_bfloat16* __restrict__ dst,
                                      std::int64_t n) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    dst[i] = __float2bfloat16_rn(src[i]);
  }
}

__global__ void AddBiasGeluErfToF16Vec4Kernel(const float4* __restrict__ x,
                                              const float4* __restrict__ bias,
                                              half2* __restrict__ dst, std::int64_t n4, int cols4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = x[i];
    const float4 b = bias[i % cols4];
    dst[i * 2 + 0] = __float22half2_rn(make_float2(GeluErf(v.x + b.x), GeluErf(v.y + b.y)));
    dst[i * 2 + 1] = __float22half2_rn(make_float2(GeluErf(v.z + b.z), GeluErf(v.w + b.w)));
  }
}

__global__ void Copy4dDim0ToF16GridKernel(const float4* __restrict__ src, half2* __restrict__ dst,
                                          int ne0_4, int ne1, int ne2, std::int64_t sb1_4,
                                          std::int64_t sb2_4, std::int64_t sb3_4) {
  const int i1 = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + threadIdx.y;
  if (i1 >= ne1) return;
  const int i23 = static_cast<int>(blockIdx.z);
  const int i2 = i23 % ne2;
  const int i3 = i23 / ne2;
  const float4* row = src + static_cast<std::int64_t>(i3) * sb3_4 +
                      static_cast<std::int64_t>(i2) * sb2_4 + static_cast<std::int64_t>(i1) * sb1_4;
  half2* out =
      dst + static_cast<std::int64_t>(ne0_4 * 2) * (i1 + static_cast<std::int64_t>(ne1) * i23);
  for (int i0 = threadIdx.x; i0 < ne0_4; i0 += static_cast<int>(blockDim.x)) {
    const float4 v = row[i0];
    out[i0 * 2 + 0] = __float22half2_rn(make_float2(v.x, v.y));
    out[i0 * 2 + 1] = __float22half2_rn(make_float2(v.z, v.w));
  }
}

__global__ void AddBiasGeluErfToBf16Vec4Kernel(const float4* __restrict__ x,
                                               const float4* __restrict__ bias,
                                               nv_bfloat162* __restrict__ dst, std::int64_t n4,
                                               int cols4) {
  auto* dst_u2 = reinterpret_cast<uint2*>(dst);
  const bool pow2 = (cols4 & (cols4 - 1)) == 0;
  const std::uint32_t mask = static_cast<std::uint32_t>(cols4 - 1);
  const std::uint32_t ucols4 = static_cast<std::uint32_t>(cols4);
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = x[i];
    const std::uint32_t col =
        pow2 ? (static_cast<std::uint32_t>(i) & mask)
             : (static_cast<std::uint32_t>(static_cast<std::uint64_t>(i) % ucols4));
    const float4 b = __ldg(bias + col);
    const nv_bfloat162 b0 =
        __float22bfloat162_rn(make_float2(GeluErf(v.x + b.x), GeluErf(v.y + b.y)));
    const nv_bfloat162 b1 =
        __float22bfloat162_rn(make_float2(GeluErf(v.z + b.z), GeluErf(v.w + b.w)));
    uint2 packed;
    std::memcpy(&packed.x, &b0, sizeof(packed.x));
    std::memcpy(&packed.y, &b1, sizeof(packed.y));
    dst_u2[i] = packed;
  }
}

__global__ void AddBiasGeluTanhToBf16Vec4Kernel(const float4* __restrict__ x,
                                                const float4* __restrict__ bias,
                                                nv_bfloat162* __restrict__ dst, std::int64_t n4,
                                                int cols4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = x[i];
    const float4 b = bias[i % cols4];
    dst[i * 2 + 0] = __float22bfloat162_rn(make_float2(GeluTanh(v.x + b.x), GeluTanh(v.y + b.y)));
    dst[i * 2 + 1] = __float22bfloat162_rn(make_float2(GeluTanh(v.z + b.z), GeluTanh(v.w + b.w)));
  }
}

__global__ void Copy3dDim0ToF16Vec4Kernel(const float4* __restrict__ src, half2* __restrict__ dst,
                                          int ne0_4, int ne1, int ne2, std::int64_t sb1_4,
                                          std::int64_t sb2_4, std::int64_t sb3_4, std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n4; idx += stride) {
    const int i0 = static_cast<int>(idx % ne0_4);
    const std::int64_t rem1 = idx / ne0_4;
    const int i1 = static_cast<int>(rem1 % ne1);
    const std::int64_t rem2 = rem1 / ne1;
    const int i2 = static_cast<int>(rem2 % ne2);
    const std::int64_t i3 = rem2 / ne2;
    const float4 v = src[i3 * sb3_4 + static_cast<std::int64_t>(i2) * sb2_4 +
                         static_cast<std::int64_t>(i1) * sb1_4 + i0];
    dst[idx * 2 + 0] = __float22half2_rn(make_float2(v.x, v.y));
    dst[idx * 2 + 1] = __float22half2_rn(make_float2(v.z, v.w));
  }
}

__global__ void TransposeAddTransposeKernel(const float* __restrict__ src,
                                            const float* __restrict__ res,
                                            float* __restrict__ add_out, float* __restrict__ t2_out,
                                            int r_dim, int c_dim) {
  __shared__ float tile[32][33];
  const std::int64_t batch_off =
      static_cast<std::int64_t>(blockIdx.z) * static_cast<std::int64_t>(r_dim) * c_dim;
  src += batch_off;
  res += batch_off;
  add_out += batch_off;
  t2_out += batch_off;
  const int tile_r = static_cast<int>(blockIdx.x) * 32;
  const int tile_c = static_cast<int>(blockIdx.y) * 32;
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);

  const int r = tile_r + tx;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int c = tile_c + ty + j;
    if (r < r_dim && c < c_dim) {
      tile[ty + j][tx] = src[static_cast<std::int64_t>(c) * r_dim + r];
    }
  }
  __syncthreads();

  const int c2 = tile_c + tx;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r2 = tile_r + ty + j;
    if (c2 < c_dim && r2 < r_dim) {
      const std::int64_t idx = static_cast<std::int64_t>(r2) * c_dim + c2;
      const float s = tile[tx][ty + j] + res[idx];
      add_out[idx] = s;
      tile[tx][ty + j] = s;
    }
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int c = tile_c + ty + j;
    if (r < r_dim && c < c_dim) {
      t2_out[static_cast<std::int64_t>(c) * r_dim + r] = tile[ty + j][tx];
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> RunLayerNormAffine(LaunchContext& launch, ggml_tensor* norm,
                                                      ggml_tensor* mul, ggml_tensor* add) {
  if (auto checked = CheckLayerNormAffine(norm, mul, add); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm, mul, add](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = norm->src[0];
    const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor* b = add->src[0] == mul ? add->src[1] : add->src[0];
    float eps = 0.0f;
    std::memcpy(&eps, norm->op_params, sizeof(float));
    const int cols = static_cast<int>(x->ne[0]);
    const unsigned rows = static_cast<unsigned>(x->ne[1]);
    LayerNormAffineVec4Kernel<<<rows, kThreads, 0, context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(w->data),
        static_cast<const float*>(b->data), static_cast<float*>(add->data), cols, eps);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunAddLayerNormAffine(LaunchContext& launch,
                                                         ggml_tensor* res_add, ggml_tensor* norm,
                                                         ggml_tensor* mul, ggml_tensor* add) {
  return RunAddLayerNormAffine(launch, res_add, norm, mul, add, nullptr, nullptr);
}

std::expected<void, KernelFailure> RunAddLayerNormAffine(LaunchContext& launch,
                                                         ggml_tensor* res_add, ggml_tensor* norm,
                                                         ggml_tensor* mul, ggml_tensor* add,
                                                         ggml_tensor* scale_mul,
                                                         ggml_tensor* bf16_out) {
  if (auto checked = CheckAddLayerNormAffine(res_add, norm, mul, add, scale_mul, bf16_out);
      !checked)
    return checked;
  return launch.Run(base::Bytes(0), [res_add, norm, mul, add, scale_mul,
                                     bf16_out](ggml_backend_cuda_context& context) {
    const ggml_tensor* a = res_add->src[0];
    const ggml_tensor* b = res_add->src[1];
    const float* scale_ptr = nullptr;
    if (scale_mul != nullptr) {
      const std::int64_t total = ggml_nelements(res_add);
      const ggml_tensor* sx =
          ggml_nelements(scale_mul->src[0]) == total ? scale_mul->src[0] : scale_mul->src[1];
      const ggml_tensor* sg = sx == scale_mul->src[0] ? scale_mul->src[1] : scale_mul->src[0];
      const ggml_tensor* other = res_add->src[0] == scale_mul ? res_add->src[1] : res_add->src[0];
      a = sx;
      b = other;
      scale_ptr = static_cast<const float*>(sg->data);
    }
    const ggml_tensor* x = norm->src[0];
    const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor* bias = add->src[0] == mul ? add->src[1] : add->src[0];
    float eps = 0.0f;
    std::memcpy(&eps, norm->op_params, sizeof(float));
    const int cols = static_cast<int>(x->ne[0]);
    const unsigned rows = static_cast<unsigned>(ggml_nelements(x) / cols);
    void* y_ptr = bf16_out != nullptr ? bf16_out->data : add->data;
    const bool use_128 = (cols / 4) <= 256;
    if (bf16_out != nullptr) {
      if (scale_ptr != nullptr) {
        if (use_128) {
          AddLayerNormAffineVec4Kernel<2, true, 128><<<rows, 128, 0, context.stream()>>>(
              static_cast<const float*>(a->data), static_cast<const float*>(b->data),
              static_cast<const float*>(w->data), static_cast<const float*>(bias->data),
              static_cast<float*>(res_add->data), y_ptr, cols, eps, scale_ptr);
        } else {
          AddLayerNormAffineVec4Kernel<2, true><<<rows, kThreads, 0, context.stream()>>>(
              static_cast<const float*>(a->data), static_cast<const float*>(b->data),
              static_cast<const float*>(w->data), static_cast<const float*>(bias->data),
              static_cast<float*>(res_add->data), y_ptr, cols, eps, scale_ptr);
        }
      } else {
        AddLayerNormAffineVec4Kernel<2, false><<<rows, kThreads, 0, context.stream()>>>(
            static_cast<const float*>(a->data), static_cast<const float*>(b->data),
            static_cast<const float*>(w->data), static_cast<const float*>(bias->data),
            static_cast<float*>(res_add->data), y_ptr, cols, eps);
      }
    } else if (scale_ptr != nullptr) {
      AddLayerNormAffineVec4Kernel<0, true><<<rows, kThreads, 0, context.stream()>>>(
          static_cast<const float*>(a->data), static_cast<const float*>(b->data),
          static_cast<const float*>(w->data), static_cast<const float*>(bias->data),
          static_cast<float*>(res_add->data), y_ptr, cols, eps, scale_ptr);
    } else {
      AddLayerNormAffineVec4Kernel<0, false><<<rows, kThreads, 0, context.stream()>>>(
          static_cast<const float*>(a->data), static_cast<const float*>(b->data),
          static_cast<const float*>(w->data), static_cast<const float*>(bias->data),
          static_cast<float*>(res_add->data), y_ptr, cols, eps);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunAddBiasGeluErf(LaunchContext& launch, ggml_tensor* add,
                                                     ggml_tensor* gelu) {
  if (auto checked = CheckAddBiasGeluErf(add, gelu); !checked) return checked;
  return launch.Run(base::Bytes(0), [add, gelu](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = add->src[0];
    const ggml_tensor* b = add->src[1];
    const std::int64_t n4 = ggml_nelements(gelu) / 4;
    const int cols4 = static_cast<int>(x->ne[0] / 4);
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
    AddBiasGeluErfVec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
        reinterpret_cast<const float4*>(x->data), reinterpret_cast<const float4*>(b->data),
        reinterpret_cast<float4*>(gelu->data), n4, cols4);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunMulMatCublasBias(LaunchContext& launch, ggml_tensor* mm,
                                                       ggml_tensor* add, ggml_tensor* cont) {
  if (auto checked = CheckMulMatCublasBias(mm, add, cont); !checked) return checked;
  if (launch.cublas() == nullptr) return Refused("the launch context lends no cuBLAS handle");
  for (const LaunchContext::Workspace workspace :
       {launch.workspace(), launch.cublas()->workspace()}) {
    if (auto clear = CheckClearOf(mm, workspace.base, workspace.size.value()); !clear) return clear;
    if (auto clear = CheckClearOf(add, workspace.base, workspace.size.value()); !clear)
      return clear;
    if (cont != nullptr) {
      if (auto clear = CheckClearOf(cont, workspace.base, workspace.size.value()); !clear)
        return clear;
    }
  }
  const bool x_is_bf16 = mm->src[1]->type == GGML_TYPE_BF16;
  const std::uint64_t x_bytes =
      x_is_bf16 ? 0ULL : static_cast<std::uint64_t>(ggml_nelements(mm->src[1])) * sizeof(half);
  const std::uint64_t scratch = ((x_bytes + 255ULL) / 256ULL) * 256ULL;
  const auto lt = launch.cublas()->workspace();
  return launch.Run(base::Bytes(scratch), [mm, add, cont, lt,
                                           x_is_bf16](ggml_backend_cuda_context& context) {
    const ggml_tensor* w = mm->src[0];
    const ggml_tensor* x = mm->src[1];
    const ggml_tensor* b = add->src[0] == mm ? add->src[1] : add->src[0];
    const int m = static_cast<int>(w->ne[1]);
    const int n = static_cast<int>(x->ne[1]);
    const int k = static_cast<int>(w->ne[0]);
    const std::int64_t x_elems = ggml_nelements(x);
    const bool is_bf16 = w->type == GGML_TYPE_BF16;
    ggml_cuda_pool_alloc<std::uint16_t> x_half(context.pool(),
                                               x_is_bf16 ? 0U : static_cast<std::size_t>(x_elems));
    const void* x_ptr = x_is_bf16 ? x->data : static_cast<const void*>(x_half.get());
    if (!x_is_bf16) {
      if (cont != nullptr) {
        const ggml_tensor* cx = cont->src[0];
        const int ne0_4 = static_cast<int>(cx->ne[0] / 4);
        const int ne1 = static_cast<int>(cx->ne[1]);
        const int ne2 = static_cast<int>(cx->ne[2]);
        const std::int64_t sb1_4 = static_cast<std::int64_t>(cx->nb[1] / 16);
        const std::int64_t sb2_4 = static_cast<std::int64_t>(cx->nb[2] / 16);
        const std::int64_t sb3_4 = static_cast<std::int64_t>(cx->nb[3] / 16);
        const std::int64_t n23 = static_cast<std::int64_t>(ne2) * cx->ne[3];
        const unsigned bx = ne0_4 <= 16 ? 16U : 32U;
        const unsigned by = 256U / bx;
        if (n23 <= 65535 && ((ne1 + static_cast<int>(by) - 1) / static_cast<int>(by)) <= 65535) {
          const dim3 grid(
              1U, static_cast<unsigned>((ne1 + static_cast<int>(by) - 1) / static_cast<int>(by)),
              static_cast<unsigned>(n23));
          Copy4dDim0ToF16GridKernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
              reinterpret_cast<const float4*>(cx->data), reinterpret_cast<half2*>(x_half.get()),
              ne0_4, ne1, ne2, sb1_4, sb2_4, sb3_4);
        } else {
          const std::int64_t n4 = x_elems / 4;
          const auto blocks =
              static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
          Copy3dDim0ToF16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
              reinterpret_cast<const float4*>(cx->data), reinterpret_cast<half2*>(x_half.get()),
              ne0_4, ne1, ne2, sb1_4, sb2_4, sb3_4, n4);
        }
      } else if ((x_elems & 3) == 0) {
        const std::int64_t n4 = x_elems / 4;
        const auto blocks =
            static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
        if (is_bf16) {
          F32ToBf16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
              reinterpret_cast<const float4*>(x->data),
              reinterpret_cast<nv_bfloat162*>(x_half.get()), n4);
        } else {
          F32ToF16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
              reinterpret_cast<const float4*>(x->data), reinterpret_cast<half2*>(x_half.get()), n4);
        }
      } else {
        const auto blocks = static_cast<unsigned>(
            std::min<std::int64_t>((x_elems + kThreads - 1) / kThreads, 65535));
        if (is_bf16) {
          F32ToBf16ScalarKernel<<<blocks, kThreads, 0, context.stream()>>>(
              static_cast<const float*>(x->data), reinterpret_cast<nv_bfloat16*>(x_half.get()),
              x_elems);
        } else {
          F32ToF16ScalarKernel<<<blocks, kThreads, 0, context.stream()>>>(
              static_cast<const float*>(x->data), reinterpret_cast<half*>(x_half.get()), x_elems);
        }
      }
      CUDA_CHECK(cudaGetLastError());
    }
    const bool lt_ok =
        is_bf16 ? internal::TryHeuristicBf16BiasGemm(context, lt.base, lt.size.value(), m, n, k,
                                                     w->data, x_ptr, b->data, add->data)
                : internal::TryHeuristicF16Gemm(context, lt.base, lt.size.value(), m, n, k, w->data,
                                                x_ptr, b->data, add->data);
    if (lt_ok) {
      return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t ab_type = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    CUBLAS_CHECK(cublasGemmEx(context.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
                              w->data, ab_type, k, x_ptr, ab_type, k, &beta, add->data, CUDA_R_32F,
                              m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const std::int64_t n4 = ggml_nelements(add) / 4;
    const int cols4 = m / 4;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
    AddBiasVec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
        reinterpret_cast<const float4*>(add->data), reinterpret_cast<const float4*>(b->data),
        reinterpret_cast<float4*>(add->data), n4, cols4);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunQkvCublasF16(LaunchContext& launch, ggml_tensor* q_mm,
                                                   ggml_tensor* q_add, ggml_tensor* k_mm,
                                                   ggml_tensor* v_mm, ggml_tensor* v_add,
                                                   ggml_tensor* k_cpy, ggml_tensor* v_cpy,
                                                   ggml_tensor* ln_res, ggml_tensor* ln_norm,
                                                   ggml_tensor* ln_mul, ggml_tensor* ln_add) {
  if (auto checked = CheckQkvCublasF16(q_mm, q_add, k_mm, v_mm, v_add, k_cpy, v_cpy, ln_res,
                                       ln_norm, ln_mul, ln_add);
      !checked)
    return checked;
  if (launch.cublas() == nullptr) return Refused("the launch context lends no cuBLAS handle");
  for (const LaunchContext::Workspace workspace :
       {launch.workspace(), launch.cublas()->workspace()}) {
    for (const ggml_tensor* t :
         {q_mm, q_add, k_mm, v_mm, v_add, k_cpy, v_cpy, ln_res, ln_norm, ln_mul, ln_add}) {
      if (t == nullptr) continue;
      if (auto clear = CheckClearOf(t, workspace.base, workspace.size.value()); !clear)
        return clear;
    }
  }
  const std::uint64_t x_bytes =
      ((static_cast<std::uint64_t>(ggml_nelements(q_mm->src[1])) * sizeof(half) + 255ULL) /
       256ULL) *
      256ULL;
  const std::uint64_t vb_bytes =
      v_cpy != nullptr
          ? ((static_cast<std::uint64_t>(v_mm->src[0]->ne[1]) * sizeof(half) + 255ULL) / 256ULL) *
                256ULL
          : 0ULL;
  const std::uint64_t scratch = x_bytes + vb_bytes;
  const auto lt = launch.cublas()->workspace();
  return launch.Run(base::Bytes(scratch), [q_mm, q_add, k_mm, v_mm, v_add, k_cpy, v_cpy, ln_res,
                                           ln_norm, ln_mul, ln_add,
                                           lt](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = q_mm->src[1];
    const std::int64_t x_elems = ggml_nelements(x);
    ggml_cuda_pool_alloc<half> x_f16(context.pool(), static_cast<std::size_t>(x_elems));
    if (ln_res != nullptr) {
      const ggml_tensor* a = ln_res->src[0];
      const ggml_tensor* b = ln_res->src[1];
      const ggml_tensor* ln_x = ln_norm->src[0];
      const ggml_tensor* w = ln_mul->src[0] == ln_norm ? ln_mul->src[1] : ln_mul->src[0];
      const ggml_tensor* bias = ln_add->src[0] == ln_mul ? ln_add->src[1] : ln_add->src[0];
      float eps = 0.0f;
      std::memcpy(&eps, ln_norm->op_params, sizeof(float));
      const int cols = static_cast<int>(ln_x->ne[0]);
      const unsigned rows = static_cast<unsigned>(ln_x->ne[1]);
      AddLayerNormAffineVec4Kernel<1><<<rows, kThreads, 0, context.stream()>>>(
          static_cast<const float*>(a->data), static_cast<const float*>(b->data),
          static_cast<const float*>(w->data), static_cast<const float*>(bias->data),
          static_cast<float*>(ln_res->data), x_f16.get(), cols, eps);
    } else if ((x_elems & 3) == 0) {
      const std::int64_t n4 = x_elems / 4;
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
      F32ToF16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
          reinterpret_cast<const float4*>(x->data), reinterpret_cast<half2*>(x_f16.get()), n4);
    } else {
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>((x_elems + kThreads - 1) / kThreads, 65535));
      F32ToF16ScalarKernel<<<blocks, kThreads, 0, context.stream()>>>(
          static_cast<const float*>(x->data), x_f16.get(), x_elems);
    }
    CUDA_CHECK(cudaGetLastError());

    const auto run_one = [&](const ggml_tensor* mm, ggml_tensor* out, const ggml_tensor* bias,
                             ggml_tensor* out_f16, const void* bias_f16) {
      const ggml_tensor* w = mm->src[0];
      const int m = static_cast<int>(w->ne[1]);
      const int n = static_cast<int>(x->ne[1]);
      const int k = static_cast<int>(w->ne[0]);
      const void* b_ptr = bias != nullptr ? bias->data : nullptr;
      if (out_f16 != nullptr &&
          internal::TryHeuristicF16GemmOutF16(context, lt.base, lt.size.value(), m, n, k, w->data,
                                              x_f16.get(), bias_f16, out_f16->data)) {
        return;
      }
      if (!internal::TryHeuristicF16Gemm(context, lt.base, lt.size.value(), m, n, k, w->data,
                                         x_f16.get(), b_ptr, out->data)) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(context.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
                                  &alpha, w->data, CUDA_R_16F, k, x_f16.get(), CUDA_R_16F, k, &beta,
                                  out->data, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (bias != nullptr) {
          const std::int64_t n4 = ggml_nelements(out) / 4;
          const int cols4 = m / 4;
          const auto blocks =
              static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
          AddBiasVec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
              reinterpret_cast<const float4*>(out->data),
              reinterpret_cast<const float4*>(bias->data), reinterpret_cast<float4*>(out->data), n4,
              cols4);
          CUDA_CHECK(cudaGetLastError());
        }
      }
      if (out_f16 != nullptr) {
        const std::int64_t elems = ggml_nelements(out);
        if ((elems & 3) == 0) {
          const std::int64_t n4 = elems / 4;
          const auto blocks =
              static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
          F32ToF16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
              reinterpret_cast<const float4*>(out->data), reinterpret_cast<half2*>(out_f16->data),
              n4);
        } else {
          const auto blocks = static_cast<unsigned>(
              std::min<std::int64_t>((elems + kThreads - 1) / kThreads, 65535));
          F32ToF16ScalarKernel<<<blocks, kThreads, 0, context.stream()>>>(
              static_cast<const float*>(out->data), static_cast<half*>(out_f16->data), elems);
        }
        CUDA_CHECK(cudaGetLastError());
      }
    };

    const ggml_tensor* qb = q_add->src[0] == q_mm ? q_add->src[1] : q_add->src[0];
    const ggml_tensor* vb = v_add->src[0] == v_mm ? v_add->src[1] : v_add->src[0];
    ggml_cuda_pool_alloc<half> vb_f16(context.pool());
    if (v_cpy != nullptr && vb != nullptr) {
      const std::int64_t vb_elems = v_mm->src[0]->ne[1];
      vb_f16.alloc(static_cast<std::size_t>(vb_elems));
      if ((vb_elems & 3) == 0) {
        const std::int64_t b4 = vb_elems / 4;
        const auto bblocks =
            static_cast<unsigned>(std::min<std::int64_t>((b4 + kThreads - 1) / kThreads, 65535));
        F32ToF16Vec4Kernel<<<bblocks, kThreads, 0, context.stream()>>>(
            reinterpret_cast<const float4*>(vb->data), reinterpret_cast<half2*>(vb_f16.get()), b4);
      } else {
        const auto bblocks = static_cast<unsigned>(
            std::min<std::int64_t>((vb_elems + kThreads - 1) / kThreads, 65535));
        F32ToF16ScalarKernel<<<bblocks, kThreads, 0, context.stream()>>>(
            static_cast<const float*>(vb->data), vb_f16.get(), vb_elems);
      }
      CUDA_CHECK(cudaGetLastError());
    }
    run_one(q_mm, q_add, qb, nullptr, nullptr);
    run_one(k_mm, k_mm, nullptr, k_cpy, nullptr);
    run_one(v_mm, v_add, vb, v_cpy, v_cpy != nullptr ? vb_f16.get() : nullptr);
  });
}

std::expected<void, KernelFailure> RunAddVec4(LaunchContext& launch, ggml_tensor* add) {
  if (auto checked = CheckAddVec4(add); !checked) return checked;
  return launch.Run(base::Bytes(0), [add](ggml_backend_cuda_context& context) {
    const std::int64_t n4 = ggml_nelements(add) / 4;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
    AddVec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
        reinterpret_cast<const float4*>(add->src[0]->data),
        reinterpret_cast<const float4*>(add->src[1]->data), reinterpret_cast<float4*>(add->data),
        n4);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunBiasGeluMulMatBias(LaunchContext& launch, ggml_tensor* add1,
                                                         ggml_tensor* gelu, ggml_tensor* mm,
                                                         ggml_tensor* add2) {
  if (auto checked = CheckBiasGeluMulMatBias(add1, gelu, mm, add2); !checked) return checked;
  if (launch.cublas() == nullptr) return Refused("the launch context lends no cuBLAS handle");
  for (const LaunchContext::Workspace workspace :
       {launch.workspace(), launch.cublas()->workspace()}) {
    if (auto clear = CheckClearOf(add1, workspace.base, workspace.size.value()); !clear)
      return clear;
    if (auto clear = CheckClearOf(mm, workspace.base, workspace.size.value()); !clear) return clear;
    if (auto clear = CheckClearOf(add2, workspace.base, workspace.size.value()); !clear)
      return clear;
  }
  const std::uint64_t x_bytes =
      static_cast<std::uint64_t>(ggml_nelements(add1->src[0])) * sizeof(half);
  const std::uint64_t scratch = ((x_bytes + 255ULL) / 256ULL) * 256ULL;
  const auto lt = launch.cublas()->workspace();
  return launch.Run(base::Bytes(scratch), [add1, mm, add2, lt](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = add1->src[0];
    const ggml_tensor* b1 = add1->src[1];
    const ggml_tensor* w = mm->src[0];
    const ggml_tensor* b2 = add2->src[0] == mm ? add2->src[1] : add2->src[0];
    const int m = static_cast<int>(w->ne[1]);
    const int n = static_cast<int>(x->ne[1]);
    const int k = static_cast<int>(w->ne[0]);
    const std::int64_t x_elems = ggml_nelements(x);
    const bool is_bf16 = w->type == GGML_TYPE_BF16;
    ggml_cuda_pool_alloc<std::uint16_t> x_half(context.pool(), static_cast<std::size_t>(x_elems));
    const std::int64_t n4 = x_elems / 4;
    const int cols4 = k / 4;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
    if (is_bf16) {
      AddBiasGeluErfToBf16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
          reinterpret_cast<const float4*>(x->data), reinterpret_cast<const float4*>(b1->data),
          reinterpret_cast<nv_bfloat162*>(x_half.get()), n4, cols4);
    } else {
      AddBiasGeluErfToF16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
          reinterpret_cast<const float4*>(x->data), reinterpret_cast<const float4*>(b1->data),
          reinterpret_cast<half2*>(x_half.get()), n4, cols4);
    }
    CUDA_CHECK(cudaGetLastError());
    const bool lt_ok =
        is_bf16 ? internal::TryHeuristicBf16BiasGemm(context, lt.base, lt.size.value(), m, n, k,
                                                     w->data, x_half.get(), b2->data, add2->data)
                : internal::TryHeuristicF16Gemm(context, lt.base, lt.size.value(), m, n, k, w->data,
                                                x_half.get(), b2->data, add2->data);
    if (lt_ok) {
      return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t ab_type = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    CUBLAS_CHECK(cublasGemmEx(context.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
                              w->data, ab_type, k, x_half.get(), ab_type, k, &beta, add2->data,
                              CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const std::int64_t out4 = ggml_nelements(add2) / 4;
    const int out_cols4 = m / 4;
    const auto oblocks =
        static_cast<unsigned>(std::min<std::int64_t>((out4 + kThreads - 1) / kThreads, 65535));
    AddBiasVec4Kernel<<<oblocks, kThreads, 0, context.stream()>>>(
        reinterpret_cast<const float4*>(add2->data), reinterpret_cast<const float4*>(b2->data),
        reinterpret_cast<float4*>(add2->data), out4, out_cols4);
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {

template <typename TX>
__device__ __forceinline__ float TransposedWToFloat(TX v);

template <>
__device__ __forceinline__ float TransposedWToFloat<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ float TransposedWToFloat<half>(half v) {
  return __half2float(v);
}

template <typename TWeight>
__device__ __forceinline__ void TransposedWUnpack8(uint4 pack, float2 (&out)[4]);

template <>
__device__ __forceinline__ void TransposedWUnpack8<half>(uint4 pack, float2 (&out)[4]) {
  const std::uint32_t raw[4] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    half2 h;
    std::memcpy(&h, &raw[i], sizeof(h));
    out[i] = __half22float2(h);
  }
}

template <>
__device__ __forceinline__ void TransposedWUnpack8<nv_bfloat16>(uint4 pack, float2 (&out)[4]) {
  const std::uint32_t raw[4] = {pack.x, pack.y, pack.z, pack.w};
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    nv_bfloat162 b;
    std::memcpy(&b, &raw[i], sizeof(b));
    out[i] = __bfloat1622float2(b);
  }
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::uint16_t bits[2];
    std::memcpy(bits, &raw[i], sizeof(bits));
    std::uint32_t u0 = static_cast<std::uint32_t>(bits[0]) << 16;
    std::uint32_t u1 = static_cast<std::uint32_t>(bits[1]) << 16;
    float f0 = 0.0f;
    float f1 = 0.0f;
    std::memcpy(&f0, &u0, sizeof(f0));
    std::memcpy(&f1, &u1, sizeof(f1));
    out[i] = make_float2(f0, f1);
  }
#endif
}

template <typename TWeight, typename TX, int kNMax, int kBm = 128, int kThreads = 128>
__global__ void __launch_bounds__(kThreads, kThreads == 256 ? 3 : 4)
    MulMatTransposedWGemvPdlKernel(const TWeight* w, const TX* x, float* mul, int m, int n, int k,
                                   int lda, std::int64_t sma, std::int64_t x_col_stride,
                                   std::int64_t smb, int tile_k_cap) {
  static_assert(kBm == 128 || kBm == 256);
  static_assert(kThreads == 128 || (kBm == 256 && kThreads == 256));
  ggml_cuda_pdl_sync();

  constexpr int kLanesM = kBm / 8;
  constexpr int kSlices = kThreads / kLanesM;
  constexpr int kRedSlots = (kBm == 128) ? 4 : kSlices;

  // Dynamic shared memory aliases x[kNMax][tile_k_cap] across the K pass and red[4][kNMax][kBm]
  // during final block reduction. With kBm=256 (32 lanes x 8 elems = 512 B contiguous = 4 full
  // 128 B L2 lines per warp, zero half-warp split) for m >= 256 and kBm=128 otherwise, one head's
  // rows coalesce in L2 before advancing heads.
  extern __shared__ float smem_raw[];
  float* const smem_x = smem_raw;
  auto* const smem_red = reinterpret_cast<float (*)[kNMax][kBm]>(smem_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane_m = tid & (kLanesM - 1);
  const int k_slice = tid / kLanesM;
  const int m_base = static_cast<int>(blockIdx.x) * kBm;
  const int m_idx = m_base + (lane_m * 8);
  const int head = static_cast<int>(blockIdx.y);
  const bool valid_m = m_idx < m;

  const TWeight* w_head = w + (static_cast<std::int64_t>(head) * sma);
  const TX* x_head = x + (static_cast<std::int64_t>(head) * smb);

  float acc[kNMax][8]{};

  for (int k0 = 0; k0 < k; k0 += tile_k_cap) {
    if (k0 > 0) __syncthreads();
    const int tile_k = min(tile_k_cap, k - k0);
    if constexpr (kNMax == 1) {
      for (int kk = tid; kk < tile_k; kk += kThreads) {
        smem_x[kk] = TransposedWToFloat(x_head[k0 + kk]);
      }
    } else {
      for (int c = 0; c < kNMax; ++c) {
        if (c < n) {
          float* const dst_x = smem_x + (static_cast<std::int64_t>(c) * tile_k_cap);
          const TX* const src_x = x_head + (static_cast<std::int64_t>(c) * x_col_stride) + k0;
          for (int kk = tid; kk < tile_k; kk += kThreads) {
            dst_x[kk] = TransposedWToFloat(src_x[kk]);
          }
        }
      }
    }
    __syncthreads();

    if (valid_m) {
      const auto accum_slice = [&](int kk) __attribute__((always_inline)) {
        const int col_k = k0 + kk + k_slice;
        const uint4 w_pack = *reinterpret_cast<const uint4*>(
            w_head + (static_cast<std::int64_t>(col_k) * lda) + m_idx);
        float2 wf[4];
        TransposedWUnpack8<TWeight>(w_pack, wf);
        if constexpr (kNMax == 1) {
          const float xv = smem_x[kk + k_slice];
          acc[0][0] = fmaf(wf[0].x, xv, acc[0][0]);
          acc[0][1] = fmaf(wf[0].y, xv, acc[0][1]);
          acc[0][2] = fmaf(wf[1].x, xv, acc[0][2]);
          acc[0][3] = fmaf(wf[1].y, xv, acc[0][3]);
          acc[0][4] = fmaf(wf[2].x, xv, acc[0][4]);
          acc[0][5] = fmaf(wf[2].y, xv, acc[0][5]);
          acc[0][6] = fmaf(wf[3].x, xv, acc[0][6]);
          acc[0][7] = fmaf(wf[3].y, xv, acc[0][7]);
        } else {
#pragma unroll
          for (int c = 0; c < kNMax; ++c) {
            if (c < n) {
              const float xv = smem_x[(c * tile_k_cap) + kk + k_slice];
              acc[c][0] = fmaf(wf[0].x, xv, acc[c][0]);
              acc[c][1] = fmaf(wf[0].y, xv, acc[c][1]);
              acc[c][2] = fmaf(wf[1].x, xv, acc[c][2]);
              acc[c][3] = fmaf(wf[1].y, xv, acc[c][3]);
              acc[c][4] = fmaf(wf[2].x, xv, acc[c][4]);
              acc[c][5] = fmaf(wf[2].y, xv, acc[c][5]);
              acc[c][6] = fmaf(wf[3].x, xv, acc[c][6]);
              acc[c][7] = fmaf(wf[3].y, xv, acc[c][7]);
            }
          }
        }
      };

      const int full_k = tile_k & ~(kSlices - 1);
#pragma unroll 4
      for (int kk = 0; kk < full_k; kk += kSlices) {
        accum_slice(kk);
      }
      if (full_k + k_slice < tile_k) {
        accum_slice(full_k);
      }
    }
  }

  if constexpr (kBm == 128) {
    for (int c = 0; c < kNMax; ++c) {
      if (c < n) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          float v = acc[c][r];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc[c][r] = v;
        }
      }
    }
    __syncthreads();

    if ((tid & 31) < 16 && valid_m) {
      const int warp = tid >> 5;
      const int m_off = lane_m * 8;
      for (int c = 0; c < kNMax; ++c) {
        if (c < n) {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            smem_red[warp][c][m_off + r] = acc[c][r];
          }
        }
      }
    }
  } else {
    __syncthreads();

    if (valid_m) {
      const int m_off = lane_m * 8;
      for (int c = 0; c < kNMax; ++c) {
        if (c < n) {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            smem_red[k_slice][c][m_off + r] = acc[c][r];
          }
        }
      }
    }
  }
  __syncthreads();
  ggml_cuda_pdl_lc();

  float* mul_head = mul + (static_cast<std::int64_t>(head) * (static_cast<std::int64_t>(m) * n));
  for (int idx = tid; idx < kBm * n; idx += kThreads) {
    const int m_off = idx % kBm;
    const int c = idx / kBm;
    const int gm = m_base + m_off;
    if (gm < m) {
      float sum = 0.0f;
#pragma unroll
      for (int s = 0; s < kRedSlots; ++s) {
        sum += smem_red[s][c][m_off];
      }
      mul_head[(static_cast<std::int64_t>(c) * m) + gm] = sum;
    }
  }
}

template <typename TWeight, typename TX>
void LaunchMulMatTransposedWGemvPdl(cudaStream_t stream, const TWeight* w, const TX* x, float* mul,
                                    int m, int n, int k, int batch, int lda, std::int64_t sma,
                                    std::int64_t x_col_stride, std::int64_t smb) {
  const int tile_k_cap = (k <= 256) ? 256 : 512;
  const int k_n_max = (n == 1) ? 1 : (n == 2) ? 2 : (n <= 4) ? 4 : 8;
  const dim3 block(128U, 1U, 1U);
  if (m >= 256) {
    const dim3 grid(static_cast<unsigned>((m + 255) / 256), static_cast<unsigned>(batch), 1U);
    if (n <= 4) {
      const dim3 block256(256U, 1U, 1U);
      const std::size_t smem_bytes =
          std::max(static_cast<std::size_t>(8 * k_n_max * 256) * sizeof(float),
                   static_cast<std::size_t>(k_n_max * tile_k_cap) * sizeof(float));
      const auto lp = ggml_cuda_kernel_launch_params(grid, block256, smem_bytes, stream);
      if (n == 1) {
        ggml_cuda_kernel_launch(MulMatTransposedWGemvPdlKernel<TWeight, TX, 1, 256, 256>, lp, w, x,
                                mul, m, n, k, lda, sma, x_col_stride, smb, tile_k_cap);
      } else if (n == 2) {
        ggml_cuda_kernel_launch(MulMatTransposedWGemvPdlKernel<TWeight, TX, 2, 256, 256>, lp, w, x,
                                mul, m, n, k, lda, sma, x_col_stride, smb, tile_k_cap);
      } else {
        ggml_cuda_kernel_launch(MulMatTransposedWGemvPdlKernel<TWeight, TX, 4, 256, 256>, lp, w, x,
                                mul, m, n, k, lda, sma, x_col_stride, smb, tile_k_cap);
      }
    } else {
      const std::size_t smem_bytes =
          std::max(static_cast<std::size_t>(4 * k_n_max * 256) * sizeof(float),
                   static_cast<std::size_t>(k_n_max * tile_k_cap) * sizeof(float));
      const auto lp = ggml_cuda_kernel_launch_params(grid, block, smem_bytes, stream);
      ggml_cuda_kernel_launch(MulMatTransposedWGemvPdlKernel<TWeight, TX, 8, 256, 128>, lp, w, x,
                              mul, m, n, k, lda, sma, x_col_stride, smb, tile_k_cap);
    }
  } else {
    const dim3 grid(static_cast<unsigned>((m + 127) / 128), static_cast<unsigned>(batch), 1U);
    const std::size_t smem_bytes =
        std::max(static_cast<std::size_t>(4 * k_n_max * 128) * sizeof(float),
                 static_cast<std::size_t>(k_n_max * tile_k_cap) * sizeof(float));
    const auto lp = ggml_cuda_kernel_launch_params(grid, block, smem_bytes, stream);
    if (n == 1) {
      ggml_cuda_kernel_launch(MulMatTransposedWGemvPdlKernel<TWeight, TX, 1, 128>, lp, w, x, mul, m,
                              n, k, lda, sma, x_col_stride, smb, tile_k_cap);
    } else if (n == 2) {
      ggml_cuda_kernel_launch(MulMatTransposedWGemvPdlKernel<TWeight, TX, 2, 128>, lp, w, x, mul, m,
                              n, k, lda, sma, x_col_stride, smb, tile_k_cap);
    } else if (n <= 4) {
      ggml_cuda_kernel_launch(MulMatTransposedWGemvPdlKernel<TWeight, TX, 4, 128>, lp, w, x, mul, m,
                              n, k, lda, sma, x_col_stride, smb, tile_k_cap);
    } else {
      ggml_cuda_kernel_launch(MulMatTransposedWGemvPdlKernel<TWeight, TX, 8, 128>, lp, w, x, mul, m,
                              n, k, lda, sma, x_col_stride, smb, tile_k_cap);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::expected<void, KernelFailure> RunMulMatTransposedW(LaunchContext& launch, ggml_tensor* cont,
                                                        ggml_tensor* mul) {
  if (auto checked = CheckMulMatTransposedW(cont, mul); !checked) return checked;
  if (launch.cublas() == nullptr) {
    return Refused("llmp.mul_mat_transposed_w requires a cuBLAS context");
  }
  const ggml_tensor* w = cont->src[0];
  const ggml_tensor* x = mul->src[1];
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (w->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(device.cc)) {
    return Refused("llmp.mul_mat_transposed_w F16 requires fast FP16 hardware");
  }
  if (w->type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(device.cc)) {
    return Refused("llmp.mul_mat_transposed_w BF16 requires fast BF16 hardware");
  }
  for (const LaunchContext::Workspace workspace :
       {launch.workspace(), launch.cublas()->workspace()}) {
    for (const ggml_tensor* t : {w, x, static_cast<const ggml_tensor*>(mul)}) {
      if (auto clear = CheckClearOf(t, workspace.base, workspace.size.value()); !clear) {
        return clear;
      }
    }
  }
  const int m = static_cast<int>(w->ne[1]);
  const int n = static_cast<int>(x->ne[1]);
  const int k = static_cast<int>(w->ne[0]);
  const int batch = static_cast<int>(x->ne[2]);
  const std::size_t elem = ggml_type_size(w->type);
  const int lda = static_cast<int>(w->nb[0] / elem);
  const std::int64_t sma = w->ne[2] == 1 ? 0LL : static_cast<std::int64_t>(w->nb[2] / elem);
  const bool use_gemv =
      n <= 8 && batch <= 65535 && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
      (x->type == GGML_TYPE_F32 || (x->type == GGML_TYPE_F16 && w->type == GGML_TYPE_F16)) &&
      (k % 8 == 0) && (m % 8 == 0) && (lda % 8 == 0) && (sma % 8 == 0) &&
      (reinterpret_cast<std::uintptr_t>(w->data) % 16U) == 0U;
  const bool need_conv = !use_gemv && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
                         x->type == GGML_TYPE_F32;
  const std::uint64_t scratch =
      need_conv
          ? (((static_cast<std::uint64_t>(ggml_nelements(x)) * 2ULL) + 255ULL) / 256ULL) * 256ULL
          : 0ULL;
  return launch.Run(base::Bytes(scratch), [w, x, mul, m, n, k, batch, lda, sma, use_gemv,
                                           need_conv](ggml_backend_cuda_context& context) {
    const std::size_t elem = ggml_type_size(w->type);
    const std::size_t x_elem = ggml_type_size(x->type);
    if (use_gemv) {
      const std::int64_t x_col_stride = n > 1 ? static_cast<std::int64_t>(x->nb[1] / x_elem) : 0LL;
      const std::int64_t smb = x->ne[2] == 1 ? 0LL : static_cast<std::int64_t>(x->nb[2] / x_elem);
      if (w->type == GGML_TYPE_F16) {
        if (x->type == GGML_TYPE_F16) {
          LaunchMulMatTransposedWGemvPdl<half, half>(
              context.stream(), static_cast<const half*>(w->data),
              static_cast<const half*>(x->data), static_cast<float*>(mul->data), m, n, k, batch,
              lda, sma, x_col_stride, smb);
        } else {
          LaunchMulMatTransposedWGemvPdl<half, float>(
              context.stream(), static_cast<const half*>(w->data),
              static_cast<const float*>(x->data), static_cast<float*>(mul->data), m, n, k, batch,
              lda, sma, x_col_stride, smb);
        }
      } else {
        LaunchMulMatTransposedWGemvPdl<nv_bfloat16, float>(
            context.stream(), static_cast<const nv_bfloat16*>(w->data),
            static_cast<const float*>(x->data), static_cast<float*>(mul->data), m, n, k, batch, lda,
            sma, x_col_stride, smb);
      }
      return;
    }
    const int ldc = static_cast<int>(mul->ne[0]);
    const long long smc = static_cast<long long>(mul->ne[0]) * mul->ne[1];
    const float alpha = 1.0f;
    const float beta = 0.0f;

    ggml_cuda_pool_alloc<half> x_f16(context.pool());
    ggml_cuda_pool_alloc<nv_bfloat16> x_bf16(context.pool());
    const void* x_ptr = x->data;
    int ldb = (n == 1) ? k : static_cast<int>(x->nb[1] / x_elem);
    long long smb = x->ne[2] == 1 ? 0LL : static_cast<long long>(x->nb[2] / x_elem);
    cudaDataType_t ab_type = CUDA_R_32F;
    if (w->type == GGML_TYPE_F16) {
      ab_type = CUDA_R_16F;
      if (need_conv) {
        const std::int64_t x_elems = ggml_nelements(x);
        x_f16.alloc(static_cast<std::size_t>(x_elems));
        if (ggml_is_contiguous(x)) {
          const to_fp16_cuda_t conv = ggml_get_to_fp16_cuda(x->type);
          conv(x->data, x_f16.get(), x_elems, context.stream());
        } else {
          const to_fp16_nc_cuda_t conv = ggml_get_to_fp16_nc_cuda(x->type);
          conv(x->data, x_f16.get(), x->ne[0], x->ne[1], x->ne[2], x->ne[3],
               static_cast<std::int64_t>(x->nb[1] / sizeof(float)),
               static_cast<std::int64_t>(x->nb[2] / sizeof(float)),
               static_cast<std::int64_t>(x->nb[3] / sizeof(float)), context.stream());
        }
        x_ptr = x_f16.get();
        ldb = k;
        smb = static_cast<long long>(k) * n;
      }
    } else if (w->type == GGML_TYPE_BF16) {
      ab_type = CUDA_R_16BF;
      if (need_conv) {
        const std::int64_t x_elems = ggml_nelements(x);
        x_bf16.alloc(static_cast<std::size_t>(x_elems));
        if (ggml_is_contiguous(x)) {
          const to_bf16_cuda_t conv = ggml_get_to_bf16_cuda(x->type);
          conv(x->data, x_bf16.get(), x_elems, context.stream());
        } else {
          const to_bf16_nc_cuda_t conv = ggml_get_to_bf16_nc_cuda(x->type);
          conv(x->data, x_bf16.get(), x->ne[0], x->ne[1], x->ne[2], x->ne[3],
               static_cast<std::int64_t>(x->nb[1] / sizeof(float)),
               static_cast<std::int64_t>(x->nb[2] / sizeof(float)),
               static_cast<std::int64_t>(x->nb[3] / sizeof(float)), context.stream());
        }
        x_ptr = x_bf16.get();
        ldb = k;
        smb = static_cast<long long>(k) * n;
      }
    }

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(context.cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, m, n,
                                            k, &alpha, w->data, ab_type, lda, sma, x_ptr, ab_type,
                                            ldb, smb, &beta, mul->data, CUDA_R_32F, ldc, smc, batch,
                                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  });
}

std::expected<void, KernelFailure> RunCopy3dF16(LaunchContext& launch, ggml_tensor* cont,
                                                ggml_tensor* cpy) {
  if (auto checked = CheckCopy3dF16(cont, cpy); !checked) return checked;
  return launch.Run(base::Bytes(0), [cont, cpy](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = cont->src[0];
    const int ne0_4 = static_cast<int>(x->ne[0] / 4);
    const int ne1 = static_cast<int>(x->ne[1]);
    const int ne2 = static_cast<int>(x->ne[2]);
    const std::int64_t sb1_4 = static_cast<std::int64_t>(x->nb[1] / 16);
    const std::int64_t sb2_4 = static_cast<std::int64_t>(x->nb[2] / 16);
    const std::int64_t sb3_4 = static_cast<std::int64_t>(x->nb[3] / 16);
    const std::int64_t n23 = static_cast<std::int64_t>(ne2) * x->ne[3];
    const unsigned bx = ne0_4 <= 16 ? 16U : 32U;
    const unsigned by = 256U / bx;
    if (n23 <= 65535 && ((ne1 + static_cast<int>(by) - 1) / static_cast<int>(by)) <= 65535) {
      const dim3 grid(
          1U, static_cast<unsigned>((ne1 + static_cast<int>(by) - 1) / static_cast<int>(by)),
          static_cast<unsigned>(n23));
      Copy4dDim0ToF16GridKernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
          reinterpret_cast<const float4*>(x->data), reinterpret_cast<half2*>(cpy->data), ne0_4, ne1,
          ne2, sb1_4, sb2_4, sb3_4);
    } else {
      const std::int64_t n4 = ggml_nelements(cpy) / 4;
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
      Copy3dDim0ToF16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
          reinterpret_cast<const float4*>(x->data), reinterpret_cast<half2*>(cpy->data), ne0_4, ne1,
          ne2, sb1_4, sb2_4, sb3_4, n4);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunTransposeAddTranspose(LaunchContext& launch, ggml_tensor* t1,
                                                            ggml_tensor* add, ggml_tensor* t2) {
  if (auto checked = CheckTransposeAddTranspose(t1, add, t2); !checked) return checked;
  return launch.Run(base::Bytes(0), [t1, add, t2](ggml_backend_cuda_context& context) {
    const auto unwrap = [](const ggml_tensor* p) {
      while (p != nullptr && p->op == GGML_OP_RESHAPE && p->view_src != nullptr) p = p->view_src;
      return p;
    };
    const ggml_tensor* x = t1->src[0];
    const ggml_tensor* res = unwrap(add->src[0]) == t1 ? add->src[1] : add->src[0];
    const int c_dim = static_cast<int>(x->ne[0]);
    const int r_dim = static_cast<int>(x->ne[1] * x->ne[2]);
    const auto batch = static_cast<unsigned>(x->ne[3]);
    const dim3 grid(static_cast<unsigned>((r_dim + 31) / 32),
                    static_cast<unsigned>((c_dim + 31) / 32), batch);
    const dim3 block(32, 8);
    TransposeAddTransposeKernel<<<grid, block, 0, context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(res->data),
        static_cast<float*>(add->data), static_cast<float*>(t2->data), r_dim, c_dim);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunMlpGeluF16(LaunchContext& launch, ggml_tensor* fc1,
                                                 ggml_tensor* add1, ggml_tensor* gelu,
                                                 ggml_tensor* fc2, ggml_tensor* add2,
                                                 ggml_tensor* ln_res, ggml_tensor* ln_norm,
                                                 ggml_tensor* ln_mul, ggml_tensor* ln_add) {
  if (auto checked = CheckMlpGeluF16(fc1, add1, gelu, fc2, add2, ln_res, ln_norm, ln_mul, ln_add);
      !checked)
    return checked;
  if (launch.cublas() == nullptr) return Refused("the launch context lends no cuBLAS handle");
  for (const LaunchContext::Workspace workspace :
       {launch.workspace(), launch.cublas()->workspace()}) {
    for (const ggml_tensor* t : {fc1, add1, fc2, add2, ln_res, ln_norm, ln_mul, ln_add}) {
      if (t == nullptr) continue;
      if (auto clear = CheckClearOf(t, workspace.base, workspace.size.value()); !clear)
        return clear;
    }
  }
  const bool x_is_bf16 = fc1->src[1]->type == GGML_TYPE_BF16;
  const std::uint64_t x_bytes =
      x_is_bf16
          ? 0ULL
          : ((static_cast<std::uint64_t>(ggml_nelements(fc1->src[1])) * sizeof(half) + 255ULL) /
             256ULL) *
                256ULL;
  const std::uint64_t b1_bytes =
      ((static_cast<std::uint64_t>(ggml_nelements(add1->src[1])) * sizeof(half) + 255ULL) /
       256ULL) *
      256ULL;
  const std::uint64_t h_bytes =
      ((static_cast<std::uint64_t>(ggml_nelements(fc1)) * sizeof(half) + 255ULL) / 256ULL) * 256ULL;
  const std::uint64_t scratch = x_bytes + b1_bytes + h_bytes;
  const auto lt = launch.cublas()->workspace();
  return launch.Run(base::Bytes(scratch), [fc1, add1, fc2, add2, ln_res, ln_norm, ln_mul, ln_add,
                                           lt, x_is_bf16](ggml_backend_cuda_context& context) {
    const ggml_tensor* w1 = fc1->src[0];
    const ggml_tensor* x = fc1->src[1];
    const ggml_tensor* b1 = add1->src[1];
    const ggml_tensor* w2 = fc2->src[0];
    const ggml_tensor* b2 = add2->src[0] == fc2 ? add2->src[1] : add2->src[0];
    const int m1 = static_cast<int>(w1->ne[1]);
    const int n = static_cast<int>(x->ne[1]);
    const int k1 = static_cast<int>(w1->ne[0]);
    const int m2 = static_cast<int>(w2->ne[1]);
    const std::int64_t x_elems = ggml_nelements(x);
    const std::int64_t h_elems = ggml_nelements(fc1);
    const bool is_bf16 = w1->type == GGML_TYPE_BF16;
    const cudaDataType_t ab_type = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    ggml_cuda_pool_alloc<std::uint16_t> x_half(context.pool(),
                                               x_is_bf16 ? 0U : static_cast<std::size_t>(x_elems));
    ggml_cuda_pool_alloc<std::uint16_t> b1_half(context.pool(), static_cast<std::size_t>(m1));
    ggml_cuda_pool_alloc<std::uint16_t> h_half(context.pool(), static_cast<std::size_t>(h_elems));
    const void* x_ptr = x_is_bf16 ? x->data : static_cast<const void*>(x_half.get());
    if (!x_is_bf16) {
      if (ln_res != nullptr) {
        const ggml_tensor* a = ln_res->src[0];
        const ggml_tensor* b = ln_res->src[1];
        const ggml_tensor* ln_x = ln_norm->src[0];
        const ggml_tensor* w = ln_mul->src[0] == ln_norm ? ln_mul->src[1] : ln_mul->src[0];
        const ggml_tensor* bias = ln_add->src[0] == ln_mul ? ln_add->src[1] : ln_add->src[0];
        float eps = 0.0f;
        std::memcpy(&eps, ln_norm->op_params, sizeof(float));
        const int cols = static_cast<int>(ln_x->ne[0]);
        const unsigned rows = static_cast<unsigned>(ln_x->ne[1]);
        AddLayerNormAffineVec4Kernel<1><<<rows, kThreads, 0, context.stream()>>>(
            static_cast<const float*>(a->data), static_cast<const float*>(b->data),
            static_cast<const float*>(w->data), static_cast<const float*>(bias->data),
            static_cast<float*>(ln_res->data), reinterpret_cast<half*>(x_half.get()), cols, eps);
      } else if ((x_elems & 3) == 0) {
        const std::int64_t n4 = x_elems / 4;
        const auto blocks =
            static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
        if (is_bf16) {
          F32ToBf16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
              reinterpret_cast<const float4*>(x->data),
              reinterpret_cast<nv_bfloat162*>(x_half.get()), n4);
        } else {
          F32ToF16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
              reinterpret_cast<const float4*>(x->data), reinterpret_cast<half2*>(x_half.get()), n4);
        }
      } else {
        const auto blocks = static_cast<unsigned>(
            std::min<std::int64_t>((x_elems + kThreads - 1) / kThreads, 65535));
        if (is_bf16) {
          F32ToBf16ScalarKernel<<<blocks, kThreads, 0, context.stream()>>>(
              static_cast<const float*>(x->data), reinterpret_cast<nv_bfloat16*>(x_half.get()),
              x_elems);
        } else {
          F32ToF16ScalarKernel<<<blocks, kThreads, 0, context.stream()>>>(
              static_cast<const float*>(x->data), reinterpret_cast<half*>(x_half.get()), x_elems);
        }
      }
    }
    {
      const std::int64_t b4 = m1 / 4;
      const auto bblocks =
          static_cast<unsigned>(std::min<std::int64_t>((b4 + kThreads - 1) / kThreads, 65535));
      if (is_bf16) {
        F32ToBf16Vec4Kernel<<<bblocks, kThreads, 0, context.stream()>>>(
            reinterpret_cast<const float4*>(b1->data),
            reinterpret_cast<nv_bfloat162*>(b1_half.get()), b4);
      } else {
        F32ToF16Vec4Kernel<<<bblocks, kThreads, 0, context.stream()>>>(
            reinterpret_cast<const float4*>(b1->data), reinterpret_cast<half2*>(b1_half.get()), b4);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    const bool gelu_ok =
        is_bf16 ? internal::TryHeuristicBf16GeluGemm(context, lt.base, lt.size.value(), m1, n, k1,
                                                     w1->data, x_ptr, b1_half.get(), h_half.get())
                : internal::TryHeuristicF16GeluGemm(context, lt.base, lt.size.value(), m1, n, k1,
                                                    w1->data, x_ptr, b1_half.get(), h_half.get());
    if (!gelu_ok) {
      const bool fc1_ok =
          is_bf16 ? internal::TryHeuristicBf16BiasGemm(context, lt.base, lt.size.value(), m1, n, k1,
                                                       w1->data, x_ptr, nullptr, fc1->data)
                  : internal::TryHeuristicF16Gemm(context, lt.base, lt.size.value(), m1, n, k1,
                                                  w1->data, x_ptr, nullptr, fc1->data);
      if (!fc1_ok) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(context.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, m1, n, k1,
                                  &alpha, w1->data, ab_type, k1, x_ptr, ab_type, k1, &beta,
                                  fc1->data, CUDA_R_32F, m1, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }
      const std::int64_t h4 = h_elems / 4;
      const int h_cols4 = m1 / 4;
      const auto hblocks =
          static_cast<unsigned>(std::min<std::int64_t>((h4 + kThreads - 1) / kThreads, 65535));
      if (is_bf16) {
        AddBiasGeluTanhToBf16Vec4Kernel<<<hblocks, kThreads, 0, context.stream()>>>(
            reinterpret_cast<const float4*>(fc1->data), reinterpret_cast<const float4*>(b1->data),
            reinterpret_cast<nv_bfloat162*>(h_half.get()), h4, h_cols4);
      } else {
        AddBiasGeluTanhToF16Vec4Kernel<<<hblocks, kThreads, 0, context.stream()>>>(
            reinterpret_cast<const float4*>(fc1->data), reinterpret_cast<const float4*>(b1->data),
            reinterpret_cast<half2*>(h_half.get()), h4, h_cols4);
      }
      CUDA_CHECK(cudaGetLastError());
    }
    const bool fc2_ok =
        is_bf16 ? internal::TryHeuristicBf16BiasGemm(context, lt.base, lt.size.value(), m2, n, m1,
                                                     w2->data, h_half.get(), b2->data, add2->data)
                : internal::TryHeuristicF16Gemm(context, lt.base, lt.size.value(), m2, n, m1,
                                                w2->data, h_half.get(), b2->data, add2->data);
    if (fc2_ok) {
      return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(context.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, m2, n, m1, &alpha,
                              w2->data, ab_type, m1, h_half.get(), ab_type, m1, &beta, add2->data,
                              CUDA_R_32F, m2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const std::int64_t out4 = ggml_nelements(add2) / 4;
    const int out_cols4 = m2 / 4;
    const auto oblocks =
        static_cast<unsigned>(std::min<std::int64_t>((out4 + kThreads - 1) / kThreads, 65535));
    AddBiasVec4Kernel<<<oblocks, kThreads, 0, context.stream()>>>(
        reinterpret_cast<const float4*>(add2->data), reinterpret_cast<const float4*>(b2->data),
        reinterpret_cast<float4*>(add2->data), out4, out_cols4);
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {
__global__ void ClampBf16Vec4Kernel(const float4* __restrict__ src, uint2* __restrict__ dst,
                                    float lo, float hi, std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = src[i];
    const nv_bfloat162 b0 =
        __floats2bfloat162_rn(fminf(fmaxf(v.x, lo), hi), fminf(fmaxf(v.y, lo), hi));
    const nv_bfloat162 b1 =
        __floats2bfloat162_rn(fminf(fmaxf(v.z, lo), hi), fminf(fmaxf(v.w, lo), hi));
    uint2 out;
    std::memcpy(&out.x, &b0, sizeof(out.x));
    std::memcpy(&out.y, &b1, sizeof(out.y));
    dst[i] = out;
  }
}
}  // namespace

std::expected<void, KernelFailure> RunClampBf16(LaunchContext& launch, ggml_tensor* clamp,
                                                ggml_tensor* bf16) {
  if (auto checked = CheckClampBf16(clamp, bf16); !checked) return checked;
  float lo = 0.0f;
  float hi = 0.0f;
  std::memcpy(&lo, clamp->op_params, sizeof(float));
  std::memcpy(&hi, clamp->op_params + 1, sizeof(float));
  return launch.Run(base::Bytes(0), [clamp, bf16, lo, hi](ggml_backend_cuda_context& context) {
    const std::int64_t n4 = ggml_nelements(bf16) / 4;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
    ClampBf16Vec4Kernel<<<blocks, kThreads, 0, context.stream()>>>(
        reinterpret_cast<const float4*>(clamp->src[0]->data), reinterpret_cast<uint2*>(bf16->data),
        lo, hi, n4);
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {
template <int kBlockThreads, bool kWeighted>
__global__ void __launch_bounds__(kBlockThreads)
    ClampRmsNormVec4Kernel(const float4* __restrict__ src, const float4* __restrict__ weight,
                           float4* __restrict__ dst, int width4, float lo, float hi, float eps) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const float4* xr = src + row * width4;
  float4* yr = dst + row * width4;
  const int tid = static_cast<int>(threadIdx.x);
  float sum = 0.0f;
  for (int i = tid; i < width4; i += kBlockThreads) {
    const float4 v = xr[i];
    const float x0 = fminf(fmaxf(v.x, lo), hi);
    const float x1 = fminf(fmaxf(v.y, lo), hi);
    const float x2 = fminf(fmaxf(v.z, lo), hi);
    const float x3 = fminf(fmaxf(v.w, lo), hi);
    sum = fmaf(x0, x0, sum);
    sum = fmaf(x1, x1, sum);
    sum = fmaf(x2, x2, sum);
    sum = fmaf(x3, x3, sum);
  }
  sum = WarpSum(sum);
  if constexpr (kBlockThreads > 32) {
    if ((tid & 31) == 0) shared[tid >> 5] = sum;
    __syncthreads();
    sum = WarpSum((tid & 31) < (kBlockThreads >> 5) ? shared[tid & 31] : 0.0f);
  }
  const float scale = rsqrtf(sum / static_cast<float>(width4 * 4) + eps);
  for (int i = tid; i < width4; i += kBlockThreads) {
    const float4 v = xr[i];
    float x0 = fminf(fmaxf(v.x, lo), hi) * scale;
    float x1 = fminf(fmaxf(v.y, lo), hi) * scale;
    float x2 = fminf(fmaxf(v.z, lo), hi) * scale;
    float x3 = fminf(fmaxf(v.w, lo), hi) * scale;
    if constexpr (kWeighted) {
      const float4 w = weight[i];
      x0 *= w.x;
      x1 *= w.y;
      x2 *= w.z;
      x3 *= w.w;
    }
    yr[i] = make_float4(x0, x1, x2, x3);
  }
}

__global__ void __launch_bounds__(256)
    ClampRmsNormScalarKernel(const float* __restrict__ src, const float* __restrict__ weight,
                             float* __restrict__ dst, int width, float lo, float hi, float eps) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const float* xr = src + row * width;
  float* yr = dst + row * width;
  const int tid = static_cast<int>(threadIdx.x);
  float sum = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float v = fminf(fmaxf(xr[i], lo), hi);
    sum = fmaf(v, v, sum);
  }
  sum = WarpSum(sum);
  if ((tid & 31) == 0) shared[tid >> 5] = sum;
  __syncthreads();
  sum = WarpSum((tid & 31) < 8 ? shared[tid & 31] : 0.0f);
  const float scale = rsqrtf(sum / static_cast<float>(width) + eps);
  for (int i = tid; i < width; i += 256) {
    float v = fminf(fmaxf(xr[i], lo), hi) * scale;
    if (weight != nullptr) v *= weight[i];
    yr[i] = v;
  }
}

__device__ __forceinline__ float GeluTanhF32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kCoeff * x * x)));
}

__device__ __forceinline__ float SiluF32(float x) { return x / (1.0f + expf(-x)); }

template <bool kGeluTanh, bool kPreClamp>
__global__ void GluClampBf16Vec4Kernel(const float4* __restrict__ gate,
                                       const float4* __restrict__ up, uint2* __restrict__ dst,
                                       float g_lo, float g_hi, float u_lo, float u_hi, float o_lo,
                                       float o_hi, std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  auto apply = [&](float g, float u) -> float {
    if constexpr (kPreClamp) {
      g = fminf(fmaxf(g, g_lo), g_hi);
      u = fminf(fmaxf(u, u_lo), u_hi);
    }
    const float a = kGeluTanh ? GeluTanhF32(g) : SiluF32(g);
    return fminf(fmaxf(a * u, o_lo), o_hi);
  };
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 gv = gate[i];
    const float4 uv = up[i];
    const nv_bfloat162 b0 = __floats2bfloat162_rn(apply(gv.x, uv.x), apply(gv.y, uv.y));
    const nv_bfloat162 b1 = __floats2bfloat162_rn(apply(gv.z, uv.z), apply(gv.w, uv.w));
    uint2 out;
    std::memcpy(&out.x, &b0, sizeof(out.x));
    std::memcpy(&out.y, &b1, sizeof(out.y));
    dst[i] = out;
  }
}

struct RopeNdArgs {
  const std::int32_t* pos[4];
  int dims[4];
  int pair_ends[4];
  int offsets[4];
  float inv_dims[4];
  float scales[4];
  int n_axes;
};

template <bool kNeox, bool kTranspose, bool kOutF16>
__global__ void __launch_bounds__(256)
    RopeNdKernel(const float* __restrict__ src, RopeNdArgs args, void* __restrict__ dst_raw, int d,
                 int heads, int n_tokens, float base) {
  const int half = d >> 1;
  const bool vec2_src = !kNeox && ((reinterpret_cast<std::uintptr_t>(src) & 7U) == 0);
  const bool vec2_dst =
      !kNeox && ((reinterpret_cast<std::uintptr_t>(dst_raw) & (kOutF16 ? 3U : 7U)) == 0);
  auto store = [&](std::int64_t idx, float v) {
    if constexpr (kOutF16) {
      static_cast<__half*>(dst_raw)[idx] = __float2half_rn(v);
    } else {
      static_cast<float*>(dst_raw)[idx] = v;
    }
  };
  // Precompute per-pair frequency, axis, and element indices once per block when half <= 256,
  // avoiding millions of redundant powf() calls, and loop over heads per (t, pair) so __sincosf()
  // is computed once per (t, pair) instead of once per head.
  if (half <= 256) {
    __shared__ float s_inv_freq[256];
    __shared__ int s_axis[256];
    __shared__ int s_i0[256];
    __shared__ int s_i1[256];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < half) {
      int axis = 0;
      int prev_end = 0;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        if (a + 1 < args.n_axes && tid >= args.pair_ends[a]) {
          axis = a + 1;
          prev_end = args.pair_ends[a];
        }
      }
      const int i = tid - prev_end;
      s_axis[tid] = axis;
      s_inv_freq[tid] = powf(base, static_cast<float>(i) * args.inv_dims[axis]) * args.scales[axis];
      const int axis_off = args.offsets[axis];
      const int i0 = kNeox ? (axis_off + i) : (axis_off + 2 * i);
      const int i1 = kNeox ? (i0 + (args.dims[axis] >> 1)) : (i0 + 1);
      s_i0[tid] = i0;
      s_i1[tid] = i1;
    }
    __syncthreads();
    const std::int64_t total_tp = static_cast<std::int64_t>(n_tokens) * half;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + tid;
         idx < total_tp; idx += stride) {
      const int pair = static_cast<int>(idx % half);
      const int t = static_cast<int>(idx / half);
      const int axis = s_axis[pair];
      const float theta = static_cast<float>(__ldg(args.pos[axis] + t)) * s_inv_freq[pair];
      float s = 0.0f;
      float c = 0.0f;
      __sincosf(theta, &s, &c);
      const int i0 = s_i0[pair];
      const int i1 = s_i1[pair];
      const std::int64_t t_in_base = static_cast<std::int64_t>(t) * heads * d;
      for (int h = 0; h < heads; ++h) {
        const std::int64_t in_base = t_in_base + static_cast<std::int64_t>(h) * d;
        const std::int64_t out_base =
            kTranspose ? ((static_cast<std::int64_t>(h) * n_tokens + t) * d) : in_base;
        float x0;
        float x1;
        if constexpr (!kNeox) {
          if (vec2_src) {
            const float2 xv = reinterpret_cast<const float2*>(src + in_base)[pair];
            x0 = xv.x;
            x1 = xv.y;
          } else {
            x0 = __ldg(src + in_base + i0);
            x1 = __ldg(src + in_base + i1);
          }
        } else {
          x0 = __ldg(src + in_base + i0);
          x1 = __ldg(src + in_base + i1);
        }
        const float y0 = x0 * c - x1 * s;
        const float y1 = x0 * s + x1 * c;
        if constexpr (!kNeox) {
          if (vec2_dst) {
            if constexpr (kOutF16) {
              reinterpret_cast<__half2*>(static_cast<__half*>(dst_raw) + out_base)[pair] =
                  __floats2half2_rn(y0, y1);
            } else {
              reinterpret_cast<float2*>(static_cast<float*>(dst_raw) + out_base)[pair] =
                  make_float2(y0, y1);
            }
          } else {
            store(out_base + i0, y0);
            store(out_base + i1, y1);
          }
        } else {
          store(out_base + i0, y0);
          store(out_base + i1, y1);
        }
      }
    }
    return;
  }
  const std::int64_t total_pairs = static_cast<std::int64_t>(half) * heads * n_tokens;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_pairs; idx += stride) {
    const int pair = static_cast<int>(idx % half);
    const std::int64_t ht = idx / half;
    const int h = static_cast<int>(ht % heads);
    const int t = static_cast<int>(ht / heads);
    int axis = 0;
    int prev_end = 0;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      if (a + 1 < args.n_axes && pair >= args.pair_ends[a]) {
        axis = a + 1;
        prev_end = args.pair_ends[a];
      }
    }
    const int i = pair - prev_end;
    const float pos = static_cast<float>(args.pos[axis][t]);
    const float theta =
        pos * powf(base, static_cast<float>(i) * args.inv_dims[axis]) * args.scales[axis];
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(theta, &s, &c);
    const int axis_off = args.offsets[axis];
    const int i0 = kNeox ? (axis_off + i) : (axis_off + 2 * i);
    const int i1 = kNeox ? (i0 + (args.dims[axis] >> 1)) : (i0 + 1);
    const std::int64_t in_base = (static_cast<std::int64_t>(t) * heads + h) * d;
    const std::int64_t out_base =
        kTranspose ? ((static_cast<std::int64_t>(h) * n_tokens + t) * d) : in_base;
    const float x0 = src[in_base + i0];
    const float x1 = src[in_base + i1];
    store(out_base + i0, x0 * c - x1 * s);
    store(out_base + i1, x0 * s + x1 * c);
  }
}

// Fused [N, D, H] -> [D, H, N] (or [D, N, H]) normal-mode multi-axis RoPE [-> F16].
// Tiles 32 tokens x 32 channels (16 pairs) in shared memory, precomputing cos/sin once per tile
// across all heads and performing coalesced global loads along N and coalesced float2/half2 stores
// along D.
template <bool kTransposeOut, bool kOutF16>
__global__ void __launch_bounds__(256)
    RopeNdTransposeInKernel(const float* __restrict__ src, std::int64_t in_stride_d,
                            std::int64_t in_stride_h, RopeNdArgs args, void* __restrict__ dst_raw,
                            int d, int heads, int n_tokens, float base) {
  __shared__ float s_tile[32][33];
  __shared__ float s_cos[32][16];
  __shared__ float s_sin[32][16];
  const int tid = static_cast<int>(threadIdx.x);
  const int t0 = static_cast<int>(blockIdx.x) * 32;
  const int c0 = static_cast<int>(blockIdx.y) * 32;
  const int half = d >> 1;
  const bool vec2_dst = (reinterpret_cast<std::uintptr_t>(dst_raw) & (kOutF16 ? 3U : 7U)) == 0;

  // Precompute 32x16 cos/sin entries once per CTA across all heads.
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * 256;
    const int lt = idx >> 4;
    const int lp = idx & 15;
    const int t_g = t0 + lt;
    const int p_g = (c0 >> 1) + lp;
    if (t_g < n_tokens && p_g < half) {
      int axis = 0;
      int prev_end = 0;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        if (a + 1 < args.n_axes && p_g >= args.pair_ends[a]) {
          axis = a + 1;
          prev_end = args.pair_ends[a];
        }
      }
      const int i = p_g - prev_end;
      const float inv_freq =
          powf(base, static_cast<float>(i) * args.inv_dims[axis]) * args.scales[axis];
      const float theta = static_cast<float>(args.pos[axis][t_g]) * inv_freq;
      float s = 0.0f;
      float c = 0.0f;
      __sincosf(theta, &s, &c);
      s_sin[lt][lp] = s;
      s_cos[lt][lp] = c;
    }
  }
  __syncthreads();

  const int tx = tid & 31;
  const int ty = tid >> 5;
  const int lp = tid & 15;
  const int ty16 = tid >> 4;
  const int c_pair_g = c0 + (lp << 1);
  const std::int64_t t_load = static_cast<std::int64_t>(t0) + tx;

  for (int h = 0; h < heads; ++h) {
    const float* h_src = src + static_cast<std::int64_t>(h) * in_stride_h;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
      const int lc = ty + j;
      const int c_g = c0 + lc;
      if (c_g < d && t_load < n_tokens) {
        s_tile[lc][tx] = h_src[static_cast<std::int64_t>(c_g) * in_stride_d + t_load];
      }
    }
    __syncthreads();
    if (c_pair_g + 1 < d) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int lt = ty16 + (it << 4);
        const int t_g = t0 + lt;
        if (t_g < n_tokens) {
          const float x0 = s_tile[lp << 1][lt];
          const float x1 = s_tile[(lp << 1) + 1][lt];
          const float cs = s_cos[lt][lp];
          const float sn = s_sin[lt][lp];
          const float y0 = x0 * cs - x1 * sn;
          const float y1 = x0 * sn + x1 * cs;
          const std::int64_t out_base = kTransposeOut
                                            ? ((static_cast<std::int64_t>(h) * n_tokens + t_g) * d)
                                            : ((static_cast<std::int64_t>(t_g) * heads + h) * d);
          if constexpr (kOutF16) {
            if (vec2_dst) {
              reinterpret_cast<__half2*>(static_cast<__half*>(dst_raw) + out_base)[c_pair_g >> 1] =
                  __floats2half2_rn(y0, y1);
            } else {
              auto* dp = static_cast<__half*>(dst_raw) + out_base + c_pair_g;
              dp[0] = __float2half_rn(y0);
              dp[1] = __float2half_rn(y1);
            }
          } else {
            if (vec2_dst) {
              reinterpret_cast<float2*>(static_cast<float*>(dst_raw) + out_base)[c_pair_g >> 1] =
                  make_float2(y0, y1);
            } else {
              auto* dp = static_cast<float*>(dst_raw) + out_base + c_pair_g;
              dp[0] = y0;
              dp[1] = y1;
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

__global__ void AddBf16Vec4Kernel(const float4* __restrict__ a, const float4* __restrict__ b,
                                  uint2* __restrict__ dst, std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 va = a[i];
    const float4 vb = b[i];
    const nv_bfloat162 b0 = __floats2bfloat162_rn(va.x + vb.x, va.y + vb.y);
    const nv_bfloat162 b1 = __floats2bfloat162_rn(va.z + vb.z, va.w + vb.w);
    uint2 out;
    std::memcpy(&out.x, &b0, sizeof(out.x));
    std::memcpy(&out.y, &b1, sizeof(out.y));
    dst[i] = out;
  }
}

__global__ void MulAddVec4Kernel(const float4* a, const float4* b, const float4* c, float4* dst,
                                 std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 va = a[i];
    const float4 vb = b[i];
    const float4 vc = c[i];
    dst[i] = float4{fmaf(va.x, vb.x, vc.x), fmaf(va.y, vb.y, vc.y), fmaf(va.z, vb.z, vc.z),
                    fmaf(va.w, vb.w, vc.w)};
  }
}

__global__ void ConcatDim0SwiGluBf16Vec4Kernel(const float4* __restrict__ a,
                                               const float4* __restrict__ gate,
                                               const float4* __restrict__ up,
                                               uint2* __restrict__ dst, std::int64_t c0_4,
                                               std::int64_t c1_4, std::int64_t gate_s4,
                                               std::int64_t up_s4, std::int64_t rows) {
  const std::int64_t tot4 = c0_4 + c1_4;
  const std::int64_t total = rows * tot4;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  auto silu = [](float x) { return x / (1.0f + expf(-x)); };
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const std::int64_t r = idx / tot4;
    const std::int64_t c4 = idx - r * tot4;
    float4 v;
    if (c4 < c0_4) {
      v = a[r * c0_4 + c4];
    } else {
      const std::int64_t j = c4 - c0_4;
      const float4 vg = gate[r * gate_s4 + j];
      const float4 vu = up[r * up_s4 + j];
      v = float4{silu(vg.x) * vu.x, silu(vg.y) * vu.y, silu(vg.z) * vu.z, silu(vg.w) * vu.w};
    }
    const nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    std::memcpy(&out.x, &b0, sizeof(out.x));
    std::memcpy(&out.y, &b1, sizeof(out.y));
    dst[idx] = out;
  }
}

__global__ void ConcatDim0Vec4Kernel(const float4* __restrict__ a, const float4* __restrict__ b,
                                     float4* __restrict__ dst, std::int64_t a0_4, std::int64_t b0_4,
                                     std::int64_t rows) {
  const std::int64_t tot4 = a0_4 + b0_4;
  const std::int64_t total = rows * tot4;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const std::int64_t r = idx / tot4;
    const std::int64_t c4 = idx - r * tot4;
    dst[idx] = (c4 < a0_4) ? a[r * a0_4 + c4] : b[r * b0_4 + (c4 - a0_4)];
  }
}

__global__ void ConcatDim1Vec4Kernel(const float4* __restrict__ a, const float4* __restrict__ b,
                                     float4* __restrict__ dst, std::int64_t a_plane,
                                     std::int64_t b_plane, std::int64_t outer) {
  const std::int64_t tot_plane = a_plane + b_plane;
  const std::int64_t total = outer * tot_plane;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const std::int64_t o = idx / tot_plane;
    const std::int64_t rem = idx - o * tot_plane;
    dst[idx] = (rem < a_plane) ? a[o * a_plane + rem] : b[o * b_plane + (rem - a_plane)];
  }
}
}  // namespace

std::expected<void, KernelFailure> RunClampRmsNorm(LaunchContext& launch, ggml_tensor* clamp,
                                                   ggml_tensor* norm, ggml_tensor* mul) {
  if (auto checked = CheckClampRmsNorm(clamp, norm, mul); !checked) return checked;
  float lo = 0.0f;
  float hi = 0.0f;
  std::memcpy(&lo, clamp->op_params, sizeof(float));
  std::memcpy(&hi, clamp->op_params + 1, sizeof(float));
  const float eps = NormEps(norm);
  ggml_tensor* out = mul != nullptr ? mul : norm;
  const ggml_tensor* x = clamp->src[0];
  const ggml_tensor* w =
      mul != nullptr ? (mul->src[0] == norm ? mul->src[1] : mul->src[0]) : nullptr;
  const int width = static_cast<int>(norm->ne[0]);
  const auto rows = static_cast<unsigned>(ggml_nelements(norm) / width);
  const bool vec4 = (width & 3) == 0 && (reinterpret_cast<std::uintptr_t>(x->data) & 15U) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(out->data) & 15U) == 0 &&
                    (w == nullptr || (reinterpret_cast<std::uintptr_t>(w->data) & 15U) == 0);
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    if (vec4) {
      const int w4 = width >> 2;
      const auto* x4 = reinterpret_cast<const float4*>(x->data);
      const auto* w4p = w != nullptr ? reinterpret_cast<const float4*>(w->data) : nullptr;
      auto* y4 = reinterpret_cast<float4*>(out->data);
      if (width <= 128) {
        if (w != nullptr) {
          ClampRmsNormVec4Kernel<32, true>
              <<<rows, 32, 0, ctx.stream()>>>(x4, w4p, y4, w4, lo, hi, eps);
        } else {
          ClampRmsNormVec4Kernel<32, false>
              <<<rows, 32, 0, ctx.stream()>>>(x4, nullptr, y4, w4, lo, hi, eps);
        }
      } else {
        if (w != nullptr) {
          ClampRmsNormVec4Kernel<256, true>
              <<<rows, 256, 0, ctx.stream()>>>(x4, w4p, y4, w4, lo, hi, eps);
        } else {
          ClampRmsNormVec4Kernel<256, false>
              <<<rows, 256, 0, ctx.stream()>>>(x4, nullptr, y4, w4, lo, hi, eps);
        }
      }
    } else {
      ClampRmsNormScalarKernel<<<rows, 256, 0, ctx.stream()>>>(
          static_cast<const float*>(x->data),
          w != nullptr ? static_cast<const float*>(w->data) : nullptr,
          static_cast<float*>(out->data), width, lo, hi, eps);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunGluClampBf16(LaunchContext& launch, ggml_tensor* gate_clamp,
                                                   ggml_tensor* up_clamp, ggml_tensor* glu,
                                                   ggml_tensor* out_clamp, ggml_tensor* bf16) {
  if (auto checked = CheckGluClampBf16(gate_clamp, up_clamp, glu, out_clamp, bf16); !checked)
    return checked;
  auto unwrap = [](const ggml_tensor* t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_src != nullptr) t = t->view_src;
    return t;
  };
  const ggml_tensor* g_src = glu->src[0];
  const ggml_tensor* u_src = glu->src[1];
  float g_lo = 0.0f, g_hi = 0.0f, u_lo = 0.0f, u_hi = 0.0f;
  const bool pre_clamp = gate_clamp != nullptr;
  if (pre_clamp) {
    const ggml_tensor* gc = (unwrap(glu->src[0]) == gate_clamp) ? gate_clamp : up_clamp;
    const ggml_tensor* uc = (gc == gate_clamp) ? up_clamp : gate_clamp;
    g_src = gc->src[0];
    u_src = uc->src[0];
    std::memcpy(&g_lo, gc->op_params, sizeof(float));
    std::memcpy(&g_hi, gc->op_params + 1, sizeof(float));
    std::memcpy(&u_lo, uc->op_params, sizeof(float));
    std::memcpy(&u_hi, uc->op_params + 1, sizeof(float));
  }
  float o_lo = 0.0f, o_hi = 0.0f;
  std::memcpy(&o_lo, out_clamp->op_params, sizeof(float));
  std::memcpy(&o_hi, out_clamp->op_params + 1, sizeof(float));
  const bool gelu_tanh = ggml_get_glu_op(glu) == GGML_GLU_OP_GEGLU;
  const std::int64_t n4 = ggml_nelements(bf16) / 4;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
    const auto* gp = reinterpret_cast<const float4*>(g_src->data);
    const auto* up = reinterpret_cast<const float4*>(u_src->data);
    auto* dp = reinterpret_cast<uint2*>(bf16->data);
    if (gelu_tanh) {
      if (pre_clamp) {
        GluClampBf16Vec4Kernel<true, true><<<blocks, kThreads, 0, ctx.stream()>>>(
            gp, up, dp, g_lo, g_hi, u_lo, u_hi, o_lo, o_hi, n4);
      } else {
        GluClampBf16Vec4Kernel<true, false><<<blocks, kThreads, 0, ctx.stream()>>>(
            gp, up, dp, 0.0f, 0.0f, 0.0f, 0.0f, o_lo, o_hi, n4);
      }
    } else {
      if (pre_clamp) {
        GluClampBf16Vec4Kernel<false, true><<<blocks, kThreads, 0, ctx.stream()>>>(
            gp, up, dp, g_lo, g_hi, u_lo, u_hi, o_lo, o_hi, n4);
      } else {
        GluClampBf16Vec4Kernel<false, false><<<blocks, kThreads, 0, ctx.stream()>>>(
            gp, up, dp, 0.0f, 0.0f, 0.0f, 0.0f, o_lo, o_hi, n4);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunRopeNd(LaunchContext& launch,
                                             std::span<ggml_tensor* const> ropes, ggml_tensor* cont,
                                             ggml_tensor* lead) {
  std::array<const ggml_tensor*, 4> crope{};
  const std::size_t n_axes = ropes.size();
  if (n_axes < 2 || n_axes > 4) return CheckRopeNd({}, cont, lead);
  for (std::size_t a = 0; a < n_axes; ++a) crope[a] = ropes[a];
  if (auto checked =
          CheckRopeNd(std::span<const ggml_tensor* const>(crope.data(), n_axes), cont, lead);
      !checked)
    return checked;
  const ggml_tensor* x = ropes[0]->src[0];
  ggml_tensor* out = cont != nullptr ? cont : ropes.back();
  const int d = static_cast<int>(x->ne[0]);
  const int heads = static_cast<int>(x->ne[1]);
  const int n_tokens = static_cast<int>(x->ne[2]);
  const bool neox = ropes[0]->op_params[2] == GGML_ROPE_TYPE_NEOX;
  const bool out_f16 = cont != nullptr && cont->op == GGML_OP_CPY && cont->type == GGML_TYPE_F16;
  const bool transpose = cont != nullptr && cont->op == GGML_OP_CONT;
  float base = 10000.0f;
  std::memcpy(&base, ropes[0]->op_params + 5, sizeof(float));
  RopeNdArgs args{};
  args.n_axes = static_cast<int>(n_axes);
  int pair_acc = 0;
  for (std::size_t a = 0; a < n_axes; ++a) {
    args.pos[a] = static_cast<const std::int32_t*>(ropes[a]->src[1]->data);
    args.dims[a] = static_cast<int>(ropes[a]->op_params[1]);
    args.offsets[a] = static_cast<int>(ropes[a]->op_params[15]);
    pair_acc += args.dims[a] >> 1;
    args.pair_ends[a] = pair_acc;
    args.inv_dims[a] = -2.0f / static_cast<float>(args.dims[a]);
    std::memcpy(&args.scales[a], ropes[a]->op_params + 6, sizeof(float));
  }
  if (lead != nullptr) {
    const ggml_tensor* lsrc = lead->src[0];
    const auto* lp = static_cast<const float*>(lsrc->data);
    const std::int64_t in_stride_d = static_cast<std::int64_t>(lsrc->nb[0] / sizeof(float));
    const std::int64_t in_stride_h = static_cast<std::int64_t>(lsrc->nb[1] / sizeof(float));
    const dim3 grid(static_cast<unsigned>((n_tokens + 31) / 32),
                    static_cast<unsigned>((d + 31) / 32));
    return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
      void* dp = out->data;
      if (out_f16) {
        RopeNdTransposeInKernel<false, true><<<grid, 256, 0, ctx.stream()>>>(
            lp, in_stride_d, in_stride_h, args, dp, d, heads, n_tokens, base);
      } else if (transpose) {
        RopeNdTransposeInKernel<true, false><<<grid, 256, 0, ctx.stream()>>>(
            lp, in_stride_d, in_stride_h, args, dp, d, heads, n_tokens, base);
      } else {
        RopeNdTransposeInKernel<false, false><<<grid, 256, 0, ctx.stream()>>>(
            lp, in_stride_d, in_stride_h, args, dp, d, heads, n_tokens, base);
      }
      CUDA_CHECK(cudaGetLastError());
    });
  }
  const std::int64_t half = d >> 1;
  const std::int64_t grid_items = half <= 256 ? (half * n_tokens) : (half * heads * n_tokens);
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((grid_items + 255) / 256, 65535));
    const auto* xp = static_cast<const float*>(x->data);
    void* dp = out->data;
    if (neox) {
      if (out_f16) {
        RopeNdKernel<true, false, true>
            <<<blocks, 256, 0, ctx.stream()>>>(xp, args, dp, d, heads, n_tokens, base);
      } else if (transpose) {
        RopeNdKernel<true, true, false>
            <<<blocks, 256, 0, ctx.stream()>>>(xp, args, dp, d, heads, n_tokens, base);
      } else {
        RopeNdKernel<true, false, false>
            <<<blocks, 256, 0, ctx.stream()>>>(xp, args, dp, d, heads, n_tokens, base);
      }
    } else {
      if (out_f16) {
        RopeNdKernel<false, false, true>
            <<<blocks, 256, 0, ctx.stream()>>>(xp, args, dp, d, heads, n_tokens, base);
      } else if (transpose) {
        RopeNdKernel<false, true, false>
            <<<blocks, 256, 0, ctx.stream()>>>(xp, args, dp, d, heads, n_tokens, base);
      } else {
        RopeNdKernel<false, false, false>
            <<<blocks, 256, 0, ctx.stream()>>>(xp, args, dp, d, heads, n_tokens, base);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunRope2d(LaunchContext& launch, ggml_tensor* r1,
                                             ggml_tensor* r2, ggml_tensor* cont) {
  std::array<ggml_tensor*, 2> ropes{r1, r2};
  return RunRopeNd(launch, ropes, cont, nullptr);
}

std::expected<void, KernelFailure> RunAddBf16(LaunchContext& launch, ggml_tensor* add,
                                              ggml_tensor* bf16) {
  if (auto checked = CheckAddBf16(add, bf16); !checked) return checked;
  return launch.Run(base::Bytes(0), [add, bf16](ggml_backend_cuda_context& ctx) {
    const std::int64_t n4 = ggml_nelements(bf16) / 4;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
    AddBf16Vec4Kernel<<<blocks, kThreads, 0, ctx.stream()>>>(
        reinterpret_cast<const float4*>(add->src[0]->data),
        reinterpret_cast<const float4*>(add->src[1]->data), reinterpret_cast<uint2*>(bf16->data),
        n4);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunMulAdd(LaunchContext& launch, ggml_tensor* mul,
                                             ggml_tensor* add) {
  if (auto checked = CheckMulAdd(mul, add); !checked) return checked;
  const ggml_tensor* a = mul->src[0];
  const ggml_tensor* b = mul->src[1];
  const ggml_tensor* c = add->src[0] == mul ? add->src[1] : add->src[0];
  return launch.Run(base::Bytes(0), [a, b, c, add](ggml_backend_cuda_context& ctx) {
    const std::int64_t n4 = ggml_nelements(add) / 4;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((n4 + kThreads - 1) / kThreads, 65535));
    MulAddVec4Kernel<<<blocks, kThreads, 0, ctx.stream()>>>(
        reinterpret_cast<const float4*>(a->data), reinterpret_cast<const float4*>(b->data),
        reinterpret_cast<const float4*>(c->data), reinterpret_cast<float4*>(add->data), n4);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunConcatSwiGluBf16(LaunchContext& launch, ggml_tensor* glu,
                                                       ggml_tensor* cat, ggml_tensor* bf16) {
  if (auto checked = CheckConcatSwiGluBf16(glu, cat, bf16); !checked) return checked;
  const ggml_tensor* a = cat->src[0];
  const ggml_tensor* g = glu->src[0];
  const ggml_tensor* u = glu->src[1];
  const std::int64_t c0_4 = a->ne[0] >> 2;
  const std::int64_t c1_4 = g->ne[0] >> 2;
  const std::int64_t gate_s4 = static_cast<std::int64_t>(g->nb[1] >> 4);
  const std::int64_t up_s4 = static_cast<std::int64_t>(u->nb[1] >> 4);
  const std::int64_t rows = a->ne[1];
  const std::int64_t total = rows * (c0_4 + c1_4);
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + kThreads - 1) / kThreads, 65535));
    ConcatDim0SwiGluBf16Vec4Kernel<<<blocks, kThreads, 0, ctx.stream()>>>(
        reinterpret_cast<const float4*>(a->data), reinterpret_cast<const float4*>(g->data),
        reinterpret_cast<const float4*>(u->data), reinterpret_cast<uint2*>(bf16->data), c0_4, c1_4,
        gate_s4, up_s4, rows);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunConcatVec4(LaunchContext& launch, ggml_tensor* cat) {
  if (auto checked = CheckConcatVec4(cat); !checked) return checked;
  const ggml_tensor* a = cat->src[0];
  const ggml_tensor* b = cat->src[1];
  const int dim = cat->op_params[0];
  const std::int64_t total = ggml_nelements(cat) >> 2;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + kThreads - 1) / kThreads, 65535));
    if (dim == 0) {
      const std::int64_t rows = cat->ne[1] * cat->ne[2] * cat->ne[3];
      ConcatDim0Vec4Kernel<<<blocks, kThreads, 0, ctx.stream()>>>(
          reinterpret_cast<const float4*>(a->data), reinterpret_cast<const float4*>(b->data),
          reinterpret_cast<float4*>(cat->data), a->ne[0] >> 2, b->ne[0] >> 2, rows);
    } else {
      const std::int64_t outer = dim == 1 ? (cat->ne[2] * cat->ne[3]) : cat->ne[3];
      const std::int64_t a_plane4 =
          (dim == 1 ? (a->ne[0] * a->ne[1]) : (a->ne[0] * a->ne[1] * a->ne[2])) >> 2;
      const std::int64_t b_plane4 =
          (dim == 1 ? (b->ne[0] * b->ne[1]) : (b->ne[0] * b->ne[1] * b->ne[2])) >> 2;
      ConcatDim1Vec4Kernel<<<blocks, kThreads, 0, ctx.stream()>>>(
          reinterpret_cast<const float4*>(a->data), reinterpret_cast<const float4*>(b->data),
          reinterpret_cast<float4*>(cat->data), a_plane4, b_plane4, outer);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {

struct QkvBiasRopeArgs {
  const void* q_in;
  const void* q_bias;
  float* q_out;
  const void* k_in;
  const void* k_bias;
  float* k_out;
  const void* v_in;
  const void* v_bias;
  void* v_out;
  const std::int32_t* pos;
  const float* freqs;
  int head_dim;
  int n_dims;
  int n_offs;
  int hq;
  int hk;
  int v_dim;
  int q_blocks;
  int qk_blocks;
  int v_blocks_per_row;
  float theta_scale;
  float freq_scale;
  bool q_f16;
  bool k_f16;
  bool v_f16;
};

__device__ __forceinline__ float LoadBiasRopeVal(const void* in, const void* bias, bool is_f16,
                                                 std::int64_t idx, int b_idx) {
  if (is_f16) {
    __half x = static_cast<const __half*>(in)[idx];
    if (bias != nullptr) x = __hadd(x, static_cast<const __half*>(bias)[b_idx]);
    return __half2float(x);
  }
  float x = static_cast<const float*>(in)[idx];
  if (bias != nullptr) x += static_cast<const float*>(bias)[b_idx];
  return x;
}

template <bool kNeox>
__global__ void __launch_bounds__(256)
    QkvBiasRopeKernel(const __grid_constant__ QkvBiasRopeArgs args) {
  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (bid < args.qk_blocks) {
    const bool is_k = bid >= args.q_blocks;
    const int local_bid = is_k ? (bid - args.q_blocks) : bid;
    const int heads = is_k ? args.hk : args.hq;
    const int h = local_bid % heads;
    const int t = local_bid / heads;
    const void* in = is_k ? args.k_in : args.q_in;
    const void* bias = is_k ? args.k_bias : args.q_bias;
    float* out = is_k ? args.k_out : args.q_out;
    const bool is_f16 = is_k ? args.k_f16 : args.q_f16;
    const std::int64_t head_base = (static_cast<std::int64_t>(t) * heads + h) * args.head_dim;
    const int bias_base = h * args.head_dim;
    const int pairs = args.n_dims >> 1;
    const float pos_f = static_cast<float>(args.pos[t]);
    for (int pr = tid; pr < pairs; pr += static_cast<int>(blockDim.x)) {
      const int i0 = kNeox ? (args.n_offs + pr) : (args.n_offs + (2 * pr));
      const int i1 = kNeox ? (i0 + pairs) : (i0 + 1);
      const float x0 = LoadBiasRopeVal(in, bias, is_f16, head_base + i0, bias_base + i0);
      const float x1 = LoadBiasRopeVal(in, bias, is_f16, head_base + i1, bias_base + i1);
      const float ff = args.freqs != nullptr ? args.freqs[pr] : 1.0f;
      const float theta_base = pos_f * powf(args.theta_scale, static_cast<float>(pr));
      const float theta = (theta_base / ff) * args.freq_scale;
      const float sin_t = sinf(theta);
      const float cos_t = cosf(theta);
      out[head_base + i0] = (x0 * cos_t) - (x1 * sin_t);
      out[head_base + i1] = (x0 * sin_t) + (x1 * cos_t);
    }
    if (args.n_dims < args.head_dim) {
      for (int c = tid; c < args.head_dim; c += static_cast<int>(blockDim.x)) {
        if (c < args.n_offs || c >= args.n_offs + args.n_dims) {
          out[head_base + c] = LoadBiasRopeVal(in, bias, is_f16, head_base + c, bias_base + c);
        }
      }
    }
    return;
  }
  const int v_bid = bid - args.qk_blocks;
  const int t = v_bid / args.v_blocks_per_row;
  const int chunk = v_bid % args.v_blocks_per_row;
  const int base_c = chunk * (static_cast<int>(blockDim.x) * 2);
  const std::int64_t row_base = static_cast<std::int64_t>(t) * args.v_dim;
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int c = base_c + (step * static_cast<int>(blockDim.x)) + tid;
    if (c < args.v_dim) {
      if (args.v_f16) {
        const __half x = static_cast<const __half*>(args.v_in)[row_base + c];
        const __half b = static_cast<const __half*>(args.v_bias)[c];
        static_cast<__half*>(args.v_out)[row_base + c] = __hadd(x, b);
      } else {
        const float x = static_cast<const float*>(args.v_in)[row_base + c];
        const float b = static_cast<const float*>(args.v_bias)[c];
        static_cast<float*>(args.v_out)[row_base + c] = x + b;
      }
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> RunQkvBiasRope(LaunchContext& launch,
                                                  std::span<ggml_tensor* const> nodes) {
  std::array<const ggml_tensor*, 7> cnodes{};
  if (nodes.size() > cnodes.size()) return CheckQkvBiasRope({});
  for (std::size_t i = 0; i < nodes.size(); ++i) cnodes[i] = nodes[i];
  const std::span<const ggml_tensor* const> cspan(cnodes.data(), nodes.size());
  if (auto checked = CheckQkvBiasRope(cspan); !checked) return checked;
  const auto parsed = ParseQkvBiasRope(cspan);
  if (!parsed) return CheckQkvBiasRope(cspan);
  const ggml_tensor* qr = parsed->q_rope;
  const ggml_tensor* kr = parsed->k_rope;
  const ggml_tensor* va = parsed->v_add;
  const int rows = static_cast<int>(qr->ne[2]);
  const int n_dims = static_cast<int>(qr->op_params[1]);
  const int pairs = n_dims >> 1;
  const int threads = std::clamp(((pairs + 31) / 32) * 32, 32, 256);
  const int q_blocks = static_cast<int>(qr->ne[1]) * rows;
  const int k_blocks = kr != nullptr ? static_cast<int>(kr->ne[1]) * rows : 0;
  const int v_dim = va != nullptr ? static_cast<int>(parsed->v_in->ne[0]) : 0;
  const int v_blocks_per_row = va != nullptr ? ((v_dim + (threads * 2) - 1) / (threads * 2)) : 0;
  const unsigned total_blocks =
      static_cast<unsigned>(q_blocks + k_blocks + (v_blocks_per_row * rows));
  float freq_base = 10000.0f;
  float freq_scale = 1.0f;
  std::memcpy(&freq_base, qr->op_params + 5, sizeof(float));
  std::memcpy(&freq_scale, qr->op_params + 6, sizeof(float));
  const bool neox = qr->op_params[2] == GGML_ROPE_TYPE_NEOX;
  QkvBiasRopeArgs args{};
  args.q_in = parsed->q_in->data;
  args.q_bias = parsed->q_bias != nullptr ? parsed->q_bias->data : nullptr;
  args.q_out = static_cast<float*>(qr->data);
  args.k_in = kr != nullptr ? parsed->k_in->data : nullptr;
  args.k_bias = parsed->k_bias != nullptr ? parsed->k_bias->data : nullptr;
  args.k_out = kr != nullptr ? static_cast<float*>(kr->data) : nullptr;
  args.v_in = va != nullptr ? parsed->v_in->data : nullptr;
  args.v_bias = parsed->v_bias != nullptr ? parsed->v_bias->data : nullptr;
  args.v_out = va != nullptr ? va->data : nullptr;
  args.pos = static_cast<const std::int32_t*>(qr->src[1]->data);
  args.freqs = qr->src[2] != nullptr ? static_cast<const float*>(qr->src[2]->data) : nullptr;
  args.head_dim = static_cast<int>(qr->ne[0]);
  args.n_dims = n_dims;
  args.n_offs = static_cast<int>(qr->op_params[15]);
  args.hq = static_cast<int>(qr->ne[1]);
  args.hk = kr != nullptr ? static_cast<int>(kr->ne[1]) : 0;
  args.v_dim = v_dim;
  args.q_blocks = q_blocks;
  args.qk_blocks = q_blocks + k_blocks;
  args.v_blocks_per_row = v_blocks_per_row;
  args.theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
  args.freq_scale = freq_scale;
  args.q_f16 = parsed->q_conv != nullptr;
  args.k_f16 = parsed->k_conv != nullptr;
  args.v_f16 = va != nullptr && va->type == GGML_TYPE_F16;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    if (neox) {
      QkvBiasRopeKernel<true>
          <<<total_blocks, static_cast<unsigned>(threads), 0, ctx.stream()>>>(args);
    } else {
      QkvBiasRopeKernel<false>
          <<<total_blocks, static_cast<unsigned>(threads), 0, ctx.stream()>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {

template <int kRatio>
__global__ void __launch_bounds__(256)
    IndexerSparseMaskKernel(const std::int32_t* __restrict__ best, std::int64_t best_stride_el,
                            int top_groups, const __half* __restrict__ gmask,
                            std::int64_t gmask_stride_el, int gmask_ne0,
                            const __half* __restrict__ cm_rows, std::int64_t cm_stride_el,
                            int cm_ne0, const std::int32_t* __restrict__ tail_ids,
                            std::int64_t tail_stride_el, int tail_count, __half* __restrict__ out,
                            int read, int read_groups, int ratio_rt) {
  const int tid = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.x);
  const int ratio = (kRatio > 0) ? kRatio : ratio_rt;
  const int mask_words = (read_groups + 31) >> 5;

  extern __shared__ std::uint32_t smem_mask[];
  for (int w = tid; w < mask_words; w += 256) {
    smem_mask[w] = 0u;
  }
  int* const smem_tail = reinterpret_cast<int*>(smem_mask + mask_words);

  ggml_cuda_pdl_sync();
  __syncthreads();

  const std::int32_t* const best_row = best + (static_cast<std::int64_t>(row) * best_stride_el);
  for (int i = tid; i < top_groups; i += 256) {
    const int g = best_row[i];
    if (static_cast<unsigned>(g) < static_cast<unsigned>(read_groups)) {
      atomicOr(&smem_mask[g >> 5], 1u << (g & 31));
    }
  }

  if (tail_count > 0 && tid == 0) {
    const std::int32_t* const tail_row =
        tail_ids + (static_cast<std::int64_t>(row) * tail_stride_el);
    int min_t = read;
    int max_t = -1;
    for (int j = 0; j < tail_count; ++j) {
      const int raw = tail_row[j];
      const int pos = (raw >= 1 && raw <= read) ? (raw - 1) : -1;
      smem_tail[j] = pos;
      if (pos >= 0) {
        if (pos < min_t) min_t = pos;
        if (pos > max_t) max_t = pos;
      }
    }
    smem_tail[tail_count] = min_t;
    smem_tail[tail_count + 1] = max_t;
  }
  __syncthreads();

  const int min_tail = tail_count > 0 ? smem_tail[tail_count] : read;
  const int max_tail = tail_count > 0 ? smem_tail[tail_count + 1] : -1;
  const __half* const gmask_row = gmask + (static_cast<std::int64_t>(row) * gmask_stride_el);
  const __half* const cm_row = cm_rows + (static_cast<std::int64_t>(row) * cm_stride_el);
  __half* const out_row = out + (static_cast<std::int64_t>(row) * read);
  const int exp_cols = read_groups * ratio;

  const auto is_tail_pos = [&](int t) -> bool {
    if (tail_count == 0 || t < min_tail || t > max_tail) return false;
    for (int j = 0; j < tail_count; ++j) {
      if (smem_tail[j] == t) return true;
    }
    return false;
  };

  const auto group_val = [&](int g) -> float {
    if (g >= read_groups) return -INFINITY;
    const bool sel = ((smem_mask[g >> 5] >> (g & 31)) & 1u) != 0u;
    const float base = sel ? 0.0f : -INFINITY;
    const float gm = __half2float(gmask_row[gmask_ne0 == 1 ? 0 : g]);
    return __half2float(__float2half(base + gm));
  };

  const bool vec8_ok = (cm_ne0 == read) &&
                       ((reinterpret_cast<std::uintptr_t>(out_row) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(cm_row) & 15u) == 0u);
  const int vec8_end = vec8_ok ? (read & ~7) : 0;

  if (vec8_end > 0) {
    for (int t0 = tid * 8; t0 < vec8_end; t0 += 256 * 8) {
      const uint4 cm_pack = *reinterpret_cast<const uint4*>(cm_row + t0);
      __half cm_h[8];
      *reinterpret_cast<uint4*>(cm_h) = cm_pack;
      __half out_h[8];
      const bool check_tail = (tail_count > 0) && (t0 <= max_tail) && (t0 + 7 >= min_tail);

      if constexpr (kRatio == 4) {
        const int g0 = t0 >> 2;
        const float tv0 = group_val(g0);
        const float tv1 = group_val(g0 + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float tok = (check_tail && is_tail_pos(t0 + j)) ? 0.0f : tv0;
          out_h[j] = __float2half(tok + __half2float(cm_h[j]));
        }
#pragma unroll
        for (int j = 4; j < 8; ++j) {
          const float tok = (check_tail && is_tail_pos(t0 + j)) ? 0.0f : tv1;
          out_h[j] = __float2half(tok + __half2float(cm_h[j]));
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int t = t0 + j;
          float tok = -INFINITY;
          if (check_tail && is_tail_pos(t)) {
            tok = 0.0f;
          } else if (t < exp_cols) {
            tok = group_val(t / ratio);
          }
          out_h[j] = __float2half(tok + __half2float(cm_h[j]));
        }
      }
      *reinterpret_cast<uint4*>(out_row + t0) = *reinterpret_cast<const uint4*>(out_h);
    }
  }

  for (int t = vec8_end + tid; t < read; t += 256) {
    float tok = -INFINITY;
    if (is_tail_pos(t)) {
      tok = 0.0f;
    } else if (t < exp_cols) {
      tok = group_val(t / ratio);
    }
    const float cm = __half2float(cm_row[cm_ne0 == 1 ? 0 : t]);
    out_row[t] = __float2half(tok + cm);
  }
  ggml_cuda_pdl_lc();
}

}  // namespace

std::expected<void, KernelFailure> RunIndexerSparseMask(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckIndexerSparseMask(node); !checked) {
    return checked;
  }
  const int ratio = static_cast<int>(LlmpOpInt(node, 0));
  const int read = static_cast<int>(LlmpOpInt(node, 1));
  const int read_groups = static_cast<int>(LlmpOpInt(node, 2));
  const int select_tail = static_cast<int>(LlmpOpInt(node, 3));
  const ggml_tensor* best = node->src[0];
  const ggml_tensor* gmask = node->src[1];
  const ggml_tensor* cm_rows = node->src[2];
  const ggml_tensor* tail_ids = select_tail != 0 ? node->src[3] : nullptr;

  const int top_groups = static_cast<int>(best->ne[0]);
  const int rows = static_cast<int>(best->ne[1]);
  const std::int64_t best_stride_el = static_cast<std::int64_t>(best->nb[1] / sizeof(std::int32_t));
  const std::int64_t gmask_stride_el = static_cast<std::int64_t>(gmask->nb[1] / sizeof(__half));
  const std::int64_t cm_stride_el = static_cast<std::int64_t>(cm_rows->nb[1] / sizeof(__half));
  const std::int64_t tail_stride_el =
      tail_ids != nullptr ? static_cast<std::int64_t>(tail_ids->nb[1] / sizeof(std::int32_t)) : 0;
  const int gmask_ne0 = static_cast<int>(gmask->ne[0]);
  const int cm_ne0 = static_cast<int>(cm_rows->ne[0]);
  const int tail_count = tail_ids != nullptr ? static_cast<int>(tail_ids->ne[0]) : 0;
  const std::size_t mask_words = static_cast<std::size_t>((read_groups + 31) >> 5);
  const std::size_t tail_words = tail_count > 0 ? static_cast<std::size_t>(tail_count + 2) : 0U;
  const std::size_t smem_bytes = (mask_words + tail_words) * sizeof(std::uint32_t);

  const auto* best_ptr = static_cast<const std::int32_t*>(best->data);
  const auto* gmask_ptr = static_cast<const __half*>(gmask->data);
  const auto* cm_ptr = static_cast<const __half*>(cm_rows->data);
  const auto* tail_ptr =
      tail_ids != nullptr ? static_cast<const std::int32_t*>(tail_ids->data) : nullptr;
  auto* out_ptr = static_cast<__half*>(node->data);

  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const dim3 grid(static_cast<unsigned>(rows), 1U, 1U);
    const dim3 block(256U, 1U, 1U);
    const auto lp = ggml_cuda_kernel_launch_params(grid, block, smem_bytes, ctx.stream());
    if (ratio == 4) {
      ggml_cuda_kernel_launch(IndexerSparseMaskKernel<4>, lp, best_ptr, best_stride_el, top_groups,
                              gmask_ptr, gmask_stride_el, gmask_ne0, cm_ptr, cm_stride_el, cm_ne0,
                              tail_ptr, tail_stride_el, tail_count, out_ptr, read, read_groups,
                              ratio);
    } else {
      ggml_cuda_kernel_launch(IndexerSparseMaskKernel<0>, lp, best_ptr, best_stride_el, top_groups,
                              gmask_ptr, gmask_stride_el, gmask_ne0, cm_ptr, cm_stride_el, cm_ne0,
                              tail_ptr, tail_stride_el, tail_count, out_ptr, read, read_groups,
                              ratio);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
