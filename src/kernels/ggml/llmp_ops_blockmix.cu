// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// BlockMix, DualRmsNormConcat, WriteSlots, TanhGateMix, and DualGateProjTanhMix
// kernels and launchers (split from llmp_ops.cu).

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <mutex>
#include <string>

#include "base/bytes.h"
#include "common.cuh"
#include "dequantize.cuh"
#include "execution/registry.h"
#include "kernels/device/device_features.cuh"
#include "kernels/device/float_formats.cuh"
#include "kernels/device/sample_rows.cuh"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/mxfp8_quant.cuh"

#include "kernels/ggml/llmp_ops_common.cuh"

namespace llmp::kernels::ggml {
namespace {

__device__ __forceinline__ float BlockMixDot4(float acc, float4 a, float4 b) {
  acc = fmaf(a.x, b.x, acc);
  acc = fmaf(a.y, b.y, acc);
  acc = fmaf(a.z, b.z, acc);
  acc = fmaf(a.w, b.w, acc);
  return acc;
}

__device__ __forceinline__ void BlockMixFma4(float4& acc, float wf, float4 x) {
  acc.x = fmaf(wf, x.x, acc.x);
  acc.y = fmaf(wf, x.y, acc.y);
  acc.z = fmaf(wf, x.z, acc.z);
  acc.w = fmaf(wf, x.w, acc.w);
}

struct BlockMixStaticSmem {
  float warp_ss[8][16];
  float warp_dot[8][4][16];
  float w_eff[4][16];
};

struct BlockMixClusterSmem {
  float warp_ss[2][16];
  float warp_dot[2][4][16];
  float w_eff[4][16];
  float out_warp_ss[2][4];
  float out_inv_rms[4];
};

constexpr int kBlockMixCluster = 4;
constexpr int kBlockMixClusterThreads = 64;  // 2 warps/CTA * 4 CTAs = 8 warps/row

// 4-CTA cluster variant of BlockMixKernel for small decode batches (rows <= 4):
// each CTA owns 2 of the 8 warps (64 of the 256 logical threads), caches its
// 1/4 slice of entries in dynamic shared memory (single global read), exchanges
// warp sums via DSMEM in exact warp order 0..7 (bit-identical to BlockMixKernel),
// and writes its 1/4 slice of outputs directly from shared memory.
__global__ void __launch_bounds__(kBlockMixClusterThreads)
    BlockMixClusterKernel(const float* entries, const float* queries, const float* partial,
                          float* __restrict__ out, int w, int n_entries, int total_n, int q,
                          std::int64_t e_s1, std::int64_t e_s2, float eps, bool preload_queries) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  ggml_cuda_pdl_lc();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixClusterSmem st;

  const auto cluster = cooperative_groups::this_cluster();
  const unsigned rank = cluster.block_rank();
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;  // 0 or 1 within this CTA
  const int gtid = static_cast<int>(rank) * kBlockMixClusterThreads + tid;
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x / kBlockMixCluster);
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const int w4 = w >> 2;
  const int iters = (w4 + 255) >> 8;
  const std::int64_t e_s1_4 = e_s1 >> 2;
  const auto* row_e4 = reinterpret_cast<const float4*>(entries + r * e_s2);
  const auto* row_p4 =
      partial != nullptr ? reinterpret_cast<const float4*>(partial + r * w) : nullptr;
  const auto* q4 = reinterpret_cast<const float4*>(queries);

  // Cache query slices in scalar registers once across all total_n entries when
  // iters <= 3 (w <= 3072), eliminating redundant global/L1 loads without
  // dynamic array indexing (0 B stack frame). When queries are static weights,
  // preload them before ggml_cuda_pdl_sync() to overlap with the prior kernel.
  float4 qv0_0{};
  float4 qv0_1{};
  float4 qv0_2{};
  float4 qv1_0{};
  float4 qv1_1{};
  float4 qv1_2{};
  float4 qv2_0{};
  float4 qv2_1{};
  float4 qv2_2{};
  float4 qv3_0{};
  float4 qv3_1{};
  float4 qv3_2{};
  const bool cache_q = iters <= 3;
  const auto load_queries = [&]() {
    if (gtid < w4) {
      qv0_0 = q4[gtid];
      if (q > 1) qv1_0 = q4[static_cast<std::int64_t>(1) * w4 + gtid];
      if (q > 2) qv2_0 = q4[static_cast<std::int64_t>(2) * w4 + gtid];
      if (q > 3) qv3_0 = q4[static_cast<std::int64_t>(3) * w4 + gtid];
    }
    if (iters >= 2 && (gtid + 256) < w4) {
      const int c1 = gtid + 256;
      qv0_1 = q4[c1];
      if (q > 1) qv1_1 = q4[static_cast<std::int64_t>(1) * w4 + c1];
      if (q > 2) qv2_1 = q4[static_cast<std::int64_t>(2) * w4 + c1];
      if (q > 3) qv3_1 = q4[static_cast<std::int64_t>(3) * w4 + c1];
    }
    if (iters == 3 && (gtid + 512) < w4) {
      const int c2 = gtid + 512;
      qv0_2 = q4[c2];
      if (q > 1) qv1_2 = q4[static_cast<std::int64_t>(1) * w4 + c2];
      if (q > 2) qv2_2 = q4[static_cast<std::int64_t>(2) * w4 + c2];
      if (q > 3) qv3_2 = q4[static_cast<std::int64_t>(3) * w4 + c2];
    }
  };
  // Overlap static query L2 prefetch with the preceding kernel before PDL sync
  // without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (cache_q && preload_queries && (gtid & 7) == 0) {
    if (gtid < w4) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + gtid));
      if (q > 1)
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + gtid));
      if (q > 2)
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + gtid));
      if (q > 3)
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + gtid));
    }
    if (iters >= 2 && (gtid + 256) < w4) {
      const int c1 = gtid + 256;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + c1));
      if (q > 1)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + c1));
      if (q > 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + c1));
      if (q > 3)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + c1));
    }
    if (iters == 3 && (gtid + 512) < w4) {
      const int c2 = gtid + 512;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + c2));
      if (q > 1)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + c2));
      if (q > 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + c2));
      if (q > 3)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + c2));
    }
  }
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");
  if (cache_q) {
    load_queries();
  }

  for (int i = 0; i < total_n; ++i) {
    const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
    float4* sh_i = sh_e4 + static_cast<std::int64_t>(i * iters) * kBlockMixClusterThreads;
    float ss = 0.0f;
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    float dot2 = 0.0f;
    float dot3 = 0.0f;
    for (int iter = 0; iter < iters; ++iter) {
      const int c = gtid + (iter << 8);
      if (c < w4) {
        const float4 x = ei[c];
        sh_i[iter * kBlockMixClusterThreads + tid] = x;
        ss = BlockMixDot4(ss, x, x);
        {
          const float4 qv = cache_q ? (iter == 0 ? qv0_0 : (iter == 1 ? qv0_1 : qv0_2)) : q4[c];
          dot0 = BlockMixDot4(dot0, x, qv);
        }
        if (q > 1) {
          const float4 qv = cache_q ? (iter == 0 ? qv1_0 : (iter == 1 ? qv1_1 : qv1_2))
                                    : q4[static_cast<std::int64_t>(1) * w4 + c];
          dot1 = BlockMixDot4(dot1, x, qv);
        }
        if (q > 2) {
          const float4 qv = cache_q ? (iter == 0 ? qv2_0 : (iter == 1 ? qv2_1 : qv2_2))
                                    : q4[static_cast<std::int64_t>(2) * w4 + c];
          dot2 = BlockMixDot4(dot2, x, qv);
        }
        if (q > 3) {
          const float4 qv = cache_q ? (iter == 0 ? qv3_0 : (iter == 1 ? qv3_1 : qv3_2))
                                    : q4[static_cast<std::int64_t>(3) * w4 + c];
          dot3 = BlockMixDot4(dot3, x, qv);
        }
      }
    }
    ss = WarpSum32(ss);
    if (lane == 0) st.warp_ss[warp][i] = ss;
    {
      const float d = WarpSum32(dot0);
      if (lane == 0) st.warp_dot[warp][0][i] = d;
    }
    if (q > 1) {
      const float d = WarpSum32(dot1);
      if (lane == 0) st.warp_dot[warp][1][i] = d;
    }
    if (q > 2) {
      const float d = WarpSum32(dot2);
      if (lane == 0) st.warp_dot[warp][2][i] = d;
    }
    if (q > 3) {
      const float d = WarpSum32(dot3);
      if (lane == 0) st.warp_dot[warp][3][i] = d;
    }
  }
  __syncthreads();
  cluster.sync();

  if (warp == 0) {
    float inv_rms_lane = 0.0f;
    if (lane < total_n) {
      float total_ss = 0.0f;
#pragma unroll
      for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
        const auto* peer = cluster.map_shared_rank(&st, rk);
        total_ss += peer->warp_ss[0][lane];
        total_ss += peer->warp_ss[1][lane];
      }
      inv_rms_lane = rsqrtf(total_ss * inv_w + eps);
    }
    for (int k = 0; k < q; ++k) {
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
          const auto* peer = cluster.map_shared_rank(&st, rk);
          total_dot += peer->warp_dot[0][k][lane];
          total_dot += peer->warp_dot[1][k][lane];
        }
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float m = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 16));
      const float ex = lane < total_n ? expf(sc - m) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        st.w_eff[k][lane] = (ex / sum) * inv_rms_lane;
      }
    }
  }
  __syncthreads();
  cluster.barrier_arrive();

  auto* row_o4 = reinterpret_cast<float4*>(out + (r * q) * w);
  for (int iter = 0; iter < iters; ++iter) {
    const int c = gtid + (iter << 8);
    if (c < w4) {
      float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = 0; i < total_n; ++i) {
        const float4 x =
            sh_e4[(static_cast<std::int64_t>(i * iters) + iter) * kBlockMixClusterThreads + tid];
        BlockMixFma4(acc0, st.w_eff[0][i], x);
        if (q > 1) BlockMixFma4(acc1, st.w_eff[1][i], x);
        if (q > 2) BlockMixFma4(acc2, st.w_eff[2][i], x);
        if (q > 3) BlockMixFma4(acc3, st.w_eff[3][i], x);
      }
      row_o4[c] = acc0;
      if (q > 1) row_o4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
      if (q > 2) row_o4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
      if (q > 3) row_o4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
    }
  }
  cluster.barrier_wait();
#else
  (void)entries;
  (void)queries;
  (void)partial;
  (void)out;
  (void)w;
  (void)n_entries;
  (void)total_n;
  (void)q;
  (void)e_s1;
  (void)e_s2;
  (void)eps;
  (void)preload_queries;
  __trap();
#endif
}

// One 256-thread block per token row: computes unweighted RMS norms of all N
// entries and their query dot products in one pass (float4 when W % 4 == 0),
// a single block-wide reduction + softmax over N in shared memory, and the
// weighted sum over entries in one output pass. When `use_smem` is true, pass 1
// caches the row's entries in dynamic shared memory so pass 2 reads them from
// shared memory rather than a second global-memory pass.
template <bool kMultiQ>
__global__ void __launch_bounds__(256, 2)
    BlockMixKernel(const float* entries, const float* queries, const float* partial,
                   float* __restrict__ out, int w, int n_entries, int total_n, int q,
                   std::int64_t e_s1, std::int64_t e_s2, float eps, bool use_smem) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixStaticSmem st;
  auto& warp_ss = st.warp_ss;
  auto& warp_dot = st.warp_dot;
  auto& w_eff = st.w_eff;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const float* row_entries = entries + r * e_s2;
  const float* row_partial = partial != nullptr ? partial + r * w : nullptr;
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(entries) | reinterpret_cast<std::uintptr_t>(queries) |
      reinterpret_cast<std::uintptr_t>(out) |
      (partial != nullptr ? reinterpret_cast<std::uintptr_t>(partial) : 0U);
  const bool vec4 =
      ((w & 3) == 0) && ((e_s1 & 3) == 0) && ((e_s2 & 3) == 0) && ((align_mask & 15U) == 0);
  const bool smem = use_smem && vec4;

  if (vec4) {
    const int w4 = w >> 2;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    const auto* q4 = reinterpret_cast<const float4*>(queries);
    constexpr int kRegVpt = 3;
    float4 q_reg[kRegVpt];
    const bool cache_q = (!kMultiQ) && (w4 <= kRegVpt * 256);
    if constexpr (!kMultiQ) {
      if (cache_q) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int c = tid + (it * 256);
          if (c < w4) q_reg[it] = q4[c];
        }
      }
    }
    for (int i = 0; i < total_n; ++i) {
      const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
      float4* sh_i = smem ? sh_e4 + static_cast<std::int64_t>(i) * w4 : nullptr;
      float ss = 0.0f;
      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
      float dot3 = 0.0f;
      if constexpr (!kMultiQ) {
        if (cache_q) {
#pragma unroll
          for (int it = 0; it < 3; ++it) {
            const int c = tid + (it * 256);
            if (c < w4) {
              const float4 x = ei[c];
              if (smem) sh_i[c] = x;
              ss = BlockMixDot4(ss, x, x);
              dot0 = BlockMixDot4(dot0, x, q_reg[it]);
            }
          }
        } else {
          for (int c = tid; c < w4; c += 256) {
            const float4 x = ei[c];
            if (smem) sh_i[c] = x;
            ss = BlockMixDot4(ss, x, x);
            dot0 = BlockMixDot4(dot0, x, q4[c]);
          }
        }
      } else {
        for (int c = tid; c < w4; c += 256) {
          const float4 x = ei[c];
          if (smem) sh_i[c] = x;
          ss = BlockMixDot4(ss, x, x);
          {
            const float4 qv = q4[c];
            dot0 = BlockMixDot4(dot0, x, qv);
          }
          if (q > 1) {
            const float4 qv = q4[static_cast<std::int64_t>(1) * w4 + c];
            dot1 = BlockMixDot4(dot1, x, qv);
          }
          if (q > 2) {
            const float4 qv = q4[static_cast<std::int64_t>(2) * w4 + c];
            dot2 = BlockMixDot4(dot2, x, qv);
          }
          if (q > 3) {
            const float4 qv = q4[static_cast<std::int64_t>(3) * w4 + c];
            dot3 = BlockMixDot4(dot3, x, qv);
          }
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      {
        const float d = WarpSum32(dot0);
        if (lane == 0) warp_dot[warp][0][i] = d;
      }
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float d = WarpSum32(dot1);
          if (lane == 0) warp_dot[warp][1][i] = d;
        }
        if (q > 2) {
          const float d = WarpSum32(dot2);
          if (lane == 0) warp_dot[warp][2][i] = d;
        }
        if (q > 3) {
          const float d = WarpSum32(dot3);
          if (lane == 0) warp_dot[warp][3][i] = d;
        }
      }
    }
  } else {
    for (int i = 0; i < total_n; ++i) {
      const float* ei =
          i < n_entries ? row_entries + static_cast<std::int64_t>(i) * e_s1 : row_partial;
      float ss = 0.0f;
      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
      float dot3 = 0.0f;
      for (std::int64_t c = tid; c < w; c += 256) {
        const float x = ei[c];
        ss += x * x;
        dot0 += x * queries[c];
        if constexpr (kMultiQ) {
          if (q > 1) dot1 += x * queries[static_cast<std::int64_t>(1) * w + c];
          if (q > 2) dot2 += x * queries[static_cast<std::int64_t>(2) * w + c];
          if (q > 3) dot3 += x * queries[static_cast<std::int64_t>(3) * w + c];
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      {
        const float d = WarpSum32(dot0);
        if (lane == 0) warp_dot[warp][0][i] = d;
      }
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float d = WarpSum32(dot1);
          if (lane == 0) warp_dot[warp][1][i] = d;
        }
        if (q > 2) {
          const float d = WarpSum32(dot2);
          if (lane == 0) warp_dot[warp][2][i] = d;
        }
        if (q > 3) {
          const float d = WarpSum32(dot3);
          if (lane == 0) warp_dot[warp][3][i] = d;
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    float inv_rms_lane = 0.0f;
    if (lane < total_n) {
      float total_ss = 0.0f;
#pragma unroll
      for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
      inv_rms_lane = rsqrtf(total_ss * inv_w + eps);
    }
    const int q_lim = kMultiQ ? q : 1;
    for (int k = 0; k < q_lim; ++k) {
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_dot += warp_dot[wp][k][lane];
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float m = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 16));
      const float ex = lane < total_n ? expf(sc - m) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        w_eff[k][lane] = (ex / sum) * inv_rms_lane;
      }
    }
  }
  __syncthreads();

  float* row_out = out + (r * q) * w;
  if (vec4) {
    const int w4 = w >> 2;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    auto* row_o4 = reinterpret_cast<float4*>(row_out);
    for (int c = tid; c < w4; c += 256) {
      float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = 0; i < total_n; ++i) {
        const float4 x =
            smem ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                 : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c] : row_p4[c]);
        BlockMixFma4(acc0, w_eff[0][i], x);
        if constexpr (kMultiQ) {
          if (q > 1) BlockMixFma4(acc1, w_eff[1][i], x);
          if (q > 2) BlockMixFma4(acc2, w_eff[2][i], x);
          if (q > 3) BlockMixFma4(acc3, w_eff[3][i], x);
        }
      }
      row_o4[c] = acc0;
      if constexpr (kMultiQ) {
        if (q > 1) row_o4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
        if (q > 2) row_o4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
        if (q > 3) row_o4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
      }
    }
  } else {
    for (std::int64_t c = tid; c < w; c += 256) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      float acc2 = 0.0f;
      float acc3 = 0.0f;
      for (int i = 0; i < total_n; ++i) {
        const float x =
            i < n_entries ? row_entries[static_cast<std::int64_t>(i) * e_s1 + c] : row_partial[c];
        acc0 += w_eff[0][i] * x;
        if constexpr (kMultiQ) {
          if (q > 1) acc1 += w_eff[1][i] * x;
          if (q > 2) acc2 += w_eff[2][i] * x;
          if (q > 3) acc3 += w_eff[3][i] * x;
        }
      }
      row_out[c] = acc0;
      if constexpr (kMultiQ) {
        if (q > 1) row_out[static_cast<std::int64_t>(1) * w + c] = acc1;
        if (q > 2) row_out[static_cast<std::int64_t>(2) * w + c] = acc2;
        if (q > 3) row_out[static_cast<std::int64_t>(3) * w + c] = acc3;
      }
    }
  }
}

__device__ __forceinline__ uint2 PackBf16x4(float x, float y, float z, float w) {
  const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(x, y));
  const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(z, w));
  uint2 out;
  std::memcpy(&out.x, &lo, sizeof(out.x));
  std::memcpy(&out.y, &hi, sizeof(out.y));
  return out;
}

struct BlockMixNormOutputs {
  const float* weight[4];
  float* f32_out[4];
  __nv_bfloat16* bf16_out[4];
  float norm_eps[4];
};

struct alignas(8) Bf16x4 {
  __nv_bfloat162 lo;
  __nv_bfloat162 hi;
};

__device__ __forceinline__ void StoreNormVec4(float4 h, float inv_rms, const float* weight,
                                              float* f32_out, __nv_bfloat16* bf16_out,
                                              std::int64_t r, int w, int c) {
  float4 y = make_float4(h.x * inv_rms, h.y * inv_rms, h.z * inv_rms, h.w * inv_rms);
  if (weight != nullptr) {
    const float4 wv = reinterpret_cast<const float4*>(weight)[c];
    y.x *= wv.x;
    y.y *= wv.y;
    y.z *= wv.z;
    y.w *= wv.w;
  }
  if (f32_out != nullptr) {
    reinterpret_cast<float4*>(f32_out + r * w)[c] = y;
  }
  if (bf16_out != nullptr) {
    reinterpret_cast<Bf16x4*>(bf16_out + r * w)[c] = Bf16x4{
        __float22bfloat162_rn(make_float2(y.x, y.y)), __float22bfloat162_rn(make_float2(y.z, y.w))};
  }
}

__device__ __forceinline__ void StoreNormScalar(float h, float inv_rms, const float* weight,
                                                float* f32_out, __nv_bfloat16* bf16_out,
                                                std::int64_t r, int w, std::int64_t c) {
  float y = h * inv_rms;
  if (weight != nullptr) y *= weight[c];
  if (f32_out != nullptr) f32_out[r * w + c] = y;
  if (bf16_out != nullptr) bf16_out[r * w + c] = __float2bfloat16_rn(y);
}

// 4-CTA cluster variant of BlockMix + RmsNorm(+Mul+Bf16) for small decode batches
// (rows <= 4): caches entries in dynamic shared memory, computes mixed outputs into
// sh_e4 (reusing the same shared buffer with max(total_n, q) slots), reduces each
// output's sum-of-squares across the cluster via DSMEM, and writes normalized
// F32 and/or BF16 outputs (and optionally the raw mix output when mix_out != nullptr).
template <bool kMultiQ>
__global__ void __launch_bounds__(kBlockMixClusterThreads, 4)
    BlockMixRmsNormClusterKernel(const float* entries, const float* queries, const float* partial,
                                 float* __restrict__ mix_out, BlockMixNormOutputs norm, int w,
                                 int n_entries, int total_n, int q, std::int64_t e_s1,
                                 std::int64_t e_s2, float eps, bool preload_queries) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  ggml_cuda_pdl_lc();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixClusterSmem st;

  const auto cluster = cooperative_groups::this_cluster();
  const unsigned rank = cluster.block_rank();
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int gtid = static_cast<int>(rank) * kBlockMixClusterThreads + tid;
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x / kBlockMixCluster);
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const int w4 = w >> 2;
  const int iters = (w4 + 255) >> 8;
  const std::int64_t e_s1_4 = e_s1 >> 2;
  const auto* row_e4 = reinterpret_cast<const float4*>(entries + r * e_s2);
  const auto* row_p4 =
      partial != nullptr ? reinterpret_cast<const float4*>(partial + r * w) : nullptr;
  const auto* q4 = reinterpret_cast<const float4*>(queries);

  float4 qv0_0{};
  float4 qv0_1{};
  float4 qv0_2{};
  float4 qv0_3{};
  float4 qv1_0{};
  float4 qv1_1{};
  float4 qv1_2{};
  float4 qv2_0{};
  float4 qv2_1{};
  float4 qv2_2{};
  float4 qv3_0{};
  float4 qv3_1{};
  float4 qv3_2{};
  const bool cache_q = kMultiQ ? (iters <= 3) : (iters <= 4);
  const auto load_queries = [&]() {
    if (gtid < w4) {
      qv0_0 = q4[gtid];
      if constexpr (kMultiQ) {
        if (q > 1) qv1_0 = q4[static_cast<std::int64_t>(1) * w4 + gtid];
        if (q > 2) qv2_0 = q4[static_cast<std::int64_t>(2) * w4 + gtid];
        if (q > 3) qv3_0 = q4[static_cast<std::int64_t>(3) * w4 + gtid];
      }
    }
    if (iters >= 2 && (gtid + 256) < w4) {
      const int c1 = gtid + 256;
      qv0_1 = q4[c1];
      if constexpr (kMultiQ) {
        if (q > 1) qv1_1 = q4[static_cast<std::int64_t>(1) * w4 + c1];
        if (q > 2) qv2_1 = q4[static_cast<std::int64_t>(2) * w4 + c1];
        if (q > 3) qv3_1 = q4[static_cast<std::int64_t>(3) * w4 + c1];
      }
    }
    if (iters >= 3 && (gtid + 512) < w4) {
      const int c2 = gtid + 512;
      qv0_2 = q4[c2];
      if constexpr (kMultiQ) {
        if (q > 1) qv1_2 = q4[static_cast<std::int64_t>(1) * w4 + c2];
        if (q > 2) qv2_2 = q4[static_cast<std::int64_t>(2) * w4 + c2];
        if (q > 3) qv3_2 = q4[static_cast<std::int64_t>(3) * w4 + c2];
      }
    }
    if constexpr (!kMultiQ) {
      constexpr int kClusterStride = kBlockMixCluster * kBlockMixClusterThreads;
      if (iters == 4 && (gtid + (3 * kClusterStride)) < w4) {
        qv0_3 = q4[gtid + (3 * kClusterStride)];
      }
    }
  };
  if (cache_q && preload_queries && (gtid & 7) == 0) {
    if (gtid < w4) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + gtid));
      if constexpr (kMultiQ) {
        if (q > 1)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + gtid));
        if (q > 2)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + gtid));
        if (q > 3)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + gtid));
      }
    }
    if (iters >= 2 && (gtid + 256) < w4) {
      const int c1 = gtid + 256;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + c1));
      if constexpr (kMultiQ) {
        if (q > 1)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + c1));
        if (q > 2)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + c1));
        if (q > 3)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + c1));
      }
    }
    if (iters >= 3 && (gtid + 512) < w4) {
      const int c2 = gtid + 512;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + c2));
      if constexpr (kMultiQ) {
        if (q > 1)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + c2));
        if (q > 2)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + c2));
        if (q > 3)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + c2));
      }
    }
    if constexpr (!kMultiQ) {
      constexpr int kClusterStride = kBlockMixCluster * kBlockMixClusterThreads;
      if (iters == 4 && (gtid + (3 * kClusterStride)) < w4) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + gtid + (3 * kClusterStride)));
      }
    }
  }
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");
  if (cache_q) {
    load_queries();
  }

  for (int i = 0; i < total_n; ++i) {
    const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
    float4* sh_i = sh_e4 + static_cast<std::int64_t>(i * iters) * kBlockMixClusterThreads;
    float ss = 0.0f;
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    float dot2 = 0.0f;
    float dot3 = 0.0f;
    for (int iter = 0; iter < iters; ++iter) {
      const int c = gtid + (iter << 8);
      if (c < w4) {
        const float4 x = ei[c];
        sh_i[iter * kBlockMixClusterThreads + tid] = x;
        ss = BlockMixDot4(ss, x, x);
        {
          float4 qv;
          if (cache_q) {
            if constexpr (!kMultiQ) {
              qv = iter == 0 ? qv0_0 : (iter == 1 ? qv0_1 : (iter == 2 ? qv0_2 : qv0_3));
            } else {
              qv = iter == 0 ? qv0_0 : (iter == 1 ? qv0_1 : qv0_2);
            }
          } else {
            qv = q4[c];
          }
          dot0 = BlockMixDot4(dot0, x, qv);
        }
        if constexpr (kMultiQ) {
          if (q > 1) {
            const float4 qv = cache_q ? (iter == 0 ? qv1_0 : (iter == 1 ? qv1_1 : qv1_2))
                                      : q4[static_cast<std::int64_t>(1) * w4 + c];
            dot1 = BlockMixDot4(dot1, x, qv);
          }
          if (q > 2) {
            const float4 qv = cache_q ? (iter == 0 ? qv2_0 : (iter == 1 ? qv2_1 : qv2_2))
                                      : q4[static_cast<std::int64_t>(2) * w4 + c];
            dot2 = BlockMixDot4(dot2, x, qv);
          }
          if (q > 3) {
            const float4 qv = cache_q ? (iter == 0 ? qv3_0 : (iter == 1 ? qv3_1 : qv3_2))
                                      : q4[static_cast<std::int64_t>(3) * w4 + c];
            dot3 = BlockMixDot4(dot3, x, qv);
          }
        }
      }
    }
    ss = WarpSum32(ss);
    if (lane == 0) st.warp_ss[warp][i] = ss;
    {
      const float d = WarpSum32(dot0);
      if (lane == 0) st.warp_dot[warp][0][i] = d;
    }
    if constexpr (kMultiQ) {
      if (q > 1) {
        const float d = WarpSum32(dot1);
        if (lane == 0) st.warp_dot[warp][1][i] = d;
      }
      if (q > 2) {
        const float d = WarpSum32(dot2);
        if (lane == 0) st.warp_dot[warp][2][i] = d;
      }
      if (q > 3) {
        const float d = WarpSum32(dot3);
        if (lane == 0) st.warp_dot[warp][3][i] = d;
      }
    }
  }
  __syncthreads();
  cluster.sync();

  if (warp == 0) {
    float inv_rms_lane = 0.0f;
    if (lane < total_n) {
      float total_ss = 0.0f;
#pragma unroll
      for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
        const auto* peer = cluster.map_shared_rank(&st, rk);
        total_ss += peer->warp_ss[0][lane];
        total_ss += peer->warp_ss[1][lane];
      }
      inv_rms_lane = rsqrtf(total_ss * inv_w + eps);
    }
    const int q_lim = kMultiQ ? q : 1;
    for (int k = 0; k < q_lim; ++k) {
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
          const auto* peer = cluster.map_shared_rank(&st, rk);
          total_dot += peer->warp_dot[0][k][lane];
          total_dot += peer->warp_dot[1][k][lane];
        }
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float m = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 16));
      const float ex = lane < total_n ? expf(sc - m) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        st.w_eff[k][lane] = (ex / sum) * inv_rms_lane;
      }
    }
  }
  // Local CTA sync suffices here: Phase 2 reads local st.w_eff and writes
  // non-aliasing st.out_warp_ss; the cluster.sync() below orders all peer reads
  // of st.warp_ss/st.warp_dot before exit and publishes st.out_warp_ss.
  __syncthreads();

  auto* row_mix4 = mix_out != nullptr ? reinterpret_cast<float4*>(mix_out + (r * q) * w) : nullptr;
  float4 acc0_0{};
  float4 acc0_1{};
  float4 acc0_2{};
  float4 acc0_3{};
  const bool keep_acc0_reg = !kMultiQ && iters <= 4;
  float out_ss0 = 0.0f;
  float out_ss1 = 0.0f;
  float out_ss2 = 0.0f;
  float out_ss3 = 0.0f;
  for (int iter = 0; iter < iters; ++iter) {
    const int c = gtid + (iter << 8);
    if (c < w4) {
      float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = 0; i < total_n; ++i) {
        const float4 x =
            sh_e4[(static_cast<std::int64_t>(i * iters) + iter) * kBlockMixClusterThreads + tid];
        BlockMixFma4(acc0, st.w_eff[0][i], x);
        if constexpr (kMultiQ) {
          if (q > 1) BlockMixFma4(acc1, st.w_eff[1][i], x);
          if (q > 2) BlockMixFma4(acc2, st.w_eff[2][i], x);
          if (q > 3) BlockMixFma4(acc3, st.w_eff[3][i], x);
        }
      }
      if (row_mix4 != nullptr) {
        row_mix4[c] = acc0;
        if constexpr (kMultiQ) {
          if (q > 1) row_mix4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
          if (q > 2) row_mix4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
          if (q > 3) row_mix4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
        }
      }
      if constexpr (!kMultiQ) {
        if (keep_acc0_reg) {
          if (iter == 0) {
            acc0_0 = acc0;
          } else if (iter == 1) {
            acc0_1 = acc0;
          } else if (iter == 2) {
            acc0_2 = acc0;
          } else {
            acc0_3 = acc0;
          }
        } else {
          sh_e4[static_cast<std::int64_t>(iter) * kBlockMixClusterThreads + tid] = acc0;
        }
      } else {
        sh_e4[static_cast<std::int64_t>(iter) * kBlockMixClusterThreads + tid] = acc0;
      }
      out_ss0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
      if constexpr (kMultiQ) {
        if (q > 1) {
          sh_e4[(static_cast<std::int64_t>(iters) + iter) * kBlockMixClusterThreads + tid] = acc1;
          out_ss1 += acc1.x * acc1.x + acc1.y * acc1.y + acc1.z * acc1.z + acc1.w * acc1.w;
        }
        if (q > 2) {
          sh_e4[(static_cast<std::int64_t>(2 * iters) + iter) * kBlockMixClusterThreads + tid] =
              acc2;
          out_ss2 += acc2.x * acc2.x + acc2.y * acc2.y + acc2.z * acc2.z + acc2.w * acc2.w;
        }
        if (q > 3) {
          sh_e4[(static_cast<std::int64_t>(3 * iters) + iter) * kBlockMixClusterThreads + tid] =
              acc3;
          out_ss3 += acc3.x * acc3.x + acc3.y * acc3.y + acc3.z * acc3.z + acc3.w * acc3.w;
        }
      }
    }
  }
  out_ss0 = WarpSum32(out_ss0);
  if (lane == 0) st.out_warp_ss[warp][0] = out_ss0;
  if constexpr (kMultiQ) {
    if (q > 1) {
      const float s = WarpSum32(out_ss1);
      if (lane == 0) st.out_warp_ss[warp][1] = s;
    }
    if (q > 2) {
      const float s = WarpSum32(out_ss2);
      if (lane == 0) st.out_warp_ss[warp][2] = s;
    }
    if (q > 3) {
      const float s = WarpSum32(out_ss3);
      if (lane == 0) st.out_warp_ss[warp][3] = s;
    }
  }
  __syncthreads();
  cluster.sync();

  if (warp == 0) {
    const int q_lim = kMultiQ ? q : 1;
    if (lane < q_lim) {
      float total_ss = 0.0f;
#pragma unroll
      for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
        const auto* peer = cluster.map_shared_rank(&st, rk);
        total_ss += peer->out_warp_ss[0][lane];
        total_ss += peer->out_warp_ss[1][lane];
      }
      float neps = norm.norm_eps[0];
      if constexpr (kMultiQ) {
        if (lane == 1)
          neps = norm.norm_eps[1];
        else if (lane == 2)
          neps = norm.norm_eps[2];
        else if (lane == 3)
          neps = norm.norm_eps[3];
      }
      st.out_inv_rms[lane] = rsqrtf(total_ss * inv_w + neps);
    }
  }
  __syncthreads();
  cluster.barrier_arrive();

  const float inv0 = st.out_inv_rms[0];
  const float inv1 = kMultiQ ? st.out_inv_rms[1] : 0.0f;
  const float inv2 = kMultiQ ? st.out_inv_rms[2] : 0.0f;
  const float inv3 = kMultiQ ? st.out_inv_rms[3] : 0.0f;
  for (int iter = 0; iter < iters; ++iter) {
    const int c = gtid + (iter << 8);
    if (c < w4) {
      float4 h0;
      if constexpr (!kMultiQ) {
        if (keep_acc0_reg) {
          h0 = iter == 0 ? acc0_0 : (iter == 1 ? acc0_1 : (iter == 2 ? acc0_2 : acc0_3));
        } else {
          h0 = sh_e4[static_cast<std::int64_t>(iter) * kBlockMixClusterThreads + tid];
        }
      } else {
        h0 = sh_e4[static_cast<std::int64_t>(iter) * kBlockMixClusterThreads + tid];
      }
      StoreNormVec4(h0, inv0, norm.weight[0], norm.f32_out[0], norm.bf16_out[0], r, w, c);
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float4 h1 =
              sh_e4[(static_cast<std::int64_t>(iters) + iter) * kBlockMixClusterThreads + tid];
          StoreNormVec4(h1, inv1, norm.weight[1], norm.f32_out[1], norm.bf16_out[1], r, w, c);
        }
        if (q > 2) {
          const float4 h2 =
              sh_e4[(static_cast<std::int64_t>(2 * iters) + iter) * kBlockMixClusterThreads + tid];
          StoreNormVec4(h2, inv2, norm.weight[2], norm.f32_out[2], norm.bf16_out[2], r, w, c);
        }
        if (q > 3) {
          const float4 h3 =
              sh_e4[(static_cast<std::int64_t>(3 * iters) + iter) * kBlockMixClusterThreads + tid];
          StoreNormVec4(h3, inv3, norm.weight[3], norm.f32_out[3], norm.bf16_out[3], r, w, c);
        }
      }
    }
  }
  cluster.barrier_wait();
#else
  (void)entries;
  (void)queries;
  (void)partial;
  (void)mix_out;
  (void)norm;
  (void)w;
  (void)n_entries;
  (void)total_n;
  (void)q;
  (void)e_s1;
  (void)e_s2;
  (void)eps;
  (void)preload_queries;
  __trap();
#endif
}

template <bool kMultiQ>
__global__ void __launch_bounds__(256, 2)
    BlockMixRmsNormKernel(const float* entries, const float* queries, const float* partial,
                          float* __restrict__ mix_out, BlockMixNormOutputs norm, int w,
                          int n_entries, int total_n, int q, std::int64_t e_s1, std::int64_t e_s2,
                          float eps, bool use_smem, bool vec4_ok) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixStaticSmem st;
  auto& warp_ss = st.warp_ss;
  auto& warp_dot = st.warp_dot;
  auto& w_eff = st.w_eff;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const float* row_entries = entries + r * e_s2;
  const float* row_partial = partial != nullptr ? partial + r * w : nullptr;
  const bool vec4 = vec4_ok;
  const bool smem = use_smem && vec4;

  constexpr int kRegVpt = 3;
  float4 h0_reg[kRegVpt];
  const int w4_all = w >> 2;
  const bool reg_fast = (!kMultiQ) && vec4 && (w4_all <= kRegVpt * 256);
  if (vec4) {
    const int w4 = w4_all;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    const auto* q4 = reinterpret_cast<const float4*>(queries);
    float4 q_reg[3];
    if constexpr (!kMultiQ) {
      if (reg_fast) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int c = tid + (it * 256);
          if (c < w4) q_reg[it] = q4[c];
        }
      }
    }
    for (int i = 0; i < total_n; ++i) {
      const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
      float4* sh_i = smem ? sh_e4 + static_cast<std::int64_t>(i) * w4 : nullptr;
      float ss = 0.0f;
      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
      float dot3 = 0.0f;
      if constexpr (!kMultiQ) {
        if (reg_fast) {
#pragma unroll
          for (int it = 0; it < 3; ++it) {
            const int c = tid + (it * 256);
            if (c < w4) {
              const float4 x = ei[c];
              if (smem) sh_i[c] = x;
              ss = BlockMixDot4(ss, x, x);
              dot0 = BlockMixDot4(dot0, x, q_reg[it]);
            }
          }
        } else {
          for (int c = tid; c < w4; c += 256) {
            const float4 x = ei[c];
            if (smem) sh_i[c] = x;
            ss = BlockMixDot4(ss, x, x);
            dot0 = BlockMixDot4(dot0, x, q4[c]);
          }
        }
      } else {
        for (int c = tid; c < w4; c += 256) {
          const float4 x = ei[c];
          if (smem) sh_i[c] = x;
          ss = BlockMixDot4(ss, x, x);
          {
            const float4 qv = q4[c];
            dot0 = BlockMixDot4(dot0, x, qv);
          }
          if (q > 1) {
            const float4 qv = q4[static_cast<std::int64_t>(1) * w4 + c];
            dot1 = BlockMixDot4(dot1, x, qv);
          }
          if (q > 2) {
            const float4 qv = q4[static_cast<std::int64_t>(2) * w4 + c];
            dot2 = BlockMixDot4(dot2, x, qv);
          }
          if (q > 3) {
            const float4 qv = q4[static_cast<std::int64_t>(3) * w4 + c];
            dot3 = BlockMixDot4(dot3, x, qv);
          }
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      {
        const float d = WarpSum32(dot0);
        if (lane == 0) warp_dot[warp][0][i] = d;
      }
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float d = WarpSum32(dot1);
          if (lane == 0) warp_dot[warp][1][i] = d;
        }
        if (q > 2) {
          const float d = WarpSum32(dot2);
          if (lane == 0) warp_dot[warp][2][i] = d;
        }
        if (q > 3) {
          const float d = WarpSum32(dot3);
          if (lane == 0) warp_dot[warp][3][i] = d;
        }
      }
    }
  } else {
    for (int i = 0; i < total_n; ++i) {
      const float* ei =
          i < n_entries ? row_entries + static_cast<std::int64_t>(i) * e_s1 : row_partial;
      float ss = 0.0f;
      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
      float dot3 = 0.0f;
      for (std::int64_t c = tid; c < w; c += 256) {
        const float x = ei[c];
        ss += x * x;
        dot0 += x * queries[c];
        if constexpr (kMultiQ) {
          if (q > 1) dot1 += x * queries[static_cast<std::int64_t>(1) * w + c];
          if (q > 2) dot2 += x * queries[static_cast<std::int64_t>(2) * w + c];
          if (q > 3) dot3 += x * queries[static_cast<std::int64_t>(3) * w + c];
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      {
        const float d = WarpSum32(dot0);
        if (lane == 0) warp_dot[warp][0][i] = d;
      }
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float d = WarpSum32(dot1);
          if (lane == 0) warp_dot[warp][1][i] = d;
        }
        if (q > 2) {
          const float d = WarpSum32(dot2);
          if (lane == 0) warp_dot[warp][2][i] = d;
        }
        if (q > 3) {
          const float d = WarpSum32(dot3);
          if (lane == 0) warp_dot[warp][3][i] = d;
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    float inv_rms_lane = 0.0f;
    if (lane < total_n) {
      float total_ss = 0.0f;
#pragma unroll
      for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
      inv_rms_lane = rsqrtf(total_ss * inv_w + eps);
    }
    const int q_lim = kMultiQ ? q : 1;
    for (int k = 0; k < q_lim; ++k) {
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_dot += warp_dot[wp][k][lane];
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float m = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 16));
      const float ex = lane < total_n ? expf(sc - m) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        w_eff[k][lane] = (ex / sum) * inv_rms_lane;
      }
    }
  }
  __syncthreads();

  float* row_mix = mix_out != nullptr ? mix_out + (r * q) * w : nullptr;
  float out_ss0 = 0.0f;
  float out_ss1 = 0.0f;
  float out_ss2 = 0.0f;
  float out_ss3 = 0.0f;
  if (vec4) {
    const int w4 = w4_all;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    auto* row_mix4 = reinterpret_cast<float4*>(row_mix);
    if constexpr (!kMultiQ) {
      if (reg_fast) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int c = tid + (it * 256);
          if (c < w4) {
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = 0; i < total_n; ++i) {
              const float4 x =
                  smem ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                       : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c]
                                        : row_p4[c]);
              BlockMixFma4(acc0, w_eff[0][i], x);
            }
            if (row_mix4 != nullptr) row_mix4[c] = acc0;
            h0_reg[it] = acc0;
            out_ss0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
          }
        }
      } else {
        for (int c = tid; c < w4; c += 256) {
          float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (int i = 0; i < total_n; ++i) {
            const float4 x =
                smem ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                     : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c]
                                      : row_p4[c]);
            BlockMixFma4(acc0, w_eff[0][i], x);
          }
          if (row_mix4 != nullptr) row_mix4[c] = acc0;
          if (smem) sh_e4[c] = acc0;
          out_ss0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
        }
      }
    } else {
      for (int c = tid; c < w4; c += 256) {
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < total_n; ++i) {
          const float4 x = smem ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                                : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c]
                                                 : row_p4[c]);
          BlockMixFma4(acc0, w_eff[0][i], x);
          if (q > 1) BlockMixFma4(acc1, w_eff[1][i], x);
          if (q > 2) BlockMixFma4(acc2, w_eff[2][i], x);
          if (q > 3) BlockMixFma4(acc3, w_eff[3][i], x);
        }
        if (row_mix4 != nullptr) {
          row_mix4[c] = acc0;
          if (q > 1) row_mix4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
          if (q > 2) row_mix4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
          if (q > 3) row_mix4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
        }
        if (smem) sh_e4[c] = acc0;
        out_ss0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
        if (q > 1) {
          if (smem) sh_e4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
          out_ss1 += acc1.x * acc1.x + acc1.y * acc1.y + acc1.z * acc1.z + acc1.w * acc1.w;
        }
        if (q > 2) {
          if (smem) sh_e4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
          out_ss2 += acc2.x * acc2.x + acc2.y * acc2.y + acc2.z * acc2.z + acc2.w * acc2.w;
        }
        if (q > 3) {
          if (smem) sh_e4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
          out_ss3 += acc3.x * acc3.x + acc3.y * acc3.y + acc3.z * acc3.z + acc3.w * acc3.w;
        }
      }
    }
  } else {
    for (std::int64_t c = tid; c < w; c += 256) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      float acc2 = 0.0f;
      float acc3 = 0.0f;
      for (int i = 0; i < total_n; ++i) {
        const float x =
            i < n_entries ? row_entries[static_cast<std::int64_t>(i) * e_s1 + c] : row_partial[c];
        acc0 += w_eff[0][i] * x;
        if constexpr (kMultiQ) {
          if (q > 1) acc1 += w_eff[1][i] * x;
          if (q > 2) acc2 += w_eff[2][i] * x;
          if (q > 3) acc3 += w_eff[3][i] * x;
        }
      }
      if (row_mix != nullptr) {
        row_mix[c] = acc0;
        if constexpr (kMultiQ) {
          if (q > 1) row_mix[static_cast<std::int64_t>(1) * w + c] = acc1;
          if (q > 2) row_mix[static_cast<std::int64_t>(2) * w + c] = acc2;
          if (q > 3) row_mix[static_cast<std::int64_t>(3) * w + c] = acc3;
        }
      }
      out_ss0 += acc0 * acc0;
      if constexpr (kMultiQ) {
        if (q > 1) out_ss1 += acc1 * acc1;
        if (q > 2) out_ss2 += acc2 * acc2;
        if (q > 3) out_ss3 += acc3 * acc3;
      }
    }
  }
  out_ss0 = WarpSum32(out_ss0);
  if (lane == 0) warp_ss[warp][0] = out_ss0;
  if constexpr (kMultiQ) {
    if (q > 1) {
      const float s = WarpSum32(out_ss1);
      if (lane == 0) warp_ss[warp][1] = s;
    }
    if (q > 2) {
      const float s = WarpSum32(out_ss2);
      if (lane == 0) warp_ss[warp][2] = s;
    }
    if (q > 3) {
      const float s = WarpSum32(out_ss3);
      if (lane == 0) warp_ss[warp][3] = s;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int q_lim = kMultiQ ? q : 1;
    if (lane < q_lim) {
      float total_ss = 0.0f;
#pragma unroll
      for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
      float neps = norm.norm_eps[0];
      if constexpr (kMultiQ) {
        if (lane == 1)
          neps = norm.norm_eps[1];
        else if (lane == 2)
          neps = norm.norm_eps[2];
        else if (lane == 3)
          neps = norm.norm_eps[3];
      }
      warp_dot[0][lane][0] = rsqrtf(total_ss * inv_w + neps);
    }
  }
  __syncthreads();

  const float inv0 = warp_dot[0][0][0];
  const float inv1 = kMultiQ ? warp_dot[0][1][0] : 0.0f;
  const float inv2 = kMultiQ ? warp_dot[0][2][0] : 0.0f;
  const float inv3 = kMultiQ ? warp_dot[0][3][0] : 0.0f;
  if (vec4) {
    const int w4 = w4_all;
    if constexpr (!kMultiQ) {
      if (reg_fast) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int c = tid + (it * 256);
          if (c < w4) {
            StoreNormVec4(h0_reg[it], inv0, norm.weight[0], norm.f32_out[0], norm.bf16_out[0], r, w,
                          c);
          }
        }
        return;
      }
    }
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    const auto* row_mix4 = reinterpret_cast<const float4*>(row_mix);
    for (int c = tid; c < w4; c += 256) {
      float4 h0;
      float4 h1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 h2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 h3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (smem) {
        h0 = sh_e4[c];
        if constexpr (kMultiQ) {
          if (q > 1) h1 = sh_e4[static_cast<std::int64_t>(1) * w4 + c];
          if (q > 2) h2 = sh_e4[static_cast<std::int64_t>(2) * w4 + c];
          if (q > 3) h3 = sh_e4[static_cast<std::int64_t>(3) * w4 + c];
        }
      } else if (row_mix4 != nullptr) {
        h0 = row_mix4[c];
        if constexpr (kMultiQ) {
          if (q > 1) h1 = row_mix4[static_cast<std::int64_t>(1) * w4 + c];
          if (q > 2) h2 = row_mix4[static_cast<std::int64_t>(2) * w4 + c];
          if (q > 3) h3 = row_mix4[static_cast<std::int64_t>(3) * w4 + c];
        }
      } else {
        h0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < total_n; ++i) {
          const float4 x =
              i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c] : row_p4[c];
          const float wf0 = w_eff[0][i];
          h0.x += wf0 * x.x;
          h0.y += wf0 * x.y;
          h0.z += wf0 * x.z;
          h0.w += wf0 * x.w;
          if constexpr (kMultiQ) {
            if (q > 1) {
              const float wf = w_eff[1][i];
              h1.x += wf * x.x;
              h1.y += wf * x.y;
              h1.z += wf * x.z;
              h1.w += wf * x.w;
            }
            if (q > 2) {
              const float wf = w_eff[2][i];
              h2.x += wf * x.x;
              h2.y += wf * x.y;
              h2.z += wf * x.z;
              h2.w += wf * x.w;
            }
            if (q > 3) {
              const float wf = w_eff[3][i];
              h3.x += wf * x.x;
              h3.y += wf * x.y;
              h3.z += wf * x.z;
              h3.w += wf * x.w;
            }
          }
        }
      }
      StoreNormVec4(h0, inv0, norm.weight[0], norm.f32_out[0], norm.bf16_out[0], r, w, c);
      if constexpr (kMultiQ) {
        if (q > 1) {
          StoreNormVec4(h1, inv1, norm.weight[1], norm.f32_out[1], norm.bf16_out[1], r, w, c);
        }
        if (q > 2) {
          StoreNormVec4(h2, inv2, norm.weight[2], norm.f32_out[2], norm.bf16_out[2], r, w, c);
        }
        if (q > 3) {
          StoreNormVec4(h3, inv3, norm.weight[3], norm.f32_out[3], norm.bf16_out[3], r, w, c);
        }
      }
    }
  } else {
    for (std::int64_t c = tid; c < w; c += 256) {
      float h0 = 0.0f;
      float h1 = 0.0f;
      float h2 = 0.0f;
      float h3 = 0.0f;
      if (row_mix != nullptr) {
        h0 = row_mix[c];
        if constexpr (kMultiQ) {
          if (q > 1) h1 = row_mix[static_cast<std::int64_t>(1) * w + c];
          if (q > 2) h2 = row_mix[static_cast<std::int64_t>(2) * w + c];
          if (q > 3) h3 = row_mix[static_cast<std::int64_t>(3) * w + c];
        }
      } else {
        for (int i = 0; i < total_n; ++i) {
          const float x =
              i < n_entries ? row_entries[static_cast<std::int64_t>(i) * e_s1 + c] : row_partial[c];
          h0 += w_eff[0][i] * x;
          if constexpr (kMultiQ) {
            if (q > 1) h1 += w_eff[1][i] * x;
            if (q > 2) h2 += w_eff[2][i] * x;
            if (q > 3) h3 += w_eff[3][i] * x;
          }
        }
      }
      StoreNormScalar(h0, inv0, norm.weight[0], norm.f32_out[0], norm.bf16_out[0], r, w, c);
      if constexpr (kMultiQ) {
        if (q > 1) {
          StoreNormScalar(h1, inv1, norm.weight[1], norm.f32_out[1], norm.bf16_out[1], r, w, c);
        }
        if (q > 2) {
          StoreNormScalar(h2, inv2, norm.weight[2], norm.f32_out[2], norm.bf16_out[2], r, w, c);
        }
        if (q > 3) {
          StoreNormScalar(h3, inv3, norm.weight[3], norm.f32_out[3], norm.bf16_out[3], r, w, c);
        }
      }
    }
  }
}

// Zero-local-memory slot writer: up to 7 replacement pointers passed as scalar
// kernel arguments (constant memory, no stack/local array spill). Each block
// handles one (slot, row) pair and loops over w4 with 256 threads. Plain input
// pointers (no __restrict__) keep RE-069 PDL safety clean.
__global__ void __launch_bounds__(256)
    WriteSlotsVec4Kernel2D(const float4* r, float4* __restrict__ out, int w4, int streams,
                           int count, int s0, const float4* v0, int s1, const float4* v1, int s2,
                           const float4* v2, int s3, const float4* v3, int s4, const float4* v4,
                           int s5, const float4* v5, int s6, const float4* v6) {
  ggml_cuda_pdl_lc();
  const int s = static_cast<int>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  const float4* src = nullptr;
  if (count > 0 && s == s0) src = v0;
  if (count > 1 && s == s1) src = v1;
  if (count > 2 && s == s2) src = v2;
  if (count > 3 && s == s3) src = v3;
  if (count > 4 && s == s4) src = v4;
  if (count > 5 && s == s5) src = v5;
  if (count > 6 && s == s6) src = v6;
  const std::int64_t dst_base = ((row * streams) + s) * w4;
  const float4* in_row = src != nullptr ? (src + (row * w4)) : (r + dst_base);
  float4* out_row = out + dst_base;
  ggml_cuda_pdl_sync();
  for (int c = static_cast<int>(threadIdx.x); c < w4; c += 256) {
    out_row[c] = in_row[c];
  }
}

__global__ void __launch_bounds__(256)
    WriteSlotsScalarKernel2D(const float* r, float* __restrict__ out, int w, int streams, int count,
                             int s0, const float* v0, int s1, const float* v1, int s2,
                             const float* v2, int s3, const float* v3, int s4, const float* v4,
                             int s5, const float* v5, int s6, const float* v6) {
  ggml_cuda_pdl_lc();
  const int s = static_cast<int>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  const float* src = nullptr;
  if (count > 0 && s == s0) src = v0;
  if (count > 1 && s == s1) src = v1;
  if (count > 2 && s == s2) src = v2;
  if (count > 3 && s == s3) src = v3;
  if (count > 4 && s == s4) src = v4;
  if (count > 5 && s == s5) src = v5;
  if (count > 6 && s == s6) src = v6;
  const std::int64_t dst_base = ((row * streams) + s) * w;
  const float* in_row = src != nullptr ? (src + (row * w)) : (r + dst_base);
  float* out_row = out + dst_base;
  ggml_cuda_pdl_sync();
  for (int c = static_cast<int>(threadIdx.x); c < w; c += 256) {
    out_row[c] = in_row[c];
  }
}

__global__ void __launch_bounds__(256)
    WriteSlotsInPlaceVec4Kernel2D(float4* __restrict__ out, int w4, int streams, int s0,
                                  const float4* v0, int s1, const float4* v1, int s2,
                                  const float4* v2, int s3, const float4* v3, int s4,
                                  const float4* v4, int s5, const float4* v5, int s6,
                                  const float4* v6) {
  ggml_cuda_pdl_lc();
  const int k = static_cast<int>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  int s = s0;
  const float4* src = v0;
  if (k == 1) {
    s = s1;
    src = v1;
  } else if (k == 2) {
    s = s2;
    src = v2;
  } else if (k == 3) {
    s = s3;
    src = v3;
  } else if (k == 4) {
    s = s4;
    src = v4;
  } else if (k == 5) {
    s = s5;
    src = v5;
  } else if (k == 6) {
    s = s6;
    src = v6;
  }
  const float4* in_row = src + (row * w4);
  float4* out_row = out + ((row * streams) + s) * w4;
  ggml_cuda_pdl_sync();
  for (int c = static_cast<int>(threadIdx.x); c < w4; c += 256) {
    out_row[c] = in_row[c];
  }
}

__global__ void __launch_bounds__(256)
    WriteSlotsInPlaceScalarKernel2D(float* __restrict__ out, int w, int streams, int s0,
                                    const float* v0, int s1, const float* v1, int s2,
                                    const float* v2, int s3, const float* v3, int s4,
                                    const float* v4, int s5, const float* v5, int s6,
                                    const float* v6) {
  ggml_cuda_pdl_lc();
  const int k = static_cast<int>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  int s = s0;
  const float* src = v0;
  if (k == 1) {
    s = s1;
    src = v1;
  } else if (k == 2) {
    s = s2;
    src = v2;
  } else if (k == 3) {
    s = s3;
    src = v3;
  } else if (k == 4) {
    s = s4;
    src = v4;
  } else if (k == 5) {
    s = s5;
    src = v5;
  } else if (k == 6) {
    s = s6;
    src = v6;
  }
  const float* in_row = src + (row * w);
  float* out_row = out + ((row * streams) + s) * w;
  ggml_cuda_pdl_sync();
  for (int c = static_cast<int>(threadIdx.x); c < w; c += 256) {
    out_row[c] = in_row[c];
  }
}

// Fast 256-thread single-pass register-cached PDL DualRmsNormConcat for
// 16-byte-aligned F32 rows of width <= 4096 (1 <= kVpt <= 4). Launched with
// grid = dim3(rows, 2) so sides `a` (blockIdx.y == 0) and `b` (blockIdx.y == 1)
// execute in parallel across 2 SMs with half the register/SMEM footprint, a
// single __syncthreads(), and early PDL launch completion; bit-identical to
// DualRmsNormConcatKernel.
template <bool kBf16Out, int kVpt>
__global__ void __launch_bounds__(256, 2)
    BlockMixDualRmsNormConcatKernel(const float* entries, const float* queries,
                                    const float* partial, const float* x_in,
                                    float* __restrict__ mix_out, void* __restrict__ norm_out, int w,
                                    int n_entries, int total_n, std::int64_t e_s1,
                                    std::int64_t e_s2, float mix_eps, float dual_eps,
                                    bool use_smem) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixStaticSmem st;
  auto& warp_ss = st.warp_ss;
  auto& warp_dot = st.warp_dot;
  auto& w_eff = st.w_eff;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const float* row_entries = entries + r * e_s2;
  const float* row_partial = partial != nullptr ? partial + r * w : nullptr;
  const float* row_x = x_in + r * w;
  float* row_mix = mix_out + r * w;

  if constexpr (kVpt > 0) {
    const int w4 = w >> 2;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    const auto* q4 = reinterpret_cast<const float4*>(queries);
    const auto* rx4 = reinterpret_cast<const float4*>(row_x);
    auto* rm4 = reinterpret_cast<float4*>(row_mix);

    float4 q_reg[kVpt];
#pragma unroll
    for (int it = 0; it < kVpt; ++it) {
      const int c = tid + (it * 256);
      if (c < w4) q_reg[it] = q4[c];
    }

    for (int i = 0; i < total_n; ++i) {
      const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
      float4* sh_i = use_smem ? sh_e4 + static_cast<std::int64_t>(i) * w4 : nullptr;
      float ss = 0.0f;
      float dot0 = 0.0f;
#pragma unroll
      for (int it = 0; it < kVpt; ++it) {
        const int c = tid + (it * 256);
        if (c < w4) {
          const float4 ev = ei[c];
          if (use_smem) sh_i[c] = ev;
          ss = BlockMixDot4(ss, ev, ev);
          dot0 = BlockMixDot4(dot0, ev, q_reg[it]);
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      const float d = WarpSum32(dot0);
      if (lane == 0) warp_dot[warp][0][i] = d;
    }
    __syncthreads();

    if (warp == 0) {
      float inv_rms_lane = 0.0f;
      if (lane < total_n) {
        float total_ss = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
        inv_rms_lane = rsqrtf(total_ss * inv_w + mix_eps);
      }
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_dot += warp_dot[wp][0][lane];
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float mx = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
      const float ex = lane < total_n ? expf(sc - mx) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        w_eff[0][lane] = (ex / sum) * inv_rms_lane;
      }
    }
    __syncthreads();

    float4 m_reg[kVpt];
    float4 x_reg[kVpt];
    float m_ss = 0.0f;
    float x_ss = 0.0f;
#pragma unroll
    for (int it = 0; it < kVpt; ++it) {
      const int c = tid + (it * 256);
      if (c < w4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < total_n; ++i) {
          const float4 ev =
              use_smem
                  ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                  : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c] : row_p4[c]);
          BlockMixFma4(acc, w_eff[0][i], ev);
        }
        rm4[c] = acc;
        m_reg[it] = acc;
        m_ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;

        const float4 xv = rx4[c];
        x_reg[it] = xv;
        x_ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
      }
    }
    x_ss = WarpSum32(x_ss);
    m_ss = WarpSum32(m_ss);
    if (lane == 0) {
      warp_ss[warp][0] = x_ss;
      warp_ss[warp][1] = m_ss;
    }
    __syncthreads();

    float total_x = 0.0f;
    float total_m = 0.0f;
#pragma unroll
    for (int wp = 0; wp < 8; ++wp) {
      total_x += warp_ss[wp][0];
      total_m += warp_ss[wp][1];
    }
    const float inv_x = rsqrtf(total_x * inv_w + dual_eps);
    const float inv_m = rsqrtf(total_m * inv_w + dual_eps);

    if constexpr (kBf16Out) {
      auto* ro_x = reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(norm_out) + (r * (2 * w)));
      auto* ro_m =
          reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(norm_out) + (r * (2 * w)) + w);
#pragma unroll
      for (int it = 0; it < kVpt; ++it) {
        const int c = tid + (it * 256);
        if (c < w4) {
          const float4 xv = x_reg[it];
          const float4 mv = m_reg[it];
          ro_x[c] = PackBf16x4(xv.x * inv_x, xv.y * inv_x, xv.z * inv_x, xv.w * inv_x);
          ro_m[c] = PackBf16x4(mv.x * inv_m, mv.y * inv_m, mv.z * inv_m, mv.w * inv_m);
        }
      }
    } else {
      auto* ro_x = reinterpret_cast<float4*>(static_cast<float*>(norm_out) + (r * (2 * w)));
      auto* ro_m = reinterpret_cast<float4*>(static_cast<float*>(norm_out) + (r * (2 * w)) + w);
#pragma unroll
      for (int it = 0; it < kVpt; ++it) {
        const int c = tid + (it * 256);
        if (c < w4) {
          const float4 xv = x_reg[it];
          const float4 mv = m_reg[it];
          ro_x[c] = make_float4(xv.x * inv_x, xv.y * inv_x, xv.z * inv_x, xv.w * inv_x);
          ro_m[c] = make_float4(mv.x * inv_m, mv.y * inv_m, mv.z * inv_m, mv.w * inv_m);
        }
      }
    }
  } else {
    // Generic scalar/large-W fallback (kVpt == 0).
    for (int i = 0; i < total_n; ++i) {
      const float* ei =
          i < n_entries ? row_entries + static_cast<std::int64_t>(i) * e_s1 : row_partial;
      float ss = 0.0f;
      float dot0 = 0.0f;
      for (std::int64_t c = tid; c < w; c += 256) {
        const float ev = ei[c];
        ss += ev * ev;
        dot0 += ev * queries[c];
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      const float d = WarpSum32(dot0);
      if (lane == 0) warp_dot[warp][0][i] = d;
    }
    __syncthreads();

    if (warp == 0) {
      float inv_rms_lane = 0.0f;
      if (lane < total_n) {
        float total_ss = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
        inv_rms_lane = rsqrtf(total_ss * inv_w + mix_eps);
      }
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_dot += warp_dot[wp][0][lane];
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float mx = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
      const float ex = lane < total_n ? expf(sc - mx) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        w_eff[0][lane] = (ex / sum) * inv_rms_lane;
      }
    }
    __syncthreads();

    float x_ss = 0.0f;
    float m_ss = 0.0f;
    for (std::int64_t c = tid; c < w; c += 256) {
      float acc = 0.0f;
      for (int i = 0; i < total_n; ++i) {
        const float ev =
            i < n_entries ? row_entries[static_cast<std::int64_t>(i) * e_s1 + c] : row_partial[c];
        acc += w_eff[0][i] * ev;
      }
      row_mix[c] = acc;
      m_ss += acc * acc;
      const float xv = row_x[c];
      x_ss += xv * xv;
    }
    x_ss = WarpSum32(x_ss);
    m_ss = WarpSum32(m_ss);
    if (lane == 0) {
      warp_ss[warp][0] = x_ss;
      warp_ss[warp][1] = m_ss;
    }
    __syncthreads();

    float total_x = 0.0f;
    float total_m = 0.0f;
#pragma unroll
    for (int wp = 0; wp < 8; ++wp) {
      total_x += warp_ss[wp][0];
      total_m += warp_ss[wp][1];
    }
    const float inv_x = rsqrtf(total_x * inv_w + dual_eps);
    const float inv_m = rsqrtf(total_m * inv_w + dual_eps);
    for (std::int64_t c = tid; c < w; c += 256) {
      const float vx = row_x[c] * inv_x;
      const float vm = row_mix[c] * inv_m;
      if constexpr (kBf16Out) {
        auto* ro = static_cast<__nv_bfloat16*>(norm_out) + (r * (2 * w));
        ro[c] = __float2bfloat16_rn(vx);
        ro[w + c] = __float2bfloat16_rn(vm);
      } else {
        auto* ro = static_cast<float*>(norm_out) + (r * (2 * w));
        ro[c] = vx;
        ro[w + c] = vm;
      }
    }
  }
}

template <bool kBf16Out, int kVpt>
__global__ void __launch_bounds__(256)
    DualRmsNormConcatVec256Kernel(const float* a, const float* b, void* __restrict__ out, int w,
                                  float eps) {
  ggml_cuda_pdl_lc();
  __shared__ float warp_s[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const int side = static_cast<int>(blockIdx.y);
  const int w4 = w >> 2;
  const auto* src4 = reinterpret_cast<const float4*>((side == 0 ? a : b) + (r * w));

  ggml_cuda_pdl_sync();

  float4 x_reg[kVpt];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < kVpt; ++i) {
    const int c = tid + (i * 256);
    if (c < w4) {
      const float4 x = src4[c];
      x_reg[i] = x;
      ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
  }
  ss = WarpSum32(ss);
  if (lane == 0) {
    warp_s[warp] = ss;
  }
  __syncthreads();

  float total = 0.0f;
#pragma unroll
  for (int wp = 0; wp < 8; ++wp) {
    total += warp_s[wp];
  }
  const float inv = rsqrtf(total * (1.0f / static_cast<float>(w)) + eps);

  if constexpr (kBf16Out) {
    auto* ro2 =
        reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + (r * (2 * w)) + (side * w));
#pragma unroll
    for (int i = 0; i < kVpt; ++i) {
      const int c = tid + (i * 256);
      if (c < w4) {
        const float4 x = x_reg[i];
        ro2[c] = PackBf16x4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
      }
    }
  } else {
    auto* ro4 = reinterpret_cast<float4*>(static_cast<float*>(out) + (r * (2 * w)) + (side * w));
#pragma unroll
    for (int i = 0; i < kVpt; ++i) {
      const int c = tid + (i * 256);
      if (c < w4) {
        const float4 x = x_reg[i];
        ro4[c] = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
      }
    }
  }
}

template <bool kBf16Out>
__global__ void __launch_bounds__(256)
    DualRmsNormConcatKernel(const float* a, const float* b, void* __restrict__ out, int w,
                            float eps) {
  ggml_cuda_pdl_lc();
  __shared__ float warp_s[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const int side = static_cast<int>(blockIdx.y);
  const float* rs = (side == 0 ? a : b) + (r * w);
  const bool vec4 = ((w & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(rs) & 15U) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(out) & (kBf16Out ? 7U : 15U)) == 0);
  const int w4 = w >> 2;

  ggml_cuda_pdl_sync();

  float ss = 0.0f;
  if (vec4) {
    const auto* rs4 = reinterpret_cast<const float4*>(rs);
    for (int c = tid; c < w4; c += 256) {
      const float4 x = rs4[c];
      ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
  } else {
    for (int c = tid; c < w; c += 256) {
      const float x = rs[c];
      ss += x * x;
    }
  }
  ss = WarpSum32(ss);
  if (lane == 0) {
    warp_s[warp] = ss;
  }
  __syncthreads();

  float total = 0.0f;
#pragma unroll
  for (int wp = 0; wp < 8; ++wp) {
    total += warp_s[wp];
  }
  const float inv = rsqrtf(total * (1.0f / static_cast<float>(w)) + eps);

  if (vec4) {
    const auto* rs4 = reinterpret_cast<const float4*>(rs);
    if constexpr (kBf16Out) {
      auto* ro2 =
          reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + (r * (2 * w)) + (side * w));
      for (int c = tid; c < w4; c += 256) {
        const float4 x = rs4[c];
        ro2[c] = PackBf16x4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
      }
    } else {
      auto* ro4 = reinterpret_cast<float4*>(static_cast<float*>(out) + (r * (2 * w)) + (side * w));
      for (int c = tid; c < w4; c += 256) {
        const float4 x = rs4[c];
        ro4[c] = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
      }
    }
  } else {
    if constexpr (kBf16Out) {
      auto* ro = static_cast<__nv_bfloat16*>(out) + (r * (2 * w)) + (side * w);
      for (int c = tid; c < w; c += 256) {
        ro[c] = __float2bfloat16_rn(rs[c] * inv);
      }
    } else {
      auto* ro = static_cast<float*>(out) + (r * (2 * w)) + (side * w);
      for (int c = tid; c < w; c += 256) {
        ro[c] = rs[c] * inv;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
    TanhGateMixVec4Kernel(const float4* x, const float4* m, const float4* f, const float4* g,
                          float4* __restrict__ out, std::int64_t n4) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) {
    return;
  }
  const float4 xv = x[i];
  const float4 mv = m[i];
  const float4 fv = f[i];
  const float4 gv = g[i];
  out[i] = make_float4((xv.x - tanhf(fv.x) * xv.x) + tanhf(gv.x) * mv.x,
                       (xv.y - tanhf(fv.y) * xv.y) + tanhf(gv.y) * mv.y,
                       (xv.z - tanhf(fv.z) * xv.z) + tanhf(gv.z) * mv.z,
                       (xv.w - tanhf(fv.w) * xv.w) + tanhf(gv.w) * mv.w);
}

__global__ void __launch_bounds__(256)
    TanhGateMixScalarKernel(const float* x, const float* m, const float* f, const float* g,
                            float* __restrict__ out, std::int64_t n) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float xv = x[i];
  const float mv = m[i];
  const float fv = f[i];
  const float gv = g[i];
  out[i] = (xv - tanhf(fv) * xv) + tanhf(gv) * mv;
}

__device__ __forceinline__ uint4 LoadNoAllocEvictFirst128(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  std::uint64_t policy = 0ULL;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  uint4 out;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr), "l"(policy));
  return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 out;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr));
  return out;
#else
  return __ldg(ptr);
#endif
}

template <typename WeightT, int kRows>
__global__ void __launch_bounds__(256)
    DualGateProjTanhMixK64Kernel(const float* x, const float* m, const float* down,
                                 const WeightT* forget_w, const WeightT* gain_w,
                                 float* __restrict__ out, int width) {
  ggml_cuda_pdl_lc();
  const int tid = static_cast<int>(threadIdx.x);
  const int row = (static_cast<int>(blockIdx.x) * 32) + (tid >> 3);
  const int lane = tid & 7;
  const bool active = row < width;
  const int safe_row = active ? row : (width - 1);
  const std::int64_t row_off = static_cast<std::int64_t>(safe_row) * 64;
  const auto* fw8 = reinterpret_cast<const uint4*>(forget_w + row_off);
  const auto* gw8 = reinterpret_cast<const uint4*>(gain_w + row_off);

  // Overlap static weight L2 prefetch with the preceding kernel before PDL sync
  // without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (active && lane == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(fw8));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gw8));
  }

  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  uint4 fu = make_uint4(0U, 0U, 0U, 0U);
  uint4 gu = make_uint4(0U, 0U, 0U, 0U);
  if (active) {
    fu = LoadNoAllocEvictFirst128(fw8 + lane);
    gu = LoadNoAllocEvictFirst128(gw8 + lane);
  }

  float f_sum[kRows];
  float g_sum[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    f_sum[r] = 0.0f;
    g_sum[r] = 0.0f;
  }

  if (active) {
    const auto unpack = [](unsigned int bits, float& lo, float& hi) {
      if constexpr (std::is_same_v<WeightT, nv_bfloat16>) {
        const nv_bfloat162 v = *reinterpret_cast<const nv_bfloat162*>(&bits);
        const float2 f2 = __bfloat1622float2(v);
        lo = f2.x;
        hi = f2.y;
      } else {
        const half2 v = *reinterpret_cast<const half2*>(&bits);
        const float2 f2 = __half22float2(v);
        lo = f2.x;
        hi = f2.y;
      }
    };
    float f0, f1, f2, f3, f4, f5, f6, f7;
    float g0, g1, g2, g3, g4, g5, g6, g7;
    unpack(fu.x, f0, f1);
    unpack(fu.y, f2, f3);
    unpack(fu.z, f4, f5);
    unpack(fu.w, f6, f7);
    unpack(gu.x, g0, g1);
    unpack(gu.y, g2, g3);
    unpack(gu.z, g4, g5);
    unpack(gu.w, g6, g7);
    const int base = lane << 3;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float4 d0 = *reinterpret_cast<const float4*>(down + (r * 64) + base);
      const float4 d1 = *reinterpret_cast<const float4*>(down + (r * 64) + base + 4);
      f_sum[r] = fmaf(f0, d0.x, fmaf(f1, d0.y, fmaf(f2, d0.z, fmaf(f3, d0.w, f_sum[r]))));
      f_sum[r] = fmaf(f4, d1.x, fmaf(f5, d1.y, fmaf(f6, d1.z, fmaf(f7, d1.w, f_sum[r]))));
      g_sum[r] = fmaf(g0, d0.x, fmaf(g1, d0.y, fmaf(g2, d0.z, fmaf(g3, d0.w, g_sum[r]))));
      g_sum[r] = fmaf(g4, d1.x, fmaf(g5, d1.y, fmaf(g6, d1.z, fmaf(g7, d1.w, g_sum[r]))));
    }
  }

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float fv = f_sum[r];
    float gv = g_sum[r];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      fv += __shfl_xor_sync(0xffffffffU, fv, off);
      gv += __shfl_xor_sync(0xffffffffU, gv, off);
    }
    if (active && lane == 0) {
      const std::int64_t idx = (static_cast<std::int64_t>(r) * width) + row;
      const float xv = x[idx];
      const float mv = m[idx];
      out[idx] = (xv - tanhf(fv) * xv) + tanhf(gv) * mv;
    }
  }
}

template <typename WeightT, int kRows>
__global__ void __launch_bounds__(256)
    DualGateProjTanhMixKernel(const float* x, const float* m, const float* down,
                              const WeightT* forget_w, const WeightT* gain_w,
                              float* __restrict__ out, int width, int k) {
  ggml_cuda_pdl_lc();
  extern __shared__ float s_down[];
  const int tid = static_cast<int>(threadIdx.x);
  const int row = (static_cast<int>(blockIdx.x) * 32) + (tid >> 3);
  const int lane = tid & 7;
  const bool active = row < width;
  const int safe_row = active ? row : (width - 1);
  const std::int64_t row_off = static_cast<std::int64_t>(safe_row) * k;

#if __CUDA_ARCH__ >= 900
  if (active) {
    if constexpr (std::is_same_v<WeightT, float>) {
      if ((lane * 4) < k) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(forget_w + row_off + (lane * 4)));
        asm volatile("prefetch.global.L2 [%0];" : : "l"(gain_w + row_off + (lane * 4)));
      }
    } else {
      if ((lane * 8) < k) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(forget_w + row_off + (lane * 8)));
        asm volatile("prefetch.global.L2 [%0];" : : "l"(gain_w + row_off + (lane * 8)));
      }
    }
  }
#endif

  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  const int total_down = kRows * k;
  for (int i = tid; i < total_down; i += 256) {
    s_down[i] = down[i];
  }
  __syncthreads();

  float f_sum[kRows];
  float g_sum[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    f_sum[r] = 0.0f;
    g_sum[r] = 0.0f;
  }

  if (active) {
    if constexpr (std::is_same_v<WeightT, float>) {
      const auto* fw4 = reinterpret_cast<const float4*>(forget_w + row_off);
      const auto* gw4 = reinterpret_cast<const float4*>(gain_w + row_off);
      const int k4 = k >> 2;
      for (int c4 = lane; c4 < k4; c4 += 8) {
        const float4 fv = fw4[c4];
        const float4 gv = gw4[c4];
        const int base = c4 << 2;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const float4 dv = *reinterpret_cast<const float4*>(s_down + (r * k) + base);
          f_sum[r] =
              fmaf(fv.x, dv.x, fmaf(fv.y, dv.y, fmaf(fv.z, dv.z, fmaf(fv.w, dv.w, f_sum[r]))));
          g_sum[r] =
              fmaf(gv.x, dv.x, fmaf(gv.y, dv.y, fmaf(gv.z, dv.z, fmaf(gv.w, dv.w, g_sum[r]))));
        }
      }
    } else {
      const auto* fw8 = reinterpret_cast<const uint4*>(forget_w + row_off);
      const auto* gw8 = reinterpret_cast<const uint4*>(gain_w + row_off);
      const int k8 = k >> 3;
      const auto unpack = [](unsigned int bits, float& lo, float& hi) {
        if constexpr (std::is_same_v<WeightT, nv_bfloat16>) {
          const nv_bfloat162 v = *reinterpret_cast<const nv_bfloat162*>(&bits);
          const float2 f2 = __bfloat1622float2(v);
          lo = f2.x;
          hi = f2.y;
        } else {
          const half2 v = *reinterpret_cast<const half2*>(&bits);
          const float2 f2 = __half22float2(v);
          lo = f2.x;
          hi = f2.y;
        }
      };
      for (int c8 = lane; c8 < k8; c8 += 8) {
        const uint4 fu = fw8[c8];
        const uint4 gu = gw8[c8];
        const int base = c8 << 3;
        float f0, f1, f2, f3, f4, f5, f6, f7;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        unpack(fu.x, f0, f1);
        unpack(fu.y, f2, f3);
        unpack(fu.z, f4, f5);
        unpack(fu.w, f6, f7);
        unpack(gu.x, g0, g1);
        unpack(gu.y, g2, g3);
        unpack(gu.z, g4, g5);
        unpack(gu.w, g6, g7);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const float4 d0 = *reinterpret_cast<const float4*>(s_down + (r * k) + base);
          const float4 d1 = *reinterpret_cast<const float4*>(s_down + (r * k) + base + 4);
          f_sum[r] = fmaf(f0, d0.x, fmaf(f1, d0.y, fmaf(f2, d0.z, fmaf(f3, d0.w, f_sum[r]))));
          f_sum[r] = fmaf(f4, d1.x, fmaf(f5, d1.y, fmaf(f6, d1.z, fmaf(f7, d1.w, f_sum[r]))));
          g_sum[r] = fmaf(g0, d0.x, fmaf(g1, d0.y, fmaf(g2, d0.z, fmaf(g3, d0.w, g_sum[r]))));
          g_sum[r] = fmaf(g4, d1.x, fmaf(g5, d1.y, fmaf(g6, d1.z, fmaf(g7, d1.w, g_sum[r]))));
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float fv = f_sum[r];
    float gv = g_sum[r];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      fv += __shfl_xor_sync(0xffffffffU, fv, off);
      gv += __shfl_xor_sync(0xffffffffU, gv, off);
    }
    if (active && lane == 0) {
      const std::int64_t idx = (static_cast<std::int64_t>(r) * width) + row;
      const float xv = x[idx];
      const float mv = m[idx];
      out[idx] = (xv - tanhf(fv) * xv) + tanhf(gv) * mv;
    }
  }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ std::uint32_t DualGateSmem32(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void DualGateLdsm4(std::uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(DualGateSmem32(p)));
}

__device__ __forceinline__ void DualGateMma16x8x16Bf16(float (&c)[4], const std::uint32_t (&a)[4],
                                                       std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void DualGateSplitTripleBf16(float x0, float x1, std::uint32_t& hi,
                                                        std::uint32_t& mid, std::uint32_t& lo) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
  const float2 hf = __bfloat1622float2(h);
  const float r0 = x0 - hf.x;
  const float r1 = x1 - hf.y;
  const __nv_bfloat162 m = __floats2bfloat162_rn(r0, r1);
  const float2 mf = __bfloat1622float2(m);
  const __nv_bfloat162 l = __floats2bfloat162_rn(r0 - mf.x, r1 - mf.y);
  std::memcpy(&hi, &h, sizeof(hi));
  std::memcpy(&mid, &m, sizeof(mid));
  std::memcpy(&lo, &l, sizeof(lo));
}
#endif

// Tensor Core MMA prefill kernel (rows > 4, BF16 weights only, k % 16 == 0) for
// DualGateProjTanhMix: 64x64 tile, BK=32, 3-term (hi+mid+lo) BF16 split of F32
// `down` (full 24-bit mantissa accuracy against exact BF16 weights, no F16
// overflow) plus exact IEEE tanhf epilogue.
__global__ void __launch_bounds__(256, 2)
    DualGateProjTanhMixMmaKernel(const float* x, const float* m, const float* down,
                                 const nv_bfloat16* forget_w, const nv_bfloat16* gain_w,
                                 float* __restrict__ out, int width, int rows, int k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  constexpr int kBk = 32;
  constexpr int kSmemStride = kBk + 8;  // 40 elements = 80 bytes (16B aligned, bank-conflict free)
  __shared__ nv_bfloat16 s_down_hi[64][kSmemStride];
  __shared__ nv_bfloat16 s_down_mid[64][kSmemStride];
  __shared__ nv_bfloat16 s_down_lo[64][kSmemStride];
  __shared__ nv_bfloat16 s_fw[64][kSmemStride];
  __shared__ nv_bfloat16 s_gw[64][kSmemStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;  // 0..3 -> 16 rows each
  const int warp_n = warp & 1;   // 0..1 -> 32 cols each
  const int w_base = static_cast<int>(blockIdx.x) * 64;
  const int r_base = static_cast<int>(blockIdx.y) * 64;

  const int load_row = tid >> 2;      // 0..63
  const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24

  float f_acc[4][4];
  float g_acc[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      f_acc[n][j] = 0.0f;
      g_acc[n][j] = 0.0f;
    }
  }

  const int a_row = lane & 15;
  const int a_col = (lane >> 4) << 3;
  const int b_row = ((lane >> 4) << 3) + (lane & 7);
  const int b_col = ((lane >> 3) & 1) << 3;

  for (int k0 = 0; k0 < k; k0 += kBk) {
    const int c_abs = k0 + load_c;
    const bool c_in = c_abs < k;  // k % 16 == 0 guarantees c_abs + 7 < k when c_in

    const int r = r_base + load_row;
    uint4 d_hi = make_uint4(0U, 0U, 0U, 0U);
    uint4 d_mid = make_uint4(0U, 0U, 0U, 0U);
    uint4 d_lo = make_uint4(0U, 0U, 0U, 0U);
    if (r < rows && c_in) {
      const float* dp = down + (static_cast<std::int64_t>(r) * k) + c_abs;
      const float4 dv0 = *reinterpret_cast<const float4*>(dp);
      const float4 dv1 = *reinterpret_cast<const float4*>(dp + 4);
      DualGateSplitTripleBf16(dv0.x, dv0.y, d_hi.x, d_mid.x, d_lo.x);
      DualGateSplitTripleBf16(dv0.z, dv0.w, d_hi.y, d_mid.y, d_lo.y);
      DualGateSplitTripleBf16(dv1.x, dv1.y, d_hi.z, d_mid.z, d_lo.z);
      DualGateSplitTripleBf16(dv1.z, dv1.w, d_hi.w, d_mid.w, d_lo.w);
    }
    *reinterpret_cast<uint4*>(&s_down_hi[load_row][load_c]) = d_hi;
    *reinterpret_cast<uint4*>(&s_down_mid[load_row][load_c]) = d_mid;
    *reinterpret_cast<uint4*>(&s_down_lo[load_row][load_c]) = d_lo;

    const int w = w_base + load_row;
    uint4 fw_v = make_uint4(0U, 0U, 0U, 0U);
    uint4 gw_v = make_uint4(0U, 0U, 0U, 0U);
    if (w < width && c_in) {
      const std::int64_t w_off = (static_cast<std::int64_t>(w) * k) + c_abs;
      fw_v = *reinterpret_cast<const uint4*>(forget_w + w_off);
      gw_v = *reinterpret_cast<const uint4*>(gain_w + w_off);
    }
    *reinterpret_cast<uint4*>(&s_fw[load_row][load_c]) = fw_v;
    *reinterpret_cast<uint4*>(&s_gw[load_row][load_c]) = gw_v;

    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < kBk; kk += 16) {
      std::uint32_t a_hi[4];
      std::uint32_t a_mid[4];
      std::uint32_t a_lo[4];
      DualGateLdsm4(a_hi, &s_down_hi[(warp_m * 16) + a_row][kk + a_col]);
      DualGateLdsm4(a_mid, &s_down_mid[(warp_m * 16) + a_row][kk + a_col]);
      DualGateLdsm4(a_lo, &s_down_lo[(warp_m * 16) + a_row][kk + a_col]);

#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int n_off = (warp_n * 32) + (np * 16);
        std::uint32_t bf[4];
        std::uint32_t bg[4];
        DualGateLdsm4(bf, &s_fw[n_off + b_row][kk + b_col]);
        DualGateLdsm4(bg, &s_gw[n_off + b_row][kk + b_col]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 0], a_lo, bf[0], bf[1]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 0], a_mid, bf[0], bf[1]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 0], a_hi, bf[0], bf[1]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 1], a_lo, bf[2], bf[3]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 1], a_mid, bf[2], bf[3]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 1], a_hi, bf[2], bf[3]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 0], a_lo, bg[0], bg[1]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 0], a_mid, bg[0], bg[1]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 0], a_hi, bg[0], bg[1]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 1], a_lo, bg[2], bg[3]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 1], a_mid, bg[2], bg[3]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 1], a_hi, bg[2], bg[3]);
      }
    }
    __syncthreads();
  }

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = r_base + (warp_m * 16) + gid;
  const int r1 = r0 + 8;
  const bool vec2_ok =
      ((width & 1) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(m) |
         reinterpret_cast<std::uintptr_t>(out)) &
        7U) == 0U);
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int col = w_base + (warp_n * 32) + (n * 8) + (tid4 * 2);
    if (col >= width) continue;
    if (r0 < rows) {
      const std::int64_t idx = (static_cast<std::int64_t>(r0) * width) + col;
      if (vec2_ok && (col + 1) < width) {
        const float2 xv = *reinterpret_cast<const float2*>(x + idx);
        const float2 mv = *reinterpret_cast<const float2*>(m + idx);
        const float2 ov =
            make_float2((xv.x - tanhf(f_acc[n][0]) * xv.x) + tanhf(g_acc[n][0]) * mv.x,
                        (xv.y - tanhf(f_acc[n][1]) * xv.y) + tanhf(g_acc[n][1]) * mv.y);
        *reinterpret_cast<float2*>(out + idx) = ov;
      } else {
        out[idx] = (x[idx] - tanhf(f_acc[n][0]) * x[idx]) + tanhf(g_acc[n][0]) * m[idx];
        if (col + 1 < width) {
          out[idx + 1] =
              (x[idx + 1] - tanhf(f_acc[n][1]) * x[idx + 1]) + tanhf(g_acc[n][1]) * m[idx + 1];
        }
      }
    }
    if (r1 < rows) {
      const std::int64_t idx = (static_cast<std::int64_t>(r1) * width) + col;
      if (vec2_ok && (col + 1) < width) {
        const float2 xv = *reinterpret_cast<const float2*>(x + idx);
        const float2 mv = *reinterpret_cast<const float2*>(m + idx);
        const float2 ov =
            make_float2((xv.x - tanhf(f_acc[n][2]) * xv.x) + tanhf(g_acc[n][2]) * mv.x,
                        (xv.y - tanhf(f_acc[n][3]) * xv.y) + tanhf(g_acc[n][3]) * mv.y);
        *reinterpret_cast<float2*>(out + idx) = ov;
      } else {
        out[idx] = (x[idx] - tanhf(f_acc[n][2]) * x[idx]) + tanhf(g_acc[n][2]) * m[idx];
        if (col + 1 < width) {
          out[idx + 1] =
              (x[idx + 1] - tanhf(f_acc[n][3]) * x[idx + 1]) + tanhf(g_acc[n][3]) * m[idx + 1];
        }
      }
    }
  }
#else
  (void)x;
  (void)m;
  (void)down;
  (void)forget_w;
  (void)gain_w;
  (void)out;
  (void)width;
  (void)rows;
  (void)k;
  __trap();
#endif
}

// Tiled prefill kernel (rows > 4) for DualGateProjTanhMix: eliminates
// materializing [width, rows] F32 forget_raw / gain_raw intermediates in DRAM
// by fusing forget_w @ down, gain_w @ down, and (1 - tanh(f)) * x + tanh(g) * m
// into a single 64x64 tiled pass.
template <typename WeightT>
__global__ void __launch_bounds__(256)
    DualGateProjTanhMixTiledKernel(const float* x, const float* m, const float* down,
                                   const WeightT* forget_w, const WeightT* gain_w,
                                   float* __restrict__ out, int width, int rows, int k) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  // Transposed tiles [BK=16][64 + 4] (stride 68 = multiple of 4 floats = 16B) so
  // the inner loop issues 128-bit LDS.128 loads with zero bank conflicts.
  constexpr int kTileStride = 64 + 4;
  __shared__ float s_down[16][kTileStride];
  __shared__ float s_fw[16][kTileStride];
  __shared__ float s_gw[16][kTileStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int w_base = static_cast<int>(blockIdx.x) * 64;
  const int r_base = static_cast<int>(blockIdx.y) * 64;
  const int ty = tid >> 4;  // 0..15 -> 4 rows
  const int tx = tid & 15;  // 0..15 -> 4 contiguous width elements

  const int load_row = tid >> 2;      // 0..63
  const int load_c = (tid & 3) << 2;  // 0, 4, 8, 12
  const bool down_vec4 = (reinterpret_cast<std::uintptr_t>(down) & 15U) == 0;

  float f_acc[4][4];
  float g_acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      f_acc[i][j] = 0.0f;
      g_acc[i][j] = 0.0f;
    }
  }

  for (int k0 = 0; k0 < k; k0 += 16) {
    const int c_abs = k0 + load_c;
    const bool c_in = c_abs < k;  // k % 8 == 0 guarantees c_abs + 3 < k when c_in

    const int r = r_base + load_row;
    float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (r < rows && c_in) {
      const float* dp = down + (static_cast<std::int64_t>(r) * k) + c_abs;
      if (down_vec4) {
        dv = *reinterpret_cast<const float4*>(dp);
      } else {
        dv = make_float4(dp[0], dp[1], dp[2], dp[3]);
      }
    }
    s_down[load_c + 0][load_row] = dv.x;
    s_down[load_c + 1][load_row] = dv.y;
    s_down[load_c + 2][load_row] = dv.z;
    s_down[load_c + 3][load_row] = dv.w;

    const int w = w_base + load_row;
    float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (w < width && c_in) {
      const std::int64_t w_off = (static_cast<std::int64_t>(w) * k) + c_abs;
      if constexpr (std::is_same_v<WeightT, float>) {
        fv = *reinterpret_cast<const float4*>(forget_w + w_off);
        gv = *reinterpret_cast<const float4*>(gain_w + w_off);
      } else if constexpr (std::is_same_v<WeightT, nv_bfloat16>) {
        const uint2 fu = *reinterpret_cast<const uint2*>(forget_w + w_off);
        const uint2 gu = *reinterpret_cast<const uint2*>(gain_w + w_off);
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&fu.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&fu.y));
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&gu.x));
        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&gu.y));
        fv = make_float4(f01.x, f01.y, f23.x, f23.y);
        gv = make_float4(g01.x, g01.y, g23.x, g23.y);
      } else {
        const uint2 fu = *reinterpret_cast<const uint2*>(forget_w + w_off);
        const uint2 gu = *reinterpret_cast<const uint2*>(gain_w + w_off);
        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&fu.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&fu.y));
        const float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gu.x));
        const float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gu.y));
        fv = make_float4(f01.x, f01.y, f23.x, f23.y);
        gv = make_float4(g01.x, g01.y, g23.x, g23.y);
      }
    }
    s_fw[load_c + 0][load_row] = fv.x;
    s_fw[load_c + 1][load_row] = fv.y;
    s_fw[load_c + 2][load_row] = fv.z;
    s_fw[load_c + 3][load_row] = fv.w;
    s_gw[load_c + 0][load_row] = gv.x;
    s_gw[load_c + 1][load_row] = gv.y;
    s_gw[load_c + 2][load_row] = gv.z;
    s_gw[load_c + 3][load_row] = gv.w;

    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      const float4 dr = *reinterpret_cast<const float4*>(&s_down[kk][ty << 2]);
      const float4 fr = *reinterpret_cast<const float4*>(&s_fw[kk][tx << 2]);
      const float4 gr = *reinterpret_cast<const float4*>(&s_gw[kk][tx << 2]);
      const float d_arr[4] = {dr.x, dr.y, dr.z, dr.w};
      const float f_arr[4] = {fr.x, fr.y, fr.z, fr.w};
      const float g_arr[4] = {gr.x, gr.y, gr.z, gr.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          f_acc[i][j] = fmaf(d_arr[i], f_arr[j], f_acc[i][j]);
          g_acc[i][j] = fmaf(d_arr[i], g_arr[j], g_acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  const int w0 = w_base + (tx << 2);
  const bool vec4_ok =
      ((width & 3) == 0) && ((w0 + 3) < width) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(m) |
         reinterpret_cast<std::uintptr_t>(out)) &
        15U) == 0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r_base + (ty << 2) + i;
    if (r >= rows) continue;
    const std::int64_t row_off = static_cast<std::int64_t>(r) * width;
    if (vec4_ok) {
      const std::int64_t idx = row_off + w0;
      const float4 xv = *reinterpret_cast<const float4*>(x + idx);
      const float4 mv = *reinterpret_cast<const float4*>(m + idx);
      const float4 ov = make_float4((xv.x - tanhf(f_acc[i][0]) * xv.x) + tanhf(g_acc[i][0]) * mv.x,
                                    (xv.y - tanhf(f_acc[i][1]) * xv.y) + tanhf(g_acc[i][1]) * mv.y,
                                    (xv.z - tanhf(f_acc[i][2]) * xv.z) + tanhf(g_acc[i][2]) * mv.z,
                                    (xv.w - tanhf(f_acc[i][3]) * xv.w) + tanhf(g_acc[i][3]) * mv.w);
      *reinterpret_cast<float4*>(out + idx) = ov;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int w = w0 + j;
        if (w < width) {
          const std::int64_t idx = row_off + w;
          const float xv = x[idx];
          const float mv = m[idx];
          out[idx] = (xv - tanhf(f_acc[i][j]) * xv) + tanhf(g_acc[i][j]) * mv;
        }
      }
    }
  }
}

template <bool kMultiQ>
bool BlockMixOptInSmem(int device, std::size_t need_smem) {
  static std::array<std::atomic<std::size_t>, 64> configured{};
  static std::mutex mu;
  if (device < 0 || device >= 64) return false;
  const auto idx = static_cast<std::size_t>(device);
  if (configured[idx].load(std::memory_order_acquire) >= need_smem) return true;
  std::lock_guard<std::mutex> lock(mu);
  if (configured[idx].load(std::memory_order_relaxed) >= need_smem) return true;
  if (cudaFuncSetAttribute(BlockMixKernel<kMultiQ>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(need_smem)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  configured[idx].store(need_smem, std::memory_order_release);
  return true;
}

bool BlockMixClusterPdlSupported(int device) {
  if (device < 0 || device >= 64) return false;
  static std::array<std::atomic<int>, 64> cache{};
  const int cached = cache[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
  if (cached != 0) return cached == 2;
  bool ok = false;
  if (::llmp::kernels::device::HasFeatures(device, execution::kClusters)) {
    cudaFuncAttributes attr{};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kBlockMixCluster);
    config.blockDim = dim3(kBlockMixClusterThreads);
    cudaLaunchAttribute cluster_attr{};
    cluster_attr.id = cudaLaunchAttributeClusterDimension;
    cluster_attr.val.clusterDim = {kBlockMixCluster, 1, 1};
    config.attrs = &cluster_attr;
    config.numAttrs = 1;
    int active = 0;
    const cudaError_t queried =
        cudaOccupancyMaxActiveClusters(&active, BlockMixClusterKernel, &config);
    if (queried != cudaSuccess) {
      (void)cudaGetLastError();
    } else if (active > 0) {
      const cudaError_t attr_err = cudaFuncGetAttributes(&attr, BlockMixClusterKernel);
      if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
      } else {
        ok = attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
      }
    }
  }
  cache[static_cast<std::size_t>(device)].store(ok ? 2 : 1, std::memory_order_relaxed);
  return ok;
}

}  // namespace

std::expected<void, KernelFailure> RunBlockMix(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckBlockMix(node); !checked) return checked;
  const int device = launch.device();
  const auto& dev_info = ggml_cuda_info().devices[device];
  const std::size_t max_smem = dev_info.smpb;
  const std::size_t max_smem_optin = dev_info.smpbo;
  return launch.Run(
      base::Bytes(0), [node, device, max_smem, max_smem_optin](ggml_backend_cuda_context& context) {
        const bool cluster_ok = BlockMixClusterPdlSupported(device);
        const ggml_tensor* entries = node->src[0];
        const ggml_tensor* queries = node->src[1];
        const ggml_tensor* partial = node->src[2];
        const int w = static_cast<int>(entries->ne[0]);
        const int n_entries = static_cast<int>(entries->ne[1]);
        const int total_n = n_entries + (partial != nullptr ? 1 : 0);
        const int rows = static_cast<int>(entries->ne[2]);
        const int q = static_cast<int>(queries->ne[1]);
        const float eps = LlmpOpFloat(node, 0);
        const std::int64_t e_s1 = static_cast<std::int64_t>(entries->nb[1] / sizeof(float));
        const std::int64_t e_s2 = static_cast<std::int64_t>(entries->nb[2] / sizeof(float));
        const std::uintptr_t align_mask =
            reinterpret_cast<std::uintptr_t>(entries->data) |
            reinterpret_cast<std::uintptr_t>(queries->data) |
            reinterpret_cast<std::uintptr_t>(node->data) |
            (partial != nullptr ? reinterpret_cast<std::uintptr_t>(partial->data) : 0U);
        const bool vec4 =
            ((w & 3) == 0) && ((e_s1 & 3) == 0) && ((e_s2 & 3) == 0) && ((align_mask & 15U) == 0);
        const int w4 = w >> 2;
        const int cluster_iters = (w4 + 255) >> 8;
        const std::size_t cluster_smem =
            static_cast<std::size_t>(total_n) * static_cast<std::size_t>(cluster_iters) *
            static_cast<std::size_t>(kBlockMixClusterThreads) * sizeof(float4);
        if (cluster_ok && vec4 && rows <= 4 && w4 >= 256 &&
            (cluster_smem + sizeof(BlockMixClusterSmem)) <= max_smem) {
          cudaLaunchConfig_t config{};
          config.gridDim = dim3(static_cast<unsigned>(rows) * kBlockMixCluster);
          config.blockDim = dim3(kBlockMixClusterThreads);
          config.dynamicSmemBytes = cluster_smem;
          config.stream = context.stream();
          cudaLaunchAttribute attrs[2]{};
          attrs[0].id = cudaLaunchAttributeClusterDimension;
          attrs[0].val.clusterDim = {kBlockMixCluster, 1, 1};
          unsigned num_attrs = 1;
#if defined(GGML_CUDA_USE_PDL)
          if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void*>(BlockMixClusterKernel))) {
            attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
            ++num_attrs;
          }
#endif
          config.attrs = attrs;
          config.numAttrs = num_attrs;
          const bool preload_queries = IsStaticWeightTensor(queries);
          CUDA_CHECK(cudaLaunchKernelEx(
              &config, BlockMixClusterKernel, static_cast<const float*>(entries->data),
              static_cast<const float*>(queries->data),
              partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
              static_cast<float*>(node->data), w, n_entries, total_n, q, e_s1, e_s2, eps,
              preload_queries));
          return;
        }
        const std::size_t need_smem =
            static_cast<std::size_t>(total_n) * static_cast<std::size_t>(w) * sizeof(float);
        bool use_smem = false;
        if (vec4 && (need_smem + sizeof(BlockMixStaticSmem)) <= max_smem) {
          use_smem = true;
        } else if (vec4 && (need_smem + sizeof(BlockMixStaticSmem)) <= max_smem_optin) {
          use_smem = q > 1 ? BlockMixOptInSmem<true>(device, need_smem)
                           : BlockMixOptInSmem<false>(device, need_smem);
        }
        const std::size_t smem_bytes = use_smem ? need_smem : 0U;
        const auto lp = ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(rows)), dim3(256),
                                                       smem_bytes, context.stream());
        if (q > 1) {
          ggml_cuda_kernel_launch(
              BlockMixKernel<true>, lp, static_cast<const float*>(entries->data),
              static_cast<const float*>(queries->data),
              partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
              static_cast<float*>(node->data), w, n_entries, total_n, q, e_s1, e_s2, eps, use_smem);
        } else {
          ggml_cuda_kernel_launch(
              BlockMixKernel<false>, lp, static_cast<const float*>(entries->data),
              static_cast<const float*>(queries->data),
              partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
              static_cast<float*>(node->data), w, n_entries, total_n, q, e_s1, e_s2, eps, use_smem);
        }
      });
}

namespace {

template <bool kMultiQ>
bool BlockMixRmsNormOptInSmem(int device, std::size_t need_smem) {
  static std::array<std::atomic<std::size_t>, 64> configured{};
  static std::mutex mu;
  if (device < 0 || device >= 64) return false;
  const auto idx = static_cast<std::size_t>(device);
  if (configured[idx].load(std::memory_order_acquire) >= need_smem) return true;
  std::lock_guard<std::mutex> lock(mu);
  if (configured[idx].load(std::memory_order_relaxed) >= need_smem) return true;
  if (cudaFuncSetAttribute(BlockMixRmsNormKernel<kMultiQ>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(need_smem)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  configured[idx].store(need_smem, std::memory_order_release);
  return true;
}

template <bool kMultiQ>
bool BlockMixRmsNormClusterPdlSupported(int device) {
  if (device < 0 || device >= 64) return false;
  static std::array<std::atomic<int>, 64> cache{};
  const int cached = cache[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
  if (cached != 0) return cached == 2;
  bool ok = false;
  if (::llmp::kernels::device::HasFeatures(device, execution::kClusters)) {
    cudaFuncAttributes attr{};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kBlockMixCluster);
    config.blockDim = dim3(kBlockMixClusterThreads);
    cudaLaunchAttribute cluster_attr{};
    cluster_attr.id = cudaLaunchAttributeClusterDimension;
    cluster_attr.val.clusterDim = {kBlockMixCluster, 1, 1};
    config.attrs = &cluster_attr;
    config.numAttrs = 1;
    int active = 0;
    const cudaError_t queried =
        cudaOccupancyMaxActiveClusters(&active, BlockMixRmsNormClusterKernel<kMultiQ>, &config);
    if (queried != cudaSuccess) {
      (void)cudaGetLastError();
    } else if (active > 0) {
      const cudaError_t attr_err =
          cudaFuncGetAttributes(&attr, BlockMixRmsNormClusterKernel<kMultiQ>);
      if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
      } else {
        ok = attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
      }
    }
  }
  cache[static_cast<std::size_t>(device)].store(ok ? 2 : 1, std::memory_order_relaxed);
  return ok;
}

template <bool kMultiQ>
void LaunchBlockMixRmsNorm(ggml_backend_cuda_context& context, int device, std::size_t max_smem,
                           std::size_t max_smem_optin, const ggml_tensor* mix,
                           const BlockMixNormOutputs& norm, bool emit_mix, bool vec4) {
  const ggml_tensor* entries = mix->src[0];
  const ggml_tensor* queries = mix->src[1];
  const ggml_tensor* partial = mix->src[2];
  const int w = static_cast<int>(entries->ne[0]);
  const int n_entries = static_cast<int>(entries->ne[1]);
  const int total_n = n_entries + (partial != nullptr ? 1 : 0);
  const int rows = static_cast<int>(entries->ne[2]);
  const int q = static_cast<int>(queries->ne[1]);
  const float eps = LlmpOpFloat(mix, 0);
  const std::int64_t e_s1 = static_cast<std::int64_t>(entries->nb[1] / sizeof(float));
  const std::int64_t e_s2 = static_cast<std::int64_t>(entries->nb[2] / sizeof(float));
  float* mix_out = emit_mix ? static_cast<float*>(mix->data) : nullptr;
  const int smem_slots = total_n > q ? total_n : q;
  const int w4 = w >> 2;
  const int cluster_iters = (w4 + 255) >> 8;
  const std::size_t cluster_smem =
      static_cast<std::size_t>(smem_slots) * static_cast<std::size_t>(cluster_iters) *
      static_cast<std::size_t>(kBlockMixClusterThreads) * sizeof(float4);
  if (BlockMixRmsNormClusterPdlSupported<kMultiQ>(device) && vec4 && rows <= 4 && w4 >= 256 &&
      (cluster_smem + sizeof(BlockMixClusterSmem)) <= max_smem) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(rows) * kBlockMixCluster);
    config.blockDim = dim3(kBlockMixClusterThreads);
    config.dynamicSmemBytes = cluster_smem;
    config.stream = context.stream();
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {kBlockMixCluster, 1, 1};
    unsigned num_attrs = 1;
#if defined(GGML_CUDA_USE_PDL)
    if (ggml_cuda_kernel_can_use_pdl(
            reinterpret_cast<const void*>(BlockMixRmsNormClusterKernel<kMultiQ>))) {
      attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
      ++num_attrs;
    }
#endif
    config.attrs = attrs;
    config.numAttrs = num_attrs;
    const bool preload_queries = IsStaticWeightTensor(queries);
    CUDA_CHECK(cudaLaunchKernelEx(
        &config, BlockMixRmsNormClusterKernel<kMultiQ>, static_cast<const float*>(entries->data),
        static_cast<const float*>(queries->data),
        partial != nullptr ? static_cast<const float*>(partial->data) : nullptr, mix_out, norm, w,
        n_entries, total_n, q, e_s1, e_s2, eps, preload_queries));
    return;
  }
  const std::size_t need_smem =
      static_cast<std::size_t>(smem_slots) * static_cast<std::size_t>(w) * sizeof(float);
  bool use_smem = false;
  if (vec4 && (need_smem + sizeof(BlockMixStaticSmem)) <= max_smem) {
    use_smem = true;
  } else if (vec4 && (need_smem + sizeof(BlockMixStaticSmem)) <= max_smem_optin) {
    use_smem = BlockMixRmsNormOptInSmem<kMultiQ>(device, need_smem);
  }
  const std::size_t smem_bytes = use_smem ? need_smem : 0U;
  ggml_cuda_kernel_launch(BlockMixRmsNormKernel<kMultiQ>,
                          ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(rows)),
                                                         dim3(256), smem_bytes, context.stream()),
                          static_cast<const float*>(entries->data),
                          static_cast<const float*>(queries->data),
                          partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
                          mix_out, norm, w, n_entries, total_n, q, e_s1, e_s2, eps, use_smem, vec4);
}

}  // namespace

std::expected<void, KernelFailure> RunBlockMixRmsNorm(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes,
                                                      bool emit_mix, bool emit_f32_with_bf16) {
  std::array<const ggml_tensor*, 13> cnodes{};
  if (nodes.size() > cnodes.size()) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kRejected,
                      .detail = "llmp.block_mix_rms_norm accepts at most 13 nodes"});
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) cnodes[i] = nodes[i];
  if (auto checked =
          CheckBlockMixRmsNorm(std::span<const ggml_tensor* const>(cnodes.data(), nodes.size()),
                               emit_mix, emit_f32_with_bf16);
      !checked) {
    return checked;
  }

  const ggml_tensor* mix = nodes[0];
  const int q = static_cast<int>(mix->ne[1]);
  BlockMixNormOutputs norm{};
  std::size_t idx = 1;
  for (int k = 0; k < q; ++k) {
    ggml_tensor* n_node = nodes[idx++];
    float neps = 0.0f;
    std::memcpy(&neps, n_node->op_params, sizeof(float));
    norm.norm_eps[k] = neps;
    ggml_tensor* m_node = nullptr;
    if (idx < nodes.size() && nodes[idx]->op == GGML_OP_MUL) {
      m_node = nodes[idx++];
      const ggml_tensor* w_node = m_node->src[0] == n_node ? m_node->src[1] : m_node->src[0];
      norm.weight[k] = static_cast<const float*>(w_node->data);
    }
    ggml_tensor* b_node = nullptr;
    if (m_node != nullptr && idx < nodes.size() && LlmpOpOf(nodes[idx]) == LlmpOp::kBf16) {
      b_node = nodes[idx++];
      norm.bf16_out[k] = static_cast<__nv_bfloat16*>(b_node->data);
    }
    ggml_tensor* f32_node = m_node != nullptr ? m_node : n_node;
    if (b_node == nullptr || emit_f32_with_bf16) {
      norm.f32_out[k] = static_cast<float*>(f32_node->data);
    }
  }

  const int device = launch.device();
  const auto& dev_info = ggml_cuda_info().devices[device];
  const std::size_t max_smem = dev_info.smpb;
  const std::size_t max_smem_optin = dev_info.smpbo;
  return launch.Run(base::Bytes(0), [mix, norm, emit_mix, q, device, max_smem,
                                     max_smem_optin](ggml_backend_cuda_context& context) {
    const ggml_tensor* entries = mix->src[0];
    const ggml_tensor* queries = mix->src[1];
    const ggml_tensor* partial = mix->src[2];
    const int w = static_cast<int>(entries->ne[0]);
    const std::int64_t e_s1 = static_cast<std::int64_t>(entries->nb[1] / sizeof(float));
    const std::int64_t e_s2 = static_cast<std::int64_t>(entries->nb[2] / sizeof(float));
    std::uintptr_t align16 =
        reinterpret_cast<std::uintptr_t>(entries->data) |
        reinterpret_cast<std::uintptr_t>(queries->data) |
        (partial != nullptr ? reinterpret_cast<std::uintptr_t>(partial->data) : 0U) |
        (emit_mix ? reinterpret_cast<std::uintptr_t>(mix->data) : 0U);
    std::uintptr_t align8 = 0U;
    for (int k = 0; k < q; ++k) {
      if (norm.weight[k] != nullptr) {
        align16 |= reinterpret_cast<std::uintptr_t>(norm.weight[k]);
      }
      if (norm.f32_out[k] != nullptr) {
        align16 |= reinterpret_cast<std::uintptr_t>(norm.f32_out[k]);
      }
      if (norm.bf16_out[k] != nullptr) {
        align8 |= reinterpret_cast<std::uintptr_t>(norm.bf16_out[k]);
      }
    }
    const bool vec4 = ((w & 3) == 0) && ((e_s1 & 3) == 0) && ((e_s2 & 3) == 0) &&
                      ((align16 & 15U) == 0) && ((align8 & 7U) == 0);
    if (q == 1) {
      LaunchBlockMixRmsNorm<false>(context, device, max_smem, max_smem_optin, mix, norm, emit_mix,
                                   vec4);
    } else {
      LaunchBlockMixRmsNorm<true>(context, device, max_smem, max_smem_optin, mix, norm, emit_mix,
                                  vec4);
    }
  });
}

std::expected<void, KernelFailure> RunWriteSlots(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckWriteSlots(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* r = node->src[0];
    const int count = LlmpOpInt(node, 0);
    const int w = static_cast<int>(r->ne[0]);
    const int streams = static_cast<int>(r->ne[1]);
    const std::int64_t rows = r->ne[2];
    int slots[7] = {-1, -1, -1, -1, -1, -1, -1};
    const void* vals[7] = {};
    std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(r->data) | reinterpret_cast<std::uintptr_t>(node->data);
    for (int k = 0; k < count; ++k) {
      vals[k] = node->src[1 + k]->data;
      slots[k] = LlmpOpInt(node, 1 + k);
      align_mask |= reinterpret_cast<std::uintptr_t>(vals[k]);
    }
    const bool in_place = node->data == r->data;
    if (in_place) {
      int uniq_count = 0;
      int uniq_slots[7] = {-1, -1, -1, -1, -1, -1, -1};
      const void* uniq_vals[7] = {};
      for (int k = 0; k < count; ++k) {
        int found = -1;
        for (int j = 0; j < uniq_count; ++j) {
          if (uniq_slots[j] == slots[k]) {
            found = j;
            break;
          }
        }
        if (found >= 0) {
          uniq_vals[found] = vals[k];
        } else {
          uniq_slots[uniq_count] = slots[k];
          uniq_vals[uniq_count] = vals[k];
          ++uniq_count;
        }
      }
      const dim3 grid(static_cast<unsigned>(uniq_count), static_cast<unsigned>(rows));
      const auto lp = ggml_cuda_kernel_launch_params(grid, dim3(256), 0, context.stream());
      if ((w & 3) == 0 && (align_mask & 15U) == 0) {
        ggml_cuda_kernel_launch(WriteSlotsInPlaceVec4Kernel2D, lp, static_cast<float4*>(node->data),
                                w >> 2, streams, uniq_slots[0],
                                static_cast<const float4*>(uniq_vals[0]), uniq_slots[1],
                                static_cast<const float4*>(uniq_vals[1]), uniq_slots[2],
                                static_cast<const float4*>(uniq_vals[2]), uniq_slots[3],
                                static_cast<const float4*>(uniq_vals[3]), uniq_slots[4],
                                static_cast<const float4*>(uniq_vals[4]), uniq_slots[5],
                                static_cast<const float4*>(uniq_vals[5]), uniq_slots[6],
                                static_cast<const float4*>(uniq_vals[6]));
      } else {
        ggml_cuda_kernel_launch(WriteSlotsInPlaceScalarKernel2D, lp,
                                static_cast<float*>(node->data), w, streams, uniq_slots[0],
                                static_cast<const float*>(uniq_vals[0]), uniq_slots[1],
                                static_cast<const float*>(uniq_vals[1]), uniq_slots[2],
                                static_cast<const float*>(uniq_vals[2]), uniq_slots[3],
                                static_cast<const float*>(uniq_vals[3]), uniq_slots[4],
                                static_cast<const float*>(uniq_vals[4]), uniq_slots[5],
                                static_cast<const float*>(uniq_vals[5]), uniq_slots[6],
                                static_cast<const float*>(uniq_vals[6]));
      }
      return;
    }
    const dim3 grid(static_cast<unsigned>(streams), static_cast<unsigned>(rows));
    const auto lp = ggml_cuda_kernel_launch_params(grid, dim3(256), 0, context.stream());
    if ((w & 3) == 0 && (align_mask & 15U) == 0) {
      const int w4 = w >> 2;
      ggml_cuda_kernel_launch(
          WriteSlotsVec4Kernel2D, lp, static_cast<const float4*>(r->data),
          static_cast<float4*>(node->data), w4, streams, count, slots[0],
          static_cast<const float4*>(vals[0]), slots[1], static_cast<const float4*>(vals[1]),
          slots[2], static_cast<const float4*>(vals[2]), slots[3],
          static_cast<const float4*>(vals[3]), slots[4], static_cast<const float4*>(vals[4]),
          slots[5], static_cast<const float4*>(vals[5]), slots[6],
          static_cast<const float4*>(vals[6]));
    } else {
      ggml_cuda_kernel_launch(
          WriteSlotsScalarKernel2D, lp, static_cast<const float*>(r->data),
          static_cast<float*>(node->data), w, streams, count, slots[0],
          static_cast<const float*>(vals[0]), slots[1], static_cast<const float*>(vals[1]),
          slots[2], static_cast<const float*>(vals[2]), slots[3],
          static_cast<const float*>(vals[3]), slots[4], static_cast<const float*>(vals[4]),
          slots[5], static_cast<const float*>(vals[5]), slots[6],
          static_cast<const float*>(vals[6]));
    }
  });
}

namespace {

template <bool kBf16Out>
void LaunchDualRmsNormConcat(ggml_backend_cuda_context& context, const float* a, const float* b,
                             void* out, int w, int rows, float eps) {
  const auto lp = ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(rows), 2U), dim3(256),
                                                 0, context.stream());
  const bool vec4 =
      ((w & 3) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b)) & 15U) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(out) & (kBf16Out ? 7U : 15U)) == 0);
  const int w4 = w >> 2;
  if (vec4 && w4 <= 1024) {
    const int vpt = (w4 + 255) >> 8;
    switch (vpt) {
      case 1:
        ggml_cuda_kernel_launch(DualRmsNormConcatVec256Kernel<kBf16Out, 1>, lp, a, b, out, w, eps);
        return;
      case 2:
        ggml_cuda_kernel_launch(DualRmsNormConcatVec256Kernel<kBf16Out, 2>, lp, a, b, out, w, eps);
        return;
      case 3:
        ggml_cuda_kernel_launch(DualRmsNormConcatVec256Kernel<kBf16Out, 3>, lp, a, b, out, w, eps);
        return;
      case 4:
        ggml_cuda_kernel_launch(DualRmsNormConcatVec256Kernel<kBf16Out, 4>, lp, a, b, out, w, eps);
        return;
      default:
        break;
    }
  }
  ggml_cuda_kernel_launch(DualRmsNormConcatKernel<kBf16Out>, lp, a, b, out, w, eps);
}

}  // namespace

std::expected<void, KernelFailure> RunDualRmsNormConcat(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDualRmsNormConcat(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* a = node->src[0];
    const ggml_tensor* b = node->src[1];
    LaunchDualRmsNormConcat<false>(
        context, static_cast<const float*>(a->data), static_cast<const float*>(b->data), node->data,
        static_cast<int>(a->ne[0]), static_cast<int>(a->ne[1]), LlmpOpFloat(node, 0));
  });
}

std::expected<void, KernelFailure> RunDualRmsNormConcatBf16(LaunchContext& launch,
                                                            ggml_tensor* dual, ggml_tensor* bf16) {
  if (auto checked = CheckDualRmsNormConcatBf16(dual, bf16); !checked) return checked;
  return launch.Run(base::Bytes(0), [dual, bf16](ggml_backend_cuda_context& context) {
    const ggml_tensor* a = dual->src[0];
    const ggml_tensor* b = dual->src[1];
    LaunchDualRmsNormConcat<true>(
        context, static_cast<const float*>(a->data), static_cast<const float*>(b->data), bf16->data,
        static_cast<int>(a->ne[0]), static_cast<int>(a->ne[1]), LlmpOpFloat(dual, 0));
  });
}

namespace {

template <bool kBf16Out, int kVpt>
bool BlockMixDualOptInSmem(int device, std::size_t need_smem) {
  static std::array<std::atomic<std::size_t>, 64> configured{};
  static std::mutex mu;
  if (device < 0 || device >= 64) return false;
  const auto idx = static_cast<std::size_t>(device);
  if (configured[idx].load(std::memory_order_acquire) >= need_smem) return true;
  std::lock_guard<std::mutex> lock(mu);
  if (configured[idx].load(std::memory_order_relaxed) >= need_smem) return true;
  if (cudaFuncSetAttribute(BlockMixDualRmsNormConcatKernel<kBf16Out, kVpt>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(need_smem)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  configured[idx].store(need_smem, std::memory_order_release);
  return true;
}

template <bool kBf16Out>
void LaunchBlockMixDualRmsNormConcat(ggml_backend_cuda_context& context, int device,
                                     std::size_t max_smem, std::size_t max_smem_optin,
                                     const ggml_tensor* mix, const ggml_tensor* dual,
                                     void* norm_out) {
  const ggml_tensor* entries = mix->src[0];
  const ggml_tensor* queries = mix->src[1];
  const ggml_tensor* partial = mix->src[2];
  const ggml_tensor* x = dual->src[0];
  const int w = static_cast<int>(entries->ne[0]);
  const int n_entries = static_cast<int>(entries->ne[1]);
  const int total_n = n_entries + (partial != nullptr ? 1 : 0);
  const int rows = static_cast<int>(entries->ne[2]);
  const float mix_eps = LlmpOpFloat(mix, 0);
  const float dual_eps = LlmpOpFloat(dual, 0);
  const std::int64_t e_s1 = static_cast<std::int64_t>(entries->nb[1] / sizeof(float));
  const std::int64_t e_s2 = static_cast<std::int64_t>(entries->nb[2] / sizeof(float));
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(entries->data) |
      reinterpret_cast<std::uintptr_t>(queries->data) | reinterpret_cast<std::uintptr_t>(x->data) |
      reinterpret_cast<std::uintptr_t>(mix->data) |
      (partial != nullptr ? reinterpret_cast<std::uintptr_t>(partial->data) : 0U);
  const bool vec4 = ((w & 3) == 0) && ((e_s1 & 3) == 0) && ((e_s2 & 3) == 0) &&
                    ((align_mask & 15U) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(norm_out) & (kBf16Out ? 7U : 15U)) == 0);
  const int w4 = w >> 2;
  const std::size_t need_smem =
      static_cast<std::size_t>(total_n) * static_cast<std::size_t>(w) * sizeof(float);
  const auto dispatch_vpt = [&]<int kVpt>() {
    bool use_smem = false;
    if constexpr (kVpt > 0) {
      if ((need_smem + sizeof(BlockMixStaticSmem)) <= max_smem) {
        use_smem = true;
      } else if ((need_smem + sizeof(BlockMixStaticSmem)) <= max_smem_optin) {
        use_smem = BlockMixDualOptInSmem<kBf16Out, kVpt>(device, need_smem);
      }
    }
    const std::size_t smem_bytes = use_smem ? need_smem : 0U;
    const auto lp = ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(rows)), dim3(256),
                                                   smem_bytes, context.stream());
    ggml_cuda_kernel_launch(
        BlockMixDualRmsNormConcatKernel<kBf16Out, kVpt>, lp,
        static_cast<const float*>(entries->data), static_cast<const float*>(queries->data),
        partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
        static_cast<const float*>(x->data), static_cast<float*>(mix->data), norm_out, w, n_entries,
        total_n, e_s1, e_s2, mix_eps, dual_eps, use_smem);
  };
  if (vec4 && w4 <= 1024) {
    const int vpt = (w4 + 255) >> 8;
    switch (vpt) {
      case 1:
        dispatch_vpt.template operator()<1>();
        return;
      case 2:
        dispatch_vpt.template operator()<2>();
        return;
      case 3:
        dispatch_vpt.template operator()<3>();
        return;
      case 4:
        dispatch_vpt.template operator()<4>();
        return;
      default:
        break;
    }
  }
  dispatch_vpt.template operator()<0>();
}

}  // namespace

std::expected<void, KernelFailure> RunBlockMixDualRmsNormConcat(LaunchContext& launch,
                                                                ggml_tensor* mix, ggml_tensor* dual,
                                                                ggml_tensor* bf16) {
  if (auto checked = CheckBlockMixDualRmsNormConcat(mix, dual, bf16); !checked) return checked;
  const int device = launch.device();
  const auto& dev_info = ggml_cuda_info().devices[device];
  const std::size_t max_smem = dev_info.smpb;
  const std::size_t max_smem_optin = dev_info.smpbo;
  return launch.Run(base::Bytes(0), [mix, dual, bf16, device, max_smem,
                                     max_smem_optin](ggml_backend_cuda_context& context) {
    if (bf16 != nullptr) {
      LaunchBlockMixDualRmsNormConcat<true>(context, device, max_smem, max_smem_optin, mix, dual,
                                            bf16->data);
    } else {
      LaunchBlockMixDualRmsNormConcat<false>(context, device, max_smem, max_smem_optin, mix, dual,
                                             dual->data);
    }
  });
}

std::expected<void, KernelFailure> RunTanhGateMix(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckTanhGateMix(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* m = node->src[1];
    const ggml_tensor* f = node->src[2];
    const ggml_tensor* g = node->src[3];
    const std::int64_t n = ggml_nelements(node);
    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(x->data) | reinterpret_cast<std::uintptr_t>(m->data) |
        reinterpret_cast<std::uintptr_t>(f->data) | reinterpret_cast<std::uintptr_t>(g->data) |
        reinterpret_cast<std::uintptr_t>(node->data);
    constexpr int threads = 256;
    if ((n & 3) == 0 && (align_mask & 15U) == 0) {
      const std::int64_t n4 = n >> 2;
      ggml_cuda_kernel_launch(
          TanhGateMixVec4Kernel,
          ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>((n4 + threads - 1) / threads)),
                                         dim3(threads), 0, context.stream()),
          static_cast<const float4*>(x->data), static_cast<const float4*>(m->data),
          static_cast<const float4*>(f->data), static_cast<const float4*>(g->data),
          static_cast<float4*>(node->data), n4);
    } else {
      ggml_cuda_kernel_launch(
          TanhGateMixScalarKernel,
          ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>((n + threads - 1) / threads)),
                                         dim3(threads), 0, context.stream()),
          static_cast<const float*>(x->data), static_cast<const float*>(m->data),
          static_cast<const float*>(f->data), static_cast<const float*>(g->data),
          static_cast<float*>(node->data), n);
    }
  });
}

namespace {

bool DualGateMmaBf16Supported(int device) {
  if (device < 0 || device >= 64) return false;
  static std::array<std::atomic<int>, 64> cache{};
  const int cached = cache[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
  if (cached != 0) return cached == 2;
  cudaFuncAttributes attr{};
  bool ok = false;
  if (cudaFuncGetAttributes(&attr, DualGateProjTanhMixMmaKernel) != cudaSuccess) {
    (void)cudaGetLastError();
  } else {
    ok = attr.binaryVersion >= 80 && attr.ptxVersion >= 80;
  }
  cache[static_cast<std::size_t>(device)].store(ok ? 2 : 1, std::memory_order_relaxed);
  return ok;
}

}  // namespace

std::expected<void, KernelFailure> RunDualGateProjTanhMix(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckDualGateProjTanhMix(node); !checked) return checked;
  const int device = launch.device();
  return launch.Run(base::Bytes(0), [node, device](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* m = node->src[1];
    const ggml_tensor* down = node->src[2];
    const ggml_tensor* forget_w = node->src[3];
    const ggml_tensor* gain_w = node->src[4];
    const int width = static_cast<int>(x->ne[0]);
    const int rows = static_cast<int>(x->ne[1]);
    const int k = static_cast<int>(down->ne[0]);
    const auto* xp = static_cast<const float*>(x->data);
    const auto* mp = static_cast<const float*>(m->data);
    const auto* dp = static_cast<const float*>(down->data);
    auto* op = static_cast<float*>(node->data);
    if (rows > 4) {
      const dim3 grid(static_cast<unsigned>((width + 63) / 64),
                      static_cast<unsigned>((rows + 63) / 64));
      const auto params =
          ggml_cuda_kernel_launch_params(grid, dim3(256), std::size_t{0}, context.stream());
      if (forget_w->type == GGML_TYPE_BF16) {
        const bool mma_ok = DualGateMmaBf16Supported(device) && (k >= 16) && ((k & 15) == 0) &&
                            (((reinterpret_cast<std::uintptr_t>(dp) |
                               reinterpret_cast<std::uintptr_t>(forget_w->data) |
                               reinterpret_cast<std::uintptr_t>(gain_w->data)) &
                              15U) == 0U);
        if (mma_ok) {
          ggml_cuda_kernel_launch(DualGateProjTanhMixMmaKernel, params, xp, mp, dp,
                                  static_cast<const nv_bfloat16*>(forget_w->data),
                                  static_cast<const nv_bfloat16*>(gain_w->data), op, width, rows,
                                  k);
        } else {
          ggml_cuda_kernel_launch(DualGateProjTanhMixTiledKernel<nv_bfloat16>, params, xp, mp, dp,
                                  static_cast<const nv_bfloat16*>(forget_w->data),
                                  static_cast<const nv_bfloat16*>(gain_w->data), op, width, rows,
                                  k);
        }
      } else if (forget_w->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(DualGateProjTanhMixTiledKernel<half>, params, xp, mp, dp,
                                static_cast<const half*>(forget_w->data),
                                static_cast<const half*>(gain_w->data), op, width, rows, k);
      } else {
        ggml_cuda_kernel_launch(DualGateProjTanhMixTiledKernel<float>, params, xp, mp, dp,
                                static_cast<const float*>(forget_w->data),
                                static_cast<const float*>(gain_w->data), op, width, rows, k);
      }
      return;
    }
    const dim3 grid(static_cast<unsigned>((width + 31) / 32));
    const dim3 block(256);
    const auto is_static_weight = [](const ggml_tensor* t) {
      return t != nullptr && t->op == GGML_OP_NONE && t->view_src == nullptr &&
             (t->flags & GGML_TENSOR_FLAG_INPUT) == 0;
    };
    const bool fast_k64 = is_static_weight(forget_w) && is_static_weight(gain_w) && (k == 64) &&
                          (forget_w->type != GGML_TYPE_F32) &&
                          ((reinterpret_cast<std::uintptr_t>(dp) & 15U) == 0);
    const std::size_t smem =
        fast_k64 ? 0U
                 : static_cast<std::size_t>(rows) * static_cast<std::size_t>(k) * sizeof(float);
    const auto params = ggml_cuda_kernel_launch_params(grid, block, smem, context.stream());
    const auto dispatch_rows = [&]<typename WeightT>() {
      const auto* fw = static_cast<const WeightT*>(forget_w->data);
      const auto* gw = static_cast<const WeightT*>(gain_w->data);
      if constexpr (!std::is_same_v<WeightT, float>) {
        if (fast_k64) {
          switch (rows) {
            case 1:
              ggml_cuda_kernel_launch(DualGateProjTanhMixK64Kernel<WeightT, 1>, params, xp, mp, dp,
                                      fw, gw, op, width);
              return;
            case 2:
              ggml_cuda_kernel_launch(DualGateProjTanhMixK64Kernel<WeightT, 2>, params, xp, mp, dp,
                                      fw, gw, op, width);
              return;
            case 3:
              ggml_cuda_kernel_launch(DualGateProjTanhMixK64Kernel<WeightT, 3>, params, xp, mp, dp,
                                      fw, gw, op, width);
              return;
            default:
              ggml_cuda_kernel_launch(DualGateProjTanhMixK64Kernel<WeightT, 4>, params, xp, mp, dp,
                                      fw, gw, op, width);
              return;
          }
        }
      }
      switch (rows) {
        case 1:
          ggml_cuda_kernel_launch(DualGateProjTanhMixKernel<WeightT, 1>, params, xp, mp, dp, fw, gw,
                                  op, width, k);
          break;
        case 2:
          ggml_cuda_kernel_launch(DualGateProjTanhMixKernel<WeightT, 2>, params, xp, mp, dp, fw, gw,
                                  op, width, k);
          break;
        case 3:
          ggml_cuda_kernel_launch(DualGateProjTanhMixKernel<WeightT, 3>, params, xp, mp, dp, fw, gw,
                                  op, width, k);
          break;
        default:
          ggml_cuda_kernel_launch(DualGateProjTanhMixKernel<WeightT, 4>, params, xp, mp, dp, fw, gw,
                                  op, width, k);
          break;
      }
    };
    if (forget_w->type == GGML_TYPE_BF16) {
      dispatch_rows.template operator()<nv_bfloat16>();
    } else if (forget_w->type == GGML_TYPE_F16) {
      dispatch_rows.template operator()<half>();
    } else {
      dispatch_rows.template operator()<float>();
    }
  });
}

}  // namespace llmp::kernels::ggml
