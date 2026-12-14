// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Vector-gate KDA (Kimi Delta Attention / GLM-5.3 KDA) CUDA kernels for
// GGML_OP_GATED_DELTA_NET when g->ne[0] == head_dim:
//
// 1. llmp.kda.step (KdaStepKernel):
//    Register-tiled F32 state recurrence for decode (T=1), speculative verify
//    (T=2..8), and short sequences. Each warp owns 4 value rows (dv) with
//    coalesced 128-bit (float4 for D=128) or 64-bit (float2 for D=64) loads
//    and stores along dk, keeping S in registers across all T tokens so state
//    HBM traffic is paid once per launch.
//
// 2. llmp.kda.chunk (KdaChunkKernel):
//    Chunked WY/UT prefill (C=32) on BF16-pair Tensor Core mma.sync (m16n8k16,
//    F32 accumulation, gated on execution::Feature::kBf16Mma). Within each
//    chunk with per-channel cumulative log-decay gc[t, d] = sum_{tau<=t} g[tau, d]
//    and channel midpoint shift c_d = 0.5 * gc[C-1, d]:
//      K_shift[t, d]     = k[t, d] * exp(gc[t, d] - c_d)
//      Q_shift[t, d]     = q[t, d] * exp(gc[t, d] - c_d)
//      K_inv_shift[t, d] = k[t, d] * exp(c_d - gc[t, d])
//      Y = (S * diag(exp(c_d)))^T K_shift^T,  R = V^T - Y
//      O_inter = scale * ((S * diag(exp(c_d)))^T Q_shift^T)
//      A[i, j] = beta[i] * sum_d K_shift[i, d] * K_inv_shift[j, d]  (j < i)
//      P[i, j] = scale   * sum_d Q_shift[i, d] * K_inv_shift[j, d]  (j <= i)
//      T = (I + A)^-1  (exact FP32 2x16 Schur-complement block inverse)
//      Tu = T diag(beta),  D^T = R Tu^T,  O^T = O_inter + D^T P^T
//      K_last[t, d] = k[t, d] * exp(gc[C-1, d] - gc[t, d])  (<= 1 when raw <= 0)
//      S^T <- S^T diag(exp(gc[C-1])) + D^T K_last
//    Fast Tensor-Core path admits any monotonic non-positive chunk (raw <= 0)
//    with -gc[C-1, d] <= 160 (|gc - c_d| <= 80 -> [1.8e-35, 5.5e34], inside
//    normal BF16-pair Split() range) and 16-token half-chunk drops <= 76 so
//    discarded upper-triangle entries inside diagonal MMA tiles never overflow.
//    Under positive or even stronger decay, falls back to exact per-pair FP32
//    expf(gc[i, d] - gc[j, d]).
//
// 3. llmp.kda.owners_step & llmp.kda.owners_commit_step:
//    Multi-owner decode/verify recurrence (1..7 owners, 1..16 rows) and
//    runtime-keep speculative commit state update (1..4 owners).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <mutex>
#include <type_traits>

#include "base/bytes.h"
#include "common.cuh"
#include "execution/registry.h"
#include "kernels/device/mxfp8_quant.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::ggml {
namespace {

// Warp-wide sum of 4 independent values: lane l receives sum(x[l >> 3]) in
// 6 shuffle instructions instead of 20.
__device__ __forceinline__ float WarpSum4(const float (&x)[4], int lane) {
  const bool hi = (lane & 16) != 0;
  const bool mid = (lane & 8) != 0;
  float a = hi ? x[2] : x[0];
  float b = hi ? x[3] : x[1];
  const float ra = __shfl_xor_sync(0xffffffffu, hi ? x[0] : x[2], 16);
  const float rb = __shfl_xor_sync(0xffffffffu, hi ? x[1] : x[3], 16);
  a += ra;
  b += rb;
  float c = mid ? b : a;
  c += __shfl_xor_sync(0xffffffffu, mid ? a : b, 8);
  c += __shfl_xor_sync(0xffffffffu, c, 4);
  c += __shfl_xor_sync(0xffffffffu, c, 2);
  c += __shfl_xor_sync(0xffffffffu, c, 1);
  return c;
}

__device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
  }
  return x;
}

template <int kElems, bool kAligned>
__device__ __forceinline__ void LoadElems(float (&dst)[kElems], const float* ptr) {
  if constexpr (kElems == 4 && kAligned) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(ptr));
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  } else if constexpr (kElems == 2 && kAligned) {
    const float2 v = __ldg(reinterpret_cast<const float2*>(ptr));
    dst[0] = v.x;
    dst[1] = v.y;
  } else {
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      dst[i] = __ldg(ptr + i);
    }
  }
}

template <int kElems, bool kAligned>
__device__ __forceinline__ void StoreElems(float* ptr, const float (&src)[kElems]) {
  if constexpr (kElems == 4 && kAligned) {
    *reinterpret_cast<float4*>(ptr) = make_float4(src[0], src[1], src[2], src[3]);
  } else if constexpr (kElems == 2 && kAligned) {
    *reinterpret_cast<float2*>(ptr) = make_float2(src[0], src[1]);
  } else {
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      ptr[i] = src[i];
    }
  }
}

template <int kElems, bool kAligned, bool kStream>
__device__ __forceinline__ void LoadStateElems(float (&dst)[kElems], const float* ptr) {
  if constexpr (kStream && kElems == 4 && kAligned) {
    const float4 v = __ldcs(reinterpret_cast<const float4*>(ptr));
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  } else {
    LoadElems<kElems, kAligned>(dst, ptr);
  }
}

template <int kElems, bool kAligned, bool kStream>
__device__ __forceinline__ void StoreStateElems(float* ptr, const float (&src)[kElems]) {
  if constexpr (kStream && kElems == 4 && kAligned) {
    __stcs(reinterpret_cast<float4*>(ptr), make_float4(src[0], src[1], src[2], src[3]));
  } else {
    StoreElems<kElems, kAligned>(ptr, src);
  }
}

template <int kElems>
__device__ __forceinline__ void LoadSmemElems(float (&dst)[kElems], const float* smem_ptr) {
  if constexpr (kElems == 4) {
    const float4 v = *reinterpret_cast<const float4*>(smem_ptr);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  } else if constexpr (kElems == 2) {
    const float2 v = *reinterpret_cast<const float2*>(smem_ptr);
    dst[0] = v.x;
    dst[1] = v.y;
  } else {
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      dst[i] = smem_ptr[i];
    }
  }
}

struct KdaStepArgs {
  const float* q;
  const float* k;
  const float* v;
  const float* g;
  const float* beta;
  const float* state_in;
  float* dst;
  float* state_out;
  const float* norm_w;
  const void* z;
  void* norm_dst;
  std::uint8_t* norm_scales;
  int norm_padded_tokens;
  const float* decay_dt_b;
  const float* decay_a_in;
  const void* conv_x;
  const float* conv_hist;
  const float* conv_w;
  float norm_eps;
  float decay_out_scale;
  float decay_a_scale;
  float conv_eps;
  float conv_scale;
  int conv_channels;
  int conv_x_type;  // 0 = F32, 1 = F16, 2 = BF16
  bool conv_w_aligned16;
  bool gate_silu;
  bool decay_dt_b_d1;
  bool decay_dt_b_t1;
  bool decay_a_d1;
  bool decay_a_t1;
  int heads;
  int qk_heads;
  int rq3;
  int tokens;
  std::int64_t sq1, sq2, sq3;
  std::int64_t sv1, sv2, sv3;
  float scale;
};

struct KdaOwnersFusedArgs {
  const float* dt_b;
  const float* a_in;
  float decay_out_scale;
  float decay_a_scale;
  bool dt_b_d1;
  bool dt_b_t1;
  bool a_d1;
  bool a_t1;
};

// Shared per-head, per-4-dv-row F32 state recurrence for KdaStep, KdaOwnersStep, and
// KdaOwnersCommitStep. Callers must issue ggml_cuda_pdl_sync() before entry.
template <int kD, bool kStateAligned16, bool kVecAligned16, bool kStreamState, bool kShareTokens,
          bool kTriggerAfterState, int kFixedTokens = 0, bool kFusedDecayGate = false,
          bool kFusedBetaSigmoid = false>
__device__ __forceinline__ void KdaHeadRecurrence(
    const float* __restrict__ q_base, const float* __restrict__ k_base,
    const float* __restrict__ v_base, const float* __restrict__ g_base,
    const float* __restrict__ beta_base, const float* state_in, float* __restrict__ dst_out,
    float* state_out, int tokens, std::int64_t qk_step, std::int64_t v_step, std::int64_t gb_step,
    std::int64_t out_step, float scale, int lane, int warp, int dv0,
    const KdaOwnersFusedArgs* fused_args = nullptr, int head_idx = 0,
    std::int64_t owner_head_idx = 0) {
  constexpr int kElems = kD / 32;
  static_assert(kD == 32 || kD == 64 || kD == 128);
  const int dk0 = lane * kElems;
  const int n_tokens = (kFixedTokens > 0) ? kFixedTokens : tokens;

  __shared__ alignas(16) float s_q[kShareTokens ? kD : 1];
  __shared__ alignas(16) float s_k[kShareTokens ? kD : 1];
  __shared__ alignas(16) float s_ge[kShareTokens ? kD : 1];
  __shared__ float s_beta;

  float s[4][kElems];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    LoadStateElems<kElems, kStateAligned16, kStreamState>(
        s[j], state_in + (static_cast<std::int64_t>(dv0 + j) * kD) + dk0);
  }

  for (int t = 0; t < n_tokens; ++t) {
    const std::int64_t qt_off = static_cast<std::int64_t>(t) * qk_step;
    const std::int64_t vt_off = static_cast<std::int64_t>(t) * v_step;
    const std::int64_t gb_off = static_cast<std::int64_t>(t) * gb_step;
    const std::int64_t gt_off = gb_off * kD;

    float kk[kElems], qq[kElems], gg[kElems], vv[4];
    float beta_t;
    if constexpr (kShareTokens) {
      if (n_tokens > 1) {
        if (warp == 0) {
          float kk0[kElems], qq0[kElems], gg0[kElems];
          LoadElems<kElems, kVecAligned16>(kk0, k_base + qt_off);
          LoadElems<kElems, kVecAligned16>(qq0, q_base + qt_off);
          LoadElems<kElems, kVecAligned16>(gg0, g_base + gt_off);
#pragma unroll
          for (int i = 0; i < kElems; ++i) {
            gg0[i] = expf(gg0[i]);
          }
          StoreElems<kElems, true>(s_k + dk0, kk0);
          StoreElems<kElems, true>(s_q + dk0, qq0);
          StoreElems<kElems, true>(s_ge + dk0, gg0);
          if (lane == 0) s_beta = __ldg(beta_base + gb_off);
        }
        __syncthreads();
        LoadSmemElems<kElems>(kk, s_k + dk0);
        LoadSmemElems<kElems>(qq, s_q + dk0);
        LoadSmemElems<kElems>(gg, s_ge + dk0);
        beta_t = s_beta;
        LoadElems<4, kVecAligned16>(vv, v_base + vt_off);
      } else {
        LoadElems<kElems, kVecAligned16>(kk, k_base + qt_off);
        LoadElems<kElems, kVecAligned16>(qq, q_base + qt_off);
        LoadElems<kElems, kVecAligned16>(gg, g_base + gt_off);
        LoadElems<4, kVecAligned16>(vv, v_base + vt_off);
        beta_t = __ldg(beta_base + gb_off);
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
          gg[i] = expf(gg[i]);
        }
      }
    } else {
      LoadElems<kElems, kVecAligned16>(kk, k_base + qt_off);
      LoadElems<kElems, kVecAligned16>(qq, q_base + qt_off);
      LoadElems<kElems, kVecAligned16>(gg, g_base + gt_off);
      LoadElems<4, kVecAligned16>(vv, v_base + vt_off);
      beta_t = __ldg(beta_base + gb_off);
      if constexpr (kFusedBetaSigmoid) {
        beta_t = 1.0f / (1.0f + expf(-beta_t));
      }
      if constexpr (kFusedDecayGate) {
        float db[kElems];
        float av[kElems];
        if (fused_args->dt_b_d1) {
          const std::int64_t off =
              fused_args->dt_b_t1 ? static_cast<std::int64_t>(head_idx) : owner_head_idx + gb_off;
          const float sv = __ldg(fused_args->dt_b + off);
#pragma unroll
          for (int i = 0; i < kElems; ++i) db[i] = sv;
        } else {
          const std::int64_t off = fused_args->dt_b_t1
                                       ? (static_cast<std::int64_t>(head_idx) * kD) + dk0
                                       : ((owner_head_idx + gb_off) * kD) + dk0;
          LoadElems<kElems, false>(db, fused_args->dt_b + off);
        }
        if (fused_args->a_d1) {
          const std::int64_t off =
              fused_args->a_t1 ? static_cast<std::int64_t>(head_idx) : owner_head_idx + gb_off;
          const float sv = __ldg(fused_args->a_in + off) * fused_args->decay_a_scale;
#pragma unroll
          for (int i = 0; i < kElems; ++i) av[i] = sv;
        } else {
          const std::int64_t off = fused_args->a_t1
                                       ? (static_cast<std::int64_t>(head_idx) * kD) + dk0
                                       : ((owner_head_idx + gb_off) * kD) + dk0;
          LoadElems<kElems, false>(av, fused_args->a_in + off);
#pragma unroll
          for (int i = 0; i < kElems; ++i) av[i] *= fused_args->decay_a_scale;
        }
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
          const float z = (gg[i] + db[i]) * av[i];
          gg[i] = fused_args->decay_out_scale * (1.0f / (1.0f + expf(-z)));
        }
      }
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        gg[i] = expf(gg[i]);
      }
    }

    float part_kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float kv = 0.0f;
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        s[j][i] *= gg[i];
        kv = fmaf(s[j][i], kk[i], kv);
      }
      part_kv[j] = kv;
    }
    const float kv_mine = WarpSum4(part_kv, lane);

    float part_o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float kv_j = __shfl_sync(0xffffffffu, kv_mine, 8 * j);
      const float delta = (vv[j] - kv_j) * beta_t;
      float o = 0.0f;
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        s[j][i] = fmaf(kk[i], delta, s[j][i]);
        o = fmaf(s[j][i], qq[i], o);
      }
      part_o[j] = o;
    }
    const float o_mine = WarpSum4(part_o, lane);
    if (dst_out != nullptr && (lane & 7) == 0) {
      const int j = lane >> 3;
      dst_out[(static_cast<std::int64_t>(t) * out_step) + j] = o_mine * scale;
    }
    if constexpr (kShareTokens) {
      if (n_tokens > 1 && (t + 1) < n_tokens) {
        __syncthreads();
      }
    }
  }

  if constexpr (!kTriggerAfterState) {
    ggml_cuda_pdl_lc();
  }
  if (state_out != nullptr) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      StoreStateElems<kElems, kStateAligned16, kStreamState>(
          state_out + (static_cast<std::int64_t>(dv0 + j) * kD) + dk0, s[j]);
    }
  }
  if constexpr (kTriggerAfterState) {
    ggml_cuda_pdl_lc();
  }
}

// 4 warps/block = 128 threads, 4 dv rows/warp = 16 dv rows/block.
// Grid: (heads, kD / 16, seqs). Zero __syncthreads() in the entire kernel.
template <int kD, bool kAligned16>
__global__ void __launch_bounds__(128) KdaStepKernel(const KdaStepArgs a) {
  constexpr int kWarps = 4;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int h = static_cast<int>(blockIdx.x);
  const int dv0 = ((static_cast<int>(blockIdx.y) * kWarps) + warp) * 4;
  const int b = static_cast<int>(blockIdx.z);
  const int hq = h % a.qk_heads;
  const int bq = b / a.rq3;
  const int dk0 = lane * (kD / 32);

  const std::int64_t sbase = ((static_cast<std::int64_t>(b) * a.heads) + h) * kD * kD;
  const std::int64_t q_base = (static_cast<std::int64_t>(bq) * a.sq3) + (hq * a.sq1) + dk0;
  const std::int64_t v_base = (static_cast<std::int64_t>(b) * a.sv3) + (h * a.sv1) + dv0;
  const std::int64_t gb_head = (static_cast<std::int64_t>(b) * a.tokens * a.heads) + h;
  const std::int64_t out_head = (gb_head * kD) + dv0;
  const std::int64_t out_step = static_cast<std::int64_t>(a.heads) * kD;

  ggml_cuda_pdl_sync();
  KdaHeadRecurrence<kD, kAligned16, kAligned16, /*kStreamState=*/false, /*kShareTokens=*/false,
                    /*kTriggerAfterState=*/false>(
      a.q + q_base, a.k + q_base, a.v + v_base, a.g + (gb_head * kD) + dk0, a.beta + gb_head,
      a.state_in + sbase, a.dst != nullptr ? a.dst + out_head : nullptr,
      a.state_out != nullptr ? a.state_out + sbase : nullptr, a.tokens, a.sq2, a.sv2, a.heads,
      out_step, a.scale, lane, warp, dv0);
}

template <typename T>
struct KdaOwnerPointers {
  T* p[kGdnOwnersMax];
};

struct KdaCommitOwnerDesc {
  float* state;
  const float* conv;
  const float* g;
  const float* beta;
};

struct KdaCommitDescs {
  KdaCommitOwnerDesc d[kGdnOwnersCommitStepMax];
};

// Switch-based constant-memory selection avoids local stack frames (matching PickOwner).
template <typename T>
__device__ __forceinline__ T* PickKdaOwner(const KdaOwnerPointers<T>& ptrs, int o) {
  switch (o) {
    case 0:
      return ptrs.p[0];
    case 1:
      return ptrs.p[1];
    case 2:
      return ptrs.p[2];
    case 3:
      return ptrs.p[3];
    case 4:
      return ptrs.p[4];
    case 5:
      return ptrs.p[5];
    default:
      return ptrs.p[6];
  }
}

__device__ __forceinline__ KdaCommitOwnerDesc PickKdaCommitDesc(const KdaCommitDescs& descs,
                                                                int o) {
  switch (o) {
    case 0:
      return descs.d[0];
    case 1:
      return descs.d[1];
    case 2:
      return descs.d[2];
    default:
      return descs.d[3];
  }
}

template <int kD, bool kStateAligned16, bool kVecAligned16, bool kWrite, bool kSingleToken,
          int kWarps = 8, bool kFusedDecayGate = false, bool kFusedBetaSigmoid = false>
__global__ void __launch_bounds__(32 * kWarps)
    KdaOwnersStepKernel(const float* __restrict__ conv, const float* __restrict__ g,
                        const float* __restrict__ beta, KdaOwnerPointers<float> states,
                        float* __restrict__ dst, int heads, int k_heads, bool grouped, int n,
                        int channels, float scale, KdaOwnersFusedArgs fused_args = {}) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int dv0 = ((static_cast<int>(blockIdx.x) * kWarps) + warp) * 4;
  if constexpr (kD % (kWarps * 4) != 0) {
    if (dv0 >= kD) {
      ggml_cuda_pdl_sync();
      ggml_cuda_pdl_lc();
      return;
    }
  }
  const int h = static_cast<int>(blockIdx.y);
  const int o = static_cast<int>(blockIdx.z);
  const int hq = (k_heads == heads) ? h : (grouped ? h / (heads / k_heads) : h % k_heads);
  const int dk0 = lane * (kD / 32);

  const int n_eff = kSingleToken ? 1 : n;
  const std::int64_t row0 = static_cast<std::int64_t>(o) * n_eff;
  const float* conv_o = conv + (row0 * channels);
  const std::int64_t gb_head = (row0 * heads) + h;
  float* state = PickKdaOwner(states, o) + (static_cast<std::int64_t>(h) * kD * kD);

  ggml_cuda_pdl_sync();
  KdaHeadRecurrence<kD, kStateAligned16, kVecAligned16, /*kStreamState=*/true,
                    /*kShareTokens=*/!kSingleToken, /*kTriggerAfterState=*/false,
                    kSingleToken ? 1 : 0, kFusedDecayGate, kFusedBetaSigmoid>(
      conv_o + (static_cast<std::int64_t>(hq) * kD) + dk0,
      conv_o + (static_cast<std::int64_t>(k_heads + hq) * kD) + dk0,
      conv_o + (static_cast<std::int64_t>((2 * k_heads) + h) * kD) + dv0, g + (gb_head * kD) + dk0,
      beta + gb_head, state, dst + (gb_head * kD) + dv0, kWrite ? state : nullptr, n_eff, channels,
      channels, heads, static_cast<std::int64_t>(heads) * kD, scale, lane, warp, dv0, &fused_args,
      h, gb_head);
}

template <int kD, bool kStateAligned16, bool kVecAligned16>
__global__ void __launch_bounds__(256)
    KdaOwnersCommitStepKernel(const std::int32_t* __restrict__ positions, KdaCommitDescs descs,
                              int heads, int k_heads, bool grouped, int max_rows, int first_owner,
                              int channels) {
  constexpr int kWarps = 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int dv0 = ((static_cast<int>(blockIdx.x) * kWarps) + warp) * 4;
  const int h = static_cast<int>(blockIdx.y);
  const int o = static_cast<int>(blockIdx.z);
  const int hq = (k_heads == heads) ? h : (grouped ? h / (heads / k_heads) : h % k_heads);
  const int dk0 = lane * (kD / 32);

  ggml_cuda_pdl_sync();
  int keep = positions[(first_owner + o) * max_rows];
  if (keep < 1) keep = 1;
  if (keep > max_rows) keep = max_rows;

  const KdaCommitOwnerDesc od = PickKdaCommitDesc(descs, o);
  float* state = od.state + (static_cast<std::int64_t>(h) * kD * kD);

  KdaHeadRecurrence<kD, kStateAligned16, kVecAligned16, /*kStreamState=*/true,
                    /*kShareTokens=*/false, /*kTriggerAfterState=*/true>(
      od.conv + (static_cast<std::int64_t>(hq) * kD) + dk0,
      od.conv + (static_cast<std::int64_t>(k_heads + hq) * kD) + dk0,
      od.conv + (static_cast<std::int64_t>((2 * k_heads) + h) * kD) + dv0,
      od.g + (static_cast<std::int64_t>(h) * kD) + dk0, od.beta + h, state, nullptr, state, keep,
      channels, channels, heads, 0, 0.0f, lane, warp, dv0);
}

// ---------------------------------------------------------------------------
// llmp.kda.chunk: BF16-pair Tensor Core chunked WY/UT prefill (C = 32)
// ---------------------------------------------------------------------------

constexpr int kC = 32;
constexpr int kTP = kC + 8;
constexpr int kAP = kC + 4;
constexpr float kMaxTotalDecay = 160.0f;
constexpr float kMaxHalfChunkDrop = 76.0f;

template <int kD>
struct KdaPair {
  static constexpr int kKP = kD + 8;
  __nv_bfloat16 hi[kC][kKP];
  __nv_bfloat16 lo[kC][kKP];
};

struct KdaTilePair {
  __nv_bfloat16 hi[kC][kTP];
  __nv_bfloat16 lo[kC][kTP];
};

// Dynamic shared memory (40.14 KiB for kD=128, 24.14 KiB for kD=64) -> <= 49 KiB so
// 2 CTAs/SM fit on 100 KiB SMEM GPUs (e.g. 96 slots on 48 SMs -> all 64 heads in 1 wave):
//   a_buf.gc_stage: Step 1 coalesced g load staging, then
//   a_buf.kq:       K_shift (Step 2a-3a), then Q_shift (Step 2b-3b), then K_last (Step 3c-6)
//   b_buf.k_inv:    K_inv_shift (fast path Step 2a-3c), or
//   b_buf.gc:       cumulative log-decay (fallback path Step 2a-4), then
//   b_buf.tp:       {t, p} (Step 4-5)
//   u:              A, then Tu = T diag(beta)
//   glast_exp:      exp(gc[C-1, d])
//   gmid_exp:       exp(0.5 * gc[C-1, d]) (incoming-state midpoint shift)
template <int kD>
struct alignas(16) KdaChunkSmem {
  static constexpr int kGP = kD + 1;
  union {
    KdaPair<kD> kq;
    float gc_stage[kC][kGP];
  } a_buf;
  union {
    KdaPair<kD> k_inv;
    float gc[kC][kGP];
    struct {
      float t[kC][kAP];
      KdaTilePair p;
    } tp;
  } b_buf;
  union {
    float a[kC][kAP];
    KdaTilePair tu;
  } u;
  float glast_exp[kD];
  float gmid_exp[kD];
  float beta[kC];
  int fast_chunk;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ std::uint32_t Smem32(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void Ldsm4(std::uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(Smem32(p)));
}
__device__ __forceinline__ void Ldsm4T(std::uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(Smem32(p)));
}
__device__ __forceinline__ void Mma(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                    std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void Mma3(float (&c)[4], const std::uint32_t (&ah)[4],
                                     const std::uint32_t (&al)[4], std::uint32_t bh0,
                                     std::uint32_t bh1, std::uint32_t bl0, std::uint32_t bl1) {
  Mma(c, al, bh0, bh1);
  Mma(c, ah, bl0, bl1);
  Mma(c, ah, bh0, bh1);
}
__device__ __forceinline__ void Split(float x0, float x1, std::uint32_t& hi, std::uint32_t& lo) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
  const float2 hf = __bfloat1622float2(h);
  const __nv_bfloat162 l = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
  hi = *reinterpret_cast<const std::uint32_t*>(&h);
  lo = *reinterpret_cast<const std::uint32_t*>(&l);
}
__device__ __forceinline__ void Split1(float x, __nv_bfloat16& hi, __nv_bfloat16& lo) {
  const __nv_bfloat16 h = __float2bfloat16_rn(x);
  hi = h;
  lo = __float2bfloat16_rn(x - __bfloat162float(h));
}
__device__ __forceinline__ int TileMt(int idx) { return idx == 0 ? 0 : 1; }
__device__ __forceinline__ int TileNp(int idx) { return idx == 2 ? 1 : 0; }

template <int kThreads>
__device__ __forceinline__ void KdaSchurAndTu(float (&a_smem)[kC][kAP], float (&t_smem)[kC][kAP],
                                              KdaTilePair& tu, const float (&beta)[kC], int tid,
                                              int warp, int lane) {
  if (warp < 2 && lane < 16) {
    const int b0 = 16 * warp;
    const int cc = lane;
    float x[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      float acc = 0.0f;
#pragma unroll
      for (int j = 0; j < r; ++j) acc = fmaf(a_smem[b0 + r][b0 + j], x[j], acc);
      x[r] = r == cc ? 1.0f : (r < cc ? 0.0f : -acc);
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) t_smem[b0 + r][b0 + cc] = x[r];
  }
  __syncthreads();

  for (int idx = tid; idx < 256; idx += kThreads) {
    const int r = idx >> 4;
    const int cc = idx & 15;
    float acc = a_smem[16 + r][cc];
    for (int l = cc + 1; l < 16; ++l) {
      acc = fmaf(a_smem[16 + r][l], t_smem[l][cc], acc);
    }
    t_smem[r][16 + cc] = acc;
  }
  __syncthreads();
  for (int idx = tid; idx < 256; idx += kThreads) {
    const int r = idx >> 4;
    const int cc = idx & 15;
    float acc = t_smem[r][16 + cc];
    for (int l = 0; l < r; ++l) {
      acc = fmaf(t_smem[16 + r][16 + l], t_smem[l][16 + cc], acc);
    }
    t_smem[16 + r][cc] = -acc;
  }
  __syncthreads();

  for (int e = tid; e < kC * kC / 2; e += kThreads) {
    const int i = e / (kC / 2);
    const int j = 2 * (e % (kC / 2));
    std::uint32_t th = 0, tl = 0;
    Split(j <= i ? t_smem[i][j] * beta[j] : 0.0f,
          j + 1 <= i ? t_smem[i][j + 1] * beta[j + 1] : 0.0f, th, tl);
    *reinterpret_cast<std::uint32_t*>(&tu.hi[i][j]) = th;
    *reinterpret_cast<std::uint32_t*>(&tu.lo[i][j]) = tl;
  }
}

template <int kD, bool kFusedNormGate, typename DstT = float, typename ZT = float>
__device__ __forceinline__ void KdaStep5Output(const KdaStepArgs& a, const KdaTilePair& tu,
                                               const KdaTilePair& p_mat, float (&t_smem)[kC][kAP],
                                               const float (&r_in)[kC / 8][4],
                                               float (&o)[kC / 8][4], float (&vn)[kC / 8][4],
                                               int head, std::int64_t out_head,
                                               std::int64_t out_step, int t0, int n, int vw,
                                               int warp, int lane, int gi, int ti) {
  constexpr int kNT = kC / 8;
  constexpr int kWarps = kD / 16;
#pragma unroll
  for (int ks = 0; ks < kC / 16; ++ks) {
    std::uint32_t ah[4], al[4];
    Split(r_in[2 * ks][0], r_in[2 * ks][1], ah[0], al[0]);
    Split(r_in[2 * ks][2], r_in[2 * ks][3], ah[1], al[1]);
    Split(r_in[(2 * ks) + 1][0], r_in[(2 * ks) + 1][1], ah[2], al[2]);
    Split(r_in[(2 * ks) + 1][2], r_in[(2 * ks) + 1][3], ah[3], al[3]);
#pragma unroll
    for (int np = ks; np < kC / 16; ++np) {
      const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
      const int col = (16 * ks) + (((lane / 8) % 2) * 8);
      std::uint32_t bh[4], bl[4];
      Ldsm4(bh, &tu.hi[row][col]);
      Ldsm4(bl, &tu.lo[row][col]);
      Mma3(vn[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
      Mma3(vn[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
    }
  }

#pragma unroll
  for (int ks = 0; ks < kC / 16; ++ks) {
    std::uint32_t ah[4], al[4];
    Split(vn[2 * ks][0], vn[2 * ks][1], ah[0], al[0]);
    Split(vn[2 * ks][2], vn[2 * ks][3], ah[1], al[1]);
    Split(vn[(2 * ks) + 1][0], vn[(2 * ks) + 1][1], ah[2], al[2]);
    Split(vn[(2 * ks) + 1][2], vn[(2 * ks) + 1][3], ah[3], al[3]);
#pragma unroll
    for (int np = ks; np < kC / 16; ++np) {
      const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
      const int col = (16 * ks) + (((lane / 8) % 2) * 8);
      std::uint32_t bh[4], bl[4];
      Ldsm4(bh, &p_mat.hi[row][col]);
      Ldsm4(bl, &p_mat.lo[row][col]);
      Mma3(o[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
      Mma3(o[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
    }
  }

  if constexpr (kFusedNormGate) {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      float ss0 = (o[nt][0] * o[nt][0]) + (o[nt][2] * o[nt][2]);
      float ss1 = (o[nt][1] * o[nt][1]) + (o[nt][3] * o[nt][3]);
      ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);
      ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);
      ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16);
      ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
      ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
      ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
      if (gi == 0) {
        t_smem[(8 * nt) + (2 * ti)][warp] = ss0;
        t_smem[(8 * nt) + (2 * ti) + 1][warp] = ss1;
      }
    }
    __syncthreads();
    const int col0 = vw + gi;
    const int col1 = col0 + 8;
    const float nw0 = __ldg(a.norm_w + col0);
    const float nw1 = __ldg(a.norm_w + col1);
    const auto* z_ptr = static_cast<const ZT*>(a.z);
    auto* dst_ptr = static_cast<DstT*>(a.norm_dst);
    auto load_z = [&](std::int64_t idx) -> float {
      if constexpr (std::is_same_v<ZT, __nv_bfloat16>) {
        return __bfloat162float(__ldg(z_ptr + idx));
      } else {
        return __ldg(z_ptr + idx);
      }
    };
    auto store_dst = [&](std::int64_t idx, float val) {
      if constexpr (std::is_same_v<DstT, __nv_bfloat16>) {
        dst_ptr[idx] = __float2bfloat16_rn(val);
      } else if constexpr (std::is_same_v<DstT, __half>) {
        dst_ptr[idx] = __float2half_rn(val);
      } else {
        dst_ptr[idx] = val;
      }
    };
    auto gate_fn = [&](float zv) {
      const float sig = 1.0f / (1.0f + __expf(-zv));
      return a.gate_silu ? (zv * sig) : sig;
    };
    if constexpr (std::is_same_v<DstT, std::uint8_t>) {
      float m0[kNT];
      float m1[kNT];
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const int tok0 = (8 * nt) + (2 * ti);
        const int tok1 = tok0 + 1;
        float tot0 = 0.0f;
        float tot1 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          tot0 += t_smem[tok0][w];
          tot1 += t_smem[tok1][w];
        }
        const float inv0 = rsqrtf((tot0 * (1.0f / static_cast<float>(kD))) + a.norm_eps);
        const float inv1 = rsqrtf((tot1 * (1.0f / static_cast<float>(kD))) + a.norm_eps);
        float y00 = 0.0f;
        float y01 = 0.0f;
        float y10 = 0.0f;
        float y11 = 0.0f;
        if (tok0 < n) {
          const std::int64_t row0 = out_head + (static_cast<std::int64_t>(t0 + tok0) * out_step);
          y00 = o[nt][0] * inv0 * nw0 * gate_fn(load_z(row0 + col0));
          y01 = o[nt][2] * inv0 * nw1 * gate_fn(load_z(row0 + col1));
        }
        if (tok1 < n) {
          const std::int64_t row1 = out_head + (static_cast<std::int64_t>(t0 + tok1) * out_step);
          y10 = o[nt][1] * inv1 * nw0 * gate_fn(load_z(row1 + col0));
          y11 = o[nt][3] * inv1 * nw1 * gate_fn(load_z(row1 + col1));
        }
        o[nt][0] = y00;
        o[nt][2] = y01;
        o[nt][1] = y10;
        o[nt][3] = y11;
        float am0 = fmaxf(fabsf(y00), fabsf(y01));
        float am1 = fmaxf(fabsf(y10), fabsf(y11));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 4));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 8));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 16));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 4));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 8));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 16));
        m0[nt] = am0;
        m1[nt] = am1;
      }
      __syncthreads();
      if (gi == 0) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          t_smem[(8 * nt) + (2 * ti)][warp] = m0[nt];
          t_smem[(8 * nt) + (2 * ti) + 1][warp] = m1[nt];
        }
      }
      __syncthreads();
      const int pair_w = warp ^ 1;
      const bool write_scale = (warp & 1) == 0 && gi == 0;
      const std::uint64_t block_col =
          (static_cast<std::uint64_t>(head) * 4U) + static_cast<std::uint64_t>(warp >> 1);
      const std::uint64_t blocks_per_row = static_cast<std::uint64_t>(a.heads) * 4U;
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const int tok0 = (8 * nt) + (2 * ti);
        const int tok1 = tok0 + 1;
        if (tok0 < n) {
          const float amax0 = fmaxf(t_smem[tok0][warp], t_smem[tok0][pair_w]);
          const std::uint32_t e0 = mxfp8::ScaleCode(amax0);
          const float inv_s0 = mxfp8::InverseScale(e0);
          const std::int64_t row0 = out_head + (static_cast<std::int64_t>(t0 + tok0) * out_step);
          dst_ptr[row0 + col0] = static_cast<std::uint8_t>(
              __nv_cvt_float_to_fp8(o[nt][0] * inv_s0, __NV_SATFINITE, __NV_E4M3));
          dst_ptr[row0 + col1] = static_cast<std::uint8_t>(
              __nv_cvt_float_to_fp8(o[nt][2] * inv_s0, __NV_SATFINITE, __NV_E4M3));
          if (write_scale) {
            a.norm_scales[mxfp8::SfOffset(static_cast<std::uint64_t>(t0 + tok0), block_col,
                                          blocks_per_row)] = static_cast<std::uint8_t>(e0);
          }
        }
        if (tok1 < n) {
          const float amax1 = fmaxf(t_smem[tok1][warp], t_smem[tok1][pair_w]);
          const std::uint32_t e1 = mxfp8::ScaleCode(amax1);
          const float inv_s1 = mxfp8::InverseScale(e1);
          const std::int64_t row1 = out_head + (static_cast<std::int64_t>(t0 + tok1) * out_step);
          dst_ptr[row1 + col0] = static_cast<std::uint8_t>(
              __nv_cvt_float_to_fp8(o[nt][1] * inv_s1, __NV_SATFINITE, __NV_E4M3));
          dst_ptr[row1 + col1] = static_cast<std::uint8_t>(
              __nv_cvt_float_to_fp8(o[nt][3] * inv_s1, __NV_SATFINITE, __NV_E4M3));
          if (write_scale) {
            a.norm_scales[mxfp8::SfOffset(static_cast<std::uint64_t>(t0 + tok1), block_col,
                                          blocks_per_row)] = static_cast<std::uint8_t>(e1);
          }
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const int tok0 = (8 * nt) + (2 * ti);
        const int tok1 = tok0 + 1;
        float tot0 = 0.0f;
        float tot1 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          tot0 += t_smem[tok0][w];
          tot1 += t_smem[tok1][w];
        }
        const float inv0 = rsqrtf((tot0 * (1.0f / static_cast<float>(kD))) + a.norm_eps);
        const float inv1 = rsqrtf((tot1 * (1.0f / static_cast<float>(kD))) + a.norm_eps);
        if (tok0 < n) {
          const std::int64_t row0 = out_head + (static_cast<std::int64_t>(t0 + tok0) * out_step);
          const float z00 = load_z(row0 + col0);
          const float z01 = load_z(row0 + col1);
          store_dst(row0 + col0, o[nt][0] * inv0 * nw0 * gate_fn(z00));
          store_dst(row0 + col1, o[nt][2] * inv0 * nw1 * gate_fn(z01));
        }
        if (tok1 < n) {
          const std::int64_t row1 = out_head + (static_cast<std::int64_t>(t0 + tok1) * out_step);
          const float z10 = load_z(row1 + col0);
          const float z11 = load_z(row1 + col1);
          store_dst(row1 + col0, o[nt][1] * inv1 * nw0 * gate_fn(z10));
          store_dst(row1 + col1, o[nt][3] * inv1 * nw1 * gate_fn(z11));
        }
      }
    }
    return;
  }

  if (a.dst == nullptr) return;
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int tok = (8 * nt) + (2 * ti) + (e % 2);
      const int col = vw + gi + ((e / 2) * 8);
      if (tok < n) {
        a.dst[out_head + (static_cast<std::int64_t>(t0 + tok) * out_step) + col] = o[nt][e];
      }
    }
  }
}

template <int kD>
__device__ __forceinline__ void KdaStateUpdate(float (&hs)[kD / 8][4], const KdaPair<kD>& k_upd,
                                               const float (&vn)[kC / 8][4],
                                               const float (&glast_exp)[kD], int lane, int ti) {
  constexpr int kHS = kD / 8;
  constexpr int kKS = kD / 16;
  // Scale unshifted hs by exp(g_last) BEFORE accumulating vn * K_last^T so that
  // strong intra-chunk decay cannot lose precision against small decayed hs.
#pragma unroll
  for (int nt = 0; nt < kHS; ++nt) {
    const int kk = (8 * nt) + (2 * ti);
    const float d0 = glast_exp[kk];
    const float d1 = glast_exp[kk + 1];
    hs[nt][0] *= d0;
    hs[nt][1] *= d1;
    hs[nt][2] *= d0;
    hs[nt][3] *= d1;
  }
#pragma unroll
  for (int ks = 0; ks < kC / 16; ++ks) {
    std::uint32_t ah[4], al[4];
    Split(vn[2 * ks][0], vn[2 * ks][1], ah[0], al[0]);
    Split(vn[2 * ks][2], vn[2 * ks][3], ah[1], al[1]);
    Split(vn[(2 * ks) + 1][0], vn[(2 * ks) + 1][1], ah[2], al[2]);
    Split(vn[(2 * ks) + 1][2], vn[(2 * ks) + 1][3], ah[3], al[3]);
#pragma unroll
    for (int np = 0; np < kKS; ++np) {
      const int row = (16 * ks) + (lane % 8) + (((lane / 8) % 2) * 8);
      const int col = (16 * np) + ((lane / 16) * 8);
      std::uint32_t bh[4], bl[4];
      Ldsm4T(bh, &k_upd.hi[row][col]);
      Ldsm4T(bl, &k_upd.lo[row][col]);
      Mma3(hs[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
      Mma3(hs[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
    }
  }
}
__device__ __forceinline__ float4 LoadConvX4(const void* base, int x_type, std::int64_t off) {
  if (x_type == 0) {
    return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(base) + off));
  }
  if (x_type == 1) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(base) + off));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  }
  const uint2 raw =
      __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(base) + off));
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 LoadConvW4(const KdaStepArgs& a, int ch_idx) {
  const float* wp = a.conv_w + (static_cast<std::int64_t>(ch_idx) * 4);
  if (a.conv_w_aligned16) {
    return __ldg(reinterpret_cast<const float4*>(wp));
  }
  return make_float4(__ldg(wp), __ldg(wp + 1), __ldg(wp + 2), __ldg(wp + 3));
}

__device__ __forceinline__ float4 LoadConvInput4(const KdaStepArgs& a, int c, int t_abs) {
  if (t_abs < 0) {
    const int tap = t_abs + 3;
    return make_float4(__ldg(a.conv_hist + (static_cast<std::int64_t>(c + 0) * 3) + tap),
                       __ldg(a.conv_hist + (static_cast<std::int64_t>(c + 1) * 3) + tap),
                       __ldg(a.conv_hist + (static_cast<std::int64_t>(c + 2) * 3) + tap),
                       __ldg(a.conv_hist + (static_cast<std::int64_t>(c + 3) * 3) + tap));
  }
  return LoadConvX4(a.conv_x, a.conv_x_type,
                    (static_cast<std::int64_t>(t_abs) * a.conv_channels) + c);
}

__device__ __forceinline__ float ConvSilu4(float a0, float a1, float a2, float a3,
                                           const float4& w) {
  float sum = fmaf(a0, w.x, 0.0f);
  sum = fmaf(a1, w.y, sum);
  sum = fmaf(a2, w.z, sum);
  sum = fmaf(a3, w.w, sum);
  return sum / (1.0f + expf(-sum));
}

// Compute 4-tap causal conv1d + SiLU (+ optional L2 norm for Q/K) for one 128-wide head over
// a 32-token chunk (8 warps x 4 consecutive tokens/warp, 32 lanes x 4 channels/lane) into SMEM.
template <bool kIsQk>
__device__ __forceinline__ void ComputeConvHead(const KdaStepArgs& a,
                                                float (&dst)[kC][KdaChunkSmem<128>::kGP],
                                                int c_base, int t0, int n, int warp, int lane) {
  const int d4 = lane * 4;
  const int c = c_base + d4;
  const int tok_base = warp * 4;
  const float4 w0 = LoadConvW4(a, c + 0);
  const float4 w1 = LoadConvW4(a, c + 1);
  const float4 w2 = LoadConvW4(a, c + 2);
  const float4 w3 = LoadConvW4(a, c + 3);
  float4 in0 =
      tok_base < n ? LoadConvInput4(a, c, t0 + tok_base - 3) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 in1 =
      tok_base < n ? LoadConvInput4(a, c, t0 + tok_base - 2) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 in2 =
      tok_base < n ? LoadConvInput4(a, c, t0 + tok_base - 1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int tok = tok_base + u;
    if (tok >= n) {
      dst[tok][d4 + 0] = 0.0f;
      dst[tok][d4 + 1] = 0.0f;
      dst[tok][d4 + 2] = 0.0f;
      dst[tok][d4 + 3] = 0.0f;
      continue;
    }
    const float4 in3 = LoadConvInput4(a, c, t0 + tok);
    float y0 = ConvSilu4(in0.x, in1.x, in2.x, in3.x, w0);
    float y1 = ConvSilu4(in0.y, in1.y, in2.y, in3.y, w1);
    float y2 = ConvSilu4(in0.z, in1.z, in2.z, in3.z, w2);
    float y3 = ConvSilu4(in0.w, in1.w, in2.w, in3.w, w3);
    if constexpr (kIsQk) {
      float ss = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
      ss = WarpSum(ss);
      const float sc = rsqrtf((ss * (1.0f / 128.0f)) + a.conv_eps) * a.conv_scale;
      y0 *= sc;
      y1 *= sc;
      y2 *= sc;
      y3 *= sc;
    }
    dst[tok][d4 + 0] = y0;
    dst[tok][d4 + 1] = y1;
    dst[tok][d4 + 2] = y2;
    dst[tok][d4 + 3] = y3;
    in0 = in1;
    in1 = in2;
    in2 = in3;
  }
}

// Single-token warp-wide conv1d + SiLU + L2 norm for the rare !fast fallback path.
template <bool kIsQk>
__device__ __forceinline__ float4 EvalConvRow4(const KdaStepArgs& a, int c_base, int t_abs,
                                               int lane) {
  const int c = c_base + (lane * 4);
  const float4 w0 = LoadConvW4(a, c + 0);
  const float4 w1 = LoadConvW4(a, c + 1);
  const float4 w2 = LoadConvW4(a, c + 2);
  const float4 w3 = LoadConvW4(a, c + 3);
  const float4 in0 = LoadConvInput4(a, c, t_abs - 3);
  const float4 in1 = LoadConvInput4(a, c, t_abs - 2);
  const float4 in2 = LoadConvInput4(a, c, t_abs - 1);
  const float4 in3 = LoadConvInput4(a, c, t_abs);
  float y0 = ConvSilu4(in0.x, in1.x, in2.x, in3.x, w0);
  float y1 = ConvSilu4(in0.y, in1.y, in2.y, in3.y, w1);
  float y2 = ConvSilu4(in0.z, in1.z, in2.z, in3.z, w2);
  float y3 = ConvSilu4(in0.w, in1.w, in2.w, in3.w, w3);
  if constexpr (kIsQk) {
    float ss = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
    ss = WarpSum(ss);
    const float sc = rsqrtf((ss * (1.0f / 128.0f)) + a.conv_eps) * a.conv_scale;
    y0 *= sc;
    y1 *= sc;
    y2 *= sc;
    y3 *= sc;
  }
  return make_float4(y0, y1, y2, y3);
}
#endif

template <int kD, bool kFusedNormGate = false, typename DstT = float, typename ZT = float,
          bool kFusedDecayGate = false, bool kFusedConv = false>
__global__ void __launch_bounds__(kD * 2, 2) KdaChunkKernel(const KdaStepArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = kD / 16;
  constexpr int kThreads = 32 * kWarps;
  constexpr int kHS = kD / 8;
  constexpr int kKS = kD / 16;
  constexpr int kNT = kC / 8;
  static_assert(kD == 64 || kD == 128);
  static_assert(!kFusedNormGate || kD == 128);
  static_assert(!kFusedConv || kD == 128);

  extern __shared__ __align__(16) std::uint8_t raw_smem[];
  auto& s = *reinterpret_cast<KdaChunkSmem<kD>*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int gi = lane / 4;
  const int ti = lane % 4;

  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.z);
  const int hq = h % a.qk_heads;
  const int bq = b / a.rq3;
  const int vw = 16 * warp;

  const std::int64_t sbase = ((static_cast<std::int64_t>(b) * a.heads) + h) * kD * kD;
  ggml_cuda_pdl_sync();
  float hs[kHS][4];
  {
    const float* s0 = a.state_in + sbase;
#pragma unroll
    for (int nt = 0; nt < kHS; ++nt) {
      const int kk = (8 * nt) + (2 * ti);
      const float2 lo =
          *reinterpret_cast<const float2*>(s0 + (static_cast<std::int64_t>(vw + gi) * kD) + kk);
      const float2 hi =
          *reinterpret_cast<const float2*>(s0 + (static_cast<std::int64_t>(vw + gi + 8) * kD) + kk);
      hs[nt][0] = lo.x;
      hs[nt][1] = lo.y;
      hs[nt][2] = hi.x;
      hs[nt][3] = hi.y;
    }
  }

  const std::int64_t q_head = (static_cast<std::int64_t>(bq) * a.sq3) + (hq * a.sq1);
  const std::int64_t v_head = (static_cast<std::int64_t>(b) * a.sv3) + (h * a.sv1);
  const int q_cbase = hq * kD;
  const int k_cbase = (a.qk_heads + hq) * kD;
  const int v_cbase = ((2 * a.qk_heads) + h) * kD;
  const std::int64_t gb_head = (static_cast<std::int64_t>(b) * a.tokens * a.heads) + h;
  const std::int64_t out_head = gb_head * kD;
  const std::int64_t out_step = static_cast<std::int64_t>(a.heads) * kD;

  const int chunks = (a.tokens + kC - 1) / kC;
  constexpr int kGVecs = kC * (kD / 4);

  for (int c = 0; c < chunks; ++c) {
    const int t0 = c * kC;
    const int n = min(kC, a.tokens - t0);

    // 1. Load g[0..n-1] into a_buf.gc_stage and beta[0..n-1]; zero-pad past n.
    if (tid == 0) {
      s.fast_chunk = 1;
    }
    if (tid < kC) {
      s.beta[tid] =
          tid < n ? __ldg(a.beta + gb_head + (static_cast<std::int64_t>(t0 + tid) * a.heads))
                  : 0.0f;
    }
    for (int i = tid; i < kGVecs; i += kThreads) {
      const int tok = i / (kD / 4);
      const int c4 = i % (kD / 4);
      float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (tok < n) {
        const std::int64_t g_off =
            ((gb_head + (static_cast<std::int64_t>(t0 + tok) * a.heads)) * kD) + (4 * c4);
        gv = __ldg(reinterpret_cast<const float4*>(a.g + g_off));
        if constexpr (kFusedDecayGate) {
          const int t_abs = t0 + tok;
          float4 db{};
          if (a.decay_dt_b_d1) {
            const std::int64_t off = a.decay_dt_b_t1
                                         ? static_cast<std::int64_t>(h)
                                         : (static_cast<std::int64_t>(t_abs) * a.heads) + h;
            const float sv = __ldg(a.decay_dt_b + off);
            db = make_float4(sv, sv, sv, sv);
          } else {
            const std::int64_t off =
                a.decay_dt_b_t1
                    ? (static_cast<std::int64_t>(h) * kD) + (4 * c4)
                    : (((static_cast<std::int64_t>(t_abs) * a.heads) + h) * kD) + (4 * c4);
            db = __ldg(reinterpret_cast<const float4*>(a.decay_dt_b + off));
          }
          float4 av{};
          if (a.decay_a_d1) {
            const std::int64_t off = a.decay_a_t1
                                         ? static_cast<std::int64_t>(h)
                                         : (static_cast<std::int64_t>(t_abs) * a.heads) + h;
            const float sv = __ldg(a.decay_a_in + off) * a.decay_a_scale;
            av = make_float4(sv, sv, sv, sv);
          } else {
            const std::int64_t off =
                a.decay_a_t1 ? (static_cast<std::int64_t>(h) * kD) + (4 * c4)
                             : (((static_cast<std::int64_t>(t_abs) * a.heads) + h) * kD) + (4 * c4);
            const float4 rv = __ldg(reinterpret_cast<const float4*>(a.decay_a_in + off));
            av = make_float4(rv.x * a.decay_a_scale, rv.y * a.decay_a_scale, rv.z * a.decay_a_scale,
                             rv.w * a.decay_a_scale);
          }
          const auto decay_eval = [&](float xv, float dbv, float avv) {
            const float z = (xv + dbv) * avv;
            return a.decay_out_scale * (1.0f / (1.0f + expf(-z)));
          };
          gv = make_float4(decay_eval(gv.x, db.x, av.x), decay_eval(gv.y, db.y, av.y),
                           decay_eval(gv.z, db.z, av.z), decay_eval(gv.w, db.w, av.w));
        }
      }
      s.a_buf.gc_stage[tok][(4 * c4) + 0] = gv.x;
      s.a_buf.gc_stage[tok][(4 * c4) + 1] = gv.y;
      s.a_buf.gc_stage[tok][(4 * c4) + 2] = gv.z;
      s.a_buf.gc_stage[tok][(4 * c4) + 3] = gv.w;
    }
    __syncthreads();

    // Per-channel warp prefix sum over the 32 tokens into per-thread registers gc_reg[kChPerWarp]
    // (16 floats/thread for kD=128 and kD=64), eliminating persistent s.gc in SMEM on fast path.
    constexpr int kChPerWarp = kD / kWarps;
    const int d0 = warp * kChPerWarp;
    float gc_reg[kChPerWarp];
    {
      bool ok_chunk = true;
#pragma unroll
      for (int dc = 0; dc < kChPerWarp; ++dc) {
        const int d = d0 + dc;
        const float raw = s.a_buf.gc_stage[lane][d];
        float val = raw;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const float up = __shfl_up_sync(0xffffffffu, val, o);
          if (lane >= o) val += up;
        }
        gc_reg[dc] = val;
        const float g0 = __shfl_sync(0xffffffffu, val, 0);
        const float g15 = __shfl_sync(0xffffffffu, val, 15);
        const float g16 = __shfl_sync(0xffffffffu, val, 16);
        const float g_last = __shfl_sync(0xffffffffu, val, 31);
        if (!(raw <= 0.0f && -g_last <= kMaxTotalDecay && (g0 - g15) <= kMaxHalfChunkDrop &&
              (g16 - g_last) <= kMaxHalfChunkDrop)) {
          ok_chunk = false;
        }
        if (lane == 31) {
          s.glast_exp[d] = __expf(val);
          s.gmid_exp[d] = __expf(0.5f * val);
        }
      }
      if (!__all_sync(0xffffffffu, ok_chunk) && lane == 0) {
        atomicAnd(&s.fast_chunk, 0);
      }
    }
    __syncthreads();

    const bool fast = s.fast_chunk != 0;

    // 2a. Load k once: form K_shift in s.a_buf.kq and K_inv_shift in s.b_buf.k_inv (fast path)
    //     or unshifted K_tilde in s.a_buf.kq + save gc into s.b_buf.gc (fallback path).
    {
      float4 kr_cached[kFusedConv ? (kChPerWarp / 4) : 1];
      if constexpr (kFusedConv) {
        ComputeConvHead<true>(a, s.b_buf.gc, k_cbase, t0, n, warp, lane);
        __syncthreads();
#pragma unroll
        for (int g4 = 0; g4 < kChPerWarp / 4; ++g4) {
          const int dc = 4 * g4;
          kr_cached[g4] = make_float4(s.b_buf.gc[lane][d0 + dc + 0], s.b_buf.gc[lane][d0 + dc + 1],
                                      s.b_buf.gc[lane][d0 + dc + 2], s.b_buf.gc[lane][d0 + dc + 3]);
        }
        __syncthreads();
      }
      const std::int64_t k_row =
          lane < n ? (q_head + (static_cast<std::int64_t>(t0 + lane) * a.sq2) + d0) : 0;
#pragma unroll
      for (int g4 = 0; g4 < kChPerWarp / 4; ++g4) {
        const int dc = 4 * g4;
        const float g0 = gc_reg[dc + 0];
        const float g1 = gc_reg[dc + 1];
        const float g2 = gc_reg[dc + 2];
        const float g3 = gc_reg[dc + 3];
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 ki = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (fast) {
          const float c0 = 0.5f * __shfl_sync(0xffffffffu, g0, 31);
          const float c1 = 0.5f * __shfl_sync(0xffffffffu, g1, 31);
          const float c2 = 0.5f * __shfl_sync(0xffffffffu, g2, 31);
          const float c3 = 0.5f * __shfl_sync(0xffffffffu, g3, 31);
          if (lane < n) {
            float4 kr;
            if constexpr (kFusedConv) {
              kr = kr_cached[g4];
            } else {
              kr = __ldg(reinterpret_cast<const float4*>(a.k + k_row + dc));
            }
            kv = make_float4(kr.x * __expf(g0 - c0), kr.y * __expf(g1 - c1), kr.z * __expf(g2 - c2),
                             kr.w * __expf(g3 - c3));
            ki = make_float4(kr.x * __expf(c0 - g0), kr.y * __expf(c1 - g1), kr.z * __expf(c2 - g2),
                             kr.w * __expf(c3 - g3));
          }
        } else {
          s.b_buf.gc[lane][d0 + dc + 0] = g0;
          s.b_buf.gc[lane][d0 + dc + 1] = g1;
          s.b_buf.gc[lane][d0 + dc + 2] = g2;
          s.b_buf.gc[lane][d0 + dc + 3] = g3;
          if (lane < n) {
            float4 kr;
            if constexpr (kFusedConv) {
              kr = kr_cached[g4];
            } else {
              kr = __ldg(reinterpret_cast<const float4*>(a.k + k_row + dc));
            }
            kv = make_float4(kr.x * __expf(g0), kr.y * __expf(g1), kr.z * __expf(g2),
                             kr.w * __expf(g3));
          }
        }
        std::uint32_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
        Split(kv.x, kv.y, h0, l0);
        Split(kv.z, kv.w, h1, l1);
        *reinterpret_cast<uint2*>(&s.a_buf.kq.hi[lane][d0 + dc]) = make_uint2(h0, h1);
        *reinterpret_cast<uint2*>(&s.a_buf.kq.lo[lane][d0 + dc]) = make_uint2(l0, l1);
        if (fast) {
          Split(ki.x, ki.y, h0, l0);
          Split(ki.z, ki.w, h1, l1);
          *reinterpret_cast<uint2*>(&s.b_buf.k_inv.hi[lane][d0 + dc]) = make_uint2(h0, h1);
          *reinterpret_cast<uint2*>(&s.b_buf.k_inv.lo[lane][d0 + dc]) = make_uint2(l0, l1);
        }
      }
    }
    __syncthreads();

    // 3a. K products: A = strictly lower beta_i (K_shift_i . K_inv_j) into s.u.a (fast path)
    //     and Y = S^T K_shift^T into registers y, then R = V^T - Y.
    if (fast && warp < 3) {
      const int mt = TileMt(warp);
      const int np = TileNp(warp);
      float aacc[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < kKS; ++ks) {
        const int ar = (16 * mt) + (lane % 8) + (((lane / 8) % 2) * 8);
        const int ac = (16 * ks) + ((lane / 16) * 8);
        const int br = (16 * np) + (lane % 8) + ((lane / 16) * 8);
        const int bc = (16 * ks) + (((lane / 8) % 2) * 8);
        std::uint32_t ah[4], al[4], bh[4], bl[4];
        Ldsm4(ah, &s.a_buf.kq.hi[ar][ac]);
        Ldsm4(al, &s.a_buf.kq.lo[ar][ac]);
        Ldsm4(bh, &s.b_buf.k_inv.hi[br][bc]);
        Ldsm4(bl, &s.b_buf.k_inv.lo[br][bc]);
        Mma3(aacc[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(aacc[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const int i = (16 * mt) + gi + (hi * 8);
          const int j = (16 * np) + (8 * nt) + (2 * ti);
          const float bv = s.beta[i];
          s.u.a[i][j] = i > j ? aacc[nt][2 * hi] * bv : 0.0f;
          s.u.a[i][j + 1] = i > j + 1 ? aacc[nt][(2 * hi) + 1] * bv : 0.0f;
        }
      }
    }

    float y[kNT][4] = {};
#pragma unroll
    for (int ks = 0; ks < kKS; ++ks) {
      const int kk0 = (16 * ks) + (2 * ti);
      const int kk1 = kk0 + 8;
      const float m00 = fast ? s.gmid_exp[kk0] : 1.0f;
      const float m01 = fast ? s.gmid_exp[kk0 + 1] : 1.0f;
      const float m10 = fast ? s.gmid_exp[kk1] : 1.0f;
      const float m11 = fast ? s.gmid_exp[kk1 + 1] : 1.0f;
      std::uint32_t ah[4], al[4];
      Split(hs[2 * ks][0] * m00, hs[2 * ks][1] * m01, ah[0], al[0]);
      Split(hs[2 * ks][2] * m00, hs[2 * ks][3] * m01, ah[1], al[1]);
      Split(hs[(2 * ks) + 1][0] * m10, hs[(2 * ks) + 1][1] * m11, ah[2], al[2]);
      Split(hs[(2 * ks) + 1][2] * m10, hs[(2 * ks) + 1][3] * m11, ah[3], al[3]);
#pragma unroll
      for (int np = 0; np < kC / 16; ++np) {
        const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
        const int col = (16 * ks) + (((lane / 8) % 2) * 8);
        std::uint32_t bh[4], bl[4];
        Ldsm4(bh, &s.a_buf.kq.hi[row][col]);
        Ldsm4(bl, &s.a_buf.kq.lo[row][col]);
        Mma3(y[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(y[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }
    if constexpr (kFusedConv) {
      __syncthreads();  // K_shift in s.a_buf.kq is dead; reuse s.a_buf.gc_stage for V conv
      ComputeConvHead<false>(a, s.a_buf.gc_stage, v_cbase, t0, n, warp, lane);
      __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      const int tok0 = (8 * nt) + (2 * ti);
      const int tok1 = tok0 + 1;
      const int col0 = vw + gi;
      const int col1 = col0 + 8;
      float vr0 = 0.0f, vr1 = 0.0f, vr2 = 0.0f, vr3 = 0.0f;
      if constexpr (kFusedConv) {
        if (tok0 < n) {
          vr0 = s.a_buf.gc_stage[tok0][col0];
          vr2 = s.a_buf.gc_stage[tok0][col1];
        }
        if (tok1 < n) {
          vr1 = s.a_buf.gc_stage[tok1][col0];
          vr3 = s.a_buf.gc_stage[tok1][col1];
        }
      } else {
        if (tok0 < n) {
          const std::int64_t r0 = v_head + (static_cast<std::int64_t>(t0 + tok0) * a.sv2);
          vr0 = __ldg(a.v + r0 + col0);
          vr2 = __ldg(a.v + r0 + col1);
        }
        if (tok1 < n) {
          const std::int64_t r1 = v_head + (static_cast<std::int64_t>(t0 + tok1) * a.sv2);
          vr1 = __ldg(a.v + r1 + col0);
          vr3 = __ldg(a.v + r1 + col1);
        }
      }
      y[nt][0] = vr0 - y[nt][0];
      y[nt][1] = vr1 - y[nt][1];
      y[nt][2] = vr2 - y[nt][2];
      y[nt][3] = vr3 - y[nt][3];
    }
    __syncthreads();  // K_shift / V conv in s.a_buf is dead; s.u.a is complete (fast path)

    // 2b. Load q once: form Q_shift (fast) or Q_tilde (fallback) into s.a_buf.kq.
    //     gc_reg[] dies immediately after this block, before O/P registers become live.
    {
      float4 qr_cached[kFusedConv ? (kChPerWarp / 4) : 1];
      if constexpr (kFusedConv) {
        ComputeConvHead<true>(a, s.a_buf.gc_stage, q_cbase, t0, n, warp, lane);
        __syncthreads();
#pragma unroll
        for (int g4 = 0; g4 < kChPerWarp / 4; ++g4) {
          const int dc = 4 * g4;
          qr_cached[g4] =
              make_float4(s.a_buf.gc_stage[lane][d0 + dc + 0], s.a_buf.gc_stage[lane][d0 + dc + 1],
                          s.a_buf.gc_stage[lane][d0 + dc + 2], s.a_buf.gc_stage[lane][d0 + dc + 3]);
        }
        __syncthreads();
      }
      const std::int64_t q_row =
          lane < n ? (q_head + (static_cast<std::int64_t>(t0 + lane) * a.sq2) + d0) : 0;
#pragma unroll
      for (int g4 = 0; g4 < kChPerWarp / 4; ++g4) {
        const int dc = 4 * g4;
        const float g0 = gc_reg[dc + 0];
        const float g1 = gc_reg[dc + 1];
        const float g2 = gc_reg[dc + 2];
        const float g3 = gc_reg[dc + 3];
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (fast) {
          const float c0 = 0.5f * __shfl_sync(0xffffffffu, g0, 31);
          const float c1 = 0.5f * __shfl_sync(0xffffffffu, g1, 31);
          const float c2 = 0.5f * __shfl_sync(0xffffffffu, g2, 31);
          const float c3 = 0.5f * __shfl_sync(0xffffffffu, g3, 31);
          if (lane < n) {
            float4 qr;
            if constexpr (kFusedConv) {
              qr = qr_cached[g4];
            } else {
              qr = __ldg(reinterpret_cast<const float4*>(a.q + q_row + dc));
            }
            qv = make_float4(qr.x * __expf(g0 - c0), qr.y * __expf(g1 - c1), qr.z * __expf(g2 - c2),
                             qr.w * __expf(g3 - c3));
          }
        } else if (lane < n) {
          float4 qr;
          if constexpr (kFusedConv) {
            qr = qr_cached[g4];
          } else {
            qr = __ldg(reinterpret_cast<const float4*>(a.q + q_row + dc));
          }
          qv = make_float4(qr.x * __expf(g0), qr.y * __expf(g1), qr.z * __expf(g2),
                           qr.w * __expf(g3));
        }
        std::uint32_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
        Split(qv.x, qv.y, h0, l0);
        Split(qv.z, qv.w, h1, l1);
        *reinterpret_cast<uint2*>(&s.a_buf.kq.hi[lane][d0 + dc]) = make_uint2(h0, h1);
        *reinterpret_cast<uint2*>(&s.a_buf.kq.lo[lane][d0 + dc]) = make_uint2(l0, l1);
      }
    }
    __syncthreads();

    // 3b. Q products: P = lower-or-diag scale (Q_shift_i . K_inv_j) into pacc (fast path)
    //     and O = scale * (S^T Q_shift^T) into registers o.
    float pacc[2][4] = {};
    if (fast && warp < 3) {
      const int mt = TileMt(warp);
      const int np = TileNp(warp);
#pragma unroll
      for (int ks = 0; ks < kKS; ++ks) {
        const int ar = (16 * mt) + (lane % 8) + (((lane / 8) % 2) * 8);
        const int ac = (16 * ks) + ((lane / 16) * 8);
        const int br = (16 * np) + (lane % 8) + ((lane / 16) * 8);
        const int bc = (16 * ks) + (((lane / 8) % 2) * 8);
        std::uint32_t ah[4], al[4], bh[4], bl[4];
        Ldsm4(ah, &s.a_buf.kq.hi[ar][ac]);
        Ldsm4(al, &s.a_buf.kq.lo[ar][ac]);
        Ldsm4(bh, &s.b_buf.k_inv.hi[br][bc]);
        Ldsm4(bl, &s.b_buf.k_inv.lo[br][bc]);
        Mma3(pacc[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(pacc[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }

    float o[kNT][4] = {};
#pragma unroll
    for (int ks = 0; ks < kKS; ++ks) {
      const int kk0 = (16 * ks) + (2 * ti);
      const int kk1 = kk0 + 8;
      const float m00 = fast ? s.gmid_exp[kk0] : 1.0f;
      const float m01 = fast ? s.gmid_exp[kk0 + 1] : 1.0f;
      const float m10 = fast ? s.gmid_exp[kk1] : 1.0f;
      const float m11 = fast ? s.gmid_exp[kk1 + 1] : 1.0f;
      std::uint32_t ah[4], al[4];
      Split(hs[2 * ks][0] * m00, hs[2 * ks][1] * m01, ah[0], al[0]);
      Split(hs[2 * ks][2] * m00, hs[2 * ks][3] * m01, ah[1], al[1]);
      Split(hs[(2 * ks) + 1][0] * m10, hs[(2 * ks) + 1][1] * m11, ah[2], al[2]);
      Split(hs[(2 * ks) + 1][2] * m10, hs[(2 * ks) + 1][3] * m11, ah[3], al[3]);
#pragma unroll
      for (int np = 0; np < kC / 16; ++np) {
        const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
        const int col = (16 * ks) + (((lane / 8) % 2) * 8);
        std::uint32_t bh[4], bl[4];
        Ldsm4(bh, &s.a_buf.kq.hi[row][col]);
        Ldsm4(bl, &s.a_buf.kq.lo[row][col]);
        Mma3(o[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(o[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      o[nt][0] *= a.scale;
      o[nt][1] *= a.scale;
      o[nt][2] *= a.scale;
      o[nt][3] *= a.scale;
    }
    __syncthreads();  // Q_shift in s.a_buf.kq is dead

    // 4. Form K_last in s.a_buf.kq and P in s.b_buf.tp.p (fast: K_last = K_inv_shift * gmid_exp
    //    with zero HBM re-read of k and zero expf; fallback: exact FP32 A, P, K_last).
    if (fast) {
      for (int i = tid; i < kC * (kD / 2); i += kThreads) {
        const int tok = i / (kD / 2);
        const int c2 = 2 * (i % (kD / 2));
        const __nv_bfloat162 hi2 =
            *reinterpret_cast<const __nv_bfloat162*>(&s.b_buf.k_inv.hi[tok][c2]);
        const __nv_bfloat162 lo2 =
            *reinterpret_cast<const __nv_bfloat162*>(&s.b_buf.k_inv.lo[tok][c2]);
        const float2 hf = __bfloat1622float2(hi2);
        const float2 lf = __bfloat1622float2(lo2);
        const float v0 = (hf.x + lf.x) * s.gmid_exp[c2];
        const float v1 = (hf.y + lf.y) * s.gmid_exp[c2 + 1];
        std::uint32_t kh = 0, kl = 0;
        Split(v0, v1, kh, kl);
        *reinterpret_cast<std::uint32_t*>(&s.a_buf.kq.hi[tok][c2]) = kh;
        *reinterpret_cast<std::uint32_t*>(&s.a_buf.kq.lo[tok][c2]) = kl;
      }
      __syncthreads();  // s.b_buf.k_inv is now dead -> safe to write s.b_buf.tp

      // Zero upper-right 16x16 block of P.
      for (int idx = tid; idx < 128; idx += kThreads) {
        const int r = idx / 8;
        const int c2 = 16 + (2 * (idx % 8));
        *reinterpret_cast<std::uint32_t*>(&s.b_buf.tp.p.hi[r][c2]) = 0U;
        *reinterpret_cast<std::uint32_t*>(&s.b_buf.tp.p.lo[r][c2]) = 0U;
      }
      if (warp < 3) {
        const int mt = TileMt(warp);
        const int np = TileNp(warp);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int i = (16 * mt) + gi + (hi * 8);
            const int j = (16 * np) + (8 * nt) + (2 * ti);
            const float p0 = i >= j ? pacc[nt][2 * hi] * a.scale : 0.0f;
            const float p1 = i >= j + 1 ? pacc[nt][(2 * hi) + 1] * a.scale : 0.0f;
            std::uint32_t ph = 0, pl = 0;
            Split(p0, p1, ph, pl);
            *reinterpret_cast<std::uint32_t*>(&s.b_buf.tp.p.hi[i][j]) = ph;
            *reinterpret_cast<std::uint32_t*>(&s.b_buf.tp.p.lo[i][j]) = pl;
          }
        }
      }
    } else {
      // Exact FP32 fallback: stage P in dead s.a_buf.kq while reading s.b_buf.gc, save P in
      // registers, build K_last into s.a_buf.kq, then scatter P into s.b_buf.tp.p.
      auto& p_tmp = *reinterpret_cast<KdaTilePair*>(&s.a_buf.kq);
      for (int pair_idx = warp; pair_idx < kC * kC; pair_idx += kWarps) {
        const int i = pair_idx / kC;
        const int j = pair_idx % kC;
        if (i < j || i >= n || j >= n) {
          if (lane == 0) {
            s.u.a[i][j] = 0.0f;
            p_tmp.hi[i][j] = __float2bfloat16_rn(0.0f);
            p_tmp.lo[i][j] = __float2bfloat16_rn(0.0f);
          }
          continue;
        }
        float ak = 0.0f, pq = 0.0f;
        if constexpr (kFusedConv) {
          const float4 kj4 = EvalConvRow4<true>(a, k_cbase, t0 + j, lane);
          const float4 ki4 =
              i > j ? EvalConvRow4<true>(a, k_cbase, t0 + i, lane) : make_float4(0, 0, 0, 0);
          const float4 qi4 = EvalConvRow4<true>(a, q_cbase, t0 + i, lane);
          const int d4 = lane * 4;
          const float e0 = expf(s.b_buf.gc[i][d4 + 0] - s.b_buf.gc[j][d4 + 0]);
          const float e1 = expf(s.b_buf.gc[i][d4 + 1] - s.b_buf.gc[j][d4 + 1]);
          const float e2 = expf(s.b_buf.gc[i][d4 + 2] - s.b_buf.gc[j][d4 + 2]);
          const float e3 = expf(s.b_buf.gc[i][d4 + 3] - s.b_buf.gc[j][d4 + 3]);
          const float k0 = kj4.x * e0;
          const float k1 = kj4.y * e1;
          const float k2 = kj4.z * e2;
          const float k3 = kj4.w * e3;
          if (i > j) {
            ak = fmaf(ki4.x, k0, fmaf(ki4.y, k1, fmaf(ki4.z, k2, ki4.w * k3)));
          }
          pq = fmaf(qi4.x, k0, fmaf(qi4.y, k1, fmaf(qi4.z, k2, qi4.w * k3)));
        } else {
          const std::int64_t row_i = q_head + (static_cast<std::int64_t>(t0 + i) * a.sq2);
          const std::int64_t row_j = q_head + (static_cast<std::int64_t>(t0 + j) * a.sq2);
          for (int d = lane; d < kD; d += 32) {
            const float e = expf(s.b_buf.gc[i][d] - s.b_buf.gc[j][d]);
            const float kj = __ldg(a.k + row_j + d) * e;
            if (i > j) ak = fmaf(__ldg(a.k + row_i + d), kj, ak);
            pq = fmaf(__ldg(a.q + row_i + d), kj, pq);
          }
        }
        if (i > j) ak = WarpSum(ak);
        pq = WarpSum(pq);
        if (lane == 0) {
          s.u.a[i][j] = i > j ? ak * s.beta[i] : 0.0f;
          Split1(pq * a.scale, p_tmp.hi[i][j], p_tmp.lo[i][j]);
        }
      }
      __syncthreads();
      constexpr int kPWords = sizeof(KdaTilePair) / sizeof(std::uint32_t);
      constexpr int kPPerThread = kPWords / kThreads;
      static_assert(kPWords % kThreads == 0);
      std::uint32_t p_save[kPPerThread];
      const auto* p_src = reinterpret_cast<const std::uint32_t*>(&p_tmp);
#pragma unroll
      for (int w = 0; w < kPPerThread; ++w) {
        p_save[w] = p_src[tid + (w * kThreads)];
      }
      __syncthreads();
      if constexpr (kFusedConv) {
        const int tok_base = warp * 4;
        const int c4 = lane;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int tok = tok_base + u;
          float4 kl = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (tok < n) {
            const float4 kr = EvalConvRow4<true>(a, k_cbase, t0 + tok, lane);
            const float d0_f = s.b_buf.gc[kC - 1][(4 * c4) + 0] - s.b_buf.gc[tok][(4 * c4) + 0];
            const float d1_f = s.b_buf.gc[kC - 1][(4 * c4) + 1] - s.b_buf.gc[tok][(4 * c4) + 1];
            const float d2_f = s.b_buf.gc[kC - 1][(4 * c4) + 2] - s.b_buf.gc[tok][(4 * c4) + 2];
            const float d3_f = s.b_buf.gc[kC - 1][(4 * c4) + 3] - s.b_buf.gc[tok][(4 * c4) + 3];
            kl.x = kr.x * expf(d0_f);
            kl.y = kr.y * expf(d1_f);
            kl.z = kr.z * expf(d2_f);
            kl.w = kr.w * expf(d3_f);
          }
          std::uint32_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
          Split(kl.x, kl.y, h0, l0);
          Split(kl.z, kl.w, h1, l1);
          *reinterpret_cast<uint2*>(&s.a_buf.kq.hi[tok][4 * c4]) = make_uint2(h0, h1);
          *reinterpret_cast<uint2*>(&s.a_buf.kq.lo[tok][4 * c4]) = make_uint2(l0, l1);
        }
      } else {
        for (int i = tid; i < kGVecs; i += kThreads) {
          const int tok = i / (kD / 4);
          const int c4 = i % (kD / 4);
          float4 kl = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (tok < n) {
            const std::int64_t at =
                q_head + (static_cast<std::int64_t>(t0 + tok) * a.sq2) + (4 * c4);
            const float4 kr = __ldg(reinterpret_cast<const float4*>(a.k + at));
            const float d0_f = s.b_buf.gc[kC - 1][(4 * c4) + 0] - s.b_buf.gc[tok][(4 * c4) + 0];
            const float d1_f = s.b_buf.gc[kC - 1][(4 * c4) + 1] - s.b_buf.gc[tok][(4 * c4) + 1];
            const float d2_f = s.b_buf.gc[kC - 1][(4 * c4) + 2] - s.b_buf.gc[tok][(4 * c4) + 2];
            const float d3_f = s.b_buf.gc[kC - 1][(4 * c4) + 3] - s.b_buf.gc[tok][(4 * c4) + 3];
            kl.x = kr.x * expf(d0_f);
            kl.y = kr.y * expf(d1_f);
            kl.z = kr.z * expf(d2_f);
            kl.w = kr.w * expf(d3_f);
          }
          std::uint32_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
          Split(kl.x, kl.y, h0, l0);
          Split(kl.z, kl.w, h1, l1);
          *reinterpret_cast<uint2*>(&s.a_buf.kq.hi[tok][4 * c4]) = make_uint2(h0, h1);
          *reinterpret_cast<uint2*>(&s.a_buf.kq.lo[tok][4 * c4]) = make_uint2(l0, l1);
        }
      }
      __syncthreads();  // s.b_buf.gc is now dead -> safe to write s.b_buf.tp.p
      auto* p_dst = reinterpret_cast<std::uint32_t*>(&s.b_buf.tp.p);
#pragma unroll
      for (int w = 0; w < kPPerThread; ++w) {
        p_dst[tid + (w * kThreads)] = p_save[w];
      }
      __syncthreads();
    }

    // 4a-4c. Schur inverse T = (I + A)^-1 and Tu = T diag(beta).
    KdaSchurAndTu<kThreads>(s.u.a, s.b_buf.tp.t, s.u.tu, s.beta, tid, warp, lane);
    __syncthreads();

    // 5. Vn^T = R Tu^T, O^T += Vn^T P^T, store O^T (and optional RMSNorm*gate epilogue).
    float vn[kNT][4] = {};
    KdaStep5Output<kD, kFusedNormGate, DstT, ZT>(a, s.u.tu, s.b_buf.tp.p, s.b_buf.tp.t, y, o, vn, h,
                                                 out_head, out_step, t0, n, vw, warp, lane, gi, ti);

    // 6. State update.
    KdaStateUpdate<kD>(hs, s.a_buf.kq, vn, s.glast_exp, lane, ti);
    __syncthreads();
  }

  if constexpr (kFusedNormGate && std::is_same_v<DstT, std::uint8_t>) {
    const int pad_rows = a.norm_padded_tokens - a.tokens;
    if (pad_rows > 0) {
      const std::uint64_t blocks_per_row = static_cast<std::uint64_t>(a.heads) * 4U;
      const int total_pad = pad_rows * 4;
      for (int idx = tid; idx < total_pad; idx += kThreads) {
        const std::uint64_t pr = static_cast<std::uint64_t>(a.tokens + (idx >> 2));
        const std::uint64_t bk =
            (static_cast<std::uint64_t>(h) * 4U) + static_cast<std::uint64_t>(idx & 3);
        a.norm_scales[mxfp8::SfOffset(pr, bk, blocks_per_row)] = 0;
      }
    }
  }

  ggml_cuda_pdl_lc();
  if (a.state_out != nullptr) {
    float* s1 = a.state_out + sbase;
#pragma unroll
    for (int nt = 0; nt < kHS; ++nt) {
      const int kk = (8 * nt) + (2 * ti);
      *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vw + gi) * kD) + kk) =
          make_float2(hs[nt][0], hs[nt][1]);
      *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vw + gi + 8) * kD) + kk) =
          make_float2(hs[nt][2], hs[nt][3]);
    }
  }
#endif
}

template <typename KernelFn>
bool EnsureKernelSmem(int device, KernelFn fn, int smem_bytes,
                      std::array<bool, PerDeviceOnce::kDevices>& ok,
                      std::array<std::once_flag, PerDeviceOnce::kDevices>& once) {
  if (device < 0 || device >= PerDeviceOnce::kDevices) return false;
  std::call_once(once[static_cast<std::size_t>(device)], [device, fn, smem_bytes, &ok] {
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) return;
    if (prev != device && cudaSetDevice(device) != cudaSuccess) return;
    cudaFuncAttributes attr{};
    const cudaError_t attr_err = cudaFuncGetAttributes(&attr, fn);
    if (attr_err == cudaSuccess && smem_bytes <= attr.maxDynamicSharedSizeBytes) {
      if (prev != device) (void)cudaSetDevice(prev);
      ok[static_cast<std::size_t>(device)] = true;
      return;
    }
    if (attr_err != cudaSuccess) (void)cudaGetLastError();
    const cudaError_t err =
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (err != cudaSuccess) (void)cudaGetLastError();
    if (prev != device) (void)cudaSetDevice(prev);
    ok[static_cast<std::size_t>(device)] = (err == cudaSuccess);
  });
  return ok[static_cast<std::size_t>(device)];
}

template <int kD, bool kFusedNormGate = false, typename DstT = float, typename ZT = float,
          bool kFusedDecayGate = false, bool kFusedConv = false>
bool RaisedSmemChunk(int device) {
  static std::array<std::once_flag, PerDeviceOnce::kDevices> once;
  static std::array<bool, PerDeviceOnce::kDevices> ok{};
  return EnsureKernelSmem(device,
                          KdaChunkKernel<kD, kFusedNormGate, DstT, ZT, kFusedDecayGate, kFusedConv>,
                          static_cast<int>(sizeof(KdaChunkSmem<kD>)), ok, once);
}

std::int64_t Floats(std::size_t bytes) { return static_cast<std::int64_t>(bytes / sizeof(float)); }

bool IsAligned16(const ggml_tensor* t) {
  return (reinterpret_cast<std::uintptr_t>(t->data) & 15U) == 0 && (t->nb[1] % 16 == 0) &&
         (t->nb[2] % 16 == 0) && (t->nb[3] % 16 == 0);
}

KdaStepArgs MakeArgs(ggml_tensor* node, bool fused) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* v = node->src[2];
  const int d = static_cast<int>(v->ne[0]);
  const int heads = static_cast<int>(v->ne[1]);
  const int tokens = static_cast<int>(v->ne[2]);
  const int seqs = static_cast<int>(v->ne[3]);
  auto* dst = static_cast<float*>(node->data);
  auto* state = static_cast<float*>(node->src[5]->data);
  const bool write_state = !fused || LlmpOpInt(node, 0) == 0;
  const bool state_only = fused && write_state && LlmpOpInt(node, 1) != 0;
  KdaStepArgs args{};
  args.q = static_cast<const float*>(q->data);
  args.k = static_cast<const float*>(node->src[1]->data);
  args.v = static_cast<const float*>(v->data);
  args.g = static_cast<const float*>(node->src[3]->data);
  args.beta = static_cast<const float*>(node->src[4]->data);
  args.state_in = state;
  args.dst = state_only ? nullptr : dst;
  args.state_out =
      !write_state ? nullptr
                   : (fused ? state : dst + (static_cast<std::int64_t>(d) * heads * tokens * seqs));
  args.heads = heads;
  args.qk_heads = static_cast<int>(q->ne[1]);
  args.rq3 = seqs / static_cast<int>(q->ne[3]);
  args.tokens = tokens;
  args.sq1 = Floats(q->nb[1]);
  args.sq2 = Floats(q->nb[2]);
  args.sq3 = Floats(q->nb[3]);
  args.sv1 = Floats(v->nb[1]);
  args.sv2 = Floats(v->nb[2]);
  args.sv3 = Floats(v->nb[3]);
  args.scale = 1.0f / sqrtf(static_cast<float>(d));
  return args;
}

std::expected<void, KernelFailure> LaunchKdaStep(LaunchContext& launch, ggml_tensor* node,
                                                 bool fused) {
  const int d = static_cast<int>(node->src[2]->ne[0]);
  const int heads = static_cast<int>(node->src[2]->ne[1]);
  const int seqs = static_cast<int>(node->src[2]->ne[3]);
  const bool aligned16 = IsAligned16(node->src[0]) && IsAligned16(node->src[1]) &&
                         IsAligned16(node->src[2]) && IsAligned16(node->src[3]) &&
                         IsAligned16(node->src[5]) && IsAligned16(node);
  const KdaStepArgs args = MakeArgs(node, fused);
  return launch.Run(base::Bytes(0),
                    [args, d, heads, seqs, aligned16](ggml_backend_cuda_context& context) {
                      const dim3 block(32, 4);
                      const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(d / 16),
                                      static_cast<unsigned>(seqs));
                      const ggml_cuda_kernel_launch_params lp(grid, block, 0, context.stream());
                      if (d == 128) {
                        if (aligned16) {
                          ggml_cuda_kernel_launch(KdaStepKernel<128, true>, lp, args);
                        } else {
                          ggml_cuda_kernel_launch(KdaStepKernel<128, false>, lp, args);
                        }
                      } else if (d == 64) {
                        if (aligned16) {
                          ggml_cuda_kernel_launch(KdaStepKernel<64, true>, lp, args);
                        } else {
                          ggml_cuda_kernel_launch(KdaStepKernel<64, false>, lp, args);
                        }
                      } else {
                        ggml_cuda_kernel_launch(KdaStepKernel<32, false>, lp, args);
                      }
                    });
}

bool DeviceSupportsBf16Mma(int device) {
  if (device < 0 || device >= PerDeviceOnce::kDevices) return false;
  static std::array<std::once_flag, PerDeviceOnce::kDevices> once;
  static std::array<bool, PerDeviceOnce::kDevices> supported{};
  std::call_once(once[static_cast<std::size_t>(device)], [device] {
    const auto facts = providers::QueryDeviceFacts(device);
    supported[static_cast<std::size_t>(device)] = facts && facts->bf16_mma;
  });
  return supported[static_cast<std::size_t>(device)];
}

std::expected<void, KernelFailure> LaunchKdaChunk(LaunchContext& launch, ggml_tensor* node,
                                                  bool fused) {
  const int device = launch.device();
  if (!DeviceSupportsBf16Mma(device)) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = fused ? "llmp.kda.fused_chunk requires kBf16Mma"
                        : "llmp.kda.chunk requires kBf16Mma",
    });
  }
  const int d = static_cast<int>(node->src[2]->ne[0]);
  const bool raised =
      (d == 128) ? RaisedSmemChunk<128, false>(device) : RaisedSmemChunk<64, false>(device);
  if (!raised) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "kda chunk dynamic shared memory refused by device",
    });
  }
  const int heads = static_cast<int>(node->src[2]->ne[1]);
  const int seqs = static_cast<int>(node->src[2]->ne[3]);
  const KdaStepArgs args = MakeArgs(node, fused);
  return launch.Run(base::Bytes(0), [args, d, heads, seqs](ggml_backend_cuda_context& context) {
    const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(seqs));
    if (d == 128) {
      const ggml_cuda_kernel_launch_params lp(grid, dim3(256), sizeof(KdaChunkSmem<128>),
                                              context.stream());
      ggml_cuda_kernel_launch(KdaChunkKernel<128, false>, lp, args);
    } else {
      const ggml_cuda_kernel_launch_params lp(grid, dim3(128), sizeof(KdaChunkSmem<64>),
                                              context.stream());
      ggml_cuda_kernel_launch(KdaChunkKernel<64, false>, lp, args);
    }
  });
}

}  // namespace

std::expected<void, KernelFailure> RunKdaStep(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckKdaStep(node); !checked) {
    return checked;
  }
  return LaunchKdaStep(launch, node, /*fused=*/false);
}

std::expected<void, KernelFailure> RunKdaChunk(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckKdaChunk(node); !checked) {
    return checked;
  }
  return LaunchKdaChunk(launch, node, /*fused=*/false);
}

std::expected<void, KernelFailure> RunKdaFusedStep(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckKdaFusedStep(node); !checked) {
    return checked;
  }
  return LaunchKdaStep(launch, node, /*fused=*/true);
}

std::expected<void, KernelFailure> RunKdaFusedChunk(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckKdaFusedChunk(node); !checked) {
    return checked;
  }
  return LaunchKdaChunk(launch, node, /*fused=*/true);
}

void PopulateNormGateArgs(KdaStepArgs& args, const ggml_tensor* norm_gate) {
  args.dst = nullptr;
  args.norm_w = static_cast<const float*>(norm_gate->src[1]->data);
  args.z = norm_gate->src[2]->data;
  args.norm_eps = LlmpOpEps(norm_gate);
  args.gate_silu = LlmpOpInt(norm_gate, 1) == 1;
  if (norm_gate->type == GGML_TYPE_I8) {
    const mxfp8::RowsLayout layout{
        .k = static_cast<std::uint64_t>(args.heads) * 128U,
        .rows = static_cast<std::uint64_t>(args.tokens),
    };
    auto* base = static_cast<std::uint8_t*>(norm_gate->data);
    args.norm_dst = base + layout.codes();
    args.norm_scales = base + layout.scales();
    args.norm_padded_tokens = static_cast<int>(mxfp8::PaddedRows(layout.rows));
  } else {
    args.norm_dst = norm_gate->data;
    args.norm_scales = nullptr;
    args.norm_padded_tokens = args.tokens;
  }
}

std::expected<void, KernelFailure> RunKdaChunkNormGate(LaunchContext& launch, ggml_tensor* chunk,
                                                       ggml_tensor* norm_gate) {
  if (auto checked = CheckKdaChunkNormGate(chunk, norm_gate); !checked) {
    return checked;
  }
  const int device = launch.device();
  if (!DeviceSupportsBf16Mma(device)) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.chunk_norm_gate requires kBf16Mma",
    });
  }
  const ggml_type dst_type = norm_gate->type;
  const bool z_bf16 = norm_gate->src[2]->type == GGML_TYPE_BF16;
  const bool raised =
      dst_type == GGML_TYPE_I8
          ? (z_bf16 ? RaisedSmemChunk<128, true, std::uint8_t, __nv_bfloat16>(device)
                    : RaisedSmemChunk<128, true, std::uint8_t, float>(device))
          : (dst_type == GGML_TYPE_F16
                 ? (z_bf16 ? RaisedSmemChunk<128, true, __half, __nv_bfloat16>(device)
                           : RaisedSmemChunk<128, true, __half, float>(device))
                 : (dst_type == GGML_TYPE_BF16
                        ? (z_bf16 ? RaisedSmemChunk<128, true, __nv_bfloat16, __nv_bfloat16>(device)
                                  : RaisedSmemChunk<128, true, __nv_bfloat16, float>(device))
                        : (z_bf16 ? RaisedSmemChunk<128, true, float, __nv_bfloat16>(device)
                                  : RaisedSmemChunk<128, true, float, float>(device))));
  if (!raised) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.chunk_norm_gate dynamic shared memory refused by device",
    });
  }
  const int heads = static_cast<int>(chunk->src[2]->ne[1]);
  const int seqs = static_cast<int>(chunk->src[2]->ne[3]);
  KdaStepArgs args = MakeArgs(chunk, /*fused=*/true);
  PopulateNormGateArgs(args, norm_gate);
  return launch.Run(
      base::Bytes(0), [args, heads, seqs, dst_type, z_bf16](ggml_backend_cuda_context& context) {
        const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(seqs));
        const ggml_cuda_kernel_launch_params lp(grid, dim3(256), sizeof(KdaChunkSmem<128>),
                                                context.stream());
        if (dst_type == GGML_TYPE_I8) {
          if (z_bf16) {
            ggml_cuda_kernel_launch(KdaChunkKernel<128, true, std::uint8_t, __nv_bfloat16>, lp,
                                    args);
          } else {
            ggml_cuda_kernel_launch(KdaChunkKernel<128, true, std::uint8_t, float>, lp, args);
          }
        } else if (dst_type == GGML_TYPE_F16) {
          if (z_bf16) {
            ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __half, __nv_bfloat16>, lp, args);
          } else {
            ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __half, float>, lp, args);
          }
        } else if (dst_type == GGML_TYPE_BF16) {
          if (z_bf16) {
            ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __nv_bfloat16, __nv_bfloat16>, lp,
                                    args);
          } else {
            ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __nv_bfloat16, float>, lp, args);
          }
        } else {
          if (z_bf16) {
            ggml_cuda_kernel_launch(KdaChunkKernel<128, true, float, __nv_bfloat16>, lp, args);
          } else {
            ggml_cuda_kernel_launch(KdaChunkKernel<128, true, float, float>, lp, args);
          }
        }
      });
}

void PopulateDecayArgs(KdaStepArgs& args, const ggml_tensor* decay) {
  const ggml_tensor* alpha = decay->src[0];
  const ggml_tensor* dt_b = decay->src[1];
  const ggml_tensor* a_in = decay->src[2];
  args.g = static_cast<const float*>(alpha->data);
  args.decay_dt_b = static_cast<const float*>(dt_b->data);
  args.decay_a_in = static_cast<const float*>(a_in->data);
  args.decay_out_scale = LlmpOpFloat(decay, 0);
  args.decay_a_scale = LlmpOpFloat(decay, 1);
  args.decay_dt_b_d1 = dt_b->ne[0] == 1;
  args.decay_dt_b_t1 = dt_b->ne[2] == 1;
  args.decay_a_d1 = a_in->ne[0] == 1;
  args.decay_a_t1 = a_in->ne[2] == 1;
}

std::expected<void, KernelFailure> RunKdaDecayChunk(LaunchContext& launch, ggml_tensor* decay,
                                                    ggml_tensor* chunk) {
  if (auto checked = CheckKdaDecayChunk(decay, chunk); !checked) {
    return checked;
  }
  const int device = launch.device();
  if (!DeviceSupportsBf16Mma(device)) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.decay_chunk requires kBf16Mma",
    });
  }
  const int d = static_cast<int>(chunk->src[2]->ne[0]);
  const bool raised = (d == 128) ? RaisedSmemChunk<128, false, float, float, true>(device)
                                 : RaisedSmemChunk<64, false, float, float, true>(device);
  if (!raised) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.decay_chunk dynamic shared memory refused by device",
    });
  }
  const int heads = static_cast<int>(chunk->src[2]->ne[1]);
  const int seqs = static_cast<int>(chunk->src[2]->ne[3]);
  const bool is_fused = LlmpOpOf(chunk) == LlmpOp::kKdaFusedStep;
  KdaStepArgs args = MakeArgs(chunk, is_fused);
  PopulateDecayArgs(args, decay);
  return launch.Run(base::Bytes(0), [args, d, heads, seqs](ggml_backend_cuda_context& context) {
    const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(seqs));
    if (d == 128) {
      const ggml_cuda_kernel_launch_params lp(grid, dim3(256), sizeof(KdaChunkSmem<128>),
                                              context.stream());
      ggml_cuda_kernel_launch(KdaChunkKernel<128, false, float, float, true>, lp, args);
    } else {
      const ggml_cuda_kernel_launch_params lp(grid, dim3(128), sizeof(KdaChunkSmem<64>),
                                              context.stream());
      ggml_cuda_kernel_launch(KdaChunkKernel<64, false, float, float, true>, lp, args);
    }
  });
}

std::expected<void, KernelFailure> RunKdaDecayChunkNormGate(LaunchContext& launch,
                                                            ggml_tensor* decay, ggml_tensor* chunk,
                                                            ggml_tensor* norm_gate) {
  if (auto checked = CheckKdaDecayChunkNormGate(decay, chunk, norm_gate); !checked) {
    return checked;
  }
  const int device = launch.device();
  if (!DeviceSupportsBf16Mma(device)) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.decay_chunk_norm_gate requires kBf16Mma",
    });
  }
  const ggml_type dst_type = norm_gate->type;
  const bool z_bf16 = norm_gate->src[2]->type == GGML_TYPE_BF16;
  const bool raised =
      dst_type == GGML_TYPE_I8
          ? (z_bf16 ? RaisedSmemChunk<128, true, std::uint8_t, __nv_bfloat16, true>(device)
                    : RaisedSmemChunk<128, true, std::uint8_t, float, true>(device))
          : (dst_type == GGML_TYPE_F16
                 ? (z_bf16 ? RaisedSmemChunk<128, true, __half, __nv_bfloat16, true>(device)
                           : RaisedSmemChunk<128, true, __half, float, true>(device))
                 : (dst_type == GGML_TYPE_BF16
                        ? (z_bf16 ? RaisedSmemChunk<128, true, __nv_bfloat16, __nv_bfloat16, true>(
                                        device)
                                  : RaisedSmemChunk<128, true, __nv_bfloat16, float, true>(device))
                        : (z_bf16 ? RaisedSmemChunk<128, true, float, __nv_bfloat16, true>(device)
                                  : RaisedSmemChunk<128, true, float, float, true>(device))));
  if (!raised) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.decay_chunk_norm_gate dynamic shared memory refused by device",
    });
  }
  const int heads = static_cast<int>(chunk->src[2]->ne[1]);
  const int seqs = static_cast<int>(chunk->src[2]->ne[3]);
  KdaStepArgs args = MakeArgs(chunk, /*fused=*/true);
  PopulateDecayArgs(args, decay);
  PopulateNormGateArgs(args, norm_gate);
  return launch.Run(base::Bytes(0), [args, heads, seqs, dst_type,
                                     z_bf16](ggml_backend_cuda_context& context) {
    const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(seqs));
    const ggml_cuda_kernel_launch_params lp(grid, dim3(256), sizeof(KdaChunkSmem<128>),
                                            context.stream());
    if (dst_type == GGML_TYPE_I8) {
      if (z_bf16) {
        ggml_cuda_kernel_launch(KdaChunkKernel<128, true, std::uint8_t, __nv_bfloat16, true>, lp,
                                args);
      } else {
        ggml_cuda_kernel_launch(KdaChunkKernel<128, true, std::uint8_t, float, true>, lp, args);
      }
    } else if (dst_type == GGML_TYPE_F16) {
      if (z_bf16) {
        ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __half, __nv_bfloat16, true>, lp, args);
      } else {
        ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __half, float, true>, lp, args);
      }
    } else if (dst_type == GGML_TYPE_BF16) {
      if (z_bf16) {
        ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __nv_bfloat16, __nv_bfloat16, true>, lp,
                                args);
      } else {
        ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __nv_bfloat16, float, true>, lp, args);
      }
    } else {
      if (z_bf16) {
        ggml_cuda_kernel_launch(KdaChunkKernel<128, true, float, __nv_bfloat16, true>, lp, args);
      } else {
        ggml_cuda_kernel_launch(KdaChunkKernel<128, true, float, float, true>, lp, args);
      }
    }
  });
}

void PopulateConvArgs(KdaStepArgs& args, const ggml_tensor* conv) {
  const ggml_tensor* x = conv->src[0];
  args.conv_x = x->data;
  args.conv_hist = static_cast<const float*>(conv->src[1]->data);
  args.conv_w = static_cast<const float*>(conv->src[2]->data);
  args.conv_channels = static_cast<int>(x->ne[0]);
  args.conv_x_type = (x->type == GGML_TYPE_F16) ? 1 : (x->type == GGML_TYPE_BF16 ? 2 : 0);
  args.conv_eps = LlmpOpFloat(conv, 2);
  args.conv_scale = LlmpOpFloat(conv, 3);
  args.conv_w_aligned16 = (reinterpret_cast<std::uintptr_t>(args.conv_w) & 15U) == 0U;
}

std::expected<void, KernelFailure> RunKdaConvDecayChunk(LaunchContext& launch, ggml_tensor* conv,
                                                        ggml_tensor* decay, ggml_tensor* chunk) {
  if (auto checked = CheckKdaConvDecayChunk(conv, decay, chunk); !checked) {
    return checked;
  }
  const int device = launch.device();
  if (!DeviceSupportsBf16Mma(device)) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.conv_decay_chunk requires kBf16Mma",
    });
  }
  const bool has_decay = decay != nullptr;
  const bool raised = has_decay ? RaisedSmemChunk<128, false, float, float, true, true>(device)
                                : RaisedSmemChunk<128, false, float, float, false, true>(device);
  if (!raised) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.conv_decay_chunk dynamic shared memory refused by device",
    });
  }
  const int heads = static_cast<int>(chunk->src[2]->ne[1]);
  const int seqs = static_cast<int>(chunk->src[2]->ne[3]);
  const bool is_fused = LlmpOpOf(chunk) == LlmpOp::kKdaFusedStep;
  KdaStepArgs args = MakeArgs(chunk, is_fused);
  PopulateConvArgs(args, conv);
  if (has_decay) {
    PopulateDecayArgs(args, decay);
  }
  return launch.Run(
      base::Bytes(0), [args, heads, seqs, has_decay](ggml_backend_cuda_context& context) {
        const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(seqs));
        const ggml_cuda_kernel_launch_params lp(grid, dim3(256), sizeof(KdaChunkSmem<128>),
                                                context.stream());
        if (has_decay) {
          ggml_cuda_kernel_launch(KdaChunkKernel<128, false, float, float, true, true>, lp, args);
        } else {
          ggml_cuda_kernel_launch(KdaChunkKernel<128, false, float, float, false, true>, lp, args);
        }
      });
}

std::expected<void, KernelFailure> RunKdaConvDecayChunkNormGate(LaunchContext& launch,
                                                                ggml_tensor* conv,
                                                                ggml_tensor* decay,
                                                                ggml_tensor* chunk,
                                                                ggml_tensor* norm_gate) {
  if (auto checked = CheckKdaConvDecayChunkNormGate(conv, decay, chunk, norm_gate); !checked) {
    return checked;
  }
  const int device = launch.device();
  if (!DeviceSupportsBf16Mma(device)) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.conv_decay_chunk_norm_gate requires kBf16Mma",
    });
  }
  const bool has_decay = decay != nullptr;
  const ggml_type dst_type = norm_gate->type;
  const bool z_bf16 = norm_gate->src[2]->type == GGML_TYPE_BF16;
  const auto raise_with = [&]<bool kDec>() {
    if (dst_type == GGML_TYPE_I8) {
      return z_bf16 ? RaisedSmemChunk<128, true, std::uint8_t, __nv_bfloat16, kDec, true>(device)
                    : RaisedSmemChunk<128, true, std::uint8_t, float, kDec, true>(device);
    }
    if (dst_type == GGML_TYPE_F16) {
      return z_bf16 ? RaisedSmemChunk<128, true, __half, __nv_bfloat16, kDec, true>(device)
                    : RaisedSmemChunk<128, true, __half, float, kDec, true>(device);
    }
    if (dst_type == GGML_TYPE_BF16) {
      return z_bf16 ? RaisedSmemChunk<128, true, __nv_bfloat16, __nv_bfloat16, kDec, true>(device)
                    : RaisedSmemChunk<128, true, __nv_bfloat16, float, kDec, true>(device);
    }
    return z_bf16 ? RaisedSmemChunk<128, true, float, __nv_bfloat16, kDec, true>(device)
                  : RaisedSmemChunk<128, true, float, float, kDec, true>(device);
  };
  const bool raised =
      has_decay ? raise_with.template operator()<true>() : raise_with.template operator()<false>();
  if (!raised) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "llmp.kda.conv_decay_chunk_norm_gate dynamic shared memory refused by device",
    });
  }
  const int heads = static_cast<int>(chunk->src[2]->ne[1]);
  const int seqs = static_cast<int>(chunk->src[2]->ne[3]);
  KdaStepArgs args = MakeArgs(chunk, /*fused=*/true);
  PopulateConvArgs(args, conv);
  if (has_decay) {
    PopulateDecayArgs(args, decay);
  }
  PopulateNormGateArgs(args, norm_gate);
  return launch.Run(base::Bytes(0), [args, heads, seqs, dst_type, z_bf16,
                                     has_decay](ggml_backend_cuda_context& context) {
    const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(seqs));
    const ggml_cuda_kernel_launch_params lp(grid, dim3(256), sizeof(KdaChunkSmem<128>),
                                            context.stream());
    const auto launch_with = [&]<bool kDec>() {
      if (dst_type == GGML_TYPE_I8) {
        if (z_bf16) {
          ggml_cuda_kernel_launch(
              KdaChunkKernel<128, true, std::uint8_t, __nv_bfloat16, kDec, true>, lp, args);
        } else {
          ggml_cuda_kernel_launch(KdaChunkKernel<128, true, std::uint8_t, float, kDec, true>, lp,
                                  args);
        }
      } else if (dst_type == GGML_TYPE_F16) {
        if (z_bf16) {
          ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __half, __nv_bfloat16, kDec, true>, lp,
                                  args);
        } else {
          ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __half, float, kDec, true>, lp, args);
        }
      } else if (dst_type == GGML_TYPE_BF16) {
        if (z_bf16) {
          ggml_cuda_kernel_launch(
              KdaChunkKernel<128, true, __nv_bfloat16, __nv_bfloat16, kDec, true>, lp, args);
        } else {
          ggml_cuda_kernel_launch(KdaChunkKernel<128, true, __nv_bfloat16, float, kDec, true>, lp,
                                  args);
        }
      } else {
        if (z_bf16) {
          ggml_cuda_kernel_launch(KdaChunkKernel<128, true, float, __nv_bfloat16, kDec, true>, lp,
                                  args);
        } else {
          ggml_cuda_kernel_launch(KdaChunkKernel<128, true, float, float, kDec, true>, lp, args);
        }
      }
    };
    if (has_decay) {
      launch_with.template operator()<true>();
    } else {
      launch_with.template operator()<false>();
    }
  });
}

std::expected<void, KernelFailure> RunKdaOwnersStep(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckKdaOwnersStep(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    constexpr int kD = 128;
    const int owners = LlmpOpInt(node, 0);
    const int k_heads = LlmpOpInt(node, 1);
    const bool grouped = LlmpOpInt(node, 2) == 1;
    const bool write = LlmpOpInt(node, 3) != 0;
    const ggml_tensor* conv = node->src[0];
    const ggml_tensor* g = node->src[1];
    const ggml_tensor* beta = node->src[2];
    const int heads = static_cast<int>(g->ne[1]);
    const int n = static_cast<int>(conv->ne[1]) / owners;
    const int channels = static_cast<int>(conv->ne[0]);
    const float scale = 1.0f / sqrtf(static_cast<float>(kD));

    KdaOwnerPointers<float> states{};
    bool state_aligned16 = true;
    for (int o = 0; o < owners; ++o) {
      state_aligned16 = state_aligned16 && IsAligned16(node->src[3 + o]);
      states.p[o] = static_cast<float*>(node->src[3 + o]->data);
    }
    const bool vec_aligned16 = IsAligned16(conv) && IsAligned16(g) && IsAligned16(node);

    const bool single_token = (n == 1);
    const auto launch_with = [&]<bool kSA, bool kVA, bool kW, bool kSingle>() {
      constexpr int kWarps = kSingle ? 12 : 8;
      constexpr int kGridX = (kD + (kWarps * 4) - 1) / (kWarps * 4);
      const ggml_cuda_kernel_launch_params lp(
          dim3(static_cast<unsigned>(kGridX), static_cast<unsigned>(heads),
               static_cast<unsigned>(owners)),
          dim3(32, static_cast<unsigned>(kWarps)), 0, context.stream());
      ggml_cuda_kernel_launch(
          KdaOwnersStepKernel<kD, kSA, kVA, kW, kSingle, kWarps>, lp,
          static_cast<const float*>(conv->data), static_cast<const float*>(g->data),
          static_cast<const float*>(beta->data), states, static_cast<float*>(node->data), heads,
          k_heads, grouped, n, channels, scale, KdaOwnersFusedArgs{});
    };
    const auto launch_write = [&]<bool kW, bool kSingle>() {
      if (state_aligned16 && vec_aligned16) {
        launch_with.template operator()<true, true, kW, kSingle>();
      } else if (state_aligned16) {
        launch_with.template operator()<true, false, kW, kSingle>();
      } else {
        launch_with.template operator()<false, false, kW, kSingle>();
      }
    };
    if (write) {
      if (single_token) {
        launch_write.template operator()<true, true>();
      } else {
        launch_write.template operator()<true, false>();
      }
    } else {
      if (single_token) {
        launch_write.template operator()<false, true>();
      } else {
        launch_write.template operator()<false, false>();
      }
    }
  });
}

std::expected<void, KernelFailure> RunKdaOwnersStepFused(LaunchContext& launch, ggml_tensor* decay,
                                                         ggml_tensor* beta_sig, ggml_tensor* step) {
  if (auto checked = CheckKdaOwnersStepFused(decay, beta_sig, step); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [decay, beta_sig, step](ggml_backend_cuda_context& context) {
    constexpr int kD = 128;
    constexpr int kWarps = 12;
    constexpr int kGridX = (kD + (kWarps * 4) - 1) / (kWarps * 4);
    const int owners = LlmpOpInt(step, 0);
    const int k_heads = LlmpOpInt(step, 1);
    const bool grouped = LlmpOpInt(step, 2) == 1;
    const bool write = LlmpOpInt(step, 3) != 0;
    const ggml_tensor* conv = step->src[0];
    const ggml_tensor* g_src = decay != nullptr ? decay->src[0] : step->src[1];
    const ggml_tensor* beta_src = beta_sig != nullptr ? beta_sig->src[0] : step->src[2];
    const int heads = static_cast<int>(step->src[1]->ne[1]);
    const int channels = static_cast<int>(conv->ne[0]);
    const float scale = 1.0f / sqrtf(static_cast<float>(kD));

    KdaOwnerPointers<float> states{};
    bool state_aligned16 = true;
    for (int o = 0; o < owners; ++o) {
      state_aligned16 = state_aligned16 && IsAligned16(step->src[3 + o]);
      states.p[o] = static_cast<float*>(step->src[3 + o]->data);
    }
    const bool vec_aligned16 = IsAligned16(conv) && IsAligned16(g_src) && IsAligned16(step);

    KdaOwnersFusedArgs fused_args{};
    if (decay != nullptr) {
      const ggml_tensor* dt_b = decay->src[1];
      const ggml_tensor* a_in = decay->src[2];
      fused_args.dt_b = static_cast<const float*>(dt_b->data);
      fused_args.a_in = static_cast<const float*>(a_in->data);
      fused_args.decay_out_scale = LlmpOpFloat(decay, 0);
      fused_args.decay_a_scale = LlmpOpFloat(decay, 1);
      fused_args.dt_b_d1 = dt_b->ne[0] == 1;
      fused_args.dt_b_t1 = dt_b->ne[2] == 1;
      fused_args.a_d1 = a_in->ne[0] == 1;
      fused_args.a_t1 = a_in->ne[2] == 1;
    }

    const ggml_cuda_kernel_launch_params lp(
        dim3(static_cast<unsigned>(kGridX), static_cast<unsigned>(heads),
             static_cast<unsigned>(owners)),
        dim3(32, static_cast<unsigned>(kWarps)), 0, context.stream());
    const auto launch_all = [&]<bool kSA, bool kVA, bool kW, bool kDec, bool kSig>() {
      ggml_cuda_kernel_launch(
          KdaOwnersStepKernel<kD, kSA, kVA, kW, true, kWarps, kDec, kSig>, lp,
          static_cast<const float*>(conv->data), static_cast<const float*>(g_src->data),
          static_cast<const float*>(beta_src->data), states, static_cast<float*>(step->data), heads,
          k_heads, grouped, 1, channels, scale, fused_args);
    };
    const auto launch_align = [&]<bool kW, bool kDec, bool kSig>() {
      if (state_aligned16 && vec_aligned16) {
        launch_all.template operator()<true, true, kW, kDec, kSig>();
      } else if (state_aligned16) {
        launch_all.template operator()<true, false, kW, kDec, kSig>();
      } else {
        launch_all.template operator()<false, false, kW, kDec, kSig>();
      }
    };
    const auto launch_flags = [&]<bool kDec, bool kSig>() {
      if (write) {
        launch_align.template operator()<true, kDec, kSig>();
      } else {
        launch_align.template operator()<false, kDec, kSig>();
      }
    };
    if (decay != nullptr && beta_sig != nullptr) {
      launch_flags.template operator()<true, true>();
    } else if (decay != nullptr) {
      launch_flags.template operator()<true, false>();
    } else {
      launch_flags.template operator()<false, true>();
    }
  });
}

std::expected<void, KernelFailure> RunKdaOwnersCommitStep(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckKdaOwnersCommitStep(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    constexpr int kD = 128;
    const int owners = LlmpOpInt(node, 0);
    const int k_heads = LlmpOpInt(node, 1);
    const int max_rows = LlmpOpInt(node, 2);
    const int first_owner = LlmpOpInt(node, 3);
    const bool grouped = LlmpOpInt(node, 4) == 1;
    const ggml_tensor* gb = node->src[1 + (2 * owners)];
    const int heads = static_cast<int>(gb->src[1]->ne[0]);
    const int channels = static_cast<int>(node->src[1 + owners]->ne[0]);

    KdaCommitDescs descs{};
    bool state_aligned16 = true;
    bool vec_aligned16 = true;
    for (int o = 0; o < owners; ++o) {
      const ggml_tensor* st = node->src[1 + o];
      const ggml_tensor* cv = node->src[1 + owners + o];
      const ggml_tensor* gt = gb->src[2 * o];
      const ggml_tensor* bt = gb->src[(2 * o) + 1];
      state_aligned16 = state_aligned16 && IsAligned16(st);
      vec_aligned16 = vec_aligned16 && IsAligned16(cv) && IsAligned16(gt);
      descs.d[o] = KdaCommitOwnerDesc{
          .state = static_cast<float*>(st->data),
          .conv = static_cast<const float*>(cv->data),
          .g = static_cast<const float*>(gt->data),
          .beta = static_cast<const float*>(bt->data),
      };
    }

    const ggml_cuda_kernel_launch_params lp(
        dim3(static_cast<unsigned>(kD / 32), static_cast<unsigned>(heads),
             static_cast<unsigned>(owners)),
        dim3(32, 8), 0, context.stream());
    const auto* pos = static_cast<const std::int32_t*>(node->src[0]->data);
    if (state_aligned16 && vec_aligned16) {
      ggml_cuda_kernel_launch(KdaOwnersCommitStepKernel<kD, true, true>, lp, pos, descs, heads,
                              k_heads, grouped, max_rows, first_owner, channels);
    } else if (state_aligned16) {
      ggml_cuda_kernel_launch(KdaOwnersCommitStepKernel<kD, true, false>, lp, pos, descs, heads,
                              k_heads, grouped, max_rows, first_owner, channels);
    } else {
      ggml_cuda_kernel_launch(KdaOwnersCommitStepKernel<kD, false, false>, lp, pos, descs, heads,
                              k_heads, grouped, max_rows, first_owner, channels);
    }
  });
}

}  // namespace llmp::kernels::ggml
