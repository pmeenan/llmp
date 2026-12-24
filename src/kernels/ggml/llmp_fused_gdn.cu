// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GDN, SSM, QSA, Q16_0, KDA, GdnGates, Bf16 conversion, and SigmoidMul kernels
// and launchers (split from llmp_fused.cu; GdnColumnsKernel and GdnGatesKernel
// derive from llama.cpp v0.9.0 under MIT).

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

// gated_delta_net_cuda<128, false, false>'s recurrence at llama.cpp v0.9.0,
// each column's arithmetic as its SASS computes it (sm_121a, fast math): a
// warp holds kColumns columns, each in a segment of 32 / kColumns lanes
// (lane_in_col), each lane the rows r · lanes + lane_in_col; kv = k · S's
// column by a multiply-add chain over the lane's rows, a sum over the
// segment's lanes (warp_reduce_sum<lanes>), delta = beta · (v - g · kv),
// S = g · S + k · delta, attn = q · S by the same chain and sum, times the
// scale. Upstream reads each token's k, q, v, g and beta when it needs
// them; here they are loaded a token ahead. The state pointers are not
// __restrict__: llmp.gdn.step passes the same state for both (each lane
// reads its rows into registers before any is written, and writes only
// its own).
// Symmetric 16-bit 128-element block for GDN recurrent state (Q16_0):
// 1 FP32 scale (absmax / 32767) + 128 signed 16-bit codes.
struct alignas(4) GdnBlockQ16_0 {
  float scale;
  short qs[128];
};
static_assert(sizeof(GdnBlockQ16_0) == kQ16_0BlockBytes);

// The recurrent state's elements: F32, F16, or Q16_0 (components/gdn.cc's
// state_encoding), widened on load and rounded to nearest once a pass on
// store; the arithmetic is F32 either way.
__device__ __forceinline__ float GdnStateLoad(const float* p) { return __ldcs(p); }
__device__ __forceinline__ float GdnStateLoad(const __half* p) {
  return __half2float(__ushort_as_half(__ldcs(reinterpret_cast<const unsigned short*>(p))));
}
__device__ __forceinline__ void GdnStateStore(float* p, float v) { __stcs(p, v); }
__device__ __forceinline__ void GdnStateStore(__half* p, float v) {
  __stcs(reinterpret_cast<unsigned short*>(p), __half_as_ushort(__float2half_rn(v)));
}

// The recurrence of value head h (reading key head hq) over one sequence:
// GdnColumnsKernel's body, which GdnOwnersStepKernel shares (one owner's
// sequence a block's z), so that both compute the same arithmetic.
template <int kColumns, int kSk, typename TState = float, bool kNeedOutput = true>
__device__ __forceinline__ void GdnColumns(const float* q, const float* k, const float* v,
                                           const float* g, const float* beta,
                                           const TState* state_in, float* __restrict__ dst,
                                           TState* state_out, int h, int hq, int heads, int tokens,
                                           int sv, std::int64_t sq1, std::int64_t sq2,
                                           std::int64_t sv1, std::int64_t sv2, std::int64_t sb1,
                                           std::int64_t sb2, float scale) {
  constexpr int kLanes = 32 / kColumns;  // lanes_per_col
  constexpr int kRows = kSk / kLanes;    // rows_per_lane
  static_assert(32 % kColumns == 0 && kSk % kLanes == 0);
  static_assert(kSk == 128 || !std::is_same_v<TState, GdnBlockQ16_0>);
  const int lane = static_cast<int>(threadIdx.x);
  const int lane_in_col = lane % kLanes;
  const int warp = static_cast<int>(threadIdx.y);
  const int col_in_warp = lane / kLanes;
  const int warp_col0 =
      ((static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y)) + warp) * kColumns;
  const int col = warp_col0 + col_in_warp;
  const bool live = col < sv;
  struct alignas(4) Q16Staging {
    short qs[4][kColumns][kSk];
  };
  struct EmptyStaging {
    std::uint8_t unused;
  };
  __shared__ std::conditional_t<std::is_same_v<TState, GdnBlockQ16_0>, Q16Staging, EmptyStaging>
      sh_stage;
  float s[kRows];
  if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
    // Coalesced 128-byte cacheline loads for GdnBlockQ16_0 (260 B/block, 4-byte
    // aligned): all 32 lanes of the warp cooperatively load each of the warp's
    // kColumns blocks as two 32-lane x uint32_t (128 B) __ldcs transactions into
    // a 4 KiB per-block shared staging buffer, then each lane reads its exact
    // (r * kLanes + lane_in_col) elements so FP32 reduction order stays bit-exact.
    auto& sh_qs = sh_stage.qs;
    const GdnBlockQ16_0* head_blks = state_in + (static_cast<std::int64_t>(h) * sv);
    const float sc = live ? __ldcs(&head_blks[col].scale) : 0.0f;
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      const int cc = warp_col0 + c;
      if (cc < sv) {
        const auto* qs32 = reinterpret_cast<const std::uint32_t*>(head_blks[cc].qs);
        auto* dst32 = reinterpret_cast<std::uint32_t*>(sh_qs[warp][c]);
        dst32[lane] = __ldcs(qs32 + lane);
        dst32[32 + lane] = __ldcs(qs32 + 32 + lane);
      }
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      s[r] = live ? static_cast<float>(sh_qs[warp][col_in_warp][(r * kLanes) + lane_in_col]) * sc
                  : 0.0f;
    }
  } else {
    const TState* s0 = state_in + (static_cast<std::int64_t>(h) * kSk * sv);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      s[r] = live ? GdnStateLoad(s0 + (static_cast<std::int64_t>(col) * kSk) + (r * kLanes) +
                                 lane_in_col)
                  : 0.0f;
    }
  }
  float* attn = kNeedOutput ? (dst + (static_cast<std::int64_t>(h) * sv)) : nullptr;
  for (int t = 0; t < tokens; ++t) {
    const float* kt = k + (t * sq2) + (hq * sq1);
    const float* vt = v + (t * sv2) + (h * sv1);
    const std::int64_t gb = (t * sb2) + (h * sb1);
    const float beta_t = beta[gb];
    const float g_t = expf(g[gb]);
    const float vr = live ? vt[col] : 0.0f;
    float kr[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      kr[r] = kt[(r * kLanes) + lane_in_col];
    }
    float kv = fmaf(kr[0], s[0], 0.0f);
#pragma unroll
    for (int r = 1; r < kRows; ++r) {
      kv = fmaf(kr[r], s[r], kv);
    }
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      kv = __fadd_rn(kv, __shfl_xor_sync(0xffffffffu, kv, offset, kLanes));
    }
    const float delta = __fmul_rn(beta_t, fmaf(-g_t, kv, vr));
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      s[r] = fmaf(g_t, s[r], __fmul_rn(kr[r], delta));
    }
    if constexpr (kNeedOutput) {
      const float* qt = q + (t * sq2) + (hq * sq1);
      float at = fmaf(qt[lane_in_col], s[0], 0.0f);
#pragma unroll
      for (int r = 1; r < kRows; ++r) {
        at = fmaf(qt[(r * kLanes) + lane_in_col], s[r], at);
      }
#pragma unroll
      for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
        at = __fadd_rn(at, __shfl_xor_sync(0xffffffffu, at, offset, kLanes));
      }
      if (lane_in_col == 0 && live) {
        attn[col] = __fmul_rn(at, scale);
      }
      attn += static_cast<std::int64_t>(sv) * heads;
    }
  }
  if (state_out == nullptr) {
    return;  // a verify's step: its state is the commit's to write
  }
  if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
    auto& sh_qs = sh_stage.qs;
    __syncwarp();
    float amax = 0.0f;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      amax = fmaxf(amax, fabsf(s[r]));
    }
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, kLanes));
    }
    GdnBlockQ16_0* head_blks = state_out + (static_cast<std::int64_t>(h) * sv);
    if (live) {
      const bool valid = amax > 1e-30f && isfinite(amax);
      const float sc = valid ? (amax * (1.0f / 32767.0f)) : 0.0f;
      const float inv = valid ? __fdiv_rn(32767.0f, amax) : 0.0f;
      if (lane_in_col == 0) {
        __stcs(&head_blks[col].scale, sc);
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const short q =
            (valid && isfinite(s[r]))
                ? static_cast<short>(__float2int_rn(fminf(fmaxf(s[r] * inv, -32767.0f), 32767.0f)))
                : static_cast<short>(0);
        sh_qs[warp][col_in_warp][(r * kLanes) + lane_in_col] = q;
      }
    }
    __syncwarp();
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      const int cc = warp_col0 + c;
      if (cc < sv) {
        auto* qs32 = reinterpret_cast<std::uint32_t*>(head_blks[cc].qs);
        const auto* src32 = reinterpret_cast<const std::uint32_t*>(sh_qs[warp][c]);
        __stcs(qs32 + lane, src32[lane]);
        __stcs(qs32 + 32 + lane, src32[32 + lane]);
      }
    }
  } else {
    if (!live) return;
    TState* s1 = state_out + (static_cast<std::int64_t>(h) * kSk * sv);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      GdnStateStore(s1 + (static_cast<std::int64_t>(col) * kSk) + (r * kLanes) + lane_in_col, s[r]);
    }
  }
}

__global__ void Q16_0DecodeKernel(const GdnBlockQ16_0* __restrict__ src, float* __restrict__ dst,
                                  std::int64_t n_blocks) {
  const std::int64_t b = static_cast<std::int64_t>(blockIdx.x);
  if (b >= n_blocks) return;
  const int tid = static_cast<int>(threadIdx.x);
  const GdnBlockQ16_0* blk = src + b;
  const float sc = __ldg(&blk->scale);
  dst[(b * 128) + tid] = static_cast<float>(__ldg(&blk->qs[tid])) * sc;
}

template <typename TIdx>
__global__ void Q16_0StoreKernel(GdnBlockQ16_0* __restrict__ cache, const float* __restrict__ src,
                                 const TIdx* __restrict__ idx, std::int64_t blocks_per_row,
                                 std::int64_t cells, std::int64_t rows, std::int64_t ne2,
                                 std::int64_t idx_ne1, std::int64_t idx_ne2) {
  const std::int64_t b = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  const std::int64_t plane = static_cast<std::int64_t>(blockIdx.z);
  const std::int64_t i2 = plane % ne2;
  const std::int64_t i3 = plane / ne2;
  const std::int64_t idx_off = row + ((i2 % idx_ne1) * rows) + ((i3 % idx_ne2) * rows * idx_ne1);
  const std::int64_t cell = static_cast<std::int64_t>(idx[idx_off]);
  if (cell < 0 || cell >= cells) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float val = src[(((plane * rows) + row) * blocks_per_row + b) * 128 + tid];
  float amax = fabsf(val);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
  }
  __shared__ float warp_max[4];
  if ((tid & 31) == 0) warp_max[tid >> 5] = amax;
  __syncthreads();
  if (tid < 4) amax = warp_max[tid];
  if (tid < 32) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if (tid == 0) warp_max[0] = amax;
  }
  __syncthreads();
  amax = warp_max[0];
  const bool valid = amax > 1e-30f && isfinite(amax);
  const float sc = valid ? (amax * (1.0f / 32767.0f)) : 0.0f;
  const float inv = valid ? (32767.0f / amax) : 0.0f;
  GdnBlockQ16_0* blk = cache + (((plane * cells) + cell) * blocks_per_row) + b;
  if (tid == 0) blk->scale = sc;
  const short q =
      (valid && isfinite(val))
          ? static_cast<short>(__float2int_rn(fminf(fmaxf(val * inv, -32767.0f), 32767.0f)))
          : static_cast<short>(0);
  blk->qs[tid] = q;
}

template <int kColumns, int kSk = 128, typename TState = float, bool kNeedOutput = true>
__global__ void __launch_bounds__(128)
    GdnColumnsKernel(const float* q, const float* k, const float* v, const float* g,
                     const float* beta, const TState* state_in, float* __restrict__ dst,
                     TState* state_out, int heads, int qk_heads, int tokens, int sv,
                     std::int64_t sq1, std::int64_t sq2, std::int64_t sv1, std::int64_t sv2,
                     std::int64_t sb1, std::int64_t sb2, float scale, bool grouped = false) {
  ggml_cuda_pdl_sync();
  // A programmatic dependent after it (the next product) may launch now and
  // fetch its weights; it waits for this kernel before reading its output.
  ggml_cuda_pdl_lc();
  const int h = static_cast<int>(blockIdx.x);
  const int hq = grouped ? h / (heads / qk_heads) : h % qk_heads;
  GdnColumns<kColumns, kSk, TState, kNeedOutput>(q, k, v, g, beta, state_in, dst, state_out, h, hq,
                                                 heads, tokens, sv, sq1, sq2, sv1, sv2, sb1, sb2,
                                                 scale);
}

// An owner cohort's states (llmp.gdn.owners_step: F32 or F16) or
// histories (llmp.gdn.owners_conv), by value.
template <typename T>
struct GdnOwnerPointers {
  T* p[kGdnOwnersMax];
};
using GdnOwnerStates = GdnOwnerPointers<float>;

template <typename T>
struct GdnCommitPointers {
  T* p[kGdnOwnersCommitHistMax];
};

template <typename T>
__device__ __forceinline__ T* PickCommitOwner(const GdnCommitPointers<T>& ptrs, int o) {
  switch (o) {
    case 0:
      return ptrs.p[0];
    case 1:
      return ptrs.p[1];
    case 2:
      return ptrs.p[2];
    case 3:
      return ptrs.p[3];
    default:
      return ptrs.p[4];
  }
}

// Constant-memory owner pointer selection: avoids spilling GdnOwnerPointers
// into a 56-byte local-memory stack frame when indexing by dynamic blockIdx.
template <typename T>
__device__ __forceinline__ T* PickOwner(const GdnOwnerPointers<T>& ptrs, int o) {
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

// llmp.gdn.owners_step: each owner's recurrence (blockIdx.z the owner) over
// the joined convolution [channels, owners · n] (owner o's tokens at o · n;
// q at channel 0, k at k_heads · 128, v at 2 · k_heads · 128), its gate and
// beta rows, and its state in place: GdnColumnsKernel's arithmetic, value
// head h reading key head h / (heads / k_heads) when `grouped` (the values
// components/gdn.cc GroupedKeys' repeat copies), else h % k_heads.
template <int kColumns, typename TState = float, bool kWrite = true>
__global__ void __launch_bounds__(128)
    GdnOwnersStepKernel(const float* __restrict__ conv, const float* __restrict__ g,
                        const float* __restrict__ beta, GdnOwnerPointers<TState> states,
                        float* __restrict__ dst, int heads, int k_heads, bool grouped, int n,
                        int channels, std::int64_t sb1, std::int64_t sb2, float scale) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  constexpr int kS = 128;
  const int h = static_cast<int>(blockIdx.x);
  const int o = static_cast<int>(blockIdx.z);
  const int hq = grouped ? h / (heads / k_heads) : h % k_heads;
  const float* q = conv + (static_cast<std::int64_t>(o) * n * channels);
  const std::int64_t rows = static_cast<std::int64_t>(o) * n;
  TState* state = PickOwner(states, o);
  GdnColumns<kColumns, kS, TState>(q, q + (static_cast<std::int64_t>(k_heads) * kS),
                                   q + (2 * static_cast<std::int64_t>(k_heads) * kS),
                                   g + (rows * sb2), beta + (rows * sb2), state,
                                   dst + (rows * kS * heads), kWrite ? state : nullptr, h, hq,
                                   heads, n, kS, kS, channels, kS, channels, sb1, sb2, scale);
}

// Multi-owner GDN/PLE commit history update (llmp.gdn.owners_commit_hist):
// updates 1..5 owners' `taps`-tap (1..16) conv histories in place using
// per-owner runtime keep count from positions[(first_owner + o) * max_rows].
__global__ void __launch_bounds__(128)
    GdnOwnersCommitHistKernel(const std::int32_t* positions, GdnCommitPointers<float> histories,
                              GdnCommitPointers<const float> qkvs, int channels, int max_rows,
                              int first_owner, int taps) {
  __shared__ __align__(16) float sh_hist[128 * 16];
  ggml_cuda_pdl_sync();
  const int tid = static_cast<int>(threadIdx.x);
  const int c0 = static_cast<int>(blockIdx.x) * 128;
  const int c = c0 + tid;
  const int o = static_cast<int>(blockIdx.y);
  int keep = positions[(first_owner + o) * max_rows];
  if (keep < 1) keep = 1;
  if (keep > max_rows) keep = max_rows;
  float* history = PickCommitOwner(histories, o);
  const float* qkv = PickCommitOwner(qkvs, o);

  float* hist_base = history + (static_cast<std::int64_t>(c0) * taps);
  if (keep < taps) {
    for (int j = 0; j < taps; ++j) {
      sh_hist[(j * 128) + tid] = hist_base[(j * 128) + tid];
    }
    __syncthreads();
  }
  float out_h[16];
  for (int j = 0; j < taps; ++j) {
    if (j + keep < taps) {
      out_h[j] = sh_hist[(tid * taps) + j + keep];
    } else {
      out_h[j] = qkv[(static_cast<std::int64_t>(j + keep - taps) * channels) + c];
    }
  }
  if (keep < taps) {
    __syncthreads();
  }
  for (int j = 0; j < taps; ++j) {
    sh_hist[(tid * taps) + j] = out_h[j];
  }
  __syncthreads();
  for (int j = 0; j < taps; ++j) {
    hist_base[(j * 128) + tid] = sh_hist[(j * 128) + tid];
  }
  ggml_cuda_pdl_lc();
}

// Multi-owner GDN commit state-only recurrence (llmp.gdn.owners_commit_step):
// advances 1..4 owners' recurrent states in place by per-owner runtime keep
// count from positions[(first_owner + o) * max_rows].
template <int kColumns, typename TState = float>
__global__ void __launch_bounds__(128)
    GdnOwnersCommitStepKernel(const std::int32_t* __restrict__ positions,
                              GdnCommitPointers<TState> states,
                              GdnCommitPointers<const float> convs,
                              GdnCommitPointers<const float> gates,
                              GdnCommitPointers<const float> betas, int heads, int k_heads,
                              bool grouped, int max_rows, int first_owner, int channels) {
  ggml_cuda_pdl_sync();
  constexpr int kS = 128;
  const int h = static_cast<int>(blockIdx.x);
  const int o = static_cast<int>(blockIdx.z);
  const int hq = grouped ? h / (heads / k_heads) : h % k_heads;
  int keep = positions[(first_owner + o) * max_rows];
  if (keep < 1) keep = 1;
  if (keep > max_rows) keep = max_rows;
  TState* state = PickCommitOwner(states, o);
  const float* conv = PickCommitOwner(convs, o);
  const float* g = PickCommitOwner(gates, o);
  const float* beta = PickCommitOwner(betas, o);
  GdnColumns<kColumns, kS, TState, false>(conv, conv + (static_cast<std::int64_t>(k_heads) * kS),
                                          conv + (2 * static_cast<std::int64_t>(k_heads) * kS), g,
                                          beta, state, nullptr, state, h, hq, heads, keep, kS, kS,
                                          channels, kS, channels, 1, heads, 0.0f);
  ggml_cuda_pdl_lc();
}

// Fused multi-owner 1-token GDN recurrence + gated output RMSNorm (F32, BF16,
// or MXFP8): 1 CTA per (head, owner), 8 warps (256 threads), each warp handling
// 16 value columns in 4 iterations of 4 columns (exact GdnColumns FP32 order).
// Loads q[128] and k[128] once per head into shared memory (0-bank-conflict
// broadcast), keeps the 128 attention outputs in shared memory for the fused
// RMSNorm + gate + output quantization, and zeroes MXFP8 padding scale rows
// in-kernel (no cudaMemsetAsync).
template <typename TState, typename TOut, bool kMxfp8, bool kWrite = true>
__global__ void __launch_bounds__(256)
    GdnOwnersStepNormGateKernel(const float* conv, const float* g, const float* beta,
                                GdnOwnerPointers<TState> states, const float* norm_w, const void* z,
                                bool z_bf16, TOut* __restrict__ out,
                                std::uint8_t* __restrict__ scales, int heads, int k_heads,
                                int owners, int padded_owners, bool grouped, int channels,
                                std::int64_t sb1, std::int64_t sb2, float scale, float norm_eps,
                                bool silu, bool vec) {
  constexpr int kS = 128;
  constexpr int kColumns = kGdnColumns;  // 4
  constexpr int kLanes = 32 / kColumns;  // 8
  constexpr int kRows = kS / kLanes;     // 16
  static_assert(kColumns == 4 && kLanes == 8 && kRows == 16);

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = (warp * 32) + lane;
  const int lane_in_col = lane & 7;
  const int col_in_warp = lane >> 3;
  const int h = static_cast<int>(blockIdx.x);
  const int o = static_cast<int>(blockIdx.z);
  const int hq = grouped ? h / (heads / k_heads) : h % k_heads;

  __shared__ __align__(16) float sh_q[kS];
  __shared__ __align__(16) float sh_k[kS];
  __shared__ __align__(16) float sh_o[kS];
  struct alignas(4) Q16Stage8 {
    short qs[8][kColumns][kS];
  };
  struct EmptyStage {
    std::uint8_t unused;
  };
  __shared__ std::conditional_t<std::is_same_v<TState, GdnBlockQ16_0>, Q16Stage8, EmptyStage>
      sh_stage;

  ggml_cuda_pdl_sync();

  const float* base_conv = conv + (static_cast<std::int64_t>(o) * channels);
  const float* qt = base_conv + (static_cast<std::int64_t>(hq) * kS);
  const float* kt = base_conv + (static_cast<std::int64_t>(k_heads + hq) * kS);
  const float* vt = base_conv + (static_cast<std::int64_t>((2 * k_heads) + h) * kS);
  if (tid < kS) {
    sh_q[tid] = qt[tid];
  } else {
    sh_k[tid - kS] = kt[tid - kS];
  }
  __syncthreads();

  const std::int64_t gb =
      (static_cast<std::int64_t>(o) * sb2) + (static_cast<std::int64_t>(h) * sb1);
  const float beta_t = beta[gb];
  const float g_t = expf(g[gb]);
  TState* state = PickOwner(states, o);

#pragma unroll 1
  for (int iter = 0; iter < 4; ++iter) {
    const int warp_col0 = (warp * 16) + (iter * kColumns);
    const int col = warp_col0 + col_in_warp;
    float s[kRows];
    if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
      auto& sh_qs = sh_stage.qs;
      const GdnBlockQ16_0* head_blks = state + (static_cast<std::int64_t>(h) * kS);
      const float sc = __ldcs(&head_blks[col].scale);
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        const auto* qs32 = reinterpret_cast<const std::uint32_t*>(head_blks[warp_col0 + c].qs);
        auto* dst32 = reinterpret_cast<std::uint32_t*>(sh_qs[warp][c]);
        dst32[lane] = __ldcs(qs32 + lane);
        dst32[32 + lane] = __ldcs(qs32 + 32 + lane);
      }
      __syncwarp();
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        s[r] = static_cast<float>(sh_qs[warp][col_in_warp][(r * kLanes) + lane_in_col]) * sc;
      }
    } else {
      const TState* s0 = state + (static_cast<std::int64_t>(h) * kS * kS);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        s[r] =
            GdnStateLoad(s0 + (static_cast<std::int64_t>(col) * kS) + (r * kLanes) + lane_in_col);
      }
    }

    const float vr = vt[col];
    float kv = fmaf(sh_k[lane_in_col], s[0], 0.0f);
#pragma unroll
    for (int r = 1; r < kRows; ++r) {
      kv = fmaf(sh_k[(r * kLanes) + lane_in_col], s[r], kv);
    }
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      kv = __fadd_rn(kv, __shfl_xor_sync(0xffffffffu, kv, offset, kLanes));
    }
    const float delta = __fmul_rn(beta_t, fmaf(-g_t, kv, vr));
    s[0] = fmaf(g_t, s[0], __fmul_rn(sh_k[lane_in_col], delta));
    float at = fmaf(sh_q[lane_in_col], s[0], 0.0f);
#pragma unroll
    for (int r = 1; r < kRows; ++r) {
      const int idx = (r * kLanes) + lane_in_col;
      s[r] = fmaf(g_t, s[r], __fmul_rn(sh_k[idx], delta));
      at = fmaf(sh_q[idx], s[r], at);
    }
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      at = __fadd_rn(at, __shfl_xor_sync(0xffffffffu, at, offset, kLanes));
    }
    if (lane_in_col == 0) {
      sh_o[col] = __fmul_rn(at, scale);
    }

    if constexpr (kWrite) {
      if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
        auto& sh_qs = sh_stage.qs;
        __syncwarp();
        float amax = 0.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          amax = fmaxf(amax, fabsf(s[r]));
        }
#pragma unroll
        for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, kLanes));
        }
        GdnBlockQ16_0* head_blks = state + (static_cast<std::int64_t>(h) * kS);
        const bool valid = amax > 1e-30f && isfinite(amax);
        const float sc = valid ? (amax * (1.0f / 32767.0f)) : 0.0f;
        const float inv = valid ? __fdiv_rn(32767.0f, amax) : 0.0f;
        if (lane_in_col == 0) {
          __stcs(&head_blks[col].scale, sc);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const short qv = (valid && isfinite(s[r])) ? static_cast<short>(__float2int_rn(fminf(
                                                           fmaxf(s[r] * inv, -32767.0f), 32767.0f)))
                                                     : static_cast<short>(0);
          sh_qs[warp][col_in_warp][(r * kLanes) + lane_in_col] = qv;
        }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          auto* qs32 = reinterpret_cast<std::uint32_t*>(head_blks[warp_col0 + c].qs);
          const auto* src32 = reinterpret_cast<const std::uint32_t*>(sh_qs[warp][c]);
          __stcs(qs32 + lane, src32[lane]);
          __stcs(qs32 + 32 + lane, src32[32 + lane]);
        }
      } else {
        TState* s1 = state + (static_cast<std::int64_t>(h) * kS * kS);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          GdnStateStore(s1 + (static_cast<std::int64_t>(col) * kS) + (r * kLanes) + lane_in_col,
                        s[r]);
        }
      }
    }
  }

  __syncthreads();
  ggml_cuda_pdl_lc();

  const auto load_z = [&](std::int64_t idx) -> float {
    if (z_bf16) {
      return __bfloat162float(static_cast<const nv_bfloat16*>(z)[idx]);
    }
    return static_cast<const float*>(z)[idx];
  };
  const int row = (o * heads) + h;
  const std::int64_t row_base = static_cast<std::int64_t>(row) * kS;
  if constexpr (kMxfp8) {
    if (warp == 0) {
      float v[4];
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[k] = sh_o[(32 * k) + lane];
        sum = fmaf(v[k], v[k], sum);
      }
      const float s = rsqrtf(fmaf(WarpSum(sum), 1.0f / 128.0f, norm_eps));
      const auto blocks = static_cast<std::uint64_t>(heads) * 4;
      auto* codes = reinterpret_cast<std::uint8_t*>(out);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int d = (32 * k) + lane;
        const float zv = load_z(row_base + d);
        const float y = s * v[k] * norm_w[d] * (silu ? zv * Sigmoid(zv) : Sigmoid(zv));
        float amax = fabsf(y);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
        }
        const std::uint32_t e = mxfp8::ScaleCode(amax);
        codes[row_base + d] = static_cast<std::uint8_t>(
            __nv_cvt_float_to_fp8(y * mxfp8::InverseScale(e), __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) {
          scales[moe::SfOffset(static_cast<std::uint64_t>(o),
                               (static_cast<std::uint64_t>(h) * 4) + static_cast<std::uint64_t>(k),
                               blocks)] = static_cast<std::uint8_t>(e);
        }
      }
    }
    if (o == 0 && padded_owners > owners) {
      const std::uint64_t pad_count = static_cast<std::uint64_t>(padded_owners - owners);
      const std::uint64_t blocks = static_cast<std::uint64_t>(heads) * 4;
      const std::uint64_t total_pad = pad_count * 4;
      for (std::uint64_t idx = static_cast<std::uint64_t>(tid); idx < total_pad; idx += 256) {
        const std::uint64_t pr = static_cast<std::uint64_t>(owners) + (idx >> 2);
        const std::uint64_t bk = (static_cast<std::uint64_t>(h) * 4) + (idx & 3);
        scales[moe::SfOffset(pr, bk, blocks)] = 0;
      }
    }
  } else {
    if (warp == 0) {
      float v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[k] = sh_o[(32 * k) + lane];
      }
      float tmp = 0.0f;
      if (vec) {
        tmp = WarpSum(RmsNormAdd4(0.0f, reinterpret_cast<const float4*>(sh_o)[lane]));
      } else {
        float quarter[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          quarter[k] = WarpSum(fmaf(v[k], v[k], 0.0f));
        }
        const float mine = lane == 0   ? quarter[0]
                           : lane == 1 ? quarter[1]
                           : lane == 2 ? quarter[2]
                           : lane == 3 ? quarter[3]
                                       : 0.0f;
        tmp = WarpSum(mine);
      }
      const float s = RmsNormScale(tmp, kS, norm_eps,
                                   vec ? RmsNormOrderOf(kS, true) : RmsNormOrder{256, 1, false});
      TOut* dst = out + row_base;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int d = (32 * k) + lane;
        const float zv = load_z(row_base + d);
        dst[d] = Store<TOut>(s * v[k] * norm_w[d] * (silu ? zv * Sigmoid(zv) : Sigmoid(zv)));
      }
    }
  }
}

// Shared single-warp RMSNorm + gate + F32/BF16/MXFP8 store epilogue for a single
// 128-wide head row `sh_o_row[128]` at token index `row_idx` and head `h`.
template <typename TOut, bool kMxfp8>
__device__ __forceinline__ void GdnNormGateWarpEpilogue(
    const float* sh_o_row, const float* norm_w, const void* z, bool z_bf16, TOut* __restrict__ out,
    std::uint8_t* __restrict__ scales, int heads, int h, int row_idx, float norm_eps, bool silu,
    bool vec, int lane) {
  constexpr int kS = 128;
  const auto load_z = [&](std::int64_t idx) -> float {
    if (z_bf16) {
      return __bfloat162float(static_cast<const nv_bfloat16*>(z)[idx]);
    }
    return static_cast<const float*>(z)[idx];
  };
  const std::int64_t row_base =
      ((static_cast<std::int64_t>(row_idx) * heads) + h) * static_cast<std::int64_t>(kS);
  if constexpr (kMxfp8) {
    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[k] = sh_o_row[(32 * k) + lane];
      sum = fmaf(v[k], v[k], sum);
    }
    const float s = rsqrtf(fmaf(WarpSum(sum), 1.0f / 128.0f, norm_eps));
    const auto blocks = static_cast<std::uint64_t>(heads) * 4;
    auto* codes = reinterpret_cast<std::uint8_t*>(out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = (32 * k) + lane;
      const float zv = load_z(row_base + d);
      const float y = s * v[k] * norm_w[d] * (silu ? zv * Sigmoid(zv) : Sigmoid(zv));
      float amax = fabsf(y);
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
      }
      const std::uint32_t e = mxfp8::ScaleCode(amax);
      codes[row_base + d] = static_cast<std::uint8_t>(
          __nv_cvt_float_to_fp8(y * mxfp8::InverseScale(e), __NV_SATFINITE, __NV_E4M3));
      if (lane == 0) {
        scales[moe::SfOffset(static_cast<std::uint64_t>(row_idx),
                             (static_cast<std::uint64_t>(h) * 4) + static_cast<std::uint64_t>(k),
                             blocks)] = static_cast<std::uint8_t>(e);
      }
    }
  } else {
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[k] = sh_o_row[(32 * k) + lane];
    }
    float tmp = 0.0f;
    if (vec) {
      tmp = WarpSum(RmsNormAdd4(0.0f, reinterpret_cast<const float4*>(sh_o_row)[lane]));
    } else {
      float quarter[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        quarter[k] = WarpSum(fmaf(v[k], v[k], 0.0f));
      }
      const float mine = lane == 0   ? quarter[0]
                         : lane == 1 ? quarter[1]
                         : lane == 2 ? quarter[2]
                         : lane == 3 ? quarter[3]
                                     : 0.0f;
      tmp = WarpSum(mine);
    }
    const float s = RmsNormScale(tmp, kS, norm_eps,
                                 vec ? RmsNormOrderOf(kS, true) : RmsNormOrder{256, 1, false});
    TOut* dst = out + row_base;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = (32 * k) + lane;
      const float zv = load_z(row_base + d);
      dst[d] = Store<TOut>(s * v[k] * norm_w[d] * (silu ? zv * Sigmoid(zv) : Sigmoid(zv)));
    }
  }
}

// Fused multi-owner multi-token (2..16 tokens/owner) GDN recurrence + gated output RMSNorm
// (F32, BF16, or MXFP8): 1 CTA per (head, owner), 8 warps (256 threads). Keeps state in
// registers across all n_per_owner tokens, stages q/k/o in SMEM (<= 32 KiB), and runs up to
// 8 warps in parallel for the norm+gate epilogue.
template <typename TState, typename TOut, bool kMxfp8, bool kWrite = true>
__global__ void __launch_bounds__(256)
    GdnOwnersStepNormGateMultiKernel(const float* conv, const float* g, const float* beta,
                                     GdnOwnerPointers<TState> states, const float* norm_w,
                                     const void* z, bool z_bf16, TOut* __restrict__ out,
                                     std::uint8_t* __restrict__ scales, int heads, int k_heads,
                                     int owners, int n, int total_rows, int padded_rows,
                                     bool grouped, int channels, std::int64_t sb1, std::int64_t sb2,
                                     float scale, float norm_eps, bool silu, bool vec) {
  constexpr int kS = 128;
  constexpr int kColumns = kGdnColumns;
  constexpr int kLanes = 32 / kColumns;
  constexpr int kRows = kS / kLanes;
  constexpr int kMaxT = kGatedDeltaNetLanesTokens;
  static_assert(kColumns == 4 && kLanes == 8 && kRows == 16 && kMaxT == 16);

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = (warp * 32) + lane;
  const int lane_in_col = lane & 7;
  const int col_in_warp = lane >> 3;
  const int h = static_cast<int>(blockIdx.x);
  const int o = static_cast<int>(blockIdx.z);
  const int hq = grouped ? h / (heads / k_heads) : h % k_heads;

  __shared__ __align__(16) float sh_q[kMaxT][kS];
  __shared__ __align__(16) float sh_k[kMaxT][kS];
  __shared__ __align__(16) float sh_o[kMaxT][kS];
  struct alignas(4) Q16Stage8 {
    short qs[8][kColumns][kS];
  };
  struct EmptyStage {
    std::uint8_t unused;
  };
  __shared__ std::conditional_t<std::is_same_v<TState, GdnBlockQ16_0>, Q16Stage8, EmptyStage>
      sh_stage;

  ggml_cuda_pdl_sync();

  const std::int64_t owner_row0 = static_cast<std::int64_t>(o) * n;
  const int total_qk = n * kS;
  for (int idx = tid; idx < total_qk; idx += 256) {
    const int t = idx >> 7;
    const int d = idx & 127;
    const float* base_conv = conv + ((owner_row0 + t) * channels);
    sh_q[t][d] = base_conv[(static_cast<std::int64_t>(hq) * kS) + d];
    sh_k[t][d] = base_conv[(static_cast<std::int64_t>(k_heads + hq) * kS) + d];
  }
  __syncthreads();

  TState* state = PickOwner(states, o);

#pragma unroll 1
  for (int iter = 0; iter < 4; ++iter) {
    const int warp_col0 = (warp * 16) + (iter * kColumns);
    const int col = warp_col0 + col_in_warp;
    float s[kRows];
    if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
      auto& sh_qs = sh_stage.qs;
      const GdnBlockQ16_0* head_blks = state + (static_cast<std::int64_t>(h) * kS);
      const float sc = __ldcs(&head_blks[col].scale);
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        const auto* qs32 = reinterpret_cast<const std::uint32_t*>(head_blks[warp_col0 + c].qs);
        auto* dst32 = reinterpret_cast<std::uint32_t*>(sh_qs[warp][c]);
        dst32[lane] = __ldcs(qs32 + lane);
        dst32[32 + lane] = __ldcs(qs32 + 32 + lane);
      }
      __syncwarp();
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        s[r] = static_cast<float>(sh_qs[warp][col_in_warp][(r * kLanes) + lane_in_col]) * sc;
      }
    } else {
      const TState* s0 = state + (static_cast<std::int64_t>(h) * kS * kS);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        s[r] =
            GdnStateLoad(s0 + (static_cast<std::int64_t>(col) * kS) + (r * kLanes) + lane_in_col);
      }
    }

    for (int t = 0; t < n; ++t) {
      const std::int64_t row_t = owner_row0 + t;
      const float* vt =
          conv + (row_t * channels) + (static_cast<std::int64_t>((2 * k_heads) + h) * kS);
      const std::int64_t gb = (row_t * sb2) + (static_cast<std::int64_t>(h) * sb1);
      const float beta_t = beta[gb];
      const float g_t = expf(g[gb]);
      const float vr = vt[col];
      float kv = fmaf(sh_k[t][lane_in_col], s[0], 0.0f);
#pragma unroll
      for (int r = 1; r < kRows; ++r) {
        kv = fmaf(sh_k[t][(r * kLanes) + lane_in_col], s[r], kv);
      }
#pragma unroll
      for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
        kv = __fadd_rn(kv, __shfl_xor_sync(0xffffffffu, kv, offset, kLanes));
      }
      const float delta = __fmul_rn(beta_t, fmaf(-g_t, kv, vr));
      s[0] = fmaf(g_t, s[0], __fmul_rn(sh_k[t][lane_in_col], delta));
      float at = fmaf(sh_q[t][lane_in_col], s[0], 0.0f);
#pragma unroll
      for (int r = 1; r < kRows; ++r) {
        const int idx = (r * kLanes) + lane_in_col;
        s[r] = fmaf(g_t, s[r], __fmul_rn(sh_k[t][idx], delta));
        at = fmaf(sh_q[t][idx], s[r], at);
      }
#pragma unroll
      for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
        at = __fadd_rn(at, __shfl_xor_sync(0xffffffffu, at, offset, kLanes));
      }
      if (lane_in_col == 0) {
        sh_o[t][col] = __fmul_rn(at, scale);
      }
    }

    if constexpr (kWrite) {
      if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
        auto& sh_qs = sh_stage.qs;
        __syncwarp();
        float amax = 0.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          amax = fmaxf(amax, fabsf(s[r]));
        }
#pragma unroll
        for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, kLanes));
        }
        GdnBlockQ16_0* head_blks = state + (static_cast<std::int64_t>(h) * kS);
        const bool valid = amax > 1e-30f && isfinite(amax);
        const float sc = valid ? (amax * (1.0f / 32767.0f)) : 0.0f;
        const float inv = valid ? __fdiv_rn(32767.0f, amax) : 0.0f;
        if (lane_in_col == 0) {
          __stcs(&head_blks[col].scale, sc);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const short qv = (valid && isfinite(s[r])) ? static_cast<short>(__float2int_rn(fminf(
                                                           fmaxf(s[r] * inv, -32767.0f), 32767.0f)))
                                                     : static_cast<short>(0);
          sh_qs[warp][col_in_warp][(r * kLanes) + lane_in_col] = qv;
        }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          auto* qs32 = reinterpret_cast<std::uint32_t*>(head_blks[warp_col0 + c].qs);
          const auto* src32 = reinterpret_cast<const std::uint32_t*>(sh_qs[warp][c]);
          __stcs(qs32 + lane, src32[lane]);
          __stcs(qs32 + 32 + lane, src32[32 + lane]);
        }
      } else {
        TState* s1 = state + (static_cast<std::int64_t>(h) * kS * kS);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          GdnStateStore(s1 + (static_cast<std::int64_t>(col) * kS) + (r * kLanes) + lane_in_col,
                        s[r]);
        }
      }
    }
  }

  __syncthreads();
  ggml_cuda_pdl_lc();

  for (int t = warp; t < n; t += 8) {
    GdnNormGateWarpEpilogue<TOut, kMxfp8>(sh_o[t], norm_w, z, z_bf16, out, scales, heads, h,
                                          static_cast<int>(owner_row0 + t), norm_eps, silu, vec,
                                          lane);
  }
  if constexpr (kMxfp8) {
    if (o == 0 && padded_rows > total_rows) {
      const std::uint64_t pad_count = static_cast<std::uint64_t>(padded_rows - total_rows);
      const std::uint64_t blocks = static_cast<std::uint64_t>(heads) * 4;
      const std::uint64_t total_pad = pad_count * 4;
      for (std::uint64_t idx = static_cast<std::uint64_t>(tid); idx < total_pad; idx += 256) {
        const std::uint64_t pr = static_cast<std::uint64_t>(total_rows) + (idx >> 2);
        const std::uint64_t bk = (static_cast<std::uint64_t>(h) * 4) + (idx & 3);
        scales[moe::SfOffset(pr, bk, blocks)] = 0;
      }
    }
  }
}

// Fused single-owner 1..16-token GDN recurrence + gated output RMSNorm (F32, BF16,
// or MXFP8), supporting both write (decode) and read-only (MTP verify) modes.
template <typename TState, typename TOut, bool kMxfp8, bool kWrite>
__global__ void __launch_bounds__(256)
    GdnStepNormGateKernel(const float* q, const float* k, const float* v, const float* g,
                          const float* beta, TState* state, const float* norm_w, const void* z,
                          bool z_bf16, TOut* __restrict__ out, std::uint8_t* __restrict__ scales,
                          int heads, int k_heads, int tokens, int padded_tokens, bool grouped,
                          std::int64_t qb1, std::int64_t qb2, std::int64_t vb1, std::int64_t vb2,
                          std::int64_t sb1, std::int64_t sb2, float scale, float norm_eps,
                          bool silu, bool vec) {
  constexpr int kS = 128;
  constexpr int kColumns = kGdnColumns;
  constexpr int kLanes = 32 / kColumns;
  constexpr int kRows = kS / kLanes;
  constexpr int kMaxT = kGatedDeltaNetLanesTokens;
  static_assert(kColumns == 4 && kLanes == 8 && kRows == 16 && kMaxT == 16);

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = (warp * 32) + lane;
  const int lane_in_col = lane & 7;
  const int col_in_warp = lane >> 3;
  const int h = static_cast<int>(blockIdx.x);
  const int hq = grouped ? h / (heads / k_heads) : h % k_heads;

  __shared__ __align__(16) float sh_q[kMaxT][kS];
  __shared__ __align__(16) float sh_k[kMaxT][kS];
  __shared__ __align__(16) float sh_o[kMaxT][kS];
  struct alignas(4) Q16Stage8 {
    short qs[8][kColumns][kS];
  };
  struct EmptyStage {
    std::uint8_t unused;
  };
  __shared__ std::conditional_t<std::is_same_v<TState, GdnBlockQ16_0>, Q16Stage8, EmptyStage>
      sh_stage;

  ggml_cuda_pdl_sync();

  const int total_qk = tokens * kS;
  for (int idx = tid; idx < total_qk; idx += 256) {
    const int t = idx >> 7;
    const int d = idx & 127;
    const std::int64_t qk_off = (static_cast<std::int64_t>(t) * qb2) + (hq * qb1) + d;
    sh_q[t][d] = q[qk_off];
    sh_k[t][d] = k[qk_off];
  }
  __syncthreads();

#pragma unroll 1
  for (int iter = 0; iter < 4; ++iter) {
    const int warp_col0 = (warp * 16) + (iter * kColumns);
    const int col = warp_col0 + col_in_warp;
    float s[kRows];
    if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
      auto& sh_qs = sh_stage.qs;
      const GdnBlockQ16_0* head_blks = state + (static_cast<std::int64_t>(h) * kS);
      const float sc = __ldcs(&head_blks[col].scale);
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        const auto* qs32 = reinterpret_cast<const std::uint32_t*>(head_blks[warp_col0 + c].qs);
        auto* dst32 = reinterpret_cast<std::uint32_t*>(sh_qs[warp][c]);
        dst32[lane] = __ldcs(qs32 + lane);
        dst32[32 + lane] = __ldcs(qs32 + 32 + lane);
      }
      __syncwarp();
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        s[r] = static_cast<float>(sh_qs[warp][col_in_warp][(r * kLanes) + lane_in_col]) * sc;
      }
    } else {
      const TState* s0 = state + (static_cast<std::int64_t>(h) * kS * kS);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        s[r] =
            GdnStateLoad(s0 + (static_cast<std::int64_t>(col) * kS) + (r * kLanes) + lane_in_col);
      }
    }

    for (int t = 0; t < tokens; ++t) {
      const float* vt = v + (static_cast<std::int64_t>(t) * vb2) + (h * vb1);
      const std::int64_t gb =
          (static_cast<std::int64_t>(t) * sb2) + (static_cast<std::int64_t>(h) * sb1);
      const float beta_t = beta[gb];
      const float g_t = expf(g[gb]);
      const float vr = vt[col];
      float kv = fmaf(sh_k[t][lane_in_col], s[0], 0.0f);
#pragma unroll
      for (int r = 1; r < kRows; ++r) {
        kv = fmaf(sh_k[t][(r * kLanes) + lane_in_col], s[r], kv);
      }
#pragma unroll
      for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
        kv = __fadd_rn(kv, __shfl_xor_sync(0xffffffffu, kv, offset, kLanes));
      }
      const float delta = __fmul_rn(beta_t, fmaf(-g_t, kv, vr));
      s[0] = fmaf(g_t, s[0], __fmul_rn(sh_k[t][lane_in_col], delta));
      float at = fmaf(sh_q[t][lane_in_col], s[0], 0.0f);
#pragma unroll
      for (int r = 1; r < kRows; ++r) {
        const int idx = (r * kLanes) + lane_in_col;
        s[r] = fmaf(g_t, s[r], __fmul_rn(sh_k[t][idx], delta));
        at = fmaf(sh_q[t][idx], s[r], at);
      }
#pragma unroll
      for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
        at = __fadd_rn(at, __shfl_xor_sync(0xffffffffu, at, offset, kLanes));
      }
      if (lane_in_col == 0) {
        sh_o[t][col] = __fmul_rn(at, scale);
      }
    }

    if constexpr (kWrite) {
      if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
        auto& sh_qs = sh_stage.qs;
        __syncwarp();
        float amax = 0.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          amax = fmaxf(amax, fabsf(s[r]));
        }
#pragma unroll
        for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, kLanes));
        }
        GdnBlockQ16_0* head_blks = state + (static_cast<std::int64_t>(h) * kS);
        const bool valid = amax > 1e-30f && isfinite(amax);
        const float sc = valid ? (amax * (1.0f / 32767.0f)) : 0.0f;
        const float inv = valid ? __fdiv_rn(32767.0f, amax) : 0.0f;
        if (lane_in_col == 0) {
          __stcs(&head_blks[col].scale, sc);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const short qv = (valid && isfinite(s[r])) ? static_cast<short>(__float2int_rn(fminf(
                                                           fmaxf(s[r] * inv, -32767.0f), 32767.0f)))
                                                     : static_cast<short>(0);
          sh_qs[warp][col_in_warp][(r * kLanes) + lane_in_col] = qv;
        }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          auto* qs32 = reinterpret_cast<std::uint32_t*>(head_blks[warp_col0 + c].qs);
          const auto* src32 = reinterpret_cast<const std::uint32_t*>(sh_qs[warp][c]);
          __stcs(qs32 + lane, src32[lane]);
          __stcs(qs32 + 32 + lane, src32[32 + lane]);
        }
      } else {
        TState* s1 = state + (static_cast<std::int64_t>(h) * kS * kS);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          GdnStateStore(s1 + (static_cast<std::int64_t>(col) * kS) + (r * kLanes) + lane_in_col,
                        s[r]);
        }
      }
    }
  }

  __syncthreads();
  ggml_cuda_pdl_lc();

  for (int t = warp; t < tokens; t += 8) {
    GdnNormGateWarpEpilogue<TOut, kMxfp8>(sh_o[t], norm_w, z, z_bf16, out, scales, heads, h, t,
                                          norm_eps, silu, vec, lane);
  }
  if constexpr (kMxfp8) {
    if (padded_tokens > tokens) {
      const std::uint64_t pad_count = static_cast<std::uint64_t>(padded_tokens - tokens);
      const std::uint64_t blocks = static_cast<std::uint64_t>(heads) * 4;
      const std::uint64_t total_pad = pad_count * 4;
      for (std::uint64_t idx = static_cast<std::uint64_t>(tid); idx < total_pad; idx += 256) {
        const std::uint64_t pr = static_cast<std::uint64_t>(tokens) + (idx >> 2);
        const std::uint64_t bk = (static_cast<std::uint64_t>(h) * 4) + (idx & 3);
        scales[moe::SfOffset(pr, bk, blocks)] = 0;
      }
    }
  }
}

template <int kColumns, int kMaxSk, bool kSsd, typename TState = float>
__global__ void __launch_bounds__(128)
    ScanColumnsKernel(const float* q, const float* k, const float* v, const float* g,
                      const float* beta, const TState* state_in, float* dst, float* state_out,
                      int heads, int qk_heads, int tokens, int sk, int sv, int g_channels,
                      std::int64_t sq1, std::int64_t sq2, std::int64_t sv1, std::int64_t sv2,
                      std::int64_t sg1, std::int64_t sg2, std::int64_t sb1, std::int64_t sb2,
                      float scale, bool mul_a) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  constexpr int kRows = kMaxSk / 32;
  const int lane = static_cast<int>(threadIdx.x);
  const int h = static_cast<int>(blockIdx.x);
  const int col0 =
      ((static_cast<int>(blockIdx.y) * blockDim.y) + static_cast<int>(threadIdx.y)) * kColumns;
  const int hq = kSsd ? (h / (heads / qk_heads)) : (h % qk_heads);
  float s[kColumns][kRows];
  if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
    static_assert(kMaxSk == 128);
    const GdnBlockQ16_0* head_blks = state_in + (static_cast<std::int64_t>(h) * sv);
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      if (col0 + c < sv) {
        const float sc = __ldcs(&head_blks[col0 + c].scale);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const int row = (r * 32) + lane;
          s[c][r] = static_cast<float>(__ldcs(&head_blks[col0 + c].qs[row])) * sc;
        }
      } else {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          s[c][r] = 0.0f;
        }
      }
    }
  } else {
    const TState* s0 = state_in + (static_cast<std::int64_t>(h) * sk * sv);
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      if (col0 + c < sv) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const int row = (r * 32) + lane;
          s[c][r] = (row < sk) ? GdnStateLoad(s0 + (static_cast<std::int64_t>(col0 + c) * sk) + row)
                               : 0.0f;
        }
      } else {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          s[c][r] = 0.0f;
        }
      }
    }
  }
  float* attn = dst + (static_cast<std::int64_t>(h) * sv);
  float kn[kRows];
  float qn[kRows];
  float gn[kRows];
  float vn[kColumns];
  float beta_n = 0.0f;
  const auto load = [&](int t) {
    const float* qt = q + (t * sq2) + (hq * sq1);
    const float* kt = k + (t * sq2) + (hq * sq1);
    const float* vt = v + (t * sv2) + (h * sv1);
    const float* gt = g + (t * sg2) + (h * sg1);
    beta_n = beta[(t * sb2) + (h * sb1)];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int row = (r * 32) + lane;
      kn[r] = (row < sk) ? kt[row] : 0.0f;
      qn[r] = (row < sk) ? qt[row] : 0.0f;
      gn[r] = (row < sk) ? gt[g_channels == 1 ? 0 : row] : 0.0f;
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      vn[c] = (col0 + c < sv) ? vt[col0 + c] : 0.0f;
    }
  };
  if (tokens > 0) {
    load(0);
  }
  for (int t = 0; t < tokens; ++t) {
    float kr[kRows];
    float qr[kRows];
    float gr[kRows];
    float vr[kColumns];
    const float beta_t = beta_n;
    const float g_scalar =
        (g_channels == 1) ? expf((kSsd && mul_a) ? __fmul_rn(beta_t, gn[0]) : gn[0]) : 0.0f;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int row = (r * 32) + lane;
      kr[r] = kn[r];
      qr[r] = qn[r];
      gr[r] = (row < sk) ? ((g_channels == 1) ? g_scalar : expf(gn[r])) : 0.0f;
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      vr[c] = vn[c];
    }
    if (t + 1 < tokens) {
      load(t + 1);
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        s[c][r] = __fmul_rn(gr[r], s[c][r]);
      }
    }
    float at[kColumns];
    if constexpr (kSsd) {
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        const float delta = __fmul_rn(beta_t, vr[c]);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          s[c][r] = fmaf(kr[r], delta, s[c][r]);
        }
        at[c] = fmaf(qr[0], s[c][0], 0.0f);
#pragma unroll
        for (int r = 1; r < kRows; ++r) {
          at[c] = fmaf(qr[r], s[c][r], at[c]);
        }
      }
    } else {
      float kv[kColumns];
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        kv[c] = fmaf(kr[0], s[c][0], 0.0f);
#pragma unroll
        for (int r = 1; r < kRows; ++r) {
          kv[c] = fmaf(kr[r], s[c][r], kv[c]);
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          kv[c] = __fadd_rn(kv[c], __shfl_xor_sync(0xffffffffu, kv[c], offset, 32));
        }
      }
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        const float delta = __fmul_rn(beta_t, __fsub_rn(vr[c], kv[c]));
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          s[c][r] = fmaf(kr[r], delta, s[c][r]);
        }
        at[c] = fmaf(qr[0], s[c][0], 0.0f);
#pragma unroll
        for (int r = 1; r < kRows; ++r) {
          at[c] = fmaf(qr[r], s[c][r], at[c]);
        }
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        at[c] = __fadd_rn(at[c], __shfl_xor_sync(0xffffffffu, at[c], offset, 32));
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        if (col0 + c < sv) {
          attn[col0 + c] = __fmul_rn(at[c], scale);
        }
      }
    }
    attn += static_cast<std::int64_t>(sv) * heads;
  }
  if (state_out == nullptr) {
    return;
  }
  float* s1 = state_out + (static_cast<std::int64_t>(h) * sk * sv);
#pragma unroll
  for (int c = 0; c < kColumns; ++c) {
    if (col0 + c < sv) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int row = (r * 32) + lane;
        if (row < sk) {
          s1[(static_cast<std::int64_t>(col0 + c) * sk) + row] = s[c][r];
        }
      }
    }
  }
}

template <bool kSsd, typename TState = float>
void LaunchScanKernel(cudaStream_t stream, const float* q, const float* k, const float* v,
                      const float* g, const float* beta, const TState* state_in, float* dst,
                      float* state_out, int heads, int qk_heads, int tokens, int sk, int sv,
                      int g_channels, std::int64_t sq1, std::int64_t sq2, std::int64_t sv1,
                      std::int64_t sv2, std::int64_t sg1, std::int64_t sg2, std::int64_t sb1,
                      std::int64_t sb2, float scale, bool mul_a = false) {
  const dim3 block(32, 4);
  const dim3 grid(static_cast<unsigned>(heads),
                  static_cast<unsigned>((sv + 4 * kGdnColumns - 1) / (4 * kGdnColumns)));
  const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
  if constexpr (std::is_same_v<TState, GdnBlockQ16_0>) {
    ggml_cuda_kernel_launch(ScanColumnsKernel<kGdnColumns, 128, kSsd, GdnBlockQ16_0>, params, q, k,
                            v, g, beta, state_in, dst, state_out, heads, qk_heads, tokens, sk, sv,
                            g_channels, sq1, sq2, sv1, sv2, sg1, sg2, sb1, sb2, scale, mul_a);
  } else {
    if (sk <= 32) {
      ggml_cuda_kernel_launch(ScanColumnsKernel<kGdnColumns, 32, kSsd, TState>, params, q, k, v, g,
                              beta, state_in, dst, state_out, heads, qk_heads, tokens, sk, sv,
                              g_channels, sq1, sq2, sv1, sv2, sg1, sg2, sb1, sb2, scale, mul_a);
    } else if (sk <= 64) {
      ggml_cuda_kernel_launch(ScanColumnsKernel<kGdnColumns, 64, kSsd, TState>, params, q, k, v, g,
                              beta, state_in, dst, state_out, heads, qk_heads, tokens, sk, sv,
                              g_channels, sq1, sq2, sv1, sv2, sg1, sg2, sb1, sb2, scale, mul_a);
    } else if (sk <= 128) {
      ggml_cuda_kernel_launch(ScanColumnsKernel<kGdnColumns, 128, kSsd, TState>, params, q, k, v, g,
                              beta, state_in, dst, state_out, heads, qk_heads, tokens, sk, sv,
                              g_channels, sq1, sq2, sv1, sv2, sg1, sg2, sb1, sb2, scale, mul_a);
    } else if (sk <= 256) {
      ggml_cuda_kernel_launch(ScanColumnsKernel<kGdnColumns, 256, kSsd, TState>, params, q, k, v, g,
                              beta, state_in, dst, state_out, heads, qk_heads, tokens, sk, sv,
                              g_channels, sq1, sq2, sv1, sv2, sg1, sg2, sb1, sb2, scale, mul_a);
    } else if (sk <= 512) {
      ggml_cuda_kernel_launch(ScanColumnsKernel<kGdnColumns, 512, kSsd, TState>, params, q, k, v, g,
                              beta, state_in, dst, state_out, heads, qk_heads, tokens, sk, sv,
                              g_channels, sq1, sq2, sv1, sv2, sg1, sg2, sb1, sb2, scale, mul_a);
    }
  }
}

__global__ void __launch_bounds__(256)
    SsmDtKernel(const float* dt_raw, const float* dt_bias, float* dst, int heads, int rows,
                std::int64_t raw_stride, int has_clamp, float dt_min, float dt_max) {
  const std::int64_t idx =
      (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + static_cast<std::int64_t>(threadIdx.x);
  const std::int64_t total = static_cast<std::int64_t>(heads) * rows;
  ggml_cuda_pdl_sync();
  if (idx >= total) {
    ggml_cuda_pdl_lc();
    return;
  }
  const int h = static_cast<int>(idx % heads);
  const std::int64_t r = idx / heads;
  const float x = __fadd_rn(dt_raw[(r * raw_stride) + h], dt_bias[h]);
  ggml_cuda_pdl_lc();
  float dt = x > 20.0f ? x : log1pf(expf(x));
  if (has_clamp != 0) {
    dt = fminf(fmaxf(dt, dt_min), dt_max);
  }
  dst[idx] = dt;
}

// The same recurrence with each value column split over 8 lanes of 16
// rows (4 columns a warp, 16 warps a block: 64 columns of one head; lane
// part p holds rows 32j + 4p .. 32j + 4p + 3, so that the 8 parts' float4
// reads of a staged row are 128 contiguous bytes, free of bank conflicts). The
// recurrence is sequential in tokens, and each token's k, q and v come from
// memory: read one token at a time, every step waits a memory latency. So
// the block stages chunks of kGdnChunk tokens' k, q, v, gate and beta in
// shared memory with asynchronous copies, the next chunk's while it runs
// this one's. The column sums take three shuffle steps. The F32 sums run in
// another order than upstream's, so the results differ from its in the
// last bits (tests/unit/qwen38_fused_test.cc bounds them).
constexpr int kGdnChunk = 16;
constexpr int kGdnBlockColumns = 64;
struct GdnStage {
  float k[kGdnChunk][128];
  float q[kGdnChunk][128];
  float v[kGdnChunk][kGdnBlockColumns];
  float g[kGdnChunk];
  float beta[kGdnChunk];
};

__global__ void __launch_bounds__(512, 2)
    GdnLanesKernel(const float* __restrict__ q, const float* __restrict__ k,
                   const float* __restrict__ v, const float* __restrict__ g,
                   const float* __restrict__ beta, const float* __restrict__ state_in,
                   float* __restrict__ dst, float* __restrict__ state_out, int heads, int qk_heads,
                   int tokens, std::int64_t sq1, std::int64_t sq2, std::int64_t sv1,
                   std::int64_t sv2, std::int64_t sb1, std::int64_t sb2, float scale) {
  constexpr int kS = 128;
  constexpr int kRows = 16;  // rows a lane holds
  __shared__ __align__(16) GdnStage stage[2];
  const int lane = static_cast<int>(threadIdx.x);
  const int tid = (static_cast<int>(threadIdx.y) * 32) + lane;
  const int part = lane % 8;  // which 16 rows
  const int h = static_cast<int>(blockIdx.x);
  const int col0 = static_cast<int>(blockIdx.y) * kGdnBlockColumns;
  const int local = (static_cast<int>(threadIdx.y) * 4) + (lane / 8);  // column in the block
  const int col = col0 + local;
  const int hq = h % qk_heads;
  const auto load = [&](int chunk, GdnStage& to) {
    const int t0 = chunk * kGdnChunk;
    const int n = min(kGdnChunk, tokens - t0);
    for (int i = tid; i < n * 32; i += 512) {
      const int tok = i / 32;
      const int ch = i % 32;
      const std::int64_t at = ((t0 + tok) * sq2) + (hq * sq1) + (ch * 4);
      __pipeline_memcpy_async(&to.k[tok][ch * 4], k + at, 16);
      __pipeline_memcpy_async(&to.q[tok][ch * 4], q + at, 16);
    }
    for (int i = tid; i < n * (kGdnBlockColumns / 4); i += 512) {
      const int tok = i / (kGdnBlockColumns / 4);
      const int ch = i % (kGdnBlockColumns / 4);
      __pipeline_memcpy_async(&to.v[tok][ch * 4],
                              v + ((t0 + tok) * sv2) + (h * sv1) + col0 + (ch * 4), 16);
    }
    if (tid < n) {
      const std::int64_t gb = ((t0 + tid) * sb2) + (h * sb1);
      __pipeline_memcpy_async(&to.g[tid], g + gb, 4);
      __pipeline_memcpy_async(&to.beta[tid], beta + gb, 4);
    }
    __pipeline_commit();
  };
  // Element i of a lane's rows is row Row(i).
  const auto row = [part](int i) { return (32 * (i / 4)) + (4 * part) + (i % 4); };
  float s[kRows];
  const float* s0 =
      state_in + (static_cast<std::int64_t>(h) * kS * kS) + (static_cast<std::int64_t>(col) * kS);
#pragma unroll
  for (int i = 0; i < kRows; i += 4) {
    const float4 f = *reinterpret_cast<const float4*>(s0 + row(i));
    s[i] = f.x;
    s[i + 1] = f.y;
    s[i + 2] = f.z;
    s[i + 3] = f.w;
  }
  float* attn = dst + (static_cast<std::int64_t>(h) * kS) + col;
  const int chunks = (tokens + kGdnChunk - 1) / kGdnChunk;
  if (chunks > 0) {
    load(0, stage[0]);
  }
  for (int c = 0; c < chunks; ++c) {
    if (c + 1 < chunks) {
      load(c + 1, stage[(c + 1) % 2]);
      __pipeline_wait_prior(1);
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();
    const GdnStage& st = stage[c % 2];
    const int n = min(kGdnChunk, tokens - (c * kGdnChunk));
    for (int tok = 0; tok < n; ++tok) {
      const float beta_t = st.beta[tok];
      const float g_t = expf(st.g[tok]);
      const float v_t = st.v[tok][local];
      float kr[kRows];
#pragma unroll
      for (int i = 0; i < kRows; i += 4) {
        const float4 kf = *reinterpret_cast<const float4*>(&st.k[tok][row(i)]);
        kr[i] = kf.x;
        kr[i + 1] = kf.y;
        kr[i + 2] = kf.z;
        kr[i + 3] = kf.w;
      }
      float kv = 0.0f;
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        kv = fmaf(kr[i], s[i], kv);
      }
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        kv += __shfl_xor_sync(0xffffffffu, kv, offset, 32);
      }
      const float delta = beta_t * fmaf(-g_t, kv, v_t);
      float at = 0.0f;
#pragma unroll
      for (int i = 0; i < kRows; i += 4) {
        const float4 qf = *reinterpret_cast<const float4*>(&st.q[tok][row(i)]);
        const float qr[4] = {qf.x, qf.y, qf.z, qf.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          s[i + j] = fmaf(g_t, s[i + j], kr[i + j] * delta);
          at = fmaf(qr[j], s[i + j], at);
        }
      }
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        at += __shfl_xor_sync(0xffffffffu, at, offset, 32);
      }
      if (part == 0) {
        *attn = at * scale;
      }
      attn += static_cast<std::int64_t>(kS) * heads;
    }
    // The buffer is loaded again two chunks on.
    __syncthreads();
  }
  float* s1 =
      state_out + (static_cast<std::int64_t>(h) * kS * kS) + (static_cast<std::int64_t>(col) * kS);
#pragma unroll
  for (int i = 0; i < kRows; i += 4) {
    *reinterpret_cast<float4*>(s1 + row(i)) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
  }
}

// rms_norm_f32's scale of a 128-value row held one value a thread by the
// 128 threads of a block, in its float4 order (rms_norm_order.cuh): a block
// of 32 threads, thread t summing values 4t to 4t + 3, then one warp sum.
// The row is a fresh, aligned intermediate in GGML's graph.
__device__ float RowScale128(float v, float eps, float* shared) {
  const int tid = static_cast<int>(threadIdx.x);
  shared[tid] = v;
  __syncthreads();
  if (tid < 32) {
    const float4 q = reinterpret_cast<const float4*>(shared)[tid];
    // The warp's shuffles order every lane's read before lane 0's write.
    const float tmp = WarpSum(RmsNormAdd4(0.0f, q));
    if (tid == 0) {
      shared[0] = tmp;
    }
  }
  __syncthreads();
  const float tmp = shared[0];
  __syncthreads();  // no thread reuses shared before every thread has read it
  return RmsNormScale(tmp, 128, eps, RmsNormOrderOf(128, true));
}

// Batched 4-token RowScale128: all 4 warps of the 128-thread block reduce one
// token each in parallel in the exact same float4 order as RowScale128,
// cutting __syncthreads() barriers by 6x (2 barriers per 4 tokens vs 12).
__device__ __forceinline__ void RowScale128x4(float v0, float v1, float v2, float v3, float eps,
                                              float (*shared4)[128], float* scale_s) {
  const int tid = static_cast<int>(threadIdx.x);
  shared4[0][tid] = v0;
  shared4[1][tid] = v1;
  shared4[2][tid] = v2;
  shared4[3][tid] = v3;
  __syncthreads();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float4 q = reinterpret_cast<const float4*>(shared4[warp])[lane];
  const float tmp = WarpSum(RmsNormAdd4(0.0f, q));
  if (lane == 0) {
    scale_s[warp] = RmsNormScale(tmp, 128, eps, RmsNormOrderOf(128, true));
  }
  __syncthreads();
}

// One head of one token a block, a channel a thread: the 4-tap causal
// convolution over the history then the rows (ssm_conv's multiply-add chain
// and its zero bias), silu, and for the query and key heads the L2 norm
// (rms_norm with eps, then scale_f32's scale).
__device__ __forceinline__ float Load(const float* p) { return *p; }
__device__ __forceinline__ float Load(const nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float Load(const __half* p) { return __half2float(*p); }

template <typename T>
__global__ void __launch_bounds__(128)
    GdnConvKernel(const T* __restrict__ x, const float* __restrict__ history,
                  const float* __restrict__ weight, float* __restrict__ out, int channels,
                  int qk_channels, int tokens, float eps, float scale, float bias) {
  ggml_cuda_pdl_sync();
  __shared__ __align__(16) float shared4[4][128];
  __shared__ float scale_s[4];
  __shared__ __align__(16) float sh_hist[128 * 3];
  const int tid = static_cast<int>(threadIdx.x);
  const int c0 = static_cast<int>(blockIdx.x) * 128;
  const int c = c0 + tid;
  const int t0 = static_cast<int>(blockIdx.y) * 32;
  const int t_end = min(tokens, t0 + 32);

  // Coalesced load of the 3-tap history only for the first strip (t0 == 0).
  if (t0 < 3) {
    const float* hist_base = history + (static_cast<std::int64_t>(c0) * 3);
    sh_hist[tid] = hist_base[tid];
    sh_hist[128 + tid] = hist_base[128 + tid];
    sh_hist[256 + tid] = hist_base[256 + tid];
    __syncthreads();
  }

  float4 w4;
  if ((reinterpret_cast<std::uintptr_t>(weight) & 15U) == 0U) {
    w4 = __ldg(reinterpret_cast<const float4*>(weight + (c * 4)));
  } else {
    const float* w = weight + (c * 4);
    w4 = make_float4(__ldg(w), __ldg(w + 1), __ldg(w + 2), __ldg(w + 3));
  }

  float in[4];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int tau = t0 + j;
    in[j] = tau < 3 ? sh_hist[(tid * 3) + tau]
                    : Load(x + (static_cast<std::int64_t>(tau - 3) * channels) + c);
  }

  const bool is_qk = (c0 < qk_channels);
  const auto conv_silu = [&](float a, float b, float d, float e) __attribute__((always_inline)) {
    float sum = fmaf(a, w4.x, 0.0f);
    sum = fmaf(b, w4.y, sum);
    sum = fmaf(d, w4.z, sum);
    sum = fmaf(e, w4.w, sum);
    sum = sum + bias;
    return sum / (1.0f + expf(-sum));  // ggml_cuda_op_silu_single
  };

  int t = t0;
  for (; t + 3 < t_end; t += 4) {
    const float x0 = Load(x + (static_cast<std::int64_t>(t + 0) * channels) + c);
    const float x1 = Load(x + (static_cast<std::int64_t>(t + 1) * channels) + c);
    const float x2 = Load(x + (static_cast<std::int64_t>(t + 2) * channels) + c);
    const float x3 = Load(x + (static_cast<std::int64_t>(t + 3) * channels) + c);
    const float v0 = conv_silu(in[0], in[1], in[2], x0);
    const float v1 = conv_silu(in[1], in[2], x0, x1);
    const float v2 = conv_silu(in[2], x0, x1, x2);
    const float v3 = conv_silu(x0, x1, x2, x3);
    float y0 = v0;
    float y1 = v1;
    float y2 = v2;
    float y3 = v3;
    if (is_qk) {  // a whole head: uniform
      RowScale128x4(v0, v1, v2, v3, eps, shared4, scale_s);
      y0 = Scale(scale_s[0] * v0, scale, bias);
      y1 = Scale(scale_s[1] * v1, scale, bias);
      y2 = Scale(scale_s[2] * v2, scale, bias);
      y3 = Scale(scale_s[3] * v3, scale, bias);
    }
    out[(static_cast<std::int64_t>(t + 0) * channels) + c] = y0;
    out[(static_cast<std::int64_t>(t + 1) * channels) + c] = y1;
    out[(static_cast<std::int64_t>(t + 2) * channels) + c] = y2;
    out[(static_cast<std::int64_t>(t + 3) * channels) + c] = y3;
    in[0] = x1;
    in[1] = x2;
    in[2] = x3;
  }
  for (; t < t_end; ++t) {
    in[3] = Load(x + (static_cast<std::int64_t>(t) * channels) + c);
    const float v = conv_silu(in[0], in[1], in[2], in[3]);
    float y = v;
    if (is_qk) {  // a whole head: uniform
      const float s = RowScale128(v, eps, shared4[0]);
      y = Scale(s * v, scale, bias);
    }
    out[(static_cast<std::int64_t>(t) * channels) + c] = y;
    in[0] = in[1];
    in[1] = in[2];
    in[2] = in[3];
  }
  ggml_cuda_pdl_lc();
}

// llmp.gdn.owners_conv: an owner cohort's convolutions, a head of an owner
// a block (blockIdx.y the owner), a channel a thread over the owner's n
// rows (columns o · n ..) with the window in registers: GdnConvKernel's
// arithmetic for each row, then the owner's next history (GdnHistoryKernel's
// last three of the history then the rows) over its history in place (each
// thread reads its channel's taps before it writes them).
template <typename T, bool kWrite = true>
__global__ void __launch_bounds__(128)
    GdnOwnersConvKernel(const T* __restrict__ x, const float* __restrict__ weight,
                        GdnOwnerStates histories, float* __restrict__ out, int channels,
                        int qk_channels, int n, float eps, float scale, float bias) {
  __shared__ __align__(16) float shared[128];
  __shared__ __align__(16) float sh_hist[128 * 3];
  const int tid = static_cast<int>(threadIdx.x);
  const int c0 = static_cast<int>(blockIdx.x) * 128;
  const int c = c0 + tid;
  const int o = static_cast<int>(blockIdx.y);
  float* history = PickOwner(histories, o);
  const std::int64_t first = static_cast<std::int64_t>(o) * n;

  ggml_cuda_pdl_sync();

  // Coalesced 128-thread load of the 128 channels' 3-tap history (384 floats).
  float* hist_base = history + (static_cast<std::int64_t>(c0) * 3);
  sh_hist[tid] = hist_base[tid];
  sh_hist[128 + tid] = hist_base[128 + tid];
  sh_hist[256 + tid] = hist_base[256 + tid];
  __syncthreads();

  float4 w4;
  if ((reinterpret_cast<std::uintptr_t>(weight) & 15U) == 0U) {
    w4 = __ldg(reinterpret_cast<const float4*>(weight + (c * 4)));
  } else {
    const float* w = weight + (c * 4);
    w4 = make_float4(__ldg(w), __ldg(w + 1), __ldg(w + 2), __ldg(w + 3));
  }
  float in[4];
  in[0] = sh_hist[(tid * 3) + 0];
  in[1] = sh_hist[(tid * 3) + 1];
  in[2] = sh_hist[(tid * 3) + 2];

  for (int t = 0; t < n; ++t) {
    in[3] = Load(x + ((first + t) * channels) + c);
    float sum = fmaf(in[0], w4.x, 0.0f);
    sum = fmaf(in[1], w4.y, sum);
    sum = fmaf(in[2], w4.z, sum);
    sum = fmaf(in[3], w4.w, sum);
    sum = sum + bias;
    const float v = sum / (1.0f + expf(-sum));  // ggml_cuda_op_silu_single
    float y = v;
    if (c0 < qk_channels) {  // a whole head: uniform
      const float s = RowScale128(v, eps, shared);
      y = Scale(s * v, scale, bias);
    }
    out[((first + t) * channels) + c] = y;
    in[0] = in[1];
    in[1] = in[2];
    in[2] = in[3];
  }
  ggml_cuda_pdl_lc();

  if constexpr (kWrite) {
    __syncthreads();
    sh_hist[(tid * 3) + 0] = in[0];
    sh_hist[(tid * 3) + 1] = in[1];
    sh_hist[(tid * 3) + 2] = in[2];
    __syncthreads();
    hist_base[tid] = sh_hist[tid];
    hist_base[128 + tid] = sh_hist[128 + tid];
    hist_base[256 + tid] = sh_hist[256 + tid];
  }
}

// One 128-value head a warp: rms_norm_f32's scale in its float4 order
// (rms_norm_order.cuh: a block of 32, lane t summing values 4t to 4t + 3,
// then one warp sum; `vec` false: its 256-thread scalar order, each
// warp-sized quarter summed as one of its warps would, then the eight warps'
// sums), times the weight, times the selected sigmoid(z) or SiLU(z).
template <typename T, typename Z>
__global__ void __launch_bounds__(256)
    GdnNormGateKernel(const float* __restrict__ o, const float* __restrict__ weight,
                      const Z* __restrict__ z, T* __restrict__ out, int rows, float eps, bool silu,
                      bool vec) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();  // the output product after it fetches its weights meanwhile
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int row = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) / 32);
  if (row >= rows) {
    return;
  }
  const float* x = o + (static_cast<std::int64_t>(row) * 128);
  const Z* g = z + (static_cast<std::int64_t>(row) * 128);
  float v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    v[k] = x[(32 * k) + lane];
  }
  float tmp = 0.0f;
  if (vec) {
    tmp = WarpSum(RmsNormAdd4(0.0f, reinterpret_cast<const float4*>(x)[lane]));
  } else {
    float quarter[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      quarter[k] = WarpSum(fmaf(v[k], v[k], 0.0f));
    }
    const float mine = lane == 0   ? quarter[0]
                       : lane == 1 ? quarter[1]
                       : lane == 2 ? quarter[2]
                       : lane == 3 ? quarter[3]
                                   : 0.0f;
    tmp = WarpSum(mine);
  }
  // The float4 order's scale (mul, then add), or the 256-thread scalar one's.
  const float s =
      RmsNormScale(tmp, 128, eps, vec ? RmsNormOrderOf(128, true) : RmsNormOrder{256, 1, false});
  T* dst = out + (static_cast<std::int64_t>(row) * 128);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int d = (32 * k) + lane;
    dst[d] = Store<T>(s * v[k] * weight[d] *
                      (silu ? Load(g + d) * Sigmoid(Load(g + d)) : Sigmoid(Load(g + d))));
  }
}

// The same, quantized to MXFP8 for the output projection (the fast graph's):
// each 32-value block is a quarter of the head, one value a lane, so its
// scale is a warp's max. Row r is head r % heads of token r / heads, so its
// codes are the rows' codes from r · 128.
template <typename Z>
__global__ void __launch_bounds__(256)
    GdnNormGateMxfp8Kernel(const float* __restrict__ o, const float* __restrict__ weight,
                           const Z* __restrict__ z, std::uint8_t* __restrict__ codes,
                           std::uint8_t* __restrict__ scales, int rows, int heads, int tokens,
                           int padded_tokens, float eps, bool silu) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int row = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) / 32);
  if (row < rows) {
    const float* x = o + (static_cast<std::int64_t>(row) * 128);
    const Z* g = z + (static_cast<std::int64_t>(row) * 128);
    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[k] = x[(32 * k) + lane];
      sum = fmaf(v[k], v[k], sum);
    }
    const float s = rsqrtf(fmaf(WarpSum(sum), 1.0f / 128.0f, eps));
    const auto t = static_cast<std::uint64_t>(row / heads);
    const auto h = static_cast<std::uint64_t>(row % heads);
    const auto blocks = static_cast<std::uint64_t>(heads) * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = (32 * k) + lane;
      const float y =
          s * v[k] * weight[d] * (silu ? Load(g + d) * Sigmoid(Load(g + d)) : Sigmoid(Load(g + d)));
      float amax = fabsf(y);
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
      }
      const std::uint32_t e = mxfp8::ScaleCode(amax);
      codes[(static_cast<std::int64_t>(row) * 128) + d] = static_cast<std::uint8_t>(
          __nv_cvt_float_to_fp8(y * mxfp8::InverseScale(e), __NV_SATFINITE, __NV_E4M3));
      if (lane == 0) {
        scales[moe::SfOffset(t, (h * 4) + static_cast<std::uint64_t>(k), blocks)] =
            static_cast<std::uint8_t>(e);
      }
    }
  }
  const std::uint64_t pad_rows = static_cast<std::uint64_t>(padded_tokens - tokens);
  if (pad_rows > 0) {
    const std::uint64_t blocks_per_row = static_cast<std::uint64_t>(heads) * 4;
    const std::uint64_t total_pad = pad_rows * blocks_per_row;
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * 256;
    for (std::uint64_t idx = (static_cast<std::uint64_t>(blockIdx.x) * 256) + threadIdx.x;
         idx < total_pad; idx += stride) {
      const std::uint64_t pr = static_cast<std::uint64_t>(tokens) + (idx / blocks_per_row);
      const std::uint64_t bk = idx % blocks_per_row;
      scales[moe::SfOffset(pr, bk, blocks_per_row)] = 0;
    }
  }
}

__global__ void __launch_bounds__(256)
    KdaDecayGateVec4Kernel(const float4* __restrict__ x, const void* __restrict__ dt_b_ptr,
                           const float* __restrict__ a_in, float4* __restrict__ dst, int d4,
                           int heads, int tokens, int tok_chunk, bool dt_b_d1, bool dt_b_t1,
                           bool a_d1, bool a_t1, float out_scale, float a_scale) {
  ggml_cuda_pdl_sync();
  const int d4_idx =
      (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)) + static_cast<int>(threadIdx.x);
  const int h0 =
      (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y)) + static_cast<int>(threadIdx.y);
  const int h_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
  if (d4_idx < d4) {
    const std::int64_t dh_stride4 = d4;
    const std::int64_t tok_stride4 = dh_stride4 * heads;
    const auto* dt4 = static_cast<const float4*>(dt_b_ptr);
    const auto* dt1 = static_cast<const float*>(dt_b_ptr);
    const auto* a4 = reinterpret_cast<const float4*>(a_in);
    const int tok_step = static_cast<int>(gridDim.z) * tok_chunk;
    for (int h = h0; h < heads; h += h_stride) {
      float4 db_const{};
      if (dt_b_t1) {
        if (dt_b_d1) {
          const float s = __ldg(dt1 + h);
          db_const = make_float4(s, s, s, s);
        } else {
          db_const = __ldg(dt4 + (static_cast<std::int64_t>(h) * dh_stride4) + d4_idx);
        }
      }
      float4 av_const{};
      if (a_t1) {
        if (a_d1) {
          const float a = __ldg(a_in + h) * a_scale;
          av_const = make_float4(a, a, a, a);
        } else {
          const float4 r = __ldg(a4 + (static_cast<std::int64_t>(h) * dh_stride4) + d4_idx);
          av_const = make_float4(r.x * a_scale, r.y * a_scale, r.z * a_scale, r.w * a_scale);
        }
      }
      const auto load_db = [&](int t) __attribute__((always_inline)) -> float4 {
        if (dt_b_t1) return db_const;
        if (dt_b_d1) {
          const float s = dt1[(static_cast<std::int64_t>(t) * heads) + h];
          return make_float4(s, s, s, s);
        }
        return dt4[(static_cast<std::int64_t>(t) * tok_stride4) +
                   (static_cast<std::int64_t>(h) * dh_stride4) + d4_idx];
      };
      const auto load_av = [&](int t) __attribute__((always_inline)) -> float4 {
        if (a_t1) return av_const;
        if (a_d1) {
          const float a = a_in[(static_cast<std::int64_t>(t) * heads) + h] * a_scale;
          return make_float4(a, a, a, a);
        }
        const float4 r = a4[(static_cast<std::int64_t>(t) * tok_stride4) +
                            (static_cast<std::int64_t>(h) * dh_stride4) + d4_idx];
        return make_float4(r.x * a_scale, r.y * a_scale, r.z * a_scale, r.w * a_scale);
      };
      const auto eval4 = [&](float4 xv, float4 db, float4 av)
                             __attribute__((always_inline)) -> float4 {
        return make_float4(
            out_scale * Sigmoid((xv.x + db.x) * av.x), out_scale * Sigmoid((xv.y + db.y) * av.y),
            out_scale * Sigmoid((xv.z + db.z) * av.z), out_scale * Sigmoid((xv.w + db.w) * av.w));
      };

      const std::int64_t hd_off = (static_cast<std::int64_t>(h) * dh_stride4) + d4_idx;
      for (int t0 = static_cast<int>(blockIdx.z) * tok_chunk; t0 < tokens; t0 += tok_step) {
        const int t_end = min(tokens, t0 + tok_chunk);
        int t = t0;
        for (; t + 4 <= t_end; t += 4) {
          const std::int64_t idx0 = (static_cast<std::int64_t>(t) * tok_stride4) + hd_off;
          const std::int64_t idx1 = idx0 + tok_stride4;
          const std::int64_t idx2 = idx1 + tok_stride4;
          const std::int64_t idx3 = idx2 + tok_stride4;
          const float4 xv0 = x[idx0];
          const float4 xv1 = x[idx1];
          const float4 xv2 = x[idx2];
          const float4 xv3 = x[idx3];
          const float4 db0 = load_db(t + 0);
          const float4 db1 = load_db(t + 1);
          const float4 db2 = load_db(t + 2);
          const float4 db3 = load_db(t + 3);
          const float4 av0 = load_av(t + 0);
          const float4 av1 = load_av(t + 1);
          const float4 av2 = load_av(t + 2);
          const float4 av3 = load_av(t + 3);
          dst[idx0] = eval4(xv0, db0, av0);
          dst[idx1] = eval4(xv1, db1, av1);
          dst[idx2] = eval4(xv2, db2, av2);
          dst[idx3] = eval4(xv3, db3, av3);
        }
        for (; t < t_end; ++t) {
          const std::int64_t idx = (static_cast<std::int64_t>(t) * tok_stride4) + hd_off;
          dst[idx] = eval4(x[idx], load_db(t), load_av(t));
        }
      }
    }
  }
  ggml_cuda_pdl_lc();
}

__global__ void __launch_bounds__(256)
    KdaDecayGateScalarKernel(const float* __restrict__ x, const float* __restrict__ dt_b,
                             const float* __restrict__ a_in, float* __restrict__ dst, int d,
                             int heads, int tokens, int tok_chunk, bool dt_b_d1, bool dt_b_t1,
                             bool a_d1, bool a_t1, float out_scale, float a_scale) {
  ggml_cuda_pdl_sync();
  const int d_idx =
      (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)) + static_cast<int>(threadIdx.x);
  const int h0 =
      (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y)) + static_cast<int>(threadIdx.y);
  const int h_stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
  if (d_idx < d) {
    const std::int64_t dh_stride = d;
    const std::int64_t tok_stride = dh_stride * heads;
    const int tok_step = static_cast<int>(gridDim.z) * tok_chunk;
    for (int h = h0; h < heads; h += h_stride) {
      const float db_const =
          dt_b_t1 ? __ldg(dt_b + (dt_b_d1 ? static_cast<std::int64_t>(h)
                                          : (static_cast<std::int64_t>(h) * dh_stride) + d_idx))
                  : 0.0f;
      const float av_const =
          a_t1 ? __ldg(a_in + (a_d1 ? static_cast<std::int64_t>(h)
                                    : (static_cast<std::int64_t>(h) * dh_stride) + d_idx)) *
                     a_scale
               : 0.0f;
      for (int t0 = static_cast<int>(blockIdx.z) * tok_chunk; t0 < tokens; t0 += tok_step) {
        const int t_end = min(tokens, t0 + tok_chunk);
        for (int t = t0; t < t_end; ++t) {
          const std::int64_t xt_base = static_cast<std::int64_t>(t) * tok_stride;
          const std::int64_t x_idx = xt_base + (static_cast<std::int64_t>(h) * dh_stride) + d_idx;
          const std::int64_t dt_idx =
              dt_b_d1 ? ((static_cast<std::int64_t>(t) * heads) + h) : x_idx;
          const std::int64_t a_idx = a_d1 ? ((static_cast<std::int64_t>(t) * heads) + h) : x_idx;
          const float db = dt_b_t1 ? db_const : dt_b[dt_idx];
          const float a = a_t1 ? av_const : (a_in[a_idx] * a_scale);
          dst[x_idx] = out_scale * Sigmoid((x[x_idx] + db) * a);
        }
      }
    }
  }
  ggml_cuda_pdl_lc();
}

// A head of a token a warp (dimension lane + 32 j in the lane's slot j): its
// rms_norm times the weight, then the NEOX rotation of dimensions (lane,
// lane + 32), both in the lane, by pos · theta_scale^lane, pos the token's
// position in the pair's IMROPE section (GGML's rope_multi; positions I32
// [4 · rows], section-major; `sections` packed a byte each, 0 every pair
// at the first section's).
constexpr int kQsaSlots = 16;  // d / 32, at most
__global__ void __launch_bounds__(256)
    QsaPrepKernel(const float* __restrict__ x, const float* __restrict__ weight,
                  const std::int32_t* __restrict__ positions, float* __restrict__ out, int d,
                  int heads, int stride, std::int64_t row, int items, float eps, float theta_scale,
                  std::uint32_t sections) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int g = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) / 32);
  if (g >= items) {
    return;
  }
  const int t = g / heads;
  const int h = g % heads;
  const int slots = d / 32;
  const float* src =
      x + (static_cast<std::int64_t>(t) * row) + (static_cast<std::int64_t>(h) * stride);
  float v[kQsaSlots];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kQsaSlots; ++j) {
    v[j] = j < slots ? src[(32 * j) + lane] : 0.0f;
    sum = fmaf(v[j], v[j], sum);
  }
  const float s = rsqrtf(fmaf(WarpSum(sum), 1.0f / static_cast<float>(d), eps));
#pragma unroll
  for (int j = 0; j < kQsaSlots; ++j) {
    if (j < slots) {
      v[j] = (v[j] * s) * weight[(32 * j) + lane];
    }
  }
  const int rows = items / heads;
  const float theta =
      static_cast<float>(
          positions[(static_cast<std::int64_t>(ImropeSection(lane, sections)) * rows) + t]) *
      powf(theta_scale, static_cast<float>(lane));
  const float c = cosf(theta);
  const float sn = sinf(theta);
  const float x0 = v[0];
  const float x1 = v[1];
  v[0] = (x0 * c) - (x1 * sn);
  v[1] = (x0 * sn) + (x1 * c);
  float* dst = out + (static_cast<std::int64_t>(g) * d);
#pragma unroll
  for (int j = 0; j < kQsaSlots; ++j) {
    if (j < slots) {
      dst[(32 * j) + lane] = v[j];
    }
  }
}

// A 32-value block of a token a thread: the attention's output times the
// sigmoid of its gate, quantized to MXFP8 (rows past t, up to the scale
// atoms' padding, write a zero scale).
__global__ void QsaGateQuantizeKernel(const float* __restrict__ attn,
                                      const float* __restrict__ q_full,
                                      std::uint8_t* __restrict__ codes,
                                      std::uint8_t* __restrict__ scales, int d, int k, int rows,
                                      std::int64_t items) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= items) {
    return;
  }
  const int blocks = k / 32;
  const auto r = static_cast<int>(i / blocks);
  const auto b = static_cast<int>(i % blocks);
  const std::uint64_t at =
      moe::SfOffset(static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b),
                    static_cast<std::uint64_t>(blocks));
  if (r >= rows) {
    scales[at] = 0;
    return;
  }
  const int h = (b * 32) / d;
  const int o = (b * 32) % d;
  const auto* a =
      reinterpret_cast<const float4*>(attn + (static_cast<std::int64_t>(r) * k) + (b * 32));
  const auto* g = reinterpret_cast<const float4*>(q_full + (static_cast<std::int64_t>(r) * 2 * k) +
                                                  (static_cast<std::int64_t>(h) * 2 * d) + d + o);
  float y[32];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float4 av = a[j];
    const float4 gv = g[j];
    y[(4 * j) + 0] = av.x * Sigmoid(gv.x);
    y[(4 * j) + 1] = av.y * Sigmoid(gv.y);
    y[(4 * j) + 2] = av.z * Sigmoid(gv.z);
    y[(4 * j) + 3] = av.w * Sigmoid(gv.w);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      amax = fmaxf(amax, fabsf(y[(4 * j) + m]));
    }
  }
  const std::uint32_t e = mxfp8::ScaleCode(amax);
  const float inverse = mxfp8::InverseScale(e);
  std::uint32_t packed[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    packed[j] =
        mxfp8::Pack4(y[(4 * j) + 0], y[(4 * j) + 1], y[(4 * j) + 2], y[(4 * j) + 3], inverse);
  }
  auto* dst = reinterpret_cast<uint4*>(codes + (static_cast<std::int64_t>(r) * k) + (b * 32));
  dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
  scales[at] = static_cast<std::uint8_t>(e);
}

// The last `taps` rows of x transposed into the conv state (tap j of channel
// c at c · taps + j), a channel a thread; with `history` (the old state, for
// fewer rows than taps) the last `taps` of the old taps followed by the rows.
template <typename T>
__global__ void GdnHistoryKernel(const T* __restrict__ x, const float* __restrict__ history,
                                 float* __restrict__ out, int channels, int t, int taps) {
  const int c = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c >= channels) {
    return;
  }
  for (int j = 0; j < taps; ++j) {
    const int i = t + j;  // in the old taps then the rows
    out[(static_cast<std::int64_t>(c) * taps) + j] =
        i < taps ? history[(static_cast<std::int64_t>(c) * taps) + i]
                 : Load(x + (static_cast<std::int64_t>(i - taps) * channels) + c);
  }
}

// The same copy for geometry beyond the original signed-int launch/index
// domain. Grid-stride channels cap physical launch dimensions, not model size.
template <typename T>
__global__ void GdnHistoryWideKernel(const T* __restrict__ x, const float* __restrict__ history,
                                     float* __restrict__ out, std::uint64_t channels,
                                     std::uint64_t rows, std::uint64_t taps) {
  const auto first = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const auto step = std::uint64_t{gridDim.x} * blockDim.x;
  for (auto c = first; c < channels; c += step) {
    for (std::uint64_t j = 0; j < taps; ++j) {
      const auto i = rows + j;  // Both packed objects fit signed byte offsets.
      out[c * taps + j] = i < taps ? history[c * taps + i] : Load(x + (i - taps) * channels + c);
    }
  }
}

// op_softplus (log1pf since llama.cpp v0.9.0, 74bca3950), including their FTZ
// behavior. No recurrence or state write.
__global__ void GdnGatesKernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                               const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                               float* __restrict__ dst, std::uint64_t heads, std::uint64_t n) {
  const auto step = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += step) {
    // The first row needs no division, including every single-row invocation.
    const auto h = i < heads ? i : i % heads;
    const float x = __fadd_rn(alpha[i], dt_bias[h]);
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    dst[i] = __fmul_rn(sp, ssm_a[h]);
    dst[n + i] = Sigmoid(beta[i]);
  }
}

__global__ void Bf16Kernel(const float* __restrict__ x, nv_bfloat16* __restrict__ dst,
                           std::int64_t n) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < n) {
    dst[i] = __float2bfloat16(x[i]);
  }
}

__global__ void Bf16KernelVec4(const float4* __restrict__ x, uint2* __restrict__ dst,
                               std::int64_t n4) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < n4) {
    dst[i] = ToBf16x4(x[i]);
  }
}

__global__ void SigmoidMulVec4Kernel(const float4* x, const float4* g, float4* dst,
                                     std::int64_t n4) {
  ggml_cuda_pdl_sync();
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < n4) {
    const float4 xv = x[i];
    const float4 gv = g[i];
    dst[i] = make_float4(xv.x * Sigmoid(gv.x), xv.y * Sigmoid(gv.y), xv.z * Sigmoid(gv.z),
                         xv.w * Sigmoid(gv.w));
  }
  ggml_cuda_pdl_lc();
}

__global__ void SigmoidMulScalarKernel(const float* __restrict__ x, const float* __restrict__ g,
                                       float* __restrict__ dst, std::int64_t n) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < n) {
    dst[i] = x[i] * Sigmoid(g[i]);
  }
}

__global__ void SigmoidMulBf16Vec4Kernel(const float4* __restrict__ x, const float4* __restrict__ g,
                                         uint2* __restrict__ dst, std::int64_t n4) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < n4) {
    const float4 xv = x[i];
    const float4 gv = g[i];
    dst[i] = ToBf16x4(make_float4(xv.x * Sigmoid(gv.x), xv.y * Sigmoid(gv.y), xv.z * Sigmoid(gv.z),
                                  xv.w * Sigmoid(gv.w)));
  }
}

__global__ void SigmoidMulBf16ScalarKernel(const float* __restrict__ x, const float* __restrict__ g,
                                           nv_bfloat16* __restrict__ dst, std::int64_t n) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < n) {
    dst[i] = __float2bfloat16(x[i] * Sigmoid(g[i]));
  }
}

__global__ void SigmoidMulStrided2dVec4Kernel(const float4* x, const char* g_base, float4* dst,
                                              std::int64_t row_w4, std::int64_t rows,
                                              std::size_t g_pitch) {
  ggml_cuda_pdl_sync();
  for (std::int64_t r = (static_cast<std::int64_t>(blockIdx.y) * blockDim.y) + threadIdx.y;
       r < rows; r += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
    const auto* gr =
        reinterpret_cast<const float4*>(g_base + (static_cast<std::size_t>(r) * g_pitch));
    const std::int64_t row_off = r * row_w4;
    for (std::int64_t c = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         c < row_w4; c += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
      const float4 xv = x[row_off + c];
      const float4 gv = gr[c];
      dst[row_off + c] = make_float4(xv.x * Sigmoid(gv.x), xv.y * Sigmoid(gv.y),
                                     xv.z * Sigmoid(gv.z), xv.w * Sigmoid(gv.w));
    }
  }
  ggml_cuda_pdl_lc();
}

__global__ void SigmoidMulStrided2dScalarKernel(const float* __restrict__ x,
                                                const char* __restrict__ g_base,
                                                float* __restrict__ dst, std::int64_t row_elems,
                                                std::int64_t rows, std::size_t g_pitch) {
  for (std::int64_t r = (static_cast<std::int64_t>(blockIdx.y) * blockDim.y) + threadIdx.y;
       r < rows; r += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
    const auto* gr =
        reinterpret_cast<const float*>(g_base + (static_cast<std::size_t>(r) * g_pitch));
    const std::int64_t row_off = r * row_elems;
    for (std::int64_t c = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         c < row_elems; c += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
      dst[row_off + c] = x[row_off + c] * Sigmoid(gr[c]);
    }
  }
}

__global__ void SigmoidMulBf16Strided2dVec4Kernel(const float4* __restrict__ x,
                                                  const char* __restrict__ g_base,
                                                  uint2* __restrict__ dst, std::int64_t row_w4,
                                                  std::int64_t rows, std::size_t g_pitch) {
  for (std::int64_t r = (static_cast<std::int64_t>(blockIdx.y) * blockDim.y) + threadIdx.y;
       r < rows; r += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
    const auto* gr =
        reinterpret_cast<const float4*>(g_base + (static_cast<std::size_t>(r) * g_pitch));
    const std::int64_t row_off = r * row_w4;
    for (std::int64_t c = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         c < row_w4; c += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
      const float4 xv = x[row_off + c];
      const float4 gv = gr[c];
      dst[row_off + c] = ToBf16x4(make_float4(xv.x * Sigmoid(gv.x), xv.y * Sigmoid(gv.y),
                                              xv.z * Sigmoid(gv.z), xv.w * Sigmoid(gv.w)));
    }
  }
}

__global__ void SigmoidMulBf16Strided2dScalarKernel(const float* __restrict__ x,
                                                    const char* __restrict__ g_base,
                                                    nv_bfloat16* __restrict__ dst,
                                                    std::int64_t row_elems, std::int64_t rows,
                                                    std::size_t g_pitch) {
  for (std::int64_t r = (static_cast<std::int64_t>(blockIdx.y) * blockDim.y) + threadIdx.y;
       r < rows; r += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
    const auto* gr =
        reinterpret_cast<const float*>(g_base + (static_cast<std::size_t>(r) * g_pitch));
    const std::int64_t row_off = r * row_elems;
    for (std::int64_t c = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         c < row_elems; c += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
      dst[row_off + c] = __float2bfloat16(x[row_off + c] * Sigmoid(gr[c]));
    }
  }
}

__global__ void SigmoidMulStrided3dVec4Kernel(const float4* __restrict__ x,
                                              const float4* __restrict__ g,
                                              float4* __restrict__ dst, std::int64_t head_dim4,
                                              std::int64_t heads, std::int64_t rows,
                                              std::int64_t head_stride4, std::int64_t row_stride4) {
  const std::int64_t row_w4 = heads * head_dim4;
  for (std::int64_t r = static_cast<std::int64_t>(blockIdx.z); r < rows;
       r += static_cast<std::int64_t>(gridDim.z)) {
    const std::int64_t g_row = r * row_stride4;
    const std::int64_t x_row = r * row_w4;
    for (std::int64_t h = (static_cast<std::int64_t>(blockIdx.y) * blockDim.y) + threadIdx.y;
         h < heads; h += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
      const std::int64_t g_head = g_row + (h * head_stride4);
      const std::int64_t x_head = x_row + (h * head_dim4);
      for (std::int64_t d = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
           d < head_dim4; d += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float4 xv = x[x_head + d];
        const float4 gv = g[g_head + d];
        dst[x_head + d] = make_float4(xv.x * Sigmoid(gv.x), xv.y * Sigmoid(gv.y),
                                      xv.z * Sigmoid(gv.z), xv.w * Sigmoid(gv.w));
      }
    }
  }
}

__global__ void SigmoidMulStrided3dScalarKernel(const float* __restrict__ x,
                                                const char* __restrict__ g_base,
                                                float* __restrict__ dst, std::int64_t head_dim,
                                                std::int64_t heads, std::int64_t rows,
                                                std::size_t head_stride, std::size_t row_stride) {
  const std::int64_t row_elems = heads * head_dim;
  for (std::int64_t r = static_cast<std::int64_t>(blockIdx.z); r < rows;
       r += static_cast<std::int64_t>(gridDim.z)) {
    const char* g_row = g_base + (static_cast<std::size_t>(r) * row_stride);
    const std::int64_t x_row = r * row_elems;
    for (std::int64_t h = (static_cast<std::int64_t>(blockIdx.y) * blockDim.y) + threadIdx.y;
         h < heads; h += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
      const auto* gh =
          reinterpret_cast<const float*>(g_row + (static_cast<std::size_t>(h) * head_stride));
      const std::int64_t x_head = x_row + (h * head_dim);
      for (std::int64_t d = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
           d < head_dim; d += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        dst[x_head + d] = x[x_head + d] * Sigmoid(gh[d]);
      }
    }
  }
}

__global__ void SigmoidMulBf16Strided3dVec4Kernel(const float4* __restrict__ x,
                                                  const float4* __restrict__ g,
                                                  uint2* __restrict__ dst, std::int64_t head_dim4,
                                                  std::int64_t heads, std::int64_t rows,
                                                  std::int64_t head_stride4,
                                                  std::int64_t row_stride4) {
  const std::int64_t row_w4 = heads * head_dim4;
  for (std::int64_t r = static_cast<std::int64_t>(blockIdx.z); r < rows;
       r += static_cast<std::int64_t>(gridDim.z)) {
    const std::int64_t g_row = r * row_stride4;
    const std::int64_t x_row = r * row_w4;
    for (std::int64_t h = (static_cast<std::int64_t>(blockIdx.y) * blockDim.y) + threadIdx.y;
         h < heads; h += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
      const std::int64_t g_head = g_row + (h * head_stride4);
      const std::int64_t x_head = x_row + (h * head_dim4);
      for (std::int64_t d = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
           d < head_dim4; d += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float4 xv = x[x_head + d];
        const float4 gv = g[g_head + d];
        dst[x_head + d] = ToBf16x4(make_float4(xv.x * Sigmoid(gv.x), xv.y * Sigmoid(gv.y),
                                               xv.z * Sigmoid(gv.z), xv.w * Sigmoid(gv.w)));
      }
    }
  }
}

__global__ void SigmoidMulBf16Strided3dScalarKernel(const float* __restrict__ x,
                                                    const char* __restrict__ g_base,
                                                    nv_bfloat16* __restrict__ dst,
                                                    std::int64_t head_dim, std::int64_t heads,
                                                    std::int64_t rows, std::size_t head_stride,
                                                    std::size_t row_stride) {
  const std::int64_t row_elems = heads * head_dim;
  for (std::int64_t r = static_cast<std::int64_t>(blockIdx.z); r < rows;
       r += static_cast<std::int64_t>(gridDim.z)) {
    const char* g_row = g_base + (static_cast<std::size_t>(r) * row_stride);
    const std::int64_t x_row = r * row_elems;
    for (std::int64_t h = (static_cast<std::int64_t>(blockIdx.y) * blockDim.y) + threadIdx.y;
         h < heads; h += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
      const auto* gh =
          reinterpret_cast<const float*>(g_row + (static_cast<std::size_t>(h) * head_stride));
      const std::int64_t x_head = x_row + (h * head_dim);
      for (std::int64_t d = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
           d < head_dim; d += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        dst[x_head + d] = __float2bfloat16(x[x_head + d] * Sigmoid(gh[d]));
      }
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> RunGatedDeltaNetColumns(LaunchContext& launch,
                                                           ggml_tensor* node) {
  if (auto checked = CheckGatedDeltaNetColumns(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* beta = node->src[4];
    constexpr int kS = 128;
    const int heads = static_cast<int>(v->ne[1]);
    const int tokens = static_cast<int>(v->ne[2]);
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    auto* dst = static_cast<float*>(node->data);
    const dim3 block(32, 4);
    const dim3 grid(static_cast<unsigned>(heads), kS / (4 * kGdnColumns));
    GdnColumnsKernel<kGdnColumns, 128><<<grid, block, 0, context.stream()>>>(
        static_cast<const float*>(q->data), static_cast<const float*>(node->src[1]->data),
        static_cast<const float*>(v->data), static_cast<const float*>(node->src[3]->data),
        static_cast<const float*>(beta->data), static_cast<const float*>(node->src[5]->data), dst,
        dst + (static_cast<std::int64_t>(kS) * heads * tokens), heads, static_cast<int>(q->ne[1]),
        tokens, kS, f(q->nb[1]), f(q->nb[2]), f(v->nb[1]), f(v->nb[2]), f(beta->nb[1]),
        f(beta->nb[2]), 1.0f / sqrtf(static_cast<float>(kS)));
  });
}

std::expected<void, KernelFailure> RunGdnGates(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnGates(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto heads = static_cast<std::uint64_t>(node->ne[0]);
    const auto n = heads * static_cast<std::uint64_t>(node->ne[1]);
    // CUDA compute capability >= 3.0 supports 2^31-1 blocks in grid.x.
    // The grid-stride loop also covers shapes above that one-launch grid.
    const auto blocks =
        static_cast<unsigned>(std::min((n + kThreads - 1) / kThreads, std::uint64_t{2147483647}));
    GdnGatesKernel<<<blocks, kThreads, 0, context.stream()>>>(
        static_cast<const float*>(node->src[0]->data),
        static_cast<const float*>(node->src[1]->data),
        static_cast<const float*>(node->src[2]->data),
        static_cast<const float*>(node->src[3]->data), static_cast<float*>(node->data), heads, n);
  });
}

std::expected<void, KernelFailure> RunGdnStep(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnStep(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* beta = node->src[4];
    constexpr int kS = 128;
    const int heads = static_cast<int>(v->ne[1]);
    const int tokens = static_cast<int>(v->ne[2]);
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    // A verify's step (LlmpOpInt 0 == 1) reads the state and writes none.
    // A commit's step (LlmpOpInt 1 == 1) writes only the state and skips q/attn.
    const bool write = LlmpOpInt(node, 0) != 1;
    const bool state_only = write && LlmpOpInt(node, 1) == 1;
    const bool grouped = LlmpOpInt(node, 2) == 1;
    const dim3 block(32, 4);
    const dim3 grid(static_cast<unsigned>(heads), kS / (4 * kGdnColumns));
    const auto launch_with = [&](auto* state) {
      using TState = std::remove_pointer_t<decltype(state)>;
      if (state_only) {
        GdnColumnsKernel<kGdnColumns, 128, TState, false><<<grid, block, 0, context.stream()>>>(
            static_cast<const float*>(q->data), static_cast<const float*>(node->src[1]->data),
            static_cast<const float*>(v->data), static_cast<const float*>(node->src[3]->data),
            static_cast<const float*>(beta->data), state, static_cast<float*>(node->data), state,
            heads, static_cast<int>(q->ne[1]), tokens, kS, f(q->nb[1]), f(q->nb[2]), f(v->nb[1]),
            f(v->nb[2]), f(beta->nb[1]), f(beta->nb[2]), 1.0f / sqrtf(static_cast<float>(kS)),
            grouped);
      } else {
        GdnColumnsKernel<kGdnColumns, 128, TState, true><<<grid, block, 0, context.stream()>>>(
            static_cast<const float*>(q->data), static_cast<const float*>(node->src[1]->data),
            static_cast<const float*>(v->data), static_cast<const float*>(node->src[3]->data),
            static_cast<const float*>(beta->data), state, static_cast<float*>(node->data),
            write ? state : nullptr, heads, static_cast<int>(q->ne[1]), tokens, kS, f(q->nb[1]),
            f(q->nb[2]), f(v->nb[1]), f(v->nb[2]), f(beta->nb[1]), f(beta->nb[2]),
            1.0f / sqrtf(static_cast<float>(kS)), grouped);
      }
    };
    if (node->src[5]->type == GGML_TYPE_F16) {
      launch_with(static_cast<__half*>(node->src[5]->data));
    } else if (node->src[5]->type == GGML_TYPE_I16) {
      launch_with(static_cast<GdnBlockQ16_0*>(node->src[5]->data));
    } else {
      launch_with(static_cast<float*>(node->src[5]->data));
    }
  });
}

std::expected<void, KernelFailure> RunSsmScan(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSsmScan(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* g = node->src[3];
    const ggml_tensor* beta = node->src[4];
    const int sk = static_cast<int>(q->ne[0]);
    const int sv = static_cast<int>(v->ne[0]);
    const int heads = static_cast<int>(v->ne[1]);
    const int tokens = static_cast<int>(v->ne[2]);
    const int g_channels = static_cast<int>(g->ne[0]);
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    const bool mul_a = LlmpOpInt(node, 0) != 0;
    const std::int64_t sg2 = mul_a ? 0 : f(g->nb[2]);
    auto* dst = static_cast<float*>(node->data);
    float* state_out = dst + (static_cast<std::int64_t>(sv) * heads * tokens);
    const ggml_tensor* state = node->src[5];
    if (state->type == GGML_TYPE_I16) {
      LaunchScanKernel<true, GdnBlockQ16_0>(
          context.stream(), static_cast<const float*>(q->data),
          static_cast<const float*>(node->src[1]->data), static_cast<const float*>(v->data),
          static_cast<const float*>(g->data), static_cast<const float*>(beta->data),
          static_cast<const GdnBlockQ16_0*>(state->data), dst, state_out, heads,
          static_cast<int>(q->ne[1]), tokens, sk, sv, g_channels, f(q->nb[1]), f(q->nb[2]),
          f(v->nb[1]), f(v->nb[2]), f(g->nb[1]), sg2, f(beta->nb[1]), f(beta->nb[2]), 1.0f, mul_a);
      return;
    }
    if (state->type == GGML_TYPE_F16) {
      LaunchScanKernel<true, __half>(
          context.stream(), static_cast<const float*>(q->data),
          static_cast<const float*>(node->src[1]->data), static_cast<const float*>(v->data),
          static_cast<const float*>(g->data), static_cast<const float*>(beta->data),
          static_cast<const __half*>(state->data), dst, state_out, heads,
          static_cast<int>(q->ne[1]), tokens, sk, sv, g_channels, f(q->nb[1]), f(q->nb[2]),
          f(v->nb[1]), f(v->nb[2]), f(g->nb[1]), sg2, f(beta->nb[1]), f(beta->nb[2]), 1.0f, mul_a);
      return;
    }
    if (!mul_a &&
        TryLaunchSsmScanChunked(
            context.stream(), static_cast<const float*>(q->data),
            static_cast<const float*>(node->src[1]->data), static_cast<const float*>(v->data),
            static_cast<const float*>(g->data), static_cast<const float*>(beta->data),
            static_cast<const float*>(state->data), dst, state_out, heads,
            static_cast<int>(q->ne[1]), tokens, sk, sv, g_channels, f(q->nb[1]), f(q->nb[2]),
            f(v->nb[1]), f(v->nb[2]), f(g->nb[1]), f(g->nb[2]), f(beta->nb[1]), f(beta->nb[2]))) {
      return;
    }
    LaunchScanKernel<true, float>(
        context.stream(), static_cast<const float*>(q->data),
        static_cast<const float*>(node->src[1]->data), static_cast<const float*>(v->data),
        static_cast<const float*>(g->data), static_cast<const float*>(beta->data),
        static_cast<const float*>(state->data), dst, state_out, heads, static_cast<int>(q->ne[1]),
        tokens, sk, sv, g_channels, f(q->nb[1]), f(q->nb[2]), f(v->nb[1]), f(v->nb[2]), f(g->nb[1]),
        sg2, f(beta->nb[1]), f(beta->nb[2]), 1.0f, mul_a);
  });
}

std::expected<void, KernelFailure> RunSsmDt(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSsmDt(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* dt_raw = node->src[0];
    const ggml_tensor* dt_bias = node->src[1];
    const int heads = static_cast<int>(dt_raw->ne[0]);
    const int rows = static_cast<int>(dt_raw->ne[1]);
    const std::int64_t raw_stride = static_cast<std::int64_t>(dt_raw->nb[1] / sizeof(float));
    const int has_clamp = LlmpOpInt(node, 0);
    const float dt_min = LlmpOpFloat(node, 1);
    const float dt_max = LlmpOpFloat(node, 2);
    const std::int64_t total = static_cast<std::int64_t>(heads) * rows;
    const ggml_cuda_kernel_launch_params params(dim3(Blocks(total, 256)), dim3(256), 0,
                                                context.stream());
    ggml_cuda_kernel_launch(SsmDtKernel, params, static_cast<const float*>(dt_raw->data),
                            static_cast<const float*>(dt_bias->data),
                            static_cast<float*>(node->data), heads, rows, raw_stride, has_clamp,
                            dt_min, dt_max);
  });
}

std::expected<void, KernelFailure> RunGatedDeltaNetRect(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGatedDeltaNetRect(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* g = node->src[3];
    const ggml_tensor* beta = node->src[4];
    const int sk = static_cast<int>(q->ne[0]);
    const int sv = static_cast<int>(v->ne[0]);
    const int heads = static_cast<int>(v->ne[1]);
    const int tokens = static_cast<int>(v->ne[2]);
    const int g_channels = static_cast<int>(g->ne[0]);
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    auto* dst = static_cast<float*>(node->data);
    float* state_out = dst + (static_cast<std::int64_t>(sv) * heads * tokens);
    LaunchScanKernel<false>(context.stream(), static_cast<const float*>(q->data),
                            static_cast<const float*>(node->src[1]->data),
                            static_cast<const float*>(v->data), static_cast<const float*>(g->data),
                            static_cast<const float*>(beta->data),
                            static_cast<const float*>(node->src[5]->data), dst, state_out, heads,
                            static_cast<int>(q->ne[1]), tokens, sk, sv, g_channels, f(q->nb[1]),
                            f(q->nb[2]), f(v->nb[1]), f(v->nb[2]), f(g->nb[1]), f(g->nb[2]),
                            f(beta->nb[1]), f(beta->nb[2]), 1.0f / sqrtf(static_cast<float>(sk)));
  });
}

std::expected<void, KernelFailure> RunGatedDeltaNetLanes(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGatedDeltaNetLanes(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* beta = node->src[4];
    constexpr int kS = 128;
    const int heads = static_cast<int>(v->ne[1]);
    const int tokens = static_cast<int>(v->ne[2]);
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    auto* dst = static_cast<float*>(node->data);
    const dim3 block(32, kGdnBlockColumns / 4);
    const dim3 grid(static_cast<unsigned>(heads), kS / kGdnBlockColumns);
    GdnLanesKernel<<<grid, block, 0, context.stream()>>>(
        static_cast<const float*>(q->data), static_cast<const float*>(node->src[1]->data),
        static_cast<const float*>(v->data), static_cast<const float*>(node->src[3]->data),
        static_cast<const float*>(beta->data), static_cast<const float*>(node->src[5]->data), dst,
        dst + (static_cast<std::int64_t>(kS) * heads * tokens), heads, static_cast<int>(q->ne[1]),
        tokens, f(q->nb[1]), f(q->nb[2]), f(v->nb[1]), f(v->nb[2]), f(beta->nb[1]), f(beta->nb[2]),
        1.0f / sqrtf(static_cast<float>(kS)));
  });
}

std::expected<void, KernelFailure> RunGdnConv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnConv(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const int tokens = static_cast<int>(x->ne[1]);
    constexpr int kStripT = 32;
    const dim3 grid(static_cast<unsigned>(x->ne[0] / 128),
                    static_cast<unsigned>((tokens + kStripT - 1) / kStripT));
    const ggml_cuda_kernel_launch_params params(grid, dim3(128), 0, context.stream());
    const auto launch_with = [&](const auto* rows) {
      using TRow = std::remove_cv_t<std::remove_pointer_t<decltype(rows)>>;
      ggml_cuda_kernel_launch(
          GdnConvKernel<TRow>, params, rows, static_cast<const float*>(node->src[1]->data),
          static_cast<const float*>(node->src[2]->data), static_cast<float*>(node->data),
          static_cast<int>(x->ne[0]), LlmpOpInt(node, 0), tokens, LlmpOpFloat(node, 2),
          LlmpOpFloat(node, 3), 0.0f);
    };
    if (x->type == GGML_TYPE_F16) {
      launch_with(static_cast<const __half*>(x->data));
    } else if (x->type == GGML_TYPE_BF16) {
      launch_with(static_cast<const nv_bfloat16*>(x->data));
    } else {
      launch_with(static_cast<const float*>(x->data));
    }
  });
}

std::expected<void, KernelFailure> RunGdnOwnersConv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnOwnersConv(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const int owners = LlmpOpInt(node, 4);
    const bool write = LlmpOpInt(node, 5) != 0;
    GdnOwnerStates histories{};
    for (int o = 0; o < owners; ++o) histories.p[o] = static_cast<float*>(node->src[2 + o]->data);
    const ggml_cuda_kernel_launch_params params(
        dim3(static_cast<unsigned>(x->ne[0] / 128), static_cast<unsigned>(owners)), dim3(128), 0,
        context.stream());
    const auto launch_with = [&](const auto* rows) {
      using TRow = std::remove_cv_t<std::remove_pointer_t<decltype(rows)>>;
      if (write) {
        ggml_cuda_kernel_launch(GdnOwnersConvKernel<TRow, true>, params, rows,
                                static_cast<const float*>(node->src[1]->data), histories,
                                static_cast<float*>(node->data), static_cast<int>(x->ne[0]),
                                LlmpOpInt(node, 0), static_cast<int>(x->ne[1] / owners),
                                LlmpOpFloat(node, 2), LlmpOpFloat(node, 3), 0.0f);
      } else {
        ggml_cuda_kernel_launch(GdnOwnersConvKernel<TRow, false>, params, rows,
                                static_cast<const float*>(node->src[1]->data), histories,
                                static_cast<float*>(node->data), static_cast<int>(x->ne[0]),
                                LlmpOpInt(node, 0), static_cast<int>(x->ne[1] / owners),
                                LlmpOpFloat(node, 2), LlmpOpFloat(node, 3), 0.0f);
      }
    };
    if (x->type == GGML_TYPE_F16) {
      launch_with(static_cast<const __half*>(x->data));
    } else if (x->type == GGML_TYPE_BF16) {
      launch_with(static_cast<const nv_bfloat16*>(x->data));
    } else {
      launch_with(static_cast<const float*>(x->data));
    }
  });
}

std::expected<void, KernelFailure> RunGdnOwnersStep(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnOwnersStep(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* conv = node->src[0];
    const ggml_tensor* beta = node->src[2];
    constexpr int kS = 128;
    const int owners = LlmpOpInt(node, 0);
    const bool write = LlmpOpInt(node, 3) != 0;
    const int heads = static_cast<int>(node->src[1]->ne[1]);
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    const ggml_cuda_kernel_launch_params params(
        dim3(static_cast<unsigned>(heads), kS / (4 * kGdnColumns), static_cast<unsigned>(owners)),
        dim3(32, 4), 0, context.stream());
    // Every owner's state F32, or every owner's F16 (CheckGdnOwnersStep).
    const auto launch_with = [&](auto* tag) {
      using TState = std::remove_pointer_t<decltype(tag)>;
      GdnOwnerPointers<TState> states{};
      for (int o = 0; o < owners; ++o) states.p[o] = static_cast<TState*>(node->src[3 + o]->data);
      if (write) {
        ggml_cuda_kernel_launch(
            GdnOwnersStepKernel<kGdnColumns, TState, true>, params,
            static_cast<const float*>(conv->data), static_cast<const float*>(node->src[1]->data),
            static_cast<const float*>(beta->data), states, static_cast<float*>(node->data), heads,
            LlmpOpInt(node, 1), LlmpOpInt(node, 2) == 1, static_cast<int>(conv->ne[1] / owners),
            static_cast<int>(conv->ne[0]), f(beta->nb[1]), f(beta->nb[2]),
            1.0f / sqrtf(static_cast<float>(kS)));
      } else {
        ggml_cuda_kernel_launch(
            GdnOwnersStepKernel<kGdnColumns, TState, false>, params,
            static_cast<const float*>(conv->data), static_cast<const float*>(node->src[1]->data),
            static_cast<const float*>(beta->data), states, static_cast<float*>(node->data), heads,
            LlmpOpInt(node, 1), LlmpOpInt(node, 2) == 1, static_cast<int>(conv->ne[1] / owners),
            static_cast<int>(conv->ne[0]), f(beta->nb[1]), f(beta->nb[2]),
            1.0f / sqrtf(static_cast<float>(kS)));
      }
    };
    if (node->src[3]->type == GGML_TYPE_F16) {
      launch_with(static_cast<__half*>(nullptr));
    } else if (node->src[3]->type == GGML_TYPE_I16) {
      launch_with(static_cast<GdnBlockQ16_0*>(nullptr));
    } else {
      launch_with(static_cast<float*>(nullptr));
    }
  });
}

std::expected<void, KernelFailure> RunGdnOwnersCommitHist(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckGdnOwnersCommitHist(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int owners = LlmpOpInt(node, 0);
    const int max_rows = LlmpOpInt(node, 1);
    const int first_owner = LlmpOpInt(node, 2);
    const int taps = LlmpOpInt(node, 3);
    const int channels = static_cast<int>(node->src[2]->ne[0]);
    GdnCommitPointers<float> histories{};
    GdnCommitPointers<const float> qkvs{};
    for (int o = 0; o < owners; ++o) {
      histories.p[o] = static_cast<float*>(node->src[1 + (2 * o)]->data);
      qkvs.p[o] = static_cast<const float*>(node->src[2 + (2 * o)]->data);
    }
    const ggml_cuda_kernel_launch_params params(
        dim3(static_cast<unsigned>(channels / 128), static_cast<unsigned>(owners)), dim3(128), 0,
        context.stream());
    ggml_cuda_kernel_launch(GdnOwnersCommitHistKernel, params,
                            static_cast<const std::int32_t*>(node->src[0]->data), histories, qkvs,
                            channels, max_rows, first_owner, taps);
  });
}

std::expected<void, KernelFailure> RunGdnOwnersCommitStep(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckGdnOwnersCommitStep(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    constexpr int kS = 128;
    const int owners = LlmpOpInt(node, 0);
    const int k_heads = LlmpOpInt(node, 1);
    const int max_rows = LlmpOpInt(node, 2);
    const int first_owner = LlmpOpInt(node, 3);
    const bool grouped = LlmpOpInt(node, 4) == 1;
    const ggml_tensor* gb = node->src[1 + (2 * owners)];
    const int heads = static_cast<int>(gb->src[0]->ne[0]);
    const int channels = static_cast<int>(node->src[1 + owners]->ne[0]);
    const ggml_cuda_kernel_launch_params params(
        dim3(static_cast<unsigned>(heads), kS / (4 * kGdnColumns), static_cast<unsigned>(owners)),
        dim3(32, 4), 0, context.stream());
    const auto launch_with = [&](auto* tag) {
      using TState = std::remove_pointer_t<decltype(tag)>;
      GdnCommitPointers<TState> states{};
      GdnCommitPointers<const float> convs{};
      GdnCommitPointers<const float> gates{};
      GdnCommitPointers<const float> betas{};
      for (int o = 0; o < owners; ++o) {
        states.p[o] = static_cast<TState*>(node->src[1 + o]->data);
        convs.p[o] = static_cast<const float*>(node->src[1 + owners + o]->data);
        gates.p[o] = static_cast<const float*>(gb->src[2 * o]->data);
        betas.p[o] = static_cast<const float*>(gb->src[(2 * o) + 1]->data);
      }
      ggml_cuda_kernel_launch(GdnOwnersCommitStepKernel<kGdnColumns, TState>, params,
                              static_cast<const std::int32_t*>(node->src[0]->data), states, convs,
                              gates, betas, heads, k_heads, grouped, max_rows, first_owner,
                              channels);
    };
    if (node->src[1]->type == GGML_TYPE_F16) {
      launch_with(static_cast<__half*>(nullptr));
    } else if (node->src[1]->type == GGML_TYPE_I16) {
      launch_with(static_cast<GdnBlockQ16_0*>(nullptr));
    } else {
      launch_with(static_cast<float*>(nullptr));
    }
  });
}

std::expected<void, KernelFailure> RunGdnOwnersStepNormGate(LaunchContext& launch,
                                                            ggml_tensor* step,
                                                            ggml_tensor* norm_gate) {
  if (auto checked = CheckGdnOwnersStepNormGate(step, norm_gate); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [step, norm_gate](ggml_backend_cuda_context& context) {
    const ggml_tensor* conv = step->src[0];
    const ggml_tensor* beta = step->src[2];
    const ggml_tensor* w = norm_gate->src[1];
    const ggml_tensor* z_tensor = norm_gate->src[2];
    constexpr int kS = 128;
    const int owners = LlmpOpInt(step, 0);
    const int total_rows = static_cast<int>(conv->ne[1]);
    const int n_per_owner = total_rows / owners;
    const int heads = static_cast<int>(step->src[1]->ne[1]);
    const int k_heads = LlmpOpInt(step, 1);
    const bool grouped = LlmpOpInt(step, 2) == 1;
    const bool write = LlmpOpInt(step, 3) != 0;
    const float norm_eps = LlmpOpEps(norm_gate);
    const bool silu = LlmpOpInt(norm_gate, 1) == 1;
    const bool vec = NormOrder(step, w).vec;
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    const ggml_cuda_kernel_launch_params params(
        dim3(static_cast<unsigned>(heads), 1, static_cast<unsigned>(owners)), dim3(32, 8), 0,
        context.stream());
    const bool z_bf16 = z_tensor->type == GGML_TYPE_BF16;
    const auto dispatch_out = [&](auto* state_tag) {
      using TState = std::remove_pointer_t<decltype(state_tag)>;
      GdnOwnerPointers<TState> states{};
      for (int o = 0; o < owners; ++o) states.p[o] = static_cast<TState*>(step->src[3 + o]->data);
      const void* z_ptr = z_tensor->data;
      const auto* conv_ptr = static_cast<const float*>(conv->data);
      const auto* g_ptr = static_cast<const float*>(step->src[1]->data);
      const auto* beta_ptr = static_cast<const float*>(beta->data);
      const auto* w_ptr = static_cast<const float*>(w->data);
      const int channels = static_cast<int>(conv->ne[0]);
      const std::int64_t sb1 = f(beta->nb[1]);
      const std::int64_t sb2 = f(beta->nb[2]);
      const float scale = 1.0f / sqrtf(static_cast<float>(kS));
      const auto launch_write = [&]<bool kWrite>() {
        if (n_per_owner == 1) {
          if (norm_gate->type == GGML_TYPE_I8) {
            const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(kS * heads),
                                           .rows = static_cast<std::uint64_t>(owners)};
            auto* base = static_cast<std::uint8_t*>(norm_gate->data);
            const int padded_owners = static_cast<int>(mxfp8::PaddedRows(layout.rows));
            ggml_cuda_kernel_launch(GdnOwnersStepNormGateKernel<TState, std::uint8_t, true, kWrite>,
                                    params, conv_ptr, g_ptr, beta_ptr, states, w_ptr, z_ptr, z_bf16,
                                    base + layout.codes(), base + layout.scales(), heads, k_heads,
                                    owners, padded_owners, grouped, channels, sb1, sb2, scale,
                                    norm_eps, silu, vec);
          } else if (norm_gate->type == GGML_TYPE_BF16) {
            ggml_cuda_kernel_launch(GdnOwnersStepNormGateKernel<TState, nv_bfloat16, false, kWrite>,
                                    params, conv_ptr, g_ptr, beta_ptr, states, w_ptr, z_ptr, z_bf16,
                                    static_cast<nv_bfloat16*>(norm_gate->data),
                                    static_cast<std::uint8_t*>(nullptr), heads, k_heads, owners,
                                    owners, grouped, channels, sb1, sb2, scale, norm_eps, silu,
                                    vec);
          } else if (norm_gate->type == GGML_TYPE_F16) {
            ggml_cuda_kernel_launch(
                GdnOwnersStepNormGateKernel<TState, __half, false, kWrite>, params, conv_ptr, g_ptr,
                beta_ptr, states, w_ptr, z_ptr, z_bf16, static_cast<__half*>(norm_gate->data),
                static_cast<std::uint8_t*>(nullptr), heads, k_heads, owners, owners, grouped,
                channels, sb1, sb2, scale, norm_eps, silu, vec);
          } else {
            ggml_cuda_kernel_launch(
                GdnOwnersStepNormGateKernel<TState, float, false, kWrite>, params, conv_ptr, g_ptr,
                beta_ptr, states, w_ptr, z_ptr, z_bf16, static_cast<float*>(norm_gate->data),
                static_cast<std::uint8_t*>(nullptr), heads, k_heads, owners, owners, grouped,
                channels, sb1, sb2, scale, norm_eps, silu, vec);
          }
        } else {
          if (norm_gate->type == GGML_TYPE_I8) {
            const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(kS * heads),
                                           .rows = static_cast<std::uint64_t>(total_rows)};
            auto* base = static_cast<std::uint8_t*>(norm_gate->data);
            const int padded_rows = static_cast<int>(mxfp8::PaddedRows(layout.rows));
            ggml_cuda_kernel_launch(
                GdnOwnersStepNormGateMultiKernel<TState, std::uint8_t, true, kWrite>, params,
                conv_ptr, g_ptr, beta_ptr, states, w_ptr, z_ptr, z_bf16, base + layout.codes(),
                base + layout.scales(), heads, k_heads, owners, n_per_owner, total_rows,
                padded_rows, grouped, channels, sb1, sb2, scale, norm_eps, silu, vec);
          } else if (norm_gate->type == GGML_TYPE_BF16) {
            ggml_cuda_kernel_launch(
                GdnOwnersStepNormGateMultiKernel<TState, nv_bfloat16, false, kWrite>, params,
                conv_ptr, g_ptr, beta_ptr, states, w_ptr, z_ptr, z_bf16,
                static_cast<nv_bfloat16*>(norm_gate->data), static_cast<std::uint8_t*>(nullptr),
                heads, k_heads, owners, n_per_owner, total_rows, total_rows, grouped, channels, sb1,
                sb2, scale, norm_eps, silu, vec);
          } else if (norm_gate->type == GGML_TYPE_F16) {
            ggml_cuda_kernel_launch(GdnOwnersStepNormGateMultiKernel<TState, __half, false, kWrite>,
                                    params, conv_ptr, g_ptr, beta_ptr, states, w_ptr, z_ptr, z_bf16,
                                    static_cast<__half*>(norm_gate->data),
                                    static_cast<std::uint8_t*>(nullptr), heads, k_heads, owners,
                                    n_per_owner, total_rows, total_rows, grouped, channels, sb1,
                                    sb2, scale, norm_eps, silu, vec);
          } else {
            ggml_cuda_kernel_launch(
                GdnOwnersStepNormGateMultiKernel<TState, float, false, kWrite>, params, conv_ptr,
                g_ptr, beta_ptr, states, w_ptr, z_ptr, z_bf16, static_cast<float*>(norm_gate->data),
                static_cast<std::uint8_t*>(nullptr), heads, k_heads, owners, n_per_owner,
                total_rows, total_rows, grouped, channels, sb1, sb2, scale, norm_eps, silu, vec);
          }
        }
      };
      if (write) {
        launch_write.template operator()<true>();
      } else {
        launch_write.template operator()<false>();
      }
    };
    if (step->src[3]->type == GGML_TYPE_F16) {
      dispatch_out(static_cast<__half*>(nullptr));
    } else if (step->src[3]->type == GGML_TYPE_I16) {
      dispatch_out(static_cast<GdnBlockQ16_0*>(nullptr));
    } else {
      dispatch_out(static_cast<float*>(nullptr));
    }
  });
}

std::expected<void, KernelFailure> RunGdnStepNormGate(LaunchContext& launch, ggml_tensor* step,
                                                      ggml_tensor* norm_gate) {
  if (auto checked = CheckGdnStepNormGate(step, norm_gate); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [step, norm_gate](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = step->src[0];
    const ggml_tensor* k = step->src[1];
    const ggml_tensor* v = step->src[2];
    const ggml_tensor* g = step->src[3];
    const ggml_tensor* beta = step->src[4];
    const ggml_tensor* w = norm_gate->src[1];
    const ggml_tensor* z_tensor = norm_gate->src[2];
    constexpr int kS = 128;
    const int heads = static_cast<int>(v->ne[1]);
    const int k_heads = static_cast<int>(q->ne[1]);
    const int tokens = static_cast<int>(v->ne[2]);
    const bool write = LlmpOpInt(step, 0) != 1;
    const bool grouped = LlmpOpInt(step, 2) == 1;
    const float norm_eps = LlmpOpEps(norm_gate);
    const bool silu = LlmpOpInt(norm_gate, 1) == 1;
    const bool vec = NormOrder(step, w).vec;
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    const ggml_cuda_kernel_launch_params params(dim3(static_cast<unsigned>(heads)), dim3(32, 8), 0,
                                                context.stream());
    const bool z_bf16 = z_tensor->type == GGML_TYPE_BF16;
    const auto* q_ptr = static_cast<const float*>(q->data);
    const auto* k_ptr = static_cast<const float*>(k->data);
    const auto* v_ptr = static_cast<const float*>(v->data);
    const auto* g_ptr = static_cast<const float*>(g->data);
    const auto* beta_ptr = static_cast<const float*>(beta->data);
    const auto* w_ptr = static_cast<const float*>(w->data);
    const void* z_ptr = z_tensor->data;
    const std::int64_t qb1 = f(q->nb[1]);
    const std::int64_t qb2 = f(q->nb[2]);
    const std::int64_t vb1 = f(v->nb[1]);
    const std::int64_t vb2 = f(v->nb[2]);
    const std::int64_t sb1 = f(beta->nb[1]);
    const std::int64_t sb2 = f(beta->nb[2]);
    const float scale = 1.0f / sqrtf(static_cast<float>(kS));
    const auto dispatch_write = [&]<typename TState, bool kWrite>(TState* state_ptr) {
      if (norm_gate->type == GGML_TYPE_I8) {
        const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(kS * heads),
                                       .rows = static_cast<std::uint64_t>(tokens)};
        auto* base = static_cast<std::uint8_t*>(norm_gate->data);
        const int padded_tokens = static_cast<int>(mxfp8::PaddedRows(layout.rows));
        ggml_cuda_kernel_launch(GdnStepNormGateKernel<TState, std::uint8_t, true, kWrite>, params,
                                q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, state_ptr, w_ptr, z_ptr,
                                z_bf16, base + layout.codes(), base + layout.scales(), heads,
                                k_heads, tokens, padded_tokens, grouped, qb1, qb2, vb1, vb2, sb1,
                                sb2, scale, norm_eps, silu, vec);
      } else if (norm_gate->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(GdnStepNormGateKernel<TState, nv_bfloat16, false, kWrite>, params,
                                q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, state_ptr, w_ptr, z_ptr,
                                z_bf16, static_cast<nv_bfloat16*>(norm_gate->data),
                                static_cast<std::uint8_t*>(nullptr), heads, k_heads, tokens, tokens,
                                grouped, qb1, qb2, vb1, vb2, sb1, sb2, scale, norm_eps, silu, vec);
      } else if (norm_gate->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(GdnStepNormGateKernel<TState, __half, false, kWrite>, params, q_ptr,
                                k_ptr, v_ptr, g_ptr, beta_ptr, state_ptr, w_ptr, z_ptr, z_bf16,
                                static_cast<__half*>(norm_gate->data),
                                static_cast<std::uint8_t*>(nullptr), heads, k_heads, tokens, tokens,
                                grouped, qb1, qb2, vb1, vb2, sb1, sb2, scale, norm_eps, silu, vec);
      } else {
        ggml_cuda_kernel_launch(GdnStepNormGateKernel<TState, float, false, kWrite>, params, q_ptr,
                                k_ptr, v_ptr, g_ptr, beta_ptr, state_ptr, w_ptr, z_ptr, z_bf16,
                                static_cast<float*>(norm_gate->data),
                                static_cast<std::uint8_t*>(nullptr), heads, k_heads, tokens, tokens,
                                grouped, qb1, qb2, vb1, vb2, sb1, sb2, scale, norm_eps, silu, vec);
      }
    };
    const auto dispatch_state = [&](auto* state_ptr) {
      using TState = std::remove_pointer_t<decltype(state_ptr)>;
      if (write) {
        dispatch_write.template operator()<TState, true>(state_ptr);
      } else {
        dispatch_write.template operator()<TState, false>(state_ptr);
      }
    };
    if (step->src[5]->type == GGML_TYPE_F16) {
      dispatch_state(static_cast<__half*>(step->src[5]->data));
    } else if (step->src[5]->type == GGML_TYPE_I16) {
      dispatch_state(static_cast<GdnBlockQ16_0*>(step->src[5]->data));
    } else {
      dispatch_state(static_cast<float*>(step->src[5]->data));
    }
  });
}

std::expected<void, KernelFailure> RunQ16_0Decode(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQ16_0Decode(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const std::int64_t n_blocks = ggml_nelements(node) / 128;
    Q16_0DecodeKernel<<<static_cast<unsigned>(n_blocks), 128, 0, context.stream()>>>(
        static_cast<const GdnBlockQ16_0*>(node->src[0]->data), static_cast<float*>(node->data),
        n_blocks);
  });
}

std::expected<void, KernelFailure> RunQ16_0Store(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQ16_0Store(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* cache = node->src[0];
    const ggml_tensor* src = node->src[1];
    const ggml_tensor* idx = node->src[2];
    const std::int64_t blocks_per_row = src->ne[0] / 128;
    const std::int64_t cells = cache->ne[1];
    const std::int64_t rows = src->ne[1];
    const std::int64_t ne2 = src->ne[2];
    const std::int64_t planes = ne2 * src->ne[3];
    const dim3 grid(static_cast<unsigned>(blocks_per_row), static_cast<unsigned>(rows),
                    static_cast<unsigned>(planes));
    if (idx->type == GGML_TYPE_I64) {
      Q16_0StoreKernel<std::int64_t><<<grid, 128, 0, context.stream()>>>(
          static_cast<GdnBlockQ16_0*>(cache->data), static_cast<const float*>(src->data),
          static_cast<const std::int64_t*>(idx->data), blocks_per_row, cells, rows, ne2, idx->ne[1],
          idx->ne[2]);
    } else {
      Q16_0StoreKernel<std::int32_t><<<grid, 128, 0, context.stream()>>>(
          static_cast<GdnBlockQ16_0*>(cache->data), static_cast<const float*>(src->data),
          static_cast<const std::int32_t*>(idx->data), blocks_per_row, cells, rows, ne2, idx->ne[1],
          idx->ne[2]);
    }
  });
}

std::expected<void, KernelFailure> RunQsaPrep(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQsaPrepSchedule(node, false); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const int d = LlmpOpInt(node, 0);
    const int heads = LlmpOpInt(node, 1);
    const int items = heads * LlmpOpInt(node, 3);
    const ggml_cuda_kernel_launch_params params(dim3(static_cast<unsigned>((items + 7) / 8)),
                                                dim3(256), 0, context.stream());
    ggml_cuda_kernel_launch(
        QsaPrepKernel, params, static_cast<const float*>(x->data),
        static_cast<const float*>(node->src[1]->data),
        static_cast<const std::int32_t*>(node->src[2]->data), static_cast<float*>(node->data), d,
        heads, LlmpOpInt(node, 2), static_cast<std::int64_t>(x->nb[1] / sizeof(float)), items,
        LlmpOpFloat(node, 4), LlmpOpFloat(node, 5), static_cast<std::uint32_t>(LlmpOpInt(node, 6)));
  });
}

std::expected<void, KernelFailure> RunQsaGateQuantize(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQsaGateQuantize(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int d = LlmpOpInt(node, 0);
    const int k = d * LlmpOpInt(node, 1);
    const int rows = LlmpOpInt(node, 2);
    const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(k),
                                   .rows = static_cast<std::uint64_t>(rows)};
    auto* base = static_cast<std::uint8_t*>(node->data);
    const std::int64_t items = static_cast<std::int64_t>(mxfp8::PaddedRows(layout.rows)) * (k / 32);
    const ggml_cuda_kernel_launch_params params(dim3(Blocks(items, kThreads)), dim3(kThreads), 0,
                                                context.stream());
    ggml_cuda_kernel_launch(QsaGateQuantizeKernel, params,
                            static_cast<const float*>(node->src[0]->data),
                            static_cast<const float*>(node->src[1]->data), base + layout.codes(),
                            base + layout.scales(), d, k, rows, items);
  });
}

std::expected<void, KernelFailure> RunGdnHistory(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnHistory(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const auto channels = static_cast<std::uint64_t>(x->ne[0]);
    const auto rows = static_cast<std::uint64_t>(x->ne[1]);
    const auto taps = GdnHistoryTaps(node);
    auto* out = static_cast<float*>(node->data);
    const auto* history =
        node->src[1] != nullptr ? static_cast<const float*>(node->src[1]->data) : nullptr;
    const auto run = [&](const auto* input) {
      if (GdnHistoryNarrowIndices(channels, rows, taps)) {
        // Preserve the qualified body and launch throughout their safe index domain.
        GdnHistoryKernel<<<Blocks(static_cast<int>(channels), kThreads), kThreads, 0,
                           context.stream()>>>(input, history, out, static_cast<int>(channels),
                                               static_cast<int>(rows), static_cast<int>(taps));
      } else {
        const auto blocks = static_cast<unsigned>(
            std::min((channels + kThreads - 1) / kThreads, std::uint64_t{65535}));
        GdnHistoryWideKernel<<<blocks, kThreads, 0, context.stream()>>>(input, history, out,
                                                                        channels, rows, taps);
      }
    };
    if (x->type == GGML_TYPE_F16)
      run(static_cast<const __half*>(x->data));
    else if (x->type == GGML_TYPE_BF16)
      run(static_cast<const nv_bfloat16*>(x->data));
    else
      run(static_cast<const float*>(x->data));
  });
}

std::expected<void, KernelFailure> RunGdnNormGate(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnNormGate(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* o = node->src[0];
    const int rows = static_cast<int>(o->ne[1] * o->ne[2]);
    const auto* x = static_cast<const float*>(o->data);
    const auto* w = static_cast<const float*>(node->src[1]->data);
    const float eps = LlmpOpEps(node);
    const bool silu = LlmpOpInt(node, 1) == 1;
    const unsigned blocks = static_cast<unsigned>((rows + 7) / 8);
    // GGML's float4 order (RmsNormOrderOf(128, aligned): a block of 32)
    // unless the head rows or the weight are not 16-byte aligned.
    const bool vec = NormOrder(o, node->src[1]).vec;
    cudaStream_t stream = context.stream();
    const auto launch_with = [&](const auto* z) {
      using Z = std::remove_cv_t<std::remove_pointer_t<decltype(z)>>;
      const ggml_cuda_kernel_launch_params params(dim3(blocks), dim3(256), 0, stream);
      if (node->type == GGML_TYPE_I8) {
        const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(o->ne[0] * o->ne[1]),
                                       .rows = static_cast<std::uint64_t>(o->ne[2])};
        auto* base = static_cast<std::uint8_t*>(node->data);
        const int tokens = static_cast<int>(o->ne[2]);
        const int padded_tokens = static_cast<int>(mxfp8::PaddedRows(layout.rows));
        ggml_cuda_kernel_launch(GdnNormGateMxfp8Kernel<Z>, params, x, w, z, base + layout.codes(),
                                base + layout.scales(), rows, static_cast<int>(o->ne[1]), tokens,
                                padded_tokens, eps, silu);
      } else if (node->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(GdnNormGateKernel<nv_bfloat16, Z>, params, x, w, z,
                                static_cast<nv_bfloat16*>(node->data), rows, eps, silu, vec);
      } else if (node->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(GdnNormGateKernel<__half, Z>, params, x, w, z,
                                static_cast<__half*>(node->data), rows, eps, silu, vec);
      } else {
        ggml_cuda_kernel_launch(GdnNormGateKernel<float, Z>, params, x, w, z,
                                static_cast<float*>(node->data), rows, eps, silu, vec);
      }
    };
    if (node->src[2]->type == GGML_TYPE_BF16) {
      launch_with(static_cast<const nv_bfloat16*>(node->src[2]->data));
    } else {
      launch_with(static_cast<const float*>(node->src[2]->data));
    }
  });
}

std::expected<void, KernelFailure> RunKdaDecayGate(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckKdaDecayGate(node); !checked) {
    return checked;
  }
  const int nsm = std::max(1, ggml_cuda_info().devices[launch.device()].nsm);
  return launch.Run(base::Bytes(0), [node, nsm](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* dt_b = node->src[1];
    const ggml_tensor* a_in = node->src[2];
    const int d = static_cast<int>(x->ne[0]);
    const int h = static_cast<int>(x->ne[1]);
    const int t = static_cast<int>(x->ne[2]);
    const float out_scale = LlmpOpFloat(node, 0);
    const float a_scale = LlmpOpFloat(node, 1);
    const bool dt_b_d1 = dt_b->ne[0] == 1;
    const bool dt_b_t1 = dt_b->ne[2] == 1;
    const bool a_d1 = a_in->ne[0] == 1;
    const bool a_t1 = a_in->ne[2] == 1;
    const bool vec4 = (d % 4 == 0) && (reinterpret_cast<std::uintptr_t>(x->data) & 15U) == 0 &&
                      (reinterpret_cast<std::uintptr_t>(node->data) & 15U) == 0 &&
                      (dt_b_d1 || (reinterpret_cast<std::uintptr_t>(dt_b->data) & 15U) == 0) &&
                      (a_d1 || (reinterpret_cast<std::uintptr_t>(a_in->data) & 15U) == 0);
    const int cols = vec4 ? (d >> 2) : d;
    const unsigned bx = cols <= 32 ? 32U : (cols <= 64 ? 64U : (cols <= 128 ? 128U : 256U));
    const unsigned gx =
        static_cast<unsigned>((cols + static_cast<int>(bx) - 1) / static_cast<int>(bx));
    const unsigned max_by =
        std::max<unsigned>(1U, std::min<unsigned>(256U / bx, static_cast<unsigned>(h)));
    unsigned by = max_by;
    if (static_cast<int>(gx) * ((h + static_cast<int>(by) - 1) / static_cast<int>(by)) * t <
        nsm * 2) {
      by = 1U;
    }
    const int gy = std::min((h + static_cast<int>(by) - 1) / static_cast<int>(by), 65535);
    const int xy_blocks = std::max(1, static_cast<int>(gx) * gy);
    const int min_gz = std::max(1, (nsm * 8 + xy_blocks - 1) / xy_blocks);
    const int tok_chunk = std::clamp(t / min_gz, 1, 32);
    const int gz = std::min((t + tok_chunk - 1) / tok_chunk, 65535);
    const dim3 grid(gx, static_cast<unsigned>(gy), static_cast<unsigned>(gz));
    const ggml_cuda_kernel_launch_params params(grid, dim3(bx, by), 0, context.stream());
    if (vec4) {
      ggml_cuda_kernel_launch(KdaDecayGateVec4Kernel, params, static_cast<const float4*>(x->data),
                              dt_b->data, static_cast<const float*>(a_in->data),
                              static_cast<float4*>(node->data), d >> 2, h, t, tok_chunk, dt_b_d1,
                              dt_b_t1, a_d1, a_t1, out_scale, a_scale);
    } else {
      ggml_cuda_kernel_launch(KdaDecayGateScalarKernel, params, static_cast<const float*>(x->data),
                              static_cast<const float*>(dt_b->data),
                              static_cast<const float*>(a_in->data),
                              static_cast<float*>(node->data), d, h, t, tok_chunk, dt_b_d1, dt_b_t1,
                              a_d1, a_t1, out_scale, a_scale);
    }
  });
}

std::expected<void, KernelFailure> RunBf16(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckBf16(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const std::int64_t n = ggml_nelements(node);
    const auto* x = static_cast<const float*>(node->src[0]->data);
    auto* dst = static_cast<nv_bfloat16*>(node->data);
    if ((n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(x) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0) {
      const std::int64_t n4 = n >> 2;
      Bf16KernelVec4<<<Blocks(n4, kThreads), kThreads, 0, context.stream()>>>(
          reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(dst), n4);
    } else {
      Bf16Kernel<<<Blocks(n, kThreads), kThreads, 0, context.stream()>>>(x, dst, n);
    }
  });
}

std::expected<void, KernelFailure> RunSigmoidMul(LaunchContext& launch, ggml_tensor* sig,
                                                 ggml_tensor* mul) {
  if (auto checked = CheckSigmoidMul(sig, mul); !checked) return checked;
  return launch.Run(base::Bytes(0), [sig, mul](ggml_backend_cuda_context& context) {
    const ggml_tensor* g = sig->src[0];
    const ggml_tensor* x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const auto* xp = static_cast<const float*>(x->data);
    auto* dst = static_cast<float*>(mul->data);
    if (!ggml_is_contiguous(g)) {
      const auto* gb = static_cast<const char*>(g->data);
      if (const auto s3d = MatchStrided3dF32(g); s3d.has_value()) {
        const bool vec4 = (reinterpret_cast<std::uintptr_t>(xp) & 15U) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(gb) & 15U) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0;
        if (vec4) {
          const std::int64_t head_dim4 = s3d->head_dim >> 2;
          const std::int64_t head_stride4 = static_cast<std::int64_t>(s3d->head_stride >> 4);
          const std::int64_t row_stride4 = static_cast<std::int64_t>(s3d->row_stride >> 4);
          const unsigned bx = head_dim4 <= 32 ? 32U : (head_dim4 <= 64 ? 64U : 128U);
          const unsigned by = std::max<unsigned>(
              1U, std::min<unsigned>(256U / bx, static_cast<unsigned>(s3d->heads)));
          const dim3 grid(
              static_cast<unsigned>(std::min<std::int64_t>((head_dim4 + bx - 1) / bx, 65535)),
              static_cast<unsigned>(std::min<std::int64_t>((s3d->heads + by - 1) / by, 65535)),
              static_cast<unsigned>(std::min<std::int64_t>(s3d->rows, 65535)));
          SigmoidMulStrided3dVec4Kernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
              reinterpret_cast<const float4*>(xp), reinterpret_cast<const float4*>(gb),
              reinterpret_cast<float4*>(dst), head_dim4, s3d->heads, s3d->rows, head_stride4,
              row_stride4);
        } else {
          const unsigned bx = s3d->head_dim <= 32 ? 32U : 64U;
          const unsigned by = std::max<unsigned>(
              1U, std::min<unsigned>(256U / bx, static_cast<unsigned>(s3d->heads)));
          const dim3 grid(
              static_cast<unsigned>(std::min<std::int64_t>((s3d->head_dim + bx - 1) / bx, 65535)),
              static_cast<unsigned>(std::min<std::int64_t>((s3d->heads + by - 1) / by, 65535)),
              static_cast<unsigned>(std::min<std::int64_t>(s3d->rows, 65535)));
          SigmoidMulStrided3dScalarKernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
              xp, gb, dst, s3d->head_dim, s3d->heads, s3d->rows, s3d->head_stride, s3d->row_stride);
        }
        return;
      }
      const auto s2d = CollapseStrided2dF32(g).value();
      const bool vec4 =
          (s2d.row_elems & 3) == 0 && (reinterpret_cast<std::uintptr_t>(xp) & 15U) == 0 &&
          (reinterpret_cast<std::uintptr_t>(gb) & 15U) == 0 &&
          (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0 && (s2d.pitch & 15U) == 0;
      if (vec4) {
        const std::int64_t row_w4 = s2d.row_elems >> 2;
        const unsigned bx = row_w4 <= 32 ? 32U : 64U;
        const unsigned by = 256U / bx;
        const dim3 grid(
            static_cast<unsigned>((row_w4 + bx - 1) / bx),
            static_cast<unsigned>(std::min<std::int64_t>((s2d.rows + by - 1) / by, 65535)));
        const ggml_cuda_kernel_launch_params params(grid, dim3(bx, by), 0, context.stream());
        ggml_cuda_kernel_launch(SigmoidMulStrided2dVec4Kernel, params,
                                reinterpret_cast<const float4*>(xp), gb,
                                reinterpret_cast<float4*>(dst), row_w4, s2d.rows, s2d.pitch);
      } else {
        const unsigned bx = s2d.row_elems <= 32 ? 32U : 64U;
        const unsigned by = 256U / bx;
        const dim3 grid(
            static_cast<unsigned>((s2d.row_elems + bx - 1) / bx),
            static_cast<unsigned>(std::min<std::int64_t>((s2d.rows + by - 1) / by, 65535)));
        SigmoidMulStrided2dScalarKernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
            xp, gb, dst, s2d.row_elems, s2d.rows, s2d.pitch);
      }
      return;
    }
    const std::int64_t n = ggml_nelements(mul);
    const auto* gp = static_cast<const float*>(g->data);
    if ((n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(xp) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(gp) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0) {
      const std::int64_t n4 = n >> 2;
      const ggml_cuda_kernel_launch_params params(dim3(Blocks(n4, kThreads)), dim3(kThreads), 0,
                                                  context.stream());
      ggml_cuda_kernel_launch(SigmoidMulVec4Kernel, params, reinterpret_cast<const float4*>(xp),
                              reinterpret_cast<const float4*>(gp), reinterpret_cast<float4*>(dst),
                              n4);
    } else {
      SigmoidMulScalarKernel<<<Blocks(n, kThreads), kThreads, 0, context.stream()>>>(xp, gp, dst,
                                                                                     n);
    }
  });
}

std::expected<void, KernelFailure> RunSigmoidMulBf16(LaunchContext& launch, ggml_tensor* sig,
                                                     ggml_tensor* mul, ggml_tensor* bf16) {
  if (auto checked = CheckSigmoidMulBf16(sig, mul, bf16); !checked) return checked;
  return launch.Run(base::Bytes(0), [sig, mul, bf16](ggml_backend_cuda_context& context) {
    const ggml_tensor* g = sig->src[0];
    const ggml_tensor* x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const auto* xp = static_cast<const float*>(x->data);
    auto* dst = static_cast<nv_bfloat16*>(bf16->data);
    if (!ggml_is_contiguous(g)) {
      const auto* gb = static_cast<const char*>(g->data);
      if (const auto s3d = MatchStrided3dF32(g); s3d.has_value()) {
        const bool vec4 = (reinterpret_cast<std::uintptr_t>(xp) & 15U) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(gb) & 15U) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0;
        if (vec4) {
          const std::int64_t head_dim4 = s3d->head_dim >> 2;
          const std::int64_t head_stride4 = static_cast<std::int64_t>(s3d->head_stride >> 4);
          const std::int64_t row_stride4 = static_cast<std::int64_t>(s3d->row_stride >> 4);
          const unsigned bx = head_dim4 <= 32 ? 32U : (head_dim4 <= 64 ? 64U : 128U);
          const unsigned by = std::max<unsigned>(
              1U, std::min<unsigned>(256U / bx, static_cast<unsigned>(s3d->heads)));
          const dim3 grid(
              static_cast<unsigned>(std::min<std::int64_t>((head_dim4 + bx - 1) / bx, 65535)),
              static_cast<unsigned>(std::min<std::int64_t>((s3d->heads + by - 1) / by, 65535)),
              static_cast<unsigned>(std::min<std::int64_t>(s3d->rows, 65535)));
          SigmoidMulBf16Strided3dVec4Kernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
              reinterpret_cast<const float4*>(xp), reinterpret_cast<const float4*>(gb),
              reinterpret_cast<uint2*>(dst), head_dim4, s3d->heads, s3d->rows, head_stride4,
              row_stride4);
        } else {
          const unsigned bx = s3d->head_dim <= 32 ? 32U : 64U;
          const unsigned by = std::max<unsigned>(
              1U, std::min<unsigned>(256U / bx, static_cast<unsigned>(s3d->heads)));
          const dim3 grid(
              static_cast<unsigned>(std::min<std::int64_t>((s3d->head_dim + bx - 1) / bx, 65535)),
              static_cast<unsigned>(std::min<std::int64_t>((s3d->heads + by - 1) / by, 65535)),
              static_cast<unsigned>(std::min<std::int64_t>(s3d->rows, 65535)));
          SigmoidMulBf16Strided3dScalarKernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
              xp, gb, dst, s3d->head_dim, s3d->heads, s3d->rows, s3d->head_stride, s3d->row_stride);
        }
        return;
      }
      const auto s2d = CollapseStrided2dF32(g).value();
      const bool vec4 = (s2d.row_elems & 3) == 0 &&
                        (reinterpret_cast<std::uintptr_t>(xp) & 15U) == 0 &&
                        (reinterpret_cast<std::uintptr_t>(gb) & 15U) == 0 &&
                        (reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0 && (s2d.pitch & 15U) == 0;
      if (vec4) {
        const std::int64_t row_w4 = s2d.row_elems >> 2;
        const unsigned bx = row_w4 <= 32 ? 32U : 64U;
        const unsigned by = 256U / bx;
        const dim3 grid(
            static_cast<unsigned>((row_w4 + bx - 1) / bx),
            static_cast<unsigned>(std::min<std::int64_t>((s2d.rows + by - 1) / by, 65535)));
        SigmoidMulBf16Strided2dVec4Kernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
            reinterpret_cast<const float4*>(xp), gb, reinterpret_cast<uint2*>(dst), row_w4,
            s2d.rows, s2d.pitch);
      } else {
        const unsigned bx = s2d.row_elems <= 32 ? 32U : 64U;
        const unsigned by = 256U / bx;
        const dim3 grid(
            static_cast<unsigned>((s2d.row_elems + bx - 1) / bx),
            static_cast<unsigned>(std::min<std::int64_t>((s2d.rows + by - 1) / by, 65535)));
        SigmoidMulBf16Strided2dScalarKernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
            xp, gb, dst, s2d.row_elems, s2d.rows, s2d.pitch);
      }
      return;
    }
    const std::int64_t n = ggml_nelements(bf16);
    const auto* gp = static_cast<const float*>(g->data);
    if ((n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(xp) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(gp) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0) {
      const std::int64_t n4 = n >> 2;
      SigmoidMulBf16Vec4Kernel<<<Blocks(n4, kThreads), kThreads, 0, context.stream()>>>(
          reinterpret_cast<const float4*>(xp), reinterpret_cast<const float4*>(gp),
          reinterpret_cast<uint2*>(dst), n4);
    } else {
      SigmoidMulBf16ScalarKernel<<<Blocks(n, kThreads), kThreads, 0, context.stream()>>>(xp, gp,
                                                                                         dst, n);
    }
  });
}

}  // namespace llmp::kernels::ggml
