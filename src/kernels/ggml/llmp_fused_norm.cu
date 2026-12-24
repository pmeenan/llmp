// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// PLE mix, RMSNorm, AddRmsNorm, ConcatRows, NormAddNorm, Softcap,
// GemmaNormRopeScale, ParallelPostNorm, and NormAddDualNorm kernels and
// launchers (split from llmp_fused.cu).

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

// Fused PLE mix (llmp.ple.mix):
// 1. PleNormGateKernel: per-(t, h) CTA computes grouped RMSNorms for key and
//    query (exact RmsNormOrder), dot product via GGML's 8-way unrolled
//    reduce_row_f32 order, signed-sqrt sigmoid gate, gated = value * gate, and
//    normalized = grouped RMSNorm(gated) * norm_conv.
// 2. PleConvResidualKernel: causal depthwise conv directly over history +
//    normalized (no Transpose/Cont/Concat), SiLU, and residual + (gated + conv).
// 3. PleHistoryUpdateKernel: race-free in-place history shift per (owner, ch).
__device__ __forceinline__ float PleSgn(float x) {
  return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
}

__global__ void __launch_bounds__(kNormThreads)
    PleNormGateKernel(const float* __restrict__ residual, const float* __restrict__ key_raw,
                      const float* __restrict__ value, const float* __restrict__ norm_key,
                      const float* __restrict__ norm_query, const float* __restrict__ norm_conv,
                      float* __restrict__ normalized, float* __restrict__ gate_out, int width,
                      int hc, float eps, float inv_sqrt_w, RmsNormOrder key_order,
                      RmsNormOrder query_order, RmsNormOrder conv_order, int sum_block) {
  __shared__ float shared[32];
  __shared__ float s_gate;
  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t row = blockIdx.x;  // t * hc + h
  const std::int64_t t = row / hc;
  const int h = static_cast<int>(row % hc);
  const std::int64_t hw = static_cast<std::int64_t>(width) * hc;
  const float* kr = key_raw + (row * width);
  const float* qr = residual + (row * width);
  const float* vr = value + (t * width);
  const float* nk = norm_key + (static_cast<std::int64_t>(h) * width);
  const float* nq = norm_query + (static_cast<std::int64_t>(h) * width);
  const float* nc = norm_conv + (static_cast<std::int64_t>(h) * width);

  const float sk = RowScale(kr, width, eps, shared, key_order);
  const float sq = RowScale(qr, width, eps, shared, query_order);

  // Exact GGML reduce_row_f32 8-way unrolled accumulation with sum_block threads.
  float dot = 0.0f;
  if (tid < sum_block) {
    constexpr int kUnroll = 8;
    float temp[kUnroll];
    float sum_temp[kUnroll] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < width;) {
#pragma unroll
      for (int j = 0; j < kUnroll; ++j) {
        if (i < width) {
          const float kv = __fmul_rn(__fmul_rn(sk, kr[i]), nk[i]);
          const float qv = __fmul_rn(__fmul_rn(sq, qr[i]), nq[i]);
          temp[j] = __fmul_rn(kv, qv);
        } else {
          temp[j] = 0.0f;
        }
        i += sum_block;
      }
#pragma unroll
      for (int j = 0; j < kUnroll; ++j) {
        sum_temp[j] += temp[j];
      }
    }
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
      dot += sum_temp[j];
    }
  }
  dot = WarpSum(dot);
  if (tid % 32 == 0) {
    shared[tid / 32] = dot;
  }
  __syncthreads();
  const int sum_warps = sum_block / 32;
  dot = WarpSum((tid % 32) < sum_warps ? shared[tid % 32] : 0.0f);
  if (tid == 0) {
    const float s = Scale(dot, inv_sqrt_w, 0.0f);
    const float sign = PleSgn(s);
    const float a = fabsf(s);
    const float mag = sqrtf(a < 1e-6f ? 1e-6f : a);
    const float g = Sigmoid(__fmul_rn(sign, mag));
    s_gate = g;
    gate_out[row] = g;
  }
  __syncthreads();
  const float gate = s_gate;

  // Compute RMSNorm of gated = value * gate using exact conv_order.
  float gsum = 0.0f;
  if (tid < conv_order.block) {
    if (conv_order.vec) {
      const auto* v4 = reinterpret_cast<const float4*>(vr);
      const int n4 = width / 4;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = tid + (k * conv_order.block);
        if (k < conv_order.vpt && i < n4) {
          const float4 vv = v4[i];
          const float4 gv = make_float4(__fmul_rn(vv.x, gate), __fmul_rn(vv.y, gate),
                                        __fmul_rn(vv.z, gate), __fmul_rn(vv.w, gate));
          gsum = RmsNormAdd4(gsum, gv);
        }
      }
    } else {
      for (int c = tid; c < width; c += conv_order.block) {
        const float gv = __fmul_rn(vr[c], gate);
        gsum += gv * gv;
      }
    }
  }
  gsum = WarpSum(gsum);
  if (tid % 32 == 0) {
    shared[tid / 32] = gsum;
  }
  __syncthreads();
  gsum = WarpSum(shared[tid % 32]);
  __syncthreads();
  const float sc = RmsNormScale(gsum, width, eps, conv_order);

  float* dst = normalized + (t * hw) + (static_cast<std::int64_t>(h) * width);
  for (int c = tid; c < width; c += kNormThreads) {
    const float gv = __fmul_rn(vr[c], gate);
    dst[c] = __fmul_rn(__fmul_rn(sc, gv), nc[c]);
  }
}

struct PleHistPtrs {
  float* p[kPleOwnersMax];
};

__device__ __forceinline__ float* PickPleOwner(const PleHistPtrs& hists, int owner) {
  static_assert(kPleOwnersMax == 4);
  switch (owner) {
    case 0:
      return hists.p[0];
    case 1:
      return hists.p[1];
    case 2:
      return hists.p[2];
    default:
      return hists.p[3];
  }
}

template <int kRows, int kMaxE>
__device__ __forceinline__ float PickPleNorm(const float (&norm_reg)[kRows][kMaxE], int r, int e) {
  if constexpr (kRows == 1) {
    (void)r;
    return norm_reg[0][e];
  } else if constexpr (kRows == 2) {
    return r == 0 ? norm_reg[0][e] : norm_reg[1][e];
  } else if constexpr (kRows == 3) {
    return r == 0 ? norm_reg[0][e] : (r == 1 ? norm_reg[1][e] : norm_reg[2][e]);
  } else {
    return r == 0 ? norm_reg[0][e]
                  : (r == 1 ? norm_reg[1][e] : (r == 2 ? norm_reg[2][e] : norm_reg[3][e]));
  }
}

// Single-kernel register-resident PLE mix for decode / MTP (n_per_owner <= 4, width <= 4096):
// 1 CTA of kNormThreads (1024) per (owner, stream h). Keeps gated and normalized activations
// in registers across all r = 0..kRows-1, computes causal depthwise conv + SiLU + residual add
// and shifts history in place without touching DRAM for normalized or gate_buf.
// Bit-for-bit identical to PleNormGateKernel + PleConvResidualKernel + PleHistoryUpdateKernel.
template <int kRows, int kMaxE>
__global__ void __launch_bounds__(kNormThreads)
    PleMixFusedDecodeKernel(const float* residual, const float* key_raw, const float* value,
                            const float* norm_key, const float* norm_query, const float* norm_conv,
                            const float* conv_w, PleHistPtrs hists,
                            float* __restrict__ out_residual, int width, int hc, int conv, int dil,
                            float eps, float inv_sqrt_w, RmsNormOrder key_order,
                            RmsNormOrder query_order, RmsNormOrder conv_order, int sum_block) {
  static_assert(kRows >= 1 && kRows <= 4);
  static_assert(kMaxE >= 1 && kMaxE <= 4);
  ggml_cuda_pdl_sync();

  __shared__ float shared[32];
  __shared__ float s_gate;
  const int tid = static_cast<int>(threadIdx.x);
  const int owner = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const std::int64_t hw = static_cast<std::int64_t>(width) * hc;
  const std::int64_t first_row = static_cast<std::int64_t>(owner) * kRows;
  const float* nk = norm_key + (static_cast<std::int64_t>(h) * width);
  const float* nq = norm_query + (static_cast<std::int64_t>(h) * width);
  const float* nc = norm_conv + (static_cast<std::int64_t>(h) * width);

  float gated_reg[kRows][kMaxE];
  float norm_reg[kRows][kMaxE];

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const std::int64_t t = first_row + r;
    const std::int64_t row = (t * hc) + h;
    const float* kr = key_raw + (row * width);
    const float* qr = residual + (row * width);
    const float* vr = value + (t * width);

    const float sk = RowScale(kr, width, eps, shared, key_order);
    const float sq = RowScale(qr, width, eps, shared, query_order);

    // Exact GGML reduce_row_f32 8-way unrolled accumulation with sum_block threads.
    float dot = 0.0f;
    if (tid < sum_block) {
      constexpr int kUnroll = 8;
      float temp[kUnroll];
      float sum_temp[kUnroll] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int i = tid; i < width;) {
#pragma unroll
        for (int j = 0; j < kUnroll; ++j) {
          if (i < width) {
            const float kv = __fmul_rn(__fmul_rn(sk, kr[i]), nk[i]);
            const float qv = __fmul_rn(__fmul_rn(sq, qr[i]), nq[i]);
            temp[j] = __fmul_rn(kv, qv);
          } else {
            temp[j] = 0.0f;
          }
          i += sum_block;
        }
#pragma unroll
        for (int j = 0; j < kUnroll; ++j) {
          sum_temp[j] += temp[j];
        }
      }
#pragma unroll
      for (int j = 0; j < kUnroll; ++j) {
        dot += sum_temp[j];
      }
    }
    dot = WarpSum(dot);
    if (tid % 32 == 0) {
      shared[tid / 32] = dot;
    }
    __syncthreads();
    const int sum_warps = sum_block / 32;
    dot = WarpSum((tid % 32) < sum_warps ? shared[tid % 32] : 0.0f);
    if (tid == 0) {
      const float s = Scale(dot, inv_sqrt_w, 0.0f);
      const float sign = PleSgn(s);
      const float a = fabsf(s);
      const float mag = sqrtf(a < 1e-6f ? 1e-6f : a);
      s_gate = Sigmoid(__fmul_rn(sign, mag));
    }
    __syncthreads();
    const float gate = s_gate;

    // Exact RMSNorm of gated = value * gate using conv_order.
    float gsum = 0.0f;
    if (tid < conv_order.block) {
      if (conv_order.vec) {
        const auto* v4 = reinterpret_cast<const float4*>(vr);
        const int n4 = width / 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = tid + (k * conv_order.block);
          if (k < conv_order.vpt && i < n4) {
            const float4 vv = v4[i];
            const float4 gv = make_float4(__fmul_rn(vv.x, gate), __fmul_rn(vv.y, gate),
                                          __fmul_rn(vv.z, gate), __fmul_rn(vv.w, gate));
            gsum = RmsNormAdd4(gsum, gv);
          }
        }
      } else {
        for (int c = tid; c < width; c += conv_order.block) {
          const float gv = __fmul_rn(vr[c], gate);
          gsum += gv * gv;
        }
      }
    }
    gsum = WarpSum(gsum);
    if (tid % 32 == 0) {
      shared[tid / 32] = gsum;
    }
    __syncthreads();
    gsum = WarpSum(shared[tid % 32]);
    __syncthreads();
    const float sc = RmsNormScale(gsum, width, eps, conv_order);

#pragma unroll
    for (int e = 0; e < kMaxE; ++e) {
      const int c = tid + (e * kNormThreads);
      if (c < width) {
        const float gv = __fmul_rn(vr[c], gate);
        gated_reg[r][e] = gv;
        norm_reg[r][e] = __fmul_rn(__fmul_rn(sc, gv), nc[c]);
      }
    }
  }

  ggml_cuda_pdl_lc();

  const int hist = (conv - 1) * dil;
  float* hist_base = PickPleOwner(hists, owner);

#pragma unroll
  for (int e = 0; e < kMaxE; ++e) {
    const int c = tid + (e * kNormThreads);
    if (c >= width) continue;
    const std::int64_t ch = (static_cast<std::int64_t>(h) * width) + c;
    float* hp = hist > 0 ? (hist_base + (ch * hist)) : nullptr;
    const float* cw = conv_w + (ch * conv);

    if (conv == 4 && dil == 1) {
      const float h0 = hp[0];
      const float h1 = hp[1];
      const float h2 = hp[2];
      const float w0 = cw[0];
      const float w1 = cw[1];
      const float w2 = cw[2];
      const float w3 = cw[3];

#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        float v0 = h0;
        if constexpr (kRows > 3) {
          if (r == 3) v0 = norm_reg[0][e];
        }
        if (r == 1) v0 = h1;
        if (r == 2) v0 = h2;

        float v1 = h1;
        if (r == 1) v1 = h2;
        if constexpr (kRows > 2) {
          if (r == 2) v1 = norm_reg[0][e];
        }
        if constexpr (kRows > 3) {
          if (r == 3) v1 = norm_reg[1][e];
        }

        float v2 = h2;
        if constexpr (kRows > 1) {
          if (r == 1) v2 = norm_reg[0][e];
        }
        if constexpr (kRows > 2) {
          if (r == 2) v2 = norm_reg[1][e];
        }
        if constexpr (kRows > 3) {
          if (r == 3) v2 = norm_reg[2][e];
        }

        const float v3 = norm_reg[r][e];
        float sum = __fmul_rn(v0, w0);
        sum = sum + __fmul_rn(v1, w1);
        sum = sum + __fmul_rn(v2, w2);
        sum = sum + __fmul_rn(v3, w3);
        const float conv_silu = Silu(sum);
        const std::int64_t out_idx = ((first_row + r) * hw) + ch;
        out_residual[out_idx] = __fadd_rn(residual[out_idx], __fadd_rn(gated_reg[r][e], conv_silu));
      }

      if constexpr (kRows >= 3) {
        hp[0] = norm_reg[kRows - 3][e];
        hp[1] = norm_reg[kRows - 2][e];
        hp[2] = norm_reg[kRows - 1][e];
      } else if constexpr (kRows == 2) {
        hp[0] = h2;
        hp[1] = norm_reg[0][e];
        hp[2] = norm_reg[1][e];
      } else {
        hp[0] = h1;
        hp[1] = h2;
        hp[2] = norm_reg[0][e];
      }
    } else {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        float sum = 0.0f;
        for (int k = 0; k < conv; ++k) {
          const int start = hist - ((conv - 1 - k) * dil);
          const int pos = start + r;
          const float val = pos < hist ? hp[pos] : PickPleNorm(norm_reg, pos - hist, e);
          const float term = __fmul_rn(val, cw[k]);
          sum = (k == 0) ? term : (sum + term);
        }
        const float conv_silu = Silu(sum);
        const std::int64_t out_idx = ((first_row + r) * hw) + ch;
        out_residual[out_idx] = __fadd_rn(residual[out_idx], __fadd_rn(gated_reg[r][e], conv_silu));
      }

      if (hist > 0) {
        if (kRows >= hist) {
          for (int j = 0; j < hist; ++j) {
            hp[j] = PickPleNorm(norm_reg, (kRows - hist) + j, e);
          }
        } else {
          const int keep = hist - kRows;
          for (int j = 0; j < keep; ++j) {
            hp[j] = hp[j + kRows];
          }
#pragma unroll
          for (int j = 0; j < kRows; ++j) {
            hp[keep + j] = norm_reg[j][e];
          }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads)
    PleConvResidualKernel(const float* __restrict__ residual, const float* __restrict__ value,
                          const float* __restrict__ normalized, const float* __restrict__ gate_in,
                          const float* __restrict__ conv_w, PleHistPtrs hists,
                          float* __restrict__ out_residual, int width, int hc, std::int64_t rows,
                          int n_per_owner, int conv, int dil) {
  const std::int64_t hw = static_cast<std::int64_t>(width) * hc;
  const std::int64_t total = hw * rows;
  const std::int64_t idx = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (idx >= total) return;
  const std::int64_t t = idx / hw;
  const std::int64_t ch = idx % hw;
  const int h = static_cast<int>(ch / width);
  const int c = static_cast<int>(ch % width);
  const int owner = static_cast<int>(t / n_per_owner);
  const int r = static_cast<int>(t % n_per_owner);
  const std::int64_t first_row = static_cast<std::int64_t>(owner) * n_per_owner;
  const int hist = (conv - 1) * dil;
  const float* hp = hists.p[owner] + (ch * hist);
  const float* cw = conv_w + (ch * conv);

  float sum = 0.0f;
  for (int k = 0; k < conv; ++k) {
    const int start = hist - ((conv - 1 - k) * dil);
    const int pos = start + r;
    const float val = pos < hist ? hp[pos] : normalized[((first_row + (pos - hist)) * hw) + ch];
    const float term = __fmul_rn(val, cw[k]);
    sum = (k == 0) ? term : (sum + term);
  }
  const float conv_silu = Silu(sum);
  const float gated = __fmul_rn(value[(t * width) + c], gate_in[(t * hc) + h]);
  out_residual[idx] = __fadd_rn(residual[idx], __fadd_rn(gated, conv_silu));
}

__global__ void __launch_bounds__(kThreads)
    PleHistoryUpdateKernel(const float* __restrict__ normalized, PleHistPtrs hists, std::int64_t hw,
                           int owners, int n_per_owner, int hist) {
  const std::int64_t idx = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::int64_t total = hw * owners;
  if (idx >= total) return;
  const int owner = static_cast<int>(idx / hw);
  const std::int64_t ch = idx % hw;
  const std::int64_t first_row = static_cast<std::int64_t>(owner) * n_per_owner;
  float* hp = hists.p[owner] + (ch * hist);
  if (n_per_owner >= hist) {
    const std::int64_t base_row = first_row + (n_per_owner - hist);
    for (int j = 0; j < hist; ++j) {
      hp[j] = normalized[((base_row + j) * hw) + ch];
    }
  } else {
    // Shift in place without racing: each thread owns one channel exclusively.
    const int keep = hist - n_per_owner;
    for (int j = 0; j < keep; ++j) {
      hp[j] = hp[j + n_per_owner];
    }
    for (int j = 0; j < n_per_owner; ++j) {
      hp[keep + j] = normalized[((first_row + j) * hw) + ch];
    }
  }
}


template <bool kWriteMul, int kThreads, int kCastKind = 1>
__global__ void __launch_bounds__(kThreads)
    RmsNormMulBf16VecKernel(const float* __restrict__ x, const float* __restrict__ weight,
                            float* __restrict__ dst, void* __restrict__ cast_dst, int width,
                            std::int64_t x_row, float eps, RmsNormOrder order) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const auto* x4 = reinterpret_cast<const float4*>(x + (row * x_row));
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* out4 = reinterpret_cast<float4*>(dst + (row * width));
  auto* c4 = reinterpret_cast<uint2*>(static_cast<std::uint16_t*>(cast_dst) + (row * width));
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = width >> 2;
  float4 xv[4];
  float tmp = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order.vpt && i < n4) {
      xv[k] = x4[i];
      tmp = RmsNormAdd4(tmp, xv[k]);
    }
  }
  tmp = WarpSum(tmp);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp;
  __syncthreads();
  const float sum = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale = RmsNormScale(sum, width, eps, order);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order.vpt && i < n4) {
      const float4 w = w4[i];
      const float4 v = make_float4(scale * xv[k].x * w.x, scale * xv[k].y * w.y,
                                   scale * xv[k].z * w.z, scale * xv[k].w * w.w);
      if constexpr (kWriteMul) out4[i] = v;
      if constexpr (kCastKind == 1) c4[i] = ToBf16x4(v);
      if constexpr (kCastKind == 2) c4[i] = ToF16x4(v);
    }
  }
}

template <bool kWriteMul, int kCastKind = 1>
__global__ void __launch_bounds__(kNormThreads)
    RmsNormMulBf16ScalarKernel(const float* __restrict__ x, const float* __restrict__ weight,
                               float* __restrict__ dst, void* __restrict__ cast_dst, int width,
                               std::int64_t x_row, float eps, RmsNormOrder order) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const float* xr = x + (row * x_row);
  float* out = dst + (row * width);
  auto* bfr = kCastKind == 1 ? (static_cast<nv_bfloat16*>(cast_dst) + (row * width)) : nullptr;
  auto* f16r = kCastKind == 2 ? (static_cast<__half*>(cast_dst) + (row * width)) : nullptr;
  const float scale = RowScale(xr, width, eps, shared, order);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    const float v = scale * xr[c] * weight[c];
    if constexpr (kWriteMul) out[c] = v;
    if constexpr (kCastKind == 1) bfr[c] = __float2bfloat16(v);
    if constexpr (kCastKind == 2) f16r[c] = __float2half(v);
  }
}

template <bool kWriteMul, int kThreads, int kCastKind = 1>
__global__ void __launch_bounds__(kThreads)
    AddRmsNormMulBf16VecKernel(const float* a, const float* b, const float* weight, float* add_dst,
                               float* mul_dst, void* __restrict__ cast_dst, int width,
                               std::int64_t a_row, std::int64_t b_row, float eps,
                               RmsNormOrder order) {
#if __CUDA_ARCH__ >= 900
  if constexpr (kCastKind == 0) cudaGridDependencySynchronize();
#endif
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const auto* a4 = reinterpret_cast<const float4*>(a + (row * a_row));
  const auto* b4 = reinterpret_cast<const float4*>(b + (row * b_row));
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* h4 = reinterpret_cast<float4*>(add_dst + (row * width));
  auto* m4 = reinterpret_cast<float4*>(mul_dst + (row * width));
  auto* c4 = kCastKind != 0
                 ? reinterpret_cast<uint2*>(static_cast<std::uint16_t*>(cast_dst) + (row * width))
                 : nullptr;
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = width >> 2;
  float4 hv[4];
  float tmp = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order.vpt && i < n4) {
      const float4 av = a4[i];
      const float4 bv = b4[i];
      hv[k] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
      h4[i] = hv[k];
      tmp = RmsNormAdd4(tmp, hv[k]);
    }
  }
  tmp = WarpSum(tmp);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp;
  __syncthreads();
  const float sum = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale = RmsNormScale(sum, width, eps, order);
#if __CUDA_ARCH__ >= 900
  if constexpr (kCastKind == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order.vpt && i < n4) {
      const float4 w = w4[i];
      const float4 v = make_float4(scale * hv[k].x * w.x, scale * hv[k].y * w.y,
                                   scale * hv[k].z * w.z, scale * hv[k].w * w.w);
      if constexpr (kWriteMul) m4[i] = v;
      if constexpr (kCastKind == 1) c4[i] = ToBf16x4(v);
      if constexpr (kCastKind == 2) c4[i] = ToF16x4(v);
    }
  }
}

// Fast 256-thread single-pass register-cached PDL RMSNorm (+ optional weight
// mul + optional BF16/F16 cast epilogue) for packed 16-byte-aligned F32 rows
// of width 4..8192 (1 <= kVpt <= 8 float4s per thread). Uses 8-warp static-SMEM
// reduction and coherent loads (RE-069 PDL safety); preloads static weights
// before ggml_cuda_pdl_sync() so weight fetch latency overlaps the prior kernel
// / reduction; bit-exact across any batch size.
template <bool kHasWeight, int kVpt, bool kWriteMul = true, int kCastKind = 0>
__global__ void __launch_bounds__(256)
    RmsNormVec256Kernel(const float* x, const float* weight, float* dst, void* cast_dst, int width,
                        std::int64_t x_row, float eps, bool preload_weight) {
  ggml_cuda_pdl_lc();
  __shared__ float s_sum[8];
  const std::int64_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = width >> 2;
  const auto* x4 = reinterpret_cast<const float4*>(x + (row * x_row));
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* dst4 = kWriteMul ? reinterpret_cast<float4*>(dst + (row * width)) : nullptr;
  auto* c4 = kCastKind != 0
                 ? reinterpret_cast<uint2*>(static_cast<std::uint16_t*>(cast_dst) + (row * width))
                 : nullptr;

  if constexpr (kHasWeight) {
    if (preload_weight && (tid & 7) == 0) {
#pragma unroll
      for (int k = 0; k < kVpt; ++k) {
        const int i = tid + (k * 256);
        if (i < n4) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(w4 + i));
        }
      }
    }
  } else {
    (void)preload_weight;
  }

  ggml_cuda_pdl_sync();

  float4 wv[kHasWeight ? kVpt : 1];
  float4 xv[kVpt];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kVpt; ++k) {
    const int i = tid + (k * 256);
    if (i < n4) {
      const float4 v = x4[i];
      xv[k] = v;
      if constexpr (kHasWeight) {
        wv[k] = w4[i];
      }
      ss = RmsNormAdd4(ss, v);
    }
  }

  ss = WarpSum(ss);
  const int lane = tid & 31;
  if (lane == 0) {
    s_sum[tid >> 5] = ss;
  }
  __syncthreads();

  float total = s_sum[lane & 7];
#pragma unroll
  for (int offset = 4; offset >= 1; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  const float scale = RmsNormScale(total, width, eps, RmsNormOrder{256, kVpt, true});

#pragma unroll
  for (int k = 0; k < kVpt; ++k) {
    const int i = tid + (k * 256);
    if (i < n4) {
      float4 out;
      if constexpr (kHasWeight) {
        const float4 w = wv[k];
        out = make_float4((scale * xv[k].x) * w.x, (scale * xv[k].y) * w.y, (scale * xv[k].z) * w.z,
                          (scale * xv[k].w) * w.w);
      } else {
        out = make_float4(scale * xv[k].x, scale * xv[k].y, scale * xv[k].z, scale * xv[k].w);
      }
      if constexpr (kWriteMul) dst4[i] = out;
      if constexpr (kCastKind == 1) c4[i] = ToBf16x4(out);
      if constexpr (kCastKind == 2) c4[i] = ToF16x4(out);
    }
  }
}

// Fast 256-thread single-pass register-cached PDL Add + RMSNorm + Mul
// (+ optional BF16/F16 cast epilogue) for 16-byte-aligned F32 rows of width
// 4..8192 (1 <= kVpt <= 8). Preloads static weights before ggml_cuda_pdl_sync()
// so weight fetch latency overlaps the prior kernel / reduction.
template <int kVpt, bool kWriteMul = true, int kCastKind = 0>
__global__ void __launch_bounds__(256)
    AddRmsNormMulVec256Kernel(const float* a, const float* b, const float* weight, float* add_dst,
                              float* mul_dst, void* cast_dst, int width, std::int64_t a_row,
                              std::int64_t b_row, float eps, bool preload_weight) {
  ggml_cuda_pdl_lc();
  __shared__ float s_sum[8];
  const std::int64_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = width >> 2;
  const auto* a4 = reinterpret_cast<const float4*>(a + (row * a_row));
  const auto* b4 = reinterpret_cast<const float4*>(b + (row * b_row));
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* h4 = reinterpret_cast<float4*>(add_dst + (row * width));
  auto* m4 = kWriteMul ? reinterpret_cast<float4*>(mul_dst + (row * width)) : nullptr;
  auto* c4 = kCastKind != 0
                 ? reinterpret_cast<uint2*>(static_cast<std::uint16_t*>(cast_dst) + (row * width))
                 : nullptr;

  if (preload_weight && (tid & 7) == 0) {
#pragma unroll
    for (int k = 0; k < kVpt; ++k) {
      const int i = tid + (k * 256);
      if (i < n4) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w4 + i));
      }
    }
  }

  ggml_cuda_pdl_sync();

  float4 wv[kVpt];
  float4 hv[kVpt];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kVpt; ++k) {
    const int i = tid + (k * 256);
    if (i < n4) {
      const float4 av = a4[i];
      const float4 bv = b4[i];
      wv[k] = w4[i];
      const float4 h = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
      hv[k] = h;
      h4[i] = h;
      ss = RmsNormAdd4(ss, h);
    }
  }

  ss = WarpSum(ss);
  const int lane = tid & 31;
  if (lane == 0) {
    s_sum[tid >> 5] = ss;
  }
  __syncthreads();

  float total = s_sum[lane & 7];
#pragma unroll
  for (int offset = 4; offset >= 1; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  const float scale = RmsNormScale(total, width, eps, RmsNormOrder{256, kVpt, true});

#pragma unroll
  for (int k = 0; k < kVpt; ++k) {
    const int i = tid + (k * 256);
    if (i < n4) {
      const float4 w = wv[k];
      const float4 out = make_float4((scale * hv[k].x) * w.x, (scale * hv[k].y) * w.y,
                                     (scale * hv[k].z) * w.z, (scale * hv[k].w) * w.w);
      if constexpr (kWriteMul) m4[i] = out;
      if constexpr (kCastKind == 1) c4[i] = ToBf16x4(out);
      if constexpr (kCastKind == 2) c4[i] = ToF16x4(out);
    }
  }
}

template <bool kWriteMul, int kCastKind = 1>
__global__ void __launch_bounds__(kNormThreads)
    AddRmsNormMulBf16ScalarKernel(const float* a, const float* b, const float* __restrict__ weight,
                                  float* add_dst, float* mul_dst, void* __restrict__ cast_dst,
                                  int width, std::int64_t a_row, std::int64_t b_row, float eps,
                                  RmsNormOrder order) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const float* ar = a + (row * a_row);
  const float* br = b + (row * b_row);
  float* hr = add_dst + (row * width);
  float* mr = mul_dst + (row * width);
  nv_bfloat16* bfr =
      kCastKind == 1 ? (static_cast<nv_bfloat16*>(cast_dst) + (row * width)) : nullptr;
  __half* f16r = kCastKind == 2 ? (static_cast<__half*>(cast_dst) + (row * width)) : nullptr;
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    hr[c] = ar[c] + br[c];
  }
  __syncthreads();
  const float scale = RowScale(hr, width, eps, shared, order);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    const float v = scale * hr[c] * weight[c];
    if constexpr (kWriteMul) mr[c] = v;
    if constexpr (kCastKind == 1) bfr[c] = __float2bfloat16(v);
    if constexpr (kCastKind == 2) f16r[c] = __float2half(v);
  }
}

// llmp.rms_norm_scale_mul_bf16: GGML's exact RMS reduction order times
// `extra_scale` and `weight`, directly into RN BF16 without writing dead F32
// intermediates.
__global__ void __launch_bounds__(kNormThreads)
    RmsNormScaleMulBf16Kernel(const float* __restrict__ x, const float* __restrict__ weight,
                              nv_bfloat16* __restrict__ dst, int width, std::int64_t x_row,
                              float eps, float extra_scale, RmsNormOrder order) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const float* xr = x + (row * x_row);
  nv_bfloat16* out = dst + (row * width);
  const float scale = RowScale(xr, width, eps, shared, order);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    out[c] = __float2bfloat16(((scale * xr[c]) * extra_scale) * weight[c]);
  }
}
// Vectorized HC mix (float4 loads/stores, optional compact BF16 residual input).

}  // namespace

std::expected<void, KernelFailure> RunPleMix(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckPleMix(node); !checked) {
    return checked;
  }
  const int nsm = ggml_cuda_info().devices[launch.device()].nsm;
  return launch.Run(base::Bytes(0), [node, nsm](ggml_backend_cuda_context& context) {
    const int width = static_cast<int>(LlmpOpInt(node, 0));
    const int hc = static_cast<int>(LlmpOpInt(node, 1));
    const std::int64_t rows = LlmpOpInt(node, 2);
    const int conv = static_cast<int>(LlmpOpInt(node, 3));
    const int dil = static_cast<int>(LlmpOpInt(node, 4));
    const int owners = static_cast<int>(LlmpOpInt(node, 5));
    const float eps = LlmpOpFloat(node, 6);
    const int n_per_owner = static_cast<int>(rows / owners);
    const int hist = (conv - 1) * dil;
    const std::int64_t hw = static_cast<std::int64_t>(width) * hc;
    const PleMixLayout layout{.width = width, .hc = hc, .rows = rows};
    auto* blob = static_cast<std::uint8_t*>(node->data);
    auto* out_residual = reinterpret_cast<float*>(blob + PleMixLayout::residual());
    auto* normalized = reinterpret_cast<float*>(blob + layout.normalized());
    auto* gate_buf = reinterpret_cast<float*>(blob + layout.gate());
    const auto* residual = static_cast<const float*>(node->src[0]->data);
    const auto* key_raw = static_cast<const float*>(node->src[1]->data);
    const auto* value = static_cast<const float*>(node->src[2]->data);
    const auto* norm_key = static_cast<const float*>(node->src[3]->data);
    const auto* norm_query = static_cast<const float*>(node->src[4]->data);
    const auto* norm_conv = static_cast<const float*>(node->src[5]->data);
    const auto* conv_w = static_cast<const float*>(node->src[6]->data);
    PleHistPtrs hists{};
    for (int o = 0; o < owners; ++o) {
      hists.p[o] = static_cast<float*>(node->src[7 + o]->data);
    }
    const bool key_aligned =
        (reinterpret_cast<std::uintptr_t>(key_raw) & 15U) == 0 && (width % 4 == 0);
    const bool query_aligned =
        (reinterpret_cast<std::uintptr_t>(residual) & 15U) == 0 && (width % 4 == 0);
    const bool conv_aligned =
        (reinterpret_cast<std::uintptr_t>(value) & 15U) == 0 && (width % 4 == 0);
    const RmsNormOrder key_order = RmsNormOrderOf(width, key_aligned);
    const RmsNormOrder query_order = RmsNormOrderOf(width, query_aligned);
    const RmsNormOrder conv_order = RmsNormOrderOf(width, conv_aligned);
    const std::int64_t nrows = static_cast<std::int64_t>(hc) * rows;
    const int sum_block = (nrows / nsm) < 2 ? 512 : (width < 1024 ? 32 : 128);
    const float inv_sqrt_w = 1.0f / std::sqrt(static_cast<float>(width));
    cudaStream_t s = context.stream();
    if (n_per_owner >= 1 && n_per_owner <= 4 && width <= 4 * kNormThreads) {
      const ggml_cuda_kernel_launch_params params(
          dim3(static_cast<unsigned>(owners), static_cast<unsigned>(hc)), dim3(kNormThreads), 0, s);
      const auto launch_fused = [&]<int kRows, int kMaxE>() {
        ggml_cuda_kernel_launch(PleMixFusedDecodeKernel<kRows, kMaxE>, params, residual, key_raw,
                                value, norm_key, norm_query, norm_conv, conv_w, hists, out_residual,
                                width, hc, conv, dil, eps, inv_sqrt_w, key_order, query_order,
                                conv_order, sum_block);
      };
      const auto dispatch_e = [&]<int kRows>() {
        if (width <= kNormThreads) {
          launch_fused.template operator()<kRows, 1>();
        } else if (width <= 2 * kNormThreads) {
          launch_fused.template operator()<kRows, 2>();
        } else if (width <= 3 * kNormThreads) {
          launch_fused.template operator()<kRows, 3>();
        } else {
          launch_fused.template operator()<kRows, 4>();
        }
      };
      if (n_per_owner == 1) {
        dispatch_e.template operator()<1>();
      } else if (n_per_owner == 2) {
        dispatch_e.template operator()<2>();
      } else if (n_per_owner == 3) {
        dispatch_e.template operator()<3>();
      } else {
        dispatch_e.template operator()<4>();
      }
      return;
    }
    PleNormGateKernel<<<static_cast<unsigned>(nrows), kNormThreads, 0, s>>>(
        residual, key_raw, value, norm_key, norm_query, norm_conv, normalized, gate_buf, width, hc,
        eps, inv_sqrt_w, key_order, query_order, conv_order, sum_block);
    PleConvResidualKernel<<<Blocks(hw * rows, kThreads), kThreads, 0, s>>>(
        residual, value, normalized, gate_buf, conv_w, hists, out_residual, width, hc, rows,
        n_per_owner, conv, dil);
    if (hist > 0) {
      PleHistoryUpdateKernel<<<Blocks(hw * owners, kThreads), kThreads, 0, s>>>(
          normalized, hists, hw, owners, n_per_owner, hist);
    }
  });
}

namespace {
template <bool kHasWeight, bool kWriteMul = true, int kCastKind = 0>
bool LaunchRmsNormVec256(ggml_backend_cuda_context& ctx, const float* x, const float* weight,
                         float* dst, void* cast_dst, unsigned grid, int width, std::int64_t x_row,
                         float eps, bool preload_weight) {
  const ggml_cuda_kernel_launch_params lp(dim3(grid), dim3(256), 0, ctx.stream());
  const int vpt = ((width >> 2) + 255) >> 8;
  switch (vpt) {
    case 1:
      ggml_cuda_kernel_launch(RmsNormVec256Kernel<kHasWeight, 1, kWriteMul, kCastKind>, lp, x,
                              weight, dst, cast_dst, width, x_row, eps, preload_weight);
      return true;
    case 2:
      ggml_cuda_kernel_launch(RmsNormVec256Kernel<kHasWeight, 2, kWriteMul, kCastKind>, lp, x,
                              weight, dst, cast_dst, width, x_row, eps, preload_weight);
      return true;
    case 3:
      ggml_cuda_kernel_launch(RmsNormVec256Kernel<kHasWeight, 3, kWriteMul, kCastKind>, lp, x,
                              weight, dst, cast_dst, width, x_row, eps, preload_weight);
      return true;
    case 4:
      ggml_cuda_kernel_launch(RmsNormVec256Kernel<kHasWeight, 4, kWriteMul, kCastKind>, lp, x,
                              weight, dst, cast_dst, width, x_row, eps, preload_weight);
      return true;
    case 5:
      ggml_cuda_kernel_launch(RmsNormVec256Kernel<kHasWeight, 5, kWriteMul, kCastKind>, lp, x,
                              weight, dst, cast_dst, width, x_row, eps, preload_weight);
      return true;
    case 6:
      ggml_cuda_kernel_launch(RmsNormVec256Kernel<kHasWeight, 6, kWriteMul, kCastKind>, lp, x,
                              weight, dst, cast_dst, width, x_row, eps, preload_weight);
      return true;
    case 7:
      ggml_cuda_kernel_launch(RmsNormVec256Kernel<kHasWeight, 7, kWriteMul, kCastKind>, lp, x,
                              weight, dst, cast_dst, width, x_row, eps, preload_weight);
      return true;
    case 8:
      ggml_cuda_kernel_launch(RmsNormVec256Kernel<kHasWeight, 8, kWriteMul, kCastKind>, lp, x,
                              weight, dst, cast_dst, width, x_row, eps, preload_weight);
      return true;
    default:
      return false;
  }
}

template <bool kWriteMul = true, int kCastKind = 0>
bool LaunchAddRmsNormMulVec256(ggml_backend_cuda_context& ctx, const float* a, const float* b,
                               const float* weight, float* add_dst, float* mul_dst, void* cast_dst,
                               unsigned grid, int width, std::int64_t a_row, std::int64_t b_row,
                               float eps, bool preload_weight) {
  const ggml_cuda_kernel_launch_params lp(dim3(grid), dim3(256), 0, ctx.stream());
  const int vpt = ((width >> 2) + 255) >> 8;
  switch (vpt) {
    case 1:
      ggml_cuda_kernel_launch(AddRmsNormMulVec256Kernel<1, kWriteMul, kCastKind>, lp, a, b, weight,
                              add_dst, mul_dst, cast_dst, width, a_row, b_row, eps, preload_weight);
      return true;
    case 2:
      ggml_cuda_kernel_launch(AddRmsNormMulVec256Kernel<2, kWriteMul, kCastKind>, lp, a, b, weight,
                              add_dst, mul_dst, cast_dst, width, a_row, b_row, eps, preload_weight);
      return true;
    case 3:
      ggml_cuda_kernel_launch(AddRmsNormMulVec256Kernel<3, kWriteMul, kCastKind>, lp, a, b, weight,
                              add_dst, mul_dst, cast_dst, width, a_row, b_row, eps, preload_weight);
      return true;
    case 4:
      ggml_cuda_kernel_launch(AddRmsNormMulVec256Kernel<4, kWriteMul, kCastKind>, lp, a, b, weight,
                              add_dst, mul_dst, cast_dst, width, a_row, b_row, eps, preload_weight);
      return true;
    case 5:
      ggml_cuda_kernel_launch(AddRmsNormMulVec256Kernel<5, kWriteMul, kCastKind>, lp, a, b, weight,
                              add_dst, mul_dst, cast_dst, width, a_row, b_row, eps, preload_weight);
      return true;
    case 6:
      ggml_cuda_kernel_launch(AddRmsNormMulVec256Kernel<6, kWriteMul, kCastKind>, lp, a, b, weight,
                              add_dst, mul_dst, cast_dst, width, a_row, b_row, eps, preload_weight);
      return true;
    case 7:
      ggml_cuda_kernel_launch(AddRmsNormMulVec256Kernel<7, kWriteMul, kCastKind>, lp, a, b, weight,
                              add_dst, mul_dst, cast_dst, width, a_row, b_row, eps, preload_weight);
      return true;
    case 8:
      ggml_cuda_kernel_launch(AddRmsNormMulVec256Kernel<8, kWriteMul, kCastKind>, lp, a, b, weight,
                              add_dst, mul_dst, cast_dst, width, a_row, b_row, eps, preload_weight);
      return true;
    default:
      return false;
  }
}

template <int kCastKind>
void DispatchRmsNormMulCast(ggml_backend_cuda_context& ctx, const ggml_tensor* x,
                            const ggml_tensor* weight, ggml_tensor* mul, void* cast_dst, float eps,
                            bool write_mul, bool use_vec256) {
  const bool mul_aligned = !write_mul || (reinterpret_cast<std::uintptr_t>(mul->data) & 15U) == 0;
  const bool aligned =
      detail::AlignedEverywhere(x, 16) && detail::AlignedEverywhere(weight, 16) && mul_aligned;
  const bool cast_aligned = (reinterpret_cast<std::uintptr_t>(cast_dst) & 7U) == 0;
  const auto grid = static_cast<unsigned>(x->ne[1]);
  const auto width = static_cast<int>(x->ne[0]);
  const auto x_row = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
  const auto* xp = static_cast<const float*>(x->data);
  const auto* wp = static_cast<const float*>(weight->data);
  auto* mp = static_cast<float*>(mul->data);
  const bool preload_weight = weight->op == GGML_OP_NONE && weight->view_src == nullptr &&
                              (weight->flags & GGML_TENSOR_FLAG_INPUT) == 0;
  const RmsNormOrder order = RmsNormOrderOf(x->ne[0], aligned);
  const bool vec_ok = order.vec && order.vpt <= 4 && (width & 3) == 0 && cast_aligned;
  const auto go = [&]<bool kWrite>() {
    if (use_vec256 && aligned && cast_aligned && (width & 3) == 0 && width <= 8192) {
      if (LaunchRmsNormVec256<true, kWrite, kCastKind>(ctx, xp, wp, mp, cast_dst, grid, width,
                                                       x_row, eps, preload_weight)) {
        return;
      }
    }
    if (vec_ok) {
      auto launch_vec = [&]<int kThreads>() {
        RmsNormMulBf16VecKernel<kWrite, kThreads, kCastKind>
            <<<grid, kThreads, 0, ctx.stream()>>>(xp, wp, mp, cast_dst, width, x_row, eps, order);
      };
      if (order.block == 32) {
        launch_vec.template operator()<32>();
        return;
      }
      if (order.block == 128) {
        launch_vec.template operator()<128>();
        return;
      }
      if (order.block == 256) {
        launch_vec.template operator()<256>();
        return;
      }
      if (order.block == 512) {
        launch_vec.template operator()<512>();
        return;
      }
      launch_vec.template operator()<kNormThreads>();
      return;
    }
    RmsNormMulBf16ScalarKernel<kWrite, kCastKind>
        <<<grid, kNormThreads, 0, ctx.stream()>>>(xp, wp, mp, cast_dst, width, x_row, eps, order);
  };
  if (write_mul) {
    go.template operator()<true>();
  } else {
    go.template operator()<false>();
  }
}

template <int kCastKind>
void DispatchAddRmsNormMulCast(ggml_backend_cuda_context& ctx, ggml_tensor* add,
                               const ggml_tensor* norm, ggml_tensor* mul, void* cast_dst,
                               bool write_mul) {
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  const bool mul_aligned = !write_mul || (reinterpret_cast<std::uintptr_t>(mul->data) & 15U) == 0;
  const bool norm_aligned =
      detail::AlignedEverywhere(add, 16) && detail::AlignedEverywhere(weight, 16) && mul_aligned;
  const bool cast_aligned = (reinterpret_cast<std::uintptr_t>(cast_dst) & 7U) == 0;
  const RmsNormOrder order = RmsNormOrderOf(add->ne[0], norm_aligned);
  const bool ab_aligned = detail::AlignedEverywhere(a, 16) && detail::AlignedEverywhere(b, 16);
  const bool vec_ok =
      order.vec && order.vpt <= 4 && (add->ne[0] & 3) == 0 && ab_aligned && cast_aligned;
  const auto grid = static_cast<unsigned>(norm->ne[1]);
  const auto width = static_cast<int>(norm->ne[0]);
  const auto a_row = (add->ne[2] > 1 || add->ne[3] > 1)
                         ? static_cast<std::int64_t>(norm->ne[0])
                         : static_cast<std::int64_t>(a->nb[1] / sizeof(float));
  const auto b_row = (add->ne[2] > 1 || add->ne[3] > 1)
                         ? static_cast<std::int64_t>(norm->ne[0])
                         : static_cast<std::int64_t>(b->nb[1] / sizeof(float));
  const auto* ap = static_cast<const float*>(a->data);
  const auto* bp = static_cast<const float*>(b->data);
  const auto* wp = static_cast<const float*>(weight->data);
  auto* hp = static_cast<float*>(add->data);
  auto* mp = static_cast<float*>(mul->data);
  const float eps = NormEps(norm);
  const bool preload_weight = weight->op == GGML_OP_NONE && weight->view_src == nullptr &&
                              (weight->flags & GGML_TENSOR_FLAG_INPUT) == 0;
  const auto go = [&]<bool kWrite>() {
    if (norm_aligned && ab_aligned && cast_aligned && (width & 3) == 0 && width <= 8192) {
      if (LaunchAddRmsNormMulVec256<kWrite, kCastKind>(ctx, ap, bp, wp, hp, mp, cast_dst, grid,
                                                       width, a_row, b_row, eps, preload_weight)) {
        return;
      }
    }
    if (vec_ok) {
      auto launch_vec = [&]<int kThreads>() {
        AddRmsNormMulBf16VecKernel<kWrite, kThreads, kCastKind>
            <<<grid, kThreads, 0, ctx.stream()>>>(ap, bp, wp, hp, mp, cast_dst, width, a_row, b_row,
                                                  eps, order);
      };
      if (order.block == 32) {
        launch_vec.template operator()<32>();
        return;
      }
      if (order.block == 128) {
        launch_vec.template operator()<128>();
        return;
      }
      if (order.block == 256) {
        launch_vec.template operator()<256>();
        return;
      }
      if (order.block == 512) {
        launch_vec.template operator()<512>();
        return;
      }
      launch_vec.template operator()<kNormThreads>();
      return;
    }
    AddRmsNormMulBf16ScalarKernel<kWrite, kCastKind><<<grid, kNormThreads, 0, ctx.stream()>>>(
        ap, bp, wp, hp, mp, cast_dst, width, a_row, b_row, eps, order);
  };
  if (write_mul) {
    go.template operator()<true>();
  } else {
    go.template operator()<false>();
  }
}
}  // namespace

std::expected<void, KernelFailure> RunRmsNormMulF16(LaunchContext& launch, ggml_tensor* norm,
                                                    ggml_tensor* mul, ggml_tensor* copy,
                                                    bool write_mul) {
  if (auto checked = CheckRmsNormMulF16(norm, mul, copy); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm, mul, copy, write_mul](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* x = norm->src[0];
    const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    // Preserve exact RmsNormOrderOf reduction when write_mul=true (F32 rows
    // match ggml.rms_norm_mul.fused bit-for-bit); use 256-thread PDL Vec256
    // when eliding the dead F32 mul output.
    DispatchRmsNormMulCast<2>(ctx, x, weight, mul, copy->src[1]->data, NormEps(norm), write_mul,
                              /*use_vec256=*/!write_mul);
  });
}

std::expected<void, KernelFailure> RunRmsNormMulBf16(LaunchContext& launch, ggml_tensor* norm,
                                                     ggml_tensor* mul, ggml_tensor* bf16,
                                                     bool write_mul) {
  if (auto checked = CheckRmsNormMulBf16(norm, mul, bf16); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm, mul, bf16, write_mul](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* x = norm->src[0];
    const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    DispatchRmsNormMulCast<1>(ctx, x, weight, mul, bf16->data, NormEps(norm), write_mul,
                              /*use_vec256=*/true);
  });
}

__global__ void __launch_bounds__(256)
    AddSoftplusMulKernel(const float* a, const float* b, const float* c, float* dst,
                         std::uint32_t ne0, bool b_bcast, bool c_bcast, std::uint32_t n) {
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const std::uint32_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (idx < n) {
    const std::uint32_t col = idx % ne0;
    const float s = a[idx] + b[b_bcast ? col : idx];
    const float sp = (s > 20.0f) ? s : log1pf(expf(s));
    dst[idx] = sp * c[c_bcast ? col : idx];
  }
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

std::expected<void, KernelFailure> RunAddSoftplusMul(LaunchContext& launch, ggml_tensor* add,
                                                     ggml_tensor* sp, ggml_tensor* mul) {
  if (auto checked = CheckAddSoftplusMul(add, sp, mul); !checked) return checked;
  return launch.Run(base::Bytes(0), [add, sp, mul](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* a = add->src[0];
    const ggml_tensor* b = add->src[1];
    const ggml_tensor* c = mul->src[0] == sp ? mul->src[1] : mul->src[0];
    const auto n = static_cast<std::uint32_t>(ggml_nelements(mul));
    const auto ne0 = static_cast<std::uint32_t>(mul->ne[0]);
    const bool b_bcast = !ggml_are_same_shape(b, a);
    const bool c_bcast = !ggml_are_same_shape(c, a);
    const unsigned blocks = (n + 255U) / 256U;
    static std::atomic<int> cache[16] = {};
    int device = 0;
    bool pdl = false;
    if (cudaGetDevice(&device) == cudaSuccess && device >= 0) {
      const int v = device < 16 ? cache[device].load(std::memory_order_relaxed) : 0;
      if (v != 0) {
        pdl = v == 2;
      } else {
        cudaFuncAttributes attr{};
        pdl = ::llmp::kernels::device::SupportsPdl(device) &&
              cudaFuncGetAttributes(&attr, AddSoftplusMulKernel) == cudaSuccess &&
              attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
        if (device < 16) cache[device].store(pdl ? 2 : 1, std::memory_order_relaxed);
      }
    }
    if (pdl) {
      cudaLaunchAttribute attr{};
      attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(blocks);
      cfg.blockDim = dim3(256);
      cfg.stream = ctx.stream();
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      if (cudaLaunchKernelEx(&cfg, AddSoftplusMulKernel, static_cast<const float*>(a->data),
                             static_cast<const float*>(b->data), static_cast<const float*>(c->data),
                             static_cast<float*>(mul->data), ne0, b_bcast, c_bcast,
                             n) == cudaSuccess) {
        return;
      }
      (void)cudaGetLastError();
    }
    AddSoftplusMulKernel<<<blocks, 256, 0, ctx.stream()>>>(
        static_cast<const float*>(a->data), static_cast<const float*>(b->data),
        static_cast<const float*>(c->data), static_cast<float*>(mul->data), ne0, b_bcast, c_bcast,
        n);
  });
}

std::expected<void, KernelFailure> RunAddRmsNormMul(LaunchContext& launch, ggml_tensor* add,
                                                    ggml_tensor* norm, ggml_tensor* mul) {
  if (auto checked = CheckAddRmsNormMul(add, norm, mul); !checked) return checked;
  return launch.Run(base::Bytes(0), [add, norm, mul](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* a = add->src[0];
    const ggml_tensor* b = add->src[1];
    const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const bool norm_aligned = detail::AlignedEverywhere(add, 16) &&
                              detail::AlignedEverywhere(weight, 16) &&
                              (reinterpret_cast<std::uintptr_t>(mul->data) & 15U) == 0;
    const RmsNormOrder order = RmsNormOrderOf(add->ne[0], norm_aligned);
    const bool vec_ok = order.vec && order.vpt <= 4 && (add->ne[0] & 3) == 0 &&
                        detail::AlignedEverywhere(a, 16) && detail::AlignedEverywhere(b, 16);
    const auto grid = static_cast<unsigned>(norm->ne[1]);
    const auto width = static_cast<int>(norm->ne[0]);
    const auto a_row = (add->ne[2] > 1 || add->ne[3] > 1)
                           ? static_cast<std::int64_t>(norm->ne[0])
                           : static_cast<std::int64_t>(a->nb[1] / sizeof(float));
    const auto b_row = (add->ne[2] > 1 || add->ne[3] > 1)
                           ? static_cast<std::int64_t>(norm->ne[0])
                           : static_cast<std::int64_t>(b->nb[1] / sizeof(float));
    const float eps = NormEps(norm);
    const auto launch_pdl = [&]<int kThreads>() {
      auto* const fn = AddRmsNormMulBf16VecKernel<true, kThreads, 0>;
      static std::atomic<int> cache[16] = {};
      int device = 0;
      bool pdl = false;
      if (cudaGetDevice(&device) == cudaSuccess && device >= 0) {
        const int v = device < 16 ? cache[device].load(std::memory_order_relaxed) : 0;
        if (v != 0) {
          pdl = v == 2;
        } else {
          cudaFuncAttributes attr{};
          pdl = ::llmp::kernels::device::SupportsPdl(device) &&
                cudaFuncGetAttributes(&attr, fn) == cudaSuccess && attr.binaryVersion >= 90 &&
                attr.ptxVersion >= 90;
          if (device < 16) cache[device].store(pdl ? 2 : 1, std::memory_order_relaxed);
        }
      }
      if (pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(grid);
        cfg.blockDim = dim3(kThreads);
        cfg.stream = ctx.stream();
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(
                &cfg, fn, static_cast<const float*>(a->data), static_cast<const float*>(b->data),
                static_cast<const float*>(weight->data), static_cast<float*>(add->data),
                static_cast<float*>(mul->data), static_cast<void*>(nullptr), width, a_row, b_row,
                eps, order) == cudaSuccess) {
          return;
        }
        (void)cudaGetLastError();
      }
      fn<<<grid, kThreads, 0, ctx.stream()>>>(
          static_cast<const float*>(a->data), static_cast<const float*>(b->data),
          static_cast<const float*>(weight->data), static_cast<float*>(add->data),
          static_cast<float*>(mul->data), nullptr, width, a_row, b_row, eps, order);
    };
    if (vec_ok) {
      if (width <= 8192) {
        const auto* ap = static_cast<const float*>(a->data);
        const auto* bp = static_cast<const float*>(b->data);
        const auto* wp = static_cast<const float*>(weight->data);
        auto* hp = static_cast<float*>(add->data);
        auto* mp = static_cast<float*>(mul->data);
        const bool preload_weight = weight->op == GGML_OP_NONE && weight->view_src == nullptr &&
                                    (weight->flags & GGML_TENSOR_FLAG_INPUT) == 0;
        if (LaunchAddRmsNormMulVec256<true, 0>(ctx, ap, bp, wp, hp, mp, nullptr, grid, width, a_row,
                                               b_row, eps, preload_weight)) {
          return;
        }
      }
      if (order.block == 32) {
        launch_pdl.template operator()<32>();
        return;
      }
      if (order.block == 128) {
        launch_pdl.template operator()<128>();
        return;
      }
      if (order.block == 256) {
        launch_pdl.template operator()<256>();
        return;
      }
      if (order.block == 512) {
        launch_pdl.template operator()<512>();
        return;
      }
      launch_pdl.template operator()<kNormThreads>();
      return;
    }
    AddRmsNormMulBf16ScalarKernel<true, 0><<<grid, kNormThreads, 0, ctx.stream()>>>(
        static_cast<const float*>(a->data), static_cast<const float*>(b->data),
        static_cast<const float*>(weight->data), static_cast<float*>(add->data),
        static_cast<float*>(mul->data), nullptr, width, a_row, b_row, eps, order);
  });
}

std::expected<void, KernelFailure> RunRmsNormVec256(LaunchContext& launch, ggml_tensor* norm) {
  if (auto checked = CheckRmsNormVec256(norm); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* x = norm->src[0];
    (void)LaunchRmsNormVec256<false, true, 0>(
        ctx, static_cast<const float*>(x->data), nullptr, static_cast<float*>(norm->data), nullptr,
        static_cast<unsigned>(x->ne[1]), static_cast<int>(x->ne[0]),
        static_cast<std::int64_t>(x->nb[1] / sizeof(float)), NormEps(norm),
        /*preload_weight=*/false);
  });
}

std::expected<void, KernelFailure> RunRmsNormMulVec256(LaunchContext& launch, ggml_tensor* norm,
                                                       ggml_tensor* mul) {
  if (auto checked = CheckRmsNormMulVec256(norm, mul); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm, mul](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* x = norm->src[0];
    const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const bool preload_weight = weight->op == GGML_OP_NONE && weight->view_src == nullptr &&
                                (weight->flags & GGML_TENSOR_FLAG_INPUT) == 0;
    (void)LaunchRmsNormVec256<true, true, 0>(
        ctx, static_cast<const float*>(x->data), static_cast<const float*>(weight->data),
        static_cast<float*>(mul->data), nullptr, static_cast<unsigned>(x->ne[1]),
        static_cast<int>(x->ne[0]), static_cast<std::int64_t>(x->nb[1] / sizeof(float)),
        NormEps(norm), preload_weight);
  });
}

std::expected<void, KernelFailure> RunAddRmsNormMulBf16(LaunchContext& launch, ggml_tensor* add,
                                                        ggml_tensor* norm, ggml_tensor* mul,
                                                        ggml_tensor* bf16, bool write_mul) {
  if (auto checked = CheckAddRmsNormMulBf16(add, norm, mul, bf16); !checked) return checked;
  return launch.Run(base::Bytes(0),
                    [add, norm, mul, bf16, write_mul](ggml_backend_cuda_context& ctx) {
                      DispatchAddRmsNormMulCast<1>(ctx, add, norm, mul, bf16->data, write_mul);
                    });
}

std::expected<void, KernelFailure> RunAddRmsNormMulF16(LaunchContext& launch, ggml_tensor* add,
                                                       ggml_tensor* norm, ggml_tensor* mul,
                                                       ggml_tensor* copy, bool write_mul) {
  if (auto checked = CheckAddRmsNormMulF16(add, norm, mul, copy); !checked) return checked;
  return launch.Run(
      base::Bytes(0), [add, norm, mul, copy, write_mul](ggml_backend_cuda_context& ctx) {
        DispatchAddRmsNormMulCast<2>(ctx, add, norm, mul, copy->src[1]->data, write_mul);
      });
}

std::expected<void, KernelFailure> RunRmsNormScaleMulBf16(LaunchContext& launch, ggml_tensor* norm,
                                                          ggml_tensor* scale, ggml_tensor* mul,
                                                          ggml_tensor* bf16) {
  if (auto checked = CheckRmsNormScaleMulBf16(norm, scale, mul, bf16); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm, scale, mul, bf16](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = norm->src[0];
    const ggml_tensor* weight = mul->src[0] == scale ? mul->src[1] : mul->src[0];
    float factor = 1.0f;
    std::memcpy(&factor, scale->op_params, sizeof(float));
    const bool aligned = detail::AlignedEverywhere(x, 16) &&
                         (reinterpret_cast<std::uintptr_t>(norm->data) & 15U) == 0;
    RmsNormScaleMulBf16Kernel<<<static_cast<unsigned>(x->ne[1]), kNormThreads, 0,
                                context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(weight->data),
        static_cast<nv_bfloat16*>(bf16->data), static_cast<int>(x->ne[0]),
        static_cast<std::int64_t>(x->nb[1] / sizeof(float)), NormEps(norm), factor,
        RmsNormOrderOf(x->ne[0], aligned));
  });
}

struct ConcatSegs {
  const void* src[8];
  std::int64_t row_off[8];
  std::int64_t row_end[8];
  int count;
};

template <bool kBf16>
__global__ void __launch_bounds__(256)
    ConcatRowsVec4Kernel(ConcatSegs segs, void* __restrict__ dst, int n4) {
  const std::int64_t row = blockIdx.x;
  int s = 0;
  while (s + 1 < segs.count && row >= segs.row_end[s]) ++s;
  const std::int64_t local_row = row - segs.row_off[s];
  const auto* in4 = reinterpret_cast<const float4*>(segs.src[s]) + local_row * n4;
  if constexpr (kBf16) {
    auto* out4 = reinterpret_cast<uint2*>(dst) + row * n4;
    for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      __stcs(&out4[i], ToBf16x4(__ldcs(&in4[i])));
#else
      out4[i] = ToBf16x4(in4[i]);
#endif
    }
  } else {
    auto* out4 = reinterpret_cast<float4*>(dst) + row * n4;
    for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      __stcs(&out4[i], __ldcs(&in4[i]));
#else
      out4[i] = in4[i];
#endif
    }
  }
}

template <bool kBf16>
__global__ void __launch_bounds__(256)
    ConcatRowsScalarKernel(ConcatSegs segs, void* __restrict__ dst, int width) {
  const std::int64_t row = blockIdx.x;
  int s = 0;
  while (s + 1 < segs.count && row >= segs.row_end[s]) ++s;
  const std::int64_t local_row = row - segs.row_off[s];
  const float* in = static_cast<const float*>(segs.src[s]) + local_row * width;
  if constexpr (kBf16) {
    auto* out = static_cast<nv_bfloat16*>(dst) + row * width;
    for (int i = static_cast<int>(threadIdx.x); i < width; i += 256) {
      out[i] = __float2bfloat16(in[i]);
    }
  } else {
    auto* out = static_cast<float*>(dst) + row * width;
    for (int i = static_cast<int>(threadIdx.x); i < width; i += 256) {
      out[i] = in[i];
    }
  }
}

__global__ void __launch_bounds__(256)
    ConcatRowsBf16Vec8Kernel(ConcatSegs segs, void* __restrict__ dst, int n8) {
  const std::int64_t row = blockIdx.x;
  int s = 0;
  while (s + 1 < segs.count && row >= segs.row_end[s]) ++s;
  const std::int64_t local_row = row - segs.row_off[s];
  const auto* in8 = reinterpret_cast<const uint4*>(segs.src[s]) + local_row * n8;
  auto* out8 = reinterpret_cast<uint4*>(dst) + row * n8;
  for (int i = static_cast<int>(threadIdx.x); i < n8; i += 256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __stcs(&out8[i], __ldcs(&in8[i]));
#else
    out8[i] = in8[i];
#endif
  }
}

__global__ void __launch_bounds__(256)
    ConcatRowsBf16ScalarKernel(ConcatSegs segs, void* __restrict__ dst, int width) {
  const std::int64_t row = blockIdx.x;
  int s = 0;
  while (s + 1 < segs.count && row >= segs.row_end[s]) ++s;
  const std::int64_t local_row = row - segs.row_off[s];
  const auto* in = static_cast<const std::uint16_t*>(segs.src[s]) + local_row * width;
  auto* out = static_cast<std::uint16_t*>(dst) + row * width;
  for (int i = static_cast<int>(threadIdx.x); i < width; i += 256) {
    out[i] = in[i];
  }
}

template <bool kBf16>
__global__ void __launch_bounds__(256)
    ConcatRowsVec4FlatKernel(ConcatSegs segs, void* __restrict__ dst, int n4, std::int64_t total) {
  const std::int64_t idx =
      (static_cast<std::int64_t>(blockIdx.x) * 256) + static_cast<std::int64_t>(threadIdx.x);
  if (idx >= total) return;
  const std::int64_t row = idx / n4;
  const int col = static_cast<int>(idx - (row * n4));
  int s = 0;
  while (s + 1 < segs.count && row >= segs.row_end[s]) ++s;
  const std::int64_t local_row = row - segs.row_off[s];
  const auto* in4 = reinterpret_cast<const float4*>(segs.src[s]) + (local_row * n4);
  if constexpr (kBf16) {
    auto* out4 = reinterpret_cast<uint2*>(dst) + idx;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __stcs(out4, ToBf16x4(__ldcs(&in4[col])));
#else
    *out4 = ToBf16x4(in4[col]);
#endif
  } else {
    auto* out4 = reinterpret_cast<float4*>(dst) + idx;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __stcs(out4, __ldcs(&in4[col]));
#else
    *out4 = in4[col];
#endif
  }
}

__global__ void __launch_bounds__(256)
    ConcatRowsBf16Vec8FlatKernel(ConcatSegs segs, void* __restrict__ dst, int n8,
                                 std::int64_t total) {
  const std::int64_t idx =
      (static_cast<std::int64_t>(blockIdx.x) * 256) + static_cast<std::int64_t>(threadIdx.x);
  if (idx >= total) return;
  const std::int64_t row = idx / n8;
  const int col = static_cast<int>(idx - (row * n8));
  int s = 0;
  while (s + 1 < segs.count && row >= segs.row_end[s]) ++s;
  const std::int64_t local_row = row - segs.row_off[s];
  const auto* in8 = reinterpret_cast<const uint4*>(segs.src[s]) + (local_row * n8);
  auto* out8 = reinterpret_cast<uint4*>(dst) + idx;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __stcs(out8, __ldcs(&in8[col]));
#else
  *out8 = in8[col];
#endif
}

std::expected<void, KernelFailure> RunConcatRows(LaunchContext& launch,
                                                 std::span<ggml_tensor* const> nodes, bool bf16) {
  if (auto checked = CheckConcatRows(nodes, bf16); !checked) return checked;
  const std::size_t concats = bf16 ? nodes.size() - 1 : nodes.size();
  const bool in_bf16 = nodes[0]->type == GGML_TYPE_BF16;
  ConcatSegs segs{};
  segs.count = static_cast<int>(concats + 1);
  std::int64_t off = 0;
  bool vec = in_bf16 ? (nodes[0]->ne[0] % 8 == 0) : (nodes[0]->ne[0] % 4 == 0);
  const auto add_seg = [&](int idx, const ggml_tensor* t) {
    segs.src[idx] = t->data;
    segs.row_off[idx] = off;
    off += t->ne[1];
    segs.row_end[idx] = off;
    vec = vec && ((reinterpret_cast<std::uintptr_t>(t->data) & 15U) == 0);
  };
  add_seg(0, nodes[0]->src[0]);
  for (std::size_t k = 0; k < concats; ++k) add_seg(static_cast<int>(k + 1), nodes[k]->src[1]);
  ggml_tensor* dst = nodes.back();
  const std::uintptr_t dst_align = (!in_bf16 && bf16) ? 7U : 15U;
  vec = vec && ((reinterpret_cast<std::uintptr_t>(dst->data) & dst_align) == 0);
  const int width = static_cast<int>(dst->ne[0]);
  const unsigned rows = static_cast<unsigned>(dst->ne[1]);
  return launch.Run(
      base::Bytes(0), [segs, dst, in_bf16, bf16, vec, width, rows](ggml_backend_cuda_context& ctx) {
        if (in_bf16) {
          if (vec) {
            const int n8 = width >> 3;
            const std::int64_t total = static_cast<std::int64_t>(rows) * n8;
            if (n8 > 0 && n8 < 128 && rows > 1) {
              const auto blocks = static_cast<unsigned>((total + 255) / 256);
              ConcatRowsBf16Vec8FlatKernel<<<blocks, 256, 0, ctx.stream()>>>(segs, dst->data, n8,
                                                                             total);
            } else {
              ConcatRowsBf16Vec8Kernel<<<rows, 256, 0, ctx.stream()>>>(segs, dst->data, n8);
            }
          } else {
            ConcatRowsBf16ScalarKernel<<<rows, 256, 0, ctx.stream()>>>(segs, dst->data, width);
          }
          return;
        }
        if (vec) {
          const int n4 = width >> 2;
          const std::int64_t total = static_cast<std::int64_t>(rows) * n4;
          if (n4 > 0 && n4 < 128 && rows > 1) {
            const auto blocks = static_cast<unsigned>((total + 255) / 256);
            if (bf16) {
              ConcatRowsVec4FlatKernel<true>
                  <<<blocks, 256, 0, ctx.stream()>>>(segs, dst->data, n4, total);
            } else {
              ConcatRowsVec4FlatKernel<false>
                  <<<blocks, 256, 0, ctx.stream()>>>(segs, dst->data, n4, total);
            }
          } else if (bf16) {
            ConcatRowsVec4Kernel<true><<<rows, 256, 0, ctx.stream()>>>(segs, dst->data, n4);
          } else {
            ConcatRowsVec4Kernel<false><<<rows, 256, 0, ctx.stream()>>>(segs, dst->data, n4);
          }
        } else {
          if (bf16) {
            ConcatRowsScalarKernel<true><<<rows, 256, 0, ctx.stream()>>>(segs, dst->data, width);
          } else {
            ConcatRowsScalarKernel<false><<<rows, 256, 0, ctx.stream()>>>(segs, dst->data, width);
          }
        }
      });
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    NormAddNormBf16VecKernel(const float* __restrict__ x1, const float* __restrict__ w1,
                             const float* __restrict__ res, const float* __restrict__ w2,
                             float* __restrict__ add_dst, nv_bfloat16* __restrict__ bf16, int width,
                             std::int64_t x1_row, std::int64_t res_row, float eps1, float eps2,
                             RmsNormOrder order1, RmsNormOrder order2) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const auto* x4 = reinterpret_cast<const float4*>(x1 + (row * x1_row));
  const auto* w14 = reinterpret_cast<const float4*>(w1);
  const auto* r4 = reinterpret_cast<const float4*>(res + (row * res_row));
  const auto* w24 = reinterpret_cast<const float4*>(w2);
  auto* h4 = reinterpret_cast<float4*>(add_dst + (row * width));
  auto* bf4 = reinterpret_cast<uint2*>(bf16 + (row * width));
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = width >> 2;
  float4 xv[4];
  float tmp1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order1.vpt && i < n4) {
      xv[k] = x4[i];
      tmp1 = RmsNormAdd4(tmp1, xv[k]);
    }
  }
  tmp1 = WarpSum(tmp1);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp1;
  __syncthreads();
  const float sum1 = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale1 = RmsNormScale(sum1, width, eps1, order1);

  float4 hv[4];
  float tmp2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order2.vpt && i < n4) {
      const float4 wt1 = w14[i];
      const float4 rv = r4[i];
      hv[k] = make_float4(rv.x + (scale1 * xv[k].x * wt1.x), rv.y + (scale1 * xv[k].y * wt1.y),
                          rv.z + (scale1 * xv[k].z * wt1.z), rv.w + (scale1 * xv[k].w * wt1.w));
      h4[i] = hv[k];
      tmp2 = RmsNormAdd4(tmp2, hv[k]);
    }
  }
  __syncthreads();
  tmp2 = WarpSum(tmp2);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp2;
  __syncthreads();
  const float sum2 = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale2 = RmsNormScale(sum2, width, eps2, order2);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order2.vpt && i < n4) {
      const float4 wt2 = w24[i];
      bf4[i] = ToBf16x4(make_float4(scale2 * hv[k].x * wt2.x, scale2 * hv[k].y * wt2.y,
                                    scale2 * hv[k].z * wt2.z, scale2 * hv[k].w * wt2.w));
    }
  }
}

__global__ void __launch_bounds__(kNormThreads)
    NormAddNormBf16ScalarKernel(const float* __restrict__ x1, const float* __restrict__ w1,
                                const float* __restrict__ res, const float* __restrict__ w2,
                                float* __restrict__ add_dst, nv_bfloat16* __restrict__ bf16,
                                int width, std::int64_t x1_row, std::int64_t res_row, float eps1,
                                float eps2, RmsNormOrder order1, RmsNormOrder order2) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const float* xr = x1 + (row * x1_row);
  const float* rr = res + (row * res_row);
  float* hr = add_dst + (row * width);
  nv_bfloat16* br = bf16 + (row * width);
  const float scale1 = RowScale(xr, width, eps1, shared, order1);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    hr[c] = rr[c] + (scale1 * xr[c] * w1[c]);
  }
  __syncthreads();
  const float scale2 = RowScale(hr, width, eps2, shared, order2);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    br[c] = __float2bfloat16(scale2 * hr[c] * w2[c]);
  }
}

std::expected<void, KernelFailure> RunNormAddNormBf16(LaunchContext& launch, ggml_tensor* norm1,
                                                      ggml_tensor* mul1, ggml_tensor* add1,
                                                      ggml_tensor* norm2, ggml_tensor* mul2,
                                                      ggml_tensor* bf16) {
  if (auto checked = CheckNormAddNormBf16(norm1, mul1, add1, norm2, mul2, bf16); !checked)
    return checked;
  return launch.Run(
      base::Bytes(0), [norm1, mul1, add1, norm2, mul2, bf16](ggml_backend_cuda_context& ctx) {
        const ggml_tensor* x1 = norm1->src[0];
        const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
        const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
        const ggml_tensor* w2 = mul2->src[0] == norm2 ? mul2->src[1] : mul2->src[0];
        const int width = static_cast<int>(add1->ne[0]);
        const unsigned grid = static_cast<unsigned>(add1->ne[1]);
        const std::int64_t x1_row = static_cast<std::int64_t>(x1->nb[1] / sizeof(float));
        const std::int64_t res_row = static_cast<std::int64_t>(res->nb[1] / sizeof(float));
        const float eps1 = NormEps(norm1);
        const float eps2 = NormEps(norm2);
        const bool aligned1 = detail::AlignedEverywhere(x1, 16) &&
                              (reinterpret_cast<std::uintptr_t>(norm1->data) & 15U) == 0;
        const bool aligned2 = detail::AlignedEverywhere(add1, 16) &&
                              (reinterpret_cast<std::uintptr_t>(norm2->data) & 15U) == 0;
        const RmsNormOrder order1 = RmsNormOrderOf(width, aligned1);
        const RmsNormOrder order2 = RmsNormOrderOf(width, aligned2);
        const bool vec = order1.vec && order2.vec && order1.block == order2.block &&
                         order1.vpt <= 4 && order2.vpt <= 4 && (width & 3) == 0 &&
                         detail::AlignedEverywhere(x1, 16) && detail::AlignedEverywhere(res, 16) &&
                         (reinterpret_cast<std::uintptr_t>(w1->data) & 15U) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(w2->data) & 15U) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(add1->data) & 15U) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(bf16->data) & 7U) == 0;
        if (vec) {
          if (order1.block == 32) {
            NormAddNormBf16VecKernel<32><<<grid, 32, 0, ctx.stream()>>>(
                static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
                static_cast<const float*>(res->data), static_cast<const float*>(w2->data),
                static_cast<float*>(add1->data), static_cast<nv_bfloat16*>(bf16->data), width,
                x1_row, res_row, eps1, eps2, order1, order2);
            return;
          }
          if (order1.block == 128) {
            NormAddNormBf16VecKernel<128><<<grid, 128, 0, ctx.stream()>>>(
                static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
                static_cast<const float*>(res->data), static_cast<const float*>(w2->data),
                static_cast<float*>(add1->data), static_cast<nv_bfloat16*>(bf16->data), width,
                x1_row, res_row, eps1, eps2, order1, order2);
            return;
          }
          if (order1.block == 256) {
            NormAddNormBf16VecKernel<256><<<grid, 256, 0, ctx.stream()>>>(
                static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
                static_cast<const float*>(res->data), static_cast<const float*>(w2->data),
                static_cast<float*>(add1->data), static_cast<nv_bfloat16*>(bf16->data), width,
                x1_row, res_row, eps1, eps2, order1, order2);
            return;
          }
          if (order1.block == 512) {
            NormAddNormBf16VecKernel<512><<<grid, 512, 0, ctx.stream()>>>(
                static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
                static_cast<const float*>(res->data), static_cast<const float*>(w2->data),
                static_cast<float*>(add1->data), static_cast<nv_bfloat16*>(bf16->data), width,
                x1_row, res_row, eps1, eps2, order1, order2);
            return;
          }
          NormAddNormBf16VecKernel<kNormThreads><<<grid, kNormThreads, 0, ctx.stream()>>>(
              static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
              static_cast<const float*>(res->data), static_cast<const float*>(w2->data),
              static_cast<float*>(add1->data), static_cast<nv_bfloat16*>(bf16->data), width, x1_row,
              res_row, eps1, eps2, order1, order2);
          return;
        }
        NormAddNormBf16ScalarKernel<<<grid, kNormThreads, 0, ctx.stream()>>>(
            static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
            static_cast<const float*>(res->data), static_cast<const float*>(w2->data),
            static_cast<float*>(add1->data), static_cast<nv_bfloat16*>(bf16->data), width, x1_row,
            res_row, eps1, eps2, order1, order2);
      });
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    NormAddNormF32VecKernel(const float* x1, const float* w1, const float* res, const float* sc_ptr,
                            const float* w2, float* out1_dst, float* out2_dst, __half* f16_dst,
                            int width, std::int64_t x1_row, std::int64_t res_row, float eps1,
                            float eps2, RmsNormOrder order1, RmsNormOrder order2) {
  __shared__ float shared[32];
  ggml_cuda_pdl_sync();
  const std::int64_t row = blockIdx.x;
  const auto* x4 = reinterpret_cast<const float4*>(x1 + (row * x1_row));
  const auto* w14 = reinterpret_cast<const float4*>(w1);
  const auto* r4 = reinterpret_cast<const float4*>(res + (row * res_row));
  const auto* w24 = reinterpret_cast<const float4*>(w2);
  auto* h4 = reinterpret_cast<float4*>(out1_dst + (row * width));
  auto* y4 = reinterpret_cast<float4*>(out2_dst + (row * width));
  auto* f4 = f16_dst != nullptr ? reinterpret_cast<uint2*>(f16_dst + (row * width)) : nullptr;
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = width >> 2;
  float4 xv[4];
  float tmp1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order1.vpt && i < n4) {
      xv[k] = x4[i];
      tmp1 = RmsNormAdd4(tmp1, xv[k]);
    }
  }
  tmp1 = WarpSum(tmp1);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp1;
  __syncthreads();
  const float sum1 = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale1 = RmsNormScale(sum1, width, eps1, order1);
  const float sc = sc_ptr != nullptr ? *sc_ptr : 1.0f;

  float4 hv[4];
  float tmp2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order2.vpt && i < n4) {
      const float4 wt1 = w14[i];
      const float4 rv = r4[i];
      float4 h = make_float4(rv.x + (scale1 * xv[k].x * wt1.x), rv.y + (scale1 * xv[k].y * wt1.y),
                             rv.z + (scale1 * xv[k].z * wt1.z), rv.w + (scale1 * xv[k].w * wt1.w));
      if (sc_ptr != nullptr) {
        h = make_float4(h.x * sc, h.y * sc, h.z * sc, h.w * sc);
      }
      hv[k] = h;
      h4[i] = h;
      tmp2 = RmsNormAdd4(tmp2, h);
    }
  }
  __syncthreads();
  tmp2 = WarpSum(tmp2);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp2;
  __syncthreads();
  const float sum2 = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale2 = RmsNormScale(sum2, width, eps2, order2);
  ggml_cuda_pdl_lc();
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order2.vpt && i < n4) {
      const float4 wt2 = w24[i];
      const float4 y = make_float4(scale2 * hv[k].x * wt2.x, scale2 * hv[k].y * wt2.y,
                                   scale2 * hv[k].z * wt2.z, scale2 * hv[k].w * wt2.w);
      y4[i] = y;
      if (f4 != nullptr) f4[i] = ToF16x4(y);
    }
  }
}

__global__ void __launch_bounds__(kNormThreads)
    NormAddNormF32ScalarKernel(const float* x1, const float* w1, const float* res,
                               const float* sc_ptr, const float* w2, float* out1_dst,
                               float* out2_dst, __half* f16_dst, int width, std::int64_t x1_row,
                               std::int64_t res_row, float eps1, float eps2, RmsNormOrder order1,
                               RmsNormOrder order2) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const float* xr = x1 + (row * x1_row);
  const float* rr = res + (row * res_row);
  float* hr = out1_dst + (row * width);
  float* yr = out2_dst + (row * width);
  __half* fr = f16_dst != nullptr ? (f16_dst + (row * width)) : nullptr;
  const float scale1 = RowScale(xr, width, eps1, shared, order1);
  const float sc = sc_ptr != nullptr ? *sc_ptr : 1.0f;
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    float h = rr[c] + (scale1 * xr[c] * w1[c]);
    if (sc_ptr != nullptr) h *= sc;
    hr[c] = h;
  }
  __syncthreads();
  const float scale2 = RowScale(hr, width, eps2, shared, order2);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    const float y = scale2 * hr[c] * w2[c];
    yr[c] = y;
    if (fr != nullptr) fr[c] = __float2half(y);
  }
}

std::expected<void, KernelFailure> RunNormAddNormF32(LaunchContext& launch,
                                                     std::span<ggml_tensor* const> nodes) {
  std::vector<const ggml_tensor*> cnodes(nodes.begin(), nodes.end());
  if (auto checked = CheckNormAddNormF32(cnodes); !checked) return checked;
  const bool has_f16 = nodes.back()->op == GGML_OP_CPY;
  const bool scaled = (nodes.size() - (has_f16 ? 1 : 0)) == 6;
  ggml_tensor* norm1 = nodes[0];
  ggml_tensor* mul1 = nodes[1];
  ggml_tensor* add1 = nodes[2];
  ggml_tensor* scale_mul = scaled ? nodes[3] : nullptr;
  ggml_tensor* norm2 = nodes[scaled ? 4 : 3];
  ggml_tensor* mul2 = nodes[scaled ? 5 : 4];
  ggml_tensor* half = has_f16 ? nodes.back()->src[1] : nullptr;
  return launch.Run(base::Bytes(0), [norm1, mul1, add1, scale_mul, norm2, mul2, half,
                                     scaled](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* x1 = norm1->src[0];
    const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
    const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
    const ggml_tensor* sc =
        scaled ? (scale_mul->src[0] == add1 ? scale_mul->src[1] : scale_mul->src[0]) : nullptr;
    ggml_tensor* out1 = scaled ? scale_mul : add1;
    const ggml_tensor* w2 = mul2->src[0] == norm2 ? mul2->src[1] : mul2->src[0];
    __half* f16_data = half != nullptr ? static_cast<__half*>(half->data) : nullptr;
    const int width = static_cast<int>(out1->ne[0]);
    const unsigned grid = static_cast<unsigned>(out1->ne[1]);
    const std::int64_t x1_row = static_cast<std::int64_t>(x1->nb[1] / sizeof(float));
    const std::int64_t res_row = static_cast<std::int64_t>(res->nb[1] / sizeof(float));
    const float eps1 = NormEps(norm1);
    const float eps2 = NormEps(norm2);
    const bool aligned1 = detail::AlignedEverywhere(x1, 16) &&
                          (reinterpret_cast<std::uintptr_t>(norm1->data) & 15U) == 0;
    const bool aligned2 = detail::AlignedEverywhere(out1, 16) &&
                          (reinterpret_cast<std::uintptr_t>(norm2->data) & 15U) == 0;
    const RmsNormOrder order1 = RmsNormOrderOf(width, aligned1);
    const RmsNormOrder order2 = RmsNormOrderOf(width, aligned2);
    const float* sc_data = sc != nullptr ? static_cast<const float*>(sc->data) : nullptr;
    const bool vec =
        order1.vec && order2.vec && order1.block == order2.block && order1.vpt <= 4 &&
        order2.vpt <= 4 && (width & 3) == 0 && detail::AlignedEverywhere(x1, 16) &&
        detail::AlignedEverywhere(res, 16) &&
        (reinterpret_cast<std::uintptr_t>(w1->data) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(w2->data) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(out1->data) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(mul2->data) & 15U) == 0 &&
        (f16_data == nullptr || (reinterpret_cast<std::uintptr_t>(f16_data) & 7U) == 0);
    if (vec) {
      const auto launch_vec = [&](auto kernel, unsigned threads) {
        const ggml_cuda_kernel_launch_params params(dim3(grid), dim3(threads), 0, ctx.stream());
        ggml_cuda_kernel_launch(kernel, params, static_cast<const float*>(x1->data),
                                static_cast<const float*>(w1->data),
                                static_cast<const float*>(res->data), sc_data,
                                static_cast<const float*>(w2->data),
                                static_cast<float*>(out1->data), static_cast<float*>(mul2->data),
                                f16_data, width, x1_row, res_row, eps1, eps2, order1, order2);
      };
      if (order1.block == 32) {
        launch_vec(NormAddNormF32VecKernel<32>, 32U);
        return;
      }
      if (order1.block == 128) {
        launch_vec(NormAddNormF32VecKernel<128>, 128U);
        return;
      }
      if (order1.block == 256) {
        launch_vec(NormAddNormF32VecKernel<256>, 256U);
        return;
      }
      if (order1.block == 512) {
        launch_vec(NormAddNormF32VecKernel<512>, 512U);
        return;
      }
      launch_vec(NormAddNormF32VecKernel<kNormThreads>, kNormThreads);
      return;
    }
    NormAddNormF32ScalarKernel<<<grid, kNormThreads, 0, ctx.stream()>>>(
        static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
        static_cast<const float*>(res->data), sc_data, static_cast<const float*>(w2->data),
        static_cast<float*>(out1->data), static_cast<float*>(mul2->data), f16_data, width, x1_row,
        res_row, eps1, eps2, order1, order2);
  });
}

template <bool Vector>
__global__ void ScaledTanhScaleKernel(const float* x, float* out, int count, float first,
                                      float second, float cap) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count / 4) return;
  // Avoid the reduced-precision tanh approximation under fast math.
  const auto apply = [&](float v) {
    const float z = (v * first) * second;
    // Avoid cancellation in 1 - exp(-2|z|) near zero.
    if (fabsf(z) < 1.0e-3f) return cap * tanhf(z);
    const float e = expf(-2.0f * fabsf(z));
    return cap * copysignf((1.0f - e) / (1.0f + e), z);
  };
  if constexpr (Vector) {
    const float4 v = reinterpret_cast<const float4*>(x)[i];
    reinterpret_cast<float4*>(out)[i] = make_float4(apply(v.x), apply(v.y), apply(v.z), apply(v.w));
  } else {
    for (int j = 0; j < 4; ++j) out[i * 4 + j] = apply(x[i * 4 + j]);
  }
}

std::expected<void, KernelFailure> RunSoftcap(LaunchContext& launch,
                                              std::span<ggml_tensor* const> nodes) {
  if (auto r = CheckSoftcap(nodes); !r) return r;
  const auto* x = static_cast<const float*>(nodes.front()->src[0]->data);
  auto* out = static_cast<float*>(nodes.back()->data);
  const int count = static_cast<int>(ggml_nelements(nodes.back()));
  const auto factor = [](const ggml_tensor* node) {
    float f;
    std::memcpy(&f, node->op_params, sizeof(f));
    return f;
  };
  const float first = factor(nodes.front()), second = nodes.size() == 4 ? factor(nodes[1]) : 1.0F,
              cap = factor(nodes.back());
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const auto grid = static_cast<unsigned>((count / 4 + 255) / 256);
    if (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(out)) & 15U) == 0)
      ScaledTanhScaleKernel<true>
          <<<grid, 256, 0, ctx.stream()>>>(x, out, count, first, second, cap);
    else
      ScaledTanhScaleKernel<false>
          <<<grid, 256, 0, ctx.stream()>>>(x, out, count, first, second, cap);
  });
}

// One warp owns a head. Keep both halves in registers so rotation needs
// neither shared memory nor a second read of the source row.
template <int Width>
__global__ void NormRopeWarpKernel(const char* x, const int* pos, float* dst, unsigned rows,
                                   std::int64_t heads, std::int64_t tokens, std::size_t nb1,
                                   std::size_t nb2, std::size_t nb3, float eps, float theta_scale,
                                   float freq_scale, float attn_factor, float q_scale) {
  const auto row = blockIdx.x * 4U + threadIdx.x / 32U;
  if (row >= rows) return;
  const auto token = (row / heads) % tokens;
  const auto* src = reinterpret_cast<const float*>(x + (row % heads) * nb1 + token * nb2 +
                                                   (row / heads / tokens) * nb3);
  auto* out = dst + static_cast<std::size_t>(row) * Width;
  const int lane = static_cast<int>(threadIdx.x & 31U);
  float v[Width / 32];
  float sum = 0;
#pragma unroll
  for (int i = 0; i < Width / 32; ++i) {
    v[i] = src[i * 32 + lane];
    sum += v[i] * v[i];
  }
  const float factor = rsqrtf(WarpSum(sum) / Width + eps);
#pragma unroll
  for (int i = 0; i < Width / 64; ++i) {
    const int pair = i * 32 + lane;
    float sn, cs;
    sincosf(
        static_cast<float>(pos[token]) * powf(theta_scale, static_cast<float>(pair)) * freq_scale,
        &sn, &cs);
    sn *= attn_factor;
    cs *= attn_factor;
    const float a = v[i] * factor;
    const float b = v[i + Width / 64] * factor;
    out[pair] = (a * cs - b * sn) * q_scale;
    out[pair + Width / 2] = (a * sn + b * cs) * q_scale;
  }
}

__global__ void __launch_bounds__(256)
    GemmaNormRopeScaleKernel(const char* x_bytes, const float* __restrict__ weight, float eps,
                             const std::int32_t* __restrict__ pos_data, char* dst_bytes,
                             std::int64_t ne0, std::int64_t ne1, std::int64_t ne2,
                             std::size_t x_nb1, std::size_t x_nb2, std::size_t x_nb3,
                             std::size_t dst_nb1, std::size_t dst_nb2, std::size_t dst_nb3,
                             float theta_scale, float freq_scale, float attn_factor, float q_scale,
                             bool neox) {
  __shared__ float s_row[512];
  __shared__ float warp_sum[8];
  const std::int64_t flat = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t i1 = flat % ne1;
  const std::int64_t rem = flat / ne1;
  const std::int64_t i2 = rem % ne2;
  const std::int64_t i3 = rem / ne2;
  const auto* x_row = reinterpret_cast<const float*>(
      x_bytes + static_cast<std::size_t>(i1) * x_nb1 + static_cast<std::size_t>(i2) * x_nb2 +
      static_cast<std::size_t>(i3) * x_nb3);
  auto* dst_row = reinterpret_cast<float*>(dst_bytes + static_cast<std::size_t>(i1) * dst_nb1 +
                                           static_cast<std::size_t>(i2) * dst_nb2 +
                                           static_cast<std::size_t>(i3) * dst_nb3);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  // Match ggml_cuda_op_rms_norm_mul_rope_fused<256> reduction order and
  // theta_scale^pr frequency calculation bit-for-bit so fused and unfused
  // norm+rope+scale agree identically in D-092 exact verify.
  float sum = 0.0f;
  for (int col = tid; col < static_cast<int>(ne0); col += 256) {
    const float xi = x_row[col];
    sum += xi * xi;
  }
  sum = WarpSum(sum);
  if (lane == 0) warp_sum[warp] = sum;
  __syncthreads();
  float total = lane < 8 ? warp_sum[lane] : 0.0f;
  total = WarpSum(total);
  const float norm_scale = rsqrtf((total / static_cast<float>(ne0)) + eps);
  for (int col = tid; col < static_cast<int>(ne0); col += 256) {
    s_row[col] = norm_scale * x_row[col] * weight[col];
  }
  __syncthreads();

  const int pairs = static_cast<int>(ne0 >> 1);
  const float pos = static_cast<float>(pos_data[i2]);
  for (int pr = tid; pr < pairs; pr += 256) {
    const int idx0 = neox ? pr : (2 * pr);
    const int idx1 = neox ? (pr + pairs) : (idx0 + 1);
    const float theta = pos * powf(theta_scale, static_cast<float>(pr)) * freq_scale;
    float s_val = 0.0f;
    float c_val = 1.0f;
    sincosf(theta, &s_val, &c_val);
    c_val *= attn_factor;
    s_val *= attn_factor;
    const float x0 = s_row[idx0];
    const float x1 = s_row[idx1];
    dst_row[idx0] = (x0 * c_val - x1 * s_val) * q_scale;
    dst_row[idx1] = (x0 * s_val + x1 * c_val) * q_scale;
  }
}

std::expected<void, KernelFailure> RunGemmaNormRopeScale(LaunchContext& launch, ggml_tensor* norm,
                                                         ggml_tensor* mul, ggml_tensor* rope,
                                                         ggml_tensor* scale) {
  if (auto checked =
          mul ? CheckGemmaNormRopeScale(norm, mul, rope, scale) : CheckNormRope(norm, rope, scale);
      !checked)
    return checked;
  return launch.Run(base::Bytes(0), [norm, mul, rope, scale](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* x = norm->src[0];
    const auto* pos = static_cast<const std::int32_t*>(rope->src[1]->data);
    const float eps = NormEps(norm);
    float freq_base = 0.0f;
    float freq_scale = 0.0f;
    float attn_factor = 0.0f;
    float q_scale = 1.0f;
    std::memcpy(&freq_base, rope->op_params + 5, sizeof(float));
    std::memcpy(&freq_scale, rope->op_params + 6, sizeof(float));
    std::memcpy(&attn_factor, rope->op_params + 8, sizeof(float));
    const auto* dst = scale ? scale : rope;
    if (scale) std::memcpy(&q_scale, scale->op_params + 0, sizeof(float));
    const float theta_scale = std::pow(freq_base, -2.0F / static_cast<float>(x->ne[0]));
    const bool neox = (rope->op_params[2] & GGML_ROPE_TYPE_NEOX) != 0;
    const auto blocks = static_cast<unsigned>(x->ne[1] * x->ne[2] * x->ne[3]);
    if (!mul) {
      const auto run = [&]<int Width>() {
        NormRopeWarpKernel<Width><<<(blocks + 3) / 4, 128, 0, ctx.stream()>>>(
            static_cast<const char*>(x->data), pos, static_cast<float*>(dst->data), blocks,
            x->ne[1], x->ne[2], x->nb[1], x->nb[2], x->nb[3], eps, theta_scale, freq_scale,
            attn_factor, q_scale);
      };
      switch (x->ne[0]) {
        case 64:
          run.template operator()<64>();
          break;
        case 128:
          run.template operator()<128>();
          break;
        case 192:
          run.template operator()<192>();
          break;
        case 256:
          run.template operator()<256>();
          break;
      }
      return;
    }
    const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    GemmaNormRopeScaleKernel<<<blocks, 256, 0, ctx.stream()>>>(
        static_cast<const char*>(x->data), static_cast<const float*>(w->data), eps, pos,
        static_cast<char*>(dst->data), x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], x->nb[3],
        dst->nb[1], dst->nb[2], dst->nb[3], theta_scale, freq_scale, attn_factor, q_scale, neox);
  });
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    NormAddNormScaleBf16VecKernel(const float* __restrict__ x1, const float* __restrict__ w1,
                                  const float* __restrict__ res, const float* __restrict__ w2,
                                  float* __restrict__ add_dst, nv_bfloat16* __restrict__ bf16,
                                  int width, std::int64_t x1_row, std::int64_t res_row, float eps1,
                                  float eps2, float factor, RmsNormOrder order1,
                                  RmsNormOrder order2) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const auto* x4 = reinterpret_cast<const float4*>(x1 + (row * x1_row));
  const auto* w14 = reinterpret_cast<const float4*>(w1);
  const auto* r4 = reinterpret_cast<const float4*>(res + (row * res_row));
  const auto* w24 = reinterpret_cast<const float4*>(w2);
  auto* h4 = reinterpret_cast<float4*>(add_dst + (row * width));
  auto* bf4 = reinterpret_cast<uint2*>(bf16 + (row * width));
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = width >> 2;
  float4 xv[4];
  float tmp1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order1.vpt && i < n4) {
      xv[k] = x4[i];
      tmp1 = RmsNormAdd4(tmp1, xv[k]);
    }
  }
  tmp1 = WarpSum(tmp1);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp1;
  __syncthreads();
  const float sum1 = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale1 = RmsNormScale(sum1, width, eps1, order1);

  float4 hv[4];
  float tmp2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order2.vpt && i < n4) {
      const float4 wt1 = w14[i];
      const float4 rv = r4[i];
      hv[k] = make_float4(rv.x + (scale1 * xv[k].x * wt1.x), rv.y + (scale1 * xv[k].y * wt1.y),
                          rv.z + (scale1 * xv[k].z * wt1.z), rv.w + (scale1 * xv[k].w * wt1.w));
      h4[i] = hv[k];
      tmp2 = RmsNormAdd4(tmp2, hv[k]);
    }
  }
  __syncthreads();
  tmp2 = WarpSum(tmp2);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp2;
  __syncthreads();
  const float sum2 = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale2 = RmsNormScale(sum2, width, eps2, order2);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < order2.vpt && i < n4) {
      const float4 wt2 = w24[i];
      bf4[i] = ToBf16x4(
          make_float4((scale2 * hv[k].x) * factor * wt2.x, (scale2 * hv[k].y) * factor * wt2.y,
                      (scale2 * hv[k].z) * factor * wt2.z, (scale2 * hv[k].w) * factor * wt2.w));
    }
  }
}

__global__ void __launch_bounds__(kNormThreads)
    NormAddNormScaleBf16ScalarKernel(const float* __restrict__ x1, const float* __restrict__ w1,
                                     const float* __restrict__ res, const float* __restrict__ w2,
                                     float* __restrict__ add_dst, nv_bfloat16* __restrict__ bf16,
                                     int width, std::int64_t x1_row, std::int64_t res_row,
                                     float eps1, float eps2, float factor, RmsNormOrder order1,
                                     RmsNormOrder order2) {
  __shared__ float shared[32];
  const std::int64_t row = blockIdx.x;
  const float* xr = x1 + (row * x1_row);
  const float* rr = res + (row * res_row);
  float* hr = add_dst + (row * width);
  nv_bfloat16* br = bf16 + (row * width);
  const float scale1 = RowScale(xr, width, eps1, shared, order1);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    hr[c] = rr[c] + (scale1 * xr[c] * w1[c]);
  }
  __syncthreads();
  const float scale2 = RowScale(hr, width, eps2, shared, order2);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    br[c] = __float2bfloat16((scale2 * hr[c]) * factor * w2[c]);
  }
}

std::expected<void, KernelFailure> RunNormAddNormScaleBf16(LaunchContext& launch,
                                                           ggml_tensor* norm1, ggml_tensor* mul1,
                                                           ggml_tensor* add1, ggml_tensor* norm2,
                                                           ggml_tensor* scale2, ggml_tensor* mul2,
                                                           ggml_tensor* bf16) {
  if (auto checked = CheckNormAddNormScaleBf16(norm1, mul1, add1, norm2, scale2, mul2, bf16);
      !checked)
    return checked;
  return launch.Run(base::Bytes(0), [norm1, mul1, add1, norm2, scale2, mul2,
                                     bf16](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* x1 = norm1->src[0];
    const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
    const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
    const ggml_tensor* w2 = mul2->src[0] == scale2 ? mul2->src[1] : mul2->src[0];
    float factor = 1.0f;
    std::memcpy(&factor, scale2->op_params, sizeof(float));
    const int width = static_cast<int>(add1->ne[0]);
    const unsigned grid = static_cast<unsigned>(add1->ne[1]);
    const std::int64_t x1_row = static_cast<std::int64_t>(x1->nb[1] / sizeof(float));
    const std::int64_t res_row = static_cast<std::int64_t>(res->nb[1] / sizeof(float));
    const float eps1 = NormEps(norm1);
    const float eps2 = NormEps(norm2);
    const bool aligned1 = detail::AlignedEverywhere(x1, 16) &&
                          (reinterpret_cast<std::uintptr_t>(norm1->data) & 15U) == 0;
    const bool aligned2 = detail::AlignedEverywhere(add1, 16) &&
                          (reinterpret_cast<std::uintptr_t>(norm2->data) & 15U) == 0;
    const RmsNormOrder order1 = RmsNormOrderOf(width, aligned1);
    const RmsNormOrder order2 = RmsNormOrderOf(width, aligned2);
    const bool vec = order1.vec && order2.vec && order1.block == order2.block && order1.vpt <= 4 &&
                     order2.vpt <= 4 && (width & 3) == 0 && detail::AlignedEverywhere(x1, 16) &&
                     detail::AlignedEverywhere(res, 16) &&
                     (reinterpret_cast<std::uintptr_t>(w1->data) & 15U) == 0 &&
                     (reinterpret_cast<std::uintptr_t>(w2->data) & 15U) == 0 &&
                     (reinterpret_cast<std::uintptr_t>(add1->data) & 15U) == 0 &&
                     (reinterpret_cast<std::uintptr_t>(bf16->data) & 7U) == 0;
    if (vec) {
      auto launch_v = [&]<int kT>() {
        NormAddNormScaleBf16VecKernel<kT><<<grid, kT, 0, ctx.stream()>>>(
            static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
            static_cast<const float*>(res->data), static_cast<const float*>(w2->data),
            static_cast<float*>(add1->data), static_cast<nv_bfloat16*>(bf16->data), width, x1_row,
            res_row, eps1, eps2, factor, order1, order2);
      };
      if (order1.block == 32) {
        launch_v.template operator()<32>();
        return;
      }
      if (order1.block == 128) {
        launch_v.template operator()<128>();
        return;
      }
      if (order1.block == 256) {
        launch_v.template operator()<256>();
        return;
      }
      if (order1.block == 512) {
        launch_v.template operator()<512>();
        return;
      }
      launch_v.template operator()<kNormThreads>();
      return;
    }
    NormAddNormScaleBf16ScalarKernel<<<grid, kNormThreads, 0, ctx.stream()>>>(
        static_cast<const float*>(x1->data), static_cast<const float*>(w1->data),
        static_cast<const float*>(res->data), static_cast<const float*>(w2->data),
        static_cast<float*>(add1->data), static_cast<nv_bfloat16*>(bf16->data), width, x1_row,
        res_row, eps1, eps2, factor, order1, order2);
  });
}

struct ParallelPostNormArgs {
  const float* x_dn;
  const float* w_dn;
  const float* x_rt;
  const float* w_rt;
  const float* w_p;
  const float* res;
  const float* scalar;
  const float* w_nx;
  float* out_h;
  nv_bfloat16* out_b;
  int width;
  std::int64_t dn_row;
  std::int64_t rt_row;
  std::int64_t res_row;
  float eps_dn;
  float eps_rt;
  float eps_p;
  float eps_nx;
  RmsNormOrder order;
};

template <int kThreads, bool kHasScalar, bool kHasNextBf16>
__global__ void __launch_bounds__(kThreads)
    ParallelPostNormVecKernel(const __grid_constant__ ParallelPostNormArgs a) {
  __shared__ float shared[32];
  ggml_cuda_pdl_sync();
  const std::int64_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = a.width >> 2;
  const auto reduce_scale = [&](float tmp, float eps) __attribute__((always_inline)) {
    tmp = WarpSum(tmp);
    if ((tid & 31) == 0) shared[tid >> 5] = tmp;
    __syncthreads();
    const float sum = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
    __syncthreads();
    return RmsNormScale(sum, a.width, eps, a.order);
  };

  const auto* dn4 = reinterpret_cast<const float4*>(a.x_dn + row * a.dn_row);
  const auto* rt4 = reinterpret_cast<const float4*>(a.x_rt + row * a.rt_row);
  float4 av[4], bv[4];
  float td = 0.0f, tr = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < a.order.vpt && i < n4) {
      av[k] = dn4[i];
      bv[k] = rt4[i];
      td = RmsNormAdd4(td, av[k]);
      tr = RmsNormAdd4(tr, bv[k]);
    }
  }
  const float sc_dn = reduce_scale(td, a.eps_dn);
  const float sc_rt = reduce_scale(tr, a.eps_rt);

  const auto* wdn4 = reinterpret_cast<const float4*>(a.w_dn);
  const auto* wrt4 = reinterpret_cast<const float4*>(a.w_rt);
  float tp = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < a.order.vpt && i < n4) {
      const float4 wd = wdn4[i];
      const float4 wr = wrt4[i];
      av[k] = make_float4((sc_dn * av[k].x * wd.x) + (sc_rt * bv[k].x * wr.x),
                          (sc_dn * av[k].y * wd.y) + (sc_rt * bv[k].y * wr.y),
                          (sc_dn * av[k].z * wd.z) + (sc_rt * bv[k].z * wr.z),
                          (sc_dn * av[k].w * wd.w) + (sc_rt * bv[k].w * wr.w));
      tp = RmsNormAdd4(tp, av[k]);
    }
  }
  const float sc_p = reduce_scale(tp, a.eps_p);

  const auto* wp4 = reinterpret_cast<const float4*>(a.w_p);
  const auto* r4 = reinterpret_cast<const float4*>(a.res + row * a.res_row);
  auto* h4 = reinterpret_cast<float4*>(a.out_h + row * a.width);
  const float sc_val = kHasScalar ? a.scalar[0] : 1.0f;
  float tn = 0.0f;
  if constexpr (!kHasNextBf16) {
    ggml_cuda_pdl_lc();
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < a.order.vpt && i < n4) {
      const float4 wp = wp4[i];
      const float4 rv = r4[i];
      float4 h = make_float4(rv.x + (sc_p * av[k].x * wp.x), rv.y + (sc_p * av[k].y * wp.y),
                             rv.z + (sc_p * av[k].z * wp.z), rv.w + (sc_p * av[k].w * wp.w));
      if constexpr (kHasScalar) {
        h = make_float4(h.x * sc_val, h.y * sc_val, h.z * sc_val, h.w * sc_val);
      }
      h4[i] = h;
      if constexpr (kHasNextBf16) {
        av[k] = h;
        tn = RmsNormAdd4(tn, h);
      }
    }
  }
  if constexpr (kHasNextBf16) {
    const float sc_nx = reduce_scale(tn, a.eps_nx);
    const auto* wnx4 = reinterpret_cast<const float4*>(a.w_nx);
    auto* bf4 = reinterpret_cast<uint2*>(a.out_b + row * a.width);
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = tid + (k * kThreads);
      if (k < a.order.vpt && i < n4) {
        const float4 wn = wnx4[i];
        bf4[i] = ToBf16x4(make_float4(sc_nx * av[k].x * wn.x, sc_nx * av[k].y * wn.y,
                                      sc_nx * av[k].z * wn.z, sc_nx * av[k].w * wn.w));
      }
    }
  }
}

std::expected<void, KernelFailure> RunParallelPostNorm(LaunchContext& launch,
                                                       std::span<ggml_tensor* const> nodes) {
  if (auto checked = CheckParallelPostNorm(nodes); !checked) return checked;
  const bool has_scalar = nodes.size() >= 9;
  const bool has_next = nodes.size() == 12;
  const ggml_tensor* x_dn = nodes[0]->src[0];
  const ggml_tensor* w_dn = nodes[1]->src[0] == nodes[0] ? nodes[1]->src[1] : nodes[1]->src[0];
  const ggml_tensor* x_rt = nodes[2]->src[0];
  const ggml_tensor* w_rt = nodes[3]->src[0] == nodes[2] ? nodes[3]->src[1] : nodes[3]->src[0];
  const ggml_tensor* w_p = nodes[6]->src[0] == nodes[5] ? nodes[6]->src[1] : nodes[6]->src[0];
  const ggml_tensor* res = nodes[7]->src[0] == nodes[6] ? nodes[7]->src[1] : nodes[7]->src[0];
  const ggml_tensor* sc =
      has_scalar ? (nodes[8]->src[0] == nodes[7] ? nodes[8]->src[1] : nodes[8]->src[0]) : nullptr;
  const ggml_tensor* w_nx =
      has_next ? (nodes[10]->src[0] == nodes[9] ? nodes[10]->src[1] : nodes[10]->src[0]) : nullptr;
  ggml_tensor* out_h = has_scalar ? nodes[8] : nodes[7];
  ggml_tensor* out_b = has_next ? nodes[11] : nullptr;
  const int width = static_cast<int>(out_h->ne[0]);
  const unsigned grid = static_cast<unsigned>(out_h->ne[1]);
  const bool aligned = (width & 3) == 0 && detail::AlignedEverywhere(x_dn, 16) &&
                       detail::AlignedEverywhere(x_rt, 16) && detail::AlignedEverywhere(res, 16) &&
                       (reinterpret_cast<std::uintptr_t>(w_dn->data) & 15U) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(w_rt->data) & 15U) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(w_p->data) & 15U) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(out_h->data) & 15U) == 0 &&
                       (!has_next || ((reinterpret_cast<std::uintptr_t>(w_nx->data) & 15U) == 0 &&
                                      (reinterpret_cast<std::uintptr_t>(out_b->data) & 7U) == 0));
  const RmsNormOrder order = RmsNormOrderOf(width, aligned);
  if (!order.vec || order.vpt > 4) {
    return Refused("llmp.parallel_post_norm requires vectorized 16-byte aligned width");
  }
  ParallelPostNormArgs args{
      .x_dn = static_cast<const float*>(x_dn->data),
      .w_dn = static_cast<const float*>(w_dn->data),
      .x_rt = static_cast<const float*>(x_rt->data),
      .w_rt = static_cast<const float*>(w_rt->data),
      .w_p = static_cast<const float*>(w_p->data),
      .res = static_cast<const float*>(res->data),
      .scalar = sc != nullptr ? static_cast<const float*>(sc->data) : nullptr,
      .w_nx = w_nx != nullptr ? static_cast<const float*>(w_nx->data) : nullptr,
      .out_h = static_cast<float*>(out_h->data),
      .out_b = out_b != nullptr ? static_cast<nv_bfloat16*>(out_b->data) : nullptr,
      .width = width,
      .dn_row = static_cast<std::int64_t>(x_dn->nb[1] / sizeof(float)),
      .rt_row = static_cast<std::int64_t>(x_rt->nb[1] / sizeof(float)),
      .res_row = static_cast<std::int64_t>(res->nb[1] / sizeof(float)),
      .eps_dn = NormEps(nodes[0]),
      .eps_rt = NormEps(nodes[2]),
      .eps_p = NormEps(nodes[5]),
      .eps_nx = has_next ? NormEps(nodes[9]) : 0.0f,
      .order = order,
  };
  return launch.Run(
      base::Bytes(0), [args, grid, has_scalar, has_next](ggml_backend_cuda_context& ctx) {
        auto dispatch_t = [&]<bool kSc, bool kNx>() {
          const auto launch_p = [&](auto kernel, unsigned threads) {
            const ggml_cuda_kernel_launch_params params(dim3(grid), dim3(threads), 0, ctx.stream());
            ggml_cuda_kernel_launch(kernel, params, args);
          };
          if (args.order.block == 32) {
            launch_p(ParallelPostNormVecKernel<32, kSc, kNx>, 32U);
          } else if (args.order.block == 128) {
            launch_p(ParallelPostNormVecKernel<128, kSc, kNx>, 128U);
          } else if (args.order.block == 256) {
            launch_p(ParallelPostNormVecKernel<256, kSc, kNx>, 256U);
          } else if (args.order.block == 512) {
            launch_p(ParallelPostNormVecKernel<512, kSc, kNx>, 512U);
          } else {
            launch_p(ParallelPostNormVecKernel<kNormThreads, kSc, kNx>, kNormThreads);
          }
        };
        if (has_scalar && has_next) {
          dispatch_t.template operator()<true, true>();
        } else if (has_scalar) {
          dispatch_t.template operator()<true, false>();
        } else {
          dispatch_t.template operator()<false, false>();
        }
      });
}

struct NormAddDualNormBf16Args {
  const float* x1;
  const float* w1;
  const float* res;
  const float* wd;
  const float* wr;
  float* add_dst;
  nv_bfloat16* d_bf16;
  nv_bfloat16* r_bf16;
  int width;
  std::int64_t x1_row;
  std::int64_t res_row;
  float eps1;
  float eps_d;
  float eps_r;
  float factor;
  RmsNormOrder order1;
  RmsNormOrder order2;
};

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    NormAddDualNormBf16VecKernel(const __grid_constant__ NormAddDualNormBf16Args a) {
  __shared__ float shared[32];
  ggml_cuda_pdl_sync();
  const std::int64_t row = blockIdx.x;
  const auto* x4 = reinterpret_cast<const float4*>(a.x1 + (row * a.x1_row));
  const auto* w14 = reinterpret_cast<const float4*>(a.w1);
  const auto* r4 = reinterpret_cast<const float4*>(a.res + (row * a.res_row));
  const auto* wd4 = reinterpret_cast<const float4*>(a.wd);
  const auto* wr4 = reinterpret_cast<const float4*>(a.wr);
  auto* h4 = reinterpret_cast<float4*>(a.add_dst + (row * a.width));
  auto* dbf4 = reinterpret_cast<uint2*>(a.d_bf16 + (row * a.width));
  auto* rbf4 = reinterpret_cast<uint2*>(a.r_bf16 + (row * a.width));
  const int tid = static_cast<int>(threadIdx.x);
  const int n4 = a.width >> 2;
  float4 xv[4];
  float tmp1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < a.order1.vpt && i < n4) {
      xv[k] = x4[i];
      tmp1 = RmsNormAdd4(tmp1, xv[k]);
    }
  }
  tmp1 = WarpSum(tmp1);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp1;
  __syncthreads();
  const float sum1 = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale1 = RmsNormScale(sum1, a.width, a.eps1, a.order1);

  float4 hv[4];
  float tmp2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < a.order2.vpt && i < n4) {
      const float4 wt1 = w14[i];
      const float4 rv = r4[i];
      hv[k] = make_float4(rv.x + (scale1 * xv[k].x * wt1.x), rv.y + (scale1 * xv[k].y * wt1.y),
                          rv.z + (scale1 * xv[k].z * wt1.z), rv.w + (scale1 * xv[k].w * wt1.w));
      h4[i] = hv[k];
      tmp2 = RmsNormAdd4(tmp2, hv[k]);
    }
  }
  __syncthreads();
  tmp2 = WarpSum(tmp2);
  if ((tid & 31) == 0) shared[tid >> 5] = tmp2;
  __syncthreads();
  const float sum2 = WarpSum((tid & 31) < (kThreads >> 5) ? shared[tid & 31] : 0.0f);
  const float scale_d = RmsNormScale(sum2, a.width, a.eps_d, a.order2);
  const float scale_r =
      a.eps_r == a.eps_d ? scale_d : RmsNormScale(sum2, a.width, a.eps_r, a.order2);
  ggml_cuda_pdl_lc();
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + (k * kThreads);
    if (k < a.order2.vpt && i < n4) {
      const float4 wd = wd4[i];
      const float4 wr = wr4[i];
      dbf4[i] = ToBf16x4(make_float4(scale_d * hv[k].x * wd.x, scale_d * hv[k].y * wd.y,
                                     scale_d * hv[k].z * wd.z, scale_d * hv[k].w * wd.w));
      rbf4[i] = ToBf16x4(make_float4(
          (scale_r * hv[k].x) * a.factor * wr.x, (scale_r * hv[k].y) * a.factor * wr.y,
          (scale_r * hv[k].z) * a.factor * wr.z, (scale_r * hv[k].w) * a.factor * wr.w));
    }
  }
}

std::expected<void, KernelFailure> RunNormAddDualNormBf16(LaunchContext& launch,
                                                          std::span<ggml_tensor* const> nodes) {
  if (auto checked = CheckNormAddDualNormBf16(nodes); !checked) return checked;
  const ggml_tensor* norm1 = nodes[0];
  const ggml_tensor* mul1 = nodes[1];
  ggml_tensor* add1 = nodes[2];
  const ggml_tensor* d_norm = nodes[3];
  const ggml_tensor* d_mul = nodes[4];
  ggml_tensor* d_bf16 = nodes[5];
  const ggml_tensor* r_norm = nodes[6];
  const ggml_tensor* r_scale = nodes[7];
  const ggml_tensor* r_mul = nodes[8];
  ggml_tensor* r_bf16 = nodes[9];
  const ggml_tensor* x1 = norm1->src[0];
  const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
  const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
  const ggml_tensor* wd = d_mul->src[0] == d_norm ? d_mul->src[1] : d_mul->src[0];
  const ggml_tensor* wr = r_mul->src[0] == r_scale ? r_mul->src[1] : r_mul->src[0];
  float factor = 1.0f;
  std::memcpy(&factor, r_scale->op_params, sizeof(float));
  const int width = static_cast<int>(add1->ne[0]);
  const unsigned grid = static_cast<unsigned>(add1->ne[1]);
  const bool aligned1 = detail::AlignedEverywhere(x1, 16) &&
                        (reinterpret_cast<std::uintptr_t>(norm1->data) & 15U) == 0;
  const bool aligned2 = detail::AlignedEverywhere(add1, 16) &&
                        (reinterpret_cast<std::uintptr_t>(d_norm->data) & 15U) == 0 &&
                        (reinterpret_cast<std::uintptr_t>(r_norm->data) & 15U) == 0;
  const RmsNormOrder order1 = RmsNormOrderOf(width, aligned1);
  const RmsNormOrder order2 = RmsNormOrderOf(width, aligned2);
  if (!order1.vec || !order2.vec || order1.block != order2.block || order1.vpt > 4 ||
      order2.vpt > 4 || (width & 3) != 0 || !detail::AlignedEverywhere(x1, 16) ||
      !detail::AlignedEverywhere(res, 16) ||
      (reinterpret_cast<std::uintptr_t>(w1->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(wd->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(wr->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(add1->data) & 15U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(d_bf16->data) & 7U) != 0 ||
      (reinterpret_cast<std::uintptr_t>(r_bf16->data) & 7U) != 0) {
    return Refused("llmp.norm_add_dual_norm_bf16 requires vectorized 16-byte aligned width");
  }
  NormAddDualNormBf16Args args{
      .x1 = static_cast<const float*>(x1->data),
      .w1 = static_cast<const float*>(w1->data),
      .res = static_cast<const float*>(res->data),
      .wd = static_cast<const float*>(wd->data),
      .wr = static_cast<const float*>(wr->data),
      .add_dst = static_cast<float*>(add1->data),
      .d_bf16 = static_cast<nv_bfloat16*>(d_bf16->data),
      .r_bf16 = static_cast<nv_bfloat16*>(r_bf16->data),
      .width = width,
      .x1_row = static_cast<std::int64_t>(x1->nb[1] / sizeof(float)),
      .res_row = static_cast<std::int64_t>(res->nb[1] / sizeof(float)),
      .eps1 = NormEps(norm1),
      .eps_d = NormEps(d_norm),
      .eps_r = NormEps(r_norm),
      .factor = factor,
      .order1 = order1,
      .order2 = order2,
  };
  return launch.Run(base::Bytes(0), [args, grid](ggml_backend_cuda_context& ctx) {
    const auto launch_d = [&](auto kernel, unsigned threads) {
      const ggml_cuda_kernel_launch_params params(dim3(grid), dim3(threads), 0, ctx.stream());
      ggml_cuda_kernel_launch(kernel, params, args);
    };
    if (args.order1.block == 32) {
      launch_d(NormAddDualNormBf16VecKernel<32>, 32U);
    } else if (args.order1.block == 128) {
      launch_d(NormAddDualNormBf16VecKernel<128>, 128U);
    } else if (args.order1.block == 256) {
      launch_d(NormAddDualNormBf16VecKernel<256>, 256U);
    } else if (args.order1.block == 512) {
      launch_d(NormAddDualNormBf16VecKernel<512>, 512U);
    } else {
      launch_d(NormAddDualNormBf16VecKernel<kNormThreads>, kNormThreads);
    }
  });
}

}  // namespace llmp::kernels::ggml
