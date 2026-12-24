// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Llmpalooza's fusions of Qwen3.8's hyper-connection and MoE-output elementwise
// work, the BF16 conversion and the BF16 product (llmp_ops.h). Each
// kernel repeats the arithmetic of the GGML nodes it replaces, operation by
// operation in their order, so that its result is theirs bit for bit: this
// file builds with GGML's device flags (-use_fast_math, as its own units,
// third_party/patches/ggml/0002), writes GGML's expressions for the
// functions (op_sigmoid, ggml_cuda_op_silu_single, scale_f32's
// scale · x + bias), reduces each norm as rms_norm_f32 does (its float4 or
// scalar order, rms_norm_order.cuh), and
// writes a product that GGML computes in a node of its own and then adds
// with __fmul_rn, which is never contracted into a multiply-add.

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

namespace llmp::kernels::ggml {
namespace {

std::unexpected<KernelFailure> Refused(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

constexpr int kThreads = 256;
constexpr int kGdnColumns = 4;      // value columns a warp of the recurrence keeps
constexpr int kNormThreads = 1024;  // rms_norm_f32's block for rows of 1,024 or more
constexpr int kMaxStreams = 8;      // scales resident per block in the small-stream schedule

// GGML's op_sigmoid and ggml_cuda_op_silu_single.
__device__ __forceinline__ float Sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float Silu(float x) { return x / (1.0f + expf(-x)); }
// scale_f32: scale · x + bias, the bias a kernel argument as there (ggml_scale's
// 0), so that it is not folded away.
__device__ __forceinline__ float Scale(float x, float scale, float bias) {
  return scale * x + bias;
}

// GGML's warp_reduce_sum over 32 lanes.
__device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
  }
  return x;
}

// rms_norm_f32's scale of a row of n floats, from a block of 1,024 threads:
// each thread's sum of squares in `order` (rms_norm_order.cuh), then GGML's
// block_reduce (a warp sum, each warp's sum through shared memory, a warp
// sum of those), then rsqrtf(mean + eps) as the variant compiles it
// (RmsNormScale: a multiply-add in some variants, a multiply then an add in
// others), written out since the compiler would not contract it the same way
// where only one thread uses the result. Every thread returns it; `shared` is
// free again when it returns.
__device__ float RowScale(const float* __restrict__ x, int n, float eps, float* shared,
                          RmsNormOrder order) {
  const int tid = static_cast<int>(threadIdx.x);
  float tmp = RmsNormPartial(x, n, order, tid);
  tmp = WarpSum(tmp);
  if (tid % 32 == 0) {
    shared[tid / 32] = tmp;
  }
  __syncthreads();
  tmp = WarpSum(shared[tid % 32]);
  __syncthreads();
  return RmsNormScale(tmp, n, eps, order);
}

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

__device__ __forceinline__ float4 Bf16x4(uint2 raw);
__device__ __forceinline__ uint2 ToBf16x4(float4 v);
__device__ __forceinline__ uint2 ToF16x4(float4 v);

__device__ __forceinline__ float4 F16x4(uint2 raw) {
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// res + out · (2 · sigmoid(inject / hc)), four columns a thread.
__global__ void HcCombineKernel(const float4* __restrict__ res, const float4* __restrict__ out,
                                const float* __restrict__ inject, float4* __restrict__ dst,
                                int width4, int hc, std::int64_t n4, float inv_hc, float bias,
                                bool bf16_in = false, bool bf16_out = false) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= n4) {
    return;
  }
  const std::int64_t row = i / width4;  // t · hc + k
  const std::int64_t c4 = i % width4;
  const std::int64_t t = row / hc;
  const float w = Scale(Sigmoid(Scale(inject[row], inv_hc, bias)), 2.0f, bias);
  const float4 b = out[(t * width4) + c4];
  const float4 r = bf16_in ? Bf16x4(reinterpret_cast<const uint2*>(res)[i]) : res[i];
  const float4 res_out = make_float4(r.x + __fmul_rn(b.x, w), r.y + __fmul_rn(b.y, w),
                                     r.z + __fmul_rn(b.z, w), r.w + __fmul_rn(b.w, w));
  if (bf16_out) {
    reinterpret_cast<uint2*>(dst)[i] = ToBf16x4(res_out);
  } else {
    dst[i] = res_out;
  }
}

template <typename T>
__device__ __forceinline__ T Store(float v);
template <>
__device__ __forceinline__ float Store<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ nv_bfloat16 Store<nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half Store<__half>(float v) {
  return __float2half_rn(v);
}

// Vectorized BF16-input HC RMSNorm (full F32 arithmetic, float4 output).
template <typename T>
__global__ void __launch_bounds__(kNormThreads)
    HcNormBf16InKernel(const uint2* __restrict__ x, const float4* __restrict__ weight,
                       T* __restrict__ dst, int width4, int hc, float eps) {
  __shared__ float shared[32];
  const std::int64_t row = (static_cast<std::int64_t>(blockIdx.x) * hc) + blockIdx.y;
  const uint2* xr = x + (row * width4);
  const float4* wk = weight + (static_cast<std::int64_t>(blockIdx.y) * width4);
  float sum = 0.0f;
  for (int c4 = static_cast<int>(threadIdx.x); c4 < width4; c4 += kNormThreads) {
    const float4 v = Bf16x4(xr[c4]);
    sum = fmaf(v.x, v.x, sum);
    sum = fmaf(v.y, v.y, sum);
    sum = fmaf(v.z, v.z, sum);
    sum = fmaf(v.w, v.w, sum);
  }
  sum = WarpSum(sum);
  if ((threadIdx.x & 31U) == 0U) {
    shared[threadIdx.x >> 5U] = sum;
  }
  __syncthreads();
  sum = WarpSum(shared[threadIdx.x & 31U]);
  __syncthreads();
  const float scale = rsqrtf((sum / static_cast<float>(width4 * 4)) + eps);
  if constexpr (std::is_same_v<T, float>) {
    float4* out4 = reinterpret_cast<float4*>(dst) + (row * width4);
    for (int c4 = static_cast<int>(threadIdx.x); c4 < width4; c4 += kNormThreads) {
      const float4 v = Bf16x4(xr[c4]);
      const float4 w = wk[c4];
      out4[c4] =
          make_float4(scale * v.x * w.x, scale * v.y * w.y, scale * v.z * w.z, scale * v.w * w.w);
    }
  } else {
    uint2* out2 = reinterpret_cast<uint2*>(dst) + (row * width4);
    for (int c4 = static_cast<int>(threadIdx.x); c4 < width4; c4 += kNormThreads) {
      const float4 v = Bf16x4(xr[c4]);
      const float4 w = wk[c4];
      out2[c4] = ToBf16x4(
          make_float4(scale * v.x * w.x, scale * v.y * w.y, scale * v.z * w.z, scale * v.w * w.w));
    }
  }
}

// One stream of one token a block: rms_norm, then times the weight.
template <typename T>
__global__ void __launch_bounds__(kNormThreads)
    HcNormKernel(const float* __restrict__ x, const float* __restrict__ weight, T* __restrict__ dst,
                 int width, int hc, float eps, RmsNormOrder order) {
  __shared__ float shared[32];
  const std::int64_t row = (static_cast<std::int64_t>(blockIdx.x) * hc) + blockIdx.y;
  const float* xr = x + (row * width);
  const float* wk = weight + (static_cast<std::int64_t>(blockIdx.y) * width);
  T* out = dst + (row * width);
  const float scale = RowScale(xr, width, eps, shared, order);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    out[c] = Store<T>(scale * xr[c] * wk[c]);
  }
}

// llmp.rms_norm_mul_f16: ggml.rms_norm_mul.fused's rows (rms_norm_f32 with
// do_multiply: (scale · x) · w, the sum in GGML's order, rms_norm_order.cuh)
// and ggml.convert's round-to-nearest F16 copy of them (cpy_f32_f16's
// __float2half), one row a block: the norm before a trellis product's F16
// Q35-MLX-PF4 / W37A: fused rms_norm_mul + BF16/F16 conversion (and optional
// residual add). Fast float4 single-pass variant when operands are 16-byte
// aligned and RmsNormOrder uses vec (vpt <= 4, covering widths up to 16,384);
// scalar fallback for arbitrary widths or unaligned rows. Bit-identical to
// ggml.add + ggml.rms_norm_mul.fused + llmp.bf16 / ggml.convert(F16).
__device__ __forceinline__ uint2 ToBf16x4(float4 v);
__device__ __forceinline__ uint2 ToF16x4(float4 v);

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
template <bool kBf16In>
__global__ void __launch_bounds__(kNormThreads)
    HcMixVecKernel(const void* __restrict__ x_raw, const float4* __restrict__ weight,
                   const float4* __restrict__ gate, float4* __restrict__ dst, int width4, int hc,
                   float eps, float inv_hc, float bias) {
  __shared__ float shared[32];
  __shared__ float scales[kMaxStreams];
  const std::int64_t t = blockIdx.x;
  const std::int64_t stride4 = static_cast<std::int64_t>(hc) * width4;
  const float4* gt = gate + (t * stride4);
  for (int k = 0; k < hc; ++k) {
    const std::int64_t base4 = (t * stride4) + (static_cast<std::int64_t>(k) * width4);
    float sum = 0.0f;
    for (int c4 = static_cast<int>(threadIdx.x); c4 < width4; c4 += kNormThreads) {
      const float4 v = kBf16In ? Bf16x4(static_cast<const uint2*>(x_raw)[base4 + c4])
                               : static_cast<const float4*>(x_raw)[base4 + c4];
      sum = fmaf(v.x, v.x, sum);
      sum = fmaf(v.y, v.y, sum);
      sum = fmaf(v.z, v.z, sum);
      sum = fmaf(v.w, v.w, sum);
    }
    sum = WarpSum(sum);
    if ((threadIdx.x & 31U) == 0U) {
      shared[threadIdx.x >> 5U] = sum;
    }
    __syncthreads();
    sum = WarpSum(shared[threadIdx.x & 31U]);
    __syncthreads();
    if (threadIdx.x == 0) {
      scales[k] = rsqrtf((sum / static_cast<float>(width4 * 4)) + eps);
    }
  }
  __syncthreads();
  for (int c4 = static_cast<int>(threadIdx.x); c4 < width4; c4 += kNormThreads) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < hc; ++k) {
      const std::int64_t at4 = (static_cast<std::int64_t>(k) * width4) + c4;
      const float4 xv = kBf16In ? Bf16x4(static_cast<const uint2*>(x_raw)[(t * stride4) + at4])
                                : static_cast<const float4*>(x_raw)[(t * stride4) + at4];
      const float4 wv = weight[at4];
      const float4 gv = gt[at4];
      const float s = scales[k];
      const float gx = __fmul_rn(s * xv.x * wv.x, Sigmoid(gv.x));
      const float gy = __fmul_rn(s * xv.y * wv.y, Sigmoid(gv.y));
      const float gz = __fmul_rn(s * xv.z * wv.z, Sigmoid(gv.z));
      const float gw = __fmul_rn(s * xv.w * wv.w, Sigmoid(gv.w));
      if (k == 0) {
        acc = make_float4(gx, gy, gz, gw);
      } else {
        acc.x += gx;
        acc.y += gy;
        acc.z += gz;
        acc.w += gw;
      }
    }
    dst[(t * width4) + c4] = make_float4(Scale(acc.x, inv_hc, bias), Scale(acc.y, inv_hc, bias),
                                         Scale(acc.z, inv_hc, bias), Scale(acc.w, inv_hc, bias));
  }
}

// One token a block: each stream's norm scale, then the gated streams
// folded in order and scaled by 1 / hc.
__global__ void __launch_bounds__(kNormThreads)
    HcMixKernel(const float* __restrict__ x, const float* __restrict__ weight,
                const float* __restrict__ gate, float* __restrict__ dst, int width, int hc,
                float eps, float inv_hc, float bias, RmsNormOrder order) {
  __shared__ float shared[32];
  __shared__ float scales[kMaxStreams];
  const std::int64_t t = blockIdx.x;
  const std::int64_t stride = static_cast<std::int64_t>(hc) * width;
  const float* xt = x + (t * stride);
  const float* gt = gate + (t * stride);
  for (int k = 0; k < hc; ++k) {
    const float s =
        RowScale(xt + (static_cast<std::int64_t>(k) * width), width, eps, shared, order);
    if (threadIdx.x == 0) {
      scales[k] = s;
    }
  }
  __syncthreads();
  for (int c = static_cast<int>(threadIdx.x); c < width; c += kNormThreads) {
    float acc = 0.0f;
    for (int k = 0; k < hc; ++k) {
      const std::int64_t at = (static_cast<std::int64_t>(k) * width) + c;
      const float xn = scales[k] * xt[at] * weight[at];
      const float gated = __fmul_rn(xn, Sigmoid(gt[at]));
      acc = k == 0 ? gated : acc + gated;
    }
    dst[(t * width) + c] = Scale(acc, inv_hc, bias);
  }
}

// The generic schedules use the same reduction as GGML (rms_norm_order.cuh)
// from 256 threads below 1024 columns, 1024 otherwise: at least the block
// GGML's order takes. Wide indices and bounded grids cover complete
// tensors; no array or launch dimension is sized by the logical stream count.
template <int Threads>
__device__ float HcRowScaleWide(const float* x, std::int64_t width, float eps, float* shared,
                                RmsNormOrder order) {
  const int tid = static_cast<int>(threadIdx.x);
  float sum = RmsNormPartial(x, width, order, tid);
  sum = WarpSum(sum);
  if (tid % 32 == 0) shared[tid / 32] = sum;
  __syncthreads();
  sum = WarpSum(tid % 32 < Threads / 32 ? shared[tid % 32] : 0.0f);
  __syncthreads();
  return RmsNormScale(sum, width, eps, order);
}

template <typename T, int Threads>
__global__ void __launch_bounds__(Threads)
    HcNormWideKernel(const float* __restrict__ x, const float* __restrict__ weight,
                     T* __restrict__ dst, std::int64_t width, std::int64_t hc,
                     std::int64_t stream_rows, float eps, RmsNormOrder order) {
  __shared__ float shared[32];
  for (std::int64_t row = blockIdx.x; row < stream_rows; row += gridDim.x) {
    const float* xr = x + row * width;
    const float* wk = weight + (row % hc) * width;
    const float scale = HcRowScaleWide<Threads>(xr, width, eps, shared, order);
    for (std::int64_t c = threadIdx.x; c < width; c += Threads)
      dst[row * width + c] = Store<T>(scale * xr[c] * wk[c]);
    __syncthreads();
  }
}

template <int Threads>
__global__ void __launch_bounds__(Threads)
    HcMixWideKernel(const float* __restrict__ x, const float* __restrict__ weight,
                    const float* __restrict__ gate, float* __restrict__ dst, std::int64_t width,
                    std::int64_t hc, std::int64_t rows, float eps, float inv_hc, float bias,
                    RmsNormOrder order) {
  __shared__ float shared[32];
  __shared__ float scales[kMaxStreams];
  const std::int64_t stride = width * hc;
  for (std::int64_t t = blockIdx.x; t < rows; t += gridDim.x) {
    const float* xt = x + t * stride;
    const float* gt = gate + t * stride;
    float* out = dst + t * width;
    // Partial sums are stored in the output in F32, as each ordinary ADD
    // materializes them. Only the final chunk applies the stream reciprocal.
    for (std::int64_t first = 0; first < hc; first += kMaxStreams) {
      const int count = static_cast<int>(hc - first < kMaxStreams ? hc - first : kMaxStreams);
      for (int k = 0; k < count; ++k) {
        const float scale =
            HcRowScaleWide<Threads>(xt + (first + k) * width, width, eps, shared, order);
        if (threadIdx.x == 0) scales[k] = scale;
      }
      __syncthreads();
      for (std::int64_t c = threadIdx.x; c < width; c += Threads) {
        float acc = first == 0 ? 0.0f : out[c];
        for (int k = 0; k < count; ++k) {
          const std::int64_t at = (first + k) * width + c;
          const float xn = scales[k] * xt[at] * weight[at];
          const float gated = __fmul_rn(xn, Sigmoid(gt[at]));
          acc = first == 0 && k == 0 ? gated : acc + gated;
        }
        out[c] = first + count == hc ? Scale(acc, inv_hc, bias) : acc;
      }
      __syncthreads();
    }
  }
}

// The original schedule's signed column increments and physical grid bounds.
// This is an implementation choice, never an admission limit.
bool HcSmallSchedule(const ggml_tensor* x) {
  return x->ne[0] >= kNormThreads && x->ne[0] <= INT32_MAX - kNormThreads &&
         x->ne[1] <= kMaxStreams && x->ne[2] <= INT32_MAX;
}

// GGML's rms_norm order for the rows of x (rms_norm_order.cuh): its float4
// variant needs x, and the multiplier the norm is fused with, 16-byte
// aligned at every stride (ggml_cuda_is_aligned).
RmsNormOrder NormOrder(const ggml_tensor* x, const ggml_tensor* weight) {
  return RmsNormOrderOf(x->ne[0], detail::AlignedEverywhere(x, 16) &&
                                      (weight == nullptr || detail::AlignedEverywhere(weight, 16)));
}

__device__ __forceinline__ float ExpertScale(const float* __restrict__ scales, std::int32_t id,
                                             int experts) {
  return id >= 0 && id < experts ? scales[id] : __uint_as_float(0x7fc00000u);
}

// silu(gate · s_gate[e]) · (up · s_up[e]), four columns a thread.
__global__ void MoeGluKernel(const float4* __restrict__ gate, const float4* __restrict__ up,
                             const std::int32_t* __restrict__ ids,
                             const float* __restrict__ gate_scale,
                             const float* __restrict__ up_scale, float4* __restrict__ dst, int n4,
                             int used, int ids_stride, int experts, std::int64_t total4) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= total4) {
    return;
  }
  const std::int64_t row = i / n4;  // t · used + j
  const std::int64_t t = row / used;
  const std::int64_t j = row % used;
  const std::int32_t id = ids[(t * ids_stride) + j];
  const float gs = ExpertScale(gate_scale, id, experts);
  const float us = ExpertScale(up_scale, id, experts);
  const float4 g = gate[i];
  const float4 u = up[i];
  dst[i] = make_float4(Silu(g.x * gs) * (u.x * us), Silu(g.y * gs) * (u.y * us),
                       Silu(g.z * gs) * (u.z * us), Silu(g.w * gs) * (u.w * us));
}

// relu(up · s_up[e])^2, four columns a thread.
template <bool kBf16Out>
__global__ void MoeRelu2Kernel(const float4* __restrict__ up, const std::int32_t* __restrict__ ids,
                               const float* __restrict__ up_scale, void* __restrict__ dst_raw,
                               int n4, int used, int ids_stride, int experts, std::int64_t total4) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= total4) {
    return;
  }
  const std::int64_t row = i / n4;
  const std::int64_t t = row / used;
  const std::int64_t j = row % used;
  const std::int32_t id = ids[(t * ids_stride) + j];
  const float us = ExpertScale(up_scale, id, experts);
  const float4 u = up[i];
  const float rx = fmaxf(u.x * us, 0.0f);
  const float ry = fmaxf(u.y * us, 0.0f);
  const float rz = fmaxf(u.z * us, 0.0f);
  const float rw = fmaxf(u.w * us, 0.0f);
  const float y0 = rx * rx;
  const float y1 = ry * ry;
  const float y2 = rz * rz;
  const float y3 = rw * rw;
  if constexpr (kBf16Out) {
    const nv_bfloat162 lo = __float22bfloat162_rn(make_float2(y0, y1));
    const nv_bfloat162 hi = __float22bfloat162_rn(make_float2(y2, y3));
    uint2 packed{};
    memcpy(&packed.x, &lo, sizeof(packed.x));
    memcpy(&packed.y, &hi, sizeof(packed.y));
    static_cast<uint2*>(dst_raw)[i] = packed;
  } else {
    static_cast<float4*>(dst_raw)[i] = make_float4(y0, y1, y2, y3);
  }
}

// Σ_j (down_j · s_down[e_j]) · w_j in expert order, plus shared ·
// sigmoid(shared gate), four columns a thread. Without scales (null: a GGUF
// checkpoint's experts) Σ_j down_j · w_j, GGML's unfused nodes' arithmetic
// (a product by the weight, the slots added in order). Without weights or
// a shared gate (null: input-scaled routing, an ungated shared expert)
// each is 1, an exact product.
template <bool kBf16Down>
__device__ __forceinline__ float4 MoeCombineAccum(
    const void* __restrict__ down_raw, const std::int32_t* __restrict__ ids,
    const float* __restrict__ down_scale, const float* __restrict__ weights,
    const float4* __restrict__ shared, const float* __restrict__ shared_gate, std::int64_t i,
    std::int64_t t, std::int64_t c4, int width4, int used, int ids_stride, int experts) {
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int j = 0; j < used; ++j) {
    const float w = weights != nullptr ? weights[(t * used) + j] : 1.0f;
    const std::int64_t idx = (((t * used) + j) * width4) + c4;
    float4 d;
    if constexpr (kBf16Down) {
      const uint2 raw = static_cast<const uint2*>(down_raw)[idx];
      nv_bfloat162 p0;
      nv_bfloat162 p1;
      memcpy(&p0, &raw.x, sizeof(p0));
      memcpy(&p1, &raw.y, sizeof(p1));
      const float2 f0 = __bfloat1622float2(p0);
      const float2 f1 = __bfloat1622float2(p1);
      d = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
      d = static_cast<const float4*>(down_raw)[idx];
    }
    float4 e;
    if (down_scale == nullptr) {
      e = make_float4(__fmul_rn(d.x, w), __fmul_rn(d.y, w), __fmul_rn(d.z, w), __fmul_rn(d.w, w));
    } else {
      const float ds = ExpertScale(down_scale, ids[(t * ids_stride) + j], experts);
      e = make_float4(__fmul_rn(d.x * ds, w), __fmul_rn(d.y * ds, w), __fmul_rn(d.z * ds, w),
                      __fmul_rn(d.w * ds, w));
    }
    if (j == 0) {
      acc = e;
    } else {
      acc = make_float4(acc.x + e.x, acc.y + e.y, acc.z + e.z, acc.w + e.w);
    }
  }
  if (shared != nullptr) {
    const float g = shared_gate != nullptr ? Sigmoid(shared_gate[t]) : 1.0f;
    const float4 s = shared[i];
    acc = make_float4(acc.x + __fmul_rn(s.x, g), acc.y + __fmul_rn(s.y, g),
                      acc.z + __fmul_rn(s.z, g), acc.w + __fmul_rn(s.w, g));
  }
  return acc;
}

template <bool kBf16Down, bool kHasResidual = false>
__global__ void MoeCombineKernel(const void* __restrict__ down_raw,
                                 const std::int32_t* __restrict__ ids,
                                 const float* __restrict__ down_scale,
                                 const float* __restrict__ weights,
                                 const float4* __restrict__ shared,
                                 const float* __restrict__ shared_gate, const float4* residual,
                                 float4* dst, int width4, int used, int ids_stride, int experts,
                                 std::int64_t total4) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= total4) {
    return;
  }
  const std::int64_t t = i / width4;
  const std::int64_t c4 = i % width4;
  float4 acc = MoeCombineAccum<kBf16Down>(down_raw, ids, down_scale, weights, shared, shared_gate,
                                          i, t, c4, width4, used, ids_stride, experts);
  if constexpr (kHasResidual) {
    const float4 r = residual[i];
    acc = make_float4(r.x + acc.x, r.y + acc.y, r.z + acc.z, r.w + acc.w);
  }
  dst[i] = acc;
}

template <bool kBf16Down>
__global__ void MoeCombineHcKernel(
    const void* __restrict__ down_raw, const std::int32_t* __restrict__ ids,
    const float* __restrict__ down_scale, const float* __restrict__ weights,
    const float4* __restrict__ shared, const float* __restrict__ shared_gate,
    const float4* __restrict__ res, const float* __restrict__ inject, float4* __restrict__ dst,
    int width4, int used, int ids_stride, int experts, int hc, float inv_hc, float bias,
    std::int64_t total4, bool bf16_in = false, bool bf16_out = false) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= total4) {
    return;
  }
  const std::int64_t t = i / width4;
  const std::int64_t c4 = i % width4;
  const float4 acc =
      MoeCombineAccum<kBf16Down>(down_raw, ids, down_scale, weights, shared, shared_gate, i, t, c4,
                                 width4, used, ids_stride, experts);
  for (int k = 0; k < hc; ++k) {
    const std::int64_t row = (t * hc) + k;
    const float w = Scale(Sigmoid(Scale(inject[row], inv_hc, bias)), 2.0f, bias);
    const std::int64_t idx = (row * width4) + c4;
    const float4 r = bf16_in ? Bf16x4(reinterpret_cast<const uint2*>(res)[idx]) : res[idx];
    const float4 out_v = make_float4(r.x + __fmul_rn(acc.x, w), r.y + __fmul_rn(acc.y, w),
                                     r.z + __fmul_rn(acc.z, w), r.w + __fmul_rn(acc.w, w));
    if (bf16_out) {
      reinterpret_cast<uint2*>(dst)[idx] = ToBf16x4(out_v);
    } else {
      dst[idx] = out_v;
    }
  }
}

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

// The fast path's hyper-connections (llmp_ops.h llmp.hc.prep, .lo and
// .mix_bf16): not GGML's order of operations, so not bit for bit.

// Four BF16 values (8 bytes) as floats, and back.
__device__ __forceinline__ float4 Bf16x4(uint2 raw) {
  return make_float4(__uint_as_float(raw.x << 16U), __uint_as_float(raw.x & 0xffff0000U),
                     __uint_as_float(raw.y << 16U), __uint_as_float(raw.y & 0xffff0000U));
}
__device__ __forceinline__ uint2 ToBf16x4(float4 v) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const std::uint32_t*>(&lo),
                    *reinterpret_cast<const std::uint32_t*>(&hi));
}
__device__ __forceinline__ uint2 ToF16x4(float4 v) {
  const __half2 lo = __floats2half2_rn(v.x, v.y);
  const __half2 hi = __floats2half2_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const std::uint32_t*>(&lo),
                    *reinterpret_cast<const std::uint32_t*>(&hi));
}
__device__ __forceinline__ float Dot4(float4 a, float4 b) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Each of `hc` per-thread values summed over the block (warps of 32, at
// most 32 of them); every thread gets the sums. `shared` holds 32 · 8.
template <int kStreams>
__device__ __forceinline__ void BlockSums(float (&v)[kStreams], int hc, float* shared) {
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int warps = static_cast<int>((blockDim.x + 31) / 32);
#pragma unroll
  for (int k = 0; k < kStreams; ++k) {
    if (k < hc) {
      const float s = WarpSum(v[k]);
      if (lane == 0) {
        shared[(warp * kStreams) + k] = s;
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < kStreams; ++k) {
    if (k < hc) {
      v[k] = WarpSum(lane < warps ? shared[(lane * kStreams) + k] : 0.0f);
    }
  }
  __syncthreads();
}

struct HcInjectDevice {
  HcInjectKind kind = HcInjectKind::kNone;
  const std::uint8_t* codes = nullptr;
  const std::uint8_t* scales = nullptr;
  const std::uint8_t* aux = nullptr;
  std::int64_t code_row_bytes = 0;
  std::int64_t scale_row_bytes = 0;
  std::int64_t aux_row_bytes = 0;
  std::int64_t wide = 0;
  int bits = 0;
  int group = 0;
  int group_shift = -1;  // log2(group) when group is a power of two, else -1
  int scale_elem = 0;
  bool zero_point = false;
};

__device__ __forceinline__ float HcDecodeAffineElem(const std::uint8_t* base, std::int64_t off,
                                                    int scale_elem) {
  if (scale_elem == 3) {
    return __ldg(reinterpret_cast<const float*>(base + off));
  }
  const auto u = __ldg(reinterpret_cast<const unsigned short*>(base + off));
  if (scale_elem == 2) {
    return __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
  }
  return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ float4 HcLoadInject4(const HcInjectDevice& w, int m, int col) {
  if (w.kind == HcInjectKind::kBf16) {
    const auto* bf = reinterpret_cast<const uint2*>(w.codes);
    const std::int64_t at = (static_cast<std::int64_t>(m) * (w.wide >> 2)) + (col >> 2);
    return Bf16x4(__ldg(bf + at));
  }
  if (w.kind == HcInjectKind::kF16) {
    const auto* fp = reinterpret_cast<const uint2*>(w.codes);
    const std::int64_t at = (static_cast<std::int64_t>(m) * (w.wide >> 2)) + (col >> 2);
    return F16x4(__ldg(fp + at));
  }
  if (w.kind == HcInjectKind::kQ8_0) {
    const std::int64_t blk = col >> 5;
    const int off = col & 31;
    const auto* b = reinterpret_cast<const block_q8_0*>(
                        w.codes + (static_cast<std::int64_t>(m) * w.code_row_bytes)) +
                    blk;
    const float d = __half2float(b->d);
    return make_float4(static_cast<float>(b->qs[off]) * d, static_cast<float>(b->qs[off + 1]) * d,
                       static_cast<float>(b->qs[off + 2]) * d,
                       static_cast<float>(b->qs[off + 3]) * d);
  }
  if (w.kind == HcInjectKind::kAffine) {
    const int g = w.group_shift >= 0 ? (col >> w.group_shift) : (col / w.group);
    const std::int64_t sr = static_cast<std::int64_t>(m) * w.scale_row_bytes;
    // Fast path for 4-bit bias-mode BF16 affine (MLX 4-bit): single 16-bit code load,
    // single 16-bit scale/bias loads, no inner branches.
    if (w.bits == 4 && !w.zero_point && w.aux != nullptr && w.scale_elem == 2) {
      const std::int64_t goff = sr + (static_cast<std::int64_t>(g) * 2);
      const float s = __uint_as_float(
          static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(w.scales + goff)))
          << 16U);
      const float b = __uint_as_float(
          static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(w.aux + goff)))
          << 16U);
      const auto* p = w.codes + (static_cast<std::int64_t>(m) * w.code_row_bytes) + (col >> 1);
      const std::uint32_t packed = __ldg(reinterpret_cast<const std::uint16_t*>(p));
      return make_float4(fmaf(s, static_cast<float>(packed & 15U), b),
                         fmaf(s, static_cast<float>((packed >> 4U) & 15U), b),
                         fmaf(s, static_cast<float>((packed >> 8U) & 15U), b),
                         fmaf(s, static_cast<float>((packed >> 12U) & 15U), b));
    }
    const std::int64_t eb = w.scale_elem == 3 ? 4 : 2;
    const float s =
        HcDecodeAffineElem(w.scales, sr + (static_cast<std::int64_t>(g) * eb), w.scale_elem);
    float b = 0.0f;
    std::int32_t z = 0;
    if (w.zero_point) {
      if (w.aux == nullptr) {
        z = static_cast<std::int32_t>(1U << (w.bits - 1));
      } else {
        const std::uint8_t* zb = w.aux + (static_cast<std::int64_t>(m) * w.aux_row_bytes);
        if (w.bits == 4) {
          const std::uint32_t byte = __ldg(zb + (g / 2));
          z = static_cast<std::int32_t>((g & 1) != 0 ? ((byte >> 4U) & 15U) : (byte & 15U));
        } else {
          z = static_cast<std::int32_t>(__ldg(zb + g));
        }
      }
    } else if (w.aux != nullptr) {
      b = HcDecodeAffineElem(w.aux, sr + (static_cast<std::int64_t>(g) * eb), w.scale_elem);
    }
    if (w.bits == 4) {
      const auto* p = w.codes + (static_cast<std::int64_t>(m) * w.code_row_bytes) + (col >> 1);
      const std::uint32_t packed = __ldg(reinterpret_cast<const std::uint16_t*>(p));
      const std::uint32_t q0 = packed & 15U;
      const std::uint32_t q1 = (packed >> 4U) & 15U;
      const std::uint32_t q2 = (packed >> 8U) & 15U;
      const std::uint32_t q3 = (packed >> 12U) & 15U;
      if (w.zero_point) {
        return make_float4(s * static_cast<float>(static_cast<std::int32_t>(q0) - z),
                           s * static_cast<float>(static_cast<std::int32_t>(q1) - z),
                           s * static_cast<float>(static_cast<std::int32_t>(q2) - z),
                           s * static_cast<float>(static_cast<std::int32_t>(q3) - z));
      }
      return make_float4(fmaf(s, static_cast<float>(q0), b), fmaf(s, static_cast<float>(q1), b),
                         fmaf(s, static_cast<float>(q2), b), fmaf(s, static_cast<float>(q3), b));
    }
    const auto* p = w.codes + (static_cast<std::int64_t>(m) * w.code_row_bytes) + col;
    const std::uint32_t packed = __ldg(reinterpret_cast<const std::uint32_t*>(p));
    const std::uint32_t q0 = packed & 255U;
    const std::uint32_t q1 = (packed >> 8U) & 255U;
    const std::uint32_t q2 = (packed >> 16U) & 255U;
    const std::uint32_t q3 = (packed >> 24U) & 255U;
    if (w.zero_point) {
      return make_float4(s * static_cast<float>(static_cast<std::int32_t>(q0) - z),
                         s * static_cast<float>(static_cast<std::int32_t>(q1) - z),
                         s * static_cast<float>(static_cast<std::int32_t>(q2) - z),
                         s * static_cast<float>(static_cast<std::int32_t>(q3) - z));
    }
    return make_float4(fmaf(s, static_cast<float>(q0), b), fmaf(s, static_cast<float>(q1), b),
                       fmaf(s, static_cast<float>(q2), b), fmaf(s, static_cast<float>(q3), b));
  }
  const int g = col >> 5;
  const std::uint64_t blocks = static_cast<std::uint64_t>(w.wide >> 5);
  const std::uint8_t sb =
      w.kind == HcInjectKind::kMxfp8Atoms
          ? __ldg(w.scales + moe::SfOffset(static_cast<std::uint64_t>(m),
                                           static_cast<std::uint64_t>(g), blocks))
          : __ldg(w.scales + (static_cast<std::int64_t>(m) * static_cast<std::int64_t>(blocks)) +
                  g);
  const float s = precision::E8m0(sb);
  const auto* p = w.codes + (static_cast<std::int64_t>(m) * w.wide) + col;
  const std::uint32_t packed = __ldg(reinterpret_cast<const std::uint32_t*>(p));
  const float2 lo = precision::E4m3x2(static_cast<std::uint16_t>(packed & 0xFFFFU));
  const float2 hi = precision::E4m3x2(static_cast<std::uint16_t>(packed >> 16U));
  return make_float4(lo.x * s, lo.y * s, hi.x * s, hi.y * s);
}

__device__ __forceinline__ float HcLoadInject1(const HcInjectDevice& w, std::int64_t m,
                                               std::int64_t col) {
  if (w.kind == HcInjectKind::kBf16) {
    const auto* bf = reinterpret_cast<const nv_bfloat16*>(w.codes);
    return __bfloat162float(bf[(m * w.wide) + col]);
  }
  if (w.kind == HcInjectKind::kF16) {
    const auto* fp = reinterpret_cast<const __half*>(w.codes);
    return __half2float(fp[(m * w.wide) + col]);
  }
  if (w.kind == HcInjectKind::kQ8_0) {
    const std::int64_t blk = col >> 5;
    const int off = static_cast<int>(col & 31);
    const auto* b = reinterpret_cast<const block_q8_0*>(w.codes + (m * w.code_row_bytes)) + blk;
    return static_cast<float>(b->qs[off]) * __half2float(b->d);
  }
  if (w.kind == HcInjectKind::kAffine) {
    const std::int64_t g = col / w.group;
    const std::int64_t sr = m * w.scale_row_bytes;
    const std::int64_t eb = w.scale_elem == 3 ? 4 : 2;
    const float s = HcDecodeAffineElem(w.scales, sr + (g * eb), w.scale_elem);
    float b = 0.0f;
    std::int32_t z = 0;
    if (w.zero_point) {
      if (w.aux == nullptr) {
        z = static_cast<std::int32_t>(1U << (w.bits - 1));
      } else {
        const std::uint8_t* zb = w.aux + (m * w.aux_row_bytes);
        if (w.bits == 4) {
          const std::uint32_t byte = __ldg(zb + (g / 2));
          z = static_cast<std::int32_t>((g & 1) != 0 ? ((byte >> 4U) & 15U) : (byte & 15U));
        } else {
          z = static_cast<std::int32_t>(__ldg(zb + g));
        }
      }
    } else if (w.aux != nullptr) {
      b = HcDecodeAffineElem(w.aux, sr + (g * eb), w.scale_elem);
    }
    std::uint32_t q = 0;
    if (w.bits == 4) {
      const std::uint32_t byte = __ldg(w.codes + (m * w.code_row_bytes) + (col / 2));
      q = (col & 1) != 0 ? (byte >> 4U) : (byte & 15U);
    } else {
      q = __ldg(w.codes + (m * w.code_row_bytes) + col);
    }
    return w.zero_point ? s * static_cast<float>(static_cast<std::int32_t>(q) - z)
                        : fmaf(s, static_cast<float>(q), b);
  }
  const std::int64_t g = col / 32;
  const std::uint64_t blocks = static_cast<std::uint64_t>(w.wide / 32);
  const std::uint8_t sb =
      w.kind == HcInjectKind::kMxfp8Atoms
          ? __ldg(w.scales + moe::SfOffset(static_cast<std::uint64_t>(m),
                                           static_cast<std::uint64_t>(g), blocks))
          : __ldg(w.scales + (m * static_cast<std::int64_t>(blocks)) + g);
  const float s = precision::E8m0(sb);
  return precision::E4m3(__ldg(w.codes + (m * w.wide) + col)) * s;
}

// A token a block, a float4 column of every stream a thread: the combine
// (res + out · 2 sigmoid(logit / hc)) if asked, each stream's RMS scale, the
// normalized streams in BF16, and the next combine's logits from them.
template <bool kCombine, bool kInject, bool kQuantInject = false>
__global__ void __launch_bounds__(1024)
    HcPrepKernel(const float4* __restrict__ x, const float4* __restrict__ norm,
                 const uint2* __restrict__ inject_w, HcInjectDevice inject_q,
                 const float4* __restrict__ out, const float* __restrict__ logits_in,
                 float4* __restrict__ streams, uint2* __restrict__ normed,
                 float* __restrict__ logits, int width, int hc, float eps, float inv_hc,
                 bool xn_f16 = false) {
  __shared__ float shared[32 * kMaxStreams];
  __shared__ float gains[kMaxStreams];
  const std::int64_t t = blockIdx.x;
  const int c4 = static_cast<int>(threadIdx.x);
  const int w4 = width / 4;
  const bool live = c4 < w4;
  const std::int64_t row = t * hc * w4;  // token t's first float4
  if constexpr (kCombine) {
    if (threadIdx.x < static_cast<unsigned>(hc)) {
      gains[threadIdx.x] = 2.0f * Sigmoid(logits_in[(t * hc) + threadIdx.x] * inv_hc);
    }
    __syncthreads();
  }
  float4 v[kMaxStreams];
  float sums[kMaxStreams];
  float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (kCombine && live) {
    o = out[(t * w4) + c4];
  }
#pragma unroll
  for (int k = 0; k < kMaxStreams; ++k) {
    sums[k] = 0.0f;
    v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (k < hc && live) {
      float4 r = x[row + (static_cast<std::int64_t>(k) * w4) + c4];
      if constexpr (kCombine) {
        const float g = gains[k];
        r = make_float4(fmaf(o.x, g, r.x), fmaf(o.y, g, r.y), fmaf(o.z, g, r.z), fmaf(o.w, g, r.w));
        streams[row + (static_cast<std::int64_t>(k) * w4) + c4] = r;
      }
      v[k] = r;
      sums[k] = Dot4(r, r);
    }
  }
  BlockSums(sums, hc, shared);
  float dots[kMaxStreams];
#pragma unroll
  for (int m = 0; m < kMaxStreams; ++m) {
    dots[m] = 0.0f;
  }
  const float inverse = 1.0f / static_cast<float>(width);
#pragma unroll
  for (int k = 0; k < kMaxStreams; ++k) {
    if (k < hc && live) {
      const float s = rsqrtf(fmaf(sums[k], inverse, eps));
      const float4 w = norm[(static_cast<std::int64_t>(k) * w4) + c4];
      const float4 xn =
          make_float4(s * v[k].x * w.x, s * v[k].y * w.y, s * v[k].z * w.z, s * v[k].w * w.w);
      normed[row + (static_cast<std::int64_t>(k) * w4) + c4] = xn_f16 ? ToF16x4(xn) : ToBf16x4(xn);
      if constexpr (kInject) {
#pragma unroll
        for (int m = 0; m < kMaxStreams; ++m) {
          if (m < hc) {
            if constexpr (kQuantInject) {
              dots[m] += Dot4(xn, HcLoadInject4(inject_q, m, (k * width) + (c4 * 4)));
            } else {
              const std::int64_t at = (static_cast<std::int64_t>(m) * hc * w4) +
                                      (static_cast<std::int64_t>(k) * w4) + c4;
              dots[m] += Dot4(xn, Bf16x4(inject_w[at]));
            }
          }
        }
      }
    }
  }
  if constexpr (kInject) {
    BlockSums(dots, hc, shared);
    if (threadIdx.x < static_cast<unsigned>(hc)) {
#pragma unroll
      for (int m = 0; m < kMaxStreams; ++m) {
        if (m == static_cast<int>(threadIdx.x)) {
          logits[(t * hc) + m] = dots[m];
        }
      }
    }
  }
}

// The decode form of HcPrepKernel (up to kHcPrepClusterTokens tokens): one
// block a token leaves all but one multiprocessor idle for 13-18 us a mix
// (nsys, spark-b, 2026-09-28), so a token takes a cluster of
// kHcPrepCluster blocks, each a slice of the float4 columns. Each block's
// partial sums (the streams' squares, then the inject dot products) go to
// its shared memory, and every block adds all the blocks' partials in block
// order through distributed shared memory, so each holds the same totals and
// the result repeats run to run. The arithmetic is HcPrepKernel's apart from
// that order of the sums.
constexpr int kHcPrepCluster = 8;
constexpr std::int64_t kHcPrepClusterTokens = 8;
template <bool kCombine, bool kInject, bool kQuantInject = false>
__global__ void __launch_bounds__(256)
    HcPrepClusterKernel(const float4* x, const float4* norm, const uint2* inject_w,
                        HcInjectDevice inject_q, const float4* out, const float* logits_in,
                        float4* __restrict__ streams, uint2* __restrict__ normed,
                        float* __restrict__ logits, int width, int hc, float eps, float inv_hc,
                        bool xn_f16 = false) {
  // Thread-block clusters are sm_90 and later: the discrete sm_86 build
  // (D-082) compiles an empty body, which RunHcPrep never launches there.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  __shared__ float shared[32 * kMaxStreams];
  __shared__ float gains[kMaxStreams];
  __shared__ float squares[kMaxStreams];  // this block's partial sums
  __shared__ float products[kMaxStreams];
  const int rank = static_cast<int>(cluster.block_rank());
  const std::int64_t t = blockIdx.y;
  const int w4 = width / 4;
  const int per = (w4 + kHcPrepCluster - 1) / kHcPrepCluster;
  const int c4 = (rank * per) + static_cast<int>(threadIdx.x);
  const bool live = static_cast<int>(threadIdx.x) < per && c4 < w4;
  const std::int64_t row = t * hc * w4;
  // The norm and inject weights the second half reads depend on nothing
  // this kernel computes: into L2 before the first exchange (and before PDL wait).
  if (live) {
    for (int k = 0; k < hc; ++k) {
      asm volatile(
          "prefetch.global.L2 [%0];" ::"l"(norm + (static_cast<std::int64_t>(k) * w4) + c4));
      if constexpr (kInject && !kQuantInject) {
        for (int m = 0; m < hc; ++m) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_w +
                                                        (static_cast<std::int64_t>(m) * hc * w4) +
                                                        (static_cast<std::int64_t>(k) * w4) + c4));
        }
      }
    }
  }
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();  // the down product after it fetches its weights meanwhile
  if constexpr (kCombine) {
    if (threadIdx.x < static_cast<unsigned>(hc)) {
      gains[threadIdx.x] = 2.0f * Sigmoid(logits_in[(t * hc) + threadIdx.x] * inv_hc);
    }
    __syncthreads();
  }
  float4 v[kMaxStreams];
  float sums[kMaxStreams];
  float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (kCombine && live) {
    o = out[(t * w4) + c4];
  }
#pragma unroll
  for (int k = 0; k < kMaxStreams; ++k) {
    sums[k] = 0.0f;
    v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (k < hc && live) {
      float4 r = x[row + (static_cast<std::int64_t>(k) * w4) + c4];
      if constexpr (kCombine) {
        const float g = gains[k];
        r = make_float4(fmaf(o.x, g, r.x), fmaf(o.y, g, r.y), fmaf(o.z, g, r.z), fmaf(o.w, g, r.w));
        streams[row + (static_cast<std::int64_t>(k) * w4) + c4] = r;
      }
      v[k] = r;
      sums[k] = Dot4(r, r);
    }
  }
  BlockSums(sums, hc, shared);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) {
      squares[k] = sums[k];
    }
  }
  cluster.sync();
#pragma unroll
  for (int k = 0; k < kMaxStreams; ++k) {
    sums[k] = 0.0f;
  }
  for (int b = 0; b < kHcPrepCluster; ++b) {
    const float* theirs = cluster.map_shared_rank(squares, b);
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) {
      if (k < hc) {
        sums[k] += theirs[k];
      }
    }
  }
  float dots[kMaxStreams];
#pragma unroll
  for (int m = 0; m < kMaxStreams; ++m) {
    dots[m] = 0.0f;
  }
  const float inverse = 1.0f / static_cast<float>(width);
#pragma unroll
  for (int k = 0; k < kMaxStreams; ++k) {
    if (k < hc && live) {
      const float s = rsqrtf(fmaf(sums[k], inverse, eps));
      const float4 w = norm[(static_cast<std::int64_t>(k) * w4) + c4];
      const float4 xn =
          make_float4(s * v[k].x * w.x, s * v[k].y * w.y, s * v[k].z * w.z, s * v[k].w * w.w);
      normed[row + (static_cast<std::int64_t>(k) * w4) + c4] = xn_f16 ? ToF16x4(xn) : ToBf16x4(xn);
      if constexpr (kInject) {
#pragma unroll
        for (int m = 0; m < kMaxStreams; ++m) {
          if (m < hc) {
            if constexpr (kQuantInject) {
              dots[m] += Dot4(xn, HcLoadInject4(inject_q, m, (k * width) + (c4 * 4)));
            } else {
              const std::int64_t at = (static_cast<std::int64_t>(m) * hc * w4) +
                                      (static_cast<std::int64_t>(k) * w4) + c4;
              dots[m] += Dot4(xn, Bf16x4(inject_w[at]));
            }
          }
        }
      }
    }
  }
  if constexpr (kInject) {
    BlockSums(dots, hc, shared);
    if (threadIdx.x == 0) {
#pragma unroll
      for (int m = 0; m < kMaxStreams; ++m) {
        products[m] = dots[m];
      }
    }
    cluster.sync();
    if (rank == 0 && threadIdx.x < static_cast<unsigned>(hc)) {
      float total = 0.0f;
      for (int b = 0; b < kHcPrepCluster; ++b) {
        total += cluster.map_shared_rank(products, b)[threadIdx.x];
      }
      logits[(t * hc) + threadIdx.x] = total;
    }
  }
  // No block leaves while another may still read its shared memory.
  cluster.sync();
#endif
}

enum class HcFastInject : int {
  kBf16 = 0,
  kMlx4Bf16 = 1,
  kGeneric = 2,
  kF16 = 3,
};

// Fast 1-CTA-per-token HcPrep kernel for hc == 4 and width <= 4096 (multiple of
// 4, <= 1024 threads/CTA): 0 cluster barriers, 0 DSMEM reads, v[4]/sums[4]/
// dots[4] in registers (STACK:0), branchless BF16 (kBf16) or F16 (kF16) or
// 4-bit MLX BF16 (kMlx4Bf16) loads, and L2 prefetch on norm + inject weights
// at entry for small token counts (kPrefetch, where weights are L2-cold).
template <bool kCombine, HcFastInject kInjectMode, bool kPrefetch>
__global__ void __launch_bounds__(1024, 1)
    HcPrepFastKernel(const float4* x, const float4* __restrict__ norm, HcInjectDevice inject_q,
                     const float4* out, const float* logits_in, float4* __restrict__ streams,
                     uint2* __restrict__ normed, float* __restrict__ logits, int width, float eps,
                     bool bf16_in = false, bool bf16_out = false, bool xn_f16 = false) {
  constexpr int kHc = 4;
  constexpr float kInvHc = 0.25f;
  __shared__ float shared[32 * kHc];
  __shared__ float gains[kHc];
  const std::int64_t t = blockIdx.x;
  const int c4 = static_cast<int>(threadIdx.x);
  const int w4 = width / 4;
  const bool live = c4 < w4;
  // Prefetch norm and inject weights into L2 before reading x when token count
  // is small (decode/verify, L2-cold). Skip for large prefill grids where the
  // weights are already L2-resident across many CTAs.
  if constexpr (kPrefetch) {
    if (live) {
      const int col_base = c4 * 4;
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(norm + (static_cast<std::int64_t>(k) * w4) + c4));
      }
      if constexpr (kInjectMode == HcFastInject::kBf16 || kInjectMode == HcFastInject::kF16) {
        const auto* bf = reinterpret_cast<const uint2*>(inject_q.codes);
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
#pragma unroll
          for (int k = 0; k < kHc; ++k) {
            asm volatile(
                "prefetch.global.L2 [%0];" ::"l"(bf + (static_cast<std::int64_t>(m) * kHc * w4) +
                                                 (static_cast<std::int64_t>(k) * w4) + c4));
          }
        }
      } else if constexpr (kInjectMode == HcFastInject::kMlx4Bf16) {
        const bool group_head = (col_base & (inject_q.group - 1)) == 0;
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
          const std::int64_t crow = static_cast<std::int64_t>(m) * inject_q.code_row_bytes;
          const std::int64_t srow = static_cast<std::int64_t>(m) * inject_q.scale_row_bytes;
#pragma unroll
          for (int k = 0; k < kHc; ++k) {
            const int col = (k * width) + col_base;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.codes + crow + (col >> 1)));
            if (group_head) {
              const std::int64_t goff =
                  srow + (static_cast<std::int64_t>(col >> inject_q.group_shift) * 2);
              asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.scales + goff));
              asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.aux + goff));
            }
          }
        }
      } else if (inject_q.kind != HcInjectKind::kQ8_0) {
        const bool is_affine = (inject_q.kind == HcInjectKind::kAffine);
        const std::int64_t c_stride = is_affine ? inject_q.code_row_bytes : inject_q.wide;
        const int c_off_base = (is_affine && inject_q.bits == 4) ? (col_base >> 1) : col_base;
        const int c_stream_step = (is_affine && inject_q.bits == 4) ? (width >> 1) : width;
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
          const std::int64_t crow = static_cast<std::int64_t>(m) * c_stride;
#pragma unroll
          for (int k = 0; k < kHc; ++k) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(
                inject_q.codes + crow + (static_cast<std::int64_t>(k) * c_stream_step) +
                c_off_base));
          }
        }
      }
    }
  }
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  if constexpr (kCombine) {
    if (threadIdx.x < kHc) {
      gains[threadIdx.x] = 2.0f * Sigmoid(logits_in[(t * kHc) + threadIdx.x] * kInvHc);
    }
    __syncthreads();
  }
  float4 v[kHc];
  float sums[kHc];
#pragma unroll
  for (int k = 0; k < kHc; ++k) {
    sums[k] = 0.0f;
    v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (live) {
    const std::int64_t off = (t * kHc * w4) + c4;
    // Batch all 4 stream reads before issuing any streaming stores to avoid
    // LPDDR5X read/write bus-turnaround bubbles on long-prompt prefill.
    if (bf16_in) {
      const auto* x_bf16 = reinterpret_cast<const uint2*>(x);
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const uint2 raw = !kPrefetch ? __ldcs(&x_bf16[off + (static_cast<std::int64_t>(k) * w4)])
                                     : x_bf16[off + (static_cast<std::int64_t>(k) * w4)];
        v[k] = Bf16x4(raw);
      }
    } else {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        if constexpr (!kPrefetch) {
          v[k] = __ldcs(&x[off + (static_cast<std::int64_t>(k) * w4)]);
        } else {
          v[k] = x[off + (static_cast<std::int64_t>(k) * w4)];
        }
      }
    }
    if constexpr (kCombine) {
      const float4 o = !kPrefetch ? __ldcs(&out[(t * w4) + c4]) : out[(t * w4) + c4];
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const float g = gains[k];
        v[k] = make_float4(fmaf(o.x, g, v[k].x), fmaf(o.y, g, v[k].y), fmaf(o.z, g, v[k].z),
                           fmaf(o.w, g, v[k].w));
      }
      if (bf16_out) {
        auto* streams_bf16 = reinterpret_cast<uint2*>(streams);
#pragma unroll
        for (int k = 0; k < kHc; ++k) {
          const uint2 packed = ToBf16x4(v[k]);
          if constexpr (!kPrefetch) {
            __stcs(&streams_bf16[off + (static_cast<std::int64_t>(k) * w4)], packed);
          } else {
            streams_bf16[off + (static_cast<std::int64_t>(k) * w4)] = packed;
          }
        }
      } else {
#pragma unroll
        for (int k = 0; k < kHc; ++k) {
          if constexpr (!kPrefetch) {
            __stcs(&streams[off + (static_cast<std::int64_t>(k) * w4)], v[k]);
          } else {
            streams[off + (static_cast<std::int64_t>(k) * w4)] = v[k];
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      sums[k] = Dot4(v[k], v[k]);
    }
  }
  BlockSums<kHc>(sums, kHc, shared);
  float dots[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float inverse = 1.0f / static_cast<float>(width);
  if (live) {
    const int col_base = c4 * 4;
    const std::int64_t off = (t * kHc * w4) + c4;
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      const float s = rsqrtf(fmaf(sums[k], inverse, eps));
      const float4 w = norm[(static_cast<std::int64_t>(k) * w4) + c4];
      const float4 xn =
          make_float4(s * v[k].x * w.x, s * v[k].y * w.y, s * v[k].z * w.z, s * v[k].w * w.w);
      const uint2 xn_half = xn_f16 ? ToF16x4(xn) : ToBf16x4(xn);
      if constexpr (!kPrefetch) {
        __stcs(&normed[off + (static_cast<std::int64_t>(k) * w4)], xn_half);
      } else {
        normed[off + (static_cast<std::int64_t>(k) * w4)] = xn_half;
      }
      const int col = (k * width) + col_base;
      if constexpr (kInjectMode == HcFastInject::kBf16 || kInjectMode == HcFastInject::kF16) {
        const auto* bf = reinterpret_cast<const uint2*>(inject_q.codes);
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
          const std::int64_t at =
              (static_cast<std::int64_t>(m) * kHc * w4) + (static_cast<std::int64_t>(k) * w4) + c4;
          const uint2 raw = __ldg(bf + at);
          dots[m] += Dot4(xn, kInjectMode == HcFastInject::kF16 ? F16x4(raw) : Bf16x4(raw));
        }
      } else if constexpr (kInjectMode == HcFastInject::kMlx4Bf16) {
        const std::uint32_t g2 = static_cast<std::uint32_t>(col >> inject_q.group_shift) * 2U;
        const std::uint32_t c_off = static_cast<std::uint32_t>(col) >> 1U;
        const std::uint32_t s_stride = static_cast<std::uint32_t>(inject_q.scale_row_bytes);
        const std::uint32_t c_stride = static_cast<std::uint32_t>(inject_q.code_row_bytes);
#pragma unroll 1
        for (int m = 0; m < kHc; ++m) {
          const std::uint32_t goff = (static_cast<std::uint32_t>(m) * s_stride) + g2;
          const float sc =
              __uint_as_float(static_cast<std::uint32_t>(__ldg(
                                  reinterpret_cast<const std::uint16_t*>(inject_q.scales + goff)))
                              << 16U);
          const float bi =
              __uint_as_float(static_cast<std::uint32_t>(__ldg(
                                  reinterpret_cast<const std::uint16_t*>(inject_q.aux + goff)))
                              << 16U);
          const auto* p = inject_q.codes + (static_cast<std::uint32_t>(m) * c_stride) + c_off;
          const std::uint32_t packed = __ldg(reinterpret_cast<const std::uint16_t*>(p));
          const float4 iw = make_float4(fmaf(sc, static_cast<float>(packed & 15U), bi),
                                        fmaf(sc, static_cast<float>((packed >> 4U) & 15U), bi),
                                        fmaf(sc, static_cast<float>((packed >> 8U) & 15U), bi),
                                        fmaf(sc, static_cast<float>((packed >> 12U) & 15U), bi));
          const float d = Dot4(xn, iw);
          if (m == 0) {
            dots[0] += d;
          } else if (m == 1) {
            dots[1] += d;
          } else if (m == 2) {
            dots[2] += d;
          } else {
            dots[3] += d;
          }
        }
      } else {
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
          dots[m] += Dot4(xn, HcLoadInject4(inject_q, m, col));
        }
      }
    }
  }
  BlockSums<kHc>(dots, kHc, shared);
  if (threadIdx.x < kHc) {
    const float val = threadIdx.x == 0   ? dots[0]
                      : threadIdx.x == 1 ? dots[1]
                      : threadIdx.x == 2 ? dots[2]
                                         : dots[3];
    logits[(t * kHc) + threadIdx.x] = val;
  }
}

// Load 8 inject weights for stream k, output m at 8-element column c8 into (iw0, iw1).
template <HcFastInject kInjectMode>
__device__ __forceinline__ void HcLoadInject8(const HcInjectDevice& inject_q, int m, int k, int c8,
                                              int w8, int width, float4& iw0, float4& iw1) {
  if constexpr (kInjectMode == HcFastInject::kBf16 || kInjectMode == HcFastInject::kF16) {
    const auto* bf = reinterpret_cast<const uint4*>(inject_q.codes);
    const std::int64_t at =
        (static_cast<std::int64_t>(m) * 4 * w8) + (static_cast<std::int64_t>(k) * w8) + c8;
    const uint4 iw = __ldg(bf + at);
    if constexpr (kInjectMode == HcFastInject::kF16) {
      iw0 = F16x4(make_uint2(iw.x, iw.y));
      iw1 = F16x4(make_uint2(iw.z, iw.w));
    } else {
      iw0 = Bf16x4(make_uint2(iw.x, iw.y));
      iw1 = Bf16x4(make_uint2(iw.z, iw.w));
    }
  } else if constexpr (kInjectMode == HcFastInject::kMlx4Bf16) {
    const int col0 = (k * width) + (c8 * 8);
    const std::uint32_t g2 = static_cast<std::uint32_t>(col0 >> inject_q.group_shift) * 2U;
    const std::uint32_t c_off = static_cast<std::uint32_t>(col0) >> 1U;
    const std::uint32_t s_stride = static_cast<std::uint32_t>(inject_q.scale_row_bytes);
    const std::uint32_t c_stride = static_cast<std::uint32_t>(inject_q.code_row_bytes);
    const std::uint32_t goff = (static_cast<std::uint32_t>(m) * s_stride) + g2;
    const float sc =
        __uint_as_float(static_cast<std::uint32_t>(
                            __ldg(reinterpret_cast<const std::uint16_t*>(inject_q.scales + goff)))
                        << 16U);
    const float bi =
        __uint_as_float(static_cast<std::uint32_t>(
                            __ldg(reinterpret_cast<const std::uint16_t*>(inject_q.aux + goff)))
                        << 16U);
    const auto* p = inject_q.codes + (static_cast<std::uint32_t>(m) * c_stride) + c_off;
    const std::uint32_t packed = __ldg(reinterpret_cast<const std::uint32_t*>(p));
    iw0 = make_float4(fmaf(sc, static_cast<float>(packed & 15U), bi),
                      fmaf(sc, static_cast<float>((packed >> 4U) & 15U), bi),
                      fmaf(sc, static_cast<float>((packed >> 8U) & 15U), bi),
                      fmaf(sc, static_cast<float>((packed >> 12U) & 15U), bi));
    iw1 = make_float4(fmaf(sc, static_cast<float>((packed >> 16U) & 15U), bi),
                      fmaf(sc, static_cast<float>((packed >> 20U) & 15U), bi),
                      fmaf(sc, static_cast<float>((packed >> 24U) & 15U), bi),
                      fmaf(sc, static_cast<float>((packed >> 28U) & 15U), bi));
  } else {
    const int col0 = (k * width) + (c8 * 8);
    if (inject_q.kind == HcInjectKind::kMxfp8Atoms || inject_q.kind == HcInjectKind::kMxfp8Split) {
      const auto* p = inject_q.codes + (static_cast<std::int64_t>(m) * inject_q.wide) + col0;
      if ((reinterpret_cast<std::uintptr_t>(p) & 7U) == 0U) {
        const int g = col0 >> 5;
        const std::uint64_t blocks = static_cast<std::uint64_t>(inject_q.wide >> 5);
        const std::uint8_t sb =
            inject_q.kind == HcInjectKind::kMxfp8Atoms
                ? __ldg(inject_q.scales + moe::SfOffset(static_cast<std::uint64_t>(m),
                                                        static_cast<std::uint64_t>(g), blocks))
                : __ldg(inject_q.scales +
                        (static_cast<std::int64_t>(m) * static_cast<std::int64_t>(blocks)) + g);
        const float s = precision::E8m0(sb);
        const uint2 packed = __ldg(reinterpret_cast<const uint2*>(p));
        const float2 lo0 = precision::E4m3x2(static_cast<std::uint16_t>(packed.x & 0xFFFFU));
        const float2 hi0 = precision::E4m3x2(static_cast<std::uint16_t>(packed.x >> 16U));
        const float2 lo1 = precision::E4m3x2(static_cast<std::uint16_t>(packed.y & 0xFFFFU));
        const float2 hi1 = precision::E4m3x2(static_cast<std::uint16_t>(packed.y >> 16U));
        iw0 = make_float4(lo0.x * s, lo0.y * s, hi0.x * s, hi0.y * s);
        iw1 = make_float4(lo1.x * s, lo1.y * s, hi1.x * s, hi1.y * s);
        return;
      }
    }
    if (inject_q.kind == HcInjectKind::kAffine && inject_q.group_shift >= 3) {
      const auto* p = inject_q.codes + (static_cast<std::int64_t>(m) * inject_q.code_row_bytes) +
                      (inject_q.bits == 4 ? (col0 >> 1) : col0);
      const std::uintptr_t align_mask = inject_q.bits == 4 ? 3U : 7U;
      if ((reinterpret_cast<std::uintptr_t>(p) & align_mask) == 0U) {
        const int g = col0 >> inject_q.group_shift;
        const std::int64_t sr = static_cast<std::int64_t>(m) * inject_q.scale_row_bytes;
        const std::int64_t eb = inject_q.scale_elem == 3 ? 4 : 2;
        const float s = HcDecodeAffineElem(
            inject_q.scales, sr + (static_cast<std::int64_t>(g) * eb), inject_q.scale_elem);
        float b = 0.0f;
        std::int32_t z = 0;
        if (inject_q.zero_point) {
          if (inject_q.aux == nullptr) {
            z = static_cast<std::int32_t>(1U << (inject_q.bits - 1));
          } else {
            const std::uint8_t* zb =
                inject_q.aux + (static_cast<std::int64_t>(m) * inject_q.aux_row_bytes);
            if (inject_q.bits == 4) {
              const std::uint32_t byte = __ldg(zb + (g / 2));
              z = static_cast<std::int32_t>((g & 1) != 0 ? ((byte >> 4U) & 15U) : (byte & 15U));
            } else {
              z = static_cast<std::int32_t>(__ldg(zb + g));
            }
          }
        } else if (inject_q.aux != nullptr) {
          b = HcDecodeAffineElem(inject_q.aux, sr + (static_cast<std::int64_t>(g) * eb),
                                 inject_q.scale_elem);
        }
        if (inject_q.bits == 4) {
          const std::uint32_t packed = __ldg(reinterpret_cast<const std::uint32_t*>(p));
          if (inject_q.zero_point) {
            iw0 = make_float4(
                s * static_cast<float>(static_cast<std::int32_t>(packed & 15U) - z),
                s * static_cast<float>(static_cast<std::int32_t>((packed >> 4U) & 15U) - z),
                s * static_cast<float>(static_cast<std::int32_t>((packed >> 8U) & 15U) - z),
                s * static_cast<float>(static_cast<std::int32_t>((packed >> 12U) & 15U) - z));
            iw1 = make_float4(
                s * static_cast<float>(static_cast<std::int32_t>((packed >> 16U) & 15U) - z),
                s * static_cast<float>(static_cast<std::int32_t>((packed >> 20U) & 15U) - z),
                s * static_cast<float>(static_cast<std::int32_t>((packed >> 24U) & 15U) - z),
                s * static_cast<float>(static_cast<std::int32_t>((packed >> 28U) & 15U) - z));
          } else {
            iw0 = make_float4(fmaf(s, static_cast<float>(packed & 15U), b),
                              fmaf(s, static_cast<float>((packed >> 4U) & 15U), b),
                              fmaf(s, static_cast<float>((packed >> 8U) & 15U), b),
                              fmaf(s, static_cast<float>((packed >> 12U) & 15U), b));
            iw1 = make_float4(fmaf(s, static_cast<float>((packed >> 16U) & 15U), b),
                              fmaf(s, static_cast<float>((packed >> 20U) & 15U), b),
                              fmaf(s, static_cast<float>((packed >> 24U) & 15U), b),
                              fmaf(s, static_cast<float>((packed >> 28U) & 15U), b));
          }
          return;
        }
        const uint2 packed = __ldg(reinterpret_cast<const uint2*>(p));
        if (inject_q.zero_point) {
          iw0 = make_float4(
              s * static_cast<float>(static_cast<std::int32_t>(packed.x & 255U) - z),
              s * static_cast<float>(static_cast<std::int32_t>((packed.x >> 8U) & 255U) - z),
              s * static_cast<float>(static_cast<std::int32_t>((packed.x >> 16U) & 255U) - z),
              s * static_cast<float>(static_cast<std::int32_t>((packed.x >> 24U) & 255U) - z));
          iw1 = make_float4(
              s * static_cast<float>(static_cast<std::int32_t>(packed.y & 255U) - z),
              s * static_cast<float>(static_cast<std::int32_t>((packed.y >> 8U) & 255U) - z),
              s * static_cast<float>(static_cast<std::int32_t>((packed.y >> 16U) & 255U) - z),
              s * static_cast<float>(static_cast<std::int32_t>((packed.y >> 24U) & 255U) - z));
        } else {
          iw0 = make_float4(fmaf(s, static_cast<float>(packed.x & 255U), b),
                            fmaf(s, static_cast<float>((packed.x >> 8U) & 255U), b),
                            fmaf(s, static_cast<float>((packed.x >> 16U) & 255U), b),
                            fmaf(s, static_cast<float>((packed.x >> 24U) & 255U), b));
          iw1 = make_float4(fmaf(s, static_cast<float>(packed.y & 255U), b),
                            fmaf(s, static_cast<float>((packed.y >> 8U) & 255U), b),
                            fmaf(s, static_cast<float>((packed.y >> 16U) & 255U), b),
                            fmaf(s, static_cast<float>((packed.y >> 24U) & 255U), b));
        }
        return;
      }
    }
    iw0 = HcLoadInject4(inject_q, m, col0);
    iw1 = HcLoadInject4(inject_q, m, col0 + 4);
  }
}

// Pre-PDL-sync L2 prefetch for inject weights (8-element-per-thread kernels).
// Uses only prefetch.global.L2 (no LDG before ACQBULK -> 0 PDL violations).
template <HcFastInject kInjectMode>
__device__ __forceinline__ void HcPrefetchInject8(const HcInjectDevice& inject_q, int c8, int w8,
                                                  int width) {
  constexpr int kHc = 4;
  if constexpr (kInjectMode == HcFastInject::kBf16 || kInjectMode == HcFastInject::kF16) {
    const auto* bf = reinterpret_cast<const uint4*>(inject_q.codes);
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(bf +
                                                      (static_cast<std::int64_t>(m) * kHc * w8) +
                                                      (static_cast<std::int64_t>(k) * w8) + c8));
      }
    }
  } else if constexpr (kInjectMode == HcFastInject::kMlx4Bf16) {
    const int col_base = c8 * 8;
    const bool group_head = (col_base & (inject_q.group - 1)) == 0;
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
      const std::int64_t crow = static_cast<std::int64_t>(m) * inject_q.code_row_bytes;
      const std::int64_t srow = static_cast<std::int64_t>(m) * inject_q.scale_row_bytes;
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const int col = (k * width) + col_base;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.codes + crow + (col >> 1)));
        if (group_head) {
          const std::int64_t goff =
              srow + (static_cast<std::int64_t>(col >> inject_q.group_shift) * 2);
          asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.scales + goff));
          asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.aux + goff));
        }
      }
    }
  } else if (inject_q.codes != nullptr) {
    const int col_base = c8 * 8;
    if (inject_q.kind == HcInjectKind::kMxfp8Atoms || inject_q.kind == HcInjectKind::kMxfp8Split) {
      const std::uint64_t blocks = static_cast<std::uint64_t>(inject_q.wide >> 5);
      const bool blk_head = (c8 & 3) == 0;
#pragma unroll
      for (int m = 0; m < kHc; ++m) {
        const std::int64_t crow = static_cast<std::int64_t>(m) * inject_q.wide;
#pragma unroll
        for (int k = 0; k < kHc; ++k) {
          const int col = (k * width) + col_base;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.codes + crow + col));
          if (blk_head && inject_q.scales != nullptr) {
            const std::uint64_t g = static_cast<std::uint64_t>(col >> 5);
            const std::uint64_t soff = inject_q.kind == HcInjectKind::kMxfp8Atoms
                                           ? moe::SfOffset(static_cast<std::uint64_t>(m), g, blocks)
                                           : (static_cast<std::uint64_t>(m) * blocks) + g;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.scales + soff));
          }
        }
      }
    } else if (inject_q.kind == HcInjectKind::kAffine) {
      const int c_off_base = (inject_q.bits == 4) ? (col_base >> 1) : col_base;
      const int c_stream_step = (inject_q.bits == 4) ? (width >> 1) : width;
      const bool group_head = inject_q.group_shift >= 0 && ((col_base & (inject_q.group - 1)) == 0);
      const std::int64_t eb = inject_q.scale_elem == 3 ? 4 : 2;
#pragma unroll
      for (int m = 0; m < kHc; ++m) {
        const std::int64_t crow = static_cast<std::int64_t>(m) * inject_q.code_row_bytes;
        const std::int64_t srow = static_cast<std::int64_t>(m) * inject_q.scale_row_bytes;
#pragma unroll
        for (int k = 0; k < kHc; ++k) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(
              inject_q.codes + crow + (static_cast<std::int64_t>(k) * c_stream_step) + c_off_base));
          if (group_head && inject_q.scales != nullptr) {
            const int g = ((k * width) + col_base) >> inject_q.group_shift;
            const std::int64_t goff = srow + (static_cast<std::int64_t>(g) * eb);
            asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.scales + goff));
            if (inject_q.aux != nullptr && !inject_q.zero_point) {
              asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.aux + goff));
            }
          }
        }
      }
    }
  }
}

// 8-element-per-thread vectorized 1-CTA-per-token HcPrepFast for all inject modes
// (width % 8 == 0, width <= 4096, hc == 4): full 16-byte uint4 loads/stores
// for BF16 streams, normed, and inject weights, and half the warps in BlockSums.
template <bool kCombine, HcFastInject kInjectMode, bool kPrefetch>
__global__ void __launch_bounds__(512, 2)
    HcPrepFast8Kernel(const float4* x, const float4* norm, HcInjectDevice inject_q,
                      const float4* out, const float* logits_in, float4* __restrict__ streams,
                      uint4* __restrict__ normed, float* __restrict__ logits, int width, float eps,
                      bool bf16_in = false, bool bf16_out = false, bool xn_f16 = false,
                      std::int64_t t_offset = 0, bool l2_normed = false) {
  constexpr int kHc = 4;
  constexpr float kInvHc = 0.25f;
  __shared__ float shared[16 * kHc];
  __shared__ float gains[kHc];
  const std::int64_t t_local = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t t = t_offset + t_local;
  const int c8 = static_cast<int>(threadIdx.x);
  const int w8 = width / 8;
  const bool live = c8 < w8;
  if constexpr (kPrefetch) {
    if (live) {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const std::int64_t n2 = ((static_cast<std::int64_t>(k) * w8) + c8) * 2;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(norm + n2));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(norm + n2 + 1));
      }
      HcPrefetchInject8<kInjectMode>(inject_q, c8, w8, width);
    }
  }
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  if constexpr (kCombine) {
    if (threadIdx.x < kHc) {
      gains[threadIdx.x] = 2.0f * Sigmoid(logits_in[(t * kHc) + threadIdx.x] * kInvHc);
    }
    __syncthreads();
  }
  float4 v0[kHc];
  float4 v1[kHc];
  float sums[kHc];
#pragma unroll
  for (int k = 0; k < kHc; ++k) {
    sums[k] = 0.0f;
    v0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    v1[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (live) {
    const std::int64_t off8 = (t * kHc * w8) + c8;
    if (bf16_in) {
      const auto* x_bf16 = reinterpret_cast<const uint4*>(x);
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const uint4 raw = !kPrefetch ? __ldcs(&x_bf16[off8 + (static_cast<std::int64_t>(k) * w8)])
                                     : x_bf16[off8 + (static_cast<std::int64_t>(k) * w8)];
        v0[k] = Bf16x4(make_uint2(raw.x, raw.y));
        v1[k] = Bf16x4(make_uint2(raw.z, raw.w));
      }
    } else {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const std::int64_t idx4 = (off8 + (static_cast<std::int64_t>(k) * w8)) * 2;
        if constexpr (!kPrefetch) {
          v0[k] = __ldcs(&x[idx4]);
          v1[k] = __ldcs(&x[idx4 + 1]);
        } else {
          v0[k] = x[idx4];
          v1[k] = x[idx4 + 1];
        }
      }
    }
    if constexpr (kCombine) {
      const std::int64_t out4 = ((t * w8) + c8) * 2;
      const float4 o0 = !kPrefetch ? __ldcs(&out[out4]) : out[out4];
      const float4 o1 = !kPrefetch ? __ldcs(&out[out4 + 1]) : out[out4 + 1];
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const float g = gains[k];
        v0[k] = make_float4(fmaf(o0.x, g, v0[k].x), fmaf(o0.y, g, v0[k].y), fmaf(o0.z, g, v0[k].z),
                            fmaf(o0.w, g, v0[k].w));
        v1[k] = make_float4(fmaf(o1.x, g, v1[k].x), fmaf(o1.y, g, v1[k].y), fmaf(o1.z, g, v1[k].z),
                            fmaf(o1.w, g, v1[k].w));
      }
      if (bf16_out) {
        auto* streams_bf16 = reinterpret_cast<uint4*>(streams);
#pragma unroll
        for (int k = 0; k < kHc; ++k) {
          const uint2 p0 = ToBf16x4(v0[k]);
          const uint2 p1 = ToBf16x4(v1[k]);
          const uint4 packed = make_uint4(p0.x, p0.y, p1.x, p1.y);
          if constexpr (!kPrefetch) {
            __stcs(&streams_bf16[off8 + (static_cast<std::int64_t>(k) * w8)], packed);
          } else {
            streams_bf16[off8 + (static_cast<std::int64_t>(k) * w8)] = packed;
          }
        }
      } else {
#pragma unroll
        for (int k = 0; k < kHc; ++k) {
          const std::int64_t idx4 = (off8 + (static_cast<std::int64_t>(k) * w8)) * 2;
          if constexpr (!kPrefetch) {
            __stcs(&streams[idx4], v0[k]);
            __stcs(&streams[idx4 + 1], v1[k]);
          } else {
            streams[idx4] = v0[k];
            streams[idx4 + 1] = v1[k];
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      sums[k] = Dot4(v0[k], v0[k]) + Dot4(v1[k], v1[k]);
    }
  }
  BlockSums<kHc>(sums, kHc, shared);
  float dots[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float inverse = 1.0f / static_cast<float>(width);
  if (live) {
    const std::int64_t norm_off8 = (t_local * kHc * w8) + c8;
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      const float s = rsqrtf(fmaf(sums[k], inverse, eps));
      const std::int64_t n2 = ((static_cast<std::int64_t>(k) * w8) + c8) * 2;
      const float4 w0 = norm[n2];
      const float4 w1 = norm[n2 + 1];
      const float4 xn0 = make_float4(s * v0[k].x * w0.x, s * v0[k].y * w0.y, s * v0[k].z * w0.z,
                                     s * v0[k].w * w0.w);
      const float4 xn1 = make_float4(s * v1[k].x * w1.x, s * v1[k].y * w1.y, s * v1[k].z * w1.z,
                                     s * v1[k].w * w1.w);
      const uint2 p0 = xn_f16 ? ToF16x4(xn0) : ToBf16x4(xn0);
      const uint2 p1 = xn_f16 ? ToF16x4(xn1) : ToBf16x4(xn1);
      const uint4 xn_half = make_uint4(p0.x, p0.y, p1.x, p1.y);
      if (!kPrefetch && !l2_normed) {
        __stcs(&normed[norm_off8 + (static_cast<std::int64_t>(k) * w8)], xn_half);
      } else {
        normed[norm_off8 + (static_cast<std::int64_t>(k) * w8)] = xn_half;
      }
#pragma unroll
      for (int m = 0; m < kHc; ++m) {
        float4 iw0;
        float4 iw1;
        HcLoadInject8<kInjectMode>(inject_q, m, k, c8, w8, width, iw0, iw1);
        dots[m] += Dot4(xn0, iw0) + Dot4(xn1, iw1);
      }
    }
  }
  BlockSums<kHc>(dots, kHc, shared);
  if (threadIdx.x < kHc) {
    const float val = threadIdx.x == 0   ? dots[0]
                      : threadIdx.x == 1 ? dots[1]
                      : threadIdx.x == 2 ? dots[2]
                                         : dots[3];
    logits[(t * kHc) + threadIdx.x] = val;
  }
}

// Multi-CTA thread-block cluster HcPrepFast for decode/verify (t <= 8, kClusters,
// hc == 4, width % 8 == 0): spreads each token across 8 SMs (1 warp/CTA for
// width <= 2048 -> zero intra-CTA __syncthreads()) for 8x decode memory parallelism.
template <bool kCombine, HcFastInject kInjectMode>
__global__ void __launch_bounds__(128)
    HcPrepFastCluster8Kernel(const float4* x, const float4* norm, HcInjectDevice inject_q,
                             const float4* out, const float* logits_in,
                             float4* __restrict__ streams, uint4* __restrict__ normed,
                             float* __restrict__ logits, int width, float eps, bool bf16_in,
                             bool bf16_out, bool xn_f16 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int kHc = 4;
  constexpr float kInvHc = 0.25f;
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  __shared__ float shared[4 * kHc];
  __shared__ float partial[kHc];
  __shared__ float totals[kHc];
  __shared__ float gains[kHc];
  const int cluster_dim = static_cast<int>(cluster.num_blocks());
  const int rank = static_cast<int>(cluster.block_rank());
  const std::int64_t t = blockIdx.y;
  const int w8 = width / 8;
  const int per = (w8 + cluster_dim - 1) / cluster_dim;
  const int c8 = (rank * per) + static_cast<int>(threadIdx.x);
  const bool live = static_cast<int>(threadIdx.x) < per && c8 < w8;
  if (live) {
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      const std::int64_t n2 = ((static_cast<std::int64_t>(k) * w8) + c8) * 2;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(norm + n2));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(norm + n2 + 1));
    }
    HcPrefetchInject8<kInjectMode>(inject_q, c8, w8, width);
  }
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  if constexpr (kCombine) {
    if (threadIdx.x < kHc) {
      gains[threadIdx.x] = 2.0f * Sigmoid(logits_in[(t * kHc) + threadIdx.x] * kInvHc);
    }
    if (blockDim.x > 32U) {
      __syncthreads();
    } else {
      __syncwarp();
    }
  }
  float4 v0[kHc];
  float4 v1[kHc];
  float sums[kHc];
#pragma unroll
  for (int k = 0; k < kHc; ++k) {
    sums[k] = 0.0f;
    v0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    v1[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (live) {
    const std::int64_t off8 = (t * kHc * w8) + c8;
    if (bf16_in) {
      const auto* x_bf16 = reinterpret_cast<const uint4*>(x);
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const uint4 raw = x_bf16[off8 + (static_cast<std::int64_t>(k) * w8)];
        v0[k] = Bf16x4(make_uint2(raw.x, raw.y));
        v1[k] = Bf16x4(make_uint2(raw.z, raw.w));
      }
    } else {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const std::int64_t idx4 = (off8 + (static_cast<std::int64_t>(k) * w8)) * 2;
        v0[k] = x[idx4];
        v1[k] = x[idx4 + 1];
      }
    }
    if constexpr (kCombine) {
      const std::int64_t out4 = ((t * w8) + c8) * 2;
      const float4 o0 = out[out4];
      const float4 o1 = out[out4 + 1];
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const float g = gains[k];
        v0[k] = make_float4(fmaf(o0.x, g, v0[k].x), fmaf(o0.y, g, v0[k].y), fmaf(o0.z, g, v0[k].z),
                            fmaf(o0.w, g, v0[k].w));
        v1[k] = make_float4(fmaf(o1.x, g, v1[k].x), fmaf(o1.y, g, v1[k].y), fmaf(o1.z, g, v1[k].z),
                            fmaf(o1.w, g, v1[k].w));
      }
      if (bf16_out) {
        auto* streams_bf16 = reinterpret_cast<uint4*>(streams);
#pragma unroll
        for (int k = 0; k < kHc; ++k) {
          const uint2 p0 = ToBf16x4(v0[k]);
          const uint2 p1 = ToBf16x4(v1[k]);
          streams_bf16[off8 + (static_cast<std::int64_t>(k) * w8)] =
              make_uint4(p0.x, p0.y, p1.x, p1.y);
        }
      } else {
#pragma unroll
        for (int k = 0; k < kHc; ++k) {
          const std::int64_t idx4 = (off8 + (static_cast<std::int64_t>(k) * w8)) * 2;
          streams[idx4] = v0[k];
          streams[idx4 + 1] = v1[k];
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      sums[k] = Dot4(v0[k], v0[k]) + Dot4(v1[k], v1[k]);
    }
  }
  if (blockDim.x == 32U) {
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      sums[k] = WarpSum(sums[k]);
    }
  } else {
    BlockSums<kHc>(sums, kHc, shared);
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      partial[k] = sums[k];
    }
  }
  cluster.sync();
  if (threadIdx.x < kHc) {
    float total = 0.0f;
    for (int b = 0; b < cluster_dim; ++b) {
      total += cluster.map_shared_rank(partial, b)[threadIdx.x];
    }
    totals[threadIdx.x] = total;
  }
  if (blockDim.x > 32U) {
    __syncthreads();
  } else {
    __syncwarp();
  }
  float dots[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float inverse = 1.0f / static_cast<float>(width);
  if (live) {
    const std::int64_t off8 = (t * kHc * w8) + c8;
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      const float s = rsqrtf(fmaf(totals[k], inverse, eps));
      const std::int64_t n2 = ((static_cast<std::int64_t>(k) * w8) + c8) * 2;
      const float4 w0 = norm[n2];
      const float4 w1 = norm[n2 + 1];
      const float4 xn0 = make_float4(s * v0[k].x * w0.x, s * v0[k].y * w0.y, s * v0[k].z * w0.z,
                                     s * v0[k].w * w0.w);
      const float4 xn1 = make_float4(s * v1[k].x * w1.x, s * v1[k].y * w1.y, s * v1[k].z * w1.z,
                                     s * v1[k].w * w1.w);
      const uint2 p0 = xn_f16 ? ToF16x4(xn0) : ToBf16x4(xn0);
      const uint2 p1 = xn_f16 ? ToF16x4(xn1) : ToBf16x4(xn1);
      normed[off8 + (static_cast<std::int64_t>(k) * w8)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
#pragma unroll
      for (int m = 0; m < kHc; ++m) {
        float4 iw0;
        float4 iw1;
        HcLoadInject8<kInjectMode>(inject_q, m, k, c8, w8, width, iw0, iw1);
        dots[m] += Dot4(xn0, iw0) + Dot4(xn1, iw1);
      }
    }
  }
  if (blockDim.x == 32U) {
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
      dots[m] = WarpSum(dots[m]);
    }
  } else {
    BlockSums<kHc>(dots, kHc, shared);
  }
  cluster.sync();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
      partial[m] = dots[m];
    }
  }
  cluster.sync();
  if (rank == 0 && threadIdx.x < kHc) {
    float total = 0.0f;
    for (int b = 0; b < cluster_dim; ++b) {
      total += cluster.map_shared_rank(partial, b)[threadIdx.x];
    }
    logits[(t * kHc) + threadIdx.x] = total;
  }
  cluster.sync();
#else
  (void)x;
  (void)norm;
  (void)inject_q;
  (void)out;
  (void)logits_in;
  (void)streams;
  (void)normed;
  (void)logits;
  (void)width;
  (void)eps;
  (void)bf16_in;
  (void)bf16_out;
  (void)xn_f16;
#endif
}

// Register-fused MoE combine + 4-stream HcPrepFast: eliminates the intermediate
// F32 [width, t] combine buffer round-trip and supports compact BF16 internal
// HC residual streams.
template <HcFastInject kInjectMode>
__global__ void __launch_bounds__(1024, 1)
    MoeCombineHcPrepFastKernel(const void* down_raw, const std::int32_t* ids,
                               const float* __restrict__ down_scale, const float* weights,
                               const float4* shared_exp, const float* shared_gate, int used,
                               int ids_stride, int experts, const float4* x,
                               const float4* __restrict__ norm, HcInjectDevice inject_q,
                               const float* logits_in, float4* __restrict__ streams,
                               uint2* __restrict__ normed, float* __restrict__ logits, int width,
                               float eps, bool bf16_down, bool prefetch, bool bf16_in,
                               bool bf16_out, bool xn_f16 = false) {
  constexpr int kHc = 4;
  constexpr float kInvHc = 0.25f;
  __shared__ float shared[32 * kHc];
  __shared__ float gains[kHc];
  __shared__ float s_weights[32];
  __shared__ float s_down_scale[32];
  __shared__ float s_shared_gate;
  const std::int64_t t = blockIdx.x;
  const int c4 = static_cast<int>(threadIdx.x);
  const int w4 = width / 4;
  const bool live = c4 < w4;
  const std::int64_t row = t * kHc * w4;
  if (prefetch) {
    if (live) {
      const int col_base = c4 * 4;
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(norm + (static_cast<std::int64_t>(k) * w4) + c4));
      }
      if constexpr (kInjectMode == HcFastInject::kBf16 || kInjectMode == HcFastInject::kF16) {
        const auto* bf = reinterpret_cast<const uint2*>(inject_q.codes);
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
#pragma unroll
          for (int k = 0; k < kHc; ++k) {
            asm volatile(
                "prefetch.global.L2 [%0];" ::"l"(bf + (static_cast<std::int64_t>(m) * kHc * w4) +
                                                 (static_cast<std::int64_t>(k) * w4) + c4));
          }
        }
      } else if constexpr (kInjectMode == HcFastInject::kMlx4Bf16) {
        const bool group_head = (col_base & (inject_q.group - 1)) == 0;
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
          const std::int64_t crow = static_cast<std::int64_t>(m) * inject_q.code_row_bytes;
          const std::int64_t srow = static_cast<std::int64_t>(m) * inject_q.scale_row_bytes;
#pragma unroll
          for (int k = 0; k < kHc; ++k) {
            const int col = (k * width) + col_base;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.codes + crow + (col >> 1)));
            if (group_head) {
              const std::int64_t goff =
                  srow + (static_cast<std::int64_t>(col >> inject_q.group_shift) * 2);
              asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.scales + goff));
              asm volatile("prefetch.global.L2 [%0];" ::"l"(inject_q.aux + goff));
            }
          }
        }
      } else if (inject_q.kind != HcInjectKind::kQ8_0) {
        const bool is_affine = (inject_q.kind == HcInjectKind::kAffine);
        const std::int64_t c_stride = is_affine ? inject_q.code_row_bytes : inject_q.wide;
        const int c_off_base = (is_affine && inject_q.bits == 4) ? (col_base >> 1) : col_base;
        const int c_stream_step = (is_affine && inject_q.bits == 4) ? (width >> 1) : width;
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
          const std::int64_t crow = static_cast<std::int64_t>(m) * c_stride;
#pragma unroll
          for (int k = 0; k < kHc; ++k) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(
                inject_q.codes + crow + (static_cast<std::int64_t>(k) * c_stream_step) +
                c_off_base));
          }
        }
      }
    }
  }
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  if (threadIdx.x < kHc) {
    gains[threadIdx.x] = 2.0f * Sigmoid(logits_in[(t * kHc) + threadIdx.x] * kInvHc);
  }
  if (static_cast<int>(threadIdx.x) < used) {
    const int j = static_cast<int>(threadIdx.x);
    s_weights[j] = weights != nullptr ? weights[(t * used) + j] : 1.0f;
    s_down_scale[j] =
        down_scale != nullptr ? ExpertScale(down_scale, ids[(t * ids_stride) + j], experts) : 1.0f;
  }
  if (threadIdx.x == 0) {
    s_shared_gate =
        (shared_exp != nullptr && shared_gate != nullptr) ? Sigmoid(shared_gate[t]) : 1.0f;
  }
  __syncthreads();
  float4 v[kHc];
  float sums[kHc];
#pragma unroll
  for (int k = 0; k < kHc; ++k) {
    sums[k] = 0.0f;
    v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (live) {
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < used; ++j) {
      const float w = s_weights[j];
      const std::int64_t idx = (((t * used) + j) * w4) + c4;
      float4 d;
      if (bf16_down) {
        const auto* down_bf16 = static_cast<const uint2*>(down_raw);
        const uint2 raw = !prefetch ? __ldcs(&down_bf16[idx]) : down_bf16[idx];
        d = Bf16x4(raw);
      } else {
        const auto* down_f32 = static_cast<const float4*>(down_raw);
        d = !prefetch ? __ldcs(&down_f32[idx]) : down_f32[idx];
      }
      float4 e;
      if (down_scale == nullptr) {
        e = make_float4(__fmul_rn(d.x, w), __fmul_rn(d.y, w), __fmul_rn(d.z, w), __fmul_rn(d.w, w));
      } else {
        const float ds = s_down_scale[j];
        e = make_float4(__fmul_rn(d.x * ds, w), __fmul_rn(d.y * ds, w), __fmul_rn(d.z * ds, w),
                        __fmul_rn(d.w * ds, w));
      }
      if (j == 0) {
        o = e;
      } else {
        o = make_float4(o.x + e.x, o.y + e.y, o.z + e.z, o.w + e.w);
      }
    }
    if (shared_exp != nullptr) {
      const float g = s_shared_gate;
      const float4 s = !prefetch ? __ldcs(&shared_exp[(t * w4) + c4]) : shared_exp[(t * w4) + c4];
      o = make_float4(o.x + __fmul_rn(s.x, g), o.y + __fmul_rn(s.y, g), o.z + __fmul_rn(s.z, g),
                      o.w + __fmul_rn(s.w, g));
    }
    if (bf16_in) {
      const auto* x_bf16 = reinterpret_cast<const uint2*>(x);
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const uint2 raw = !prefetch
                              ? __ldcs(&x_bf16[row + (static_cast<std::int64_t>(k) * w4) + c4])
                              : x_bf16[row + (static_cast<std::int64_t>(k) * w4) + c4];
        v[k] = Bf16x4(raw);
      }
    } else {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        v[k] = !prefetch ? __ldcs(&x[row + (static_cast<std::int64_t>(k) * w4) + c4])
                         : x[row + (static_cast<std::int64_t>(k) * w4) + c4];
      }
    }
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      const float g = gains[k];
      v[k] = make_float4(fmaf(o.x, g, v[k].x), fmaf(o.y, g, v[k].y), fmaf(o.z, g, v[k].z),
                         fmaf(o.w, g, v[k].w));
    }
    if (bf16_out) {
      auto* streams_bf16 = reinterpret_cast<uint2*>(streams);
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const uint2 packed = ToBf16x4(v[k]);
        if (!prefetch) {
          __stcs(&streams_bf16[row + (static_cast<std::int64_t>(k) * w4) + c4], packed);
        } else {
          streams_bf16[row + (static_cast<std::int64_t>(k) * w4) + c4] = packed;
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        if (!prefetch) {
          __stcs(&streams[row + (static_cast<std::int64_t>(k) * w4) + c4], v[k]);
        } else {
          streams[row + (static_cast<std::int64_t>(k) * w4) + c4] = v[k];
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      sums[k] = Dot4(v[k], v[k]);
    }
  }
  BlockSums<kHc>(sums, kHc, shared);
  float dots[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float inverse = 1.0f / static_cast<float>(width);
  if (live) {
    const int col_base = c4 * 4;
    const std::int64_t off = (t * kHc * w4) + c4;
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      const float s = rsqrtf(fmaf(sums[k], inverse, eps));
      const float4 w = norm[(static_cast<std::int64_t>(k) * w4) + c4];
      const float4 xn =
          make_float4(s * v[k].x * w.x, s * v[k].y * w.y, s * v[k].z * w.z, s * v[k].w * w.w);
      const uint2 xn_half = xn_f16 ? ToF16x4(xn) : ToBf16x4(xn);
      if (!prefetch) {
        __stcs(&normed[off + (static_cast<std::int64_t>(k) * w4)], xn_half);
      } else {
        normed[off + (static_cast<std::int64_t>(k) * w4)] = xn_half;
      }
      const int col = (k * width) + col_base;
      if constexpr (kInjectMode == HcFastInject::kBf16 || kInjectMode == HcFastInject::kF16) {
        const auto* bf = reinterpret_cast<const uint2*>(inject_q.codes);
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
          const std::int64_t at =
              (static_cast<std::int64_t>(m) * kHc * w4) + (static_cast<std::int64_t>(k) * w4) + c4;
          const uint2 raw = __ldg(bf + at);
          dots[m] += Dot4(xn, kInjectMode == HcFastInject::kF16 ? F16x4(raw) : Bf16x4(raw));
        }
      } else if constexpr (kInjectMode == HcFastInject::kMlx4Bf16) {
        const std::uint32_t g2 = static_cast<std::uint32_t>(col >> inject_q.group_shift) * 2U;
        const std::uint32_t c_off = static_cast<std::uint32_t>(col) >> 1U;
        const std::uint32_t s_stride = static_cast<std::uint32_t>(inject_q.scale_row_bytes);
        const std::uint32_t c_stride = static_cast<std::uint32_t>(inject_q.code_row_bytes);
#pragma unroll 1
        for (int m = 0; m < kHc; ++m) {
          const std::uint32_t goff = (static_cast<std::uint32_t>(m) * s_stride) + g2;
          const float sc =
              __uint_as_float(static_cast<std::uint32_t>(__ldg(
                                  reinterpret_cast<const std::uint16_t*>(inject_q.scales + goff)))
                              << 16U);
          const float bi =
              __uint_as_float(static_cast<std::uint32_t>(__ldg(
                                  reinterpret_cast<const std::uint16_t*>(inject_q.aux + goff)))
                              << 16U);
          const auto* p = inject_q.codes + (static_cast<std::uint32_t>(m) * c_stride) + c_off;
          const std::uint32_t packed = __ldg(reinterpret_cast<const std::uint16_t*>(p));
          const float4 iw = make_float4(fmaf(sc, static_cast<float>(packed & 15U), bi),
                                        fmaf(sc, static_cast<float>((packed >> 4U) & 15U), bi),
                                        fmaf(sc, static_cast<float>((packed >> 8U) & 15U), bi),
                                        fmaf(sc, static_cast<float>((packed >> 12U) & 15U), bi));
          const float d = Dot4(xn, iw);
          if (m == 0) {
            dots[0] += d;
          } else if (m == 1) {
            dots[1] += d;
          } else if (m == 2) {
            dots[2] += d;
          } else {
            dots[3] += d;
          }
        }
      } else {
#pragma unroll
        for (int m = 0; m < kHc; ++m) {
          dots[m] += Dot4(xn, HcLoadInject4(inject_q, m, col));
        }
      }
    }
  }
  BlockSums<kHc>(dots, kHc, shared);
  if (threadIdx.x < kHc) {
    const float val = threadIdx.x == 0   ? dots[0]
                      : threadIdx.x == 1 ? dots[1]
                      : threadIdx.x == 2 ? dots[2]
                                         : dots[3];
    logits[(t * kHc) + threadIdx.x] = val;
  }
}

// 8-wide uint4 register-fused MoE combine (unsorted kMoeCombine OR sorted
// kMoeCombineSorted / kMxfp8MoeCombineSorted) + 4-stream HcPrepFast8:
// 16-byte loads/stores for BF16 down/streams/normed/inject, half the warps in
// BlockSums, and optional L2-resident tiled normed writes (t_offset, l2_normed).
template <HcFastInject kInjectMode, bool kSorted, bool kPrefetch>
__global__ void __launch_bounds__(512, 2)
    MoeCombineHcPrepFast8Kernel(const void* down_raw, const std::int32_t* ids,
                                const std::int32_t* route_pos, const std::int32_t* route_expert,
                                const float* row_scales, const float* __restrict__ down_scale,
                                const float* weights, const float4* shared_exp,
                                const float* shared_gate, int used, int ids_stride, int experts,
                                const float4* x, const float4* __restrict__ norm,
                                HcInjectDevice inject_q, const float* logits_in,
                                float4* __restrict__ streams, uint4* __restrict__ normed,
                                float* __restrict__ logits, int width, float eps, bool bf16_down,
                                bool bf16_in, bool bf16_out, bool xn_f16 = false,
                                std::int64_t t_offset = 0, bool l2_normed = false) {
  constexpr int kHc = 4;
  constexpr float kInvHc = 0.25f;
  __shared__ float shared[16 * kHc];
  __shared__ float gains[kHc];
  __shared__ int s_pos[32];
  __shared__ float s_gj[32];
  __shared__ float s_ds[32];
  __shared__ float s_w[32];
  __shared__ float s_sg;
  const std::int64_t t_local = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t t = t_offset + t_local;
  const int c8 = static_cast<int>(threadIdx.x);
  const int w8 = width / 8;
  const bool live = c8 < w8;
  if constexpr (kPrefetch) {
    if (live) {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const std::int64_t n2 = ((static_cast<std::int64_t>(k) * w8) + c8) * 2;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(norm + n2));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(norm + n2 + 1));
      }
      HcPrefetchInject8<kInjectMode>(inject_q, c8, w8, width);
    }
  }
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  if (threadIdx.x < kHc) {
    gains[threadIdx.x] = 2.0f * Sigmoid(logits_in[(t * kHc) + threadIdx.x] * kInvHc);
  }
  if (static_cast<int>(threadIdx.x) < used) {
    const int j = static_cast<int>(threadIdx.x);
    s_w[j] = weights != nullptr ? weights[(t * used) + j] : 1.0f;
    if constexpr (kSorted) {
      const int p = route_pos[(t * used) + j];
      const float nan = __uint_as_float(0x7fc00000u);
      s_pos[j] = p;
      s_ds[j] = down_scale != nullptr ? (p >= 0 ? down_scale[route_expert[p]] : nan) : 1.0f;
      s_gj[j] = row_scales != nullptr ? (p >= 0 ? row_scales[p] : nan) : 1.0f;
    } else {
      s_ds[j] = down_scale != nullptr ? ExpertScale(down_scale, ids[(t * ids_stride) + j], experts)
                                      : 1.0f;
    }
  }
  if (threadIdx.x == 0) {
    s_sg = (shared_exp != nullptr && shared_gate != nullptr) ? Sigmoid(shared_gate[t]) : 1.0f;
  }
  __syncthreads();
  float4 v0[kHc];
  float4 v1[kHc];
  float sums[kHc];
#pragma unroll
  for (int k = 0; k < kHc; ++k) {
    sums[k] = 0.0f;
    v0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    v1[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (live) {
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float nan = __uint_as_float(0x7fc00000u);
    for (int j = 0; j < used; ++j) {
      const float w = s_w[j];
      float4 d0 = make_float4(nan, nan, nan, nan);
      float4 d1 = make_float4(nan, nan, nan, nan);
      if constexpr (kSorted) {
        const int p = s_pos[j];
        if (p >= 0) {
          const std::int64_t idx8 = (static_cast<std::int64_t>(p) * w8) + c8;
          if (bf16_down) {
            const auto* down_bf16 = static_cast<const uint4*>(down_raw);
            const uint4 raw = !kPrefetch ? __ldcs(&down_bf16[idx8]) : down_bf16[idx8];
            d0 = Bf16x4(make_uint2(raw.x, raw.y));
            d1 = Bf16x4(make_uint2(raw.z, raw.w));
          } else {
            const auto* down_f32 = static_cast<const float4*>(down_raw);
            const std::int64_t idx4 = idx8 * 2;
            d0 = !kPrefetch ? __ldcs(&down_f32[idx4]) : down_f32[idx4];
            d1 = !kPrefetch ? __ldcs(&down_f32[idx4 + 1]) : down_f32[idx4 + 1];
          }
        }
        float4 e0;
        float4 e1;
        if (row_scales != nullptr) {
          const float gj = s_gj[j];
          const float ds = s_ds[j];
          e0 = make_float4(__fmul_rn((d0.x * gj) * ds, w), __fmul_rn((d0.y * gj) * ds, w),
                           __fmul_rn((d0.z * gj) * ds, w), __fmul_rn((d0.w * gj) * ds, w));
          e1 = make_float4(__fmul_rn((d1.x * gj) * ds, w), __fmul_rn((d1.y * gj) * ds, w),
                           __fmul_rn((d1.z * gj) * ds, w), __fmul_rn((d1.w * gj) * ds, w));
        } else if (down_scale != nullptr) {
          const float ds = s_ds[j];
          e0 = make_float4(__fmul_rn(d0.x * ds, w), __fmul_rn(d0.y * ds, w),
                           __fmul_rn(d0.z * ds, w), __fmul_rn(d0.w * ds, w));
          e1 = make_float4(__fmul_rn(d1.x * ds, w), __fmul_rn(d1.y * ds, w),
                           __fmul_rn(d1.z * ds, w), __fmul_rn(d1.w * ds, w));
        } else {
          e0 = make_float4(__fmul_rn(d0.x, w), __fmul_rn(d0.y, w), __fmul_rn(d0.z, w),
                           __fmul_rn(d0.w, w));
          e1 = make_float4(__fmul_rn(d1.x, w), __fmul_rn(d1.y, w), __fmul_rn(d1.z, w),
                           __fmul_rn(d1.w, w));
        }
        o0 = j == 0 ? e0 : make_float4(o0.x + e0.x, o0.y + e0.y, o0.z + e0.z, o0.w + e0.w);
        o1 = j == 0 ? e1 : make_float4(o1.x + e1.x, o1.y + e1.y, o1.z + e1.z, o1.w + e1.w);
      } else {
        const std::int64_t idx8 = (((t * used) + j) * w8) + c8;
        if (bf16_down) {
          const auto* down_bf16 = static_cast<const uint4*>(down_raw);
          const uint4 raw = !kPrefetch ? __ldcs(&down_bf16[idx8]) : down_bf16[idx8];
          d0 = Bf16x4(make_uint2(raw.x, raw.y));
          d1 = Bf16x4(make_uint2(raw.z, raw.w));
        } else {
          const auto* down_f32 = static_cast<const float4*>(down_raw);
          const std::int64_t idx4 = idx8 * 2;
          d0 = !kPrefetch ? __ldcs(&down_f32[idx4]) : down_f32[idx4];
          d1 = !kPrefetch ? __ldcs(&down_f32[idx4 + 1]) : down_f32[idx4 + 1];
        }
        float4 e0;
        float4 e1;
        if (down_scale == nullptr) {
          e0 = make_float4(__fmul_rn(d0.x, w), __fmul_rn(d0.y, w), __fmul_rn(d0.z, w),
                           __fmul_rn(d0.w, w));
          e1 = make_float4(__fmul_rn(d1.x, w), __fmul_rn(d1.y, w), __fmul_rn(d1.z, w),
                           __fmul_rn(d1.w, w));
        } else {
          const float ds = s_ds[j];
          e0 = make_float4(__fmul_rn(d0.x * ds, w), __fmul_rn(d0.y * ds, w),
                           __fmul_rn(d0.z * ds, w), __fmul_rn(d0.w * ds, w));
          e1 = make_float4(__fmul_rn(d1.x * ds, w), __fmul_rn(d1.y * ds, w),
                           __fmul_rn(d1.z * ds, w), __fmul_rn(d1.w * ds, w));
        }
        o0 = j == 0 ? e0 : make_float4(o0.x + e0.x, o0.y + e0.y, o0.z + e0.z, o0.w + e0.w);
        o1 = j == 0 ? e1 : make_float4(o1.x + e1.x, o1.y + e1.y, o1.z + e1.z, o1.w + e1.w);
      }
    }
    if (shared_exp != nullptr) {
      const float g = s_sg;
      const std::int64_t sh4 = ((t * w8) + c8) * 2;
      const float4 s0 = !kPrefetch ? __ldcs(&shared_exp[sh4]) : shared_exp[sh4];
      const float4 s1 = !kPrefetch ? __ldcs(&shared_exp[sh4 + 1]) : shared_exp[sh4 + 1];
      o0 = make_float4(o0.x + __fmul_rn(s0.x, g), o0.y + __fmul_rn(s0.y, g),
                       o0.z + __fmul_rn(s0.z, g), o0.w + __fmul_rn(s0.w, g));
      o1 = make_float4(o1.x + __fmul_rn(s1.x, g), o1.y + __fmul_rn(s1.y, g),
                       o1.z + __fmul_rn(s1.z, g), o1.w + __fmul_rn(s1.w, g));
    }
    const std::int64_t off8 = (t * kHc * w8) + c8;
    if (bf16_in) {
      const auto* x_bf16 = reinterpret_cast<const uint4*>(x);
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const uint4 raw = !kPrefetch ? __ldcs(&x_bf16[off8 + (static_cast<std::int64_t>(k) * w8)])
                                     : x_bf16[off8 + (static_cast<std::int64_t>(k) * w8)];
        v0[k] = Bf16x4(make_uint2(raw.x, raw.y));
        v1[k] = Bf16x4(make_uint2(raw.z, raw.w));
      }
    } else {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const std::int64_t idx4 = (off8 + (static_cast<std::int64_t>(k) * w8)) * 2;
        if constexpr (!kPrefetch) {
          v0[k] = __ldcs(&x[idx4]);
          v1[k] = __ldcs(&x[idx4 + 1]);
        } else {
          v0[k] = x[idx4];
          v1[k] = x[idx4 + 1];
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      const float g = gains[k];
      v0[k] = make_float4(fmaf(o0.x, g, v0[k].x), fmaf(o0.y, g, v0[k].y), fmaf(o0.z, g, v0[k].z),
                          fmaf(o0.w, g, v0[k].w));
      v1[k] = make_float4(fmaf(o1.x, g, v1[k].x), fmaf(o1.y, g, v1[k].y), fmaf(o1.z, g, v1[k].z),
                          fmaf(o1.w, g, v1[k].w));
    }
    if (bf16_out) {
      auto* streams_bf16 = reinterpret_cast<uint4*>(streams);
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const uint2 p0 = ToBf16x4(v0[k]);
        const uint2 p1 = ToBf16x4(v1[k]);
        const uint4 packed = make_uint4(p0.x, p0.y, p1.x, p1.y);
        if constexpr (!kPrefetch) {
          __stcs(&streams_bf16[off8 + (static_cast<std::int64_t>(k) * w8)], packed);
        } else {
          streams_bf16[off8 + (static_cast<std::int64_t>(k) * w8)] = packed;
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < kHc; ++k) {
        const std::int64_t idx4 = (off8 + (static_cast<std::int64_t>(k) * w8)) * 2;
        if constexpr (!kPrefetch) {
          __stcs(&streams[idx4], v0[k]);
          __stcs(&streams[idx4 + 1], v1[k]);
        } else {
          streams[idx4] = v0[k];
          streams[idx4 + 1] = v1[k];
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      sums[k] = Dot4(v0[k], v0[k]) + Dot4(v1[k], v1[k]);
    }
  }
  BlockSums<kHc>(sums, kHc, shared);
  float dots[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float inverse = 1.0f / static_cast<float>(width);
  if (live) {
    const std::int64_t norm_off8 = (t_local * kHc * w8) + c8;
#pragma unroll
    for (int k = 0; k < kHc; ++k) {
      const float s = rsqrtf(fmaf(sums[k], inverse, eps));
      const std::int64_t n2 = ((static_cast<std::int64_t>(k) * w8) + c8) * 2;
      const float4 w0 = norm[n2];
      const float4 w1 = norm[n2 + 1];
      const float4 xn0 = make_float4(s * v0[k].x * w0.x, s * v0[k].y * w0.y, s * v0[k].z * w0.z,
                                     s * v0[k].w * w0.w);
      const float4 xn1 = make_float4(s * v1[k].x * w1.x, s * v1[k].y * w1.y, s * v1[k].z * w1.z,
                                     s * v1[k].w * w1.w);
      const uint2 p0 = xn_f16 ? ToF16x4(xn0) : ToBf16x4(xn0);
      const uint2 p1 = xn_f16 ? ToF16x4(xn1) : ToBf16x4(xn1);
      const uint4 xn_half = make_uint4(p0.x, p0.y, p1.x, p1.y);
      if (!kPrefetch && !l2_normed) {
        __stcs(&normed[norm_off8 + (static_cast<std::int64_t>(k) * w8)], xn_half);
      } else {
        normed[norm_off8 + (static_cast<std::int64_t>(k) * w8)] = xn_half;
      }
#pragma unroll
      for (int m = 0; m < kHc; ++m) {
        float4 iw0;
        float4 iw1;
        HcLoadInject8<kInjectMode>(inject_q, m, k, c8, w8, width, iw0, iw1);
        dots[m] += Dot4(xn0, iw0) + Dot4(xn1, iw1);
      }
    }
  }
  BlockSums<kHc>(dots, kHc, shared);
  if (threadIdx.x < kHc) {
    const float val = threadIdx.x == 0   ? dots[0]
                      : threadIdx.x == 1 ? dots[1]
                      : threadIdx.x == 2 ? dots[2]
                                         : dots[3];
    logits[(t * kHc) + threadIdx.x] = val;
  }
}

// Scalar preparation uses one CTA per logical stream row. The physical
// grid is bounded; no per-thread array depends on width or stream count.
__global__ void __launch_bounds__(256)
    HcPrepScalarKernel(const float* x, const float* norm, const float* out, const float* logits_in,
                       float* streams, nv_bfloat16* normed, float* inverse, std::int64_t width,
                       std::int64_t hc, std::int64_t rows, float eps, bool xn_f16 = false) {
  __shared__ float shared[32];
  for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto token = row / hc;
    const auto stream = row % hc;
    const float* values = x + row * width;
    if (out) {
      const float gain = 2.0f * Sigmoid(logits_in[row] / static_cast<float>(hc));
      for (std::int64_t c = threadIdx.x; c < width; c += blockDim.x)
        streams[row * width + c] = fmaf(out[token * width + c], gain, values[c]);
      __syncthreads();
      values = streams + row * width;
    }
    // Its own 256-thread scalar order at any width (a fast plan's kernel,
    // not GGML's arithmetic).
    const float scale =
        HcRowScaleWide<256>(values, width, eps, shared, RmsNormOrder{256, 1, false});
    if (inverse && threadIdx.x == 0) inverse[row] = scale;
    for (std::int64_t c = threadIdx.x; c < width; c += blockDim.x) {
      const float val = scale * values[c] * norm[stream * width + c];
      if (xn_f16) {
        reinterpret_cast<__half*>(normed)[row * width + c] = __float2half_rn(val);
      } else {
        normed[row * width + c] = Store<nv_bfloat16>(val);
      }
    }
    __syncthreads();
  }
}

// Reconstruct F32 values from the exact saved scale, never the rounded BF16
// output. Only hc * tokens scales are retained, in the charged output blob.
__global__ void __launch_bounds__(256)
    HcPrepInjectScalarKernel(const float* streams, const float* norm, HcInjectDevice weight,
                             const float* inverse, float* logits, std::int64_t width,
                             std::int64_t hc, std::int64_t rows) {
  __shared__ float shared[8];
  const auto flat = width * hc;
  for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto token = row / hc;
    const auto output = row % hc;
    float sum = 0.0f;
    for (std::int64_t c = threadIdx.x; c < flat; c += blockDim.x) {
      const float value = inverse[token * hc + c / width] * streams[token * flat + c] * norm[c];
      sum += value * HcLoadInject1(weight, output, c);
    }
    sum = WarpSum(sum);
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = WarpSum(threadIdx.x % 32 < 8 ? shared[threadIdx.x % 32] : 0.0f);
    if (threadIdx.x == 0) logits[row] = sum;
    __syncthreads();
  }
}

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
constexpr int kGemvHcFoldThreads = 128;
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void HcCpAsyncCg16(void* smem_ptr, const void* gmem_ptr) {
  const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void HcCpAsyncCg16Zero(void* smem_ptr, const void* gmem_ptr) {
  const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void HcCpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int kKeep>
__device__ __forceinline__ void HcCpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kKeep));
}

__device__ __forceinline__ void HcLdMatrix4(std::uint32_t (&r)[4], const void* smem_ptr) {
  const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void HcLdMatrix2(std::uint32_t (&r)[2], const void* smem_ptr) {
  const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
}

template <typename HalfT>
__device__ __forceinline__ void HcMmaHalf(float (&d)[4], const std::uint32_t (&a)[4],
                                          const std::uint32_t (&b)[2]) {
  if constexpr (std::is_same_v<HalfT, __half>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
}

template <typename HalfT>
__device__ __forceinline__ std::uint32_t HcPackHalfPairF32(float a, float b) {
  std::uint32_t bits = 0U;
  if constexpr (std::is_same_v<HalfT, __half>) {
    const __half2 p = __floats2half2_rn(a, b);
    std::memcpy(&bits, &p, sizeof(bits));
  } else {
    const __nv_bfloat162 p = __float22bfloat162_rn(make_float2(a, b));
    std::memcpy(&bits, &p, sizeof(bits));
  }
  return bits;
}
#endif

// Prefill fused BF16/F16 hc_up GEMM + 4-stream HcMix epilogue (kBf16Mma / kF16Mma).
// Tile: kBM x 128 x 32 (2 stages, 256 threads, 32 KiB SMEM for kBM=128).
// B rows are staged in stream-interleaved order so each warp's nt=0..3 hold
// all 4 HC streams for the same 8 output columns, then staged through the
// same SMEM for coalesced 64-byte xn reads and y writes with zero gate DRAM traffic.
template <typename HalfT, int kBM, bool kRoundedOut>
__global__ void __launch_bounds__(256, 2)
    Bf16GemmHcFoldKernel(const HalfT* __restrict__ w_up, const HalfT* lob, const HalfT* xn,
                         void* __restrict__ y_raw, int m, int width, int k, std::uint32_t l2_group,
                         bool l2_xn = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kBN = 128;
  constexpr int kBK = 32;
  constexpr int kStages = 2;
  constexpr int kMt = (kBM / 2) / 16;
  constexpr int kNt = 4;
  constexpr int kVecK = kBK / 8;  // 4 uint4s per row
  static_assert(kBM == 64 || kBM == 128);

  __shared__ alignas(16) uint4 smem_raw[kStages * (kBM + kBN) * kVecK];
  uint4* const smem_a_base = smem_raw;
  uint4* const smem_b_base = smem_raw + (kStages * kBM * kVecK);
  const auto smem_a = [&](int stage, int r, int c8) -> uint4* {
    return smem_a_base + (((stage * kBM) + r) * kVecK) + (c8 ^ ((r >> 1) & 3));
  };
  const auto smem_b = [&](int stage, int r, int c8) -> uint4* {
    return smem_b_base + (((stage * kBN) + r) * kVecK) + (c8 ^ ((r >> 1) & 3));
  };

  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const int m0 = static_cast<int>(tile_m) * kBM;
  const int c0 = static_cast<int>(tile_n) * 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp_id >> 2;  // 0..1
  const int wn = warp_id & 3;   // 0..3
  const int g = lane >> 2;      // 0..7
  const int q = lane & 3;       // 0..3

  const int ar0 = tid >> 2;  // 0..63
  const int ac8 = tid & 3;   // 0..3
  const int steps = k / kBK;

  auto issue_stage = [&](int st, int stage) {
    const int k0 = st * kBK;
    constexpr int kARows = kBM / 64;
#pragma unroll
    for (int i = 0; i < kARows; ++i) {
      const int r = ar0 + (i * 64);
      const int gr = m0 + r;
      if (gr < m) {
        HcCpAsyncCg16(smem_a(stage, r, ac8),
                      lob + (static_cast<std::int64_t>(gr) * k) + k0 + (ac8 * 8));
      } else {
        HcCpAsyncCg16Zero(smem_a(stage, r, ac8), lob);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int br = ar0 + (i * 64);
      const int wn_br = br >> 5;
      const int stream_k = (br >> 3) & 3;
      const int c_col = c0 + (wn_br * 8) + (br & 7);
      if (c_col < width) {
        const std::int64_t b_row = (static_cast<std::int64_t>(stream_k) * width) + c_col;
        HcCpAsyncCg16(smem_b(stage, br, ac8), w_up + (b_row * k) + k0 + (ac8 * 8));
      } else {
        HcCpAsyncCg16Zero(smem_b(stage, br, ac8), w_up);
      }
    }
    HcCpAsyncCommit();
  };

  float acc[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      acc[mt][nt][0] = 0.0f;
      acc[mt][nt][1] = 0.0f;
      acc[mt][nt][2] = 0.0f;
      acc[mt][nt][3] = 0.0f;
    }
  }

  ggml_cuda_pdl_sync();
  issue_stage(0, 0);
  const int a_lane_r = lane & 15;
  const int a_lane_c = (lane >> 4) & 1;
  const int b_lane_r = lane & 7;
  const int b_lane_c = (lane >> 3) & 1;

  for (int st = 0; st < steps; ++st) {
    const int stage = st & 1;
    const int nxt_st = st + 1;
    if (nxt_st < steps) {
      issue_stage(nxt_st, nxt_st & 1);
      HcCpAsyncWait<1>();
    } else {
      HcCpAsyncWait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int c_base = kk * 2;
      std::uint32_t bf[kNt][2];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const int br = (wn * 32) + (nt * 8) + b_lane_r;
        HcLdMatrix2(bf[nt], smem_b(stage, br, c_base + b_lane_c));
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int ar = (wm * (kBM / 2)) + (mt * 16) + a_lane_r;
        std::uint32_t af[4];
        HcLdMatrix4(af, smem_a(stage, ar, c_base + a_lane_c));
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          HcMmaHalf<HalfT>(acc[mt][nt], af, bf[nt]);
        }
      }
    }
    __syncthreads();
  }

  // Stage rounded BF16 gate pairs into smem_raw (kBM * 4 * 16 * 4 B <= smem_raw bytes)
  // for coalesced 64-byte xn reads and y writes, bit-identical to cuBLAS BF16 + HcMixBf16.
  auto* const gate_smem = reinterpret_cast<std::uint32_t*>(smem_raw);
  const int col_pair = (wn * 4) + q;  // 0..15 (each holds 2 BF16 cols)
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int lr0 = (wm * (kBM / 2)) + (mt * 16) + g;
    const int lr1 = lr0 + 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      gate_smem[(((lr0 * 4) + s) * 16) + col_pair] =
          HcPackHalfPairF32<HalfT>(acc[mt][s][0], acc[mt][s][1]);
      gate_smem[(((lr1 * 4) + s) * 16) + col_pair] =
          HcPackHalfPairF32<HalfT>(acc[mt][s][2], acc[mt][s][3]);
    }
  }
  __syncthreads();

  const int col_chunk = tid & 7;     // 0..7 (4 cols/thread -> 32 cols = 64 B/row)
  const int row_in_pass = tid >> 3;  // 0..31
  const int col = c0 + (col_chunk * 4);
  if (col < width) {
#pragma unroll
    for (int pass = 0; pass < kBM / 32; ++pass) {
      const int lr = (pass * 32) + row_in_pass;
      const int row = m0 + lr;
      if (row >= m) {
        continue;
      }
      const std::int64_t xn_base = (static_cast<std::int64_t>(row) * 4 * width) + col;
      uint2 xn_raw[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const auto* xn_ptr =
            reinterpret_cast<const uint2*>(xn + xn_base + (static_cast<std::int64_t>(s) * width));
        xn_raw[s] = l2_xn ? *xn_ptr : __ldcs(xn_ptr);
      }
      float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const std::uint32_t g_lo = gate_smem[(((lr * 4) + s) * 16) + (col_chunk * 2)];
        const std::uint32_t g_hi = gate_smem[(((lr * 4) + s) * 16) + (col_chunk * 2) + 1];
        const float4 nv = std::is_same_v<HalfT, __half> ? F16x4(xn_raw[s]) : Bf16x4(xn_raw[s]);
        const float4 gv = std::is_same_v<HalfT, __half> ? F16x4(make_uint2(g_lo, g_hi))
                                                        : Bf16x4(make_uint2(g_lo, g_hi));
        out = make_float4(fmaf(nv.x, Sigmoid(gv.x), out.x), fmaf(nv.y, Sigmoid(gv.y), out.y),
                          fmaf(nv.z, Sigmoid(gv.z), out.z), fmaf(nv.w, Sigmoid(gv.w), out.w));
      }
      out = make_float4(out.x * 0.25f, out.y * 0.25f, out.z * 0.25f, out.w * 0.25f);
      const std::int64_t out_off = (static_cast<std::int64_t>(row) * width) + col;
      if constexpr (kRoundedOut) {
        const uint2 packed = std::is_same_v<HalfT, __half> ? ToF16x4(out) : ToBf16x4(out);
        __stcs(reinterpret_cast<uint2*>(static_cast<HalfT*>(y_raw) + out_off), packed);
      } else {
        __stcs(reinterpret_cast<float4*>(static_cast<float*>(y_raw) + out_off), out);
      }
    }
  }
#else
  (void)w_up;
  (void)lob;
  (void)xn;
  (void)y_raw;
  (void)m;
  (void)width;
  (void)k;
  (void)l2_group;
#endif
}

// silu(lo / hc) in BF16 or F16.
template <typename OutT>
__global__ void HcLoKernel(const float* lo, OutT* __restrict__ dst, std::int64_t n, float inv_hc) {
  ggml_cuda_pdl_sync();
  // The up product after it (a programmatic dependent) may launch and fetch
  // its weights now; it waits for this kernel before reading its output.
  ggml_cuda_pdl_lc();
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < n) {
    const float v = Silu(lo[i] * inv_hc);
    if constexpr (std::is_same_v<OutT, __half>) {
      dst[i] = __float2half_rn(v);
    } else {
      dst[i] = __float2bfloat16(v);
    }
  }
}

// Eight columns of a token a thread: (1 / hc) Σ_k xn_k · sigmoid(g_k); with
// kQuantize also its MXFP8 codes (four threads a 32-value block, whose
// scale their shuffled max gives) and, with kRound, its BF16.
// 2D grid (Blocks(width8, 256), t) eliminates 64-bit integer div/mod per thread;
// kFixedHc == 4 unrolls the 4-stream loop and issues all loads before Sigmoid.
template <bool kQuantize, bool kRound, bool kWriteF32, int kFixedHc = 0>
__global__ void __launch_bounds__(256)
    HcMixBf16Kernel(const uint4* normed, const uint4* gate, float4* __restrict__ dst,
                    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
                    uint4* __restrict__ rounded, int width8, int hc, std::int64_t tokens,
                    float inv_hc, bool f16 = false) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();  // the products after it fetch their weights meanwhile
  const std::int64_t c8 = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (c8 >= width8) {
    return;
  }
  for (std::int64_t t = blockIdx.y; t < tokens; t += gridDim.y) {
    const std::int64_t i = (t * width8) + c8;
    float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 hi = lo;
    if constexpr (kFixedHc == 4) {
      const std::int64_t base = (t * 4 * width8) + c8;
      const uint4 n_raw0 = normed[base];
      const uint4 g_raw0 = gate[base];
      const uint4 n_raw1 = normed[base + width8];
      const uint4 g_raw1 = gate[base + width8];
      const uint4 n_raw2 = normed[base + (2 * width8)];
      const uint4 g_raw2 = gate[base + (2 * width8)];
      const uint4 n_raw3 = normed[base + (3 * width8)];
      const uint4 g_raw3 = gate[base + (3 * width8)];
      const auto accum = [&](uint4 n, uint4 g) {
        const float4 n0 = f16 ? F16x4(make_uint2(n.x, n.y)) : Bf16x4(make_uint2(n.x, n.y));
        const float4 n1 = f16 ? F16x4(make_uint2(n.z, n.w)) : Bf16x4(make_uint2(n.z, n.w));
        const float4 g0 = f16 ? F16x4(make_uint2(g.x, g.y)) : Bf16x4(make_uint2(g.x, g.y));
        const float4 g1 = f16 ? F16x4(make_uint2(g.z, g.w)) : Bf16x4(make_uint2(g.z, g.w));
        lo = make_float4(fmaf(n0.x, Sigmoid(g0.x), lo.x), fmaf(n0.y, Sigmoid(g0.y), lo.y),
                         fmaf(n0.z, Sigmoid(g0.z), lo.z), fmaf(n0.w, Sigmoid(g0.w), lo.w));
        hi = make_float4(fmaf(n1.x, Sigmoid(g1.x), hi.x), fmaf(n1.y, Sigmoid(g1.y), hi.y),
                         fmaf(n1.z, Sigmoid(g1.z), hi.z), fmaf(n1.w, Sigmoid(g1.w), hi.w));
      };
      accum(n_raw0, g_raw0);
      accum(n_raw1, g_raw1);
      accum(n_raw2, g_raw2);
      accum(n_raw3, g_raw3);
    } else {
      for (int k = 0; k < hc; ++k) {
        const std::int64_t at = (((t * hc) + k) * width8) + c8;
        const uint4 n = normed[at];
        const uint4 g = gate[at];
        const float4 n0 = f16 ? F16x4(make_uint2(n.x, n.y)) : Bf16x4(make_uint2(n.x, n.y));
        const float4 n1 = f16 ? F16x4(make_uint2(n.z, n.w)) : Bf16x4(make_uint2(n.z, n.w));
        const float4 g0 = f16 ? F16x4(make_uint2(g.x, g.y)) : Bf16x4(make_uint2(g.x, g.y));
        const float4 g1 = f16 ? F16x4(make_uint2(g.z, g.w)) : Bf16x4(make_uint2(g.z, g.w));
        lo = make_float4(fmaf(n0.x, Sigmoid(g0.x), lo.x), fmaf(n0.y, Sigmoid(g0.y), lo.y),
                         fmaf(n0.z, Sigmoid(g0.z), lo.z), fmaf(n0.w, Sigmoid(g0.w), lo.w));
        hi = make_float4(fmaf(n1.x, Sigmoid(g1.x), hi.x), fmaf(n1.y, Sigmoid(g1.y), hi.y),
                         fmaf(n1.z, Sigmoid(g1.z), hi.z), fmaf(n1.w, Sigmoid(g1.w), hi.w));
      }
    }
    lo = make_float4(lo.x * inv_hc, lo.y * inv_hc, lo.z * inv_hc, lo.w * inv_hc);
    hi = make_float4(hi.x * inv_hc, hi.y * inv_hc, hi.z * inv_hc, hi.w * inv_hc);
    if constexpr (kWriteF32) {
      dst[2 * i] = lo;
      dst[(2 * i) + 1] = hi;
    }
    if constexpr (kQuantize) {
      // Rows are whole blocks of four threads, and a block's threads share a
      // warp, so the four are all here.
      const unsigned lane = threadIdx.x % 32U;
      const unsigned group = 0xfU << (lane & ~3U);
      float amax = fmaxf(fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w))),
                         fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
      amax = fmaxf(amax, __shfl_xor_sync(group, amax, 1, 32));
      amax = fmaxf(amax, __shfl_xor_sync(group, amax, 2, 32));
      const std::uint32_t e = mxfp8::ScaleCode(amax);
      const float inverse = mxfp8::InverseScale(e);
      *reinterpret_cast<uint2*>(codes + (i * 8)) =
          make_uint2(mxfp8::Pack4(lo.x, lo.y, lo.z, lo.w, inverse),
                     mxfp8::Pack4(hi.x, hi.y, hi.z, hi.w, inverse));
      if (c8 % 4 == 0) {
        scales[moe::SfOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(c8 / 4),
                             static_cast<std::uint64_t>(width8 / 4))] =
            static_cast<std::uint8_t>(e);
      }
    }
    if constexpr (kRound) {
      const uint2 a = f16 ? ToF16x4(lo) : ToBf16x4(lo);
      const uint2 b = f16 ? ToF16x4(hi) : ToBf16x4(hi);
      rounded[i] = make_uint4(a.x, a.y, b.x, b.y);
    }
  }
}

// A token a warp: the softmax of its router logits (expert lane + 32 i in
// lane `lane`'s slot i), the `used` most probable experts one warp argmax at
// a time (the lower index first among equals), their probabilities over
// their clamped sum, and the shared expert's gate logit.
constexpr int kRouterWarps = 8;
constexpr int kRouterSlots = 32;  // experts / 32, at most
// The gate row's four values at `c4`: BF16 (uint2) or F32 (float4).
__device__ __forceinline__ float4 GateRow4(const uint2* __restrict__ row, int c4) {
  return Bf16x4(row[c4]);
}
__device__ __forceinline__ float4 GateRow4(const float4* __restrict__ row, int c4) {
  return row[c4];
}
template <typename GateRow>
__global__ void __launch_bounds__(kRouterWarps * 32)
    MoeRouterKernel(const float* logits, const float4* x, const GateRow* gate_row,
                    std::int32_t* __restrict__ ids, float* __restrict__ weights,
                    float* __restrict__ gate, int tokens, int slots, int used, int width4) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();  // the routed products after it may launch meanwhile
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const std::int64_t t =
      (static_cast<std::int64_t>(blockIdx.x) * kRouterWarps) + (threadIdx.x / 32);
  if (t >= tokens) {
    return;
  }
  const float* l = logits + (t * slots * 32);
  float p[kRouterSlots];
  float most = -INFINITY;
#pragma unroll
  for (int i = 0; i < kRouterSlots; ++i) {
    p[i] = i < slots ? l[(32 * i) + lane] : -INFINITY;
    most = fmaxf(most, p[i]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, offset, 32));
  }
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kRouterSlots; ++i) {
    p[i] = i < slots ? expf(p[i] - most) : -1.0f;
    sum += i < slots ? p[i] : 0.0f;
  }
  const float inverse = 1.0f / WarpSum(sum);
  // A NaN probability (from NaN or all -inf logits) counts as 0, so every
  // pick is a distinct expert within range, never the argmax's sentinel.
#pragma unroll
  for (int i = 0; i < kRouterSlots; ++i) {
    const float q = p[i] * inverse;
    p[i] = i < slots ? (q >= 0.0f ? q : 0.0f) : -1.0f;
  }
  float mine = 0.0f;  // lane j: the j-th pick's probability
  float picked = 0.0f;
  for (int j = 0; j < used; ++j) {
    float best = -1.0f;
    int index = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < kRouterSlots; ++i) {
      if (p[i] > best) {
        best = p[i];
        index = (32 * i) + lane;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float b = __shfl_xor_sync(0xffffffffu, best, offset, 32);
      const int bi = __shfl_xor_sync(0xffffffffu, index, offset, 32);
      if (b > best || (b == best && bi < index)) {
        best = b;
        index = bi;
      }
    }
    if ((index % 32) == lane) {
#pragma unroll
      for (int i = 0; i < kRouterSlots; ++i) {
        if (i == index / 32) {
          p[i] = -1.0f;
        }
      }
    }
    if (lane == j) {
      mine = best;
    }
    if (lane == 0) {
      ids[(t * used) + j] = index;
    }
    picked += best;
  }
  if (lane < used) {
    weights[(t * used) + lane] = mine / fmaxf(picked, 6.103515625e-5f);
  }
  float dot = 0.0f;
  for (int c4 = lane; c4 < width4; c4 += 32) {
    dot += Dot4(x[(t * width4) + c4], GateRow4(gate_row, c4));
  }
  dot = WarpSum(dot);
  if (lane == 0) {
    gate[t] = dot;
  }
}

// Each intermediate rounds as its own GGML F32 node. This file has
// GGML's fast-math flags; expf/log1pf and the 20.0 threshold are unary.cu's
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

unsigned Blocks(std::int64_t items, int threads) {
  return static_cast<unsigned>((items + threads - 1) / threads);
}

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

std::expected<void, KernelFailure> RunHcCombineEx(LaunchContext& launch, ggml_tensor* node,
                                                  bool bf16_in, bool bf16_out) {
  if (auto checked = CheckHcCombine(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node, bf16_in, bf16_out](ggml_backend_cuda_context& context) {
    const ggml_tensor* res = node->src[0];
    const std::int64_t n4 = ggml_nelements(node) / 4;
    const int hc = static_cast<int>(res->ne[1]);
    HcCombineKernel<<<Blocks(n4, kThreads), kThreads, 0, context.stream()>>>(
        static_cast<const float4*>(res->data), static_cast<const float4*>(node->src[1]->data),
        static_cast<const float*>(node->src[2]->data), static_cast<float4*>(node->data),
        static_cast<int>(res->ne[0] / 4), hc, n4, 1.0f / static_cast<float>(hc), 0.0f, bf16_in,
        bf16_out);
  });
}

std::expected<void, KernelFailure> RunHcCombine(LaunchContext& launch, ggml_tensor* node) {
  return RunHcCombineEx(launch, node, false, false);
}

namespace {
// ggml_cuda_op_rms_norm's epsilon, its node's first parameter.
float NormEps(const ggml_tensor* norm) {
  float eps = 0.0f;
  std::memcpy(&eps, norm->op_params, sizeof(float));
  return eps;
}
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

struct BatchBf16ToF32Args {
  const nv_bfloat16* src[kBatchBf16ToF32Max];
  float* dst[kBatchBf16ToF32Max];
  int count[kBatchBf16ToF32Max];
};

__global__ void __launch_bounds__(256) BatchBf16ToF32Kernel(BatchBf16ToF32Args args) {
  const int b = static_cast<int>(blockIdx.x);
  const nv_bfloat16* s = args.src[b];
  float* d = args.dst[b];
  const int n = args.count[b];
  const bool vec = (n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(s) & 7U) == 0 &&
                   (reinterpret_cast<std::uintptr_t>(d) & 15U) == 0;
  if (vec) {
    const auto* s4 = reinterpret_cast<const uint2*>(s);
    auto* d4 = reinterpret_cast<float4*>(d);
    const int n4 = n >> 2;
    for (int i = static_cast<int>(threadIdx.x); i < n4; i += 256) {
      d4[i] = Bf16x4(__ldg(s4 + i));
    }
    return;
  }
  for (int i = static_cast<int>(threadIdx.x); i < n; i += 256) {
    d[i] = __bfloat162float(s[i]);
  }
}

std::expected<void, KernelFailure> RunBatchBf16ToF32(LaunchContext& launch,
                                                     std::span<ggml_tensor* const> nodes) {
  std::vector<const ggml_tensor*> cnodes(nodes.begin(), nodes.end());
  if (auto checked = CheckBatchBf16ToF32(cnodes); !checked) return checked;
  BatchBf16ToF32Args args{};
  const auto n = static_cast<unsigned>(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    args.src[i] = static_cast<const nv_bfloat16*>(nodes[i]->src[0]->data);
    args.dst[i] = static_cast<float*>(nodes[i]->src[1]->data);
    args.count[i] = static_cast<int>(ggml_nelements(nodes[i]->src[0]));
  }
  return launch.Run(base::Bytes(0), [args, n](ggml_backend_cuda_context& ctx) {
    BatchBf16ToF32Kernel<<<n, 256, 0, ctx.stream()>>>(args);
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

std::expected<void, KernelFailure> RunHcNormEx(LaunchContext& launch, ggml_tensor* node,
                                               bool bf16_in) {
  if (auto checked = bf16_in ? CheckHcNormBf16In(node) : CheckHcNorm(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node, bf16_in](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    if (bf16_in) {
      const int width4 = static_cast<int>(x->ne[0] / 4);
      const int hc = static_cast<int>(x->ne[1]);
      const dim3 grid(static_cast<unsigned>(x->ne[2]), static_cast<unsigned>(hc));
      const float eps = LlmpOpEps(node);
      if (node->type == GGML_TYPE_BF16) {
        HcNormBf16InKernel<nv_bfloat16><<<grid, kNormThreads, 0, context.stream()>>>(
            static_cast<const uint2*>(x->data), static_cast<const float4*>(node->src[1]->data),
            static_cast<nv_bfloat16*>(node->data), width4, hc, eps);
      } else {
        HcNormBf16InKernel<float><<<grid, kNormThreads, 0, context.stream()>>>(
            static_cast<const uint2*>(x->data), static_cast<const float4*>(node->src[1]->data),
            static_cast<float*>(node->data), width4, hc, eps);
      }
      return;
    }
    if (!HcSmallSchedule(x)) {
      const auto go = [&]<typename T, int Threads>() {
        const auto stream_rows = x->ne[1] * x->ne[2];
        HcNormWideKernel<T, Threads>
            <<<static_cast<unsigned>(std::min<std::int64_t>(stream_rows, 65535)), Threads, 0,
               context.stream()>>>(static_cast<const float*>(x->data),
                                   static_cast<const float*>(node->src[1]->data),
                                   static_cast<T*>(node->data), x->ne[0], x->ne[1], stream_rows,
                                   LlmpOpEps(node), NormOrder(x, node->src[1]));
      };
      if (node->type == GGML_TYPE_BF16) {
        if (x->ne[0] < kNormThreads)
          go.template operator()<nv_bfloat16, 256>();
        else
          go.template operator()<nv_bfloat16, kNormThreads>();
      } else {
        if (x->ne[0] < kNormThreads)
          go.template operator()<float, 256>();
        else
          go.template operator()<float, kNormThreads>();
      }
      return;
    }
    const int width = static_cast<int>(x->ne[0]);
    const int hc = static_cast<int>(x->ne[1]);
    const dim3 grid(static_cast<unsigned>(x->ne[2]), static_cast<unsigned>(hc));
    const auto* xs = static_cast<const float*>(x->data);
    const auto* w = static_cast<const float*>(node->src[1]->data);
    const float eps = LlmpOpEps(node);
    const RmsNormOrder order = NormOrder(x, node->src[1]);
    if (node->type == GGML_TYPE_BF16) {
      HcNormKernel<nv_bfloat16><<<grid, kNormThreads, 0, context.stream()>>>(
          xs, w, static_cast<nv_bfloat16*>(node->data), width, hc, eps, order);
    } else {
      HcNormKernel<float><<<grid, kNormThreads, 0, context.stream()>>>(
          xs, w, static_cast<float*>(node->data), width, hc, eps, order);
    }
  });
}

std::expected<void, KernelFailure> RunHcNorm(LaunchContext& launch, ggml_tensor* node) {
  return RunHcNormEx(launch, node, false);
}

std::expected<void, KernelFailure> RunHcMixEx(LaunchContext& launch, ggml_tensor* node,
                                              bool bf16_in) {
  if (auto checked = bf16_in ? CheckHcMixBf16In(node) : CheckHcMix(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node, bf16_in](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    if (bf16_in) {
      const int hc = static_cast<int>(x->ne[1]);
      HcMixVecKernel<true><<<static_cast<unsigned>(x->ne[2]), kNormThreads, 0, context.stream()>>>(
          x->data, static_cast<const float4*>(node->src[1]->data),
          static_cast<const float4*>(node->src[2]->data), static_cast<float4*>(node->data),
          static_cast<int>(x->ne[0] / 4), hc, LlmpOpEps(node), 1.0f / static_cast<float>(hc), 0.0f);
      return;
    }
    if (!HcSmallSchedule(x)) {
      const auto go = [&]<int Threads>() {
        HcMixWideKernel<Threads><<<static_cast<unsigned>(std::min<std::int64_t>(x->ne[2], 65535)),
                                   Threads, 0, context.stream()>>>(
            static_cast<const float*>(x->data), static_cast<const float*>(node->src[1]->data),
            static_cast<const float*>(node->src[2]->data), static_cast<float*>(node->data),
            x->ne[0], x->ne[1], x->ne[2], LlmpOpEps(node), 1.0f / static_cast<float>(x->ne[1]),
            0.0f, NormOrder(x, node->src[1]));
      };
      if (x->ne[0] < kNormThreads)
        go.template operator()<256>();
      else
        go.template operator()<kNormThreads>();
      return;
    }
    const int hc = static_cast<int>(x->ne[1]);
    HcMixKernel<<<static_cast<unsigned>(x->ne[2]), kNormThreads, 0, context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(node->src[1]->data),
        static_cast<const float*>(node->src[2]->data), static_cast<float*>(node->data),
        static_cast<int>(x->ne[0]), hc, LlmpOpEps(node), 1.0f / static_cast<float>(hc), 0.0f,
        NormOrder(x, node->src[1]));
  });
}

std::expected<void, KernelFailure> RunHcMix(LaunchContext& launch, ggml_tensor* node) {
  return RunHcMixEx(launch, node, false);
}

std::expected<void, KernelFailure> RunMoeGlu(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMoeGlu(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* ids = node->src[2];
    const std::int64_t total4 = ggml_nelements(node) / 4;
    if (LlmpOpInt(node, 0) == 1) {
      if (node->type == GGML_TYPE_BF16) {
        MoeRelu2Kernel<true><<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
            static_cast<const float4*>(node->src[1]->data),
            static_cast<const std::int32_t*>(ids->data),
            static_cast<const float*>(node->src[4]->data), node->data,
            static_cast<int>(node->ne[0] / 4), static_cast<int>(node->ne[1]),
            static_cast<int>(ids->nb[1] / sizeof(std::int32_t)),
            static_cast<int>(node->src[4]->ne[0]), total4);
      } else {
        MoeRelu2Kernel<false><<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
            static_cast<const float4*>(node->src[1]->data),
            static_cast<const std::int32_t*>(ids->data),
            static_cast<const float*>(node->src[4]->data), node->data,
            static_cast<int>(node->ne[0] / 4), static_cast<int>(node->ne[1]),
            static_cast<int>(ids->nb[1] / sizeof(std::int32_t)),
            static_cast<int>(node->src[4]->ne[0]), total4);
      }
      return;
    }
    MoeGluKernel<<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
        static_cast<const float4*>(node->src[0]->data),
        static_cast<const float4*>(node->src[1]->data), static_cast<const std::int32_t*>(ids->data),
        static_cast<const float*>(node->src[3]->data),
        static_cast<const float*>(node->src[4]->data), static_cast<float4*>(node->data),
        static_cast<int>(node->ne[0] / 4), static_cast<int>(node->ne[1]),
        static_cast<int>(ids->nb[1] / sizeof(std::int32_t)), static_cast<int>(node->src[3]->ne[0]),
        total4);
  });
}

namespace {

struct MoeCombineInputs {
  const ggml_tensor* down = nullptr;
  const ggml_tensor* ids = nullptr;
  const ggml_tensor* scale = nullptr;
  const ggml_tensor* weights = nullptr;
  const ggml_tensor* shared = nullptr;
  const ggml_tensor* gate = nullptr;
};

MoeCombineInputs ExtractMoeCombineInputs(const ggml_tensor* node) {
  MoeCombineInputs in;
  const auto op = LlmpOpOf(node);
  if (op == LlmpOp::kDsv4Combine) {
    in.down = node->src[0];
    in.weights = node->src[1];
    in.shared = node->src[2];
    return in;
  }
  if (op == LlmpOp::kDsv4WeightedReduce) {
    in.down = node->src[0];
    in.weights = node->src[1];
    return in;
  }
  in.down = node->src[0];
  in.ids = node->src[1];
  int at = 2;
  in.scale = LlmpOpInt(node, 0) == 1 ? nullptr : node->src[at++];
  in.weights = LlmpOpInt(node, 1) == 1 ? nullptr : node->src[at++];
  in.shared = LlmpOpInt(node, 3) == 1 ? nullptr : node->src[at++];
  in.gate = LlmpOpInt(node, 2) == 1 ? nullptr : node->src[at];
  return in;
}

const ggml_tensor* RootStorageOf(const ggml_tensor* t) {
  while (t != nullptr && t->view_src != nullptr) t = t->view_src;
  return t;
}

}  // namespace

std::expected<void, KernelFailure> RunMoeCombine(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMoeCombine(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const MoeCombineInputs in = ExtractMoeCombineInputs(node);
    const std::int64_t total4 = ggml_nelements(node) / 4;
    const float4* shared_ptr =
        in.shared != nullptr ? static_cast<const float4*>(in.shared->data) : nullptr;
    if (in.down->type == GGML_TYPE_BF16) {
      MoeCombineKernel<true, false><<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
          in.down->data, static_cast<const std::int32_t*>(in.ids->data),
          in.scale != nullptr ? static_cast<const float*>(in.scale->data) : nullptr,
          in.weights != nullptr ? static_cast<const float*>(in.weights->data) : nullptr, shared_ptr,
          in.gate != nullptr ? static_cast<const float*>(in.gate->data) : nullptr, nullptr,
          static_cast<float4*>(node->data), static_cast<int>(in.down->ne[0] / 4),
          static_cast<int>(in.down->ne[1]), static_cast<int>(in.ids->nb[1] / sizeof(std::int32_t)),
          in.scale != nullptr ? static_cast<int>(in.scale->ne[0]) : 0, total4);
    } else {
      MoeCombineKernel<false, false><<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
          in.down->data, static_cast<const std::int32_t*>(in.ids->data),
          in.scale != nullptr ? static_cast<const float*>(in.scale->data) : nullptr,
          in.weights != nullptr ? static_cast<const float*>(in.weights->data) : nullptr, shared_ptr,
          in.gate != nullptr ? static_cast<const float*>(in.gate->data) : nullptr, nullptr,
          static_cast<float4*>(node->data), static_cast<int>(in.down->ne[0] / 4),
          static_cast<int>(in.down->ne[1]), static_cast<int>(in.ids->nb[1] / sizeof(std::int32_t)),
          in.scale != nullptr ? static_cast<int>(in.scale->ne[0]) : 0, total4);
    }
  });
}

std::expected<void, KernelFailure> RunMoeCombineAdd(LaunchContext& launch, ggml_tensor* combine,
                                                    ggml_tensor* add) {
  if (auto checked = CheckMoeCombineAdd(combine, add); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [combine, add](ggml_backend_cuda_context& context) {
    const MoeCombineInputs in = ExtractMoeCombineInputs(combine);
    const ggml_tensor* residual = RootStorageOf(add->src[0]) == combine ? add->src[1] : add->src[0];
    const std::int64_t total4 = ggml_nelements(add) / 4;
    const float4* shared_ptr =
        in.shared != nullptr ? static_cast<const float4*>(in.shared->data) : nullptr;
    const std::int32_t* ids_ptr =
        in.ids != nullptr ? static_cast<const std::int32_t*>(in.ids->data) : nullptr;
    const int ids_stride =
        in.ids != nullptr ? static_cast<int>(in.ids->nb[1] / sizeof(std::int32_t)) : 0;
    if (in.down->type == GGML_TYPE_BF16) {
      MoeCombineKernel<true, true><<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
          in.down->data, ids_ptr,
          in.scale != nullptr ? static_cast<const float*>(in.scale->data) : nullptr,
          in.weights != nullptr ? static_cast<const float*>(in.weights->data) : nullptr, shared_ptr,
          in.gate != nullptr ? static_cast<const float*>(in.gate->data) : nullptr,
          static_cast<const float4*>(residual->data), static_cast<float4*>(add->data),
          static_cast<int>(in.down->ne[0] / 4), static_cast<int>(in.down->ne[1]), ids_stride,
          in.scale != nullptr ? static_cast<int>(in.scale->ne[0]) : 0, total4);
    } else {
      MoeCombineKernel<false, true><<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
          in.down->data, ids_ptr,
          in.scale != nullptr ? static_cast<const float*>(in.scale->data) : nullptr,
          in.weights != nullptr ? static_cast<const float*>(in.weights->data) : nullptr, shared_ptr,
          in.gate != nullptr ? static_cast<const float*>(in.gate->data) : nullptr,
          static_cast<const float4*>(residual->data), static_cast<float4*>(add->data),
          static_cast<int>(in.down->ne[0] / 4), static_cast<int>(in.down->ne[1]), ids_stride,
          in.scale != nullptr ? static_cast<int>(in.scale->ne[0]) : 0, total4);
    }
  });
}

std::expected<void, KernelFailure> RunMoeCombineHcEx(LaunchContext& launch, ggml_tensor* combine,
                                                     ggml_tensor* hc, bool bf16_in, bool bf16_out) {
  if (auto checked = CheckMoeCombineHc(combine, hc); !checked) {
    return checked;
  }
  return launch.Run(
      base::Bytes(0), [combine, hc, bf16_in, bf16_out](ggml_backend_cuda_context& context) {
        const MoeCombineInputs in = ExtractMoeCombineInputs(combine);
        const ggml_tensor* res = hc->src[0];
        const int hc_streams = static_cast<int>(res->ne[1]);
        const std::int64_t total4 = ggml_nelements(combine) / 4;
        const float4* shared_ptr =
            in.shared != nullptr ? static_cast<const float4*>(in.shared->data) : nullptr;
        const std::int32_t* ids_ptr =
            in.ids != nullptr ? static_cast<const std::int32_t*>(in.ids->data) : nullptr;
        const int ids_stride =
            in.ids != nullptr ? static_cast<int>(in.ids->nb[1] / sizeof(std::int32_t)) : 0;
        if (in.down->type == GGML_TYPE_BF16) {
          MoeCombineHcKernel<true><<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
              in.down->data, ids_ptr,
              in.scale != nullptr ? static_cast<const float*>(in.scale->data) : nullptr,
              in.weights != nullptr ? static_cast<const float*>(in.weights->data) : nullptr,
              shared_ptr, in.gate != nullptr ? static_cast<const float*>(in.gate->data) : nullptr,
              static_cast<const float4*>(res->data), static_cast<const float*>(hc->src[2]->data),
              static_cast<float4*>(hc->data), static_cast<int>(in.down->ne[0] / 4),
              static_cast<int>(in.down->ne[1]), ids_stride,
              in.scale != nullptr ? static_cast<int>(in.scale->ne[0]) : 0, hc_streams,
              1.0f / static_cast<float>(hc_streams), 0.0f, total4, bf16_in, bf16_out);
        } else {
          MoeCombineHcKernel<false><<<Blocks(total4, kThreads), kThreads, 0, context.stream()>>>(
              in.down->data, ids_ptr,
              in.scale != nullptr ? static_cast<const float*>(in.scale->data) : nullptr,
              in.weights != nullptr ? static_cast<const float*>(in.weights->data) : nullptr,
              shared_ptr, in.gate != nullptr ? static_cast<const float*>(in.gate->data) : nullptr,
              static_cast<const float4*>(res->data), static_cast<const float*>(hc->src[2]->data),
              static_cast<float4*>(hc->data), static_cast<int>(in.down->ne[0] / 4),
              static_cast<int>(in.down->ne[1]), ids_stride,
              in.scale != nullptr ? static_cast<int>(in.scale->ne[0]) : 0, hc_streams,
              1.0f / static_cast<float>(hc_streams), 0.0f, total4, bf16_in, bf16_out);
        }
      });
}

std::expected<void, KernelFailure> RunMoeCombineHc(LaunchContext& launch, ggml_tensor* combine,
                                                   ggml_tensor* hc) {
  return RunMoeCombineHcEx(launch, combine, hc, false, false);
}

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

std::expected<void, KernelFailure> RunHcPrepEx(LaunchContext& launch, ggml_tensor* node,
                                               bool bf16_in, bool bf16_out) {
  if (bf16_in || bf16_out) {
    if (auto checked = CheckHcPrepBf16(node, bf16_in, bf16_out); !checked) {
      return checked;
    }
  } else if (auto checked = CheckHcPrep(node); !checked) {
    return checked;
  }
  const HcPrepLayout layout{.width = node->src[0]->ne[0],
                            .hc = node->src[0]->ne[1],
                            .t = node->src[0]->ne[2],
                            .combine = LlmpOpInt(node, 3) == 1,
                            .inject = LlmpOpInt(node, 4) == 1};
  const auto raw_kind = static_cast<HcInjectKind>(LlmpOpInt(node, 6));
  const HcInjectKind inject_kind =
      layout.inject ? (raw_kind == HcInjectKind::kNone ? HcInjectKind::kBf16 : raw_kind)
                    : HcInjectKind::kNone;
  const std::int32_t affine_flags = static_cast<std::int32_t>(LlmpOpInt(node, 7));
  const bool affine_has_aux = (affine_flags & (1 << 23)) != 0;
  const bool xn_f16 = (affine_flags & (1 << 24)) != 0;
  int inject_arity = 0;
  HcInjectDevice inject_q{};
  inject_q.kind = inject_kind;
  inject_q.wide = layout.width * layout.hc;
  if (inject_kind == HcInjectKind::kBf16 || inject_kind == HcInjectKind::kF16) {
    inject_arity = 1;
    inject_q.codes = static_cast<const std::uint8_t*>(node->src[2]->data);
  } else if (inject_kind == HcInjectKind::kQ8_0) {
    inject_arity = 1;
    inject_q.codes = static_cast<const std::uint8_t*>(node->src[2]->data);
    inject_q.code_row_bytes = static_cast<std::int64_t>(node->src[2]->nb[1]);
  } else if (inject_kind == HcInjectKind::kAffine) {
    inject_arity = affine_has_aux ? 3 : 2;
    inject_q.codes = static_cast<const std::uint8_t*>(node->src[2]->data);
    inject_q.scales = static_cast<const std::uint8_t*>(node->src[3]->data);
    inject_q.aux = affine_has_aux ? static_cast<const std::uint8_t*>(node->src[4]->data) : nullptr;
    inject_q.code_row_bytes = node->src[2]->ne[0];
    inject_q.scale_row_bytes = node->src[3]->ne[0];
    inject_q.aux_row_bytes = affine_has_aux ? node->src[4]->ne[0] : 0;
    inject_q.bits = affine_flags & 0xFF;
    inject_q.group = (affine_flags >> 8) & 0xFF;
    inject_q.group_shift = (inject_q.group > 0 && (inject_q.group & (inject_q.group - 1)) == 0)
                               ? __builtin_ctz(static_cast<unsigned>(inject_q.group))
                               : -1;
    inject_q.scale_elem = (affine_flags >> 20) & 3;
    inject_q.zero_point = (affine_flags & (1 << 22)) != 0;
  } else if (inject_kind == HcInjectKind::kMxfp8Split || inject_kind == HcInjectKind::kMxfp8Atoms) {
    inject_arity = 2;
    inject_q.codes = static_cast<const std::uint8_t*>(node->src[2]->data);
    inject_q.scales = static_cast<const std::uint8_t*>(node->src[3]->data);
  }
  const int next = 2 + inject_arity;
  if (!HcPrepVectorExtents(static_cast<std::uint64_t>(layout.width),
                           static_cast<std::uint64_t>(layout.hc),
                           static_cast<std::uint64_t>(layout.t))) {
    return launch.Run(base::Bytes(0), [node, layout, next, inject_q,
                                       xn_f16](ggml_backend_cuda_context& context) {
      auto* blob = static_cast<std::uint8_t*>(node->data);
      const auto* x = static_cast<const float*>(node->src[0]->data);
      const auto* norm = static_cast<const float*>(node->src[1]->data);
      const auto* out = layout.combine ? static_cast<const float*>(node->src[next]->data) : nullptr;
      const auto* logits_in =
          layout.combine ? static_cast<const float*>(node->src[next + 1]->data) : nullptr;
      auto* streams = layout.combine ? reinterpret_cast<float*>(blob) : nullptr;
      auto* normed = reinterpret_cast<nv_bfloat16*>(blob + layout.normed());
      auto* inverse = layout.inject ? reinterpret_cast<float*>(blob + layout.inverse()) : nullptr;
      const auto rows = layout.hc * layout.t;
      const auto grid = static_cast<unsigned>(std::min<std::int64_t>(rows, 65535));
      HcPrepScalarKernel<<<grid, 256, 0, context.stream()>>>(
          x, norm, out, logits_in, streams, normed, inverse, layout.width, layout.hc, rows,
          LlmpOpFloat(node, 5), xn_f16);
      if (layout.inject) {
        HcPrepInjectScalarKernel<<<grid, 256, 0, context.stream()>>>(
            layout.combine ? streams : x, norm, inject_q, inverse,
            reinterpret_cast<float*>(blob + layout.logits()), layout.width, layout.hc, rows);
      }
    });
  }
  // The cluster form needs thread-block clusters (compute capability 9.0 and
  // later): not the discrete sm_86 (D-082), which keeps a block a token.
  const int cc = ggml_cuda_info().devices[launch.device()].cc;
  const bool clusters = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_HOPPER;
  const bool quant_inject =
      inject_kind != HcInjectKind::kNone && inject_kind != HcInjectKind::kBf16;
  return launch.Run(base::Bytes(0), [node, clusters, next, inject_q, quant_inject, bf16_in,
                                     bf16_out, xn_f16](ggml_backend_cuda_context& context) {
    const HcPrepLayout l{.width = LlmpOpInt(node, 0),
                         .hc = LlmpOpInt(node, 1),
                         .t = LlmpOpInt(node, 2),
                         .combine = LlmpOpInt(node, 3) == 1,
                         .inject = LlmpOpInt(node, 4) == 1};
    auto* blob = static_cast<std::uint8_t*>(node->data);
    const auto* x = static_cast<const float4*>(node->src[0]->data);
    const auto* norm = static_cast<const float4*>(node->src[1]->data);
    const auto* inject = (l.inject && !quant_inject) ? static_cast<const uint2*>(node->src[2]->data)
                                                     : static_cast<const uint2*>(nullptr);
    const auto* out = l.combine ? static_cast<const float4*>(node->src[next]->data)
                                : static_cast<const float4*>(nullptr);
    const auto* logits_in = l.combine ? static_cast<const float*>(node->src[next + 1]->data)
                                      : static_cast<const float*>(nullptr);
    auto* streams = reinterpret_cast<float4*>(blob + HcPrepLayout::streams());
    auto* normed = reinterpret_cast<uint2*>(blob + l.normed());
    auto* logits = reinterpret_cast<float*>(blob + l.logits());
    const int width = static_cast<int>(l.width);
    const int hc = static_cast<int>(l.hc);
    const float eps = LlmpOpFloat(node, 5);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    cudaStream_t s = context.stream();
    const bool fast_bf16 = !quant_inject && l.inject && inject_q.kind == HcInjectKind::kBf16 &&
                           hc == 4 && width <= 4096 && (width % 4) == 0;
    const bool fast_f16 = l.inject && inject_q.kind == HcInjectKind::kF16 && hc == 4 &&
                          width <= 4096 && (width % 4) == 0;
    const bool fast_quant =
        quant_inject && !fast_f16 && l.inject && hc == 4 && width <= 4096 && (width % 4) == 0;
    if (fast_bf16 || fast_f16 || fast_quant) {
      const bool mlx4_bf16_8 = fast_quant && inject_q.kind == HcInjectKind::kAffine &&
                               inject_q.bits == 4 && !inject_q.zero_point &&
                               inject_q.aux != nullptr && inject_q.scale_elem == 2 &&
                               inject_q.group_shift >= 0 && inject_q.group >= 8;
      const bool aligned8 =
          (width % 8) == 0 && (reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U &&
          (reinterpret_cast<std::uintptr_t>(norm) & 15U) == 0U &&
          (reinterpret_cast<std::uintptr_t>(normed) & 15U) == 0U &&
          (!(fast_bf16 || fast_f16) ||
           (reinterpret_cast<std::uintptr_t>(inject_q.codes) & 15U) == 0U) &&
          (!mlx4_bf16_8 || ((reinterpret_cast<std::uintptr_t>(inject_q.codes) & 3U) == 0U &&
                            (inject_q.code_row_bytes & 3) == 0)) &&
          (!l.combine || ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U &&
                          (reinterpret_cast<std::uintptr_t>(streams) & 15U) == 0U));
      if (aligned8) {
        auto* normed_u4 = reinterpret_cast<uint4*>(normed);
        const int w8 = width / 8;
        if (l.t <= kHcPrepClusterTokens && clusters && w8 >= 128) {
          const int cdim = w8 >= 256 ? 8 : 4;
          const int per = (w8 + cdim - 1) / cdim;
          const auto cthreads = static_cast<unsigned>(((per + 31) / 32) * 32);
          cudaLaunchConfig_t config{};
          config.gridDim = dim3(static_cast<unsigned>(cdim), static_cast<unsigned>(l.t));
          config.blockDim = dim3(cthreads);
          config.stream = s;
          cudaLaunchAttribute attrs[2]{};
          attrs[0].id = cudaLaunchAttributeClusterDimension;
          attrs[0].val.clusterDim.x = static_cast<unsigned>(cdim);
          attrs[0].val.clusterDim.y = 1;
          attrs[0].val.clusterDim.z = 1;
          attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
          attrs[1].val.programmaticStreamSerializationAllowed = 1;
          config.attrs = attrs;
          config.numAttrs = 2;
          const auto launch_c8 = [&](auto kernel) {
            CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, x, norm, inject_q, out, logits_in,
                                          streams, normed_u4, logits, width, eps, bf16_in, bf16_out,
                                          xn_f16));
          };
          if (l.combine) {
            if (fast_bf16) {
              launch_c8(HcPrepFastCluster8Kernel<true, HcFastInject::kBf16>);
            } else if (fast_f16) {
              launch_c8(HcPrepFastCluster8Kernel<true, HcFastInject::kF16>);
            } else if (mlx4_bf16_8) {
              launch_c8(HcPrepFastCluster8Kernel<true, HcFastInject::kMlx4Bf16>);
            } else {
              launch_c8(HcPrepFastCluster8Kernel<true, HcFastInject::kGeneric>);
            }
          } else {
            if (fast_bf16) {
              launch_c8(HcPrepFastCluster8Kernel<false, HcFastInject::kBf16>);
            } else if (fast_f16) {
              launch_c8(HcPrepFastCluster8Kernel<false, HcFastInject::kF16>);
            } else if (mlx4_bf16_8) {
              launch_c8(HcPrepFastCluster8Kernel<false, HcFastInject::kMlx4Bf16>);
            } else {
              launch_c8(HcPrepFastCluster8Kernel<false, HcFastInject::kGeneric>);
            }
          }
          return;
        }
        const auto threads8 = static_cast<unsigned>(((w8 + 31) / 32) * 32);
        const auto grid8 = static_cast<unsigned>(l.t);
        const bool prefetch8 = (l.t <= 16);
        const auto launch_fast8 = [&](auto kernel) {
          const ggml_cuda_kernel_launch_params params(dim3(grid8), dim3(threads8), 0, s);
          ggml_cuda_kernel_launch(kernel, params, x, norm, inject_q, out, logits_in, streams,
                                  normed_u4, logits, width, eps, bf16_in, bf16_out, xn_f16,
                                  std::int64_t{0}, false);
        };
        if (l.combine) {
          if (fast_bf16) {
            prefetch8 ? launch_fast8(HcPrepFast8Kernel<true, HcFastInject::kBf16, true>)
                      : launch_fast8(HcPrepFast8Kernel<true, HcFastInject::kBf16, false>);
          } else if (fast_f16) {
            prefetch8 ? launch_fast8(HcPrepFast8Kernel<true, HcFastInject::kF16, true>)
                      : launch_fast8(HcPrepFast8Kernel<true, HcFastInject::kF16, false>);
          } else if (mlx4_bf16_8) {
            prefetch8 ? launch_fast8(HcPrepFast8Kernel<true, HcFastInject::kMlx4Bf16, true>)
                      : launch_fast8(HcPrepFast8Kernel<true, HcFastInject::kMlx4Bf16, false>);
          } else {
            prefetch8 ? launch_fast8(HcPrepFast8Kernel<true, HcFastInject::kGeneric, true>)
                      : launch_fast8(HcPrepFast8Kernel<true, HcFastInject::kGeneric, false>);
          }
        } else {
          if (fast_bf16) {
            prefetch8 ? launch_fast8(HcPrepFast8Kernel<false, HcFastInject::kBf16, true>)
                      : launch_fast8(HcPrepFast8Kernel<false, HcFastInject::kBf16, false>);
          } else if (fast_f16) {
            prefetch8 ? launch_fast8(HcPrepFast8Kernel<false, HcFastInject::kF16, true>)
                      : launch_fast8(HcPrepFast8Kernel<false, HcFastInject::kF16, false>);
          } else if (mlx4_bf16_8) {
            prefetch8 ? launch_fast8(HcPrepFast8Kernel<false, HcFastInject::kMlx4Bf16, true>)
                      : launch_fast8(HcPrepFast8Kernel<false, HcFastInject::kMlx4Bf16, false>);
          } else {
            prefetch8 ? launch_fast8(HcPrepFast8Kernel<false, HcFastInject::kGeneric, true>)
                      : launch_fast8(HcPrepFast8Kernel<false, HcFastInject::kGeneric, false>);
          }
        }
        return;
      }
      const auto threads = static_cast<unsigned>(((width / 4) + 31) / 32 * 32);
      const auto grid = static_cast<unsigned>(l.t);
      const bool mlx4_bf16 = fast_quant && inject_q.kind == HcInjectKind::kAffine &&
                             inject_q.bits == 4 && !inject_q.zero_point &&
                             inject_q.aux != nullptr && inject_q.scale_elem == 2 &&
                             inject_q.group_shift >= 0;
      const bool prefetch = (l.t <= 16);
      const auto launch_fast = [&](auto kernel) {
        const ggml_cuda_kernel_launch_params params(dim3(grid), dim3(threads), 0, s);
        ggml_cuda_kernel_launch(kernel, params, x, norm, inject_q, out, logits_in, streams, normed,
                                logits, width, eps, bf16_in, bf16_out, xn_f16);
      };
      if (l.combine) {
        if (fast_bf16) {
          prefetch ? launch_fast(HcPrepFastKernel<true, HcFastInject::kBf16, true>)
                   : launch_fast(HcPrepFastKernel<true, HcFastInject::kBf16, false>);
        } else if (fast_f16) {
          prefetch ? launch_fast(HcPrepFastKernel<true, HcFastInject::kF16, true>)
                   : launch_fast(HcPrepFastKernel<true, HcFastInject::kF16, false>);
        } else if (mlx4_bf16) {
          prefetch ? launch_fast(HcPrepFastKernel<true, HcFastInject::kMlx4Bf16, true>)
                   : launch_fast(HcPrepFastKernel<true, HcFastInject::kMlx4Bf16, false>);
        } else {
          prefetch ? launch_fast(HcPrepFastKernel<true, HcFastInject::kGeneric, true>)
                   : launch_fast(HcPrepFastKernel<true, HcFastInject::kGeneric, false>);
        }
      } else {
        if (fast_bf16) {
          prefetch ? launch_fast(HcPrepFastKernel<false, HcFastInject::kBf16, true>)
                   : launch_fast(HcPrepFastKernel<false, HcFastInject::kBf16, false>);
        } else if (fast_f16) {
          prefetch ? launch_fast(HcPrepFastKernel<false, HcFastInject::kF16, true>)
                   : launch_fast(HcPrepFastKernel<false, HcFastInject::kF16, false>);
        } else if (mlx4_bf16) {
          prefetch ? launch_fast(HcPrepFastKernel<false, HcFastInject::kMlx4Bf16, true>)
                   : launch_fast(HcPrepFastKernel<false, HcFastInject::kMlx4Bf16, false>);
        } else {
          prefetch ? launch_fast(HcPrepFastKernel<false, HcFastInject::kGeneric, true>)
                   : launch_fast(HcPrepFastKernel<false, HcFastInject::kGeneric, false>);
        }
      }
      return;
    }
    if (l.t <= kHcPrepClusterTokens && clusters) {
      const int per = ((width / 4) + kHcPrepCluster - 1) / kHcPrepCluster;
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(kHcPrepCluster, static_cast<unsigned>(l.t));
      config.blockDim = dim3(static_cast<unsigned>((per + 31) / 32 * 32));
      config.stream = s;
      cudaLaunchAttribute attribute{};
      attribute.id = cudaLaunchAttributeClusterDimension;
      attribute.val.clusterDim.x = kHcPrepCluster;
      attribute.val.clusterDim.y = 1;
      attribute.val.clusterDim.z = 1;
      config.attrs = &attribute;
      config.numAttrs = 1;
      const auto go = [&](auto kernel) {
        CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, x, norm, inject, inject_q, out, logits_in,
                                      streams, normed, logits, width, hc, eps, inv_hc, xn_f16));
      };
      if (l.combine && l.inject) {
        quant_inject ? go(HcPrepClusterKernel<true, true, true>)
                     : go(HcPrepClusterKernel<true, true, false>);
      } else if (l.combine) {
        go(HcPrepClusterKernel<true, false, false>);
      } else if (l.inject) {
        quant_inject ? go(HcPrepClusterKernel<false, true, true>)
                     : go(HcPrepClusterKernel<false, true, false>);
      } else {
        go(HcPrepClusterKernel<false, false, false>);
      }
      return;
    }
    const auto threads = static_cast<unsigned>(((width / 4) + 31) / 32 * 32);
    const auto grid = static_cast<unsigned>(l.t);
    if (l.combine && l.inject) {
      if (quant_inject) {
        HcPrepKernel<true, true, true><<<grid, threads, 0, s>>>(x, norm, inject, inject_q, out,
                                                                logits_in, streams, normed, logits,
                                                                width, hc, eps, inv_hc, xn_f16);
      } else {
        HcPrepKernel<true, true, false><<<grid, threads, 0, s>>>(x, norm, inject, inject_q, out,
                                                                 logits_in, streams, normed, logits,
                                                                 width, hc, eps, inv_hc, xn_f16);
      }
    } else if (l.combine) {
      HcPrepKernel<true, false, false><<<grid, threads, 0, s>>>(x, norm, inject, inject_q, out,
                                                                logits_in, streams, normed, logits,
                                                                width, hc, eps, inv_hc, xn_f16);
    } else if (l.inject) {
      if (quant_inject) {
        HcPrepKernel<false, true, true><<<grid, threads, 0, s>>>(x, norm, inject, inject_q, out,
                                                                 logits_in, streams, normed, logits,
                                                                 width, hc, eps, inv_hc, xn_f16);
      } else {
        HcPrepKernel<false, true, false>
            <<<grid, threads, 0, s>>>(x, norm, inject, inject_q, out, logits_in, streams, normed,
                                      logits, width, hc, eps, inv_hc, xn_f16);
      }
    } else {
      HcPrepKernel<false, false, false><<<grid, threads, 0, s>>>(x, norm, inject, inject_q, out,
                                                                 logits_in, streams, normed, logits,
                                                                 width, hc, eps, inv_hc, xn_f16);
    }
  });
}

std::expected<void, KernelFailure> RunHcPrep(LaunchContext& launch, ggml_tensor* node) {
  return RunHcPrepEx(launch, node, false, false);
}

namespace {

std::uint64_t QueryL2CacheBytes(int device) {
  static std::array<std::once_flag, GGML_CUDA_MAX_DEVICES> once;
  static std::array<std::uint64_t, GGML_CUDA_MAX_DEVICES> cached{};
  if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return 0;
  std::call_once(once[static_cast<std::size_t>(device)], [device] {
    const auto facts = providers::QueryDeviceFacts(device);
    cached[static_cast<std::size_t>(device)] = facts ? facts->l2_cache_bytes : 0U;
  });
  return cached[static_cast<std::size_t>(device)];
}

struct MoeCombineResolved {
  bool sorted = false;
  bool bf16_down = false;
  const void* down_raw = nullptr;
  const std::int32_t* ids = nullptr;
  int ids_stride = 0;
  const std::int32_t* route_pos = nullptr;
  const std::int32_t* route_expert = nullptr;
  const float* row_scales = nullptr;
  const float* down_scale = nullptr;
  const float* weights = nullptr;
  const float4* shared = nullptr;
  const float* shared_gate = nullptr;
  int used = 0;
  int experts = 0;
};

MoeCombineResolved ResolveMoeCombine(const ggml_tensor* combine) {
  MoeCombineResolved out{};
  const LlmpOp op = LlmpOpOf(combine);
  if (op == LlmpOp::kMoeCombineSorted) {
    out.sorted = true;
    out.bf16_down = true;
    out.down_raw = combine->src[0]->data;
    const ggml_tensor* a = combine->src[1];
    const ggml_tensor* route = combine->src[2];
    const std::int64_t experts = LlmpOpInt(route, 0);
    const std::int64_t used = LlmpOpInt(route, 1);
    const std::int64_t tokens = LlmpOpInt(route, 2);
    const std::int64_t slots = used * tokens;
    const moe::RouteLayout rl{.experts = experts, .slots = slots, .chunks = 0};
    const auto* rbase = static_cast<const std::int32_t*>(route->data);
    out.route_pos = rbase + rl.position();
    out.route_expert = rbase + rl.expert();
    const moe::QuantLayout ql{.k = static_cast<std::uint64_t>(LlmpOpInt(a, 3)),
                              .slots = static_cast<std::uint64_t>(slots),
                              .experts = static_cast<std::uint64_t>(experts)};
    out.row_scales =
        reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(a->data) + ql.row_scales());
    out.down_scale = static_cast<const float*>(combine->src[3]->data);
    int at = 4;
    const ggml_tensor* w = LlmpOpInt(combine, 3) == 1 ? nullptr : combine->src[at++];
    const ggml_tensor* sh = LlmpOpInt(combine, 5) == 1 ? nullptr : combine->src[at++];
    const ggml_tensor* g = LlmpOpInt(combine, 4) == 1 ? nullptr : combine->src[at];
    out.weights = w != nullptr ? static_cast<const float*>(w->data) : nullptr;
    out.shared = sh != nullptr ? static_cast<const float4*>(sh->data) : nullptr;
    out.shared_gate = g != nullptr ? static_cast<const float*>(g->data) : nullptr;
    out.used = static_cast<int>(used);
    out.experts = static_cast<int>(experts);
    return out;
  }
  if (op == LlmpOp::kMxfp8MoeCombineSorted) {
    out.sorted = true;
    out.bf16_down = false;
    out.down_raw = combine->src[0]->data;
    const ggml_tensor* route = combine->src[1];
    const std::int64_t experts = LlmpOpInt(route, 0);
    const std::int64_t used = LlmpOpInt(route, 1);
    const std::int64_t tokens = LlmpOpInt(route, 2);
    const std::int64_t slots = used * tokens;
    const moe::RouteLayout rl{.experts = experts, .slots = slots, .chunks = 0};
    const auto* rbase = static_cast<const std::int32_t*>(route->data);
    out.route_pos = rbase + rl.position();
    out.route_expert = rbase + rl.expert();
    int at = 2;
    const ggml_tensor* w = LlmpOpInt(combine, 3) == 1 ? nullptr : combine->src[at++];
    const ggml_tensor* sh = LlmpOpInt(combine, 5) == 1 ? nullptr : combine->src[at++];
    const ggml_tensor* g = LlmpOpInt(combine, 4) == 1 ? nullptr : combine->src[at];
    out.weights = w != nullptr ? static_cast<const float*>(w->data) : nullptr;
    out.shared = sh != nullptr ? static_cast<const float4*>(sh->data) : nullptr;
    out.shared_gate = g != nullptr ? static_cast<const float*>(g->data) : nullptr;
    out.used = static_cast<int>(used);
    out.experts = static_cast<int>(experts);
    return out;
  }
  const MoeCombineInputs in = ExtractMoeCombineInputs(combine);
  out.sorted = false;
  out.bf16_down = (in.down->type == GGML_TYPE_BF16);
  out.down_raw = in.down->data;
  out.ids = in.ids != nullptr ? static_cast<const std::int32_t*>(in.ids->data) : nullptr;
  out.ids_stride = in.ids != nullptr ? static_cast<int>(in.ids->nb[1] / sizeof(std::int32_t)) : 0;
  out.down_scale = in.scale != nullptr ? static_cast<const float*>(in.scale->data) : nullptr;
  out.weights = in.weights != nullptr ? static_cast<const float*>(in.weights->data) : nullptr;
  out.shared = in.shared != nullptr ? static_cast<const float4*>(in.shared->data) : nullptr;
  out.shared_gate = in.gate != nullptr ? static_cast<const float*>(in.gate->data) : nullptr;
  out.used = static_cast<int>(in.down->ne[1]);
  out.experts = in.scale != nullptr ? static_cast<int>(in.scale->ne[0]) : 0;
  return out;
}

void PopulateHcInjectDevice(const ggml_tensor* prep, const HcPrepLayout& layout,
                            HcInjectDevice& inject_q, int& inject_arity, bool& xn_f16) {
  const auto raw_kind = static_cast<HcInjectKind>(LlmpOpInt(prep, 6));
  const HcInjectKind inject_kind =
      layout.inject ? (raw_kind == HcInjectKind::kNone ? HcInjectKind::kBf16 : raw_kind)
                    : HcInjectKind::kNone;
  const std::int32_t affine_flags = static_cast<std::int32_t>(LlmpOpInt(prep, 7));
  const bool affine_has_aux = (affine_flags & (1 << 23)) != 0;
  xn_f16 = (affine_flags & (1 << 24)) != 0;
  inject_arity = 0;
  inject_q = HcInjectDevice{};
  inject_q.kind = inject_kind;
  inject_q.wide = layout.width * layout.hc;
  if (inject_kind == HcInjectKind::kBf16 || inject_kind == HcInjectKind::kF16) {
    inject_arity = 1;
    inject_q.codes = static_cast<const std::uint8_t*>(prep->src[2]->data);
  } else if (inject_kind == HcInjectKind::kQ8_0) {
    inject_arity = 1;
    inject_q.codes = static_cast<const std::uint8_t*>(prep->src[2]->data);
    inject_q.code_row_bytes = static_cast<std::int64_t>(prep->src[2]->nb[1]);
  } else if (inject_kind == HcInjectKind::kAffine) {
    inject_arity = affine_has_aux ? 3 : 2;
    inject_q.codes = static_cast<const std::uint8_t*>(prep->src[2]->data);
    inject_q.scales = static_cast<const std::uint8_t*>(prep->src[3]->data);
    inject_q.aux = affine_has_aux ? static_cast<const std::uint8_t*>(prep->src[4]->data) : nullptr;
    inject_q.code_row_bytes = prep->src[2]->ne[0];
    inject_q.scale_row_bytes = prep->src[3]->ne[0];
    inject_q.aux_row_bytes = affine_has_aux ? prep->src[4]->ne[0] : 0;
    inject_q.bits = affine_flags & 0xFF;
    inject_q.group = (affine_flags >> 8) & 0xFF;
    inject_q.group_shift = (inject_q.group > 0 && (inject_q.group & (inject_q.group - 1)) == 0)
                               ? __builtin_ctz(static_cast<unsigned>(inject_q.group))
                               : -1;
    inject_q.scale_elem = (affine_flags >> 20) & 3;
    inject_q.zero_point = (affine_flags & (1 << 22)) != 0;
  } else if (inject_kind == HcInjectKind::kMxfp8Split || inject_kind == HcInjectKind::kMxfp8Atoms) {
    inject_arity = 2;
    inject_q.codes = static_cast<const std::uint8_t*>(prep->src[2]->data);
    inject_q.scales = static_cast<const std::uint8_t*>(prep->src[3]->data);
  }
}

void LaunchHcPrepFast8Wave(cudaStream_t s, const float4* x, const float4* norm,
                           const HcInjectDevice& inject_q, const float4* out,
                           const float* logits_in, float4* streams, uint4* normed_u4, float* logits,
                           int width, float eps, bool combine, bool bf16_in, bool bf16_out,
                           bool xn_f16, std::int64_t total_t, std::int64_t t_offset,
                           std::int64_t wave_t, bool l2_normed) {
  const int w8 = width / 8;
  const auto threads8 = static_cast<unsigned>(((w8 + 31) / 32) * 32);
  const auto grid8 = static_cast<unsigned>(wave_t);
  const bool prefetch8 = (total_t <= 16);
  const bool fast_bf16 = inject_q.kind == HcInjectKind::kBf16;
  const bool fast_f16 = inject_q.kind == HcInjectKind::kF16;
  const bool mlx4_bf16_8 = !fast_bf16 && !fast_f16 && inject_q.kind == HcInjectKind::kAffine &&
                           inject_q.bits == 4 && !inject_q.zero_point && inject_q.aux != nullptr &&
                           inject_q.scale_elem == 2 && inject_q.group_shift >= 0 &&
                           inject_q.group >= 8 &&
                           (reinterpret_cast<std::uintptr_t>(inject_q.codes) & 3U) == 0U &&
                           (inject_q.code_row_bytes & 3) == 0;
  const auto go = [&](auto kernel) {
    const ggml_cuda_kernel_launch_params params(dim3(grid8), dim3(threads8), 0, s);
    ggml_cuda_kernel_launch(kernel, params, x, norm, inject_q, out, logits_in, streams, normed_u4,
                            logits, width, eps, bf16_in, bf16_out, xn_f16, t_offset, l2_normed);
  };
  if (combine) {
    if (fast_bf16) {
      prefetch8 ? go(HcPrepFast8Kernel<true, HcFastInject::kBf16, true>)
                : go(HcPrepFast8Kernel<true, HcFastInject::kBf16, false>);
    } else if (fast_f16) {
      prefetch8 ? go(HcPrepFast8Kernel<true, HcFastInject::kF16, true>)
                : go(HcPrepFast8Kernel<true, HcFastInject::kF16, false>);
    } else if (mlx4_bf16_8) {
      prefetch8 ? go(HcPrepFast8Kernel<true, HcFastInject::kMlx4Bf16, true>)
                : go(HcPrepFast8Kernel<true, HcFastInject::kMlx4Bf16, false>);
    } else {
      prefetch8 ? go(HcPrepFast8Kernel<true, HcFastInject::kGeneric, true>)
                : go(HcPrepFast8Kernel<true, HcFastInject::kGeneric, false>);
    }
  } else {
    if (fast_bf16) {
      prefetch8 ? go(HcPrepFast8Kernel<false, HcFastInject::kBf16, true>)
                : go(HcPrepFast8Kernel<false, HcFastInject::kBf16, false>);
    } else if (fast_f16) {
      prefetch8 ? go(HcPrepFast8Kernel<false, HcFastInject::kF16, true>)
                : go(HcPrepFast8Kernel<false, HcFastInject::kF16, false>);
    } else if (mlx4_bf16_8) {
      prefetch8 ? go(HcPrepFast8Kernel<false, HcFastInject::kMlx4Bf16, true>)
                : go(HcPrepFast8Kernel<false, HcFastInject::kMlx4Bf16, false>);
    } else {
      prefetch8 ? go(HcPrepFast8Kernel<false, HcFastInject::kGeneric, true>)
                : go(HcPrepFast8Kernel<false, HcFastInject::kGeneric, false>);
    }
  }
}

void LaunchMoeCombineHcPrepWave(cudaStream_t s, const MoeCombineResolved& c, const float4* x,
                                const float4* norm, const HcInjectDevice& inject_q,
                                const float* logits_in, float4* streams, uint2* normed,
                                float* logits, int width, float eps, bool bf16_in, bool bf16_out,
                                bool xn_f16, std::int64_t total_t, std::int64_t t_offset,
                                std::int64_t wave_t, bool l2_normed) {
  const bool fast_bf16 = inject_q.kind == HcInjectKind::kBf16;
  const bool fast_f16 = inject_q.kind == HcInjectKind::kF16;
  const bool mlx4_bf16_8 = !fast_bf16 && !fast_f16 && inject_q.kind == HcInjectKind::kAffine &&
                           inject_q.bits == 4 && !inject_q.zero_point && inject_q.aux != nullptr &&
                           inject_q.scale_elem == 2 && inject_q.group_shift >= 0 &&
                           inject_q.group >= 8 &&
                           (reinterpret_cast<std::uintptr_t>(inject_q.codes) & 3U) == 0U &&
                           (inject_q.code_row_bytes & 3) == 0;
  const bool aligned8 =
      (width % 8) == 0 && (reinterpret_cast<std::uintptr_t>(c.down_raw) & 15U) == 0U &&
      (c.shared == nullptr || (reinterpret_cast<std::uintptr_t>(c.shared) & 15U) == 0U) &&
      (reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U &&
      (reinterpret_cast<std::uintptr_t>(norm) & 15U) == 0U &&
      (reinterpret_cast<std::uintptr_t>(streams) & 15U) == 0U &&
      (reinterpret_cast<std::uintptr_t>(normed) & 15U) == 0U &&
      (!(fast_bf16 || fast_f16) || (reinterpret_cast<std::uintptr_t>(inject_q.codes) & 15U) == 0U);
  if (aligned8 || c.sorted) {
    const int w8 = width / 8;
    const auto threads8 = static_cast<unsigned>(((w8 + 31) / 32) * 32);
    const auto grid8 = static_cast<unsigned>(wave_t);
    const bool prefetch8 = (total_t <= 16);
    auto* normed_u4 = reinterpret_cast<uint4*>(normed);
    const auto go8 = [&](auto kernel) {
      const ggml_cuda_kernel_launch_params params(dim3(grid8), dim3(threads8), 0, s);
      ggml_cuda_kernel_launch(kernel, params, c.down_raw, c.ids, c.route_pos, c.route_expert,
                              c.row_scales, c.down_scale, c.weights, c.shared, c.shared_gate,
                              c.used, c.ids_stride, c.experts, x, norm, inject_q, logits_in,
                              streams, normed_u4, logits, width, eps, c.bf16_down, bf16_in,
                              bf16_out, xn_f16, t_offset, l2_normed);
    };
    if (c.sorted) {
      if (fast_bf16) {
        prefetch8 ? go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kBf16, true, true>)
                  : go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kBf16, true, false>);
      } else if (fast_f16) {
        prefetch8 ? go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kF16, true, true>)
                  : go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kF16, true, false>);
      } else if (mlx4_bf16_8) {
        prefetch8 ? go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kMlx4Bf16, true, true>)
                  : go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kMlx4Bf16, true, false>);
      } else {
        prefetch8 ? go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kGeneric, true, true>)
                  : go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kGeneric, true, false>);
      }
    } else {
      if (fast_bf16) {
        prefetch8 ? go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kBf16, false, true>)
                  : go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kBf16, false, false>);
      } else if (fast_f16) {
        prefetch8 ? go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kF16, false, true>)
                  : go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kF16, false, false>);
      } else if (mlx4_bf16_8) {
        prefetch8 ? go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kMlx4Bf16, false, true>)
                  : go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kMlx4Bf16, false, false>);
      } else {
        prefetch8 ? go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kGeneric, false, true>)
                  : go8(MoeCombineHcPrepFast8Kernel<HcFastInject::kGeneric, false, false>);
      }
    }
    return;
  }
  const auto threads = static_cast<unsigned>(((width / 4) + 31) / 32 * 32);
  const auto grid = static_cast<unsigned>(wave_t);
  const bool mlx4_bf16 = !fast_bf16 && !fast_f16 && inject_q.kind == HcInjectKind::kAffine &&
                         inject_q.bits == 4 && !inject_q.zero_point && inject_q.aux != nullptr &&
                         inject_q.scale_elem == 2 && inject_q.group_shift >= 0;
  const bool prefetch = (total_t <= 16);
  const auto launch_fused = [&](auto kernel) {
    const ggml_cuda_kernel_launch_params params(dim3(grid), dim3(threads), 0, s);
    ggml_cuda_kernel_launch(kernel, params, c.down_raw, c.ids, c.down_scale, c.weights, c.shared,
                            c.shared_gate, c.used, c.ids_stride, c.experts, x, norm, inject_q,
                            logits_in, streams, normed, logits, width, eps, c.bf16_down, prefetch,
                            bf16_in, bf16_out, xn_f16);
  };
  if (fast_bf16) {
    launch_fused(MoeCombineHcPrepFastKernel<HcFastInject::kBf16>);
  } else if (fast_f16) {
    launch_fused(MoeCombineHcPrepFastKernel<HcFastInject::kF16>);
  } else if (mlx4_bf16) {
    launch_fused(MoeCombineHcPrepFastKernel<HcFastInject::kMlx4Bf16>);
  } else {
    launch_fused(MoeCombineHcPrepFastKernel<HcFastInject::kGeneric>);
  }
}

void LaunchBf16GemmWave(ggml_backend_cuda_context& context, std::uint64_t lt_base,
                        std::uint64_t lt_size, const void* weights_data, const void* x_data,
                        void* out_data, int n, int t, int k, bool is_f16, bool out_half) {
  if (!is_f16) {
    if (internal::TryHeuristicBf16Gemm(context, lt_base, lt_size, n, t, k, weights_data, x_data,
                                       out_data, out_half)) {
      return;
    }
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cudaDataType_t in_type = is_f16 ? CUDA_R_16F : CUDA_R_16BF;
  const cudaDataType_t out_type = out_half ? in_type : CUDA_R_32F;
  CUBLAS_CHECK(cublasGemmEx(context.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, n, t, k, &alpha,
                            weights_data, in_type, k, x_data, in_type, k, &beta, out_data, out_type,
                            n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

}  // namespace

std::expected<void, KernelFailure> RunMoeCombineHcPrepEx(LaunchContext& launch,
                                                         ggml_tensor* combine, ggml_tensor* prep,
                                                         bool bf16_in, bool bf16_out) {
  if (auto checked = CheckMoeCombineHcPrep(combine, prep); !checked) {
    return checked;
  }
  const HcPrepLayout layout{.width = prep->src[0]->ne[0],
                            .hc = prep->src[0]->ne[1],
                            .t = prep->src[0]->ne[2],
                            .combine = true,
                            .inject = true};
  HcInjectDevice inject_q{};
  int inject_arity = 0;
  bool xn_f16 = false;
  PopulateHcInjectDevice(prep, layout, inject_q, inject_arity, xn_f16);
  const int next = 2 + inject_arity;
  return launch.Run(base::Bytes(0), [combine, prep, layout, next, inject_q, bf16_in, bf16_out,
                                     xn_f16](ggml_backend_cuda_context& context) {
    const MoeCombineResolved resolved = ResolveMoeCombine(combine);
    auto* blob = static_cast<std::uint8_t*>(prep->data);
    const auto* x = static_cast<const float4*>(prep->src[0]->data);
    const auto* norm = static_cast<const float4*>(prep->src[1]->data);
    const auto* logits_in = static_cast<const float*>(prep->src[next + 1]->data);
    auto* streams = reinterpret_cast<float4*>(blob + HcPrepLayout::streams());
    auto* normed = reinterpret_cast<uint2*>(blob + layout.normed());
    auto* logits = reinterpret_cast<float*>(blob + layout.logits());
    LaunchMoeCombineHcPrepWave(context.stream(), resolved, x, norm, inject_q, logits_in, streams,
                               normed, logits, static_cast<int>(layout.width), LlmpOpFloat(prep, 5),
                               bf16_in, bf16_out, xn_f16, layout.t, 0, layout.t, false);
  });
}

std::expected<void, KernelFailure> RunHcCorridorElided(LaunchContext& /*launch*/,
                                                       ggml_tensor* /*node*/) {
  return {};
}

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

template <typename HalfT>
__global__ void __launch_bounds__(256)
    HcFoldRoundWaveKernel(const float* __restrict__ src, HalfT* __restrict__ dst, std::int64_t n) {
  for (std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = FloatToHalf<HalfT>(src[i]);
  }
}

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

}  // namespace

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
        const auto dispatch = [&]<typename HalfT>() {
          const auto* w_up = static_cast<const HalfT*>(w_half);
          const auto* lob = static_cast<const HalfT*>(node->src[1]->data);
          const auto* xn = static_cast<const HalfT*>(node->src[2]->data);
          void* y = node->data;
          const bool use_bm64 = t < 128;
          const int bm = use_bm64 ? 64 : 128;
          const unsigned grid_n = static_cast<unsigned>((width + 31) / 32);
          const unsigned grid_m = static_cast<unsigned>((t + bm - 1) / bm);
          const std::uint32_t l2_group = std::min<std::uint32_t>(grid_m, 8U);
          const ggml_cuda_kernel_launch_params params(dim3(grid_n, grid_m), dim3(256), 0, s);
          if (use_bm64) {
            if (rounded) {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 64, true>, params, w_up, lob, xn,
                                      y, t, width, k, l2_group, false);
            } else {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 64, false>, params, w_up, lob, xn,
                                      y, t, width, k, l2_group, false);
            }
          } else {
            if (rounded) {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 128, true>, params, w_up, lob, xn,
                                      y, t, width, k, l2_group, false);
            } else {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 128, false>, params, w_up, lob,
                                      xn, y, t, width, k, l2_group, false);
            }
          }
        };
        if (is_f16) {
          dispatch.template operator()<__half>();
        } else {
          dispatch.template operator()<__nv_bfloat16>();
        }
      });
}

std::expected<void, KernelFailure> RunHcCorridorTiledEx(LaunchContext& launch,
                                                        std::span<ggml_tensor* const> nodes,
                                                        bool bf16_in, bool bf16_out) {
  std::array<const ggml_tensor*, 6> cnodes{};
  if (nodes.size() > cnodes.size()) {
    return Refused("llmp.hc.corridor.tiled received more than 6 nodes");
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) cnodes[i] = nodes[i];
  if (auto checked = CheckHcCorridorTiled(
          std::span<const ggml_tensor* const>(cnodes.data(), nodes.size()), bf16_in, bf16_out);
      !checked) {
    return checked;
  }
  if (launch.cublas() == nullptr) {
    return Refused("the launch context lends no cuBLAS handle");
  }
  const bool has_combine = LlmpOpOf(nodes[0]) != LlmpOp::kHcPrep;
  ggml_tensor* combine = has_combine ? nodes[0] : nullptr;
  ggml_tensor* prep = has_combine ? nodes[1] : nodes[0];
  const std::size_t base = has_combine ? 2 : 1;
  const bool fused_fold = (nodes.size() - base) == 3;
  ggml_tensor* mm_down = nodes[base];
  ggml_tensor* hc_lo = nodes[base + 1];
  ggml_tensor* fold = fused_fold ? nodes[base + 2] : nullptr;
  ggml_tensor* mm_up = fused_fold ? nullptr : nodes[base + 2];
  ggml_tensor* mix = fused_fold ? nullptr : nodes[base + 3];
  if (auto clear = CheckClearOf(mm_down, launch.cublas()->workspace().base,
                                launch.cublas()->workspace().size.value());
      !clear) {
    return clear;
  }
  if (mm_up != nullptr) {
    if (auto clear = CheckClearOf(mm_up, launch.cublas()->workspace().base,
                                  launch.cublas()->workspace().size.value());
        !clear) {
      return clear;
    }
  }
  const HcPrepLayout layout{.width = prep->src[0]->ne[0],
                            .hc = prep->src[0]->ne[1],
                            .t = prep->src[0]->ne[2],
                            .combine = LlmpOpInt(prep, 3) == 1,
                            .inject = LlmpOpInt(prep, 4) == 1};
  HcInjectDevice inject_q{};
  int inject_arity = 0;
  bool xn_f16 = false;
  PopulateHcInjectDevice(prep, layout, inject_q, inject_arity, xn_f16);
  const int next = 2 + inject_arity;
  const std::int64_t hw = layout.width * layout.hc;
  const auto meta_down = TryReadHcAffineWeightMeta(mm_down);
  const bool quant_down = !meta_down && LlmpOpOf(mm_down) == LlmpOp::kGemmBf16Quant;
  const auto meta_up = fused_fold ? std::nullopt : TryReadHcAffineWeightMeta(mm_up);
  const bool quant_up = fused_fold ? IsGgmlHalfDequantType(fold->src[0]->type)
                                   : (!meta_up && LlmpOpOf(mm_up) == LlmpOp::kGemmBf16Quant);
  if (quant_down && (xn_f16 ? (ggml_get_to_fp16_cuda(mm_down->src[0]->type) == nullptr)
                            : (ggml_get_to_bf16_cuda(mm_down->src[0]->type) == nullptr))) {
    return Refused("llmp.hc.corridor.tiled: no GPU half dequantizer for hc_down weight");
  }
  if (quant_up) {
    const ggml_type up_type = fused_fold ? fold->src[0]->type : mm_up->src[0]->type;
    if (xn_f16 ? (ggml_get_to_fp16_cuda(up_type) == nullptr)
               : (ggml_get_to_bf16_cuda(up_type) == nullptr)) {
      return Refused("llmp.hc.corridor.tiled: no GPU half dequantizer for hc_up weight");
    }
  }
  const std::int64_t rank =
      meta_down ? static_cast<std::int64_t>(meta_down->n) : mm_down->src[0]->ne[1];
  const auto align256 = [](std::uint64_t b) { return (b + 255U) & ~std::uint64_t{255}; };
  const std::uint64_t w_down_half_bytes =
      static_cast<std::uint64_t>(hw) * static_cast<std::uint64_t>(rank) * 2U;
  const std::uint64_t w_up_half_bytes =
      static_cast<std::uint64_t>(rank) * static_cast<std::uint64_t>(hw) * 2U;
  const std::uint64_t dequant_down_bytes =
      (meta_down || quant_down) ? align256(w_down_half_bytes) : 0U;
  const std::uint64_t dequant_up_bytes = (meta_up || quant_up) ? align256(w_up_half_bytes) : 0U;
  const std::uint64_t dequant_scratch_bytes = dequant_down_bytes + dequant_up_bytes;
  const bool mix_rounded = !fused_fold && LlmpOpInt(mix, 4) == 1;
  const bool mix_write_f32 = !fused_fold && LlmpOpInt(mix, 5) == 0;
  const bool inline_fold = !fused_fold && (layout.width % 32) == 0 && (rank % 32) == 0;
  const bool inline_fold_both = inline_fold && mix_rounded && mix_write_f32;
  const bool use_fused_fold = fused_fold || inline_fold;
  const std::uint64_t l2_bytes = QueryL2CacheBytes(launch.device());
  const std::int64_t bt = HcCorridorTileRows(l2_bytes, hw, w_down_half_bytes, w_up_half_bytes,
                                             layout.t, use_fused_fold);
  const bool l2_resident =
      (bt < layout.t) || (l2_bytes > 0 && w_down_half_bytes + w_up_half_bytes +
                                                  (static_cast<std::uint64_t>(hw) *
                                                   static_cast<std::uint64_t>(layout.t) *
                                                   (use_fused_fold ? 2U : 4U)) <=
                                              (l2_bytes * 2U) / 3U);
  const auto lt = launch.cublas()->workspace();
  return launch.Run(
      base::Bytes(dequant_scratch_bytes),
      [combine, prep, mm_down, hc_lo, fold, mm_up, mix, layout, next, inject_q, bf16_in, bf16_out,
       xn_f16, bt, l2_resident, lt, fused_fold, use_fused_fold, inline_fold_both, mix_rounded,
       mix_write_f32, meta_down, quant_down, meta_up, quant_up, rank, dequant_down_bytes,
       dequant_scratch_bytes](ggml_backend_cuda_context& context) {
        cudaStream_t s = context.stream();
        ggml_cuda_pool_alloc<std::uint8_t> dequant_pool;
        std::uint8_t* dequant_base = nullptr;
        if (dequant_scratch_bytes > 0U) {
          dequant_pool.alloc(context.pool(), static_cast<std::size_t>(dequant_scratch_bytes));
          dequant_base = dequant_pool.get();
        }
        const void* w_down_data = nullptr;
        if (meta_down) {
          DequantAffineWeightToHalf(mm_down, *meta_down, dequant_base, xn_f16, s);
          w_down_data = dequant_base;
        } else if (quant_down) {
          DequantGgmlWeightToHalf(mm_down->src[0], dequant_base, xn_f16, s);
          w_down_data = dequant_base;
        } else {
          w_down_data = mm_down->src[0]->data;
        }
        const void* w_up_data = nullptr;
        if (meta_up) {
          void* up_buf = dequant_base + dequant_down_bytes;
          DequantAffineWeightToHalf(mm_up, *meta_up, up_buf, xn_f16, s);
          w_up_data = up_buf;
        } else if (quant_up) {
          void* up_buf = dequant_base + dequant_down_bytes;
          DequantGgmlWeightToHalf(fused_fold ? fold->src[0] : mm_up->src[0], up_buf, xn_f16, s);
          w_up_data = up_buf;
        } else {
          w_up_data = fused_fold ? fold->src[0]->data : mm_up->src[0]->data;
        }

        auto* blob = static_cast<std::uint8_t*>(prep->data);
        const auto* x = static_cast<const float4*>(prep->src[0]->data);
        const auto* norm = static_cast<const float4*>(prep->src[1]->data);
        const auto* out = (combine == nullptr && layout.combine)
                              ? static_cast<const float4*>(prep->src[next]->data)
                              : nullptr;
        const auto* logits_in =
            layout.combine ? static_cast<const float*>(prep->src[next + 1]->data) : nullptr;
        auto* streams = reinterpret_cast<float4*>(blob + HcPrepLayout::streams());
        auto* normed_u2 = reinterpret_cast<uint2*>(blob + layout.normed());
        auto* normed_u4 = reinterpret_cast<uint4*>(blob + layout.normed());
        void* const xn_tile_raw = blob + layout.normed();
        auto* logits = reinterpret_cast<float*>(blob + layout.logits());
        const int width = static_cast<int>(layout.width);
        const int hw_i = static_cast<int>(layout.width * layout.hc);
        const int rank_i = static_cast<int>(rank);
        const float eps = LlmpOpFloat(prep, 5);
        const float lo_scale = LlmpOpEps(hc_lo);
        void* const lo_tile_raw = mm_down->data;
        void* const lob_tile_raw = hc_lo->data;
        const MoeCombineResolved resolved =
            combine != nullptr ? ResolveMoeCombine(combine) : MoeCombineResolved{};

        const bool fold_rounded =
            fused_fold ? (LlmpOpInt(fold, 3) == 1) : (mix_rounded && !mix_write_f32);
        std::uint8_t* fold_out_base = nullptr;
        std::uint8_t* fold_rounded_base = nullptr;
        if (fused_fold) {
          fold_out_base = static_cast<std::uint8_t*>(fold->data);
        } else if (use_fused_fold) {
          const HcMixLayout mix_layout{
              .width = layout.width, .t = layout.t, .mxfp8 = false, .bf16 = mix_rounded};
          auto* mix_blob = static_cast<std::uint8_t*>(mix->data);
          fold_out_base =
              fold_rounded ? (mix_blob + mix_layout.rounded()) : (mix_blob + HcMixLayout::mixed());
          if (inline_fold_both) {
            fold_rounded_base = mix_blob + mix_layout.rounded();
          }
        }

        const auto run_fold_wave = [&]<typename HalfT>(std::int64_t t0, std::int64_t wave_t) {
          const auto* w_up = static_cast<const HalfT*>(w_up_data);
          const auto* lob = static_cast<const HalfT*>(lob_tile_raw);
          const auto* xn = static_cast<const HalfT*>(xn_tile_raw);
          const std::size_t y_elem = fold_rounded ? sizeof(HalfT) : sizeof(float);
          void* const y_slice = fold_out_base + (static_cast<std::size_t>(t0) *
                                                 static_cast<std::size_t>(width) * y_elem);
          const int wt = static_cast<int>(wave_t);
          if (wt <= static_cast<int>(kGemvBf16Columns)) {
            const auto grid = static_cast<unsigned>(width);
            const ggml_cuda_kernel_launch_params params(dim3(grid), dim3(kGemvHcFoldThreads), 0, s);
            const auto go = [&](auto kernel) {
              ggml_cuda_kernel_launch(kernel, params, reinterpret_cast<const uint4*>(w_up),
                                      reinterpret_cast<const uint4*>(lob), xn, y_slice, width,
                                      rank_i, wt);
            };
            if (fold_rounded) {
              if (wt <= 1) {
                go(GemvBf16HcFoldKernel<HalfT, 1, true>);
              } else if (wt == 2) {
                go(GemvBf16HcFoldKernel<HalfT, 2, true>);
              } else if (wt <= 4) {
                go(GemvBf16HcFoldKernel<HalfT, 4, true>);
              } else {
                go(GemvBf16HcFoldKernel<HalfT, 8, true>);
              }
            } else {
              if (wt <= 1) {
                go(GemvBf16HcFoldKernel<HalfT, 1, false>);
              } else if (wt == 2) {
                go(GemvBf16HcFoldKernel<HalfT, 2, false>);
              } else if (wt <= 4) {
                go(GemvBf16HcFoldKernel<HalfT, 4, false>);
              } else {
                go(GemvBf16HcFoldKernel<HalfT, 8, false>);
              }
            }
            return;
          }
          const bool use_bm64 = wt < 128;
          const int bm = use_bm64 ? 64 : 128;
          const unsigned grid_n = static_cast<unsigned>((width + 31) / 32);
          const unsigned grid_m = static_cast<unsigned>((wt + bm - 1) / bm);
          const std::uint32_t l2_group = std::min<std::uint32_t>(grid_m, 8U);
          const ggml_cuda_kernel_launch_params params(dim3(grid_n, grid_m), dim3(256), 0, s);
          if (use_bm64) {
            if (fold_rounded) {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 64, true>, params, w_up, lob, xn,
                                      y_slice, wt, width, rank_i, l2_group, l2_resident);
            } else {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 64, false>, params, w_up, lob, xn,
                                      y_slice, wt, width, rank_i, l2_group, l2_resident);
            }
          } else {
            if (fold_rounded) {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 128, true>, params, w_up, lob, xn,
                                      y_slice, wt, width, rank_i, l2_group, l2_resident);
            } else {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 128, false>, params, w_up, lob,
                                      xn, y_slice, wt, width, rank_i, l2_group, l2_resident);
            }
          }
        };

        for (std::int64_t t0 = 0; t0 < layout.t; t0 += bt) {
          const std::int64_t wave_t = std::min<std::int64_t>(bt, layout.t - t0);
          // 1. HcPrepFast8 / MoeCombineHcPrepFast8 into L2-resident xn_tile (offset 0)
          if (combine != nullptr) {
            LaunchMoeCombineHcPrepWave(s, resolved, x, norm, inject_q, logits_in, streams,
                                       normed_u2, logits, width, eps, bf16_in, bf16_out, xn_f16,
                                       layout.t, t0, wave_t, l2_resident);
          } else {
            LaunchHcPrepFast8Wave(s, x, norm, inject_q, out, logits_in, streams, normed_u4, logits,
                                  width, eps, layout.combine, bf16_in, bf16_out, xn_f16, layout.t,
                                  t0, wave_t, l2_resident);
          }
          // 2. hc_down: w_down [hw, rank] @ xn_tile [hw, wave_t] -> lo_tile [rank, wave_t]
          LaunchBf16GemmWave(context, lt.base, lt.size.value(), w_down_data, xn_tile_raw,
                             lo_tile_raw, rank_i, static_cast<int>(wave_t), hw_i, xn_f16, false);
          // 3. hc_lo: silu(lo_tile / hc) -> lob_tile [rank, wave_t]
          const std::int64_t lo_elems = static_cast<std::int64_t>(rank_i) * wave_t;
          if (xn_f16) {
            HcLoKernel<__half><<<Blocks(lo_elems, kThreads), kThreads, 0, s>>>(
                static_cast<const float*>(lo_tile_raw), static_cast<__half*>(lob_tile_raw),
                lo_elems, lo_scale);
          } else {
            HcLoKernel<nv_bfloat16><<<Blocks(lo_elems, kThreads), kThreads, 0, s>>>(
                static_cast<const float*>(lo_tile_raw), static_cast<nv_bfloat16*>(lob_tile_raw),
                lo_elems, lo_scale);
          }
          // 4. MatMulHcFold OR hc_up + HcMixBf16
          if (use_fused_fold) {
            if (xn_f16) {
              run_fold_wave.template operator()<__half>(t0, wave_t);
            } else {
              run_fold_wave.template operator()<__nv_bfloat16>(t0, wave_t);
            }
            if (inline_fold_both) {
              const std::int64_t n_out = static_cast<std::int64_t>(width) * wave_t;
              const auto* f32_slice = reinterpret_cast<const float*>(
                  fold_out_base +
                  (static_cast<std::size_t>(t0) * static_cast<std::size_t>(width) * sizeof(float)));
              void* const r_slice = fold_rounded_base + (static_cast<std::size_t>(t0) *
                                                         static_cast<std::size_t>(width) * 2U);
              const unsigned r_blocks =
                  static_cast<unsigned>(std::min<std::int64_t>((n_out + 255) / 256, 65535));
              if (xn_f16) {
                HcFoldRoundWaveKernel<__half>
                    <<<r_blocks, 256, 0, s>>>(f32_slice, static_cast<__half*>(r_slice), n_out);
              } else {
                HcFoldRoundWaveKernel<__nv_bfloat16><<<r_blocks, 256, 0, s>>>(
                    f32_slice, static_cast<__nv_bfloat16*>(r_slice), n_out);
              }
            }
          } else {
            LaunchBf16GemmWave(context, lt.base, lt.size.value(), w_up_data, lob_tile_raw,
                               mm_up->data, hw_i, static_cast<int>(wave_t), rank_i, xn_f16, true);
            const HcMixLayout mix_layout{
                .width = layout.width, .t = layout.t, .mxfp8 = false, .bf16 = mix_rounded};
            auto* mix_blob = static_cast<std::uint8_t*>(mix->data);
            const auto width8 = static_cast<int>(layout.width / 8);
            auto* dst_slice = reinterpret_cast<float4*>(mix_blob + HcMixLayout::mixed()) +
                              (t0 * static_cast<std::int64_t>(width / 4));
            uint4* rounded_slice =
                mix_rounded
                    ? (reinterpret_cast<uint4*>(mix_blob + mix_layout.rounded()) + (t0 * width8))
                    : nullptr;
            const dim3 grid(Blocks(width8, kThreads),
                            static_cast<unsigned>(std::min<std::int64_t>(wave_t, 65535)));
            const ggml_cuda_kernel_launch_params params(grid, dim3(kThreads), 0, s);
            const auto launch_mix = [&](auto kernel) {
              ggml_cuda_kernel_launch(kernel, params, static_cast<const uint4*>(xn_tile_raw),
                                      static_cast<const uint4*>(mm_up->data), dst_slice, nullptr,
                                      nullptr, rounded_slice, width8, 4, wave_t, 0.25f, xn_f16);
            };
            if (mix_rounded) {
              mix_write_f32 ? launch_mix(HcMixBf16Kernel<false, true, true, 4>)
                            : launch_mix(HcMixBf16Kernel<false, true, false, 4>);
            } else {
              launch_mix(HcMixBf16Kernel<false, false, true, 4>);
            }
          }
        }
      });
}

std::expected<void, KernelFailure> RunHcLo(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckHcLo(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const std::int64_t n = ggml_nelements(node);
    if (node->type == GGML_TYPE_F16) {
      HcLoKernel<__half><<<Blocks(n, kThreads), kThreads, 0, context.stream()>>>(
          static_cast<const float*>(node->src[0]->data), static_cast<__half*>(node->data), n,
          LlmpOpEps(node));
    } else {
      HcLoKernel<nv_bfloat16><<<Blocks(n, kThreads), kThreads, 0, context.stream()>>>(
          static_cast<const float*>(node->src[0]->data), static_cast<nv_bfloat16*>(node->data), n,
          LlmpOpEps(node));
    }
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
        cudaStream_t s = context.stream();
        const auto dispatch = [&]<typename HalfT>() {
          if (t <= static_cast<int>(kGemvBf16Columns)) {
            const auto* w = static_cast<const uint4*>(node->src[0]->data);
            const auto* x = static_cast<const uint4*>(node->src[1]->data);
            const auto* xn = static_cast<const HalfT*>(node->src[2]->data);
            void* y = node->data;
            const auto grid = static_cast<unsigned>(width);
            const ggml_cuda_kernel_launch_params params(dim3(grid), dim3(kGemvHcFoldThreads), 0, s);
            const auto go = [&](auto kernel) {
              ggml_cuda_kernel_launch(kernel, params, w, x, xn, y, width, k, t);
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
            return;
          }
          const auto* w_up = static_cast<const HalfT*>(node->src[0]->data);
          const auto* lob = static_cast<const HalfT*>(node->src[1]->data);
          const auto* xn = static_cast<const HalfT*>(node->src[2]->data);
          void* y = node->data;
          const bool use_bm64 = t < 128;
          const int bm = use_bm64 ? 64 : 128;
          const unsigned grid_n = static_cast<unsigned>((width + 31) / 32);
          const unsigned grid_m = static_cast<unsigned>((t + bm - 1) / bm);
          const std::uint32_t l2_group = std::min<std::uint32_t>(grid_m, 8U);
          const ggml_cuda_kernel_launch_params params(dim3(grid_n, grid_m), dim3(256), 0, s);
          if (use_bm64) {
            if (rounded) {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 64, true>, params, w_up, lob, xn,
                                      y, t, width, k, l2_group, false);
            } else {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 64, false>, params, w_up, lob, xn,
                                      y, t, width, k, l2_group, false);
            }
          } else {
            if (rounded) {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 128, true>, params, w_up, lob, xn,
                                      y, t, width, k, l2_group, false);
            } else {
              ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 128, false>, params, w_up, lob,
                                      xn, y, t, width, k, l2_group, false);
            }
          }
        };
        if (is_f16) {
          dispatch.template operator()<__half>();
        } else {
          dispatch.template operator()<__nv_bfloat16>();
        }
      });
}

std::expected<void, KernelFailure> RunHcMixBf16(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckHcMixBf16(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int hc = LlmpOpInt(node, 0);
    const bool quantize = LlmpOpInt(node, 3) == 1;
    const HcMixLayout layout{.width = LlmpOpInt(node, 1),
                             .t = LlmpOpInt(node, 2),
                             .mxfp8 = quantize,
                             .bf16 = LlmpOpInt(node, 4) == 1};
    auto* blob = static_cast<std::uint8_t*>(node->data);
    std::uint8_t* codes = nullptr;
    std::uint8_t* scales = nullptr;
    cudaStream_t s = context.stream();
    if (quantize) {
      const mxfp8::RowsLayout rows{.k = static_cast<std::uint64_t>(layout.width),
                                   .rows = static_cast<std::uint64_t>(layout.t)};
      codes = blob + layout.quantized() + rows.codes();
      scales = blob + layout.quantized() + rows.scales();
      // The padding rows' scales are zero, never stale bytes.
      (void)cudaMemsetAsync(scales, 0, rows.bytes() - rows.scales(), s);
    }
    auto* rounded = layout.bf16 ? reinterpret_cast<uint4*>(blob + layout.rounded()) : nullptr;
    const auto* normed = static_cast<const uint4*>(node->src[0]->data);
    const auto* gate = static_cast<const uint4*>(node->src[1]->data);
    auto* dst = reinterpret_cast<float4*>(blob + HcMixLayout::mixed());
    const auto width8 = static_cast<int>(layout.width / 8);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const dim3 grid(Blocks(width8, kThreads),
                    static_cast<unsigned>(std::min<std::int64_t>(layout.t, 65535)));
    const bool write_f32 = LlmpOpInt(node, 5) == 0;
    const bool is_f16 = node->src[0]->type == GGML_TYPE_F16;
    const ggml_cuda_kernel_launch_params params(grid, dim3(kThreads), 0, s);
    const auto launch_mix = [&](auto kernel) {
      ggml_cuda_kernel_launch(kernel, params, normed, gate, dst, codes, scales, rounded, width8, hc,
                              layout.t, inv_hc, is_f16);
    };
    if (hc == 4) {
      if (quantize && layout.bf16) {
        write_f32 ? launch_mix(HcMixBf16Kernel<true, true, true, 4>)
                  : launch_mix(HcMixBf16Kernel<true, true, false, 4>);
      } else if (quantize) {
        write_f32 ? launch_mix(HcMixBf16Kernel<true, false, true, 4>)
                  : launch_mix(HcMixBf16Kernel<true, false, false, 4>);
      } else if (layout.bf16) {
        write_f32 ? launch_mix(HcMixBf16Kernel<false, true, true, 4>)
                  : launch_mix(HcMixBf16Kernel<false, true, false, 4>);
      } else {
        launch_mix(HcMixBf16Kernel<false, false, true, 4>);
      }
    } else if (quantize && layout.bf16) {
      write_f32 ? launch_mix(HcMixBf16Kernel<true, true, true, 0>)
                : launch_mix(HcMixBf16Kernel<true, true, false, 0>);
    } else if (quantize) {
      write_f32 ? launch_mix(HcMixBf16Kernel<true, false, true, 0>)
                : launch_mix(HcMixBf16Kernel<true, false, false, 0>);
    } else if (layout.bf16) {
      write_f32 ? launch_mix(HcMixBf16Kernel<false, true, true, 0>)
                : launch_mix(HcMixBf16Kernel<false, true, false, 0>);
    } else {
      launch_mix(HcMixBf16Kernel<false, false, true, 0>);
    }
  });
}

std::expected<void, KernelFailure> RunMoeRouter(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMoeRouter(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int experts = LlmpOpInt(node, 0);
    const int used = LlmpOpInt(node, 1);
    const int tokens = LlmpOpInt(node, 2);
    const MoeRouterLayout layout{.used = used, .t = tokens};
    auto* blob = static_cast<std::uint8_t*>(node->data);
    const auto launch_with = [&](const auto* gate_row) {
      MoeRouterKernel<<<static_cast<unsigned>((tokens + kRouterWarps - 1) / kRouterWarps),
                        kRouterWarps * 32, 0, context.stream()>>>(
          static_cast<const float*>(node->src[0]->data),
          static_cast<const float4*>(node->src[1]->data), gate_row,
          reinterpret_cast<std::int32_t*>(blob + MoeRouterLayout::ids()),
          reinterpret_cast<float*>(blob + layout.weights()),
          reinterpret_cast<float*>(blob + layout.gate()), tokens, experts / 32, used,
          LlmpOpInt(node, 3) / 4);
    };
    if (node->src[2]->type == GGML_TYPE_BF16) {
      launch_with(static_cast<const uint2*>(node->src[2]->data));
    } else {
      launch_with(static_cast<const float4*>(node->src[2]->data));
    }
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
