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

#include "kernels/ggml/llmp_fused_common.cuh"

namespace llmp::kernels::ggml {
namespace {

__device__ __forceinline__ float4 Bf16x4(uint2 raw);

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

// The fast path's hyper-connections (llmp_ops.h llmp.hc.prep, .lo and
// .mix_bf16): not GGML's order of operations, so not bit for bit.

// Four BF16 values (8 bytes) as floats, and back.
__device__ __forceinline__ float4 Bf16x4(uint2 raw) {
  return make_float4(__uint_as_float(raw.x << 16U), __uint_as_float(raw.x & 0xffff0000U),
                     __uint_as_float(raw.y << 16U), __uint_as_float(raw.y & 0xffff0000U));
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

}  // namespace

void LaunchBf16GemmHcFoldDispatch(const void* w_up_data, const void* lob_data, const void* xn_data,
                                  void* y_data, int t, int width, int k, bool is_f16, bool rounded,
                                  bool l2_resident, bool allow_gemv, cudaStream_t s) {
  if (allow_gemv &&
      TryLaunchGemvBf16HcFold(w_up_data, lob_data, xn_data, y_data, t, width, k, is_f16, rounded,
                              s)) {
    return;
  }
  const auto dispatch = [&]<typename HalfT>() {
    const auto* w_up = static_cast<const HalfT*>(w_up_data);
    const auto* lob = static_cast<const HalfT*>(lob_data);
    const auto* xn = static_cast<const HalfT*>(xn_data);
    const bool use_bm64 = t < 128;
    const int bm = use_bm64 ? 64 : 128;
    const unsigned grid_n = static_cast<unsigned>((width + 31) / 32);
    const unsigned grid_m = static_cast<unsigned>((t + bm - 1) / bm);
    const std::uint32_t l2_group = std::min<std::uint32_t>(grid_m, 8U);
    const ggml_cuda_kernel_launch_params params(dim3(grid_n, grid_m), dim3(256), 0, s);
    if (use_bm64) {
      if (rounded) {
        ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 64, true>, params, w_up, lob, xn,
                                y_data, t, width, k, l2_group, l2_resident);
      } else {
        ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 64, false>, params, w_up, lob, xn,
                                y_data, t, width, k, l2_group, l2_resident);
      }
    } else {
      if (rounded) {
        ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 128, true>, params, w_up, lob, xn,
                                y_data, t, width, k, l2_group, l2_resident);
      } else {
        ggml_cuda_kernel_launch(Bf16GemmHcFoldKernel<HalfT, 128, false>, params, w_up, lob, xn,
                                y_data, t, width, k, l2_group, l2_resident);
      }
    }
  };
  if (is_f16) {
    dispatch.template operator()<__half>();
  } else {
    dispatch.template operator()<__nv_bfloat16>();
  }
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

}  // namespace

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

}  // namespace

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
          const std::size_t y_elem = fold_rounded ? sizeof(HalfT) : sizeof(float);
          void* const y_slice = fold_out_base + (static_cast<std::size_t>(t0) *
                                                 static_cast<std::size_t>(width) * y_elem);
          LaunchBf16GemmHcFoldDispatch(w_up_data, lob_tile_raw, xn_tile_raw, y_slice,
                                       static_cast<int>(wave_t), width, rank_i, xn_f16,
                                       fold_rounded, l2_resident, true, s);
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
              LaunchHcFoldRoundWave(f32_slice, r_slice, n_out, xn_f16, r_blocks, s);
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

}  // namespace llmp::kernels::ggml
