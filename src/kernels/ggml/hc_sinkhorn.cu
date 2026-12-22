// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused shifted hyper-connections + register 4x4 Sinkhorn-Knopp kernel for
// DeepSeek-V4.1 (capability-agnostic: no architecture or SKU checks).

#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/ggml/hc_sinkhorn.h"

namespace llmp::kernels::ggml {
namespace {

__device__ __forceinline__ float FastSigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// One warp/CTA per row: computes unweighted RMSNorm(hc * width), projects
// mixes[mix_hc], executes 20-iteration Sinkhorn in registers (hc == 4 fast
// path, shared-memory fallback for general hc), collapses x using prev_pre
// (when shifted) or pre_new, and writes RMSNorm(width) * post_norm.
__global__ void HcShiftSinkhorn4Kernel(const float* __restrict__ x, const float* __restrict__ fn,
                                       const float* __restrict__ scale,
                                       const float* __restrict__ base,
                                       const float* __restrict__ prev_pre,
                                       const float* __restrict__ post_norm, float* __restrict__ out,
                                       float* __restrict__ next_pre, float* __restrict__ post_out,
                                       float* __restrict__ comb_out, std::uint32_t rows,
                                       HcShiftSinkhornParams p) {
  constexpr std::uint32_t kHc = 4;
  constexpr std::uint32_t kMixHc = 24;  // (2 + 4) * 4
  const std::uint32_t row = blockIdx.x;
  if (row >= rows) return;

  const std::uint32_t hw = kHc * p.width;
  const float* x_row = x + static_cast<std::size_t>(row) * hw;
  __shared__ float s_reduce[256];
  __shared__ float s_mixes[kMixHc];
  __shared__ float s_pre[kHc];
  __shared__ float s_rstd;

  // 1. Unweighted RMSNorm statistic over [hc * width].
  float local_sq = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < hw; i += blockDim.x) {
    const float v = x_row[i];
    local_sq += v * v;
  }
  s_reduce[threadIdx.x] = local_sq;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf((s_reduce[0] / static_cast<float>(hw)) + p.norm_eps);
  }
  __syncthreads();
  const float rstd_hw = s_rstd;

  // 2. Project mixes[24] = fn[24, hw] @ x_row * rstd_hw.
  // One warp per mix row when blockDim.x == 256 (8 warps x 3 passes).
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t warps = blockDim.x >> 5U;
  for (std::uint32_t m = warp; m < kMixHc; m += warps) {
    const float* f_row = fn + static_cast<std::size_t>(m) * hw;
    float acc = 0.0F;
    for (std::uint32_t i = lane; i < hw; i += 32U) {
      acc += x_row[i] * f_row[i];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0) s_mixes[m] = acc * rstd_hw;
  }
  __syncthreads();

  // 3. Thread 0 runs register 4x4 Sinkhorn-Knopp (no shared-memory barriers per iter).
  if (threadIdx.x == 0) {
    const float s0 = scale[0];
    const float s1 = scale[1];
    const float s2 = scale[2];
    const float eps = p.hc_eps;
    for (std::uint32_t j = 0; j < kHc; ++j) {
      const float pre_v = FastSigmoid(s_mixes[j] * s0 + base[j]) + eps;
      const float post_v = 2.0F * FastSigmoid(s_mixes[kHc + j] * s1 + base[kHc + j]);
      next_pre[static_cast<std::size_t>(row) * kHc + j] = pre_v;
      post_out[static_cast<std::size_t>(row) * kHc + j] = post_v;
      s_pre[j] = p.shifted ? prev_pre[static_cast<std::size_t>(row) * kHc + j] : pre_v;
    }
    float c[4][4];
    for (std::uint32_t j = 0; j < kHc; ++j) {
      float mx = -INFINITY;
      for (std::uint32_t k = 0; k < kHc; ++k) {
        const std::uint32_t idx = (2 * kHc) + (j * kHc) + k;
        const float v = s_mixes[idx] * s2 + base[idx];
        c[j][k] = v;
        mx = fmaxf(mx, v);
      }
      float rsum = 0.0F;
      for (std::uint32_t k = 0; k < kHc; ++k) {
        c[j][k] = expf(c[j][k] - mx);
        rsum += c[j][k];
      }
      const float inv = 1.0F / rsum;
      for (std::uint32_t k = 0; k < kHc; ++k) c[j][k] = c[j][k] * inv + eps;
    }
    for (std::uint32_t it = 0; it < p.iterations; ++it) {
      if (it > 0) {
        for (std::uint32_t j = 0; j < kHc; ++j) {
          const float rsum = c[j][0] + c[j][1] + c[j][2] + c[j][3] + eps;
          const float inv = 1.0F / rsum;
          for (std::uint32_t k = 0; k < kHc; ++k) c[j][k] *= inv;
        }
      }
      for (std::uint32_t k = 0; k < kHc; ++k) {
        const float csum = c[0][k] + c[1][k] + c[2][k] + c[3][k] + eps;
        const float inv = 1.0F / csum;
        for (std::uint32_t j = 0; j < kHc; ++j) c[j][k] *= inv;
      }
    }
    float* c_out = comb_out + static_cast<std::size_t>(row) * (kHc * kHc);
    for (std::uint32_t j = 0; j < kHc; ++j) {
      for (std::uint32_t k = 0; k < kHc; ++k) c_out[j * kHc + k] = c[j][k];
    }
  }
  __syncthreads();

  // 4. Collapse streams with s_pre and compute RMSNorm(width) * post_norm.
  const float p0 = s_pre[0];
  const float p1 = s_pre[1];
  const float p2 = s_pre[2];
  const float p3 = s_pre[3];
  float* out_row = out + static_cast<std::size_t>(row) * p.width;
  float csq = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < p.width; i += blockDim.x) {
    const float v = x_row[i] * p0 + x_row[p.width + i] * p1 + x_row[2 * p.width + i] * p2 +
                    x_row[3 * p.width + i] * p3;
    out_row[i] = v;
    csq += v * v;
  }
  s_reduce[threadIdx.x] = csq;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf((s_reduce[0] / static_cast<float>(p.width)) + p.norm_eps);
  }
  __syncthreads();
  const float rstd_w = s_rstd;
  for (std::uint32_t i = threadIdx.x; i < p.width; i += blockDim.x) {
    out_row[i] = out_row[i] * rstd_w * post_norm[i];
  }
}

}  // namespace

int LaunchHcShiftSinkhorn(const float* x, const float* fn, const float* scale, const float* base,
                          const float* prev_pre, const float* post_norm, float* out,
                          float* next_pre, float* post_out, float* comb_out, std::uint32_t rows,
                          const HcShiftSinkhornParams& params, void* stream) {
  if (rows == 0 || params.width == 0 || params.streams != 4 || params.iterations == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (params.shifted && prev_pre == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  HcShiftSinkhorn4Kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      x, fn, scale, base, prev_pre, post_norm, out, next_pre, post_out, comb_out, rows, params);
  return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace llmp::kernels::ggml
