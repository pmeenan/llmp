// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "kernels/ggml/wide_residual.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kWideThreads = 256;
constexpr int kMaxInlineStreams = 16;

__device__ __forceinline__ float SigmoidF(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float RoundBf16F(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float WarpSumF(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
  }
  return v;
}

__device__ __forceinline__ float BlockSumF(float v, float* smem) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  v = WarpSumF(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float total = (lane < nwarps) ? smem[lane] : 0.0F;
  if (warp == 0) {
    total = WarpSumF(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  return smem[0];
}

__global__ void WideReadNormKernel(const float* __restrict__ residual,
                                   const float* __restrict__ read_logit,
                                   const float* __restrict__ norm_w, float* __restrict__ out,
                                   const float* __restrict__ shortcut_read_logit,
                                   const float* __restrict__ shortcut_norm_w,
                                   float* __restrict__ shortcut_out, std::uint32_t width,
                                   std::uint32_t streams, float eps) {
  __shared__ float smem_main[kWideThreads / 32];
  __shared__ float smem_sc[kWideThreads / 32];
  __shared__ float alpha_main[kMaxInlineStreams];
  __shared__ float alpha_sc[kMaxInlineStreams];

  const bool has_shortcut =
      (shortcut_read_logit != nullptr && shortcut_norm_w != nullptr && shortcut_out != nullptr);
  const std::uint32_t row = blockIdx.x;
  const std::uint64_t row_base = static_cast<std::uint64_t>(row) * streams * width;
  const std::uint64_t out_base = static_cast<std::uint64_t>(row) * width;

  if (streams <= kMaxInlineStreams) {
    for (std::uint32_t s = threadIdx.x; s < streams; s += blockDim.x) {
      alpha_main[s] = RoundBf16F(SigmoidF(read_logit[s]));
      if (has_shortcut) alpha_sc[s] = RoundBf16F(SigmoidF(shortcut_read_logit[s]));
    }
    __syncthreads();
  }

  float ss_main = 0.0F;
  float ss_sc = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    float acc_m = 0.0F;
    float acc_s = 0.0F;
    for (std::uint32_t s = 0; s < streams; ++s) {
      const float r = residual[row_base + (static_cast<std::uint64_t>(s) * width) + i];
      const float am =
          (streams <= kMaxInlineStreams) ? alpha_main[s] : RoundBf16F(SigmoidF(read_logit[s]));
      acc_m += am * r;
      if (has_shortcut) {
        const float as = (streams <= kMaxInlineStreams)
                             ? alpha_sc[s]
                             : RoundBf16F(SigmoidF(shortcut_read_logit[s]));
        acc_s += as * r;
      }
    }
    const float m = RoundBf16F(acc_m);
    out[out_base + i] = m;
    ss_main += m * m;
    if (has_shortcut) {
      const float ms = RoundBf16F(acc_s);
      shortcut_out[out_base + i] = ms;
      ss_sc += ms * ms;
    }
  }

  const float inv_main = rsqrtf((BlockSumF(ss_main, smem_main) / static_cast<float>(width)) + eps);
  float inv_sc = 0.0F;
  if (has_shortcut) {
    inv_sc = rsqrtf((BlockSumF(ss_sc, smem_sc) / static_cast<float>(width)) + eps);
  }

  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    out[out_base + i] = out[out_base + i] * inv_main * norm_w[i];
    if (has_shortcut) {
      shortcut_out[out_base + i] = shortcut_out[out_base + i] * inv_sc * shortcut_norm_w[i];
    }
  }
}

__global__ void WideWriteKernel(const float* residual, const float* __restrict__ block_out,
                                const float* __restrict__ write_logit,
                                const float* __restrict__ retention_logit, float* out,
                                std::uint32_t width, std::uint32_t streams, std::uint32_t rows,
                                float max_forget) {
  const std::uint64_t total = static_cast<std::uint64_t>(rows) * streams * width;
  const std::uint64_t idx = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (idx >= total) return;
  const std::uint32_t col = static_cast<std::uint32_t>(idx % width);
  const std::uint64_t sr = idx / width;
  const std::uint32_t s = static_cast<std::uint32_t>(sr % streams);
  const std::uint32_t r = static_cast<std::uint32_t>(sr / streams);
  const float w = 2.0F * SigmoidF(write_logit[s]);
  const float rho = 1.0F - (max_forget * SigmoidF(-retention_logit[s]));
  const float val =
      (rho * residual[idx]) + (w * block_out[(static_cast<std::uint64_t>(r) * width) + col]);
  out[idx] = RoundBf16F(val);
}

__global__ void ClampedRelu2Kernel(const float* __restrict__ in, float* __restrict__ out,
                                   std::uint64_t count, float clamp_scale) {
  const std::uint64_t idx = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (idx >= count) return;
  float x = in[idx];
  if (clamp_scale > 0.0F) {
    x = RoundBf16F(clamp_scale * tanhf(x / clamp_scale));
  }
  const float r = x > 0.0F ? x : 0.0F;
  out[idx] = r * r;
}

}  // namespace

cudaError_t LaunchWideReadNorm(const float* residual, const float* read_logit, const float* norm_w,
                               float* out, const float* shortcut_read_logit,
                               const float* shortcut_norm_w, float* shortcut_out,
                               std::uint32_t width, std::uint32_t streams, std::uint32_t rows,
                               float eps, cudaStream_t stream) {
  if (rows == 0 || width == 0 || streams == 0) return cudaSuccess;
  if (residual == nullptr || read_logit == nullptr || norm_w == nullptr || out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const bool any_sc =
      (shortcut_read_logit != nullptr || shortcut_norm_w != nullptr || shortcut_out != nullptr);
  const bool all_sc =
      (shortcut_read_logit != nullptr && shortcut_norm_w != nullptr && shortcut_out != nullptr);
  if (any_sc && !all_sc) return cudaErrorInvalidValue;
  WideReadNormKernel<<<rows, kWideThreads, 0, stream>>>(residual, read_logit, norm_w, out,
                                                        shortcut_read_logit, shortcut_norm_w,
                                                        shortcut_out, width, streams, eps);
  return cudaGetLastError();
}

cudaError_t LaunchWideWrite(const float* residual, const float* block_out, const float* write_logit,
                            const float* retention_logit, float* out, std::uint32_t width,
                            std::uint32_t streams, std::uint32_t rows, float max_forget,
                            cudaStream_t stream) {
  if (rows == 0 || width == 0 || streams == 0) return cudaSuccess;
  if (residual == nullptr || block_out == nullptr || write_logit == nullptr ||
      retention_logit == nullptr || out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const std::uint64_t total = static_cast<std::uint64_t>(rows) * streams * width;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + kWideThreads - 1U) / kWideThreads);
  WideWriteKernel<<<blocks, kWideThreads, 0, stream>>>(
      residual, block_out, write_logit, retention_logit, out, width, streams, rows, max_forget);
  return cudaGetLastError();
}

cudaError_t LaunchClampedRelu2(const float* in, float* out, std::uint64_t count, float clamp_scale,
                               cudaStream_t stream) {
  if (count == 0) return cudaSuccess;
  if (in == nullptr || out == nullptr) return cudaErrorInvalidValue;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((count + kWideThreads - 1U) / kWideThreads);
  ClampedRelu2Kernel<<<blocks, kWideThreads, 0, stream>>>(in, out, count, clamp_scale);
  return cudaGetLastError();
}

}  // namespace llmp::kernels::ggml
