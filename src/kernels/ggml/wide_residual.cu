// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/wide_residual.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kWideThreads = 256;
constexpr int kMaxInlineStreams = 16;
constexpr std::uint32_t kMaxRegVec4PerThread = 4;  // width <= 256 * 4 * 4 = 4096

__device__ __forceinline__ float SigmoidF(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float RoundBf16F(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float ClampedRelu2Elem(float x, float clamp_scale) {
  if (!(x > 0.0F)) return 0.0F;
  if (clamp_scale > 0.0F) {
    x = RoundBf16F(clamp_scale * tanhf(x / clamp_scale));
  }
  return x * x;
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
  if (warp == 0) {
    float total = (lane < nwarps) ? smem[lane] : 0.0F;
    total = WarpSumF(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ void BlockSumPairF(float v0, float v1, float* smem0, float* smem1,
                                              float& out0, float& out1) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  v0 = WarpSumF(v0);
  v1 = WarpSumF(v1);
  if (lane == 0) {
    smem0[warp] = v0;
    smem1[warp] = v1;
  }
  __syncthreads();
  if (warp == 0) {
    float t0 = (lane < nwarps) ? smem0[lane] : 0.0F;
    float t1 = (lane < nwarps) ? smem1[lane] : 0.0F;
    t0 = WarpSumF(t0);
    t1 = WarpSumF(t1);
    if (lane == 0) {
      smem0[0] = t0;
      smem1[0] = t1;
    }
  }
  __syncthreads();
  out0 = smem0[0];
  out1 = smem1[0];
}

bool Aligned16(const void* ptr) { return (reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0U; }

// Fast register-resident float4 kernel for width <= 4096 (width % 4 == 0) and
// streams <= 16: reads residual [width, streams, rows] once in 128-bit loads
// and writes out (plus optional shortcut_out) once without DRAM re-reads.
template <bool kHasShortcut>
__global__ void __launch_bounds__(kWideThreads)
    WideReadNormVec4RegKernel(const float4* __restrict__ residual4,
                              const float* __restrict__ read_logit,
                              const float4* __restrict__ norm_w4, float4* __restrict__ out4,
                              const float* __restrict__ shortcut_read_logit,
                              const float4* __restrict__ shortcut_norm_w4,
                              float4* __restrict__ shortcut_out4, std::uint32_t width4,
                              std::uint32_t streams, std::uint32_t rows, float inv_width,
                              float eps) {
  __shared__ float smem_main[kWideThreads / 32];
  __shared__ float smem_sc[kWideThreads / 32];
  __shared__ float alpha_main[kMaxInlineStreams];
  __shared__ float alpha_sc[kMaxInlineStreams];

  for (std::uint32_t s = threadIdx.x; s < streams; s += blockDim.x) {
    alpha_main[s] = RoundBf16F(SigmoidF(read_logit[s]));
    if constexpr (kHasShortcut) {
      alpha_sc[s] = RoundBf16F(SigmoidF(shortcut_read_logit[s]));
    }
  }
  __syncthreads();

  for (std::uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const std::uint64_t row_base4 = static_cast<std::uint64_t>(row) * streams * width4;
    const std::uint64_t out_base4 = static_cast<std::uint64_t>(row) * width4;

    float4 m_reg[kMaxRegVec4PerThread];
    float4 ms_reg[kMaxRegVec4PerThread];
    float ss_main = 0.0F;
    float ss_sc = 0.0F;

#pragma unroll
    for (std::uint32_t k = 0; k < kMaxRegVec4PerThread; ++k) {
      const std::uint32_t i4 = threadIdx.x + (k * kWideThreads);
      if (i4 < width4) {
        float4 acc_m = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        float4 acc_s = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (std::uint32_t s = 0; s < streams; ++s) {
          const float4 r = residual4[row_base4 + (static_cast<std::uint64_t>(s) * width4) + i4];
          const float am = alpha_main[s];
          acc_m.x += am * r.x;
          acc_m.y += am * r.y;
          acc_m.z += am * r.z;
          acc_m.w += am * r.w;
          if constexpr (kHasShortcut) {
            const float as = alpha_sc[s];
            acc_s.x += as * r.x;
            acc_s.y += as * r.y;
            acc_s.z += as * r.z;
            acc_s.w += as * r.w;
          }
        }
        const float4 m = make_float4(RoundBf16F(acc_m.x), RoundBf16F(acc_m.y), RoundBf16F(acc_m.z),
                                     RoundBf16F(acc_m.w));
        m_reg[k] = m;
        ss_main += (m.x * m.x) + (m.y * m.y) + (m.z * m.z) + (m.w * m.w);
        if constexpr (kHasShortcut) {
          const float4 ms = make_float4(RoundBf16F(acc_s.x), RoundBf16F(acc_s.y),
                                        RoundBf16F(acc_s.z), RoundBf16F(acc_s.w));
          ms_reg[k] = ms;
          ss_sc += (ms.x * ms.x) + (ms.y * ms.y) + (ms.z * ms.z) + (ms.w * ms.w);
        }
      }
    }

    float inv_main = 0.0F;
    float inv_sc = 0.0F;
    if constexpr (kHasShortcut) {
      float sum_m = 0.0F;
      float sum_s = 0.0F;
      BlockSumPairF(ss_main, ss_sc, smem_main, smem_sc, sum_m, sum_s);
      inv_main = rsqrtf((sum_m * inv_width) + eps);
      inv_sc = rsqrtf((sum_s * inv_width) + eps);
    } else {
      inv_main = rsqrtf((BlockSumF(ss_main, smem_main) * inv_width) + eps);
    }

#pragma unroll
    for (std::uint32_t k = 0; k < kMaxRegVec4PerThread; ++k) {
      const std::uint32_t i4 = threadIdx.x + (k * kWideThreads);
      if (i4 < width4) {
        const float4 nw = __ldg(&norm_w4[i4]);
        const float4 m = m_reg[k];
        out4[out_base4 + i4] = make_float4(m.x * inv_main * nw.x, m.y * inv_main * nw.y,
                                           m.z * inv_main * nw.z, m.w * inv_main * nw.w);
        if constexpr (kHasShortcut) {
          const float4 snw = __ldg(&shortcut_norm_w4[i4]);
          const float4 ms = ms_reg[k];
          shortcut_out4[out_base4 + i4] = make_float4(ms.x * inv_sc * snw.x, ms.y * inv_sc * snw.y,
                                                      ms.z * inv_sc * snw.z, ms.w * inv_sc * snw.w);
        }
      }
    }
    if (row + gridDim.x < rows) __syncthreads();
  }
}

__global__ void WideReadNormKernel(const float* __restrict__ residual,
                                   const float* __restrict__ read_logit,
                                   const float* __restrict__ norm_w, float* __restrict__ out,
                                   const float* __restrict__ shortcut_read_logit,
                                   const float* __restrict__ shortcut_norm_w,
                                   float* __restrict__ shortcut_out, std::uint32_t width,
                                   std::uint32_t streams, std::uint32_t rows, float eps) {
  __shared__ float smem_main[kWideThreads / 32];
  __shared__ float smem_sc[kWideThreads / 32];
  __shared__ float alpha_main[kMaxInlineStreams];
  __shared__ float alpha_sc[kMaxInlineStreams];

  const bool has_shortcut =
      (shortcut_read_logit != nullptr && shortcut_norm_w != nullptr && shortcut_out != nullptr);

  if (streams <= kMaxInlineStreams) {
    for (std::uint32_t s = threadIdx.x; s < streams; s += blockDim.x) {
      alpha_main[s] = RoundBf16F(SigmoidF(read_logit[s]));
      if (has_shortcut) alpha_sc[s] = RoundBf16F(SigmoidF(shortcut_read_logit[s]));
    }
    __syncthreads();
  }

  for (std::uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const std::uint64_t row_base = static_cast<std::uint64_t>(row) * streams * width;
    const std::uint64_t out_base = static_cast<std::uint64_t>(row) * width;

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

    const float inv_main =
        rsqrtf((BlockSumF(ss_main, smem_main) / static_cast<float>(width)) + eps);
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
    if (row + gridDim.x < rows) __syncthreads();
  }
}

// Fast vectorized wide.write kernel: precomputes per-stream scalars once in
// shared memory, reads block_out [width, rows] ONCE per (row, col4), and
// updates all `streams` lanes in 128-bit float4 transactions (in-place safe).
__global__ void __launch_bounds__(kWideThreads)
    WideWriteVec4Kernel(const float4* residual4, const float4* __restrict__ block_out4,
                        const float* __restrict__ write_logit,
                        const float* __restrict__ retention_logit, float4* out4,
                        std::uint32_t width4, std::uint32_t streams, std::uint64_t total_row_vec4,
                        float max_forget) {
  __shared__ float sh_w[kMaxInlineStreams];
  __shared__ float sh_rho[kMaxInlineStreams];

  for (std::uint32_t s = threadIdx.x; s < streams; s += blockDim.x) {
    sh_w[s] = 2.0F * SigmoidF(write_logit[s]);
    sh_rho[s] = 1.0F - (max_forget * SigmoidF(-retention_logit[s]));
  }
  __syncthreads();

  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t idx = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       idx < total_row_vec4; idx += stride) {
    const std::uint64_t row = idx / width4;
    const std::uint32_t col4 = static_cast<std::uint32_t>(idx - (row * width4));
    const float4 u = __ldg(&block_out4[idx]);
    const std::uint64_t base = row * streams * width4 + col4;
    for (std::uint32_t s = 0; s < streams; ++s) {
      const std::uint64_t off = base + (static_cast<std::uint64_t>(s) * width4);
      const float4 r = residual4[off];
      const float w = sh_w[s];
      const float rho = sh_rho[s];
      out4[off] =
          make_float4(RoundBf16F((rho * r.x) + (w * u.x)), RoundBf16F((rho * r.y) + (w * u.y)),
                      RoundBf16F((rho * r.z) + (w * u.z)), RoundBf16F((rho * r.w) + (w * u.w)));
    }
  }
}

__global__ void WideWriteKernel(const float* residual, const float* __restrict__ block_out,
                                const float* __restrict__ write_logit,
                                const float* __restrict__ retention_logit, float* out,
                                std::uint32_t width, std::uint32_t streams, std::uint32_t rows,
                                float max_forget) {
  __shared__ float sh_w[kMaxInlineStreams];
  __shared__ float sh_rho[kMaxInlineStreams];
  if (streams <= kMaxInlineStreams) {
    for (std::uint32_t s = threadIdx.x; s < streams; s += blockDim.x) {
      sh_w[s] = 2.0F * SigmoidF(write_logit[s]);
      sh_rho[s] = 1.0F - (max_forget * SigmoidF(-retention_logit[s]));
    }
    __syncthreads();
  }
  const std::uint64_t total = static_cast<std::uint64_t>(rows) * streams * width;
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t idx = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       idx < total; idx += stride) {
    const std::uint32_t col = static_cast<std::uint32_t>(idx % width);
    const std::uint64_t sr = idx / width;
    const std::uint32_t s = static_cast<std::uint32_t>(sr % streams);
    const std::uint32_t r = static_cast<std::uint32_t>(sr / streams);
    const float w = (streams <= kMaxInlineStreams) ? sh_w[s] : (2.0F * SigmoidF(write_logit[s]));
    const float rho = (streams <= kMaxInlineStreams)
                          ? sh_rho[s]
                          : (1.0F - (max_forget * SigmoidF(-retention_logit[s])));
    const float val =
        (rho * residual[idx]) + (w * block_out[(static_cast<std::uint64_t>(r) * width) + col]);
    out[idx] = RoundBf16F(val);
  }
}

__global__ void __launch_bounds__(kWideThreads)
    ClampedRelu2Vec4Kernel(const float4* __restrict__ in4, float4* __restrict__ out4,
                           std::uint64_t count4, float clamp_scale) {
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t idx = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       idx < count4; idx += stride) {
    const float4 v = in4[idx];
    out4[idx] = make_float4(ClampedRelu2Elem(v.x, clamp_scale), ClampedRelu2Elem(v.y, clamp_scale),
                            ClampedRelu2Elem(v.z, clamp_scale), ClampedRelu2Elem(v.w, clamp_scale));
  }
}

__global__ void ClampedRelu2Kernel(const float* __restrict__ in, float* __restrict__ out,
                                   std::uint64_t count, float clamp_scale) {
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t idx = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       idx < count; idx += stride) {
    out[idx] = ClampedRelu2Elem(in[idx], clamp_scale);
  }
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

  const std::uint32_t blocks = std::min<std::uint32_t>(rows, 65535U);
  const bool vec4_ok = (width % 4U == 0U) && (width <= kWideThreads * 4U * kMaxRegVec4PerThread) &&
                       (streams <= kMaxInlineStreams) && Aligned16(residual) && Aligned16(norm_w) &&
                       Aligned16(out) &&
                       (!all_sc || (Aligned16(shortcut_norm_w) && Aligned16(shortcut_out)));
  if (vec4_ok) {
    const std::uint32_t width4 = width / 4U;
    const float inv_width = 1.0F / static_cast<float>(width);
    if (all_sc) {
      WideReadNormVec4RegKernel<true><<<blocks, kWideThreads, 0, stream>>>(
          reinterpret_cast<const float4*>(residual), read_logit,
          reinterpret_cast<const float4*>(norm_w), reinterpret_cast<float4*>(out),
          shortcut_read_logit, reinterpret_cast<const float4*>(shortcut_norm_w),
          reinterpret_cast<float4*>(shortcut_out), width4, streams, rows, inv_width, eps);
    } else {
      WideReadNormVec4RegKernel<false><<<blocks, kWideThreads, 0, stream>>>(
          reinterpret_cast<const float4*>(residual), read_logit,
          reinterpret_cast<const float4*>(norm_w), reinterpret_cast<float4*>(out), nullptr, nullptr,
          nullptr, width4, streams, rows, inv_width, eps);
    }
    return cudaGetLastError();
  }

  WideReadNormKernel<<<blocks, kWideThreads, 0, stream>>>(residual, read_logit, norm_w, out,
                                                          shortcut_read_logit, shortcut_norm_w,
                                                          shortcut_out, width, streams, rows, eps);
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
  const bool vec4_ok = (width % 4U == 0U) && (streams <= kMaxInlineStreams) &&
                       Aligned16(residual) && Aligned16(block_out) && Aligned16(out);
  if (vec4_ok) {
    const std::uint32_t width4 = width / 4U;
    const std::uint64_t total_row_vec4 = static_cast<std::uint64_t>(rows) * width4;
    const std::uint32_t blocks = static_cast<std::uint32_t>(
        std::min<std::uint64_t>((total_row_vec4 + kWideThreads - 1U) / kWideThreads, 65535ULL));
    WideWriteVec4Kernel<<<blocks, kWideThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(residual), reinterpret_cast<const float4*>(block_out),
        write_logit, retention_logit, reinterpret_cast<float4*>(out), width4, streams,
        total_row_vec4, max_forget);
    return cudaGetLastError();
  }
  const std::uint64_t total = static_cast<std::uint64_t>(rows) * streams * width;
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      std::min<std::uint64_t>((total + kWideThreads - 1U) / kWideThreads, 65535ULL));
  WideWriteKernel<<<blocks, kWideThreads, 0, stream>>>(
      residual, block_out, write_logit, retention_logit, out, width, streams, rows, max_forget);
  return cudaGetLastError();
}

cudaError_t LaunchClampedRelu2(const float* in, float* out, std::uint64_t count, float clamp_scale,
                               cudaStream_t stream) {
  if (count == 0) return cudaSuccess;
  if (in == nullptr || out == nullptr) return cudaErrorInvalidValue;
  if ((count % 4ULL == 0ULL) && Aligned16(in) && Aligned16(out)) {
    const std::uint64_t count4 = count / 4ULL;
    const std::uint32_t blocks = static_cast<std::uint32_t>(
        std::min<std::uint64_t>((count4 + kWideThreads - 1U) / kWideThreads, 65535ULL));
    ClampedRelu2Vec4Kernel<<<blocks, kWideThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(in), reinterpret_cast<float4*>(out), count4, clamp_scale);
    return cudaGetLastError();
  }
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      std::min<std::uint64_t>((count + kWideThreads - 1U) / kWideThreads, 65535ULL));
  ClampedRelu2Kernel<<<blocks, kWideThreads, 0, stream>>>(in, out, count, clamp_scale);
  return cudaGetLastError();
}

std::expected<void, KernelFailure> RunClampedRelu2(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckClampedRelu2(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& ctx) {
    const auto count = static_cast<std::uint64_t>(ggml_nelements(node));
    const float clamp_scale = LlmpOpFloat(node, 0);
    CUDA_CHECK(LaunchClampedRelu2(static_cast<const float*>(node->src[0]->data),
                                  static_cast<float*>(node->data), count, clamp_scale,
                                  ctx.stream()));
  });
}

std::expected<void, KernelFailure> RunWideReadNorm(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckWideReadNorm(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* residual = node->src[0];
    const auto width = static_cast<std::uint32_t>(residual->ne[0]);
    const auto streams = static_cast<std::uint32_t>(residual->ne[1]);
    const auto rows = static_cast<std::uint32_t>(residual->ne[2]);
    const bool dual = LlmpOpInt(node, 0) != 0;
    const float eps = LlmpOpFloat(node, 1);
    auto* base_out = static_cast<float*>(node->data);
    float* sc_out = dual ? (base_out + (static_cast<std::size_t>(width) * rows)) : nullptr;
    const float* sc_logit = dual ? static_cast<const float*>(node->src[3]->data) : nullptr;
    const float* sc_norm_w = dual ? static_cast<const float*>(node->src[4]->data) : nullptr;
    CUDA_CHECK(LaunchWideReadNorm(static_cast<const float*>(residual->data),
                                  static_cast<const float*>(node->src[1]->data),
                                  static_cast<const float*>(node->src[2]->data), base_out, sc_logit,
                                  sc_norm_w, sc_out, width, streams, rows, eps, ctx.stream()));
  });
}

std::expected<void, KernelFailure> RunWideWrite(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckWideWrite(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* residual = node->src[0];
    const auto width = static_cast<std::uint32_t>(residual->ne[0]);
    const auto streams = static_cast<std::uint32_t>(residual->ne[1]);
    const auto rows = static_cast<std::uint32_t>(residual->ne[2]);
    const float max_forget = LlmpOpFloat(node, 0);
    CUDA_CHECK(LaunchWideWrite(
        static_cast<const float*>(residual->data), static_cast<const float*>(node->src[1]->data),
        static_cast<const float*>(node->src[2]->data),
        static_cast<const float*>(node->src[3]->data), static_cast<float*>(node->data), width,
        streams, rows, max_forget, ctx.stream()));
  });
}

}  // namespace llmp::kernels::ggml
