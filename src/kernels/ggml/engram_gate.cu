// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused DeepSeek-V4.1 Engram gate-and-add CUDA kernel (capability-agnostic).

#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/ggml/engram_gate.h"

namespace llmp::kernels::ggml {
namespace {

__global__ void EngramGateAddKernel(float* __restrict__ h, const float* __restrict__ key,
                                    const float* __restrict__ value,
                                    const float* __restrict__ q_weight,
                                    const float* __restrict__ k_weight,
                                    const std::uint8_t* __restrict__ token_mask, std::uint32_t rows,
                                    EngramGateParams p) {
  const std::uint32_t pair = blockIdx.x;
  const std::uint32_t total_pairs = rows * p.hc_mult;
  if (pair >= total_pairs) return;
  const std::uint32_t r = pair / p.hc_mult;
  const std::uint32_t c = pair % p.hc_mult;
  if (token_mask != nullptr && token_mask[r] == 0) return;

  const std::size_t base = static_cast<std::size_t>(pair) * p.dim;
  const std::size_t wbase = static_cast<std::size_t>(c) * p.dim;
  const std::size_t vbase = static_cast<std::size_t>(r) * p.dim;

  float sq_h = 0.0F;
  float sq_k = 0.0F;
  float dot = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < p.dim; i += blockDim.x) {
    const float hv = h[base + i];
    const float kv = key[base + i];
    const float w = q_weight[wbase + i] * k_weight[wbase + i];
    sq_h += hv * hv;
    sq_k += kv * kv;
    dot += hv * w * kv;
  }

  __shared__ float s_h[256];
  __shared__ float s_k[256];
  __shared__ float s_d[256];
  s_h[threadIdx.x] = sq_h;
  s_k[threadIdx.x] = sq_k;
  s_d[threadIdx.x] = dot;
  __syncthreads();

  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_h[threadIdx.x] += s_h[threadIdx.x + stride];
      s_k[threadIdx.x] += s_k[threadIdx.x + stride];
      s_d[threadIdx.x] += s_d[threadIdx.x + stride];
    }
    __syncthreads();
  }

  __shared__ float s_gate;
  if (threadIdx.x == 0) {
    const float inv_d = 1.0F / static_cast<float>(p.dim);
    const float rstd = rsqrtf((s_h[0] * inv_d) + p.eps) * rsqrtf((s_k[0] * inv_d) + p.eps);
    const float s = s_d[0] * rstd * rsqrtf(static_cast<float>(p.dim));
    const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(s), p.clamp_value)), s);
    s_gate = 1.0F / (1.0F + expf(-signed_sqrt));
  }
  __syncthreads();

  const float gate = s_gate;
  for (std::uint32_t i = threadIdx.x; i < p.dim; i += blockDim.x) {
    h[base + i] += gate * value[vbase + i];
  }
}

}  // namespace

int LaunchEngramGateAdd(float* h, const float* key, const float* value, const float* q_weight,
                        const float* k_weight, const std::uint8_t* token_mask, std::uint32_t rows,
                        const EngramGateParams& params, void* stream) {
  if (rows == 0 || params.dim == 0 || params.hc_mult == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const std::uint32_t blocks = rows * params.hc_mult;
  EngramGateAddKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      h, key, value, q_weight, k_weight, token_mask, rows, params);
  return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace llmp::kernels::ggml
