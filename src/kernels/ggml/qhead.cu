// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/qhead.h"
#include "kernels/ggml/rms_norm_order.cuh"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

// The locked GGML norm.cu's reduction (rms_norm_order.cuh: its float4 or
// scalar order, from a block at least as wide as GGML's) and normal-offset
// rope.cu's YaRN arithmetic. YaRN: MIT licensed, Copyright (c) 2023
// Jeffrey Quesnelle and Bowen Peng, as attributed by the locked source.
// Stores the F32 values, or (half) the same values rounded to nearest.
__device__ __forceinline__ void Store(float* dst, int i, float v) { dst[i] = v; }
__device__ __forceinline__ void Store(half* dst, int i, float v) { dst[i] = __float2half_rn(v); }

template <typename T>
__global__ void QHeadKernel(const float* x, T* dst, const std::int32_t* pos,
                            unsigned long long width, unsigned long long heads, unsigned int offset,
                            float eps, float theta_scale, float freq_scale, float ext_factor,
                            float attn_factor, float corr0, float corr1, RmsNormOrder order) {
  const int tid = static_cast<int>(threadIdx.x);
  const auto row = static_cast<unsigned long long>(blockIdx.x);
  x += row * width;
  dst += row * width;
  float tmp = RmsNormPartial(x, static_cast<std::int64_t>(width), order, tid);
  // CUDA dynamic shared memory has a C array declaration by ABI.
  // NOLINTNEXTLINE(modernize-avoid-c-arrays)
  extern __shared__ float sums[];
  tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, sums);
  const float scale = RmsNormScale(tmp, static_cast<std::int64_t>(width), eps, order);
  const int i0 = 2 * tid;
  // The separate norm's F32 store rounds before either rotated product.
  const float x0 = __fmul_rn(scale, x[i0]);
  const float x1 = __fmul_rn(scale, x[i0 + 1]);
  if (static_cast<unsigned int>(i0) < offset) {
    Store(dst, i0, x0);
    Store(dst, i0 + 1, x1);
    return;
  }
  const int iw = i0 - static_cast<int>(offset);
  const auto position = pos[row / heads];
  const float theta_base =
      static_cast<float>(position) * powf(theta_scale, static_cast<float>(iw) / 2.0f);
  const float theta_interp = freq_scale * theta_base;
  float theta = theta_interp;
  float mscale = attn_factor;
  if (ext_factor != 0.0f) {
    const float y = ((static_cast<float>(iw) / 2.0f) - corr0) / max(0.001f, corr1 - corr0);
    const float ramp_mix = (1.0f - min(1.0f, max(0.0f, y))) * ext_factor;
    theta = (theta_interp * (1 - ramp_mix)) + (theta_base * ramp_mix);
    mscale *= 1.0f + (0.1f * logf(1.0f / freq_scale));
  }
  const float c = cosf(theta) * mscale;
  const float s = sinf(theta) * mscale;
  // Native rope_norm's actual SASS contracts x0's products. Source-level
  // equivalence alone allows the other operand to be contracted instead.
  Store(dst, i0, __fmaf_rn(c, x0, -__fmul_rn(s, x1)));
  Store(dst, i0 + 1, __fmaf_rn(s, x0, __fmul_rn(c, x1)));
}

// Generic suffix form. U64 row/column arithmetic and a grid-stride row loop
// bound the launch independently of the logical head/token counts. One block
// owns a complete head; no scratch or synchronization with another block.
template <int BlockSize>
__global__ void QHeadGenericKernel(const float* x, float* dst, const std::int32_t* pos,
                                   unsigned long long width, unsigned long long heads,
                                   unsigned long long rows, unsigned int offset, float eps,
                                   float theta_scale, float freq_scale, float ext_factor,
                                   float attn_factor, float corr0, float corr1,
                                   RmsNormOrder order) {
  const auto tid = static_cast<unsigned long long>(threadIdx.x);
  // NOLINTNEXTLINE(modernize-avoid-c-arrays)
  extern __shared__ float sums[];
  for (auto row = static_cast<unsigned long long>(blockIdx.x); row < rows; row += gridDim.x) {
    const float* input = x + row * width;
    float* output = dst + row * width;
    float tmp =
        RmsNormPartial(input, static_cast<std::int64_t>(width), order, static_cast<int>(tid));
    tmp = block_reduce<block_reduce_method::SUM, BlockSize>(tmp, sums);
    const float scale = RmsNormScale(tmp, static_cast<std::int64_t>(width), eps, order);
    for (auto i0 = 2 * tid; i0 < width; i0 += 2 * BlockSize) {
      const float x0 = __fmul_rn(scale, input[i0]);
      const float x1 = __fmul_rn(scale, input[i0 + 1]);
      if (i0 < offset) {
        output[i0] = x0;
        output[i0 + 1] = x1;
        continue;
      }
      const auto iw = i0 - offset;
      const float theta_base =
          static_cast<float>(pos[row / heads]) * powf(theta_scale, static_cast<float>(iw) / 2.0f);
      const float theta_interp = freq_scale * theta_base;
      float theta = theta_interp;
      float mscale = attn_factor;
      if (ext_factor != 0.0f) {
        const float y = ((static_cast<float>(iw) / 2.0f) - corr0) / max(0.001f, corr1 - corr0);
        const float ramp_mix = (1.0f - min(1.0f, max(0.0f, y))) * ext_factor;
        theta = (theta_interp * (1 - ramp_mix)) + (theta_base * ramp_mix);
        mscale *= 1.0f + (0.1f * logf(1.0f / freq_scale));
      }
      const float c = cosf(theta) * mscale;
      const float s = sinf(theta) * mscale;
      output[i0] = __fmaf_rn(c, x0, -__fmul_rn(s, x1));
      output[i0 + 1] = __fmaf_rn(s, x0, __fmul_rn(c, x1));
    }
    __syncthreads();  // No row may reuse the reduction's shared memory early.
  }
}

}  // namespace

std::expected<void, KernelFailure> RunDsv4QHead(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDsv4QHead(node); !checked) {
    return checked;
  }
  const auto p = Dsv4QHeadParamsOf(node);
  std::array<float, 2> corr{};
  if (p.extension != 0)
    ggml_rope_yarn_corr_dims(static_cast<int>(p.dims), p.original_context, p.base, p.beta_fast,
                             p.beta_slow, /*truncate=*/true, corr.data());
  const float theta_scale = powf(p.base, -2.0f / static_cast<float>(p.dims));
  const auto* x = static_cast<const float*>(node->src[0]->data);
  const auto* positions = static_cast<const std::int32_t*>(node->src[1]->data);
  void* dst = node->data;
  const bool half_out = node->type == GGML_TYPE_F16;
  const auto width = static_cast<unsigned long long>(node->ne[0]);
  const auto heads = static_cast<unsigned long long>(node->ne[1]);
  const auto rows = static_cast<unsigned long long>(node->ne[2]) * heads;
  const bool legacy = Dsv4QHeadLegacy(width, heads, static_cast<std::uint64_t>(node->ne[2]), p);
  const auto blocks = static_cast<unsigned>(legacy ? rows : std::min(rows, 65535ULL));
  const float corr0 = corr[0];
  const float corr1 = corr[1];
  // GGML's order for the separate norm's rows (its float4 variant needs
  // them 16-byte aligned at every stride): from 256 threads below 1,024
  // columns, 1,024 otherwise, never fewer than the order's block.
  const RmsNormOrder order =
      RmsNormOrderOf(static_cast<std::int64_t>(width), detail::AlignedEverywhere(node->src[0], 16));
  return launch.Run(base::Bytes(0), [=](auto& context) {
    if (!legacy && width < 1024) {
      QHeadGenericKernel<256><<<blocks, 256, 32 * sizeof(float), context.stream()>>>(
          x, static_cast<float*>(dst), positions, width, heads, rows, p.offset, p.eps, theta_scale,
          p.scale, p.extension, p.attention, corr0, corr1, order);
    } else if (!legacy) {
      QHeadGenericKernel<1024><<<blocks, 1024, 32 * sizeof(float), context.stream()>>>(
          x, static_cast<float*>(dst), positions, width, heads, rows, p.offset, p.eps, theta_scale,
          p.scale, p.extension, p.attention, corr0, corr1, order);
    } else if (half_out) {
      QHeadKernel<half><<<blocks, 256, 32 * sizeof(float), context.stream()>>>(
          x, static_cast<half*>(dst), positions, width, heads, p.offset, p.eps, theta_scale,
          p.scale, p.extension, p.attention, corr0, corr1, order);
    } else {
      QHeadKernel<float><<<blocks, 256, 32 * sizeof(float), context.stream()>>>(
          x, static_cast<float*>(dst), positions, width, heads, p.offset, p.eps, theta_scale,
          p.scale, p.extension, p.attention, corr0, corr1, order);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
