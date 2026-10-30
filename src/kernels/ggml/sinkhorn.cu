// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Generalized from the ordered Sinkhorn arithmetic in the pinned GGML
// ggml-cuda/dsv4-hc.cu. The four-stream upstream implementation is untouched.

#include <algorithm>
#include <cstdint>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/sinkhorn.h"

namespace llmp::kernels::ggml {
namespace {
// One CTA owns a token's matrix in its already funded output. During each
// phase a thread owns complete, disjoint rows or columns. No write can
// change another thread's reduction input. Barriers publish each phase
// before the next axis reads it. There is no stream-sized local array.
__global__ void SinkhornKernel(const float* mixes, const float* scale, const float* base,
                               float* output, std::uint64_t rows, std::uint64_t mix_stride,
                               SinkhornLayout layout, SinkhornParams p) {
  ggml_cuda_pdl_sync();
  const std::uint64_t hc = p.streams;
  for (std::uint64_t token = blockIdx.x; token < rows; token += gridDim.x) {
    float* c = output + token * layout.cells;
    for (std::uint64_t source = threadIdx.x; source < hc; source += blockDim.x) {
      float top = -INFINITY;
      for (std::uint64_t dest = 0; dest < hc; ++dest) {
        const auto index = dest + hc * source;
        const auto at = layout.offset + index;
        const float value = mixes[token * mix_stride + at] * scale[layout.scale] + base[at];
        c[index] = value;
        top = fmaxf(top, value);
      }
      float sum = 0.0F;
      for (std::uint64_t dest = 0; dest < hc; ++dest) {
        const auto index = dest + hc * source;
        const float value = expf(c[index] - top);
        c[index] = value;
        sum += value;
      }
      const float inverse = 1.0F / sum;
      for (std::uint64_t dest = 0; dest < hc; ++dest) {
        const auto index = dest + hc * source;
        // Match the portable CUDA softmax's zero result for a nonfinite
        // maximum or nonpositive/NaN exponential sum. The legacy helper
        // deliberately retains its historical NaN propagation instead.
        c[index] = (isfinite(top) && sum > 0.0F ? c[index] * inverse : 0.0F) + p.eps;
      }
    }
    __syncthreads();
    // Start with source normalization; each subsequent iteration first
    // normalizes destinations. Widen iteration before any increment so
    // UINT32_MAX is represented without wrap or signed narrowing.
    for (std::uint64_t iteration = 0; iteration < p.iterations; ++iteration) {
      if (iteration != 0) {
        for (std::uint64_t source = threadIdx.x; source < hc; source += blockDim.x) {
          float sum = p.eps;
          for (std::uint64_t dest = 0; dest < hc; ++dest) sum += c[dest + hc * source];
          const float inverse = 1.0F / sum;
          for (std::uint64_t dest = 0; dest < hc; ++dest) c[dest + hc * source] *= inverse;
        }
        __syncthreads();
      }
      for (std::uint64_t dest = threadIdx.x; dest < hc; dest += blockDim.x) {
        float sum = p.eps;
        for (std::uint64_t source = 0; source < hc; ++source) sum += c[dest + hc * source];
        const float inverse = 1.0F / sum;
        for (std::uint64_t source = 0; source < hc; ++source) c[dest + hc * source] *= inverse;
      }
      __syncthreads();
    }
  }
}
}  // namespace

std::expected<void, KernelFailure> RunSinkhorn(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSinkhorn(node); !checked) return checked;
  const auto p = SinkhornParamsOf(node);
  const auto rows = static_cast<std::uint64_t>(node->ne[2]);
  const auto mixes = static_cast<std::uint64_t>(node->src[0]->ne[0]);
  const auto layout =
      *SinkhornShape(mixes, rows, static_cast<std::uint64_t>(node->src[1]->ne[0]), p);
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& context) {
    // A finite physical grid is a scheduling choice, not a logical row cap.
    const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(rows, 65535));
    ggml_cuda_kernel_launch(
        SinkhornKernel,
        ggml_cuda_kernel_launch_params(dim3(blocks), dim3(256), 0, context.stream()),
        static_cast<const float*>(node->src[0]->data),
        static_cast<const float*>(node->src[1]->data),
        static_cast<const float*>(node->src[2]->data), static_cast<float*>(node->data), rows, mixes,
        layout, p);
  });
}
}  // namespace llmp::kernels::ggml
