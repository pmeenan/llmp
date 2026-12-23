// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/weighted_reduce.h"

namespace llmp::kernels::ggml {
namespace {

constexpr std::uint32_t kThreads = 256;

// Each thread owns one column of one token. Intended to preserve the
// separate MUL results before their ascending ADD chain: do not start
// from +0, contract a product/add, reassociate, skip a slot or guard NaNs.
// The small-slot class instantiates every count through eight. This bounds
// unrolled code size while exposing independent loads to the compiler; all
// larger counts use the same ordered dynamic kernel. No model width selects it.
template <std::uint64_t kSlots, typename Index>
__device__ __forceinline__ float WeightedValue(const float* down, const float* weights, Index width,
                                               Index runtime_slots, Index token, Index column) {
  const Index slots = kSlots == 0 ? runtime_slots : static_cast<Index>(kSlots);
  const Index first = token * slots;
  float sum = __fmul_rn(down[first * width + column], weights[first]);
#pragma unroll
  for (Index slot = 1; slot < slots; ++slot) {
    const Index row = first + slot;
    const float product = __fmul_rn(down[row * width + column], weights[row]);
    sum = __fadd_rn(sum, product);
  }
  return sum;
}

// A direct grid whose complete operand indices fit U32 needs neither wide
// multiplications nor grid-stride loop control. Larger operands retain the
// same arithmetic below with wide indices. Selection uses storage and grid
// bounds, never a checkpoint width or row count.
template <std::uint64_t kSlots>
__global__ void WeightedReduceDirect(const float* __restrict__ down,
                                     const float* __restrict__ weights, float* __restrict__ values,
                                     std::uint32_t width, std::uint32_t slots) {
  const std::uint32_t token = blockIdx.y;
  const std::uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column < width) {
    values[token * width + column] =
        WeightedValue<kSlots>(down, weights, width, slots, token, column);
  }
}

template <std::uint64_t kSlots>
__global__ void WeightedReduceKernel(const float* __restrict__ down,
                                     const float* __restrict__ weights, float* __restrict__ values,
                                     std::uint64_t width, std::uint64_t slots, std::uint64_t rows) {
  for (std::uint64_t token = blockIdx.y; token < rows; token += gridDim.y) {
    for (std::uint64_t column = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         column < width; column += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
      values[token * width + column] =
          WeightedValue<kSlots>(down, weights, width, slots, token, column);
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> RunDsv4WeightedReduce(LaunchContext& launch,
                                                         const Dsv4WeightedReduce& desc) {
  if (auto checked = CheckDsv4WeightedReduce(desc); !checked) {
    return checked;
  }
  // LaunchContext invokes the callable synchronously. Neither the kernel
  // nor a captured graph retains these tensor descriptors, only addresses.
  const auto* down = static_cast<const float*>(desc.down.tensor->data);
  const auto* weights = static_cast<const float*>(desc.weights.tensor->data);
  auto* values = static_cast<float*>(desc.values.tensor->data);
  const auto width = static_cast<std::uint64_t>(desc.down.tensor->ne[0]);
  const auto slots = static_cast<std::uint64_t>(desc.down.tensor->ne[1]);
  const auto rows = static_cast<std::uint64_t>(desc.down.tensor->ne[2]);
  const bool direct = width <= std::uint64_t{65535} * kThreads && rows <= 65535 &&
                      desc.down.tensor->nb[3] / sizeof(float) <= UINT32_MAX;
  return launch.Run(
      base::Bytes(0), [down, weights, values, width, slots, rows, direct](auto& context) {
        // Cap the physical grid; loops cover larger representable extents.
        const dim3 blocks(
            static_cast<unsigned>(std::min<std::uint64_t>((width - 1) / kThreads + 1, 65535)),
            static_cast<unsigned>(std::min<std::uint64_t>(rows, 65535)), 1);
        const auto run = [&]<std::uint64_t count>() {
          if (direct) {
            WeightedReduceDirect<count><<<blocks, kThreads, 0, context.stream()>>>(
                down, weights, values, static_cast<std::uint32_t>(width),
                static_cast<std::uint32_t>(slots));
          } else {
            WeightedReduceKernel<count><<<blocks, kThreads, 0, context.stream()>>>(
                down, weights, values, width, slots, rows);
          }
        };
        switch (slots) {
          case 1:
            run.template operator()<1>();
            break;
          case 2:
            run.template operator()<2>();
            break;
          case 3:
            run.template operator()<3>();
            break;
          case 4:
            run.template operator()<4>();
            break;
          case 5:
            run.template operator()<5>();
            break;
          case 6:
            run.template operator()<6>();
            break;
          case 7:
            run.template operator()<7>();
            break;
          case 8:
            run.template operator()<8>();
            break;
          case 9:
            run.template operator()<9>();
            break;
          case 10:
            run.template operator()<10>();
            break;
          case 11:
            run.template operator()<11>();
            break;
          case 12:
            run.template operator()<12>();
            break;
          default:
            run.template operator()<0>();
            break;
        }
        CUDA_CHECK(cudaGetLastError());
      });
}

std::expected<void, KernelFailure> RunDsv4OrderedReduce(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDsv4OrderedReduce(node); !checked) {
    return checked;
  }
  return RunDsv4WeightedReduce(launch,
                               {.down = {node->src[0], base::Bytes(ggml_nbytes(node->src[0]))},
                                .weights = {node->src[1], base::Bytes(ggml_nbytes(node->src[1]))},
                                .values = {node, base::Bytes(ggml_nbytes(node))}});
}

}  // namespace llmp::kernels::ggml
