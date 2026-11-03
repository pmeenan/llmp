// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>

#include "kernels/exl3/pointer_table.h"

namespace llmp::kernels::exl3 {
namespace {

struct PointerTablePayload {
  std::uint64_t words[8];
  std::uint32_t count;
};

__global__ void WritePointerTableKernel(std::uint64_t* dst, PointerTablePayload payload) {
  const std::uint32_t i = threadIdx.x;
  if (i < payload.count) {
    dst[i] = payload.words[i];
  }
}

__global__ void PrepareRoutedLinearKernel(RoutedLinearOperands o) {
  const std::uint32_t pair = blockIdx.x;
  const std::uint32_t pairs =
      static_cast<std::uint32_t>(o.used) * static_cast<std::uint32_t>(o.tokens);
  if (pair >= pairs) {
    return;
  }
  const int t = static_cast<int>(pair) / o.used;
  const int u = static_cast<int>(pair) % o.used;
  const auto* row_ids = reinterpret_cast<const std::int32_t*>(
      reinterpret_cast<const char*>(o.ids) + static_cast<std::uint64_t>(t) * o.ids_stride);
  const std::int32_t e = row_ids[u];
  const bool valid = e >= 0 && e < o.experts;

  if (threadIdx.x == 0) {
    auto* trellis_table = reinterpret_cast<std::uint64_t*>(o.trellis_table);
    auto* suh_table = reinterpret_cast<std::uint64_t*>(o.suh_table);
    auto* svh_table = reinterpret_cast<std::uint64_t*>(o.svh_table);
    if (valid) {
      const auto idx = static_cast<std::uint64_t>(e);
      trellis_table[pair] = o.weights.trellis + idx * o.trellis_pitch;
      suh_table[pair] = o.weights.suh + idx * o.suh_pitch;
      svh_table[pair] = o.weights.svh + idx * o.svh_pitch;
    } else {
      trellis_table[pair] = 0;
      suh_table[pair] = 0;
      svh_table[pair] = 0;
    }
  }

  if (!valid) {
    const std::uint64_t y_base =
        static_cast<std::uint64_t>(pair) * static_cast<std::uint64_t>(o.weights.n);
    if (o.output == Output::kF32) {
      auto* y_f32 = reinterpret_cast<float*>(o.y);
      for (int col = static_cast<int>(threadIdx.x); col < o.weights.n;
           col += static_cast<int>(blockDim.x)) {
        y_f32[y_base + col] = 0.0F;
      }
    } else {
      auto* y_u16 = reinterpret_cast<std::uint16_t*>(o.y);
      for (int col = static_cast<int>(threadIdx.x); col < o.weights.n;
           col += static_cast<int>(blockDim.x)) {
        y_u16[y_base + col] = 0U;
      }
    }
    return;
  }

  if (o.x_prepared != 0) {
    const std::uint64_t src_row =
        static_cast<std::uint64_t>(t) * static_cast<std::uint64_t>(o.x_lanes) +
        static_cast<std::uint64_t>(o.x_lanes == 1 ? 0 : u);
    const std::uint64_t src_base = src_row * static_cast<std::uint64_t>(o.weights.k);
    const std::uint64_t dst_base =
        static_cast<std::uint64_t>(pair) * static_cast<std::uint64_t>(o.weights.k);
    auto* dst = reinterpret_cast<__half*>(o.x_prepared);
    if (o.x_is_f32) {
      const auto* src = reinterpret_cast<const float*>(o.x);
      for (int col = static_cast<int>(threadIdx.x); col < o.weights.k;
           col += static_cast<int>(blockDim.x)) {
        dst[dst_base + col] = __float2half_rn(src[src_base + col]);
      }
    } else {
      const auto* src = reinterpret_cast<const __half*>(o.x);
      for (int col = static_cast<int>(threadIdx.x); col < o.weights.k;
           col += static_cast<int>(blockDim.x)) {
        dst[dst_base + col] = src[src_base + col];
      }
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> LaunchWritePointerTable(
    void* stream, std::uint64_t dst_device_ptr, std::span<const std::uint64_t> words) noexcept {
  if (words.empty() || words.size() > 8 || dst_device_ptr == 0 ||
      (dst_device_ptr % alignof(std::uint64_t)) != 0) {
    return std::unexpected(KernelFailure{.error = KernelError::kRejected,
                                         .detail = "invalid pointer table arguments"});
  }
  PointerTablePayload payload{};
  payload.count = static_cast<std::uint32_t>(words.size());
  for (std::size_t i = 0; i < words.size(); ++i) {
    payload.words[i] = words[i];
  }
  auto* dst = reinterpret_cast<std::uint64_t*>(dst_device_ptr);
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  WritePointerTableKernel<<<1, static_cast<unsigned>(words.size()), 0, cuda_stream>>>(dst, payload);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = cudaGetErrorString(err)});
  }
  return {};
}

std::expected<void, KernelFailure> LaunchPrepareRoutedLinear(
    void* stream, const RoutedLinearOperands& operands) noexcept {
  const int pairs = operands.used * operands.tokens;
  if (pairs < 1 || pairs > kMaxRoutedPairs) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kRejected, .detail = "invalid routed pair count"});
  }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  PrepareRoutedLinearKernel<<<static_cast<unsigned>(pairs), 256U, 0, cuda_stream>>>(operands);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = cudaGetErrorString(err)});
  }
  return {};
}

}  // namespace llmp::kernels::exl3
