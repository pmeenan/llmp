// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <cstdint>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "tests/support/pdl_slow_copy.h"

namespace llmp::test_support {
namespace {

constexpr int kBlocks = 4, kThreads = 256;

__global__ void SlowCopyKernel(const std::uint32_t* src, std::uint32_t* dst, std::int64_t n,
                               long long cycles, const std::uint32_t* gate) {
  ggml_cuda_pdl_lc();    // the successor may launch now, as GGML's kernels allow
  ggml_cuda_pdl_sync();  // this kernel's own predecessor
  // With a gate, only until an early reader has read (F72): the spin's
  // cycles count on while the context is switched out, so under another
  // process's GPU work a fixed spin can end before the reader ever ran.
  const long long start = clock64();
  while (clock64() - start < cycles) {
    if (gate != nullptr && *static_cast<const volatile std::uint32_t*>(gate) != 0) break;
  }
  for (std::int64_t i = blockIdx.x * std::int64_t{blockDim.x} + threadIdx.x; i < n;
       i += std::int64_t{gridDim.x} * blockDim.x) {
    dst[i] = src[i];
  }
}

// The positive control's reads are volatile asm loads, so the compiler
// neither moves them below the wait nor merges them with later ones.
__global__ void EarlyCopyKernel(const std::uint32_t* src, std::uint32_t* dst, std::int64_t n,
                                std::uint32_t* gate) {
  ggml_cuda_pdl_lc();
  constexpr int kPer = 64;
  std::uint32_t held[kPer];
  const std::int64_t first = (blockIdx.x * std::int64_t{blockDim.x} + threadIdx.x) * kPer;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    std::uint32_t v = 0;
    if (first + j < n) asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(src + first + j));
    held[j] = v;
  }
  if (gate != nullptr) {
    // Every load of the block performed before the producer may write.
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(gate, 1U);
    }
  }
  ggml_cuda_pdl_sync();
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if (first + j < n) dst[first + j] = held[j];
}

std::expected<void, kernels::ggml::KernelFailure> Words(const ggml_tensor* src,
                                                        const ggml_tensor* dst) {
  if (src == nullptr || dst == nullptr || ggml_nbytes(src) != ggml_nbytes(dst) ||
      ggml_nbytes(src) % 4 != 0 || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
    return std::unexpected(kernels::ggml::KernelFailure{
        .error = kernels::ggml::KernelError::kRejected,
        .detail = "a test copy takes two contiguous tensors of as many bytes, in 4-byte words"});
  }
  return {};
}

}  // namespace

std::expected<void, kernels::ggml::KernelFailure> SlowPdlCopy(kernels::ggml::LaunchContext& launch,
                                                              const ggml_tensor* src,
                                                              ggml_tensor* dst,
                                                              std::uint64_t cycles,
                                                              const std::uint32_t* gate) {
  if (auto ok = Words(src, dst); !ok) return ok;
  const auto n = static_cast<std::int64_t>(ggml_nbytes(src) / 4);
  const auto* from = static_cast<const std::uint32_t*>(src->data);
  auto* to = static_cast<std::uint32_t*>(dst->data);
  const auto spin = static_cast<long long>(cycles);
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& context) {
    const ggml_cuda_kernel_launch_params params(dim3(kBlocks, 1, 1), dim3(kThreads, 1, 1), 0,
                                                context.stream());
    ggml_cuda_kernel_launch(SlowCopyKernel, params, from, to, n, spin, gate);
  });
}

std::expected<void, kernels::ggml::KernelFailure> EarlyPdlCopy(kernels::ggml::LaunchContext& launch,
                                                               const ggml_tensor* src,
                                                               ggml_tensor* dst,
                                                               std::uint32_t* gate) {
  if (auto ok = Words(src, dst); !ok) return ok;
  const auto n = static_cast<std::int64_t>(ggml_nbytes(src) / 4);
  const auto* from = static_cast<const std::uint32_t*>(src->data);
  auto* to = static_cast<std::uint32_t*>(dst->data);
  const auto blocks = static_cast<unsigned>((n + kThreads * 64 - 1) / (kThreads * 64));
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& context) {
    const ggml_cuda_kernel_launch_params params(dim3(blocks, 1, 1), dim3(kThreads, 1, 1), 0,
                                                context.stream());
    ggml_cuda_kernel_launch(EarlyCopyKernel, params, from, to, n, gate);
  });
}

}  // namespace llmp::test_support
