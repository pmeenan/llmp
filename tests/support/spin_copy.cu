// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "tests/support/spin_copy.h"

namespace llmp::test_support {
namespace {

constexpr int kBlocks = 8, kThreads = 256;

// The reads are volatile, so none moves above the spin.
__global__ void SpinCopyKernel(const volatile std::uint32_t* from, std::uint32_t* to,
                               std::int64_t words, long long cycles) {
  const long long start = clock64();
  while (clock64() - start < cycles) {
  }
  for (std::int64_t i = blockIdx.x * std::int64_t{blockDim.x} + threadIdx.x; i < words;
       i += std::int64_t{gridDim.x} * blockDim.x) {
    to[i] = from[i];
  }
}

}  // namespace

bool LaunchSpinCopy(std::uint64_t from, std::uint64_t to, std::size_t words, std::uint64_t cycles) {
  // NOLINTBEGIN(performance-no-int-to-ptr): device virtual addresses.
  SpinCopyKernel<<<kBlocks, kThreads>>>(
      reinterpret_cast<const std::uint32_t*>(from), reinterpret_cast<std::uint32_t*>(to),
      static_cast<std::int64_t>(words), static_cast<long long>(cycles));
  // NOLINTEND(performance-no-int-to-ptr)
  return cudaGetLastError() == cudaSuccess;
}

bool DeviceBusy() { return cudaStreamQuery(nullptr) == cudaErrorNotReady; }

bool WaitDevice() { return cudaDeviceSynchronize() == cudaSuccess; }

}  // namespace llmp::test_support
