// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <cstdint>
namespace llmp::providers::cuda {
namespace {
template <class T>
__global__ void Gather(T* dst, const T* src, std::uint64_t width, std::uint64_t sp,
                       std::uint64_t dp, std::uint64_t count) {
  for (auto i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    const auto row = i / width, col = i % width;
    dst[row * dp + col] = src[row * sp + col];
  }
}
}  // namespace
bool LaunchGather(cudaStream_t stream, std::uint64_t dst, std::uint64_t src, std::uint64_t width,
                  std::uint64_t sp, std::uint64_t dp, std::uint64_t height) {
  if (!width || !height) return true;
  const auto launch = [&]<class T>() {
    constexpr auto n = sizeof(T);
    const auto count = width / n * height;
    const auto blocks = static_cast<unsigned>(count > 256 * 1024 ? 1024 : (count + 255) / 256);
    Gather<<<blocks, 256, 0, stream>>>(reinterpret_cast<T*>(dst), reinterpret_cast<const T*>(src),
                                       width / n, sp / n, dp / n, count);
  };
  if ((dst | src | width | sp | dp) % 16 == 0)
    launch.operator()<uint4>();
  else
    launch.operator()<unsigned char>();
  return cudaGetLastError() == cudaSuccess;
}
}  // namespace llmp::providers::cuda
