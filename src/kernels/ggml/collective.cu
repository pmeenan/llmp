// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include "ggml.h"
#include "kernels/ggml/collective.h"
#include "kernels/ggml/launch.h"
namespace llmp::kernels::ggml {
std::expected<void, KernelFailure> RunCollective(LaunchContext& launch, ggml_tensor* node) {
  const auto stream = launch.active_stream();
  if (stream.handle != launch.native_stream().handle)
    return std::unexpected(KernelFailure{.detail = "collective on auxiliary stream"});
  return QueueCollective(
      stream, node,
      [](providers::NativeStream s, std::uint64_t dst, std::uint64_t pitch, std::uint64_t src,
         std::uint64_t width, std::uint64_t rows) {
        return cudaMemcpy2DAsync(reinterpret_cast<void*>(dst), pitch,
                                 reinterpret_cast<const void*>(src), width, width, rows,
                                 cudaMemcpyDeviceToDevice,
                                 static_cast<cudaStream_t>(s.handle)) == cudaSuccess;
      },
      &launch.any_collective_queued);
}
}  // namespace llmp::kernels::ggml
