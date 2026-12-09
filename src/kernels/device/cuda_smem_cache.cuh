// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_DEVICE_CUDA_SMEM_CACHE_CUH_
#define LLMP_KERNELS_DEVICE_CUDA_SMEM_CACHE_CUH_

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>

namespace llmp::kernels::device {

// Per-device monotonic cache for cudaFuncAttributeMaxDynamicSharedMemorySize.
// cudaFuncSetAttribute applies to the current CUDA device only; caching the
// highest dynamic shared-memory ceiling already configured per device avoids
// redundant driver calls on repeated launches while still opting in whenever a
// later launch requests a larger dynamic shared-memory size.
class PerDeviceMaxSmem {
 public:
  static constexpr int kMaxDevices = 16;

  template <typename KernelFn>
  cudaError_t Ensure(int device, KernelFn kernel, int smem_bytes) {
    if (smem_bytes <= 0) return cudaSuccess;
    if (device >= 0 && device < kMaxDevices) {
      std::atomic<int>& slot = configured_[static_cast<std::size_t>(device)];
      if (slot.load(std::memory_order_acquire) >= smem_bytes) return cudaSuccess;
      std::lock_guard<std::mutex> lock(mu_);
      if (slot.load(std::memory_order_relaxed) >= smem_bytes) return cudaSuccess;
      const cudaError_t err =
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
      if (err != cudaSuccess) return err;
      slot.store(smem_bytes, std::memory_order_release);
      return cudaSuccess;
    }
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  }

  template <typename KernelFn>
  cudaError_t EnsureCurrentDevice(KernelFn kernel, int smem_bytes) {
    if (smem_bytes <= 0) return cudaSuccess;
    int device = 0;
    const cudaError_t dev_err = cudaGetDevice(&device);
    if (dev_err != cudaSuccess) return dev_err;
    return Ensure(device, kernel, smem_bytes);
  }

 private:
  std::array<std::atomic<int>, kMaxDevices> configured_{};
  std::mutex mu_;
};

}  // namespace llmp::kernels::device

#endif  // LLMP_KERNELS_DEVICE_CUDA_SMEM_CACHE_CUH_
