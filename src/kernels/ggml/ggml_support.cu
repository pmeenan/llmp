// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Llmpalooza's definitions of the ggml-cuda.cu symbols that GGML's CUDA
// operation launchers use (D-053; docs/backend-proof.md#ggml-llamacpp-b29c606e2).
// Llmpalooza does not compile ggml-cuda.cu, GGML's CUDA backend runtime; these
// are adapted from it at llama.cpp b29c606e2:
//
// - ggml_cuda_error records the first failure on this thread for the launch
//   context (launch.h) and returns, where upstream aborts. The build's
//   GGML_LLMP drops its [[noreturn]] (third_party/patches/ggml/).
// - ggml_cuda_set_device and ggml_cuda_get_device are upstream's, with no
//   virtual devices, and get_device returns device 0 after a failure
//   instead of an uninitialized value.
// - ggml_cuda_info reports upstream's device properties without upstream's
//   side effects: no process-wide scheduling flag (upstream sets
//   cudaDeviceScheduleSpin on compute capability 12.1), no peer access, no
//   environment and no logging.
// - ggml_cuda_kernel_can_use_pdl is upstream's (ggml-cuda.cu at llama.cpp
//   b12318) without its GGML_CUDA_PDL environment switch: launch attributes
//   are fixed by the build (third_party/patches/ggml/0001). A kernel may use
//   PDL when its loaded PTX is 9.0 or newer, cached per device and kernel.
// - The launch context's constructor is upstream's (defined out of line in
//   ggml-cuda.cu since llama.cpp b12318).
// - The launch context's destructor destroys nothing, since llmpalooza lends
//   its stream and pool and takes them back first; new_pool_for_device is
//   fatal, since llmpalooza always lends a pool.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "base/check.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/ggml_support.h"
// GGML's CUDA definitions, with the driver and runtime headers.
#include "common.cuh"
// ggml_cuda_stream_context, which the launch context holds by pointer.
#include "graph.cuh"

// Upstream b13581 added std::unique_ptr<ggml_cuda_internal_async> to
// ggml_backend_cuda_context; llmpalooza never runs GGML's internal async
// cache-fill/host-call scheduler, so an empty definition satisfies unique_ptr.
struct ggml_cuda_internal_async {};

namespace {

// The first CUDA failure a launcher recorded on this thread and not yet
// taken. Launches run on the thread that runs their job: the device
// submission lane (D-048), or a driver's direct step (engine/paged_node.h).
thread_local std::optional<std::string> recorded_error;

ggml_cuda_device_info DeviceInfo() {
  // Only the read's own failures void the table. An error already pending
  // on this thread is put back first, and a failure of the read is
  // appended to it.
  std::optional<std::string> pending = std::exchange(recorded_error, std::nullopt);
  ggml_cuda_device_info info = {};
  CUDA_CHECK(cudaGetDeviceCount(&info.physical_device_count));
  info.physical_device_count = std::clamp(info.physical_device_count, 0, GGML_CUDA_MAX_DEVICES);
  info.device_count = info.physical_device_count;
  for (int id = 0; id < info.device_count; ++id) {
    ggml_cuda_device_info::cuda_device_info& device = info.devices[id];
    device.physical_device = id;
    device.physical_share_count = 1;
    device.virtual_index = 0;

    int vmm = 0;
    CUdevice handle = 0;
    CU_CHECK(cuDeviceGet(&handle, id));
    CU_CHECK(cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                  handle));
    if (vmm != 0) {
      CUmemAllocationProp prop = {};
      prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      prop.location.id = id;
      CU_CHECK(cuMemGetAllocationGranularity(&device.vmm_granularity, &prop,
                                             CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    }
    device.vmm = vmm != 0;

    cudaDeviceProp prop = {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
    device.total_vram = prop.totalGlobalMem;
    info.default_tensor_split[static_cast<std::size_t>(id)] = 0.0f;
    device.integrated = false;  // as upstream, which disables it (llama.cpp #15034)
    device.nsm = prop.multiProcessorCount;
    device.smpb = prop.sharedMemPerBlock;
    device.warp_size = prop.warpSize;
    int cooperative = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, id));
    device.supports_cooperative_launch = cooperative != 0;
    device.smpbo = prop.sharedMemPerBlockOptin;
    device.cc = (100 * prop.major) + (10 * prop.minor);
  }
  if (recorded_error) {
    // A partly read table is no table: every Create refuses, and the first
    // reports the recorded failure.
    info.physical_device_count = 0;
    info.device_count = 0;
  }
  if (pending) {
    // Report both: the earlier error, and what voided the table.
    recorded_error = recorded_error
                         ? *pending + "; then reading the device table: " + *recorded_error
                         : *pending;
  }
  return info;
}

}  // namespace

void ggml_cuda_error(const char* stmt, const char* func, const char* file, int line,
                     const char* msg) {
  if (!recorded_error) {
    recorded_error = std::string(msg) + " (" + stmt + " in " + func + " at " + file + ":" +
                     std::to_string(line) + ")";
  }
}

void ggml_cuda_set_device(int device) {
  int current = -1;
  CUDA_CHECK(cudaGetDevice(&current));
  if (device == current) {
    return;
  }
  CUDA_CHECK(cudaSetDevice(device));
}

int ggml_cuda_get_device() {
  int id = 0;
  CUDA_CHECK(cudaGetDevice(&id));
  return id;
}

// Read once per process, as upstream does: a failure here (reported to the
// first LaunchContext::Create) leaves no device until the process restarts.
const ggml_cuda_device_info& ggml_cuda_info() {
  static const ggml_cuda_device_info info = DeviceInfo();
  return info;
}

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void* kernel) {
  static std::mutex cache_mutex;
  static std::map<std::pair<int, const void*>, bool> cache;
  const std::pair<int, const void*> key{ggml_cuda_get_device(), kernel};
  const std::lock_guard<std::mutex> lock(cache_mutex);
  if (const auto it = cache.find(key); it != cache.end()) {
    return it->second;
  }
  // PDL device-side primitives are emitted only for PTX 9.0 or newer: a
  // kernel forward-JIT'ed from older PTX must not opt into PDL.
  const bool can_use_pdl = ggml_cuda_kernel_attributes(kernel).ptxVersion >= 90;
  cache.emplace(key, can_use_pdl);
  return can_use_pdl;
}
#endif  // defined(GGML_CUDA_USE_PDL)

ggml_backend_cuda_context::ggml_backend_cuda_context(int device)
    : device(device),
      name(GGML_CUDA_NAME + std::to_string(device)),
      concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
  // Whatever GGML created itself would be a hidden allocation (D-053).
  llmp::base::Check(copy_event == nullptr, "GGML created no copy event");
  for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
    for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
      llmp::base::Check(streams[i][j] == nullptr && cublas_handles[i][j] == nullptr &&
                            cublas_workspaces[i][j] == nullptr && pools[i][j] == nullptr,
                        "the launch context took back what it lent GGML");
    }
  }
}

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(
    ggml_backend_cuda_context&, int, int) {
  llmp::base::Fatal("a GGML launcher asked for a pool the launch context did not lend");
}

namespace llmp::kernels::ggml::internal {

std::optional<std::string> TakeCudaError() { return std::exchange(recorded_error, std::nullopt); }

bool IntegratedBlockScaledDevice(int device) {
  // Read once, as the table is; an unreadable attribute is "not integrated".
  static const std::array<bool, GGML_CUDA_MAX_DEVICES> integrated = [] {
    std::array<bool, GGML_CUDA_MAX_DEVICES> out{};
    const int count = ggml_cuda_info().device_count;
    for (int id = 0; id < count; ++id) {
      int value = 0;
      if (cudaDeviceGetAttribute(&value, cudaDevAttrIntegrated, id) != cudaSuccess) {
        (void)cudaGetLastError();
        value = 0;
      }
      out[static_cast<std::size_t>(id)] = value != 0;
    }
    return out;
  }();
  const auto& info = ggml_cuda_info();
  if (device < 0 || device >= info.device_count) return false;
  return IntegratedBlockScaledProfile(static_cast<std::uint32_t>(info.devices[device].cc / 10),
                                      integrated[static_cast<std::size_t>(device)]);
}

bool CudaErrorPending() { return recorded_error.has_value(); }

cublasContext* CublasHandleOf(ggml_backend_cuda_context& context) {
  if (context.cublas_handles[context.device][context.curr_stream_no] == nullptr) {
    return nullptr;
  }
  return context.cublas_handle();
}

bool HoldsCublasWorkspace(const ggml_backend_cuda_context& context) {
  for (const auto& per_device : context.cublas_workspaces) {
    for (const void* workspace : per_device) {
      if (workspace != nullptr) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace llmp::kernels::ggml::internal

bool ggml_llmp_measured_profile(int device) {
  return llmp::kernels::ggml::internal::IntegratedBlockScaledDevice(device);
}

// Llmpalooza owns its own fusion and never compiles GGML's fusion.cu; returning
// nullptr makes mmvq.cu take its normal local Q8_1 quantization path.
const void* ggml_cuda_convert_lookup(const ggml_backend_cuda_context& /*ctx*/,
                                     const ggml_tensor* /*src1*/, ggml_type /*type*/) {
  return nullptr;
}
