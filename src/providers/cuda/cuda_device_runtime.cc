// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The device runtime (providers/device_runtime.h) over the CUDA runtime
// API, one call for one call: the engine's calls moved here unchanged, so
// what reaches the driver is what the engine called before.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <mutex>
#include <utility>
#include <vector>

#include "providers/cuda/cuda_device_execution.h"
#include "providers/cuda/cuda_device_memory.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"
#include "providers/device_runtime.h"

namespace llmp::providers {
namespace {

static_assert(cudaSuccess == 0, "DeviceStatus takes 0 as success");

struct PinnedHostRange {
  std::uintptr_t base = 0;
  std::size_t bytes = 0;
};

struct PinnedHostRegistry {
  std::mutex mutex;
  std::vector<PinnedHostRange> ranges;
};

PinnedHostRegistry& PinnedRegistry() {
  static auto* registry = new PinnedHostRegistry();
  return *registry;
}

void RegisterPinnedRange(void* ptr, std::size_t bytes) {
  if (ptr == nullptr || bytes == 0) return;
  auto& reg = PinnedRegistry();
  const std::scoped_lock lock(reg.mutex);
  reg.ranges.push_back(
      PinnedHostRange{.base = reinterpret_cast<std::uintptr_t>(ptr), .bytes = bytes});
}

void UnregisterPinnedRange(void* ptr) {
  if (ptr == nullptr) return;
  auto& reg = PinnedRegistry();
  const std::scoped_lock lock(reg.mutex);
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  std::erase_if(reg.ranges, [addr](const PinnedHostRange& r) { return r.base == addr; });
}

bool IsPinnedRange(const void* ptr, std::size_t bytes) {
  if (ptr == nullptr || bytes == 0) return false;
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  std::uintptr_t end = 0;
  if (__builtin_add_overflow(addr, bytes, &end)) return false;
  auto& reg = PinnedRegistry();
  const std::scoped_lock lock(reg.mutex);
  return std::ranges::any_of(reg.ranges, [addr, end](const PinnedHostRange& r) {
    return addr >= r.base && end <= r.base + r.bytes;
  });
}

cudaStream_t Native(NativeStream stream) { return static_cast<cudaStream_t>(stream.handle); }

DeviceStatus Status(cudaError_t result) { return DeviceStatus(static_cast<int>(result)); }

std::unexpected<DeviceStatus> Failed(cudaError_t result) { return std::unexpected(Status(result)); }

constexpr cudaMemcpyKind Kind(CopyKind kind) {
  switch (kind) {
    case CopyKind::kHostToDevice:
      return cudaMemcpyHostToDevice;
    case CopyKind::kDeviceToHost:
      return cudaMemcpyDeviceToHost;
    case CopyKind::kDeviceToDevice:
      return cudaMemcpyDeviceToDevice;
  }
  return cudaMemcpyDefault;
}

}  // namespace

const char* DeviceStatus::text() const {
  return cudaGetErrorString(static_cast<cudaError_t>(code_));
}

std::expected<Device, Failure> OpenDevice(int ordinal, DeviceSettings settings) {
  if (!GuardBlockingDriverCall().ok()) {
    return std::unexpected(
        Failure{.error = ProviderError::kFailed, .detail = "OpenDevice in submit region"});
  }
  cudaError_t context = cudaSetDevice(ordinal);
  if (context == cudaSuccess) context = cudaFree(nullptr);
  if (context != cudaSuccess) {
    // The error names why (out of memory beside other processes, no device).
    return std::unexpected(Failure{.error = ProviderError::kFailed,
                                   .detail = std::format("CUDA device {} has no context: {}",
                                                         ordinal, cudaGetErrorName(context))});
  }
  auto memory = cuda::OpenDeviceMemory(ordinal);
  if (!memory) {
    return std::unexpected(Failure{.error = memory.error().error,
                                   .detail = "OpenDeviceMemory: " + memory.error().detail});
  }
  auto execution = cuda::OpenDeviceExecution(
      ordinal, {.events_ahead = settings.fences_ahead, .events_kept = settings.fences_kept});
  if (!execution) {
    return std::unexpected(Failure{.error = execution.error().error,
                                   .detail = "OpenDeviceExecution: " + execution.error().detail});
  }
  return Device{.memory = std::move(*memory), .execution = std::move(*execution)};
}

std::expected<DeviceFacts, DeviceStatus> QueryDeviceFacts(int ordinal) {
  int major = 0;
  int minor = 0;
  if (const cudaError_t r =
          cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ordinal);
      r != cudaSuccess) {
    return Failed(r);
  }
  if (const cudaError_t r =
          cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, ordinal);
      r != cudaSuccess) {
    return Failed(r);
  }
  cudaDeviceProp properties{};
  if (const auto r = cudaGetDeviceProperties(&properties, ordinal); r != cudaSuccess)
    return Failed(r);
  DeviceFacts facts;
  facts.architecture = static_cast<std::uint32_t>((100 * major) + (10 * minor));
  facts.multiprocessors = properties.multiProcessorCount;
  facts.regs_per_sm = properties.regsPerMultiprocessor;
  facts.shared_mem_per_sm = static_cast<int>(properties.sharedMemPerMultiprocessor);
  facts.shared_mem_per_block_optin = static_cast<int>(properties.sharedMemPerBlockOptin);
  facts.max_threads_per_sm = properties.maxThreadsPerMultiProcessor;
  facts.max_blocks_per_sm = properties.maxBlocksPerMultiProcessor;
  facts.l2_cache_bytes =
      properties.l2CacheSize > 0 ? static_cast<std::uint64_t>(properties.l2CacheSize) : 0;
  facts.unified = properties.integrated != 0;
  int clock_khz = 0;
  if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, ordinal) != cudaSuccess) {
    clock_khz = 0;
    (void)cudaGetLastError();
  }
  int mem_clock_khz = 0;
  if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, ordinal) != cudaSuccess) {
    mem_clock_khz = 0;
    (void)cudaGetLastError();
  }
  facts.peak_bw_gbps = EstimatePeakBandwidthGbps(major, minor, mem_clock_khz,
                                                 properties.memoryBusWidth, facts.unified);
  facts.peak_tops = EstimatePeakTops(major, minor, facts.multiprocessors, clock_khz);
  std::copy_n(properties.name, facts.name.size(), facts.name.begin());
  facts.name.back() = '\0';
  {
    std::string hex;
    hex.reserve(32);
    for (const char byte : properties.uuid.bytes) {
      hex += std::format("{:02x}", static_cast<unsigned char>(byte));
    }
    const std::size_t n = std::min(hex.size(), facts.uuid.size() - 1);
    std::copy_n(hex.data(), n, facts.uuid.begin());
    facts.uuid[n] = '\0';
  }
  // Instruction families of the queried compute capability. Physical support
  // is independent of whether this build contains SASS for that device.
  const int arch = (major * 10) + minor;
  facts.f16_mma = arch >= 80;
  facts.bf16_mma = arch >= 80;
  facts.int8_mma = arch >= 75;
  facts.fp8_mma = arch >= 89;
  facts.fp4_mma = arch >= 100;
  facts.block_scaled_mma = facts.fp4_mma;
  facts.clusters = arch >= 90;
  facts.pdl = arch >= 90;
  facts.tma = arch >= 90;
  facts.dp4a = arch >= 70;
  return facts;
}

namespace {

struct KernelFactsKey {
  int device = 0;
  const void* func = nullptr;
  int block_size = 0;
  std::size_t dynamic_smem = 0;
  bool operator==(const KernelFactsKey&) const = default;
};

struct KernelFactsCache {
  std::mutex mutex;
  std::vector<std::pair<KernelFactsKey, KernelResourceFacts>> entries;
};

KernelFactsCache& ResourceFactsCache() {
  static auto* cache = new KernelFactsCache();
  return *cache;
}

}  // namespace

std::expected<KernelResourceFacts, DeviceStatus> QueryKernelResourceFacts(
    const void* func, int block_size, std::size_t dynamic_smem_bytes, int device_ordinal) {
  if (func == nullptr || block_size <= 0 || device_ordinal < 0) {
    return Failed(cudaErrorInvalidValue);
  }
  const KernelFactsKey key{
      .device = device_ordinal,
      .func = func,
      .block_size = block_size,
      .dynamic_smem = dynamic_smem_bytes,
  };
  auto& cache = ResourceFactsCache();
  {
    const std::scoped_lock lock(cache.mutex);
    for (const auto& [k, v] : cache.entries) {
      if (k == key) return v;
    }
  }
  int prev_device = -1;
  bool switched_device = false;
  if (cudaGetDevice(&prev_device) != cudaSuccess) {
    prev_device = -1;
    (void)cudaGetLastError();
  }
  if (prev_device != device_ordinal) {
    if (const cudaError_t r = cudaSetDevice(device_ordinal); r != cudaSuccess) {
      return Failed(r);
    }
    switched_device = true;
  }
  struct DeviceRestoreGuard {
    int prev = -1;
    bool active = false;
    ~DeviceRestoreGuard() {
      if (active && prev >= 0) {
        (void)cudaSetDevice(prev);
      }
    }
  } device_guard{prev_device, switched_device};
  cudaFuncAttributes attr{};
  if (const cudaError_t r = cudaFuncGetAttributes(&attr, func); r != cudaSuccess) {
    return Failed(r);
  }
  int active_blocks = 0;
  if (const cudaError_t r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active_blocks, func, block_size, dynamic_smem_bytes);
      r != cudaSuccess) {
    return Failed(r);
  }
  int sm_count = 0;
  if (const cudaError_t r =
          cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_ordinal);
      r != cudaSuccess) {
    return Failed(r);
  }
  const KernelResourceFacts facts{
      .num_regs = attr.numRegs,
      .static_smem = attr.sharedSizeBytes,
      .local_spill_bytes = attr.localSizeBytes,
      .active_blocks_per_sm = active_blocks,
      .wave_blocks = active_blocks * sm_count,
  };
  {
    const std::scoped_lock lock(cache.mutex);
    for (const auto& [k, v] : cache.entries) {
      if (k == key) return v;
    }
    cache.entries.emplace_back(key, facts);
  }
  return facts;
}

std::expected<DeviceMemoryInfo, DeviceStatus> QueryDeviceMemory() {
  if (const DeviceStatus guard = GuardBlockingDriverCall(); !guard.ok()) {
    return std::unexpected(guard);
  }
  DeviceMemoryInfo info;
  if (const cudaError_t r = cudaMemGetInfo(&info.free, &info.total); r != cudaSuccess) {
    return Failed(r);
  }
  return info;
}

DeviceStatus CopyAsync(NativeStream stream, void* to, const void* from, std::size_t bytes,
                       CopyKind kind) {
  if (InSubmitRegion() && bytes > 0 &&
      (kind == CopyKind::kHostToDevice || kind == CopyKind::kDeviceToHost)) {
    const void* host_ptr = kind == CopyKind::kHostToDevice ? from : to;
    if (!IsPinnedRange(host_ptr, bytes)) {
      cudaPointerAttributes attr{};
      const cudaError_t attr_res = cudaPointerGetAttributes(&attr, host_ptr);
      if (attr_res != cudaSuccess) {
        (void)cudaGetLastError();
      }
      if (attr_res != cudaSuccess || attr.type == cudaMemoryTypeUnregistered) {
        return GuardBlockingDriverCall();
      }
    }
  }
  return Status(cudaMemcpyAsync(to, from, bytes, Kind(kind), Native(stream)));
}

DeviceStatus FillAsync(NativeStream stream, void* to, std::uint8_t value, std::size_t bytes) {
  return Status(cudaMemsetAsync(to, value, bytes, Native(stream)));
}

DeviceStatus TakeLastError() { return Status(cudaGetLastError()); }

DeviceStatus PeekLastError() { return Status(cudaPeekAtLastError()); }

std::expected<TimingMark, DeviceStatus> CreateTimingMark() {
  if (const DeviceStatus guard = GuardBlockingDriverCall(); !guard.ok()) {
    return std::unexpected(guard);
  }
  cudaEvent_t event = nullptr;
  if (const cudaError_t r = cudaEventCreate(&event); r != cudaSuccess) {
    return Failed(r);
  }
  return TimingMark{.handle = event};
}

DeviceStatus RecordTimingMark(TimingMark mark, NativeStream stream) {
  return Status(cudaEventRecord(static_cast<cudaEvent_t>(mark.handle), Native(stream)));
}

std::expected<float, DeviceStatus> ElapsedMilliseconds(TimingMark begin, TimingMark end) {
  float ms = 0;
  if (const cudaError_t r = cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(begin.handle),
                                                 static_cast<cudaEvent_t>(end.handle));
      r != cudaSuccess) {
    return Failed(r);
  }
  return ms;
}

void DestroyTimingMark(TimingMark mark) {
  if (mark.handle != nullptr) {
    (void)GuardBlockingDriverCall();
    (void)cudaEventDestroy(static_cast<cudaEvent_t>(mark.handle));
  }
}

void RecordedWork::Reset() {
  if (executable_ != nullptr) {
    (void)GuardBlockingDriverCall();
    (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(executable_));
    executable_ = nullptr;
  }
  if (recording_ != nullptr) {
    (void)GuardBlockingDriverCall();
    (void)cudaGraphDestroy(static_cast<cudaGraph_t>(recording_));
    recording_ = nullptr;
  }
}

DeviceStatus BeginRecording(NativeStream stream) {
  return Status(cudaStreamBeginCapture(Native(stream), cudaStreamCaptureModeThreadLocal));
}

std::expected<RecordedWork, DeviceStatus> EndRecording(NativeStream stream) {
  cudaGraph_t graph = nullptr;
  if (const cudaError_t r = cudaStreamEndCapture(Native(stream), &graph); r != cudaSuccess) {
    if (graph != nullptr) {
      (void)cudaGraphDestroy(graph);
    }
    return Failed(r);
  }
  cudaGraphExec_t executable = nullptr;
  if (const cudaError_t r = cudaGraphInstantiate(&executable, graph, 0); r != cudaSuccess) {
    (void)cudaGraphDestroy(graph);
    return Failed(r);
  }
  return RecordedWork(graph, executable);
}

DeviceStatus Replay(const RecordedWork& work, NativeStream stream) {
  return Status(cudaGraphLaunch(static_cast<cudaGraphExec_t>(work.executable()), Native(stream)));
}

std::expected<void*, DeviceStatus> AllocatePinned(std::size_t bytes) {
  if (const DeviceStatus guard = GuardBlockingDriverCall(); !guard.ok()) {
    return std::unexpected(guard);
  }
  void* pointer = nullptr;
  if (const cudaError_t r = cudaMallocHost(&pointer, bytes); r != cudaSuccess) {
    return Failed(r);
  }
  RegisterPinnedRange(pointer, bytes);
  return pointer;
}

std::expected<std::uint64_t, DeviceStatus> PinnedDeviceAddress(void* pointer) {
  if (pointer == nullptr) {
    return Failed(cudaErrorInvalidValue);
  }
  void* dev_ptr = nullptr;
  if (const cudaError_t r = cudaHostGetDevicePointer(&dev_ptr, pointer, 0); r != cudaSuccess) {
    return Failed(r);
  }
  return reinterpret_cast<std::uint64_t>(dev_ptr);
}

void FreePinned(void* pointer) {
  if (pointer != nullptr) {
    UnregisterPinnedRange(pointer);
    (void)GuardBlockingDriverCall();
    (void)cudaFreeHost(pointer);
  }
}

}  // namespace llmp::providers
