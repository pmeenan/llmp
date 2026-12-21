// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/cuda/cuda_probe.h"

#include <cuda.h>
#include <dlfcn.h>
#include <link.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "base/report.h"
#include "platform/host_probe.h"
#include "providers/cuda/cuda_facts.h"
#include "providers/device_probe.h"
#include "providers/device_runtime.h"

#ifndef LLMP_CUDA_ARCHITECTURES
#error "the build defines LLMP_CUDA_ARCHITECTURES (src/providers/cuda/CMakeLists.txt)"
#endif

namespace llmp::providers::cuda {
namespace {

std::string ErrorText(CUresult result, const char* call) {
  const char* name = nullptr;
  if (result == CUDA_ERROR_STUB_LIBRARY) {
    // The stub cannot name its own error.
    name = "CUDA_ERROR_STUB_LIBRARY: NVIDIA's link stub was loaded, not the driver";
  } else if (cuGetErrorName(result, &name) != CUDA_SUCCESS || name == nullptr) {
    name = "unknown error";
  }
  return std::format("{} returned {} ({})", call, name, static_cast<int>(result));
}

std::optional<int> Attribute(CUdevice device, CUdevice_attribute attribute) {
  int value = 0;
  if (cuDeviceGetAttribute(&value, attribute, device) != CUDA_SUCCESS) {
    return std::nullopt;
  }
  return value;
}

std::optional<bool> Flag(CUdevice device, CUdevice_attribute attribute) {
  const auto value = Attribute(device, attribute);
  return value ? std::optional<bool>(*value != 0) : std::nullopt;
}

CudaGranularity Granularity(CUmemLocationType type, int id) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = type;
  prop.location.id = id;
  std::size_t minimum = 0;
  std::size_t recommended = 0;
  CUresult result =
      cuMemGetAllocationGranularity(&minimum, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  if (result == CUDA_SUCCESS) {
    result =
        cuMemGetAllocationGranularity(&recommended, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
  }
  CudaGranularity granularity;
  if (result != CUDA_SUCCESS) {
    granularity.error = ErrorText(result, "cuMemGetAllocationGranularity");
  } else {
    granularity.minimum = minimum;
    granularity.recommended = recommended;
  }
  return granularity;
}

CudaDeviceFacts ProbeDevice(int ordinal) {
  CudaDeviceFacts facts;
  facts.ordinal = ordinal;
  CUdevice device = 0;
  if (const CUresult result = cuDeviceGet(&device, ordinal); result != CUDA_SUCCESS) {
    facts.error = ErrorText(result, "cuDeviceGet");
    return facts;
  }
  std::array<char, 256> name{};
  if (const CUresult result =
          cuDeviceGetName(name.data(), static_cast<int>(name.size() - 1), device);
      result != CUDA_SUCCESS) {
    facts.error = ErrorText(result, "cuDeviceGetName");
    return facts;
  }
  facts.name = name.data();
  const auto major = Attribute(device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
  const auto minor = Attribute(device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
  if (!major || !minor) {
    facts.error = "cannot query the compute capability";
    return facts;
  }
  facts.major = *major;
  facts.minor = *minor;
  facts.integrated = Flag(device, CU_DEVICE_ATTRIBUTE_INTEGRATED);
  facts.vmm = Flag(device, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED);
  facts.host_numa_vmm =
      Flag(device, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED);
  facts.gpu_direct_rdma = Flag(device, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED);
  facts.host_numa_id = Attribute(device, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID);
  if (const auto mode = Attribute(device, CU_DEVICE_ATTRIBUTE_COMPUTE_MODE)) {
    switch (*mode) {
      case CU_COMPUTEMODE_DEFAULT:
        facts.compute_mode = CudaComputeMode::kDefault;
        break;
      case CU_COMPUTEMODE_EXCLUSIVE_PROCESS:
        facts.compute_mode = CudaComputeMode::kExclusiveProcess;
        break;
      case CU_COMPUTEMODE_PROHIBITED:
        facts.compute_mode = CudaComputeMode::kProhibited;
        break;
      default:
        facts.compute_mode = CudaComputeMode::kOther;
        break;
    }
  }
  std::size_t bytes = 0;
  if (cuDeviceTotalMem(&bytes, device) == CUDA_SUCCESS) {
    facts.memory_bytes = bytes;
  }
  facts.multiprocessors = Attribute(device, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
  facts.regs_per_sm = Attribute(device, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR);
  facts.shared_mem_per_sm =
      Attribute(device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
  facts.shared_mem_per_block_optin =
      Attribute(device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);
  facts.max_threads_per_sm = Attribute(device, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
  facts.max_blocks_per_sm = Attribute(device, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR);
  if (const auto l2 = Attribute(device, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE); l2 && *l2 > 0) {
    facts.l2_cache_bytes = static_cast<std::uint64_t>(*l2);
  }
  const auto clock_khz = Attribute(device, CU_DEVICE_ATTRIBUTE_CLOCK_RATE);
  const auto mem_clock_khz = Attribute(device, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
  const auto bus_width = Attribute(device, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
  facts.peak_bw_gbps =
      EstimatePeakBandwidthGbps(facts.major, facts.minor, mem_clock_khz.value_or(0),
                                bus_width.value_or(0), facts.integrated.value_or(false));
  const PeakTops tops = EstimatePeakTops(facts.major, facts.minor,
                                         facts.multiprocessors.value_or(0), clock_khz.value_or(0));
  facts.peak_bf16_tops = tops.bf16;
  facts.peak_fp8_tops = tops.fp8;
  facts.peak_int8_tops = tops.int8;
  facts.peak_fp4_tops = tops.fp4;
  CUuuid uuid{};
  if (cuDeviceGetUuid(&uuid, device) == CUDA_SUCCESS) {
    facts.uuid.reserve(32);
    for (const char byte : uuid.bytes) {
      facts.uuid += std::format("{:02x}", static_cast<unsigned char>(byte));
    }
  }
  if (facts.vmm == true) {
    facts.device_local = Granularity(CU_MEM_LOCATION_TYPE_DEVICE, device);
  }
  if (facts.host_numa_vmm == true && facts.host_numa_id && *facts.host_numa_id >= 0) {
    facts.host_numa = Granularity(CU_MEM_LOCATION_TYPE_HOST_NUMA, *facts.host_numa_id);
  }
  return facts;
}

// Where the loader found the driver library this binary links.
std::string LibraryPath() {
  std::string path = "unknown";
  void* handle = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (handle == nullptr) {
    return path;
  }
  link_map* map = nullptr;
  if (::dlinfo(handle, RTLD_DI_LINKMAP, static_cast<void*>(&map)) == 0 && map != nullptr &&
      map->l_name != nullptr && map->l_name[0] != '\0') {
    path = map->l_name;
  }
  (void)::dlclose(handle);  // drops only the reference RTLD_NOLOAD added
  return path;
}

}  // namespace

CudaFacts ProbeCuda(const std::filesystem::path& root) {
  CudaFacts facts;
  facts.built_version = CUDA_VERSION;
  facts.built_architectures = ParseCudaArchitectures(LLMP_CUDA_ARCHITECTURES);
  facts.built_arch_specific_architectures =
      ParseCudaArchSpecificArchitectures(LLMP_CUDA_ARCHITECTURES);
  facts.built_ptx_architectures = ParseCudaPtxArchitectures(LLMP_CUDA_ARCHITECTURES);
  facts.nvidia = platform::FindKernelModule(root, "nvidia");
  facts.nvidia_fs = platform::FindKernelModule(root, "nvidia_fs");
  facts.library = LibraryPath();
  int version = 0;
  if (cuDriverGetVersion(&version) == CUDA_SUCCESS && version > 0) {
    facts.driver_version = version;
  }
  if (const CUresult result = cuInit(0); result != CUDA_SUCCESS) {
    facts.init_error = ErrorText(result, "cuInit");
    return facts;
  }
  int count = 0;
  if (const CUresult result = cuDeviceGetCount(&count); result != CUDA_SUCCESS) {
    facts.init_error = ErrorText(result, "cuDeviceGetCount");
    return facts;
  }
  facts.device_count = count;
  for (int ordinal = 0; ordinal < std::min(count, kMaxProbedDevices); ++ordinal) {
    facts.devices.push_back(ProbeDevice(ordinal));
  }
  return facts;
}

}  // namespace llmp::providers::cuda

namespace llmp::providers {

void DescribeDevices(const std::filesystem::path& root, base::Report& report) {
  cuda::DescribeCuda(cuda::ProbeCuda(root), report);
}

std::string DeviceIdentity(const std::filesystem::path& root) {
  const cuda::CudaFacts facts = cuda::ProbeCuda(root);
  std::string device = "no device";
  for (const cuda::CudaDeviceFacts& d : facts.devices) {
    if (d.ordinal == cuda::kUsedDevice && d.error.empty()) {
      device = std::format("{} sm_{}{}", d.name, d.major, d.minor);
    }
  }
  return std::format("{}, driver {}, CUDA {}", device,
                     facts.nvidia.version.empty() ? "unknown" : facts.nvidia.version,
                     facts.driver_version > 0 ? cuda::CudaVersionText(facts.driver_version)
                                              : std::string("unknown"));
}

std::uint64_t DeviceL2CacheBytes(const std::filesystem::path& root) {
  const cuda::CudaFacts facts = cuda::ProbeCuda(root);
  for (const cuda::CudaDeviceFacts& d : facts.devices) {
    if (d.ordinal == cuda::kUsedDevice && d.error.empty() && d.l2_cache_bytes) {
      return *d.l2_cache_bytes;
    }
  }
  return 0U;
}

namespace {

// Minimal ABI-stable NVML declarations loaded dynamically via dlopen so
// binaries have no hard link dependency on libnvidia-ml.so.1.
using NvmlDevice = void*;
using NvmlReturn = int;
constexpr NvmlReturn kNvmlSuccess = 0;
constexpr int kNvmlClockGraphics = 0;
constexpr int kNvmlClockMem = 2;
constexpr int kNvmlTempGpu = 0;

struct NvmlUtilization {
  unsigned int gpu = 0;
  unsigned int memory = 0;
};

struct NvmlMemory {
  unsigned long long total = 0;
  unsigned long long free = 0;
  unsigned long long used = 0;
};

template <typename Fn>
Fn LoadSym(void* handle, const char* symbol) {
  void* raw = ::dlsym(handle, symbol);
  Fn fn = nullptr;
  if (raw != nullptr) {
    std::memcpy(&fn, &raw, sizeof(fn));
  }
  return fn;
}

struct NvmlApi {
  void* handle = nullptr;
  NvmlReturn (*init)() = nullptr;
  NvmlReturn (*shutdown)() = nullptr;
  NvmlReturn (*device_get_count)(unsigned int*) = nullptr;
  NvmlReturn (*device_get_handle)(unsigned int, NvmlDevice*) = nullptr;
  NvmlReturn (*device_get_name)(NvmlDevice, char*, unsigned int) = nullptr;
  NvmlReturn (*device_get_utilization)(NvmlDevice, NvmlUtilization*) = nullptr;
  NvmlReturn (*device_get_clock)(NvmlDevice, int, unsigned int*) = nullptr;
  NvmlReturn (*device_get_power)(NvmlDevice, unsigned int*) = nullptr;
  NvmlReturn (*device_get_power_limit)(NvmlDevice, unsigned int*) = nullptr;
  NvmlReturn (*device_get_temp)(NvmlDevice, int, unsigned int*) = nullptr;
  NvmlReturn (*device_get_mem)(NvmlDevice, NvmlMemory*) = nullptr;
  bool initialized = false;

  NvmlApi() {
    handle = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (handle == nullptr) {
      return;
    }
    init = LoadSym<decltype(init)>(handle, "nvmlInit_v2");
    shutdown = LoadSym<decltype(shutdown)>(handle, "nvmlShutdown");
    device_get_count = LoadSym<decltype(device_get_count)>(handle, "nvmlDeviceGetCount_v2");
    device_get_handle =
        LoadSym<decltype(device_get_handle)>(handle, "nvmlDeviceGetHandleByIndex_v2");
    device_get_name = LoadSym<decltype(device_get_name)>(handle, "nvmlDeviceGetName");
    device_get_utilization =
        LoadSym<decltype(device_get_utilization)>(handle, "nvmlDeviceGetUtilizationRates");
    device_get_clock = LoadSym<decltype(device_get_clock)>(handle, "nvmlDeviceGetClockInfo");
    device_get_power = LoadSym<decltype(device_get_power)>(handle, "nvmlDeviceGetPowerUsage");
    device_get_power_limit =
        LoadSym<decltype(device_get_power_limit)>(handle, "nvmlDeviceGetPowerManagementLimit");
    device_get_temp = LoadSym<decltype(device_get_temp)>(handle, "nvmlDeviceGetTemperature");
    device_get_mem = LoadSym<decltype(device_get_mem)>(handle, "nvmlDeviceGetMemoryInfo");
    if (init != nullptr && shutdown != nullptr && device_get_count != nullptr &&
        device_get_handle != nullptr) {
      initialized = (init() == kNvmlSuccess);
    }
  }

  NvmlApi(const NvmlApi&) = delete;
  NvmlApi& operator=(const NvmlApi&) = delete;

  ~NvmlApi() {
    if (initialized && shutdown != nullptr) {
      (void)shutdown();
    }
    if (handle != nullptr) {
      (void)::dlclose(handle);
    }
  }
};

}  // namespace

std::vector<DeviceTelemetry> ProbeDeviceTelemetry() {
  NvmlApi nvml;
  if (!nvml.initialized) {
    return {};
  }
  unsigned int count = 0;
  if (nvml.device_get_count(&count) != kNvmlSuccess || count == 0) {
    return {};
  }
  const unsigned int clamped = std::min(count, static_cast<unsigned int>(cuda::kMaxProbedDevices));
  const bool cuda_ok = (cuInit(0) == CUDA_SUCCESS);

  std::vector<DeviceTelemetry> out;
  out.reserve(clamped);
  for (unsigned int i = 0; i < clamped; ++i) {
    NvmlDevice dev = nullptr;
    if (nvml.device_get_handle(i, &dev) != kNvmlSuccess || dev == nullptr) {
      continue;
    }
    DeviceTelemetry t;
    t.device_index = i;
    if (nvml.device_get_name != nullptr) {
      std::array<char, 256> name{};
      if (nvml.device_get_name(dev, name.data(), static_cast<unsigned int>(name.size() - 1)) ==
          kNvmlSuccess) {
        t.name = name.data();
      }
    }
    if (nvml.device_get_utilization != nullptr) {
      NvmlUtilization util{};
      if (nvml.device_get_utilization(dev, &util) == kNvmlSuccess) {
        t.gpu_utilization_pct = static_cast<double>(util.gpu);
        t.mem_utilization_pct = static_cast<double>(util.memory);
      }
    }
    if (nvml.device_get_clock != nullptr) {
      unsigned int mhz = 0;
      if (nvml.device_get_clock(dev, kNvmlClockGraphics, &mhz) == kNvmlSuccess) {
        t.graphics_clock_mhz = static_cast<std::uint32_t>(mhz);
      }
      mhz = 0;
      if (nvml.device_get_clock(dev, kNvmlClockMem, &mhz) == kNvmlSuccess) {
        t.mem_clock_mhz = static_cast<std::uint32_t>(mhz);
      }
    }
    if (nvml.device_get_power != nullptr) {
      unsigned int mw = 0;
      if (nvml.device_get_power(dev, &mw) == kNvmlSuccess) {
        t.power_watts = static_cast<double>(mw) / 1000.0;
      }
    }
    if (nvml.device_get_power_limit != nullptr) {
      unsigned int mw = 0;
      if (nvml.device_get_power_limit(dev, &mw) == kNvmlSuccess) {
        t.power_limit_watts = static_cast<double>(mw) / 1000.0;
      }
    }
    if (nvml.device_get_temp != nullptr) {
      unsigned int temp_c = 0;
      if (nvml.device_get_temp(dev, kNvmlTempGpu, &temp_c) == kNvmlSuccess) {
        t.temperature_c = static_cast<std::int32_t>(temp_c);
      }
    }
    if (nvml.device_get_mem != nullptr) {
      NvmlMemory mem{};
      if (nvml.device_get_mem(dev, &mem) == kNvmlSuccess) {
        t.mem_total_bytes = static_cast<std::uint64_t>(mem.total);
        t.mem_used_bytes = static_cast<std::uint64_t>(mem.used);
      }
    }
    if (cuda_ok) {
      CUdevice cu_dev = 0;
      if (cuDeviceGet(&cu_dev, static_cast<int>(i)) == CUDA_SUCCESS) {
        int integrated = 0;
        if (cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, cu_dev) ==
            CUDA_SUCCESS) {
          t.unified_memory = (integrated != 0);
        }
      }
    }
    out.push_back(std::move(t));
  }
  return out;
}

}  // namespace llmp::providers
