// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "kernels/ggml/l2_prefetch.h"
#include "kernels/ggml/launch.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kMaxDevices = PerDeviceOnce::kDevices;
constexpr unsigned int kPrefetchGrid = 2;
constexpr unsigned int kPrefetchBlock = 256;
constexpr std::size_t kCacheLineBytes = 128;

// Tiny 2-CTA L2 prefetcher: issues non-faulting L2 cache-line prefetches at
// 128 B stride with zero global loads/stores and zero PDL wait/trigger.
__global__ void __launch_bounds__(kPrefetchBlock)
    L2PrefetchKernel(const std::byte* base, std::size_t bytes) {
  const std::size_t tid =
      (static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x)) +
      static_cast<std::size_t>(threadIdx.x);
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x) * kCacheLineBytes;
  for (std::size_t offset = tid * kCacheLineBytes; offset < bytes; offset += stride) {
    const std::byte* ptr = base + offset;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
  }
}

struct SideStreamEntry {
  const LaunchContext* owner = nullptr;
  int device = -1;
  cudaStream_t stream = nullptr;
  cudaEvent_t fork_event = nullptr;
  cudaEvent_t join_event = nullptr;
};

std::mutex& RegistryMutex() {
  static std::mutex mutex;
  return mutex;
}

std::vector<SideStreamEntry>& RegistryEntries() {
  static std::vector<SideStreamEntry> entries;
  return entries;
}

std::atomic<std::uint64_t> g_fork_count{0};

std::unexpected<KernelFailure> CudaFailure(const char* what, cudaError_t error) {
  return std::unexpected(KernelFailure{.error = KernelError::kUnknown,
                                       .detail = std::string(what) + cudaGetErrorString(error)});
}

}  // namespace

namespace {
struct PrefetchFacts {
  std::uint64_t bytes = 0;
  bool unified = false;
};

PrefetchFacts CachedPrefetchFacts(int device) {
  static std::array<std::once_flag, kMaxDevices> once;
  static std::array<PrefetchFacts, kMaxDevices> cached{};
  if (device < 0 || device >= kMaxDevices) {
    return {};
  }
  std::call_once(once[static_cast<std::size_t>(device)], [device] {
    const auto facts = providers::QueryDeviceFacts(device);
    if (facts) cached[static_cast<std::size_t>(device)] = {facts->l2_cache_bytes, facts->unified};
  });
  return cached[static_cast<std::size_t>(device)];
}

}  // namespace

std::uint64_t QueryL2PrefetchCacheBytes(int device) { return CachedPrefetchFacts(device).bytes; }

bool L2PrefetchDeviceEligible(int device) {
  const auto facts = CachedPrefetchFacts(device);
  return L2PrefetchBudget(facts.bytes, facts.unified) != 0;
}

std::uint64_t L2PrefetchMaxWeightBytes(int device) {
  const auto facts = CachedPrefetchFacts(device);
  return L2PrefetchBudget(facts.bytes, facts.unified);
}

void EnsureL2PrefetchSideStream(const LaunchContext* owner, int device) {
  if (owner == nullptr || !L2PrefetchDeviceEligible(device)) {
    return;
  }
  {
    const std::scoped_lock lock(RegistryMutex());
    const auto& entries = RegistryEntries();
    if (std::ranges::any_of(entries,
                            [owner](const SideStreamEntry& e) { return e.owner == owner; })) {
      return;
    }
  }
  if (!providers::GuardBlockingDriverCall().ok()) {
    return;
  }
  cudaStream_t side_stream = nullptr;
  cudaEvent_t fork_event = nullptr;
  cudaEvent_t join_event = nullptr;
  if (cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking) != cudaSuccess ||
      cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&join_event, cudaEventDisableTiming) != cudaSuccess) {
    (void)cudaGetLastError();
    if (join_event != nullptr) (void)cudaEventDestroy(join_event);
    if (fork_event != nullptr) (void)cudaEventDestroy(fork_event);
    if (side_stream != nullptr) (void)cudaStreamDestroy(side_stream);
    return;
  }
  const std::scoped_lock lock(RegistryMutex());
  auto& entries = RegistryEntries();
  if (std::ranges::any_of(entries,
                          [owner](const SideStreamEntry& e) { return e.owner == owner; })) {
    (void)cudaEventDestroy(join_event);
    (void)cudaEventDestroy(fork_event);
    (void)cudaStreamDestroy(side_stream);
    return;
  }
  entries.push_back(SideStreamEntry{
      .owner = owner,
      .device = device,
      .stream = side_stream,
      .fork_event = fork_event,
      .join_event = join_event,
  });
}

void ReleaseL2PrefetchSideStream(const LaunchContext* owner) {
  if (owner == nullptr) {
    return;
  }
  SideStreamEntry removed{};
  {
    const std::scoped_lock lock(RegistryMutex());
    auto& entries = RegistryEntries();
    const auto it = std::ranges::find_if(
        entries, [owner](const SideStreamEntry& e) { return e.owner == owner; });
    if (it == entries.end()) {
      return;
    }
    removed = *it;
    entries.erase(it);
  }
  if (removed.join_event != nullptr) (void)cudaEventDestroy(removed.join_event);
  if (removed.fork_event != nullptr) (void)cudaEventDestroy(removed.fork_event);
  if (removed.stream != nullptr) (void)cudaStreamDestroy(removed.stream);
}

std::expected<void, KernelFailure> LaunchL2PrefetchKernel(void* stream, const void* base,
                                                          std::size_t bytes) {
  if (base == nullptr || bytes == 0) {
    return {};
  }
  auto* const cuda_stream = static_cast<cudaStream_t>(stream);
  L2PrefetchKernel<<<kPrefetchGrid, kPrefetchBlock, 0, cuda_stream>>>(
      static_cast<const std::byte*>(base), bytes);
  if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
    return CudaFailure("L2PrefetchKernel launch: ", error);
  }
  return {};
}

std::expected<bool, KernelFailure> ForkL2Prefetch(const LaunchContext& launch,
                                                  std::span<const L2PrefetchSpan> spans) {
  if (spans.empty() || !L2PrefetchDeviceEligible(launch.device())) {
    return false;
  }
  const bool has_valid = std::ranges::any_of(
      spans, [](const L2PrefetchSpan& s) { return s.data != nullptr && s.bytes > 0; });
  if (!has_valid) {
    return false;
  }
  SideStreamEntry entry{};
  {
    const std::scoped_lock lock(RegistryMutex());
    const auto& entries = RegistryEntries();
    const auto it = std::ranges::find_if(
        entries, [&launch](const SideStreamEntry& e) { return e.owner == &launch; });
    if (it == entries.end()) {
      return false;
    }
    entry = *it;
  }
  auto* const main_stream = static_cast<cudaStream_t>(launch.native_stream().handle);
  if (const cudaError_t error = cudaEventRecord(entry.fork_event, main_stream);
      error != cudaSuccess) {
    (void)cudaGetLastError();
    return CudaFailure("L2 prefetch fork event record: ", error);
  }
  if (const cudaError_t error = cudaStreamWaitEvent(entry.stream, entry.fork_event, 0);
      error != cudaSuccess) {
    (void)cudaGetLastError();
    return CudaFailure("L2 prefetch fork stream wait: ", error);
  }
  for (const L2PrefetchSpan& span : spans) {
    if (span.data == nullptr || span.bytes == 0) {
      continue;
    }
    if (auto launched = LaunchL2PrefetchKernel(entry.stream, span.data, span.bytes); !launched) {
      return std::unexpected(launched.error());
    }
  }
  g_fork_count.fetch_add(1, std::memory_order_relaxed);
  return true;
}

std::expected<void, KernelFailure> JoinL2Prefetch(const LaunchContext& launch) {
  SideStreamEntry entry{};
  {
    const std::scoped_lock lock(RegistryMutex());
    const auto& entries = RegistryEntries();
    const auto it = std::ranges::find_if(
        entries, [&launch](const SideStreamEntry& e) { return e.owner == &launch; });
    if (it == entries.end()) {
      return {};
    }
    entry = *it;
  }
  auto* const main_stream = static_cast<cudaStream_t>(launch.native_stream().handle);
  if (const cudaError_t error = cudaEventRecord(entry.join_event, entry.stream);
      error != cudaSuccess) {
    (void)cudaGetLastError();
    return CudaFailure("L2 prefetch join event record: ", error);
  }
  if (const cudaError_t error = cudaStreamWaitEvent(main_stream, entry.join_event, 0);
      error != cudaSuccess) {
    (void)cudaGetLastError();
    return CudaFailure("L2 prefetch join stream wait: ", error);
  }
  return {};
}

std::uint64_t L2PrefetchForkCount() { return g_fork_count.load(std::memory_order_relaxed); }

void ResetL2PrefetchForkCount() { g_fork_count.store(0, std::memory_order_relaxed); }

}  // namespace llmp::kernels::ggml
