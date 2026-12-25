// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Capability-gated CUDA-graph L2 side-stream prefetch for single-row decode.
//
// Pre-warms immediately upcoming small F16/BF16/F32 weight matrices (bounded by
// min(l2_cache_bytes / 2, 16 MiB)) into a large L2 cache (>= 16 MiB) during
// near-zero-DRAM-BW compute / 1-SM windows using a 2-CTA side-stream prefetch
// kernel (prefetch.global.L2 at 128-byte cache-line stride, zero global writes,
// zero PDL wait).
//
// Gated on queried L2 capacity and unified memory — never on GPU
// architecture or SKU.

#ifndef LLMP_KERNELS_GGML_L2_PREFETCH_H_
#define LLMP_KERNELS_GGML_L2_PREFETCH_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {

class LaunchContext;

// Minimum queried device L2 cache capacity required to enable side-stream L2
// weight prefetch (16 MiB).
inline constexpr std::uint64_t kL2PrefetchMinL2Bytes = 16ULL << 20;

// Weight-matrix byte bounds for side-stream L2 prefetch during decode/verify:
// skip tiny vectors (< 64 KiB) whose fetch cost is below fork/join overhead,
// and cap at min(l2_cache_bytes / 2, 16 MiB) so prefetches scale with queried
// L2 capacity without thrashing L2 or saturating DRAM.
inline constexpr std::uint64_t kL2PrefetchMinWeightBytes = 64ULL << 10;
inline constexpr std::uint64_t kL2PrefetchMaxWeightCapBytes = 16ULL << 20;
inline constexpr std::int64_t kL2PrefetchMaxBatchRows = 1;

// Contiguous device memory range to pre-warm into L2.
struct L2PrefetchSpan {
  const void* data = nullptr;
  std::size_t bytes = 0;
};

// Queries and caches `DeviceFacts::l2_cache_bytes` for `device`. Returns 0 if
// unavailable.
std::uint64_t QueryL2PrefetchCacheBytes(int device);

// A side stream competes with the main stream for shared DRAM bandwidth.
// On unified memory W7C measured 252.6 ms in speculative reads alone.
constexpr std::uint64_t L2PrefetchBudget(std::uint64_t bytes, bool unified) {
  return unified || bytes < kL2PrefetchMinL2Bytes
             ? 0
             : std::min(bytes / 2, kL2PrefetchMaxWeightCapBytes);
}

bool L2PrefetchDeviceEligible(int device);

// Capability-scaled maximum weight bytes to prefetch into L2 on `device`:
// min(l2_cache_bytes / 2, kL2PrefetchMaxWeightCapBytes), or 0 if ineligible.
std::uint64_t L2PrefetchMaxWeightBytes(int device);

// Lazily creates a non-blocking CUDA side stream and fork/join events for
// `owner` on `device` (outside capture and submit regions). No-op if `device`
// is ineligible or if `owner` already has one.
void EnsureL2PrefetchSideStream(const LaunchContext* owner, int device);

// Destroys any side stream and events owned by `owner`. Called from
// `LaunchContext::~LaunchContext()`.
void ReleaseL2PrefetchSideStream(const LaunchContext* owner);

// Direct 2-CTA L2 prefetch kernel launch on `stream` (CUDA-graph safe).
std::expected<void, KernelFailure> LaunchL2PrefetchKernel(void* stream, const void* base,
                                                          std::size_t bytes);

// CUDA-graph-safe side-stream fork: records a fork event on `launch`'s main
// stream, waits on it from the side stream, and launches `L2PrefetchKernel`
// for each valid span in `spans`. Returns true if the side stream was forked
// (caller MUST call `JoinL2Prefetch(launch)` before the graph ends), or false
// if skipped (ineligible device, no side stream, or empty spans).
std::expected<bool, KernelFailure> ForkL2Prefetch(const LaunchContext& launch,
                                                  std::span<const L2PrefetchSpan> spans);

// CUDA-graph-safe side-stream join: records a join event on the side stream
// and waits on it from `launch`'s main stream, closing the DAG cleanly.
std::expected<void, KernelFailure> JoinL2Prefetch(const LaunchContext& launch);

// Diagnostic counters for unit tests and telemetry (monotonic across forks).
std::uint64_t L2PrefetchForkCount();
void ResetL2PrefetchForkCount();

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_L2_PREFETCH_H_
