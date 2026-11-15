// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Pressure on the host's memory from outside the runtime (D-004: a Spark's
// 128 GB is one budget that other processes share): the memory available
// to a new allocation and Linux's pressure-stall information
// (/proc/pressure/memory), which the runtime's watcher reads between units
// to trim what it can give back through its reclaim order (D-055 as
// amended 2026-10-02); and the C library's free heap returned to the
// system once plans are dropped.

#ifndef LLMP_PLATFORM_MEMORY_PRESSURE_H_
#define LLMP_PLATFORM_MEMORY_PRESSURE_H_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace llmp::platform {

// One line of a pressure file: the share of the last 10 seconds in which
// some (or all) tasks stalled on memory, in percent.
struct PressureStall {
  double some_avg10 = 0;
  double full_avg10 = 0;
};

// Parses /proc/pressure/memory's text ("some avg10=... total=...\nfull
// avg10=..."); unknown if it does not hold both lines.
std::optional<PressureStall> ParsePressure(std::string_view text);

struct MemoryPressure {
  std::optional<std::uint64_t> available;  // MemAvailable, bytes
  std::optional<PressureStall> stall;      // absent without PSI
};

// Both, now.
MemoryPressure ReadMemoryPressure();

// The host's free memory beside its page cache (RE-057): on a unified-memory
// node a filled page cache leaves MemFree low while MemAvailable stays high,
// and an allocation the driver makes then (a graph's instantiation and
// upload, a plan's host memory, pinned buffers) waits on the kernel's
// reclaim of that cache, for seconds.
struct HostMemory {
  std::uint64_t free = 0;       // MemFree, bytes
  std::uint64_t cached = 0;     // Cached, bytes
  std::uint64_t available = 0;  // MemAvailable, bytes
};

// /proc/meminfo's text; unknown without all three fields.
std::optional<HostMemory> ParseHostMemory(std::string_view meminfo);

// Now; unknown where the system does not say.
std::optional<HostMemory> ReadHostMemory();

// Below this much page cache, a low MemFree is not RE-057's case.
inline constexpr std::uint64_t kLargePageCache = std::uint64_t{4} << 30U;

// Whether an allocation of `coming` bytes made now has to take memory back
// from the page cache (RE-057): Cached is large and MemFree is below the
// allocation. No margin: graphs recorded at 1.7 GiB free beside 5.5 GiB of
// cache did not stall (docs/experiments/m35-pcache); it is for the start,
// whose pool takes most of the host.
bool CacheBound(const HostMemory& memory, std::uint64_t coming);

// Linux's counts of allocations that stalled (/proc/vmstat): in direct
// reclaim (allocstall_*), in direct compaction (compact_stall), and the
// pages swapped in and out. Their growth across an allocation says it
// waited, whatever MemFree read before it (RE-057: a start after a build
// stalled in compaction with 100 GiB free).
struct ReclaimCounters {
  std::uint64_t reclaim_stalls = 0;
  std::uint64_t compaction_stalls = 0;
  std::uint64_t swapped_in = 0;   // pages
  std::uint64_t swapped_out = 0;  // pages
};

// /proc/vmstat's text; unknown when it has none of these fields (an
// absent one, such as compact_stall without CONFIG_COMPACTION, reads 0).
std::optional<ReclaimCounters> ParseReclaimCounters(std::string_view vmstat);

// Now; unknown where the system does not say.
std::optional<ReclaimCounters> ReadReclaimCounters();

// "MemFree 18.6 GiB, Cached 104.0 GiB, MemAvailable 120.3 GiB".
std::string DescribeHostMemory(const HostMemory& memory);

// Returns the C library's free heap pages to the system (glibc's
// malloc_trim): freed plans' memory then shows as available again.
void ReleaseFreeHeap();

}  // namespace llmp::platform

#endif  // LLMP_PLATFORM_MEMORY_PRESSURE_H_
