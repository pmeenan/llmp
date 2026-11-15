// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/memory_pressure.h"

#include <malloc.h>

#include <charconv>
#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include "platform/files.h"
#include "platform/host_probe.h"

namespace llmp::platform {

namespace {

// The avg10 value on the line that starts with `kind` ("some", "full").
std::optional<double> Avg10(std::string_view text, std::string_view kind) {
  std::size_t at = 0;
  while (at < text.size()) {
    std::size_t end = text.find('\n', at);
    if (end == std::string_view::npos) {
      end = text.size();
    }
    const std::string_view line = text.substr(at, end - at);
    at = end + 1;
    if (!line.starts_with(kind) || line.size() <= kind.size() || line[kind.size()] != ' ') {
      continue;
    }
    constexpr std::string_view kKey = "avg10=";
    const std::size_t key = line.find(kKey);
    if (key == std::string_view::npos) {
      return std::nullopt;
    }
    const std::string_view value = line.substr(key + kKey.size());
    double parsed = 0;
    const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (ec != std::errc() || ptr == value.data() || parsed < 0 || parsed > 100) {
      return std::nullopt;
    }
    return parsed;
  }
  return std::nullopt;
}

}  // namespace

std::optional<PressureStall> ParsePressure(std::string_view text) {
  const auto some = Avg10(text, "some");
  const auto full = Avg10(text, "full");
  if (!some || !full) {
    return std::nullopt;
  }
  return PressureStall{.some_avg10 = *some, .full_avg10 = *full};
}

MemoryPressure ReadMemoryPressure() {
  MemoryPressure out;
  out.available = AvailableMemoryBytes();
  if (const auto text = ReadSmallFile("/proc/pressure/memory"); text) {
    out.stall = ParsePressure(*text);
  }
  return out;
}

std::optional<HostMemory> ParseHostMemory(std::string_view meminfo) {
  const auto free = MeminfoBytes(meminfo, "MemFree");
  const auto cached = MeminfoBytes(meminfo, "Cached");
  const auto available = MeminfoBytes(meminfo, "MemAvailable");
  if (!free || !cached || !available) {
    return std::nullopt;
  }
  return HostMemory{.free = *free, .cached = *cached, .available = *available};
}

std::optional<HostMemory> ReadHostMemory() {
  const auto text = ReadSmallFile("/proc/meminfo");
  return text ? ParseHostMemory(*text) : std::nullopt;
}

std::optional<ReclaimCounters> ParseReclaimCounters(std::string_view vmstat) {
  ReclaimCounters out;
  bool compaction = false;
  bool in = false;
  bool swapped = false;
  while (!vmstat.empty()) {
    const std::size_t end = vmstat.find('\n');
    const std::string_view line = vmstat.substr(0, end);
    vmstat = end == std::string_view::npos ? std::string_view() : vmstat.substr(end + 1);
    const std::size_t space = line.find(' ');
    if (space == std::string_view::npos) continue;
    const std::string_view key = line.substr(0, space);
    const std::string_view text = line.substr(space + 1);
    std::uint64_t value = 0;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc() || ptr != text.data() + text.size()) continue;
    if (key.starts_with("allocstall_")) {
      out.reclaim_stalls += value;
    } else if (key == "compact_stall") {
      out.compaction_stalls = value;
      compaction = true;
    } else if (key == "pswpin") {
      out.swapped_in = value;
      in = true;
    } else if (key == "pswpout") {
      out.swapped_out = value;
      swapped = true;
    }
  }
  if (!compaction && !in && !swapped) return std::nullopt;
  return out;
}

std::optional<ReclaimCounters> ReadReclaimCounters() {
  const auto text = ReadSmallFile("/proc/vmstat");
  return text ? ParseReclaimCounters(*text) : std::nullopt;
}

bool CacheBound(const HostMemory& memory, std::uint64_t coming) {
  return memory.cached >= kLargePageCache && memory.free < coming;
}

std::string DescribeHostMemory(const HostMemory& memory) {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  return std::format("MemFree {:.1f} GiB, Cached {:.1f} GiB, MemAvailable {:.1f} GiB",
                     static_cast<double>(memory.free) / kGiB,
                     static_cast<double>(memory.cached) / kGiB,
                     static_cast<double>(memory.available) / kGiB);
}

void ReleaseFreeHeap() { (void)::malloc_trim(0); }

}  // namespace llmp::platform
