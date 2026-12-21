// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The device half of the capability probe that `llmp doctor` reports
// (D-026; docs/architecture.md#providers). The build's device provider
// describes its driver and devices: versions, memory, VMM support and
// backing granularity for each allocation class. It judges what it finds
// against what llmpalooza needs from that provider, adding problems and
// warnings. It only queries: it creates no context and allocates or maps
// nothing, though initializing the driver may load its kernel modules. A
// CPU-only build has no device provider and says so.
//
// Files under /proc and /sys are read beneath `root`, "/" for this host.

#ifndef LLMP_PROVIDERS_DEVICE_PROBE_H_
#define LLMP_PROVIDERS_DEVICE_PROBE_H_

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "base/report.h"

namespace llmp::providers {

void DescribeDevices(const std::filesystem::path& root, base::Report& report);

// The device the build uses and its driver, as one line that changes when
// either does (D-103's calibration key): "NVIDIA GB10 sm_121, driver
// 580.95.05, CUDA 13.0". "none" in a build without a device provider.
std::string DeviceIdentity(const std::filesystem::path& root);

// The used device's L2 cache size in bytes, or 0 when unavailable / CPU-only.
std::uint64_t DeviceL2CacheBytes(const std::filesystem::path& root);

// Vendor-neutral live device telemetry snapshot for `llmp top` / diagnostics.
// Metrics not supported by the device or driver (e.g. on unified-memory SoCs)
// are left unset (std::nullopt).
struct DeviceTelemetry {
  std::uint32_t device_index = 0;
  std::string name;
  std::optional<double> gpu_utilization_pct;
  std::optional<double> mem_utilization_pct;
  std::optional<std::uint32_t> graphics_clock_mhz;
  std::optional<std::uint32_t> mem_clock_mhz;
  std::optional<double> power_watts;
  std::optional<double> power_limit_watts;
  std::optional<std::int32_t> temperature_c;
  std::optional<std::uint64_t> mem_used_bytes;
  std::optional<std::uint64_t> mem_total_bytes;
  bool unified_memory = false;
};

// Queries live telemetry for each visible device. Best-effort: returns an
// empty vector if no telemetry library or device is available.
std::vector<DeviceTelemetry> ProbeDeviceTelemetry();

}  // namespace llmp::providers

#endif  // LLMP_PROVIDERS_DEVICE_PROBE_H_
