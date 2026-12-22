// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The node's physical memory policy (D-124 as amended 2026-10-25;
// docs/runtime-serving.md, "Physical memory modes"): what `[memory] mode`
// means for the server, decided once at its start, and the budget's
// physical headroom. Vendor-free and host-only, so the CPU tests drive it
// with readings of their own.
//
// - Dedicated (the default on a unified-memory device, the GB10's): the
//   runtime owns the node's memory. A node pool of empty device handles
//   (engine::NodePool) is filled at the start, within what the budget leaves
//   beside the occupancy, and kept there; the workspace stays resident when
//   it fits.
// - Shared (the default on a discrete GPU until M6's device budget, and for
//   workstations): no pool; the workspace pages with the active model; the
//   working set is released after `idle_release_seconds` idle, and pressure
//   from outside lowers the budget and, when a trim falls short, releases
//   the working set.
// Pressure from outside and the release route give empty pool handles back
// first in either mode, then cache through the reclaim order.

#ifndef LLMP_RUNTIME_MEMORY_POLICY_H_
#define LLMP_RUNTIME_MEMORY_POLICY_H_

#include <cstdint>
#include <optional>
#include <string_view>

#include "config/node_config.h"

namespace llmp::runtime {

struct MemoryPolicy {
  config::MemoryMode mode = config::MemoryMode::kDedicated;
  bool configured = false;              // the mode was set; otherwise chosen by the device
  bool pool = false;                    // the node pool, filled at the start
  bool pageable_workspace = false;      // the workspace's default: paged with the active model
  bool idle_release = false;            // the working set released once idle
  bool shrink_budget = false;           // the budget lowered under pressure from outside
  bool release_under_pressure = false;  // the working set released when a trim falls short

  std::string_view name() const { return config::ToString(mode); }
};

// `[memory] mode`, or unset, the device's: dedicated where the device's
// memory is the host's (`unified`), shared on a discrete GPU.
MemoryPolicy ChooseMemoryPolicy(const config::MemoryConfig& memory, bool unified);

// What the budget may take beside the fixed memory (D-050's B less F), in
// whole extents of `extent` bytes: the host's available memory less what the
// start's guard sets apart outside the budget (`host_reserve`), and on a
// discrete device (D-082) no more than its free memory less `device_reserve`
// either, since the paged extents live there. None when neither reading is
// known (`host_available` 0 and no `device_free`).
struct HeadroomInputs {
  std::uint64_t host_available = 0;  // MemAvailable; 0: unknown
  std::uint64_t host_reserve = 0;
  std::optional<std::uint64_t> device_free = std::nullopt;  // a discrete device's free memory
  std::uint64_t device_reserve = 0;
  std::uint64_t extent = std::uint64_t{2} << 20U;
};
std::optional<std::uint64_t> BudgetHeadroom(const HeadroomInputs& inputs);

// What a discrete device keeps outside the catalog beside a step's plans
// (the driver's context, library workspaces): a bound, not a measurement,
// until M6 measures the device budget (D-082).
inline constexpr std::uint64_t kDeviceUncountedMarginMin = std::uint64_t{384} << 20U;
inline constexpr std::uint64_t kDeviceUncountedMargin = std::uint64_t{1} << 30U;

// Proportional uncounted CUDA context margin for discrete GPUs:
// clamp(device_total / 16, 384 MiB, 1 GiB). Returns kDeviceUncountedMargin
// when `device_total` is unknown or zero.
std::uint64_t DeviceUncountedMargin(std::optional<std::uint64_t> device_total);

// Automatic startup budget cap (in whole extents of `extent` bytes):
// starts from `host_cap` (the host's MeasuredStartupCeiling, optionally
// narrowed by diagnostic/configured budget caps), and on a discrete device
// (`!unified`, with known `device_free`) caps it to
// `whole(device_free - device_reserve)` so startup residency decisions
// (e.g. PLE row-table paging) reflect discrete VRAM rather than host RAM.
std::uint64_t StartupBudgetCap(std::uint64_t host_cap, bool unified,
                               std::optional<std::uint64_t> device_free,
                               std::uint64_t device_reserve = kDeviceUncountedMargin,
                               std::uint64_t extent = std::uint64_t{2} << 20U);

// Host startup execution cap (for the startup parser loan, compiler admission,
// and retained host metadata). On unified memory, a configured
// `[memory] budget_gib` narrows this cap because host RAM and device memory
// share one budget. On a discrete GPU, `budget_gib` bounds device VRAM (via
// `device_startup_cap_` and `budget_`), never the host-RAM startup loan.
// An explicit `diagnostic_cap` still bounds host+device together when set.
std::uint64_t StartupHostExecutionCap(std::uint64_t host_ceiling, bool unified,
                                      bool automatic_startup,
                                      std::optional<std::uint64_t> diagnostic_cap,
                                      std::uint64_t configured_budget_gib);

// Device-memory residency budget and fixed occupancy for startup sizing
// decisions (PLE/Engram row-table auto-paging, adaptive prefill_chunk
// headroom). On unified memory, host and device share one domain so catalog
// occupancy (including host startup loans) shares the same budget. On a
// discrete GPU during pre-Start setup (`node_budget == 0`), the residency
// budget is bounded by free discrete VRAM less `device_reserve` (already net
// of any live VRAM allocations), while pre-Start catalog occupancy holds
// host-RAM parser/staging loans and does not consume VRAM.
struct ResidencyBudget {
  std::uint64_t budget = 0;
  std::uint64_t fixed_bytes = 0;
};

struct ResidencyBudgetInputs {
  std::uint64_t node_budget = 0;
  std::uint64_t host_startup_cap = 0;
  std::uint64_t device_startup_cap = 0;
  std::uint64_t fixed_catalog_bytes = 0;
  std::optional<std::uint64_t> host_available = std::nullopt;
  std::uint64_t host_reserve = 0;
  bool unified = true;
  std::optional<std::uint64_t> device_free = std::nullopt;
  std::uint64_t device_reserve = kDeviceUncountedMargin;
  std::uint64_t extent = std::uint64_t{2} << 20U;
};

ResidencyBudget ResolveStartupResidencyBudget(const ResidencyBudgetInputs& inputs);

// Tight-headroom step-row cap for single-domain high-weight checkpoints (e.g.
// Mia DeepSeek-V4.1 EXL3 at 107.571 GiB on a 121.70 GiB Spark): when
// `0.85 * node_budget < weights_bytes <= node_budget`, cap `requested_rows` at
// `max(kTightHeadroomStepRowsCap, min_rows)` so transient workspace + CUDA
// graphs stay bounded without lowering `kUncountedMargin` (6.0 GiB) and without
// dropping below bidirectional vision media-span requirements (`min_rows`).
// Returns `requested_rows` unchanged when `node_budget == 0`,
// `weights_bytes <= 0.85 * node_budget`, or `weights_bytes > node_budget`
// (paged/overflow models).
inline constexpr std::uint32_t kTightHeadroomStepRowsCap = 1024;
std::uint32_t SelectStepRowsCap(std::uint32_t requested_rows, std::uint64_t weights_bytes,
                                std::uint64_t node_budget, std::uint32_t min_rows = 0);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_MEMORY_POLICY_H_
