// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/memory_policy.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include "config/node_config.h"

namespace llmp::runtime {

MemoryPolicy ChooseMemoryPolicy(const config::MemoryConfig& memory, bool unified) {
  MemoryPolicy policy;
  policy.configured = memory.mode.set;
  if (memory.mode.set) {
    policy.mode = memory.mode.value;
  } else {
    policy.mode = unified ? config::MemoryMode::kDedicated : config::MemoryMode::kShared;
  }
  const bool shared = policy.mode == config::MemoryMode::kShared;
  policy.pool = !shared;
  policy.pageable_workspace = shared;
  policy.idle_release = shared && memory.idle_release_seconds.value > 0;
  policy.shrink_budget = shared;
  policy.release_under_pressure = shared;
  return policy;
}

std::uint64_t DeviceUncountedMargin(std::optional<std::uint64_t> device_total) {
  if (!device_total || *device_total == 0) return kDeviceUncountedMargin;
  return std::clamp(*device_total / 16U, kDeviceUncountedMarginMin, kDeviceUncountedMargin);
}

std::optional<std::uint64_t> BudgetHeadroom(const HeadroomInputs& inputs) {
  const std::uint64_t extent = std::max<std::uint64_t>(inputs.extent, 1);
  const auto whole = [extent](std::uint64_t bytes) { return bytes / extent * extent; };
  std::optional<std::uint64_t> headroom;
  if (inputs.host_available != 0) {
    headroom = whole(inputs.host_available > inputs.host_reserve
                         ? inputs.host_available - inputs.host_reserve
                         : 0);
  }
  if (inputs.device_free) {
    const std::uint64_t device = whole(*inputs.device_free > inputs.device_reserve
                                           ? *inputs.device_free - inputs.device_reserve
                                           : 0);
    headroom = headroom ? std::min(*headroom, device) : device;
  }
  return headroom;
}

std::uint64_t StartupBudgetCap(std::uint64_t host_cap, bool unified,
                               std::optional<std::uint64_t> device_free,
                               std::uint64_t device_reserve, std::uint64_t extent) {
  if (unified || !device_free) return host_cap;
  const std::uint64_t step = std::max<std::uint64_t>(extent, 1);
  const std::uint64_t device_cap =
      *device_free > device_reserve ? ((*device_free - device_reserve) / step) * step : 0;
  return std::min(host_cap, device_cap);
}

std::uint64_t StartupHostExecutionCap(std::uint64_t host_ceiling, bool unified,
                                      bool automatic_startup,
                                      std::optional<std::uint64_t> diagnostic_cap,
                                      std::uint64_t configured_budget_gib) {
  if (diagnostic_cap) return std::min(*diagnostic_cap, host_ceiling);
  std::uint64_t cap = automatic_startup ? host_ceiling : 0;
  if (automatic_startup && unified && configured_budget_gib > 0) {
    cap = std::min(cap, configured_budget_gib << 30U);
  }
  return cap;
}

ResidencyBudget ResolveStartupResidencyBudget(const ResidencyBudgetInputs& inputs) {
  if (inputs.node_budget != 0) {
    return {.budget = inputs.node_budget, .fixed_bytes = inputs.fixed_catalog_bytes};
  }
  if (!inputs.unified && inputs.device_startup_cap != 0) {
    return {.budget = inputs.device_startup_cap, .fixed_bytes = 0};
  }
  std::uint64_t budget = inputs.host_startup_cap;
  if (budget == 0 && inputs.host_available && *inputs.host_available > 0) {
    std::uint64_t gross = 0;
    if (__builtin_add_overflow(inputs.fixed_catalog_bytes, *inputs.host_available, &gross)) {
      gross = std::numeric_limits<std::uint64_t>::max();
    }
    budget = gross > inputs.host_reserve ? gross - inputs.host_reserve : 0;
  }
  if (!inputs.unified && inputs.device_free) {
    return {.budget = StartupBudgetCap(budget, /*unified=*/false, inputs.device_free,
                                       inputs.device_reserve, inputs.extent),
            .fixed_bytes = 0};
  }
  return {.budget = budget, .fixed_bytes = inputs.fixed_catalog_bytes};
}

std::uint32_t SelectStepRowsCap(std::uint32_t requested_rows, std::uint64_t weights_bytes,
                                std::uint64_t node_budget, std::uint32_t min_rows) {
  // Only cap tight-headroom resident fits (85% < weights <= budget). Paged /
  // partial-eviction models whose stored weights exceed the domain budget are
  // never throttled here.
  if (node_budget == 0 || weights_bytes > node_budget) return requested_rows;
  // Exact 85% check: weights_bytes > node_budget * 17 / 20 without overflow.
  const std::uint64_t q = node_budget / 20U;
  const std::uint64_t r = node_budget % 20U;
  const std::uint64_t threshold = (q * 17U) + ((r * 17U) / 20U);
  if (weights_bytes <= threshold) return requested_rows;
  const std::uint32_t cap = std::max(kTightHeadroomStepRowsCap, min_rows);
  if (requested_rows == 0 || requested_rows > cap) {
    return cap;
  }
  return requested_rows;
}

}  // namespace llmp::runtime
