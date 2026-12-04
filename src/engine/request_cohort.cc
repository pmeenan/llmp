// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/request_cohort.h"

#include <array>
#include <bit>
#include <format>
#include <utility>
#include <vector>

#include "engine/support.h"

namespace llmp::engine {

namespace {
using catalog::ExtentId;
using support::Error;
}  // namespace

Status RequestCohort::Check(const PagedNode& node, std::uint32_t stream, std::uint32_t slot) const {
  if (faulted_) {
    return Error(std::format("the {} cohort requires retirement", model_));
  }
  if (!IsActive(slot)) {
    return Error(std::format("the {} request slot {} is not active", model_, slot));
  }
  if (std::popcount(active_) > 1 && !node.InRequest(stream)) {
    return Error(std::format("active {} slots require one held stream request", model_));
  }
  return {};
}

std::expected<SlotMask, std::string> RequestCohort::MaskOf(
    std::span<const std::uint32_t> slots) const {
  if (slots.size() > slots_) {
    return Error(std::format("at most {} {} request slots", slots_, model_));
  }
  SlotMask mask = 0;
  for (const std::uint32_t slot : slots) {
    if (slot >= slots_) {
      return Error(std::format("a {} request slot outside the runner", model_));
    }
    const SlotMask bit = SlotMask{1} << slot;
    if ((mask & bit) != 0) {
      return Error(std::format("a {} request slot occurs twice", model_));
    }
    mask |= bit;
  }
  return mask;
}

std::expected<RequestCohort::Closures, std::string> RequestCohort::Build(
    const catalog::Catalog& catalog, std::span<const ExtentId> shared,
    std::span<const LiveState* const> states, SlotMask protected_mask) const {
  std::array<std::vector<ExtentId>, kSlots> extents;
  std::array<const std::vector<ExtentId>*, kSlots> slots{};
  for (std::size_t slot = 0; slot < states.size() && slot < kSlots; ++slot) {
    if (states[slot] != nullptr) {
      extents[slot] = states[slot]->extents();
      slots[slot] = &extents[slot];
    }
  }
  return Build(catalog, shared, slots, protected_mask);
}

std::expected<RequestCohort::Closures, std::string> RequestCohort::Build(
    const catalog::Catalog& catalog, std::span<const ExtentId> shared,
    std::span<const std::vector<ExtentId>* const> slots, SlotMask protected_mask) const {
  auto shared_closure = catalog.ClosureOfExtents(shared);
  if (!shared_closure) {
    return Error(std::format("a {} cohort closure is no longer cataloged", model_));
  }
  std::vector<ExtentId> state;
  std::vector<ExtentId> active_state;
  bool all_protected = true;
  Closures out;
  for (std::size_t slot = 0; slot < slots.size() && slot < kSlots; ++slot) {
    if (slots[slot] == nullptr) {
      continue;
    }
    const std::vector<ExtentId>& live = *slots[slot];
    state.insert(state.end(), live.begin(), live.end());
    if ((protected_mask & (SlotMask{1} << slot)) != 0) {
      active_state.insert(active_state.end(), live.begin(), live.end());
    } else if (!live.empty()) {
      all_protected = false;
    }
    auto fence = catalog.ClosureOfExtents(live);
    if (!fence) {
      return Error(std::format("a {} slot's state closure is no longer cataloged", model_));
    }
    out.slot_fences[slot] = std::move(*fence);
  }
  auto fence = catalog.ClosureOfExtents(state);
  if (!fence) {
    return Error(std::format("a {} cohort closure is no longer cataloged", model_));
  }
  const auto merge = [&](const catalog::Closure& base,
                         const catalog::Closure& extra) -> std::expected<catalog::Closure, std::string> {
    if (extra.extents.empty()) return base;
    catalog::Closure merged;
    merged.extents.reserve(base.extents.size() + extra.extents.size());
    merged.bytes_by_domain = base.bytes_by_domain;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < base.extents.size() && j < extra.extents.size()) {
      if (base.extents[i].first < extra.extents[j].first) {
        merged.extents.push_back(base.extents[i++]);
      } else if (extra.extents[j].first < base.extents[i].first) {
        const auto ext = extra.extents[j++];
        merged.extents.push_back(ext);
        const auto view = catalog.Describe(ext.first);
        if (!view) return Error(std::format("a {} cohort closure is no longer cataloged", model_));
        auto& bytes = merged.bytes_by_domain[view->descriptor.domain];
        bytes = base::Bytes(bytes.value() + view->descriptor.size.value());
      } else {
        merged.extents.push_back(base.extents[i++]);
        ++j;
      }
    }
    while (i < base.extents.size()) merged.extents.push_back(base.extents[i++]);
    while (j < extra.extents.size()) {
      const auto ext = extra.extents[j++];
      merged.extents.push_back(ext);
      const auto view = catalog.Describe(ext.first);
      if (!view) return Error(std::format("a {} cohort closure is no longer cataloged", model_));
      auto& bytes = merged.bytes_by_domain[view->descriptor.domain];
      bytes = base::Bytes(bytes.value() + view->descriptor.size.value());
    }
    return merged;
  };
  auto everything = merge(*shared_closure, *fence);
  if (!everything) return std::unexpected(everything.error());
  if (all_protected) {
    out.execution = *everything;
  } else {
    auto active_fence = catalog.ClosureOfExtents(active_state);
    if (!active_fence) {
      return Error(std::format("a {} cohort closure is no longer cataloged", model_));
    }
    auto execution = merge(*shared_closure, *active_fence);
    if (!execution) return std::unexpected(execution.error());
    out.execution = std::move(*execution);
  }
  out.everything = std::move(*everything);
  out.fence = std::move(*fence);
  return out;
}

Status RequestCohort::Hold(PagedNode& node, std::uint32_t stream, const catalog::Closure& execution,
                           std::span<LiveState* const> states) {
  if (auto held = node.RefreshRequest(stream, execution); !held) {
    // RefreshRequest may have ended the previous lease before refusing its
    // replacement: no slot may dispatch after that loss of protection.
    Fault(states);
    return held;
  }
  return {};
}

void RequestCohort::Fault(std::span<LiveState* const> states) {
  faulted_ = true;
  for (LiveState* live : states) {
    if (live != nullptr) {
      live->Quarantine();
    }
  }
}

void RequestCohort::CheckFailedJob(PagedNode& node, std::uint32_t stream,
                                   const catalog::Closure& execution,
                                   std::span<LiveState* const> states) {
  // A job's Status alone does not tell a fenced refusal from a fault that
  // retains an operation: ask the scheduler and the catalog, on their thread.
  auto healthy = node.Call(
      [&]() -> Status {
        if (node.scheduler().fault()) {
          return Error("the shared scheduler faulted");
        }
        for (const auto& [id, generation] : execution.extents) {
          const auto view = node.catalog().Describe(id);
          if (!view || view->content_generation != generation ||
              view->state == catalog::ExtentState::kQuarantined) {
            return Error("the active closure is no longer usable");
          }
        }
        return {};
      },
      "checking a failed shared job");
  if (!healthy || (std::popcount(active_) > 1 && !node.InRequest(stream))) {
    Fault(states);
  }
}

}  // namespace llmp::engine
