// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// An explicit warm job's step (D-041, M6 W2; runtime/warm_jobs.h): a
// model's absent weight extents read into the budget's free room through
// the ordinary page-in path, never evicting anything for room (D-007).

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.h"
#include "runtime/serving.h"
#include "runtime/serving_support.h"
#include "runtime/warm_jobs.h"

namespace llmp::runtime {

using serving_support::Error;

std::expected<WarmStepReport, std::string> Server::Warm(Served& m, std::uint64_t chunk_bytes) {
  if (!started_ || torn_down_) return Error("the node is not serving");
  // The model's weights now, each once and in order, their states and the
  // room, on the scheduler's thread, where no page-in or eviction moves them
  // meanwhile; the step's plan over them (PlanWarmStep: the batch the free
  // room takes, a prefix of the absent ones, the first layers first).
  struct Sizing {
    std::vector<catalog::ExtentId> ids;
    std::vector<WarmExtent> extents;
    std::uint64_t free = 0;
    std::uint64_t evicting = 0;  // the domain's releases in flight
  };
  const std::vector<catalog::ExtentId> weights = m.weights();
  std::vector<catalog::ExtentId> batch_ids;  // the read's, from its plan
  // Memory pressure from outside (PressureTrim) leaves no room to warm
  // into, whatever the budget says: the trim would only take it back.
  const bool pressed = pressure_.pressed() || pool_pressed_;
  const auto size = [&](std::uint64_t chunk) -> std::expected<WarmPlan, std::string> {
    Sizing s;
    std::set<catalog::ExtentId> seen;
    auto read = node_.Call(
        [&]() -> Status {
          const catalog::Catalog& catalog = node_.catalog();
          const catalog::Occupancy occupancy = catalog.OccupancyOf(node_.domain());
          const std::uint64_t total = occupancy.Total().value();
          const std::uint64_t budget = node_.budget().value();
          s.free = total < budget && !pressed ? budget - total : 0;
          s.evicting = pressed ? 0 : occupancy.evicting.value();
          for (const catalog::ExtentId extent : weights) {
            if (!seen.insert(extent).second) continue;
            const auto view = catalog.Describe(extent);
            if (!view) return Error(std::format("{}'s weights are not in the catalog", m.name()));
            if (view->state == catalog::ExtentState::kQuarantined) {
              return Error(std::format("a weight extent of {} is quarantined", m.name()));
            }
            using State = WarmExtent::State;
            const State state = view->state == catalog::ExtentState::kResident ? State::kResident
                                : view->state == catalog::ExtentState::kNonresident
                                    ? State::kAbsent
                                    : State::kInFlight;  // loading or evicting
            s.ids.push_back(extent);
            s.extents.push_back({.bytes = view->descriptor.size.value(), .state = state});
          }
          return {};
        },
        "sizing a warm step");
    if (!read) return std::unexpected(read.error());
    WarmPlan plan = PlanWarmStep(s.extents, s.free, s.evicting, chunk);
    batch_ids.clear();
    for (const std::size_t i : plan.batch) batch_ids.push_back(s.ids[i]);
    return plan;
  };
  auto sized = size(chunk_bytes);
  if (!sized) return std::unexpected(sized.error());
  WarmStepReport report = sized->report;
  if (sized->batch.empty()) return report;  // resident, sized only, waiting or no room
  // A warm after a working-set release grows the pool back lazily, as an
  // activation does (Activate), unless pressure from outside still holds it.
  if (pool_released_) {
    pool_released_ = false;
    if (!pool_pressed_) node_.RestorePool();
  }
  last_activity_ = Clock::now();
  // The model's weight files are open for the read alone: whichever model
  // is not active has its closed again after it (DeactivateIdleModels).
  if (auto files = ActivateFiles(m); !files) return std::unexpected(files.error());
  std::vector<engine::LoadStats> log;
  const auto began = Clock::now();
  const Status loaded = node_.Load(std::move(batch_ids), std::format("{}'s warm", m.name()), log);
  report.seconds = std::chrono::duration<double>(Clock::now() - began).count();
  DeactivateIdleModels();
  if (!loaded) return std::unexpected(loaded.error());
  auto after = size(0);
  if (!after) return std::unexpected(after.error());
  const double seconds = report.seconds;
  const std::uint64_t before = report.resident_bytes;
  report = after->report;
  report.seconds = seconds;
  report.loaded_bytes = report.resident_bytes > before ? report.resident_bytes - before : 0;
  report.read = true;
  // kResident, or kProgress while any is absent (sized only).
  return report;
}

}  // namespace llmp::runtime
