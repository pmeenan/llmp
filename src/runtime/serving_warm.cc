// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// An explicit warm job's step (D-041, M6 W2; runtime/warm_jobs.h): a
// model's absent weight extents read into the budget's free room through
// the ordinary page-in path, never evicting anything for room (D-007).

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.h"
#include "platform/memory_pressure.h"
#include "runtime/pair_service.h"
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

std::expected<bool, std::string> Server::WarmConversation(Served& m,
                                                          std::string_view conversation_handle,
                                                          std::string_view principal_scope) {
  if (!started_ || torn_down_) return Error("the node is not serving");
  if (conversation_handle.empty()) return false;
  if (!m.llm()) return Error("only language models hold conversation state");
  ServingRetention* retention = retention_entries();
  if (retention == nullptr) return false;
  auto lineage = retention->OpenHandle(principal_scope, conversation_handle);
  if (!lineage && !principal_scope.empty()) {
    return false;
  }
  if (!lineage) return false;
  auto& l = static_cast<Llm&>(m);
  std::vector<EntryId> entries = retention->index().LineageEntries(principal_scope, *lineage);
  // Prefer the newest lineage entry rather than arbitrary map order.
  std::ranges::sort(entries, [&](EntryId a, EntryId b) {
    const RetainedEntry* ea = retention->index().Get(a);
    const RetainedEntry* eb = retention->index().Get(b);
    if (ea == nullptr || eb == nullptr) return ea != nullptr;
    if (ea->last_refresh != eb->last_refresh) return ea->last_refresh > eb->last_refresh;
    return a > b;
  });
  for (const EntryId entry_id : entries) {
    const auto source = retention->SourceOf(entry_id);
    if (!source || source->model != &m) continue;
    auto branch = l.branch(source->slot);
    if (!branch || !l.BranchIdle(**branch)) continue;
    if (!(*branch)->spilled()) {
      return true;  // Already resident and warm.
    }
    const std::uint64_t need = l.SpilledBytes(**branch);
    const bool pressed = pressure_.pressed() || pool_pressed_;
    std::uint64_t free_bytes = 0;
    auto sized = node_.Call(
        [&]() -> Status {
          const catalog::Occupancy occ = node_.catalog().OccupancyOf(node_.domain());
          const std::uint64_t total = occ.Total().value();
          const std::uint64_t budget = node_.budget().value();
          free_bytes = total < budget && !pressed ? budget - total : 0;
          return {};
        },
        "sizing conversation warm");
    if (!sized) return std::unexpected(sized.error());
    if (need > free_bytes) {
      return std::unexpected(std::format(
          "no free room: conversation state needs {} bytes, {} are free", need, free_bytes));
    }
    if (pool_released_) {
      pool_released_ = false;
      if (!pool_pressed_) node_.RestorePool();
    }
    last_activity_ = Clock::now();
    bool refused = false;
    auto restored = l.RestoreBranchIfSpilled(**branch, refused);
    if (!restored) {
      if (refused) {
        return std::unexpected(
            std::format("no free room to restore conversation state for {}", m.name()));
      }
      return std::unexpected(restored.error());
    }
    m.StateWrittenBack(false);
    ClearWrittenBack(m);
    return true;
  }
  return false;
}

std::expected<api::ReleaseReport, std::string> Server::UnloadModel(std::string_view alias) {
  if (!started_ || torn_down_) return Error("the node is not serving");
  Served* const m = Find(alias);
  if (m == nullptr) return std::unexpected("model not found");
  if (reclaiming_ || (m->has_paged() && node_.InRequest(m->paged().stream()))) {
    return std::unexpected("busy");
  }
  if (m->llm()) {
    auto& l = static_cast<Llm&>(*m);
    for (std::size_t i = 0; i < l.branches(); ++i) {
      if (auto b = l.branch(i); b && (!l.BranchIdle(**b) || (*b)->HeldByContinuation())) {
        return std::unexpected("busy");
      }
    }
  }
  if (deferred_prewarm_ == m) deferred_prewarm_ = nullptr;
  if (deferred_drafter_ == m) CancelDeferredDrafter();

  api::ReleaseReport report;
  report.evicted_model = m->name();
  report.evicted_models.push_back(m->name());

  std::uint64_t before_occupancy = 0;
  if (auto r = node_.Call(
          [&]() -> Status {
            before_occupancy = node_.catalog().OccupancyOf(node_.domain()).Total().value();
            return {};
          },
          "reading occupancy before model unload");
      !r) {
    return std::unexpected(r.error());
  }
  const std::uint64_t released_before = node_.ReleasedBackings();

  struct Settle {
    explicit Settle(Server& s) : server(s) {}
    Settle(const Settle&) = delete;
    Settle& operator=(const Settle&) = delete;
    Settle(Settle&&) = delete;
    Settle& operator=(Settle&&) = delete;
    Server& server;
    ~Settle() { server.DeactivateIdleModels(); }
  } settle{*this};

  m->DropPlans();

  if (m->llm() && !m->residency().written_back) {
    auto& l = static_cast<Llm&>(*m);
    std::vector<Llm::Branch*> branches;
    for (std::size_t i = 0; i < l.branches(); ++i) {
      auto b = l.branch(i);
      if (!b || !l.BranchIdle(**b) || (*b)->HeldByContinuation()) continue;
      if ((*b)->history().empty()) {
        if (l.ResidentStateBytes(**b) != 0) {
          if (auto released = (*b)->ReleaseIdleState(); !released) {
            return std::unexpected(
                std::format("releasing state of {}: {}", m->name(), released.error()));
          }
        }
        continue;
      }
      if (l.ResidentStateBytes(**b) != 0) {
        branches.push_back(*b);
      }
    }
    std::ranges::sort(
        branches, [&l](Llm::Branch* a, Llm::Branch* b) { return l.LastUsed(*a) > l.LastUsed(*b); });
    for (Llm::Branch* branch : branches) {
      const std::uint64_t held = l.ResidentStateBytes(*branch);
      if (held == 0) continue;
      if (l.SpillOntoStore(*branch)) {
        report.spilled_bytes += held;
        continue;
      }
      const engine::LiveState::SpillSizes sizes = l.SpillSizesOf(*branch);
      const bool writable = SpillWriteAdmits(l, *branch, sizes.writes, sizes.restores);
      if (spill_budget_ > 0 && sizes.file <= spill_budget_ && writable &&
          KeepWithinSpillBudget(sizes.file, {.spilling = branch}, l.LastUsed(*branch))) {
        if (auto spilled = l.SpillIdle(*branch, /*try_store=*/false); spilled) {
          report.spilled_bytes += held;
        } else if (l.ResidentStateBytes(*branch) != 0) {
          if (auto released = branch->ReleaseIdleState(); !released) {
            return std::unexpected(
                std::format("releasing state of {}: {}", m->name(), released.error()));
          }
        }
      } else if (auto released = writable ? branch->ReleaseIdleState() : branch->DropUnwritten();
                 !released) {
        return std::unexpected(
            std::format("releasing state of {}: {}", m->name(), released.error()));
      }
    }
  }

  if (pair_service_ && resident() == m) {
    if (auto r = pair_service_->Release(); !r) return std::unexpected(r.error());
  }
  Deactivate(*m);
  std::uint64_t moved = 0;
  const auto evicted = EvictPaged(*m, true, &moved);
  if (m->llm() && evicted) {
    if (m->HasRetainedState()) {
      WroteBack(*m);
    } else {
      m->StateWrittenBack(false);
      ClearWrittenBack(*m);
    }
  }
  if (!evicted) {
    return std::unexpected(std::format("evicting {}: {}", m->name(), evicted.error()));
  }

  std::uint64_t after_occupancy = 0;
  if (auto r = node_.Call(
          [&]() -> Status {
            after_occupancy = node_.catalog().OccupancyOf(node_.domain()).Total().value();
            return {};
          },
          "reading occupancy after model unload");
      !r) {
    return std::unexpected(r.error());
  }
  report.reclaimed_bytes =
      before_occupancy > after_occupancy ? before_occupancy - after_occupancy : 0;
  platform::ReleaseFreeHeap();
  report.released_backings = static_cast<std::size_t>(node_.ReleasedBackings() - released_before);
  Log(std::format(
      "unloaded model {} [spilled={:.1f} MiB, reclaimed={:.1f} MiB, released_backings={}]",
      m->name(), static_cast<double>(report.spilled_bytes) / (1ULL << 20U),
      static_cast<double>(report.reclaimed_bytes) / (1ULL << 20U), report.released_backings));
  return report;
}

}  // namespace llmp::runtime
