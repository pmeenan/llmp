// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The node's diagnostics (M6 D1; runtime/node_diagnostics.h): its status
// and the admission what-if, from the ledgers and the sizing and selection
// code the driver decides from (Server::SizeSwapRoom, ListKeptBacking,
// PlanReclaim), on the driver's thread between completed units. Nothing
// here moves an extent, charges a budget or takes a victim.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "memory/reclaim.h"
#include "runtime/cohort_capacity.h"
#include "runtime/node_diagnostics.h"
#include "runtime/serving.h"

namespace llmp::runtime {

NodeStatusReport Server::DescribeNode() {
  NodeStatusReport r;
  r.mode = std::string(policy_.name());
  r.budget = node_.budget().value();
  r.configured_budget = configured_budget_;
  if (auto free = node_.FreeBytes(); free) r.free = *free;
  r.fixed = fixed_;
  r.workspace = workspace_;
  r.plan_floor = plans_;
  r.request = node_.request_charged();
  r.token = node_.token_charged();
  for (const auto& m : models_) {
    ModelStatus s{.alias = m->name(),
                  .llm = m->llm(),
                  .active = m->residency().active,
                  .running = m.get() == current_,
                  .written_back = m->residency().written_back};
    if (m->llm()) {
      auto& l = static_cast<Llm&>(*m);
      s.slots = l.branches();
      for (std::size_t i = 0; i < l.branches(); ++i) {
        auto b = l.branch(i);
        if (!b) continue;
        s.busy += l.BranchIdle(**b) ? 0 : 1;
        s.held += (*b)->HeldByContinuation() ? 1 : 0;
        s.with_state += (*b)->history().empty() ? 0 : 1;
        s.state_resident_bytes += l.ResidentStateBytes(**b);
        s.state_spilled_bytes +=
            m->residency().written_back ? l.StateBytes(**b) : l.SpilledStateBytes(**b);
      }
    }
    r.models.push_back(std::move(s));
  }
  std::ignore = node_.Call(  // a stopping node leaves them zero
      [&]() -> Status {
        const catalog::Catalog& catalog = node_.catalog();
        r.occupancy = catalog.OccupancyOf(node_.domain());
        for (std::size_t i = 0; i < models_.size(); ++i) {
          for (const auto extent : models_[i]->weights()) {
            const auto view = catalog.Describe(extent);
            if (!view) continue;
            r.models[i].weight_bytes += view->descriptor.size.value();
            if (view->state == catalog::ExtentState::kResident)
              r.models[i].weight_resident_bytes += view->descriptor.size.value();
          }
        }
        return {};
      },
      "describing the node's occupancy");
  if (const ServingRetention* retention = retention_entries(); retention != nullptr) {
    const ServingRetentionStats stats = retention->Stats();
    r.retention = true;
    r.entries = stats.index.entries;
    r.hits = stats.index.hits;
    r.misses = stats.index.misses;
    r.ended = stats.ended;
    r.retained_bytes = stats.retained_bytes;
  }
  r.retained_cap = RetainedCap();
  r.retained_state_gib = retained_state_gib();
  r.retained_state_overridden = retained_state_overridden();
  r.configured_retained_state_gib = config_.memory.retained_state_gib.value;
  r.spilled_bytes = SpilledBytes();
  r.spill_budget = spill_budget_;
  if (entry_store_ != nullptr) {
    r.entry_store = true;
    r.entry_store_used = entry_store_->used_bytes();
    r.entry_store_capacity = entry_store_->capacity_bytes();
    r.entry_store_quarantined = entry_store_->quarantined_bytes();
  }
  r.write_budget_enabled = spill_writes_.enabled();
  r.write_budget_available = spill_writes_.Available(Clock::now());
  r.write_budget_burst = spill_writes_.settings().burst_bytes;
  r.write_budget_refill_bytes_per_second = spill_writes_.settings().refill_bytes_per_second;
  r.written_bytes = spill_writes_.written_bytes();
  r.write_refusals = spill_writes_.refusals();
  r.inflation = memory::ReclaimInflation();
  r.reclaims_taken = memory::ReclaimsTaken();
  r.reclaims_short = reclaims_short_;
  r.reclaims_cut_short = reclaims_cut_short_;
  return r;
}

std::expected<ActivationWhatIf, std::string> Server::WhatIfActivation(Served& m) {
  if (!started_ || torn_down_) return std::unexpected("the node is not serving");
  ActivationWhatIf w;
  if (resident() == &m) return w;  // kResident: nothing to do
  Served* const outgoing = resident();
  std::vector<catalog::ExtentId> incoming;
  for (const auto& [extent, generation] : m.everything().extents) {
    (void)generation;
    incoming.push_back(extent);
  }
  // The room past the budget once `going` is out, its release tail landed
  // (MakeRoomForSwap waits for it before reclaiming), and the order's
  // selection for the rest with `protect` held (Activation's protections:
  // the incoming closure, and what goes out).
  const auto room = [&](std::span<const catalog::ExtentId> going,
                        std::span<const catalog::ExtentId> protect) -> Status {
    SwapRoomSize size;
    if (auto sized = node_.Call([&]() -> Status { return SizeSwapRoom(m, going, size); },
                                "sizing an activation's what-if");
        !sized)
      return sized;
    w.read_bytes = size.read;
    w.restore_bytes = size.restored;
    w.create_bytes = size.created;
    w.resident_bytes = size.resident;
    w.evicting_bytes = size.evicting;
    w.out_bytes = size.credit;
    w.need = size.need;
    const std::uint64_t credited =
        size.credit > UINT64_MAX - size.evicting ? UINT64_MAX : size.credit + size.evicting;
    w.room = PlanReclaim(size.need > credited ? size.need - credited : 0, false, &m, protect,
                         /*swap=*/true);
    return {};
  };
  // Beside the active models (Activation::PrepareCoResident): tried only
  // when the free room, the release tail and inactive models' weights can
  // hold what it reads, with every active model held.
  if (outgoing != nullptr && !options_.whole_model_control && !options_.single_resident_control) {
    std::optional<std::uint64_t> fits;
    if (auto free = node_.FreeBytes(); free) fits = *free;
    std::uint64_t read = 0;
    std::uint64_t spare_room = 0;
    if (fits) {
      std::vector<catalog::ExtentId> idle;
      for (const auto& other : models_) {
        if (other.get() == &m || other->residency().active) continue;
        const auto weights = other->weights();
        idle.insert(idle.end(), weights.begin(), weights.end());
      }
      const auto counted = node_.Call(
          [&]() -> Status {
            const auto& catalog = node_.catalog();
            std::uint64_t evicting = catalog.OccupancyOf(node_.domain()).evicting.value();
            for (const auto extent : incoming) {
              const auto view = catalog.Describe(extent);
              if (!view) continue;
              if (view->state == catalog::ExtentState::kNonresident)
                read += view->descriptor.size.value();
              if (view->state == catalog::ExtentState::kEvicting)
                evicting -= std::min(evicting, view->descriptor.size.value());
            }
            spare_room += evicting;
            for (const auto extent : idle) {
              const auto view = catalog.Describe(extent);
              if (view && view->state == catalog::ExtentState::kResident &&
                  catalog::Catalog::Evictable(*view))
                spare_room += view->descriptor.size.value();
            }
            return {};
          },
          "sizing a co-resident what-if");
      if (!counted) return std::unexpected(counted.error());
    }
    if (fits && (read <= *fits || read <= *fits + spare_room)) {
      std::vector<catalog::ExtentId> protect = incoming;
      for (const Served* other : active_) {
        if (other == &m) continue;
        for (const auto& [extent, generation] : other->everything().extents) {
          (void)generation;
          protect.push_back(extent);
        }
        for (const auto extent : other->state()) protect.push_back(extent);
        for (const auto extent : other->kept_state()) protect.push_back(extent);
      }
      if (auto sized = room({}, protect); !sized) return std::unexpected(sized.error());
      if (w.room.covered()) {
        w.path = ActivationWhatIf::Path::kCoResident;
        return w;
      }
      w = ActivationWhatIf{};
    }
  }
  // A swap (Activation::PrepareOutgoing, RetireCoResidents) or a first load
  // (PrepareFirstLoad): what goes out, its state written back or dropped
  // (the spill write budget, PlannedDrops), then the room for the rest.
  w.path = outgoing != nullptr ? ActivationWhatIf::Path::kSwap : ActivationWhatIf::Path::kFirstLoad;
  const bool with_state = outgoing != nullptr && outgoing->llm() && outgoing->HasRetainedState();
  std::vector<Served*> retiring;
  for (Served* other : active_)
    if (other != &m && other != outgoing) retiring.push_back(other);
  // Every model whose state goes: a first load clears all the others'.
  std::vector<Served*> clearing;
  if (outgoing == nullptr) {
    for (const auto& other : models_)
      if (other.get() != &m) clearing.push_back(other.get());
  } else {
    clearing = retiring;
    if (with_state) clearing.insert(clearing.begin(), outgoing);
  }
  std::vector<Llm*> charged;
  for (Served* other : clearing)
    if (other->llm()) charged.push_back(&static_cast<Llm&>(*other));
  const std::set<const Llm::Branch*> dropping = PlannedDrops(charged);
  if (LiveDrop(dropping)) {
    w.refused = "the spill write budget refuses the write-back of a live request's state";
  } else if (!SpillBudgetFits(0, {.out = with_state ? outgoing : nullptr,
                                  .in = &m,
                                  .retiring = retiring,
                                  .dropping = &dropping})) {
    w.refused = "the swap's retained request state exceeds the spill budget";
  }
  if (outgoing != nullptr) w.out.push_back(outgoing->name());
  for (const Served* other : retiring) w.out.push_back(other->name());
  for (Llm* l : charged) {
    for (std::size_t i = 0; i < l->branches(); ++i) {
      auto b = l->branch(i);
      if (!b || l->ResidentStateBytes(**b) == 0) continue;
      if (dropping.contains(*b)) {
        ++w.dropped;
      } else {
        w.written_back_bytes += l->ResidentStateBytes(**b);
      }
    }
  }
  std::vector<catalog::ExtentId> going;
  const auto add = [&going](std::span<const catalog::ExtentId> extents) {
    going.insert(going.end(), extents.begin(), extents.end());
  };
  if (outgoing != nullptr) add(outgoing->kept_state());
  for (Served* other : clearing) {
    if (other == outgoing && !with_state) continue;
    add(other->state());
    add(other->unchanged_state());
    if (other != outgoing) add(other->kept_state());
  }
  if (auto spare = SpareWorkspace(m); spare) {
    add(*spare);
  } else {
    return std::unexpected(spare.error());
  }
  if (options_.whole_model_control) {
    const std::set<catalog::ExtentId> in(incoming.begin(), incoming.end());
    for (const auto& other : models_) {
      if (other.get() == &m) continue;
      for (const auto extent : other->weights())
        if (!in.contains(extent)) going.push_back(extent);
    }
  }
  std::vector<catalog::ExtentId> protect = incoming;
  protect.insert(protect.end(), going.begin(), going.end());
  if (auto sized = room(going, protect); !sized) return std::unexpected(sized.error());
  if (!w.refused && !w.room.covered()) {
    w.refused = std::format("{} to {}: the incoming closure cannot fit without held extents",
                            outgoing != nullptr ? outgoing->name() : "a swap", m.name());
  }
  return w;
}

std::expected<RequestWhatIf, std::string> Server::WhatIfRequest(Llm& m, std::size_t tokens) {
  if (!started_ || torn_down_) return std::unexpected("the node is not serving");
  if (resident() != &m) {
    return std::unexpected(std::format(
        "{} is not running: a request's room is decided once it runs (ask about the model first)",
        m.name()));
  }
  RequestWhatIf w;
  w.tokens = tokens;
  // A new conversation's prompt state (NodeBackend::PromptStateToCome, a
  // slot holding none).
  const auto positions =
      static_cast<std::uint32_t>(std::min<std::size_t>(tokens, std::size_t{m.context()} - 1) + 1);
  auto total = m.StateBytesThrough(positions);
  if (!total) return std::unexpected(total.error());
  w.state_bytes = StateToCome(*total, 0);
  // Side-effect free: admission's reclaim would run the retention sweep
  // first (Reclaim); here the entries it would end stay, and the order's
  // selection ranks them first (expired and superseded entries are stale).
  if (auto free = node_.FreeBytes(); free) w.free = *free;
  const std::uint64_t shortfall = w.free && w.state_bytes > *w.free ? w.state_bytes - *w.free : 0;
  w.room = PlanReclaim(shortfall, true, nullptr, {}, /*swap=*/false);
  return w;
}

}  // namespace llmp::runtime
