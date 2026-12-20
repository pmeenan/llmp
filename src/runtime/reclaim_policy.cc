// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "memory/reclaim.h"
#include "runtime/serving.h"

namespace llmp::runtime {

std::vector<RoomVictim> RoomVictims(std::span<const RoomOwner> owners, std::uint64_t needed,
                                    const std::function<bool(std::uint64_t)>& fits) {
  std::vector<memory::ReclaimCandidate> candidates;
  std::vector<RoomVictim> of;  // each candidate's model and branch
  // What each spill adds to the spill budget: its whole file (every used
  // extent whole, those left to other holders too), not its credit.
  std::vector<std::uint64_t> files;
  for (const RoomOwner& o : owners) {
    Llm& model = *o.model;
    for (std::size_t slot = 0; slot < model.branches(); ++slot) {
      auto b = model.branch(slot);
      if (!b || !model.SpillsIdle(**b)) continue;
      // Sized by its blocks (M6 R5b2a): credited with what its spill frees,
      // never a block another holder keeps; one that frees nothing is no
      // victim.
      const engine::LiveState::SpillSizes sizes = model.SpillSizesOf(**b);
      const std::uint64_t bytes = sizes.frees;
      if (bytes == 0) continue;
      // A write the spill write budget refuses is a drop (as the reclaim
      // order prices it): priced at its recompute, and a paused request's is
      // passed over.
      const bool dropped = o.rates.spill_room && !o.rates.spill_room(**b, sizes);
      if (dropped && (*b)->HeldByContinuation()) continue;
      candidates.push_back(
          {.kind = memory::ReclaimKind::kIdleState,
           .owner = o.owner,
           .id = slot,
           .bytes = bytes,
           .last_use = static_cast<std::uint64_t>(model.LastUsed(**b).time_since_epoch().count()),
           .restore_seconds =
               dropped ? static_cast<double>((*b)->history().size()) *
                             model.settings().recompute_ms_per_token.value / 1000.0
                       : (static_cast<double>(sizes.writes) / o.rates.spill_rate) +
                             (static_cast<double>(sizes.restores) / o.rates.restore_rate),
           .running = true});
      memory::SetUse(candidates.back(), model.LastStamp(**b));
      of.push_back({.model = &model, .branch = *b});
      files.push_back(sizes.file);
    }
  }
  std::vector<RoomVictim> chosen;
  std::uint64_t covered = 0;
  std::uint64_t filed = 0;
  for (const std::size_t i : memory::ReclaimOrder(candidates)) {
    if (covered >= needed) break;
    const auto& c = candidates[i];
    if (!fits(filed + files[i])) continue;
    chosen.push_back(of[i]);
    covered += c.bytes;
    filed += files[i];
  }
  if (covered < needed) chosen.clear();
  return chosen;
}

std::vector<Llm::Branch*> RoomVictims(Llm& model, std::uint32_t owner, std::uint64_t needed,
                                      const IdleStateRates& rates,
                                      const std::function<bool(std::uint64_t)>& fits) {
  const std::array<RoomOwner, 1> one{RoomOwner{.model = &model, .owner = owner, .rates = rates}};
  std::vector<Llm::Branch*> chosen;
  for (const RoomVictim& v : RoomVictims(one, needed, fits)) chosen.push_back(v.branch);
  return chosen;
}

std::optional<std::uint64_t> CatalogOccupancyOf(engine::PagedNode& node,
                                                 catalog::DomainId domain) {
  std::optional<std::uint64_t> total;
  if (!node.Call(
          [&]() -> Status {
            total = node.catalog().OccupancyOf(domain).Total().value();
            return {};
          },
          "measuring the catalog's occupancy")) {
    return std::nullopt;
  }
  return total;
}

std::optional<std::uint64_t> CatalogOccupancy(engine::PagedNode& node) {
  return CatalogOccupancyOf(node, node.domain());
}

std::uint64_t MeasuredFree(engine::PagedNode* node,
                           const std::function<std::optional<std::uint64_t>()>& step) {
  const std::optional<std::uint64_t> before =
      node != nullptr ? CatalogOccupancy(*node) : std::nullopt;
  const std::optional<std::uint64_t> unmeasured = step();
  if (!unmeasured) return 0;
  const std::optional<std::uint64_t> after = before ? CatalogOccupancy(*node) : std::nullopt;
  return before && after ? *before - std::min(*before, *after) : *unmeasured;
}

std::uint64_t SpillForRoom(std::span<const RoomVictim> victims,
                           const std::function<Status(Llm::Branch&)>& spill) {
  std::uint64_t spilled = 0;
  for (const RoomVictim& v : victims) {
    // Credited, where the catalog cannot measure it, with what its blocks
    // free (never one another holder keeps).
    const std::uint64_t bytes = v.model->SpillSizesOf(*v.branch).frees;
    bool went = false;
    // Spilled, or dropped instead (the spill write budget refused its
    // write: its memory is free all the same, so the next victim goes on).
    // A spill that failed stops the ask; what it freed part way still
    // counts.
    spilled += MeasuredFree(v.model->paged_node(), [&]() -> std::optional<std::uint64_t> {
      const auto done = spill ? spill(*v.branch)
                              : v.model->SpillIdle(*v.branch, /*try_store=*/true,
                                                   /*may_delete=*/false);
      went = (done && v.branch->spilled()) ||
             (v.model->ResidentStateBytes(*v.branch) == 0 && !v.branch->spilled());
      return went ? bytes : 0;
    });
    if (!went) break;
  }
  return spilled;
}

std::uint64_t SpillForRoom(Llm& model, std::span<Llm::Branch* const> victims,
                           const std::function<Status(Llm::Branch&)>& spill) {
  std::vector<RoomVictim> each;
  for (Llm::Branch* branch : victims) each.push_back({.model = &model, .branch = branch});
  return SpillForRoom(each, spill);
}

std::optional<double> SpillRoomCost(std::vector<SpillVictim> victims, std::uint64_t spilled,
                                    std::uint64_t checkpoints, std::uint64_t budget,
                                    std::uint64_t extra) {
  std::ranges::sort(victims, {},
                    [](const SpillVictim& v) { return std::pair(v.conversation, v.used); });
  double seconds = 0;
  for (const SpillVictim& v : victims) {
    if (TurnCheckpointFits(budget, spilled, checkpoints, extra)) {
      return seconds;
    }
    spilled -= std::min(spilled, v.counted);
    seconds += v.seconds;
  }
  if (TurnCheckpointFits(budget, spilled, checkpoints, extra)) {
    return seconds;
  }
  return std::nullopt;
}

void AddIdleStateCandidates(Llm& model, std::uint32_t owner, bool running, const Llm::Branch* spare,
                            const IdleStateRates& rates,
                            std::vector<memory::ReclaimCandidate>& out) {
  for (std::size_t slot = 0; slot < model.branches(); ++slot) {
    auto b = model.branch(slot);
    if (!b || *b == spare || !model.BranchIdle(**b) || (*b)->history().empty()) {
      continue;
    }
    // The spill budget counts its whole file (sizes.file); the reclaim
    // order credits only what its spill frees, block by block (M6 R5b2a):
    // none of a block another holder keeps (a fork's place, another
    // branch's entry), so one whose every block is kept is no candidate.
    const engine::LiveState::SpillSizes sizes = model.SpillSizesOf(**b);
    const std::uint64_t bytes = sizes.frees;
    if (bytes == 0) {
      continue;
    }
    // Priced as what its take does (Server::Reclaim): spilled when the
    // budget makes room for it, the spilled conversations that room deletes
    // charged to it; otherwise dropped, which a continuation holding it
    // refuses.
    std::optional<double> room;
    if (sizes.file <= rates.spill_budget) {
      room = rates.spill_room ? rates.spill_room(**b, sizes) : std::optional<double>(0.0);
    }
    const bool dropped = !room.has_value();
    if (dropped && (*b)->HeldByContinuation()) {
      continue;
    }
    // A spill writes only what changed since its last one, none of a block
    // left to another holder; a restore reads back what it evicted.
    const auto size = static_cast<double>(sizes.restores);
    const auto writes = static_cast<double>(sizes.writes);
    out.push_back(
        {.kind = memory::ReclaimKind::kIdleState,
         .owner = owner,
         .id = slot,
         .bytes = bytes,
         .last_use = static_cast<std::uint64_t>(model.LastUsed(**b).time_since_epoch().count()),
         .restore_seconds = dropped
                                ? static_cast<double>((*b)->history().size()) *
                                      model.settings().recompute_ms_per_token.value / 1000.0
                                : (writes / rates.spill_rate) + (size / rates.restore_rate) + *room,
         .running = running});
    memory::SetUse(out.back(), model.LastStamp(**b));
  }
}

bool RoomFor(std::uint64_t needed, std::optional<std::uint64_t> free,
             const std::function<std::uint64_t(std::uint64_t)>& reclaim) {
  if (needed == 0 || !free || *free >= needed) {
    return true;
  }
  return reclaim(needed - *free) >= needed - *free;
}

}  // namespace llmp::runtime
