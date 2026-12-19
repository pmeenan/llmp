// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// An LLM branch's side of retention entries (M6 R4; serving.h's
// Llm::PublishBlocks, RestorePointsFor and the source-change hook): what a
// retiring branch publishes and where its state can resume, and the hook
// that keeps entries' claims off state the branch is about to lose.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <format>
#include <span>
#include <vector>

#include "base/xxh3.h"
#include "catalog/catalog.h"
#include "engine/live_state.h"
#include "engine/slot_lifecycle.h"
#include "model/state_contract.h"
#include "runtime/serving.h"
#include "runtime/serving_support.h"

namespace llmp::runtime {
namespace {
namespace en = llmp::engine;
using serving_support::Error;

std::uint64_t ExtentKey(catalog::ExtentId id) {
  return (std::uint64_t{id.generation()} << 32U) | id.index();
}
}  // namespace

std::expected<PublishedBlocks, std::string> Llm::PublishBlocks(Branch& branch) {
  PublishedBlocks out;
  if (!runner_ || node_ == nullptr) return out;
  en::SlotLifecycle& slots = runner_->slots();
  const std::uint32_t slot = Slot(branch);
  // One stage only: a drafter stage's shareable count is its own cursor
  // (state-block-sharing.md, "Drafters"), which R3e's forks pass per stage.
  if (slots.stages() != 1 || !slots.usable(slot)) return out;
  const std::uint32_t positions = slots.positions(slot);
  if (positions == 0 || positions != branch.history_.size()) return out;
  const model::StateLayoutDerived& layout = slots.layout(0);
  if (layout.extent == 0) return out;
  auto shareable = model::ShareableExtents(layout, positions);
  if (!shareable) return Error(std::format("{}'s shareable state: {}", name_, shareable.error()));
  // Per-position state (R5b2b): the claim also takes the entry's private
  // part in place, the extents past its last whole block, whose rows below
  // `positions` no later write of the branch reaches (an append writes
  // from the positions on; a rewind below them moves the branch off, R3e2),
  // so the entry holds its whole state and outlives the branch's. Bytes
  // past its count in those extents are not the entry's (a fork copies its
  // rows below them only).
  std::vector<std::uint64_t> claimed = *shareable;
  if (en::SlotLifecycle::PerPositionOnly(layout)) {
    auto used = model::UsedThrough(layout, positions);
    if (!used) return Error(std::format("{}'s used state: {}", name_, used.error()));
    for (const model::StateRange& r : *used) {
      for (std::uint64_t e = r.offset / layout.extent; e * layout.extent < r.offset + r.bytes;
           ++e) {
        claimed.push_back(e);
      }
    }
    std::ranges::sort(claimed);
    claimed.erase(std::ranges::unique(claimed).begin(), claimed.end());
    out.own = true;
  }
  if (claimed.empty()) {
    out.own = false;
    return out;
  }
  std::vector<en::LiveState::Range> blocks;
  for (const std::uint64_t e : claimed) {
    if (!blocks.empty() && blocks.back().offset + blocks.back().bytes == e * layout.extent) {
      blocks.back().bytes += layout.extent;
    } else {
      blocks.push_back({.region = 0, .offset = e * layout.extent, .bytes = layout.extent});
    }
  }
  auto claim = slots.live(slot, 0).Publish(*node_, blocks, positions);
  if (!claim) {
    out.own = false;
    return Error(std::format("{}'s published state: {}", name_, claim.error()));
  }
  out.claim = catalog::ClaimHandle(*claim);
  auto described = node_->Call(
      [&]() -> Status {
        auto closure = node_->catalog().ClaimClosure(*claim);
        if (!closure) {
          (void)node_->catalog().DropClaim(*claim);  // nothing will name it
          return Error("the published claim's closure");
        }
        for (const auto& [extent, generation] : closure->extents) {
          out.extents.push_back(ExtentKey(extent));
        }
        return {};
      },
      "describing published state blocks");
  if (!described) return Error(std::format("{}'s published state: {}", name_, described.error()));
  return out;
}

RestorePoints Llm::RestorePointsFor(const Branch& branch) const {
  RestorePoints out;
  if (!runner_) return out;
  const en::SlotLifecycle& slots = runner_->slots();
  bool per_position = slots.stages() == 1;
  for (std::size_t s = 0; per_position && s < slots.stages(); ++s) {
    for (const auto& item : slots.layout(s).items) {
      // A replayable tensor may rewrite completed cells (state_contract.h):
      // its state at m is not its state's first m cells.
      per_position = per_position && item.contract.cells == model::CellRule::kPerPosition &&
                     !item.contract.replayable;
    }
  }
  if (per_position) return out;  // full-attention KV: any m from 0
  // Otherwise the state resumes where it is and at its turn checkpoints
  // (each a copy of the whole state at its boundary, D-055's snapshots).
  out.rule = RestorePoints::Rule::kSnapshots;
  const std::size_t n = branch.history_.size();
  for (const TurnCheckpoint& checkpoint : branch.turn_checkpoints_) {
    const std::size_t at = checkpoint.boundary.position;
    if (at != 0 && at < n) out.snapshots.push_back(at);
  }
  if (n != 0) out.snapshots.push_back(n);
  std::ranges::sort(out.snapshots);
  out.snapshots.erase(std::ranges::unique(out.snapshots).begin(), out.snapshots.end());
  return out;
}

std::vector<SnapshotBacking> Llm::SnapshotBackings(const Branch& branch) {
  std::vector<SnapshotBacking> out;
  out.reserve(branch.turn_checkpoints_.size() + 1);
  for (const TurnCheckpoint& checkpoint : branch.turn_checkpoints_) {
    out.push_back({.position = checkpoint.boundary.position,
                   .created = checkpoint.boundary.created.time_since_epoch().count()});
  }
  if (!branch.history_.empty()) {
    out.push_back({.position = branch.history_.size(), .created = SnapshotBacking::kLive});
  }
  return out;
}

std::expected<bool, std::string> Llm::ForkPeerFor(Branch& branch, const Branch& peer,
                                                  std::uint32_t position) {
  if (!runner_ || node_ == nullptr) return false;
  en::SlotLifecycle& slots = runner_->slots();
  const std::uint32_t slot = Slot(branch);
  const std::uint32_t from = Slot(peer);
  if (slots.positions(from) != position) return false;
  // Each stage forks at its own settled count: a catch-up drafter's rows
  // from its cursor are rewritten (min(n, cursor)); a pending reset means
  // its catch-up restarts at the positions.
  std::vector<std::uint32_t> settled(slots.stages(), position);
  if (speculative_ && !(from < reset_.size() && reset_[from])) {
    for (std::size_t s = 1; s < settled.size(); ++s) settled[s] = speculative_->Settled(from, s);
  }
  SourceChanged(branch, SourceChange::kLost);
  if (auto forked = slots.Fork(slot, from, settled); !forked) {
    if (StateRefusedFor(branch) && StateUsableFor(branch)) return Error(forked.error());
    Say(
        std::format("{}: an idle peer's state of {} tokens was not forked ({}): the prompt is "
                    "prefilled from its start",
                    name_, position, forked.error()));
    return false;
  }
  ResetDrafters(slot);
  DropHistoryIndex(branch);
  return true;
}

void Llm::UnshareState() {
  if (!runner_ || node_ == nullptr) return;
  en::SlotLifecycle& slots = runner_->slots();
  for (std::size_t i = 0; i < branch_count_; ++i) {
    Branch& branch = i == 0 ? default_branch_ : *extra_branches_[i - 1];
    if (auto unshared = slots.Unshare(Slot(branch)); !unshared) {
      Say(
          std::format("{}: a forked conversation's shared state could not be made its own ({}): "
                      "its next turn prefills",
                      name_, unshared.error()));
      std::ignore = ReleaseIdleState(branch);
    }
  }
}

void Llm::EndClaimsOn(std::span<const catalog::ExtentId> blocks) {
  if (!claims_end_ || blocks.empty()) return;
  std::vector<std::uint64_t> keys;
  keys.reserve(blocks.size());
  for (const catalog::ExtentId id : blocks) keys.push_back(ExtentKey(id));
  claims_end_(keys);
}

void Llm::OfferEntry(Branch& branch, StateHandle claim, std::span<const std::int32_t> prompt,
                     std::size_t reuse, std::size_t sealed, std::uint64_t spilled) {
  branch.entry_offer_.reset();
  if ((claim == 0) == (spilled == 0) || reuse == 0 || reuse >= prompt.size() || reuse > sealed) {
    return;
  }
  branch.entry_offer_ =
      Branch::EntryOffer{.claim = claim,
                         .reuse = reuse,
                         .sealed = sealed,
                         .prefix = base::Xxh3_128(std::as_bytes(prompt.first(reuse))),
                         .spilled = spilled};
}

std::expected<bool, std::string> Llm::ForkEntryFor(Branch& branch,
                                                   const Branch::EntryOffer& offer) {
  if (!runner_ || node_ == nullptr || offer.reuse == 0) return false;
  en::SlotLifecycle& slots = runner_->slots();
  const auto position = static_cast<std::uint32_t>(offer.reuse);
  SourceChanged(branch, SourceChange::kLost);
  if (auto forked = slots.ForkEntry(Slot(branch), catalog::ClaimFromHandle(offer.claim), position,
                                    static_cast<std::uint32_t>(offer.sealed));
      !forked) {
    if (StateRefusedFor(branch) && StateUsableFor(branch)) return Error(forked.error());
    Say(
        std::format("{}: a retained entry's state of {} tokens was not forked ({}): the prompt is "
                    "prefilled from its start",
                    name_, position, forked.error()));
    return false;
  }
  ResetDrafters(Slot(branch));
  DropHistoryIndex(branch);
  return true;
}

bool Llm::SnapshotEntries() const {
  if (!runner_ || node_ == nullptr) return false;
  const en::SlotLifecycle& slots = runner_->slots();
  return slots.stages() == 1 && slots.layout(0).extent == model::kStateExtent &&
         !en::SlotLifecycle::PerPositionOnly(slots.layout(0));
}

void Llm::SnapshotEntryFor(Branch& branch, std::uint64_t room) {
  DropEntrySnapshot(branch);
  if (!SnapshotEntries() || room == 0) return;
  en::SlotLifecycle& slots = runner_->slots();
  const std::uint32_t slot = Slot(branch);
  // The state's positions: the history's first ones (a generation's
  // tokens past them are not in the state yet).
  const std::size_t positions = slots.positions(slot);
  if (positions == 0 || positions > branch.history_.size() || !slots.usable(slot)) return;
  const auto started = std::chrono::steady_clock::now();
  auto claim = slots.SnapshotEntry(slot, room);
  entry_snapshot_seconds_ +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  if (!claim) {
    Say(std::format(
        "{}: no entry snapshot at the input's end of {} tokens ({}): the turn publishes "
        "no entry",
        name_, positions, claim.error()));
    return;
  }
  ++entry_snapshots_;
  branch.entry_snapshot_ = Branch::EntrySnapshot{
      .claim = catalog::ClaimHandle(*claim),
      .position = positions,
      .prefix = base::Xxh3_128(std::as_bytes(std::span(branch.history_).first(positions)))};
}

void Llm::CaptureEntrySnapshot(Branch& branch) {
  const std::uint64_t room = std::exchange(branch.entry_snapshot_pending_, 0);
  if (room != 0) SnapshotEntryFor(branch, room);
}

std::optional<PublishedBlocks> Llm::TakeEntrySnapshot(Branch& branch,
                                                      std::span<const std::int32_t> input) {
  if (!branch.entry_snapshot_ || node_ == nullptr) return std::nullopt;
  const Branch::EntrySnapshot snapshot = *branch.entry_snapshot_;
  if (snapshot.position != input.size() ||
      snapshot.prefix != base::Xxh3_128(std::as_bytes(input))) {
    DropEntrySnapshot(branch);
    return std::nullopt;
  }
  branch.entry_snapshot_.reset();
  PublishedBlocks out{.claim = snapshot.claim,
                      .extents = {},
                      .snapshots = {},
                      .own = true,
                      .count = snapshot.position};
  const catalog::ClaimId claim = catalog::ClaimFromHandle(snapshot.claim);
  auto described = node_->Call(
      [&]() -> Status {
        auto closure = node_->catalog().ClaimClosure(claim);
        if (!closure) return Error("the snapshot's claim is gone");
        for (const auto& [extent, generation] : closure->extents) {
          out.extents.push_back(ExtentKey(extent));
        }
        return {};
      },
      "describing an entry's snapshot");
  if (!described) {
    Say(std::format("{}: an entry's snapshot: {}", name_, described.error()));
    std::ignore = node_->Call(
        [&]() -> Status {
          (void)node_->catalog().DropClaim(claim);
          return {};
        },
        "dropping an entry's snapshot");
    return std::nullopt;
  }
  return out;
}

void Llm::DropEntrySnapshot(Branch& branch) {
  branch.entry_snapshot_room_ = 0;
  branch.entry_snapshot_pending_ = 0;
  const auto snapshot = std::exchange(branch.entry_snapshot_, std::nullopt);
  if (!snapshot || node_ == nullptr) return;
  std::ignore = node_->Call(
      [&]() -> Status {
        (void)node_->catalog().DropClaim(catalog::ClaimFromHandle(snapshot->claim));
        return {};
      },
      "dropping an entry's snapshot");
  if (runner_) runner_->slots().CollectRetiredState();
}

void Llm::DropEntrySnapshots() {
  for (std::size_t i = 0; i < branch_count_; ++i) {
    DropEntrySnapshot(i == 0 ? default_branch_ : *extra_branches_[i - 1]);
  }
}

bool Llm::DropHeldEntrySnapshots() {
  bool dropped = false;
  for (std::size_t i = 0; i < branch_count_; ++i) {
    Branch& branch = i == 0 ? default_branch_ : *extra_branches_[i - 1];
    const auto snapshot = std::exchange(branch.entry_snapshot_, std::nullopt);
    if (!snapshot || node_ == nullptr) continue;
    std::ignore = node_->Call(
        [&]() -> Status {
          (void)node_->catalog().DropClaim(catalog::ClaimFromHandle(snapshot->claim));
          return {};
        },
        "dropping an entry's snapshot for capacity");
    dropped = true;
  }
  if (dropped && runner_) runner_->slots().CollectRetiredState();
  if (dropped) Say(std::format("{}: entry snapshots dropped for capacity", name_));
  return dropped;
}

std::vector<catalog::ExtentId> Llm::DetachedState() const {
  std::vector<catalog::ExtentId> out;
  if (!runner_) return out;
  const en::SlotLifecycle& slots = runner_->slots();
  // Retired regions' blocks (R3e2): an entry that outlived its branch
  // (R5b2b) holds them alone once no fork maps them.
  out = slots.retired_extents();
  for (std::size_t i = 0; i < branch_count_; ++i) {
    const Branch& branch = i == 0 ? default_branch_ : *extra_branches_[i - 1];
    const std::uint32_t slot = Slot(branch);
    // Only what CollectDetached collects: an entry credited with blocks a
    // busy branch let go would end for nothing.
    if (!slots.usable(slot) || !BranchIdle(branch)) continue;
    for (std::size_t s = 0; s < slots.stages(); ++s) {
      const auto detached = slots.live(slot, s).detached_extents();
      out.insert(out.end(), detached.begin(), detached.end());
    }
  }
  std::ranges::sort(out);
  return out;
}

Status Llm::CollectDetached() {
  if (!runner_ || node_ == nullptr) return {};
  en::SlotLifecycle& slots = runner_->slots();
  // An idle branch's snapshot was its ended request's, never published
  // (R5b3): nothing names it any more.
  for (std::size_t i = 0; i < branch_count_; ++i) {
    Branch& branch = i == 0 ? default_branch_ : *extra_branches_[i - 1];
    if (branch.entry_snapshot_ && BranchIdle(branch)) DropEntrySnapshot(branch);
  }
  slots.CollectRetiredState();
  for (std::size_t i = 0; i < branch_count_; ++i) {
    const Branch& branch = i == 0 ? default_branch_ : *extra_branches_[i - 1];
    const std::uint32_t slot = Slot(branch);
    // Never a branch a request holds: its preparation is its own.
    if (!slots.usable(slot) || !BranchIdle(branch)) continue;
    for (std::size_t s = 0; s < slots.stages(); ++s) {
      en::LiveState& live = slots.live(slot, s);
      if (!live.has_detached()) continue;
      if (auto collected = live.CollectDetached(*node_); !collected) {
        return Error(std::format("{}'s detached state: {}", name_, collected.error()));
      }
    }
  }
  return {};
}

en::LiveState::SpillSizes Llm::SpillSizesOf(const Branch& branch) const {
  CheckBranch(branch);
  if (SpilledFor(branch)) return {};
  // Where the catalog cannot size it: its whole used state, as before
  // block-granular sizing (R5b1's counts).
  const auto whole = [&]() {
    const std::uint64_t used = UsedStateBytesFor(branch);
    const std::uint64_t writes = SpillWriteBytesFor(branch);
    return en::LiveState::SpillSizes{
        .writes = writes,
        .frees = used,
        .restores = std::max(writes, used),
        .file = runner_ ? runner_->slots().spill_file_bytes(Slot(branch)) : 0};
  };
  if (!runner_ || node_ == nullptr) return whole();
  std::vector<catalog::ClaimId> own;
  if (entry_claims_) {
    for (const StateHandle claim : entry_claims_(branch)) {
      own.push_back(catalog::ClaimFromHandle(claim));
    }
  }
  auto sized = runner_->slots().SizeSpill(Slot(branch), own);
  return sized ? *sized : whole();
}

void Llm::SourceChanged(Branch& branch, SourceChange change) {
  // Without the hook (no retention, or torn down) nothing was published.
  if (!source_change_) return;
  source_change_(branch, change);
  if (!runner_ || node_ == nullptr) return;
  // The claims are gone; a restore may now write what Publish marked
  // shared. Unhint clears each mark whose holders all ended, and only
  // marks: a block mapped from another branch stays mapped (a fork's), and
  // one another holder still keeps (a branch forked from this one) stays
  // marked, so the write that follows checks the catalog again (the guard,
  // a restore Copy's own check, ZeroForReuse's marks) and never writes a
  // held block in place. (`change` matters only to the hook: a spill's
  // restore writes too.)
  en::SlotLifecycle& slots = runner_->slots();
  const std::uint32_t slot = Slot(branch);
  if (!slots.usable(slot)) return;
  for (std::size_t s = 0; s < slots.stages(); ++s) {
    std::ignore = slots.live(slot, s).Unhint(*node_, paged().stream());
  }
}

}  // namespace llmp::runtime
