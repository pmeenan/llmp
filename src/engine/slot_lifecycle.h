// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The shared slot lifecycle (docs/engine.md, "The slot lifecycle";
// docs/engine-components.md, "Execution"): a runner's request slots and
// every verb that moves their state, written once, from the stages' state
// contracts (model/state_contract.h), where each family's runner wrote its
// own copy. Where those copies disagreed, the behaviour here is the
// reconciled one, recorded in engine.md.
//
// A slot holds one LiveState per stage: the target's (stage 0) and each
// drafter's, each a growing region of its stage's derived layout with its
// own spill file. At this interface a LiveState::Range's `region` names the
// stage. The slot also keeps its completed positions, whether it is
// spilled, adopted from a kept record (D-105) or mid-restore, a clean
// capacity refusal, and per stage its borrows (a reader holding that
// stage's state frozen: a drafter reading the target's KV) and what its
// spill file holds (SpillTrack, an incremental spill).
//
// Positions are the slot's committed positions: the target's, by which
// every stage's state is indexed. A step on the target (prefill, decode,
// score, a verify) starts at them; a drafter's step (a draft, which never
// commits) writes only its own stage, from wherever its catch-up starts,
// and never past one chunk bound of its stage beyond them (model_runner.h
// Admit). A verify's rows await Accept, which commits the kept ones;
// DiscardVerify undoes it whole; Settle runs what an accepted one owes.
// Closures come from the request cohort (request_cohort.h) over every
// stage's extents; a spilled slot is in none.
//
// What the runner (or the step orchestration) owes it:
// - RecordWrite before posting any job that may write a slot's state (the
//   first position it writes from, or the ranges a copy writes): an
//   incremental spill writes back only what a record covers.
// - SetPositions after a step that completed positions retired.
// - CheckActive before a slot's work; Fault / CheckFailedJob after a job
//   whose effect it cannot prove local (request_cohort.h's rules).
//
// Part of the engine core: no kernel library, every build profile.

#ifndef LLMP_ENGINE_SLOT_LIFECYCLE_H_
#define LLMP_ENGINE_SLOT_LIFECYCLE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "catalog/catalog.h"
#include "engine/live_state.h"
#include "engine/paged_node.h"
#include "engine/request_cohort.h"
#include "model/state_contract.h"

namespace llmp::engine {

class PagedWeights;

// One stage's state: the target's or a drafter's.
struct StageState {
  std::string name;  // "target", "mtp", "dspark", "assistant"
  model::StateLayoutDerived layout;
  // Its steps' own read alignment (0: the options'); its context is its
  // layout's.
  std::uint32_t read_align = 0;
};

struct SlotLifecycleOptions {
  std::string model;               // names it in refusals ("Gemma2")
  std::uint32_t slots = 1;         // 1 to kMaxRequestSlots
  std::vector<StageState> stages;  // [0] the target, then each drafter
  base::Sha256Digest spec{};       // the model spec's digest (kept_layout_id)
  std::uint32_t read_align = 256;  // ReserveStateThrough's default
  // Every stage's read classes per doubling of its reads past twice as many
  // alignments (execution::ReadCellsFor; 0: every alignment is a class).
  std::uint32_t read_buckets = 0;
  // Where each slot's stage spills: unnamed files in `spill_directory`
  // unless given.
  std::function<LiveState::SpillPlace(std::uint32_t slot, std::uint32_t stage)> spill_place;
  std::filesystem::path spill_directory;
  // A slot's state no longer matches what its runner derived from it
  // (retained features, a speculation cursor, pending rows): cleared,
  // spilled, restored from a checkpoint, adopted, overwritten by a copy or
  // discarded by a recovery.
  std::function<void(std::uint32_t slot)> invalidate;
  // Every plan and graph is to be dropped: a place moved, a recovery.
  std::function<void()> drop_plans;
  // Logical state was replaced or cleared, rather than merely spilled.
  // Position-to-cell metadata survives an ordinary spill/restore.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::function<void(std::uint32_t slot)> content_changed = {};
  // Invoked before slot state mutations, device copies, spills, restores, or
  // closure changes so any in-flight pipelined GPU step drains first.
  // `slot == UINT32_MAX` covers multi-slot operations; `preserve_state` is
  // true when the caller expects `slot`'s device state to match its committed
  // position (spill or checkpoint readback) rather than replacing it.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::function<Status(std::uint32_t slot, bool preserve_state)> before_content_change = {};
  // D-146: before a slot's blocks mapped from another become its own
  // (copied on write: before a swap's write-back, until R5's block-granular
  // spill, and when a cleared source's move off them is refused, R3e2's
  // fallback). What its retention entries claimed of them is the other
  // region's backing, which would then outlive the mapping: the runtime
  // ends those entries here (R5b2b's own entries too).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::function<void(std::uint32_t slot)> before_unshare = {};
  // R5b2b: before a slot whose clear could not move off blocks retention
  // claims keep (its move refused) takes them back: the runtime ends the
  // entries claiming any of `blocks`, so the slot's next growth is never
  // refused while they live (a mapping sharer copies its own, R3e1).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::function<void(std::span<const catalog::ExtentId> blocks)> release_claims = {};
  // R3e2: before a slot's state moves to another branch region (its
  // addresses change), between jobs: what binds them settled (no batch or
  // flight open, any pipelined step drained), or the move is refused
  // (nothing moved; a clear's sharers then copy its blocks instead).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::function<Status(std::uint32_t slot)> region_moving = {};
  // After its stages moved (once for all of them): every plan that binds
  // its state rebound to the new addresses, or dropped where it cannot be.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::function<void(std::uint32_t slot)> region_moved = {};
};

class SlotLifecycle;

// Opaque permission for the first reader behind one exact accepted prefix.
// It grants no ordinary frozen view and cannot be minted by a caller.
class StateBorrowPermit {
 private:
  friend class SlotLifecycle;
  const SlotLifecycle* owner_ = nullptr;
  std::uint32_t slot_ = 0;
  std::size_t reader_ = 0;
  std::uint64_t identity_ = 0;
};

// A borrow of one slot's stage (SlotLifecycle::Borrow): move-only, returned
// once (Return, or its destruction), and before its lifecycle is
// destroyed. A borrow from before a recovery (RecoverInPlace drops every
// borrow) returns nothing.
class StateBorrow {
 public:
  StateBorrow() = default;
  StateBorrow(const StateBorrow&) = delete;
  StateBorrow& operator=(const StateBorrow&) = delete;
  StateBorrow(StateBorrow&& other) noexcept { *this = std::move(other); }
  StateBorrow& operator=(StateBorrow&& other) noexcept;
  ~StateBorrow() { Return(); }
  void Return();
  bool held() const { return owner_ != nullptr; }
  std::uint32_t slot() const { return slot_; }
  std::size_t stage() const { return stage_; }
  std::optional<StateBorrowPermit> permit() const { return permit_; }

 private:
  friend class SlotLifecycle;
  SlotLifecycle* owner_ = nullptr;
  std::uint32_t slot_ = 0;
  std::size_t stage_ = 0;
  std::uint64_t epoch_ = 0;
  std::optional<std::size_t> ordered_reader_;
  std::optional<StateBorrowPermit> permit_;
};

class SlotLifecycle {
 public:
  using Range = LiveState::Range;  // `region`: the stage
  using CopyRetirement = LiveState::CopyRetirement;

  SlotLifecycle(PagedNode& node, SlotLifecycleOptions options, int owner, std::uint32_t stream);
  SlotLifecycle(const SlotLifecycle&) = delete;
  SlotLifecycle& operator=(const SlotLifecycle&) = delete;
  SlotLifecycle(SlotLifecycle&&) = delete;
  SlotLifecycle& operator=(SlotLifecycle&&) = delete;
  // Nothing is released here: Release, after the node's teardown.
  ~SlotLifecycle();

  // ------------------------------------------------------- the runner's life

  // Before the weights' places: every slot's every stage's region.
  Status Setup();
  // Once after setup and before registration, bind the prepared source recipe
  // into the same opaque layout used by checkpoints and durable kept records.
  // A null identity preserves the legacy layout byte for byte. No allocation.
  Status SealExecutionIdentity(const std::optional<base::Sha256Digest>& identity);
  // After the node's Start: each region's spill file. The caller pins
  // reserved_extents() with its weights' (Scheduler::PinPlaces).
  Status Register();
  std::vector<catalog::ExtentId> reserved_extents() const;
  // After the workspace: what every job leases beside the state (the
  // weights, the workspace, the runner's own memory), and the weights
  // CheckPlaces checks. Builds the closures.
  Status Bind(std::vector<catalog::ExtentId> shared, std::vector<const PagedWeights*> weights,
              std::vector<catalog::ExtentId> target_read_drafter_extents = {});
  // The bound weight sets (target first, optional drafters after).
  std::span<const PagedWeights* const> weight_sets() const noexcept { return weights_; }
  // M6 P5b4: exclude drafter weight sets (weights_[1..]) from execution_ and
  // CheckPlaces while the drafter weights are deferred past target commit.
  // `everything_` stays full so teardown/unwind/discard always see all extents;
  // `activation_everything()` omits drafter weights while deferred.
  Status SetDrafterDeferred(bool deferred);
  bool drafter_deferred() const noexcept { return drafter_deferred_; }
  const std::vector<catalog::ExtentId>& drafter_weight_extents() const noexcept {
    return drafter_weight_extents_;
  }
  const catalog::Closure& activation_everything() const {
    return (drafter_deferred_ && !drafter_weight_extents_.empty()) ? target_everything_
                                                                   : everything_;
  }
  Status CheckDrafterPlaces();
  // Stable-address workspace growth, before any new state/model work. New
  // cataloged extents become shared only after atomic request admission.
  // Capacity refusal preserves the old closures; unknown replacement faults
  // the cohort. No existing shared extent or cached address is removed.
  Status TryExtendShared(std::span<const catalog::ExtentId> additional,
                         bool* over_budget = nullptr);
  // Every region released (problems appended). Once, after teardown.
  void Release(providers::VmmProvider& memory, std::vector<std::string>& problems);

  // ---------------------------------------------------------------- views

  const catalog::Closure& everything() const { return everything_; }
  const catalog::Closure& fence() const { return fence_; }
  const catalog::Closure& execution() const { return execution_; }
  const catalog::Closure& slot_fence(std::uint32_t slot) const;
  // The debug-build invariant pass (docs/architecture.md "Step-boundary
  // invariant pass"), in two halves by thread.
  //
  // The driver's, after each step (SetPositions runs it): every slot has
  // one state per stage, and each passes LiveState::CheckInvariants. Reads
  // only the slots' own books; allocates only to report a violation.
  std::expected<void, std::string> CheckInvariants() const;
  // The catalog's thread, while the driver waits in a PagedNode::Call (the
  // pass issues one after each RefreshClosures and each completed Spill): each
  // state passes LiveState::CheckResidency for its slot's state (a spilled
  // one's state out of every closure, a slot `just_spilled` written back
  // whole), no extent is owned by two states (two slots, or two stages of
  // one), and none is also one of the slots' shared extents.
  std::expected<void, std::string> CheckResidency(
      const catalog::Catalog& catalog, const scheduler::Scheduler& scheduler,
      std::optional<std::uint32_t> just_spilled = std::nullopt) const;
  std::uint32_t slots() const { return options_.slots; }
  std::size_t stages() const { return options_.stages.size(); }
  const model::StateLayoutDerived& layout(std::size_t stage) const {
    return options_.stages.at(stage).layout;
  }
  // The target's own read alignment, and a stage's (ReserveStateThrough's
  // default for a step on it).
  std::uint32_t read_align() const { return read_align(0); }
  std::uint32_t read_align(std::size_t stage) const {
    const std::uint32_t own = options_.stages.at(stage).read_align;
    return own != 0 ? own : options_.read_align;
  }
  // The read classes per doubling every stage's steps read at
  // (execution::ReadCellsFor).
  std::uint32_t read_buckets() const { return options_.read_buckets; }
  std::uint32_t context(std::size_t stage) const { return layout(stage).context; }
  SlotMask active() const { return cohort_.active(); }
  bool faulted() const { return cohort_.faulted(); }
  // D-105: what a kept record's layout must be (model::KeptLayoutId).
  const std::string& kept_layout_id() const { return kept_layout_id_; }
  // A slot's stage's live state, for its steps (Use is through
  // ReserveStateThrough; a verify's snapshot is the stage's own).
  LiveState& live(std::uint32_t slot, std::size_t stage);
  const LiveState& live(std::uint32_t slot, std::size_t stage) const;
  // Every slot's used extents, kept zeroed backing, own blocks a clear or
  // trim left to their other holders (D-146: never victims, but teardown
  // evicts them with the rest), and the extents of resident slots an
  // incremental write-back may skip (unchanged since their spill file last
  // held them).
  std::vector<catalog::ExtentId> state() const;
  std::vector<catalog::ExtentId> kept_state() const;
  std::vector<catalog::ExtentId> detached_state() const;
  std::vector<catalog::ExtentId> unchanged_state() const;
  // R3e2's branch regions a stage has beyond its slots' (retired ones
  // holding blocks others keep, and free ones), and how many hold any.
  std::size_t region_holders(std::size_t stage) const;
  // R5b2b: the blocks retired regions keep for their other holders (an
  // entry's claim outliving its branch), which CollectRetiredState takes
  // back once the last holder ended.
  std::vector<catalog::ExtentId> retired_extents() const;
  void CollectRetiredState();
  std::size_t retired_regions(std::size_t stage) const;
  // R5b4: the snapshot pack regions (LiveState::snapshot_pack), and the
  // extents their entries' packed private parts hold.
  std::size_t snapshot_packs() const;
  std::size_t snapshot_pack_extents() const;
  // How clears left blocks others hold: moved off them, or (the move
  // refused) had their sharers copy them.
  struct ReleaseStats {
    std::uint64_t moved = 0;
    std::uint64_t copied = 0;
    // Whole restores refused for room beside their old state whose moves
    // were made final to grow once more (R3e2b).
    std::uint64_t committed_to_fit = 0;
  };
  const ReleaseStats& release_stats() const { return release_stats_; }
  // A diagnostic for timing a move against R3e1's copy (R3e2b's A/B arm;
  // never set in serving): every move refused, so a cleared source's
  // sharers copy its blocks instead.
  void set_refuse_moves(bool on) { refuse_moves_ = on; }

  std::uint32_t positions(std::uint32_t slot) const;
  bool spilled(std::uint32_t slot) const;
  bool adopted(std::uint32_t slot) const;
  bool restoring(std::uint32_t slot) const;
  // Some stage is borrowed; the stage is.
  bool borrowed(std::uint32_t slot) const;
  // M6 R5b2f: whether the slot maps a block whose home is a spilled
  // slot's own extent (its spill releases those, ReleaseOrphanedHomes;
  // a move onto the entry store does not, so it leaves such a slot to
  // its file).
  bool maps_spilled_home(std::uint32_t slot) const;
  bool borrowed(std::uint32_t index, std::size_t stage) const;
  // A verify awaits its Accept in some stage; its rows (0: none).
  bool verify_pending(std::uint32_t slot) const;
  std::uint32_t verify_rows(std::uint32_t slot) const;
  // A verify's restore or commit is still owed in some stage.
  bool owed(std::uint32_t slot) const;
  // The last growth or restore was a clean capacity refusal: the state is
  // as it was (with any fresh zero pages), and may be retried once room is
  // made (Llm::StateRefusedFor).
  bool state_refused(std::uint32_t slot) const;
  void ForgetRefusal(std::uint32_t slot);
  // No stage quarantined, the cohort healthy, no restore pending.
  bool usable(std::uint32_t slot) const;
  // A healthy spilled prefix may be hydrated. It is still not execution-ready.
  bool restorable(std::uint32_t slot) const;
  // The request open on the stream leases its state now.
  bool held(std::uint32_t slot) const;
  // D-105: its spill files hold all of its state, settled, as written last
  // (nothing recorded since a spill, a write-back or an adopted restore).
  bool kept_whole(std::uint32_t slot) const;
  std::uint64_t used_bytes(std::uint32_t slot) const;
  std::uint64_t refused_bytes(std::uint32_t slot) const;
  // What its spill files hold while spilled (whole extents).
  std::uint64_t spilled_bytes(std::uint32_t slot) const;
  // What its spill files occupy on disk while it is not spilled: an
  // incremental spill keeps them past a restore (0 while spilled).
  std::uint64_t retained_spill_bytes(std::uint32_t slot) const;
  // What a Spill now would write (0 while spilled).
  std::uint64_t spill_write_bytes(std::uint32_t slot) const;
  // A spill of the slot sized block by block (LiveState::SizeSpill, every
  // stage), `own` the claims of the entries its spill drops first; none
  // for a spilled slot.
  std::expected<LiveState::SpillSizes, std::string> SizeSpill(
      std::uint32_t slot, std::span<const catalog::ClaimId> own) const;
  // What its spill files would hold once spilled (spilled_bytes): every
  // used extent whole; none for a spilled slot.
  std::uint64_t spill_file_bytes(std::uint32_t slot) const;

  // ---------------------------------------------------------------- verbs

  // Between completed units. Refused if it drops a slot whose state has
  // work in flight that needs its closure: a pending restore, a borrow, a
  // verify awaiting its Accept. An unchanged selection inside an open
  // request keeps its closure.
  Status SelectSlots(std::span<const std::uint32_t> slots);
  // Within its own request (several active slots: the held one): its
  // state zeroed for reuse, its peers protected, then discarded; positions
  // and every pending restore, adoption and refusal reset. Clean orphaned
  // blocks mapped from a spilled source are released unwritten (best effort).
  Status Clear(std::uint32_t index);
  // Completed owners can release and reacquire the request lease together.
  Status ClearMany(std::span<const std::uint32_t> indices);
  // A slot not leased by the open request: its state discarded. Clean
  // orphaned blocks mapped from a spilled source are released unwritten;
  // unsaved ones are written back only when `may_write` is true (charged
  // by the caller under D-055). Orphan release is best effort once the
  // slot itself is discarded and reset.
  Status ClearIdle(std::uint32_t index, bool may_write = false);
  // Out of every closure, then what changed since its spill files last
  // held it written back and its backing released. Refused while a
  // restore is pending, a verify awaits its Accept or it is borrowed. A
  // slot whose verify still owes a restore or commit (in any stage) is
  // written whole by the next spill (what runs it may record no write).
  Status Spill(std::uint32_t index);
  // A slot not spilled gives back the disk its spill files hold
  // (LiveState::ReleaseSpillFile); its state stays, and its next spill
  // writes it whole. Refused while spilled, restoring, borrowed or while a
  // verify awaits its Accept.
  Status ReleaseSpillFiles(std::uint32_t index);
  // A spilled slot's state back, at the generations it was written at, or
  // an adopted one read from its kept files; a clean capacity refusal
  // leaves it spilled (state_refused). Refused while a restore is pending.
  Status Restore(std::uint32_t index);
  // Backs what a step on `stage` reads through `positions` positions: a
  // target's step (stage 0), which may write every stage (a drafter's
  // feature taps), backs every stage, the target at `read_align` (0: its
  // own) and each drafter at its own, through its context at most; a
  // drafter's step backs its own stage alone. Refused while a restore is
  // pending, a verify awaits its Accept, or a stage it grows is borrowed.
  Status ReserveStateThrough(std::uint32_t index, std::uint32_t positions,
                             std::uint32_t read_align = 0, std::size_t stage = 0);
  // Optional growth for a known next chunk (LiveState::Prepare), submitted
  // before the current job: the fresh zero extents of the stages a step on
  // `stage` grows (as ReserveStateThrough) through `positions` positions
  // at `read_align` (0: the stage's own), never published as used
  // (ReserveStateThrough's Use alone does), never recorded as written.
  // True if any stage submitted some; false (nothing submitted) when the
  // slot may not grow now or nothing is eligible. FinishPreparations
  // drains it after the current job's fence, before anything else changes
  // the state.
  std::expected<bool, std::string> PrepareThrough(std::uint32_t index, std::uint32_t positions,
                                                  std::uint32_t read_align = 0,
                                                  std::size_t stage = 0);
  // After the current job's fence: every slot's every stage's preparation
  // drained (cancelled if `cancel`); the first problem. One that cannot
  // prove its retirement keeps its ticket (LiveState::FinishPreparation).
  Status FinishPreparations(bool cancel = false);
  // A turn checkpoint's pages: every used page later positions may write
  // (CheckpointPages over each stage's CheckpointWrites). Refused unless
  // the slot is active, usable and settled (no verify pending or owed).
  std::expected<std::vector<Range>, std::string> CheckpointRanges(std::uint32_t index,
                                                                  std::uint32_t positions) const;
  std::expected<std::vector<Range>, std::string> MutableCheckpointRanges(
      std::uint32_t index, std::uint32_t positions) const;
  // A restored footprint: whole extents of the stages' layouts in
  // (stage, offset) order, covering what `positions` positions read, empty
  // at none.
  Status ValidateFootprint(std::uint32_t positions, std::span<const Range> footprint) const;
  // A checkpoint's restore, in three steps: Prepare (the layout ID and
  // footprint checked; refused until a verify's owed restore or commit is
  // settled, which would otherwise run over the checkpoint's bytes; the
  // state made exactly the footprint, its peers protected; a clean capacity
  // refusal leaves it as it was, invalidating nothing, a stage that moved
  // off shared state back in its old region, R3e2b; a whole one refused
  // beside its old state releases that and grows once more), Copy each page in
  // (CopyState to the device), then Complete (refused until every page the
  // checkpoint holds was copied in, in order).
  // `needed_override`: when non-empty (and `full_footprint` is false), the
  // exact ranges CompleteRestore requires CopyState to write (R5b5: a packed
  // snapshot entry's shared whole blocks and packed copy slices).
  Status PrepareRestore(std::uint32_t index, std::uint32_t positions,
                        std::span<const Range> footprint, std::string_view source_layout,
                        bool full_footprint = false, bool mutable_ranges = false,
                        std::span<const Range> needed_override = {});
  Status CompleteRestore(std::uint32_t index, std::uint32_t positions);
  // Packed copies between the slot's state and pinned host memory: to the
  // host outside a restore, to the device only within one; refused while a
  // verify awaits its Accept or owes a restore or commit. A failed copy
  // to the device quarantines the slot; one of unproven completion faults
  // the cohort (the caller keeps `pinned` then).
  Status CopyState(std::uint32_t index, void* pinned, std::span<const Range> ranges, bool to_host,
                   CopyRetirement* retirement = nullptr,
                   const std::function<void()>& meanwhile = {});
  // D-146: `index`'s state becomes a fork of `from`'s whole state at
  // `from`'s positions, which it takes (from resident, usable and settled;
  // `index` active and not borrowed, restoring or owing a verify). Per
  // stage, the extents shareable at `settled[s]` (the stage's own count:
  // the target's positions, a catch-up drafter's min(positions, cursor),
  // DecodingOrchestrator::Settled) are mapped from `from`
  // (LiveState::Adopt), the rest of `from`'s initialized state copied
  // device to device (model::ForkCopies at the positions); a layout with
  // no extent grain copies it all. `from` is unchanged. The held request
  // ends first (the next step opens one). A refusal or known failure
  // leaves `index` empty at 0 positions (a miss; state_refused when its
  // private extents were refused for capacity); an unproven one
  // quarantines it.
  Status Fork(std::uint32_t index, std::uint32_t from, std::span<const std::uint32_t> settled);
  // R5b2b: `index`'s state becomes a fork of retained entry `entry` (its
  // retention claim) at `positions` (at most the entry's count), wherever
  // the entry's state lives: its source branch's region, still in use or
  // moved on (a retired holder keeping what the claim holds). The extents
  // shareable at `positions` are mapped (the claim's blocks), the rest of
  // the footprint copied from the entry's private part (its claimed
  // extents past the last whole block: committed rows below its count,
  // which no later write of its branch reaches) device to device, each
  // copy from the region holding its extent (R5b3: a nested fork's private
  // part may rest in several); cells from `positions` on are zero. One
  // stage of state blocks: a per-position layout (PerPositionOnly) forks
  // at any prefix; a snapshot contract only at `sealed` (its entry's
  // SnapshotEntry). `sealed` is the entry's own count (the rows its claim
  // sealed): a fork past it is refused, since its private extents may hold
  // a later turn's rows there. Outcomes as Fork's (a gone entry is a miss).
  // `stage_sealed` (R5b6): per-stage sealed counts for multi-stage entries
  // (empty: single-stage entry, `stage_sealed = {sealed}`). Each drafter
  // stage is forked at `min(positions, stage_sealed[s])` (skipped when 0,
  // or when a packed/snapshot drafter cannot fork shorter than its count);
  // the caller resets the drafters after the fork as Fork's does.
  Status ForkEntry(std::uint32_t index, catalog::ClaimId entry, std::uint32_t positions,
                   std::uint32_t sealed, std::span<const std::uint32_t> stage_sealed = {});
  // R5b3: a snapshot contract's entry (rings, recurrent, compressed
  // state), published at `index`'s positions (an input's end): one claim
  // over the extents shareable there, left in place and sealed (the
  // slot's guard raised to its positions), and the rest of its footprint
  // there, copied into a region of its own (ForkCopies: committed cells
  // and the mutable snapshot, the rest zero), which the claim then holds
  // alone (detached, a retired region collected once the entry ends).
  // ForkEntry at exactly its count restores it; the slot is unchanged.
  // One stage of state blocks, resident, usable and settled; the held
  // request ends for the copies and opens again. Refused before any copy
  // when the extents its claim would hold (shared and copied) pass
  // `max_bytes` (the retained-state cap the entry must fit).
  //
  // R5b4: the copied part holds the used cells only, packed (PackSnapshot)
  // into free extents of a pack region several entries share (a region
  // holder marked LiveState::snapshot_pack, made only when none has room),
  // not whole extents per tensor tail; ForkEntry reads it back from there,
  // at the entry's own count only (the packing is that count's).
  std::expected<catalog::ClaimId, std::string> SnapshotEntry(std::uint32_t index,
                                                             std::uint64_t max_bytes = UINT64_MAX);
  // R5b6: multi-stage overload; each stage `s` is snapshotted at its own
  // settled count `settled[s]` (<= slot's positions; a catch-up drafter's
  // min(positions, cursor); 0 skips the stage), all claimed under one
  // ClaimId.
  std::expected<catalog::ClaimId, std::string> SnapshotEntry(std::uint32_t index,
                                                             std::span<const std::uint32_t> settled,
                                                             std::uint64_t max_bytes = UINT64_MAX);
  // R5b4: a snapshot entry's private part packed: its copies (ForkCopies'
  // ranges at the entry's count, ascending) laid end to end in pack space,
  // each starting on a kPackAlign boundary, split where pack space crosses
  // an extent (a pack's extents need not be adjacent in its region): pack
  // byte p lies in the entry's (p / extent)-th pack extent, ascending by
  // index. SnapshotEntry and ForkEntry both derive it from the count, so
  // nothing records it.
  static constexpr std::uint64_t kPackAlign = 256;
  struct PackedCopy {
    std::uint64_t offset = 0;  // in the stage's layout
    std::uint64_t pack = 0;    // in pack space
    std::uint64_t bytes = 0;
  };
  static std::vector<PackedCopy> PackSnapshot(std::span<const Range> copies);
  // The pack extents `packed` needs.
  static std::size_t PackedExtents(std::span<const PackedCopy> packed);
  // R5b2c: a retained entry's state as the entry store takes it, from
  // wherever its claim's extents live (as ForkEntry finds them): for a
  // per-position contract, each extent of its footprint at `sealed` in
  // offset order; for a snapshot contract (R5b5), its shared whole blocks
  // at `sealed` in offset order followed by its packed private extents in
  // pack-extent order (packed = true, bytes = used bytes in that pack
  // extent, index = region index in the pack).
  struct EntryExtent {
    std::uint32_t stage = 0;  // stage index owning this extent (or its pack pool)
    std::uint64_t index = 0;  // in the stage's (or pack's) region
    catalog::ExtentId id{};
    std::uint64_t bytes = 0;
    bool whole = false;
    bool packed = false;
    std::uint64_t lineage = 0;
    std::uint64_t generation = 0;
  };
  std::expected<std::vector<EntryExtent>, std::string> EntryExtents(
      catalog::ClaimId entry, std::uint32_t sealed,
      std::span<const std::uint32_t> stage_counts = {});
  // One of them copied to pinned host memory (its `bytes`), from the region
  // holding it, after every slot's pipelined step drained; the held request
  // ends first. Retirement as CopyState's.
  Status CopyEntryExtent(const EntryExtent& extent, void* pinned,
                         CopyRetirement* retirement = nullptr);
  // What a restore of an entry's state at `positions` (at most its count)
  // writes: its footprint there (whole extents, offset order,
  // PrepareRestore's), each footprint range's extent index, and of each
  // shareable extent whether it is stored whole (`whole`, kept whole in
  // `keeps`); for a per-position contract, each non-whole extent's kept
  // ForkCopies rows (`keeps`); for a snapshot contract (R5b5), the packed
  // copy slices (`is_packed`, `packed`, `pack_extents`).
  struct EntryRestore {
    std::vector<Range> footprint;
    std::vector<std::uint64_t> extents;
    std::vector<bool> whole;
    std::vector<std::vector<Range>> keeps;  // per footprint range, offsets in the stage
    bool is_packed = false;
    std::vector<PackedCopy> packed;
    std::size_t pack_extents = 0;
  };
  // `force_packed` (R5b6): treat a per-position layout as packed (a
  // shared-prefix entry created via SnapshotEntry).
  std::expected<EntryRestore, std::string> EntryRestorePlan(std::uint32_t positions,
                                                            bool force_packed = false) const;
  // R5b2f2: per-stage variant for multi-stage entries.
  std::expected<EntryRestore, std::string> EntryRestorePlan(std::uint32_t stage,
                                                            std::uint32_t positions,
                                                            bool force_packed) const;
  // Slot `index`'s `stage` extents at `extents` (region indices): each
  // one's catalog extent and content generation now (a restored block's
  // provenance, R5b2c/R5b2f2).
  std::expected<std::vector<std::pair<catalog::ExtentId, std::uint64_t>>, std::string>
  BlockGenerations(std::uint32_t index, std::span<const std::uint64_t> extents,
                   std::uint32_t stage = 0);
  // R5b2f2: live own and aliased extents of a non-spilled slot (for
  // plan-time shared-block group credit across resident holders).
  struct LiveBlockSets {
    std::vector<catalog::ExtentId> own;
    std::vector<catalog::ExtentId> mapped;
  };
  LiveBlockSets LiveBlocksOf(std::uint32_t slot) const;
  // Which of `ids` are still cataloged (a freed extent's identity is never
  // issued again: base::Id's generation).
  std::vector<bool> Cataloged(std::span<const catalog::ExtentId> ids);
  // A layout whose every item holds non-replayable cells per position:
  // its state at m is its first m cells, so any prefix of an entry is one
  // (full-attention KV, retention-policy.md "Restore boundaries").
  static bool PerPositionOnly(const model::StateLayoutDerived& layout);
  // Every block the slot maps from another region made private (copy on
  // write, recorded as written): before a swap's write-back, which the
  // catalog refuses for a block mapped elsewhere (until R5's block-granular
  // spill). The held request ends first. A failure quarantines the slot
  // (its state is lost).
  Status Unshare(std::uint32_t index);
  // At retirement, once the stream's fence proved its work ended: every
  // slot's blocks mapped from another slot unmapped, no copy (D-146), so
  // the node's teardown finds no alias place left.
  Status DropMappedAfterFence();
  // A kept conversation (D-105) into an empty, idle slot: its layout ID
  // and footprint checked; spilled until Restore reads it.
  Status Adopt(std::uint32_t index, std::uint32_t positions, std::span<const Range> footprint,
               std::string_view source_layout);
  // Every weight and state extent still pinned at its registered place
  // (D-090); refused, every plan dropped, if one moved.
  Status CheckPlaces();
  // A swap's write-back completed (`whole`: every resident slot's state is
  // in its spill files), or did not. A slot mid-restore, unusable, or with
  // a verify awaiting its Accept or owing a restore or commit in any stage
  // is not counted as held by its files.
  void StateWrittenBack(bool whole);
  // D-102's hang recovery, rung 2, after the stream was fenced and the
  // launch's retirement proven by the caller, with no request open: each
  // spilled slot untouched since is kept, every slot the failure may have
  // touched discarded (`before_discard` told first: its kept record goes),
  // and so is every slot whose verify awaits its Accept or whose checkpoint
  // restore is pending (the failure may have skipped them), the fault
  // lifted, every borrow dropped, the default request selected, plans
  // dropped. The slots discarded.
  std::expected<SlotMask, std::string> RecoverInPlace(
      const std::function<void(std::uint32_t slot)>& before_discard = {});
  // An incremental spill's split of a stage's extents.
  void SplitForSpill(std::uint32_t index, std::size_t s, std::vector<catalog::ExtentId>& written,
                     std::vector<catalog::ExtentId>& unchanged) const;

  // ------------------------------------------------- what steps tell it

  // Before a slot's work: bound, provisioned, resident, active (several
  // only under the held request), every stage usable, no checkpoint
  // restore between its Prepare and Complete.
  Status CheckActive(std::uint32_t index) const;
  // Before posting a job that may write the slot's state from `position`
  // on (every stage), or a copy that writes `ranges`. Refused for a
  // spilled (or adopted, unread) slot, which no job may write. With
  // `stage`, a step of that stage: it writes the others only from the
  // slot's positions on, which D-146's guard checks there (its record for
  // incremental spill still covers every stage from `position`).
  static constexpr std::size_t kEveryStage = std::numeric_limits<std::size_t>::max();
  Status RecordWrite(std::uint32_t index, std::uint32_t position, std::size_t stage = kEveryStage);
  Status RecordWrite(std::uint32_t index, std::span<const Range> ranges);
  // After a step's completed positions retired. Refused mid-restore or
  // while spilled.
  Status CheckPositions(std::uint32_t index, std::uint32_t positions) const;
  Status SetPositions(std::uint32_t index, std::uint32_t positions);
  // Validate every cursor before publishing any owner.
  Status SetPositions(std::span<const std::pair<std::uint32_t, std::uint32_t>> positions);
  // A reader (an assistant drafting from the target's KV) holds a slot's
  // stage frozen until the borrow returns: no growth of that stage, and no
  // clear, spill, restore or copy in of the slot, nor a selection dropping
  // it; its other stages may grow (the reader's own). Refused until a
  // verify is accepted and what it owes has run (the state is not yet the
  // kept rows').
  std::expected<StateBorrow, std::string> Borrow(std::uint32_t index, std::size_t stage = 0);

  std::expected<StateBorrow, std::string> BorrowAfterOwed(std::uint32_t index, std::size_t reader,
                                                          std::uint32_t past, std::uint32_t rows);
  Status CheckBorrowPermit(const StateBorrowPermit& permit, std::uint32_t index, std::size_t reader,
                           std::uint32_t past, std::uint32_t rows) const;

  // ------------------------------------------------------------ a verify
  //
  // A verify's step (ModelRunner::RunStep, phase kVerify) saves what it
  // writes in each stage (model::WritesFor) and leaves its rows awaiting
  // Accept in every stage it writes (the target, a drafter's feature taps)
  // or that commits, whether or not it saved anything there.

  // Its first `keep` rows (1 to its rows) stay in every stage: the rest's
  // saved bytes are owed back, then each stage's commit, queued before the
  // next job's own work (or now, by Settle); the positions advance by
  // `keep`. Refused, with nothing changed, unless every verifying stage is
  // usable and awaits a verify of the same rows.
  Status Accept(std::uint32_t index, std::uint32_t keep);
  // The verify undone whole in every stage (nothing kept, nothing
  // committed), now, as a job of its own; the positions stay.
  Status DiscardVerify(std::uint32_t index);
  // What an accepted verify owes (its restores, then its commits), now, as
  // a job of its own over the execution closure. A failure checks the job
  // (CheckFailedJob); a stage it quarantined faults the cohort (the shared
  // stream's work is unproven).
  Status Settle(std::uint32_t index);
  Status FlushOwed(std::span<const std::uint32_t> indices, std::string_view boundary);
  // Common boundary for RunStep and standalone Settle. A PlanStep remains
  // alive across prepare/queue/retirement; private control staging cannot
  // be reused until CompleteOwed. All stages' numeric work precedes controls.
  Status PrepareOwed(std::uint32_t index);
  std::uint32_t OwedCommitKeep(std::uint32_t index, std::uint16_t stage) const;
  Status PrepareOwedExcluding(std::uint32_t index, std::uint16_t skip_stage);
  struct OwedQueued {
    LiveState::Queued result;
    bool wrote = false;
  };
  OwedQueued QueueOwed(std::uint32_t index, providers::NativeStream stream);
  OwedQueued QueueOwedExcluding(std::uint32_t index, std::uint16_t skip_stage,
                                providers::NativeStream stream, bool mark_borrowed = true);
  void FinishBatchedCommit(std::uint32_t index, std::uint16_t stage);
  Status CompleteOwed(std::uint32_t index, bool success,
                      CopyRetirement retirement = CopyRetirement::kProven);
  // Prevalidate every completed consumer/owner before publishing any mirror.
  Status CompleteOwed(std::span<const std::uint32_t> indices, bool success,
                      CopyRetirement retirement = CopyRetirement::kProven);
  // Quarantine exactly these admitted owners after partial/invalid publication.
  void QuarantineOwners(std::span<const std::uint32_t> indices);
  // Every slot quarantined until RecoverInPlace.
  void Fault();
  // After a failed job: request_cohort.h's CheckFailedJob.
  void CheckFailedJob();
  // The closures rebuilt, the held request refreshed to the execution
  // closure over `protect` (default: the active slots).
  Status RefreshClosures(SlotMask protect);
  Status RefreshClosures() { return RefreshClosures(cohort_.active()); }

 private:
  friend class StateBorrow;
  friend struct SlotLifecycleTestAccess;  // tests corrupt the books to prove the audit fires
  struct Stage {
    std::unique_ptr<LiveState> live;
    SpillTrack track;
    std::uint32_t borrows = 0;  // includes guards reserved behind an owed prefix
    std::uint32_t reserved_through = 0;
    std::uint32_t reserved_align = 0;
    struct OrderedBorrow {
      std::uint64_t identity = 0, prefix_epoch = 0;
      std::uint32_t positions = 0, past = 0, rows = 0;
      bool active = false, prefix_queued = false;
    };
    std::optional<OrderedBorrow> ordered_borrow;  // this stage reads target stage 0
    // Kept from the process before (D-105): what its spill file holds,
    // until Restore reads it.
    std::vector<Range> adopted;
  };
  struct Slot {
    std::uint32_t index = 0;
    std::vector<Stage> stages;
    catalog::Closure fence;
    std::uint32_t positions = 0;
    std::uint64_t accepted_epoch = 0;
    bool spilled = false;
    bool state_refused = false;
    std::uint64_t adopted_bytes = 0;
    std::optional<std::uint32_t> restoring;  // its positions
    std::vector<Range> restore_needed;       // region: the stage
    std::vector<std::uint64_t> restored_bytes;
  };

  std::expected<Slot*, std::string> Find(std::uint32_t slot);
  std::expected<const Slot*, std::string> Find(std::uint32_t slot) const;
  // Spill's (M6 R5b2e) and Clear/ClearIdle's (F79): the blocks slot `index`
  // unmapped (by stage) whose home is a spilled slot's own extent that no
  // holder keeps any more. Clean (saved-current) blocks are released
  // unwritten; unsaved ones are written back to their home's spill file only
  // when `may_write` is true (and cleared from the home's SpillTrack, or
  // marked Lost on failure).
  Status ReleaseOrphanedHomes(std::uint32_t index,
                              std::span<const std::vector<catalog::ExtentId>> unmapped,
                              bool may_write);
  // Each aliased stage's mapped blocks (empty vector if no stage is aliased).
  std::vector<std::vector<catalog::ExtentId>> CaptureMapped(const Slot& slot) const;
  // Of the blocks slot `index` maps (by stage), those whose home is a
  // spilled slot's own extent.
  std::vector<catalog::ExtentId> SpilledHomes(
      std::uint32_t index, std::span<const std::vector<catalog::ExtentId>> mapped) const;
  std::vector<LiveState*> AllStates();
  static std::vector<LiveState*> StatesOf(Slot& slot);
  // The execution closure and every extent of `slot`'s stages, protected
  // while one stage grows beside another's fresh extents; with a restore's
  // `pending` moves, their old regions too (kept whole until the move is
  // final, never a victim of the growth).
  struct PendingMove;
  Status KeepFor(const Slot& slot, catalog::Closure& keep,
                 std::span<const PendingMove> pending = {});
  static void Quarantine(Slot& slot);
  static void InvalidateReserved(Slot& slot);
  static Status ResetSlot(Slot& slot);
  std::unexpected<std::string> Refuse(std::string_view what) const;
  bool Usable(const Slot& slot) const;
  static bool Borrowed(const Slot& slot);
  // The stages a step on `stage` grows (every one for the target's).
  std::vector<std::size_t> GrownBy(std::size_t stage) const;
  std::expected<StateBorrow, std::string> ReserveOrderedBorrow(std::uint32_t index,
                                                               std::size_t reader,
                                                               std::uint32_t past,
                                                               std::uint32_t rows);
  void Return(std::uint32_t index, std::size_t stage, std::uint64_t epoch,
              std::optional<std::size_t> ordered_reader);
  // No stage's verify awaits its Accept or owes a restore or commit.
  static bool Settled(const Slot& slot);
  // R3e2's branch regions (docs/state-block-sharing.md): a slot's stage
  // moves off blocks others hold to another region instead of its sharers
  // copying them. MoveOff swaps the stage's regions with a free holder's
  // (collected from the retired ones, else a new region reserved,
  // registered and pinned), once the runner settled what binds them
  // (region_moving), and returns the holder, which now keeps the old
  // region. The caller rebinds the slot's plans once all its stages moved
  // (region_moved).
  // `name_later`: a restore's move (R3e2b), its named spill file left
  // under its temporary name for CommitMoves or UndoMoves; the place given.
  std::expected<LiveState*, std::string> MoveOff(Slot& slot, std::size_t stage,
                                                 LiveState::SpillPlace* name_later = nullptr);
  // A free region holder of `stage` (none of its blocks held, nothing
  // used), made (spill file in `directory`, places pinned) when none is.
  // Snapshot packs need whole extents even for a sub-extent drafter.
  std::expected<LiveState*, std::string> FreeHolder(std::size_t stage,
                                                    const std::filesystem::path& directory,
                                                    std::size_t pack_extents = 0);
  // A region holder no slot will use: its regions released (no
  // reservation, catalog extent or host charge left), or kept for teardown
  // where that cleanup is not proven.
  void Retire(std::unique_ptr<LiveState> holder);
  // After a clear or discard: each stage left holding blocks others keep
  // (detached, after collecting what its holders let go) moves off them;
  // where a move is refused the slots mapping them copy them instead
  // (ReleaseSharers), so the slot's next growth is never refused.
  Status MoveOffHeld(Slot& slot, SlotMask retiring = 0);
  // R3e1's release: the slots that map `slot`'s detached blocks copy them
  // on write, so its offsets grow again. Ends the held request if it
  // copies; a failed copy quarantines that sharer.
  Status ReleaseSharers(Slot& slot, SlotMask retiring);
  // A restore's move not yet final (R3e2b): the stage's old region, kept
  // whole by its holder `from` until the restore's growth is granted, and
  // the slot's spill place (a named file still under its temporary name).
  struct PendingMove {
    std::size_t stage = 0;
    LiveState* from = nullptr;
    LiveState::SpillPlace place;
    // The stage's spill record before the move, restored by an undo.
    SpillTrack track;
  };
  // A restore that reaches shared state in `stages`: each moves off (into
  // `pending`), its new region forked from the old one at the restore's
  // count over `footprint` (shareable blocks mapped, the rest copied)
  // unless the restore writes it `whole`; the old one stays whole for
  // CommitMoves or UndoMoves. Ends and reopens the held request. `rebound`:
  // the slot's plans now bind the new addresses (all stages moved);
  // `over_budget`: a refused fork was a clean capacity refusal.
  Status MoveForRestore(Slot& slot, std::span<const std::size_t> stages, std::uint32_t positions,
                        std::span<const Range> footprint, bool whole,
                        std::vector<PendingMove>& pending, bool& rebound, bool& over_budget);
  // A restore's moves made final: each new file named, each old region's
  // state released (its blocks other holders keep left to them).
  void CommitMoves(Slot& slot, std::vector<PendingMove>& pending);
  // A restore's moves undone, in reverse: each stage back in its old
  // region, the new one's state discarded and its file's temporary name
  // removed (a free region again), the plans rebound back if `rebound`.
  // False when some stage could not go back (its request not ended, its
  // regions not swapped: neither seen): those moves are committed and the
  // slot's state is lost (the caller quarantines it). Ends and reopens the
  // held request.
  bool UndoMoves(Slot& slot, std::vector<PendingMove>& pending, bool rebound);
  // Retired regions whose holders all let go become free (their blocks
  // collected, their kept zero backing released).
  void CollectRetired(std::size_t stage);
  // Every block `slot` maps from another made its own (copied on write).
  // Ends and reopens the held request; a failure quarantines the state.
  Status UnshareSlot(std::uint32_t index, Slot& slot);
  void Reopen(bool held, std::string_view what);
  // CheckActive, or within a checkpoint restore (its copies in and its
  // completion).
  Status Ready(std::uint32_t index, bool within_restore) const;
  // CheckResidency through a Call, once the slots are bound and healthy
  // (LLMP_INVARIANT_PASS runs it).
  std::expected<void, std::string> ResidencyPass(std::optional<std::uint32_t> just_spilled) const;

  PagedNode& node_;
  SlotLifecycleOptions options_;
  int owner_;
  std::uint32_t stream_;
  // Every candidate closure, including the per-slot fences, dies before
  // this replacement payment is refunded.
  std::shared_ptr<const void> shared_payment_;
  RequestCohort cohort_;
  std::vector<Slot> slots_;
  // R3e2: per stage, the region holders no slot uses (retired or free).
  std::vector<std::vector<std::unique_ptr<LiveState>>> pool_;
  // Regions reserved after Run that failed to register: released at
  // teardown, never used.
  std::vector<std::unique_ptr<LiveState>> unusable_;
  ReleaseStats release_stats_;
  bool refuse_moves_ = false;
  std::vector<catalog::ExtentId> shared_;
  std::vector<catalog::ExtentId> drafter_weight_extents_;
  std::vector<catalog::ExtentId> target_read_drafter_extents_;
  std::vector<const PagedWeights*> weights_;
  catalog::Closure everything_, target_everything_, fence_, execution_;
  bool drafter_deferred_ = false;
  std::optional<std::uint64_t> places_clean_;
  std::string kept_layout_id_;
  std::uint64_t borrow_identity_ = 0;
  std::uint64_t borrow_epoch_ = 1;  // bumped by RecoverInPlace
  bool setup_ = false, registered_ = false, bound_ = false, released_ = false;
  bool execution_sealed_ = false;
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_SLOT_LIFECYCLE_H_
