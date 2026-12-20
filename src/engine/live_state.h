// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A model's conversation state on a paged node (docs/engine.md), the part
// of a runner that holds what a conversation has computed:
//
// - Regions of live state (D-068: the target's caches and recurrent state,
//   then a drafter's), each laid out by the model (model/*.h) and reserved at
//   setup before the weights' places, so a closure (sorted by identity)
//   restores the state before paging the weights in. Every extent is
//   kPreserve with a write-back place, a 2 MiB range of one direct-I/O
//   spill file (numbered across the regions; unnamed, or a named
//   owner-only file kept across a restart, D-105): evicting it writes it
//   back through the zone (D-081's reverse path) and loading it restores
//   it, at the place registered, pinned (D-090).
// - The quarantine: a job that failed after it may have written the state
//   leaves it unusable until it is cleared, so the state is never left
//   half-written and used.
// - A speculative verify's snapshot (D-068 working state): before a verify
//   writes the state, every range it will write is saved into device
//   memory (the model says which, by verify row, -1 for its scratch rows);
//   accepting its first rows owes the restore of the rest before the next
//   job's own work, and a model's commit of the kept rows after it
//   (Qwen3.8's recurrent state), so the state is what a verify of the kept
//   rows alone would have left. A failed verify is undone whole. The saves
//   and restores are the paging kernels' range copies
//   (kernels/paging/paging.h) on the job's stream.
//
// A growing region keeps its layout's virtual bytes; only initialized
// extents have backing and spill contents. Turn-boundary
// checkpoints of recurrent or indexer state are saved ranges kept across
// jobs, the snapshot's mechanism with a longer life.
//
// Part of the engine core (every build profile): it reaches the device
// through the node, the device runtime and the paging kernels only.

#ifndef LLMP_ENGINE_LIVE_STATE_H_
#define LLMP_ENGINE_LIVE_STATE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.h"
#include "engine/paged_node.h"
#include "kernels/paging/paging.h"
#include "platform/kept_files.h"
#include "providers/device_execution.h"
#include "scheduler/scheduler.h"

namespace llmp::engine {

class RunnerMemory;
struct SpillTrack;

class LiveState {
 public:
  using Status = engine::Status;
  // Why queueing device work failed: refused with nothing queued, or not
  // (`unknown`: something was or may have been queued, so the job fences
  // it and reports JobResult::kUnknown).
  struct QueueFailure {
    bool unknown = false;
    std::string detail;
  };
  using Queued = std::expected<void, QueueFailure>;
  // A model's commit of a verify's first `keep` rows, queued on `stream`
  // after the rejected rows' restore (Qwen3.8's recurrent and convolution
  // state).
  using Commit = std::function<Queued(providers::NativeStream stream, std::uint32_t keep)>;

  // `model` names it in refusals ("DeepSeek", "Qwen3.8").
  explicit LiveState(std::string model);
  LiveState(const LiveState&) = delete;
  LiveState& operator=(const LiveState&) = delete;
  LiveState(LiveState&&) = delete;
  LiveState& operator=(LiveState&&) = delete;
  // Nothing is released here: Release does it, after the node's teardown
  // proved no read or write of the spill file or the regions is in flight.
  ~LiveState();

  // ---------------------------------------------------------------- regions

  // A region of `bytes` (its layout's; mapped in whole extents), after the
  // ones before it. Before the weights' places are reserved.
  Status Add(PagedNode& node, std::string name, std::uint64_t bytes, int owner);
  // A stable virtual reservation with no backing until Use names a range.
  // Its sparse spill file initially supplies zero bytes; initialized
  // extents thereafter have the same write-back contract as Add's.
  Status AddGrowing(PagedNode& node, std::string name, std::uint64_t bytes, int owner);
  struct Range {
    std::size_t region = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
  };
  // Materializes the extents intersecting these ranges, without changing
  // any previous contents or addresses. True when the used set grew.
  // `over_budget`, if given, says whether an error was a clean capacity
  // refusal: the acquisition did not fit the execution budget beside what
  // is leased, and the state is still usable, with its previous contents
  // and any fresh zero pages that completed (PagedNode::Acquire).
  std::expected<bool, std::string> Use(PagedNode& node, std::span<const Range> ranges,
                                       const catalog::Closure* keep = nullptr,
                                       bool* over_budget = nullptr);
  // Pure check of already initialized ranges. A private batch uses its owned
  // canonical preflight inventory; this never grows/admits or grants work.
  Status CheckUsed(std::span<const Range> ranges) const;
  // Optional next-chunk growth, submitted BEFORE the current Job. Only fresh
  // zero sources are eligible: kept restart files retain the ordinary read
  // path. No victims or reclaimer, and no publication into used ranges,
  // write-back state or the caller's cursor. The stable owned ticket remains
  // alive through program destruction AND scoped page-in retirement, including
  // partial failure/cancellation; a withdrawn acquisition's gone is insufficient.
  std::expected<bool, std::string> Prepare(PagedNode& node, std::span<const Range> ranges);
  // After the current fence, collect completed pages into reclaimable kept
  // zero backing. All mutators drain before source/layout changes; node teardown
  // drains before eviction. Unknown/cancelled drain keeps the whole ticket,
  // charge and state owner alive; teardown refuses until retirement is proven.
  Status FinishPreparation(bool cancel = false);
  bool preparing() const { return preparation_ != nullptr; }
  struct PreparationStats {
    std::uint64_t attempted = 0, submitted = 0, refused = 0, failed = 0, completed_extents = 0,
                  adopted_extents = 0, cancel_requested = 0;
  };
  const PreparationStats& preparation_stats() const { return preparation_stats_; }
  // What the last Use refused for capacity asked for: the fresh extents'
  // bytes (what the runtime reclaims for it before it runs again).
  std::uint64_t refused_bytes() const { return refused_bytes_; }
  // Drops initialized extents outside these already-used ranges, without
  // reloading them or writing them back. Called between jobs, with no
  // request lease on the state. Its saved file ranges return to sparse zeros.
  Status Retain(PagedNode& node, std::span<const Range> ranges);
  // Copies only these initialized ranges, packed in their given order,
  // between state and the caller's sufficiently large pinned buffer.
  enum class CopyRetirement : std::uint8_t { kProven, kUnproven };
  // Optional ownership result: a refusal before submission, or a failure
  // whose fence was seen, is proven (the buffer stays the caller's). A
  // posted copy whose end is unproven hands the buffer to the node's
  // quarantine on `stream` (PagedNode::KeepPinned), which frees it once a
  // fence of that stream proves the copy ended; the caller must stop further
  // shared-stream work, retain its owners and never touch the buffer again.
  Status Copy(PagedNode& node, const catalog::Closure& fence, std::uint32_t stream, void* host,
              std::span<const Range> ranges, bool to_host, CopyRetirement* retirement = nullptr,
              const std::function<void()>& meanwhile = {});
  std::size_t regions() const { return regions_.size(); }
  // A region's address and its layout's bytes; 0 for a region not added.
  std::uint64_t base(std::size_t region) const;
  std::uint64_t bytes(std::size_t region) const;
  std::uint64_t total_bytes() const;
  // Every extent, region by region.
  std::vector<catalog::ExtentId> extents() const;
  // Every initialized extent, into `written` if any of `changed` lies in
  // it, else into `unchanged` (an incremental spill's split: what writes
  // since the spill file last held the state may have changed).
  void SplitExtents(std::span<const Range> changed, std::vector<catalog::ExtentId>& written,
                    std::vector<catalog::ExtentId>& unchanged) const;
  // Every extent of the virtual reservations, including unused ones:
  // sources and address pins are registered once, at setup.
  std::vector<catalog::ExtentId> reserved_extents() const;
  // The debug-build invariant pass (docs/architecture.md "Step-boundary
  // invariant pass"), in two halves by thread.
  //
  // The driver's, after a step (SlotLifecycle::SetPositions): no extent is
  // both used (conversation state) and kept (reclaimable zero backing), the
  // two tables that Use, Prepare, Retain and Clear move extents between.
  // Reads only this object; allocates only to report a violation.
  std::expected<void, std::string> CheckInvariants() const;
  // The catalog's thread, inside a PagedNode::Call while the driver waits
  // (SlotLifecycle's residency pass): every extent is a cataloged live-state
  // extent to preserve, and every used one holds its contents: a
  // write-back page source, not discarded, and resident, in transit or
  // nonresident with its contents preserved. A spilled slot's (kSpilled)
  // also holds no lease or registration; one Spill just completed
  // (kJustSpilled) is moreover nonresident and preserved. A quarantined
  // state is skipped: its books may lag the catalog until it is cleared.
  enum class Residency : std::uint8_t { kActive, kSpilled, kJustSpilled };
  std::expected<void, std::string> CheckResidency(const catalog::Catalog& catalog,
                                                  const scheduler::Scheduler& scheduler,
                                                  Residency residency) const;
  // Used extents in region order, bounded to each layout's bytes.
  std::vector<Range> used_ranges() const;
  std::uint64_t used_bytes() const;
  // What used_bytes() would be with only these ranges used: their extents,
  // each bounded to its layout's bytes. Host-only; nothing is materialized.
  std::expected<std::uint64_t, std::string> UsedBytesOf(std::span<const Range> ranges) const;

  // Where the spill file lives: an unnamed file in `directory`, gone with
  // the process; or, with `dir` (an open kept directory) and `name`, that
  // named file, which survives a restart (D-105): a new empty one in the
  // name's place unless `keep` (its contents adopted from the process
  // before). A kept one is used only if it is `expect` (the file its record
  // names, which the start checked) and exactly the regions' size;
  // otherwise the name gets a new empty file as without `keep`, and the
  // adoption that follows refuses it (its identity is not the record's).
  // A name that cannot be given a file leaves the state an unnamed one in
  // `directory` (spill_identity() none, spill_note() saying why), or
  // refuses without one.
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
  // callers using designated initializers.
  struct SpillPlace {
    std::filesystem::path directory;
    int dir = -1;
    std::string name;
    bool keep = false;
    std::optional<platform::FileIdentity> expect{};
  };
  // NOLINTEND(readability-redundant-member-init)
  // After the node's Start: each extent's write-back place in the spill
  // file, region by region.
  Status RegisterSpill(PagedNode& node, const std::filesystem::path& directory);
  Status RegisterSpill(PagedNode& node, const SpillPlace& place);
  // A named spill file's identity (device, inode, generation); none while
  // it is unnamed.
  const std::optional<platform::FileIdentity>& spill_identity() const { return spill_identity_; }
  // What its spill file occupies on disk now (the file is sparse: only what
  // a spill wrote, until a clear); 0 without one.
  std::uint64_t spill_file_bytes() const;
  // Gives its spill file's disk back (holes again, at its size) while every
  // extent the state uses is resident and none is being evicted, so nothing
  // reads the file before a spill writes the state again whole (the caller
  // loses its SpillTrack). Refused, nothing changed, otherwise.
  Status ReleaseSpillFile(PagedNode& node);
  // Why a named spill place was not used (empty when it was, or none was
  // asked for).
  const std::string& spill_note() const { return spill_note_; }
  // A region's bytes in the spill file (whole 2 MiB extents), and its name.
  std::uint64_t mapped_bytes(std::size_t region) const;
  std::string_view region_name(std::size_t region) const;
  // Adds every extent not where it was registered, or not pinned there
  // (D-090), to `check`. On the scheduler's thread. A successful source/pin
  // scan is reused only under that scheduler lifetime and placement epoch;
  // residency, leases, contents and quarantine are never memoized.
  void CheckPlaces(const scheduler::Scheduler& scheduler, PlaceCheck& check) const;

  // Every region zeroed (a job over `fence` on `stream`); any snapshot,
  // restore or commit owed dropped. Unusable until it ran; a quarantine
  // lifts once it has.
  Status Clear(PagedNode& node, const catalog::Closure& fence, std::uint32_t stream,
               std::string_view what);
  // Drops this growing state's initialized backing and saved contents,
  // without ending a stream's request lease. Called only between completed
  // jobs/copies, after the caller has removed this state from its lease and
  // protected every other active state. Catalog guards require every
  // destination extent to be unleased and have no operation in flight.
  // Refused for nongrowing/empty state; a failed discard keeps this state
  // quarantined once invalidation was attempted.
  Status DiscardGrowingState(PagedNode& node, bool keep_zeroed = false);
  // Zeroes this growing state's used extents in place, all resident and
  // covered by `fence` at their current contents (a job over it on
  // `stream`), so that the DiscardGrowingState(node, true) that follows
  // keeps their backing instead of evicting it: kept extents are invalidated in the
  // catalog, leave the state (a cleared slot still holds none) and are the
  // reclaim order's first, free victims, and growth takes those still
  // resident back with no zero load (Use). False, with nothing changed,
  // when an extent is not resident or not covered: the discard evicts as
  // before. Anything else between the two that changes the state
  // (Use, Copy, Retain, Clear) cancels the keep. A failed fill leaves the
  // state quarantined.
  std::expected<bool, std::string> ZeroForReuse(PagedNode& node, const catalog::Closure& fence,
                                                std::uint32_t stream);
  // Kept zeroed backing (ZeroForReuse) not in the state: what teardown
  // must evict besides extents().
  std::vector<catalog::ExtentId> kept_extents() const;

  // ------------------------------------------------- shared state blocks
  //
  // D-146 (docs/state-block-sharing.md): a branch maps another branch's
  // block (one extent, one backing, charged once) at the same offset of
  // its own growing region, an alias place the catalog records; its own
  // extent there stays nonresident while it does, and extents() names the
  // block. Every claim or place on a state's own extent goes through
  // Publish or Adopt, which mark it shared: a host hint the guard checks
  // in the catalog. All of these run between jobs, with no request open
  // on the stream they name and no work in flight through either state.

  // A fork (the design's order): one catalog transaction looks the blocks
  // up and leases them with `from`'s copy sources, and records a place per
  // block; the VMM lane maps them; `used` grows as fresh private extents,
  // zeroed whole; `copies` are copied from `from` at their offsets; the
  // lease ends once the copies retired. Into an empty growing state laid
  // out as `from` (same regions and sizes). Any refusal or known failure
  // unwinds in reverse (places unmapped, then removed; private extents
  // discarded; the lease ended) and leaves this state empty: a miss. A
  // copy whose end is unproven quarantines it, its places kept until a
  // fence and Clear. An unknown map outcome quarantines it for good, its
  // places kept and the blocks charged (the reservation undetermined).
  struct Adoption {
    // NOLINTBEGIN(readability-redundant-member-init): designated initializers may omit them
    LiveState* from = nullptr;
    // `from`'s whole extents this branch maps (ShareableExtents at the
    // fork's count), each used there.
    std::span<const Range> shared{};
    // What this branch uses besides them (UsedThrough at the count),
    // outside the shared extents: fresh extents, zeroed whole.
    std::span<const Range> used{};
    // `from`'s ranges copied into them (ForkCopies at the count), inside
    // `used`'s extents.
    std::span<const Range> copies{};
    // The retained entry adopted, whose claim must name every shared block
    // at the contents it sealed (another history with matching tokens has
    // other blocks: refused, never mixed). None: `from`'s current
    // contents, an idle peer's.
    catalog::ClaimId entry{};
    // With `entry` (R5b2b): the entry's block at each extent of `shared`,
    // in order, wherever it lives (its branch may have moved on, its
    // blocks left to the claim in a region `from` never mapped). Empty:
    // `from`'s own or mapped extent there. With `entry`, `copies` may also
    // read `from`'s detached extents (left to the claim), and every extent
    // they read must be the entry's, at the contents it sealed.
    std::span<const catalog::ExtentId> blocks{};
    // R5b3: per range of `copies`, the state it reads (laid out as `from`;
    // null: `from`), or empty: `from` for all. A fork from an entry whose
    // private part rests in several regions (a shorter fork of an
    // already-forked entry, its tensors' cells of several sizes) reads
    // each from where it lies; every source is leased in the one
    // transaction. Named sources need `entry`, and every extent a copy
    // reads must be the entry's, at the contents it sealed (a live state
    // of another history laid out alike is refused); unnamed, `from`'s
    // live rows are its caller's to vouch for.
    std::span<LiveState* const> sources{};
    // R5b4: per range of `copies`, the offset it is read from in its source
    // (a packed snapshot's private part: its cells laid end to end in a
    // pack, PackSnapshot), or empty: every copy reads where it writes.
    std::span<const std::uint64_t> from_offsets{};
    // R5b4: this state is a snapshot pack (its other entries' extents left
    // to their claims, detached): `used` takes free extents beside them.
    bool beside_detached = false;
    std::uint32_t stream = 0;
    // If given, whether a refusal was the private extents' growth refused
    // for capacity (Use's `over_budget`): a miss the caller may retry once
    // room is made.
    bool* over_budget = nullptr;
    // The count `shared` is shareable at (ShareableExtents'): both states'
    // share_bound() rises to it. Unknown: every later write is guarded.
    std::uint32_t count = kUnboundedShare;
    // NOLINTEND(readability-redundant-member-init)
  };
  Status Adopt(PagedNode& node, const Adoption& adoption);
  // A retention claim (D-055) on these whole used extents (own or mapped
  // here), sealing them: the entry R4 records. Only extents no later
  // position writes (ShareableExtents); the owner's guard then refuses to
  // write them in place.
  // `count`: the positions `blocks` are shareable at (share_bound()).
  std::expected<catalog::ClaimId, std::string> Publish(PagedNode& node,
                                                       std::span<const Range> blocks,
                                                       std::uint32_t count = kUnboundedShare);
  // R5b3: one claim over these extents and `also`'s `also_blocks` (both
  // laid out alike): a snapshot entry's private part, copied here, beside
  // the whole blocks it leaves in its source branch (sealed there, the
  // source's guard raised to `count`).
  std::expected<catalog::ClaimId, std::string> Publish(PagedNode& node,
                                                       std::span<const Range> blocks,
                                                       std::uint32_t count, LiveState& also,
                                                       std::span<const Range> also_blocks);
  // R5b6: one claim across any number of states (every stage and its pack
  // regions), each with its own settled count (`share_bound()`). Empty parts
  // are skipped; duplicate states are refused.
  struct PublishPart {
    LiveState* state = nullptr;
    std::span<const Range> blocks{};
    std::uint32_t count = kUnboundedShare;
  };
  static std::expected<catalog::ClaimId, std::string> Publish(PagedNode& node,
                                                              std::span<const PublishPart> parts);
  // The copy-on-write guard, before a job writes `writes`: an extent it
  // maps from another branch is first copied into private backing (its
  // place unmapped, its own extent grown and the block's bytes copied
  // from its home place), true then; a write into its own extent another
  // holder keeps (a lease but the request's own on `stream`, a claim, a
  // registration or a place) is refused: shared blocks lie below the cut,
  // so a writer only meets one by rewinding into it, and moves to a fresh
  // region instead (R3e). A failed copy quarantines the state.
  std::expected<bool, std::string> Guard(PagedNode& node, std::span<const Range> writes,
                                         std::uint32_t stream);
  // Every extent mapped from another branch made private, as Guard does
  // (recorded in `track` as written): a spill's first step until R5's
  // block-granular spill (sharing lost on restore, contents exact).
  Status Unshare(PagedNode& node, std::uint32_t stream, SpillTrack* track = nullptr);
  // A spill's evictions, `written` (changed since its file last held them)
  // and `unchanged`, less the own extents another holder keeps (a claim or
  // a place; not a lease, which the spilling slot's own held request has
  // on all of them): left resident and in the state, to their holders; an
  // eviction of one later writes it back like any other. One left from
  // `written` is not in the file: its saved contents are forgotten in the
  // catalog (no eviction may skip writing it back) and its extent's range
  // appended to `left`, which the caller records as written once the spill
  // marked its file current, so the file never vouches for it.
  Status LeaveShared(PagedNode& node, std::vector<catalog::ExtentId>& written,
                     std::vector<catalog::ExtentId>& unchanged, std::vector<Range>& left) const;
  // What a spill of `written` and `unchanged` (SplitForSpill's split)
  // would write, free and later read back, block by block from the catalog
  // (M6 R5b2a), sized before the spilling branch's own entries' claims
  // (`own`, which the spill drops first) are gone. A block mapped from
  // another branch is copied (Unshare), written and read back, and frees
  // nothing (its original is its owner's); an own block another holder
  // keeps (a place, or a claim besides `own`) is left to it (LeaveShared):
  // neither written nor freed; any other resident block is freed, written
  // if in `written`. A block already out of residence (evicted, its copy
  // kept) is neither written nor freed but read back: its restore acquires
  // every used extent. `file` is what the spill budget counts once it
  // spilled (SlotLifecycle::spilled_bytes): every used extent whole, those
  // left to other holders too.
  struct SpillSizes {
    std::uint64_t writes = 0;
    std::uint64_t frees = 0;
    std::uint64_t restores = 0;
    std::uint64_t file = 0;
    // Subset of `writes` that releases unsaved orphaned blocks of a spilled
    // source (ReleaseOrphanedHomes, R5b2e/R5b2f2).
    std::uint64_t orphaned_writes = 0;
  };
  std::expected<SpillSizes, std::string> SizeSpill(PagedNode& node,
                                                   std::span<const catalog::ExtentId> written,
                                                   std::span<const catalog::ExtentId> unchanged,
                                                   std::span<const catalog::ClaimId> own) const;
  bool aliased() const;
  // The blocks mapped here from other branches (their home extents).
  std::vector<catalog::ExtentId> mapped_blocks() const;
  bool Maps(catalog::ExtentId block) const;
  // Whether any of `blocks` (sorted) is mapped here.
  bool MapsAny(std::span<const catalog::ExtentId> blocks) const;
  // A host hint, never cleared by a write: some alias or shared mark was
  // made (Publish, Adopt either way) since the state was last discarded or
  // an Unhint left neither. A writer whose state does not share skips the
  // guard (SlotLifecycle's RecordWrite) without scanning its tables.
  bool may_share() const { return sharing_; }
  // Above may_share(): the highest count any shared mark or mapped block
  // here was made at (Publish's and Adopt's `count`), raised only until a
  // discard or an Unhint that leaves neither. A shareable extent at n is
  // one no write from n on changes (CheckpointWrites shrinks as its start
  // rises), so a write from this bound on meets none: the guard is one
  // compare there (SlotLifecycle::RecordWrite).
  static constexpr std::uint32_t kUnboundedShare = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t share_bound() const { return share_bound_; }
  // How many times Guard examined a write's extents (tests).
  std::uint64_t guard_scans() const { return guard_scans_; }
  // The shared marks of own extents no holder keeps any more cleared (an
  // entry's claims dropped, R4): never a promotion, never a refusal. The
  // marks of extents still held stay for the guard (the request open on
  // `stream`, this state's own cohort's, is no other holder).
  Status Unhint(PagedNode& node, std::uint32_t stream);
  // Every block this state maps from another unmapped and its place
  // removed, its offsets unused (no copy): the retirement's, after the
  // stream's fence proved every reader ended (D-146 forks at teardown).
  Status DropMapped(PagedNode& node);
  // Own extents a Clear or trim left to their other holders (detached), a
  // count kept with the tables.
  bool has_detached() const { return detached_ != 0; }
  // Own extents a Clear or trim left to their other holders (claims or
  // places): out of the state; their offsets grow again only once
  // CollectDetached took them back after the last holder ended (the slot
  // recycling rule). Teardown evicts them with the rest.
  std::vector<catalog::ExtentId> detached_extents() const;
  Status CollectDetached(PagedNode& node);
  // Where own extent `id` lies here (region, extent; used, kept or
  // detached, never a block mapped from another): how a retained entry's
  // claim finds its blocks after their branch moved on (R5b2b).
  std::optional<std::pair<std::size_t, std::size_t>> Locate(catalog::ExtentId id) const;
  // R5b4: up to `want` of `region`'s extents, ascending, that are whole
  // (a full extent inside the layout's bytes) and free (not used, kept or
  // detached): where a snapshot pack lays the next entry's cells.
  std::vector<std::size_t> FreeWholeExtents(std::size_t region, std::size_t want) const;
  // R5b4: a region holder whose detached extents are snapshot entries'
  // packed private parts (SlotLifecycle::SnapshotEntry), laid out by
  // pack offset, not by the stage's layout. Set by its lifecycle.
  bool snapshot_pack() const { return snapshot_pack_; }
  void set_snapshot_pack(bool pack) { snapshot_pack_ = pack; }
  // R5b2c: the first `bytes` of own extent (`region`, `extent`) (used
  // or detached; never a block mapped from another) copied to pinned
  // `host` in a job of its own over that extent on `stream` (a retained
  // entry's block, as a spill to the entry store takes it). No request may
  // be open on `stream`. Retirement as Copy's.
  Status CopyExtentOut(PagedNode& node, std::uint32_t stream, std::size_t region,
                       std::size_t extent, void* host, std::uint64_t bytes,
                       CopyRetirement* retirement = nullptr);
  // The catalog's thread, over every branch of one model: each alias
  // place the catalog counts on their extents is one of theirs, and each
  // they record is live (a leaked place is invisible to
  // Catalog::CheckInvariants); and every own extent a claim, a place or a
  // registration holds is marked shared or detached, so the guard checks
  // it before a write in place.
  static std::expected<void, std::string> CheckAliases(const catalog::Catalog& catalog,
                                                       std::span<const LiveState* const> states);

  // R3e2's branch regions (docs/state-block-sharing.md): this state's
  // regions, spill file and sharing books exchanged with `other`'s, a
  // region holder of the same layout, so a slot's state moves off blocks
  // others hold instead of its sharers copying them. Everything else (the
  // verify snapshot, the commit, the model's name) stays with its object:
  // a slot keeps its state object and changes only its addresses. Both
  // settled: no preparation, no verify awaiting Accept or owing anything.
  Status SwapRegions(LiveState& other);
  // An empty state's spill file replaced by a new one at the name `place`
  // gives (D-105), so the slot that moves here keeps its kept name: made
  // under a temporary name, renamed over the name once registered (whoever
  // holds the name's previous file keeps it open, unnamed). A failure
  // leaves the name's file as it was; the state stays as it was too,
  // unless some of its sources changed (then quarantined), or registered
  // with its new file unnamed when only the rename failed. Without
  // `rename` the new file stays under its temporary name (a restore's move
  // not yet final, R3e2b): NameSpill renames it over the name, or
  // ForgetSpillName removes that name, leaving it unnamed.
  Status ReplaceSpill(PagedNode& node, const SpillPlace& place, bool rename = true);
  // The spill file ReplaceSpill left under its temporary name renamed over
  // `place`'s name (whoever holds the name's previous file keeps it open,
  // unnamed). A failure removes the temporary name: the file unnamed.
  Status NameSpill(const SpillPlace& place);
  // That temporary name removed: the file unnamed (its holder a free
  // region again, R3e2b's undone move).
  void ForgetSpillName(const SpillPlace& place);
  // A region holder no slot needs released while the node runs: nothing
  // used, kept, detached or mapped, and no graph naming it (the caller's
  // proof); each region's reservation and catalog extents released
  // (PagedNode::ReleaseState) and its unnamed spill file closed. Refused
  // with nothing released while any is in use; one the node refused once
  // something was released quarantines the state, its rest released at
  // teardown.
  Status ReleaseRegions(PagedNode& node);
  // ------------------------------------------------------------- the guard

  bool quarantined() const { return quarantined_; }
  bool preparation_active() const { return preparation_ != nullptr; }
  void Quarantine() { quarantined_ = true; }
  // A spilled state that a cohort's fault quarantined in passing (D-102's
  // hang recovery): usable again when nothing could have touched it, every
  // used extent nonresident with its contents preserved and none
  // quarantined in the catalog; true then. Otherwise it stays quarantined.
  bool LiftIfPreserved(PagedNode& node);
  // Refused while quarantined.
  Status Usable() const;

  // ------------------------------------------------------------- speculation

  // A verify's snapshot: `capacity` save and restore descriptors (pinned
  // staging), the saved bytes in [base, base + bytes) of the model's own
  // device memory (SnapshotAt), and `commit` if the model commits kept rows.
  // Optional saved-vector reserve is caller-funded before this call. Existing
  // callers retain lazy allocation unless they explicitly request it.
  Status AllocateSnapshot(RunnerMemory& memory, std::uint32_t capacity, bool reserve_saves = false);
  void SnapshotAt(std::uint64_t base, std::uint64_t bytes) {
    snapshot_base_ = base;
    snapshot_bytes_ = bytes;
  }
  // A commit queued on the job's stream by QueueOwed (and Rollback).
  void SetCommit(Commit commit, std::function<Status(std::uint32_t)> prepare = {}) {
    commit_ = std::move(commit);
    prepare_commit_ = std::move(prepare);
  }
  // Host preparation before a job queues the owed commit (plan selection
  // and input staging). The caller keeps a PlanStep alive through that job.
  Status PrepareOwed() {
    return commit_keep_ != 0 && prepare_commit_ ? prepare_commit_(commit_keep_) : Status{};
  }

  // A verify's saves: Begin, then each range it writes (verify row `row`,
  // -1 its scratch rows), each at a 256-byte boundary of the snapshot.
  // Refused for a range outside one of this state's own regions (their
  // layouts' bytes): what a verify owes is judged by its own state's spill
  // file (SpillTrack).
  void BeginSaves();
  Status Save(std::uint64_t address, std::uint64_t bytes, std::int64_t row);
  // Queues the saves on the job's stream (in the verify's job, before its
  // run).
  Queued QueueSaves(providers::NativeStream stream) const;
  // The verify ran: `rows` await Accept.
  void Verified(std::uint32_t rows) { verify_rows_ = rows; }
  std::uint32_t verify_rows() const { return verify_rows_; }
  Status AwaitingAccept() const;
  struct Saved {
    std::uint64_t address = 0;  // the state's bytes
    std::uint64_t saved = 0;    // their copy
    std::uint64_t bytes = 0;
    std::int64_t row = 0;  // -1: the chunk's scratch rows
  };
  const std::vector<Saved>& saved() const { return saved_; }

  // The last verify's first `keep` rows (1 to its rows) stay: the rest's
  // ranges (and the scratch rows') are owed back, then the commit.
  Status Accept(std::uint32_t keep);
  // Restores and commits owed, queued at the start of the next job.
  bool owed() const { return restore_count_ != 0 || commit_keep_ != 0; }
  std::uint32_t commit_keep() const { return commit_keep_; }
  bool has_restore() const { return restore_count_ != 0; }
  // Queues only owed restores (leaving commit_keep_ for a batched commit).
  Queued QueueRestoreOnly(providers::NativeStream stream);
  void ClearCommitKeep() {
    if (commit_keep_ != 0) {
      InvalidatePlaces();
      commit_keep_ = 0;
    }
  }
  // Queues what is owed on the job's stream; each part stays owed unless
  // queued. A commit refused after the restore was queued fails as
  // `unknown`: the job has queued work.
  Queued QueueOwed(providers::NativeStream stream);
  // What is owed, now, as a job of its own over `closure`.
  Status Rollback(PagedNode& node, const catalog::Closure& closure, std::uint32_t stream,
                  std::string_view what);

  // After a failed job, so the state is never left half-written: a verify
  // whose saves were queued (`saved`) is undone whole before the next job's
  // own work (nothing committed); anything else that may have written the
  // state (`wrote`), or a launch of unknown effect (`unknown`), quarantines
  // it until Clear. True if a verify was undone.
  bool Settle(bool saved, bool wrote, bool unknown);

  // Every region and the snapshot's descriptors released (the problems
  // appended), the spill file closed, the host copy freed. Once, after the
  // node's teardown.
  void Release(providers::VmmProvider& memory, std::vector<std::string>& problems);

 private:
  friend class PagedNode;
  struct Preparation;
  std::unique_ptr<Preparation> preparation_;
  LiveState* next_preparing_ = nullptr;
  PreparationStats preparation_stats_;
  friend struct LiveStatePlacementTestAccess;
  friend struct LiveStateTestAccess;
  bool CheckPlacesImpl(const scheduler::Scheduler& scheduler, PlaceCheck& check) const;
  // Sixteen inline bytes in the already constructed state object; no
  // per-extent allocation or shared cache.
  static_assert(sizeof(scheduler::PlacementStamp) == 16);
  mutable scheduler::PlacementStamp checked_places_;
  void InvalidatePlaces() const { checked_places_ = {}; }

  // Another branch's block mapped at this extent: its catalog place, and
  // its home address (where its load mapped it), the copy-on-write source.
  // `unknown`: a map or unmap whose outcome is unknown, never removed.
  struct Alias {
    catalog::ExtentId block;
    catalog::PlaceId place;
    std::uint64_t home = 0;
    bool unknown = false;
  };

  struct Region {
    Mapped mapped;
    bool growing = false;
    std::uint64_t bytes = 0;                     // the layout's
    std::vector<scheduler::PageSource> sources;  // registered, by extent
    std::vector<std::uint8_t> used;
    // Zero backing outside logical state, invalidated and reclaimable:
    // 1 from a clear, 2 from preparation (never also used).
    std::vector<std::uint8_t> kept;
    // D-146, by extent: the block mapped here (none: own backing), own
    // extents marked shared (Publish, Adopt from here) and own extents
    // left to their other holders (detached, never also used).
    std::vector<Alias> aliases;
    std::vector<std::uint8_t> shared;
    std::vector<std::uint8_t> detached;
  };
  using At = std::pair<std::size_t, std::size_t>;  // (region, extent)
  catalog::ExtentId Holding(const Region& r, std::size_t i) const;
  // Publish over one or more states' whole used extents: one claim.
  static std::expected<catalog::ClaimId, std::string> PublishIn(std::span<const PublishPart> parts,
                                                                PagedNode& node);
  static void SizeTables(Region& r);
  // The aliases at `at` unmapped on the VMM lane, in runs, and their places
  // removed: gone from the books, used no more. An unknown outcome, or a
  // known failure that left some mapped, quarantines the state with those
  // kept (still mapped and used).
  Status DropAliases(PagedNode& node, std::span<const At> at);
  // Refused while another holder keeps an own extent of `at` (a claim, a
  // place, a registration, or a lease but the one of the request open on
  // `stream` if its closure holds the extent);
  // the hints of those with none left are cleared (Guard, a restore Copy).
  Status RefuseHeld(PagedNode& node, std::span<const At> at, std::uint32_t stream);
  // Guard's and Unshare's copy on write of the aliases at `at`.
  Status Promote(PagedNode& node, std::uint32_t stream, std::span<const At> at, SpillTrack* track);
  // Own used extents of `at` another holder keeps leave the state
  // (detached) and `at`; the rest stay for the caller to invalidate.
  Status Detach(PagedNode& node, std::vector<At>& at);

  std::string model_;
  std::vector<Region> regions_;
  bool sharing_ = false;           // may_share()
  std::uint32_t share_bound_ = 0;  // share_bound()
  std::uint64_t guard_scans_ = 0;  // guard_scans()
  std::size_t detached_ = 0;       // has_detached()
  bool snapshot_pack_ = false;     // snapshot_pack()
  int spill_fd_ = -1;
  // ZeroForReuse zeroed every used extent and nothing has changed since:
  // the next DiscardGrowingState keeps their resident backing.
  bool zeroed_ = false;
  std::optional<platform::FileIdentity> spill_identity_;
  std::string spill_note_;
  bool quarantined_ = false;
  std::uint64_t refused_bytes_ = 0;  // refused_bytes()

  std::uint64_t snapshot_base_ = 0;
  std::uint64_t snapshot_bytes_ = 0;
  std::uint32_t capacity_ = 0;
  kernels::paging::RangeCopy* save_ = nullptr;
  kernels::paging::RangeCopy* restore_ = nullptr;
  std::uint32_t save_count_ = 0;     // the next verify's
  std::uint64_t save_at_ = 0;        // in the snapshot
  std::uint32_t restore_count_ = 0;  // owed
  std::uint32_t commit_keep_ = 0;    // owed: rows to commit (0: none)
  Commit commit_;
  std::function<Status(std::uint32_t)> prepare_commit_;
  std::vector<Saved> saved_;       // the last verify's
  std::uint32_t verify_rows_ = 0;  // its rows; 0 once accepted
};

// What a request slot's spill file holds against its live state (an
// incremental spill, D-055 as amended): once a spill wrote the state back,
// or a restore read it from there, the file holds it as it is (on_disk).
// Every write since is recorded by its runner: the first position a job
// wrote from (the model's ranges that writes from it may change, as a turn
// checkpoint's, cover what it wrote), or the ranges a copy wrote. Anything
// else that changes the state (a clear, a diagnostic restore, a fault)
// loses the file's standing: the next spill writes everything. Only the
// extents the record covers are written back; the rest, unchanged, are
// released with the file's copy kept (scheduler::EvictOptions::unchanged).
struct SpillTrack {
  static constexpr std::uint32_t kUnwritten = std::numeric_limits<std::uint32_t>::max();
  bool on_disk = false;
  std::uint32_t written_from = kUnwritten;
  std::vector<LiveState::Range> written;

  void Saved() {
    on_disk = true;
    written_from = kUnwritten;
    written.clear();
  }
  void Lost() {
    on_disk = false;
    written_from = kUnwritten;
    written.clear();
  }
  // A spill or a swap's write-back completed (or a restore read the file):
  // the file holds `live` as it is. Not while a verify awaits its Accept
  // or owes a restore or commit: what runs those later may be a job of its
  // own (LiveState::Rollback) that records no write, so
  // the next spill writes the state whole. Every place that marks a file
  // current goes through here.
  void FileHolds(const LiveState& live) {
    if (live.owed() || live.verify_rows() != 0) {
      Lost();
    } else {
      Saved();
    }
  }
  void Wrote(std::uint32_t from) { written_from = std::min(written_from, from); }
  // Kept as disjoint ranges, by region and offset, joined where they
  // overlap or touch: the same range recorded after every step (a drafter's
  // control, after each accepted verify) holds one entry, however long the
  // conversation runs without a spill, so the record and what scans it
  // (LiveState::SplitExtents) stay bounded by the state's own ranges.
  void Wrote(std::span<const LiveState::Range> ranges) {
    for (const LiveState::Range& range : ranges) {
      if (range.bytes != 0) {
        written.push_back(range);
      }
    }
    std::ranges::sort(written, {},
                      [](const LiveState::Range& r) { return std::pair(r.region, r.offset); });
    std::size_t kept = 0;
    for (const LiveState::Range& range : written) {
      if (kept != 0 && written[kept - 1].region == range.region &&
          range.offset <= written[kept - 1].offset + written[kept - 1].bytes) {
        LiveState::Range& last = written[kept - 1];
        last.bytes = std::max(last.offset + last.bytes, range.offset + range.bytes) - last.offset;
      } else {
        written[kept++] = range;
      }
    }
    written.resize(kept);
  }
  // Subtracts ranges written back elsewhere (a spilled source's orphaned
  // blocks written by ReleaseOrphanedHomes) so a later spill does not write
  // them again (D-055).
  void ClearWritten(const LiveState::Range& done) {
    if (done.bytes == 0 || written.empty()) return;
    const std::uint64_t s = done.offset;
    const std::uint64_t e = done.offset + done.bytes;
    std::vector<LiveState::Range> next;
    next.reserve(written.size() + 1);
    for (const LiveState::Range& range : written) {
      const std::uint64_t lo = range.offset;
      const std::uint64_t hi = range.offset + range.bytes;
      if (range.region != done.region || e <= lo || s >= hi) {
        next.push_back(range);
        continue;
      }
      if (lo < s) next.push_back({.region = range.region, .offset = lo, .bytes = s - lo});
      if (e < hi) next.push_back({.region = range.region, .offset = e, .bytes = hi - e});
    }
    written = std::move(next);
  }
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_LIVE_STATE_H_
