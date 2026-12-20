// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Retention entries in serving (M6 slice R4; docs/retention-policy.md,
// D-055): the node's RetentionIndex and ReleaseLedger, and what ties an
// entry to the state it names. A request is tracked from its arrival
// (Track, while it waits in the queue; M6 B2b) or its admission (its
// lookup) to retirement (its continuation's publication) or leaves without
// publishing (Drop); an entry's state is a retention claim (catalog/catalog.h,
// R2) on the whole, sealed state blocks its source branch published
// (engine::LiveState::Publish), and every entry the index or the ledger
// ends has that claim dropped through the caller's callback.
//
// An entry's state lives in its source branch until that branch loses it:
// - the branch's state is lost (cleared, released, rewound by a restore,
//   forked over): an entry whose claim holds its whole state (R5b2b: its
//   whole blocks and its private part, per-position state only) outlives
//   it, its blocks left to the claim in the region the branch moves off
//   (R3e2), until the retention policy ends it; every other ends
//   (`kEvicted`), its claim dropped first, so a claim never outlives the
//   state a branch can still be asked to rewrite;
// - the branch spills: its entries' claims drop (so the spill evicts the
//   blocks), the entries stay, their state then the branch's spilled copy;
// - an entry whose restore points rest on the branch's turn checkpoints
//   or its live endpoint (snapshot-only state) ends once one of those is
//   gone (a checkpoint dropped, the branch advanced past the endpoint):
//   every lookup and maintenance pass first checks them (Verify), so no
//   restore point outlives its backing where anything could use it.
// A request that yields its place stays tracked while it waits (Park), so
// its one admission's lookup is counted once, a close or compaction signal
// still covers it, and its resumption retires the same record. A queued or
// parked record lives as long as its owner (the queued request, the
// yielded continuation): a dead owner's record drops at the next Track,
// Admit, Park, Unpark or Sweep, so a request that left the queue leaves
// nothing in the ledger.
// The distinct bytes the claims hold are bounded by `retained_cap`
// (M_state, M6 R6): past it the victim order (RetentionIndex::Victims)
// chooses which entries end (`evicted`), each only if it frees room; only
// a publication larger than the whole cap is refused (no entry), never
// over-committed. The node's reclaim order takes entries one at a time
// (Victims, End); until R5b2 an entry it takes is dropped, never spilled.
//
// Vendor-free and not thread-safe: it lives in D-048's single writer (the
// driver thread), beside the catalog it never touches directly.

#ifndef LLMP_RUNTIME_RETENTION_SERVING_H_
#define LLMP_RUNTIME_RETENTION_SERVING_H_

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "memory/reclaim.h"
#include "runtime/retention_index.h"
#include "runtime/retention_release.h"

namespace llmp::runtime {

// The branch an entry's state lives in: a model (opaque) and its slot.
struct EntrySource {
  const void* model = nullptr;
  std::uint32_t slot = 0;
  bool operator==(const EntrySource&) const noexcept = default;
};

// What an entry's snapshot restore point rests on: a turn checkpoint, by
// its position and when it was made (a branch's checkpoint at one position
// is replaced, never rewritten, so the pair names one backing), or the
// branch's live state at its endpoint (`created` kLive, `position` its
// history's length): a change below it ends the branch's entries first
// (SourceChanged), and once the branch advances past it, it is gone.
struct SnapshotBacking {
  static constexpr std::int64_t kLive = -1;
  std::size_t position = 0;
  std::int64_t created = 0;
  auto operator<=>(const SnapshotBacking&) const noexcept = default;
};

// A retiring branch's published blocks: the claim (StateHandle, the
// catalog's ClaimHandle; 0: none) and its extents' identities (opaque,
// distinct per extent), each `extent_bytes` long; and what its snapshot
// restore points rest on.
// `own` (R5b2b): the claim holds the entry's whole state (its whole
// blocks and its private part: the extents past its last whole block,
// whose rows below its count no later write of its branch reaches), so the
// entry outlives its branch's state (Changed's kLost).
// `count` (R5b3): the positions the claim's state holds when not the
// entry's length (a snapshot at its input's end: its one restore point);
// 0: its length. An own entry with a count rests on no branch from its
// publication (its state is the claim's: the branch's changes, spill
// included, never end it), as one that outlived its branch.
struct PublishedBlocks {
  StateHandle claim = 0;
  std::vector<std::uint64_t> extents;
  std::vector<SnapshotBacking> snapshots;
  bool own = false;
  std::size_t count = 0;
  // R5b6: per-stage sealed counts for multi-stage entries (empty for
  // single-stage entries).
  std::vector<std::uint32_t> stage_counts{};
};

// How a source branch's state changed: lost (cleared, released, rewound,
// forked over), dropped because its write-back was refused (the spill write
// budget or its value gate: the miss reason `write budget`), or spilled
// whole (its history kept, restorable in place), or ended outright. Each
// concerns only the entries still resting on the branch (attached): an
// entry whose claim holds its whole state (PublishedBlocks::own) leaves
// the branch on kLost instead of ending, its state the claim's (R5b2b);
// kEnded ends it too: a drop of the branch's idle state (as R6 prices
// it), a fault's recovery (nothing vouches for what the
// faulted step left beside it) and a copy on write that takes the branch
// off blocks it maps (a swap's write-back, a refused move's fallback),
// where its claims would pin blocks the branch's own spill leaves behind.
enum class SourceChange : std::uint8_t { kLost, kRefused, kSpilled, kEnded };

struct ServingRetentionStats {
  RetentionStats index;
  std::uint64_t published = 0;       // continuation entries published
  std::uint64_t refused = 0;         // publications larger than the whole M_state cap
  std::uint64_t continued = 0;       // admissions whose hit continued through an entry's input end
  std::uint64_t retained_bytes = 0;  // distinct bytes the entries' claims hold
  std::uint64_t capped = 0;          // entries the M_state cap's victim order ended
  std::uint64_t spilled = 0;         // entries moved onto the entry spill store (R5b2c)
  std::uint64_t adopted = 0;         // spilled entries an earlier process kept, adopted
  std::uint64_t on_store = 0;        // entries whose state is the store's now
  // Every entry that ended, by why (the fallback report: expired,
  // released, evicted, write budget, ...).
  std::array<std::uint64_t, kMissReasons> ended{};
};

// An entry the node's reclaim order may take (ServingRetention::Victims):
// its source branch, its claim, its length, its last use's stamp
// (memory/reclaim.h), and whether nothing will reuse it (past its idle cap,
// or a superseded continuation past its grace: the victim order's first),
// and whether it owns its state.
struct EntryVictim {
  EntryId id = 0;
  EntrySource source;
  StateHandle claim = 0;
  std::size_t tokens = 0;
  std::size_t count = 0;  // sealed state positions (0: tokens; R5b5 snapshot entries)
  std::vector<std::uint32_t> stage_counts{};  // R5b2f2: multi-stage sealed counts (empty: single)
  memory::ReclaimStamp stamp;
  bool stale = false;
  bool own = false;  // its claim holds its whole state (R5b2b): spillable
  // The positions its state restores (its count, else its length): what
  // recomputing it costs (D-055's value gate, the reclaim order).
  std::size_t restores() const { return count != 0 ? std::min(count, tokens) : tokens; }
};

// M_state (retention-policy.md "Bounds and defaults"): the dynamic ceiling
// max(0, budget − fixed − reserve), `reserve` max_m(R_m + E_m) and J inside
// `fixed`, within the soft cap of `soft_gib` GiB ([memory]
// retained_state_gib). Saturating: a reserve past the budget leaves none.
std::uint64_t RetainedStateCap(std::uint64_t budget, std::uint64_t fixed, std::uint64_t reserve,
                               std::uint64_t soft_gib);
// One model's R_m + E_m: its active footprint beside its largest supported
// request's state (none for a model that holds no conversation state).
// Unmeasured state (nullopt) reserves everything, never an estimate of none.
std::uint64_t RetainedReserve(std::uint64_t footprint, std::optional<std::uint64_t> state);

// The node's reclaim-order candidate for `victim` (memory/reclaim.h, kind
// kRetainedEntry), `rank` its place in the victim order (Victims), `bytes`
// what ending it frees: restored by recomputing the positions its state
// holds (EntryVictim::restores) at `recompute_ms_per_token`. It keeps
// the victim order through the reclaim order: a stale victim goes first
// (memory::ReclaimCandidate::stale), the rest by their stamps, and the
// rank breaks ties.
memory::ReclaimCandidate EntryReclaimCandidate(const EntryVictim& victim, std::size_t rank,
                                               std::uint32_t owner, std::uint64_t bytes,
                                               double recompute_ms_per_token, bool running);

class ServingRetention {
 public:
  using DropClaim = std::function<void(StateHandle)>;

  // `retained_cap`: M_state, the most distinct claimed bytes; `extent_bytes`:
  // one published extent's size; `drop` ends a claim (never called with 0).
  static std::expected<ServingRetention, std::string> Create(const RetentionBounds& bounds,
                                                             std::uint64_t retained_cap,
                                                             std::uint64_t extent_bytes,
                                                             DropClaim drop);

  ServingRetention(ServingRetention&&) noexcept = default;
  ServingRetention& operator=(ServingRetention&&) noexcept = default;
  ServingRetention(const ServingRetention&) = delete;
  ServingRetention& operator=(const ServingRetention&) = delete;
  ~ServingRetention() = default;

  struct Admitted {
    RequestId id = 0;
    RetentionLookup lookup;
    std::optional<std::string> handle;  // the lineage handle (B2 puts it on the wire)
    // The hit's source branch while the entry rests on it (none once it
    // outlived the branch's state); the hit's `state` is 0 once its claim
    // dropped (a spill or write-back of that branch). `own`: the claim
    // holds the entry's whole state, so a request may fork from it
    // (SlotLifecycle::ForkEntry), at most `count` positions (its state's).
    std::optional<EntrySource> source;
    bool own = false;
    std::size_t count = 0;
    // R5b6: per-stage sealed counts for multi-stage entries (empty for
    // single-stage entries).
    std::vector<std::uint32_t> stage_counts;
    // R5b2c: the hit's state is on the entry spill store (its entry
    // there, spill::EntryId; 0: not), restorable from it into the
    // request's branch at most `count` positions.
    std::uint64_t spilled = 0;
  };
  // A request arrives (queued): tracked from here while `owner` lives
  // (ReleaseLedger::Arrive, applying its compaction signal), so a close or
  // compaction that arrives while it waits covers it; it pins nothing.
  void Track(ArrivingRequest request, std::weak_ptr<const void> owner,
             RetentionClock::time_point now);
  // A request is admitted and looked up: the record Track made for
  // `arrived` (its owner), given its rendered input (ReleaseLedger::Render,
  // matching the closes since), or, for a request not tracked at arrival
  // (`arrived` null or unknown), one tracked now (Enqueue, applying a
  // compaction signal). `request`'s scope, affinity and mode are the
  // arrival's when it was tracked.
  std::expected<Admitted, std::string> Admit(TrackedRequest request, const void* arrived,
                                             RetentionClock::time_point now);
  std::expected<Admitted, std::string> Admit(TrackedRequest request,
                                             RetentionClock::time_point now) {
    return Admit(std::move(request), nullptr, now);
  }
  // The request tracked at arrival for `arrived` will make and use no entry
  // (a literal prompt, non-text input): its record ends now. Unknown: no-op.
  void Forget(const void* arrived);

  // A request that yielded its place keeps its record while `owner` (its
  // continuation) lives. Its resumption takes it back (Unpark) instead of
  // being admitted again.
  struct Parked {
    RequestId id = 0;
    std::optional<std::string> handle;
  };
  void Park(Parked parked, std::weak_ptr<const void> owner);
  std::optional<Parked> Unpark(const void* owner);

  // A client's release affinity (ReleaseLedger::HashAffinity).
  Affinity HashAffinity(std::string_view session_id,
                        std::optional<std::string_view> agent_id) const {
    return ledger_.HashAffinity(session_id, agent_id);
  }

  // M_state follows the budget (Server::RetainedCap): a lower cap ends
  // entries in victim order until the claims fit it.
  void set_retained_cap(std::uint64_t cap, RetentionClock::time_point now);
  std::uint64_t retained_cap() const { return retained_cap_; }

  // The request retires: `continuation` (its processed tokens and where its
  // input ended) is published from `source` with `blocks` as its state, if
  // the ledger publishes it, the cap making room for the blocks in victim
  // order (refused only past the whole cap); otherwise `blocks`' claim is
  // dropped. A final request's release applies either way. Ends the
  // request's record.
  std::expected<Retirement, std::string> Retire(RequestId id,
                                                std::optional<Continuation> continuation,
                                                EntrySource source, PublishedBlocks blocks,
                                                RetentionClock::time_point now);

  // Whether Retire would publish the request's continuation (its mode
  // retains and no close or compaction covered it), cap aside.
  bool Publishes(RequestId id) const { return ledger_.Publishes(id); }
  // The release identity of an active retaining request (empty when absent,
  // non-retaining, or withheld).
  std::optional<ReleaseLedger::ReleaseKey> ReleaseKeyOf(RequestId id) const {
    return ledger_.ReleaseKeyOf(id);
  }
  // Opens an opaque continuation handle within `scope` without ending entries.
  std::optional<LineageId> OpenHandle(std::string_view scope, std::string_view handle) const {
    return ledger_.Open(scope, handle);
  }
  // R5b6: whether `id` may publish a shared-prefix entry (admitted, did not
  // continue a continuation entry).
  bool CanPublishPrefix(RequestId id) const;
  std::size_t min_prefix_tokens() const noexcept { return index_.min_prefix_tokens(); }
  // Refreshes an existing unexpired shared-prefix entry matching `tokens`
  // under `id`'s ticket domain without claiming new state.
  bool RefreshPrefix(RequestId id, std::span<const std::int32_t> tokens,
                     RetentionClock::time_point now);
  // BP-19: read-only lookup for the longest unexpired, backed shared-prefix
  // entry matching `tokens` strictly below its final token under `domain`.
  // Does not refresh, restamp, or touch the spill store during polling.
  struct PrefixOffer {
    EntryId entry = 0;
    StateHandle claim = 0;
    std::size_t length = 0;
    std::size_t count = 0;
    std::uint64_t spilled = 0;
    std::vector<std::uint32_t> stage_counts;
  };
  std::optional<PrefixOffer> FindPrefix(const PrefixDomain& domain,
                                        std::span<const std::int32_t> tokens,
                                        RetentionClock::time_point now,
                                        bool allow_spilled = true) const;
  // Publishes a shared-prefix entry at `tokens`' end over `blocks` under
  // `id`'s ticket. Drops `blocks.claim` when refused or when an equal
  // unexpired entry was refreshed instead (returning nullopt).
  std::expected<std::optional<EntryId>, std::string> PublishPrefix(
      RequestId id, std::span<const std::int32_t> tokens, RestorePoints restore, EntrySource source,
      PublishedBlocks blocks, RetentionClock::time_point now);
  // BP-19: scoped in-VRAM continuation snapshot at `stable_boundary_` (never
  // global kPrefix, D-055). Allowed only for retaining, non-withheld requests;
  // works whether or not the request continued an earlier entry.
  bool CanPublishScopedSnapshot(RequestId id) const;
  bool RefreshScopedSnapshot(RequestId id, std::span<const std::int32_t> tokens,
                             RetentionClock::time_point now);
  std::expected<std::optional<EntryId>, std::string> PublishScopedSnapshot(
      RequestId id, std::span<const std::int32_t> tokens, RestorePoints restore, EntrySource source,
      PublishedBlocks blocks, RetentionClock::time_point now);

  // The request leaves without retiring (refused, failed, cancelled; a
  // yield parks it instead): nothing published, nothing released. Unknown
  // ids are a no-op.
  void Drop(RequestId id) { ledger_.Drop(id); }

  // `source`'s state changed, for the entries resting on it: spilled, their
  // claims drop (the entries stay, restorable with the branch); refused,
  // they end (kWriteBudget); lost, an entry whose claim holds its whole
  // state leaves the branch (it no longer rests on it, its state the
  // claim's: R5b2b), every other ends (kEvicted).
  void Changed(EntrySource source, SourceChange change);

  // `model`'s state leaves residence whole (a swap's or eviction's
  // write-back): the entries that outlived their branches and were not
  // spilled first (Outlived, Spilled) end (kEvicted), their claims
  // dropped, since their blocks go with it; the others follow their
  // branches (Changed); entries on the store stay.
  void Departs(const void* model);
  // R5b2c: the entries of `model` whose claims hold their whole state
  // apart from any branch (outlived it): what a swap or eviction spills
  // before Departs ends the rest.
  std::vector<EntryVictim> Outlived(const void* model) const;
  // R5b2c: entry `id`'s state is on the entry spill store as its entry
  // `store` (spill::EntryId) now: its claim drops (its blocks then
  // evicted by the caller) and the entry stays, restorable from the store
  // (Admitted::spilled). False if it is gone or holds no own claim.
  bool Spilled(EntryId id, std::uint64_t store);
  // The entries whose state was the store's entry `store` end for
  // `reason` (the store ended it: a write or read failed, corruption,
  // its retention): never ends anything else.
  void StoreEnded(std::uint64_t store, MissReason reason);
  // Ends a store's entry when the retention entry holding it ends (its
  // record withdrawn, its slots freed: spill::SpillStore::Drop).
  void set_drop_spilled(std::function<void(std::uint64_t)> drop) {
    drop_spilled_ = std::move(drop);
  }
  // A hit on a store's entry refreshes its record's last use there.
  void set_touch_spilled(std::function<void(std::uint64_t)> touch) {
    touch_spilled_ = std::move(touch);
  }
  // R5b2c: an entry an earlier process spilled and kept (startup
  // adoption), registered with its state on the store as `store`.
  // `count`: sealed state positions when not the entry's length (R5b5
  // snapshot entries; 0: its length).
  std::expected<EntryId, std::string> AdoptSpilled(
      const AdoptedEntry& adopted, std::uint64_t store, RetentionClock::time_point now,
      std::size_t count = 0, std::span<const std::uint32_t> stage_counts = {});

  // The entries claiming any of `extents` (PublishedBlocks' identities)
  // end (kEvicted): their blocks must go back to the region that holds
  // them (a clear whose move off them was refused).
  void EndClaiming(std::span<const std::uint64_t> extents);

  // Ends (kEvicted) every entry one of whose snapshot backings its source
  // no longer holds; `held` lists a source's current turn checkpoints and
  // live endpoint (Llm::SnapshotBackings).
  using Backings = std::function<std::vector<SnapshotBacking>(EntrySource)>;
  void Verify(const Backings& held);

  // A client closes a lineage handle (D-148, ReleaseLedger::Close): its
  // continuation entries end, their claims dropped.
  void Close(std::string_view scope, std::string_view handle, RetentionClock::time_point now);

  // Every entry's claim drops (teardown: no entry outlives the process,
  // and claimed blocks refuse eviction); the entries stay unclaimed.
  void ReleaseClaims();

  // Maintenance: entries past their idle caps end; dead owners' queued and
  // parked records drop.
  void Sweep(RetentionClock::time_point now);
  // The requests the ledger tracks (queued, admitted and parked).
  std::size_t tracked() const { return ledger_.size(); }

  // The claimed entries in victim order (RetentionIndex::Victims), for the
  // node's reclaim order, which takes one with End.
  std::vector<EntryVictim> Victims(RetentionClock::time_point now) const;
  // Ends one entry (its claim dropped) for `reason`; false if it is gone.
  bool End(EntryId id, MissReason reason);

  std::optional<EntrySource> SourceOf(EntryId entry) const;
  // The claims (never 0) of the entries resting on `source`: what its
  // spill drops first (Changed), so a spill's sizing does not count them as
  // other holders (Llm::SpillSizesOf).
  std::vector<StateHandle> ClaimsOf(EntrySource source) const;
  // R5b2f: the longest continuation entry resting on `source` whose claim
  // holds its whole state (an idle conversation's own, which may move onto
  // the entry store in its branch's place), not past its idle cap; none
  // otherwise.
  std::optional<EntryVictim> Resting(EntrySource source, RetentionClock::time_point now) const;
  const RetentionIndex& index() const { return index_; }
  ServingRetentionStats Stats() const;

 private:
  struct Source {
    EntrySource branch;
    StateHandle claim = 0;                    // 0 once dropped
    bool own = false;                         // PublishedBlocks::own
    std::size_t count = 0;                    // PublishedBlocks::count (0: the entry's length)
    std::vector<std::uint32_t> stage_counts;  // PublishedBlocks::stage_counts
    std::uint64_t spilled = 0;                // its entry on the entry spill store (R5b2c); 0: none
    bool attached = true;                     // still resting on `branch` (Changed)
    std::vector<std::uint64_t> extents;
    std::vector<SnapshotBacking> snapshots;
    memory::ReclaimStamp stamp;  // its publication or last refresh
  };
  // A record its owner keeps: a queued request's (not yet admitted) or a
  // yielded one's (admitted, `parked.handle` its admission's).
  struct Waiting {
    Parked parked;
    bool admitted = false;
    std::weak_ptr<const void> owner;
  };

  ServingRetention(RetentionIndex index, ReleaseLedger ledger, std::uint64_t retained_cap,
                   std::uint64_t extent_bytes, DropClaim drop)
      : index_(std::move(index)),
        ledger_(std::move(ledger)),
        retained_cap_(retained_cap),
        extent_bytes_(extent_bytes),
        drop_(std::move(drop)) {}

  void Unclaim(Source& source);
  void Ended(std::span<const EndedEntry> ended);
  void DropDead();
  // The live record `owner` keeps, admitted or not as `admitted` says.
  std::vector<Waiting>::iterator Find(const void* owner, bool admitted);
  // Ends the shortest run of the victim order after which the claims and
  // `distinct` (sorted, unique) fit the cap, but for each entry of it that
  // frees nothing (every block it claims is kept by an entry outside the
  // run or named by `distinct`). False (nothing ended) when `distinct`
  // alone does not fit.
  bool MakeRoom(std::span<const std::uint64_t> distinct, RetentionClock::time_point now);

  RetentionIndex index_;
  ReleaseLedger ledger_;
  std::uint64_t retained_cap_ = 0;
  std::uint64_t extent_bytes_ = 0;
  DropClaim drop_;
  std::function<void(std::uint64_t)> drop_spilled_;
  std::function<void(std::uint64_t)> touch_spilled_;
  std::map<EntryId, Source> sources_;
  std::map<std::uint64_t, std::uint32_t> claimed_;  // extent -> entries claiming it
  std::vector<Waiting> waiting_;
  std::uint64_t published_ = 0;
  std::uint64_t refused_ = 0;
  std::uint64_t continued_ = 0;
  std::uint64_t capped_ = 0;
  std::uint64_t spilled_ = 0;
  std::uint64_t adopted_ = 0;
  std::array<std::uint64_t, kMissReasons> ended_{};
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_RETENTION_SERVING_H_
