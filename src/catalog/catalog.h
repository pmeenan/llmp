// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The node's resource catalog (D-006, D-007; docs/architecture.md#data-model-4):
// every managed backing extent, the logical resources that live in byte
// ranges of them, residency leases, registrations and generations, and what
// each memory domain holds by class and state (the occupancy ledger's
// facts). The scheduler thread is its only writer (D-048); it is not
// thread-safe and never blocks.
//
// An extent is the unit of backing: independently reclaimable, charged
// once however many resources or leases name it (invariant 5). Its state:
//
//   NONRESIDENT -> LOADING -> RESIDENT (held or not) -> EVICTING -> NONRESIDENT
//                  LOADING -> NONRESIDENT (a load that failed with known completion)
//   LOADING, EVICTING -> QUARANTINED (completion unknown; stays charged)
//   EVICTING -> RESIDENT (a cancelled eviction)
//   RESIDENT (pinned, unheld) -> NONRESIDENT (its owner released it)
//   RESIDENT (discarded, unheld) -> RESIDENT (its owner's initial contents
//     taken back with no load: ReviveDiscarded)
//
// A lease protects a closure of resident extents at the content
// generations the closure recorded, while consumers run; releasing it makes
// them eligible for reclaim without touching their contents (D-007).
// Leasing and starting an eviction exclude each other (invariant 6).
// Registrations (a buffer registered with a device or NIC) hold an extent
// the same way until they are retired.
//
// A retention claim (D-055; docs/retention-policy.md) is a retained entry's
// hold on the state blocks it covers, at the content generations it
// recorded: claims, leases and registrations combine, and an extent's
// backing is released only once none remain (invariants 2 and 5). A claim
// is not a lease: it keeps the backing in place and refuses every catalog
// mutation of the claimed contents (eviction, invalidation, in-place
// replacement), and a claimed extent no lease holds is accounted as retained
// state (kRetainedState, against M_state) rather than live state (R(G)).
// Writers that change contents without the catalog (a decode step appending
// to its leased state) may write in place only an extent their own lease
// holds alone (one lease, no claim, no registration, no alias place) and
// copy on write
// otherwise (LiveState's guard, R3d): the catalog cannot see such a write,
// so neither the content generation nor the lineage records it. Dropping a
// claim changes eligibility, never residency (D-007).
//
// A shared state block (D-146; docs/state-block-sharing.md) is one
// live-state extent: one backing, counted once in occupancy whatever holds
// it (invariant 5), mapped at its home place (where its load maps it and
// its eviction unmaps it) and at alias places in other branches' regions.
// The catalog records each alias place (AddPlace, under a lease that names
// the block, before the VMM lane maps it; RemovePlace once the lane has
// unmapped it) and refuses to release the backing, invalidate or replace
// the contents while any remains, since the provider refuses to release a
// mapped backing (providers/device_memory.h). Its lineage, assigned when it
// is sealed (first claimed), names its contents while any claim holds it
// (no in-place write can then reach it) and ends with its last claim or a
// change of contents, so a lineage never names two contents and a stale
// lookup cannot match an unclaimed block written since: a fork leases in
// its lookup's transaction. Until block-granular spill (R5), a claimed block that
// no lease holds is recovered by dropping its claims (DropClaimsOn, those
// entries miss); a leased one is never a reclaim candidate.
//
// Each load or eviction is one operation with a ticket naming it; only that
// ticket can complete, fail, cancel or quarantine it, so a late completion
// of an older operation never touches a newer one (invariants 2 and 3).
// Several requests for one load are coalesced by the resource service that
// owns the operation and its bounded waiter list (D-048); the catalog hands
// out one ticket per operation. The backing generation advances whenever an
// extent's backing is released or reassigned; the content generation
// advances when its contents are replaced or deliberately invalidated
// (invariant 4).
//
// The catalog names no model architecture and no vendor type (D-026).

#ifndef LLMP_CATALOG_CATALOG_H_
#define LLMP_CATALOG_CATALOG_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/ids.h"

namespace llmp::catalog {

using base::Bytes;

struct DomainTag {
  static constexpr const char* kName = "domain";
};
struct ExtentTag {
  static constexpr const char* kName = "extent";
};
struct ResourceTag {
  static constexpr const char* kName = "resource";
};
struct LeaseTag {
  static constexpr const char* kName = "lease";
};
struct RegistrationTag {
  static constexpr const char* kName = "registration";
};
struct ClaimTag {
  static constexpr const char* kName = "claim";
};
struct PlaceTag {
  static constexpr const char* kName = "place";
};

// A memory domain (D-004, D-026): one physical budget. A Spark is one;
// two Sparks are two; a discrete GPU would be another.
using DomainId = base::Id<DomainTag>;
using ExtentId = base::Id<ExtentTag>;
using ResourceId = base::Id<ResourceTag>;
using LeaseId = base::Id<LeaseTag>;
using RegistrationId = base::Id<RegistrationTag>;
using ClaimId = base::Id<ClaimTag>;
using PlaceId = base::Id<PlaceTag>;

// The retention index's opaque state handle (runtime::StateHandle) that
// names a claim, and back. Handle 0 names no claim; a stale handle names
// nothing the catalog still holds.
constexpr std::uint64_t ClaimHandle(ClaimId claim) {
  return (std::uint64_t{claim.generation()} << 32U) | claim.index();
}
constexpr ClaimId ClaimFromHandle(std::uint64_t handle) {
  return {static_cast<std::uint32_t>(handle), static_cast<std::uint32_t>(handle >> 32U)};
}

// What an extent holds (docs/architecture.md#memory-classes-5).
enum class MemoryClass : std::uint8_t {
  kWeights,        // immutable weights, restorable from their artifact
  kRoutedExperts,  // routed expert weights, acquired per selected closure
  kLiveState,      // KV, recurrent or compressed state of admitted requests
  kRetainedState,  // reusable completed-prefix or continuation state (D-055)
  kScratch,        // workspace and activations
  kRuntime,        // graph and runtime objects, kernel code
  kCommunication,  // registered communication buffers
  kStaging,        // bounded transfer staging
  kUnknown,        // an allocation the catalog cannot classify: always pinned
};
inline constexpr std::size_t kMemoryClassCount = 9;

// How an extent's contents can be recovered once its backing is released:
// a property of the extent, fixed when it is added.
enum class Recovery : std::uint8_t {
  kFromArtifact,  // clean: reload the same bytes from the artifact
  kDiscardable,   // contents may be dropped (scratch)
  kPreserve,      // mutable contents that must be written back, or
                  // explicitly invalidated, before release
  kPinned,        // never evictable: unknown allocations and runtime
                  // objects the catalog cannot recreate; only their owner
                  // releases them
};

enum class ExtentState : std::uint8_t {
  kNonresident,
  kLoading,
  kResident,
  kEvicting,
  kQuarantined,
};

// Where artifact content comes from: the artifact (SHA-256 of its manifest,
// D-056), a dependency group and a group-relative 2 MiB chunk. Non-artifact
// extents leave it zero. It orders ties in victim selection, so replays
// are deterministic (docs/architecture.md#victim-selection-initial-baseline).
struct ContentKey {
  std::array<std::uint8_t, 32> artifact{};
  std::uint32_t group = 0;
  std::uint32_t chunk = 0;
  auto operator<=>(const ContentKey&) const = default;
};

struct ExtentDescriptor {
  DomainId domain;
  MemoryClass memory_class = MemoryClass::kUnknown;
  Recovery recovery = Recovery::kPinned;
  // The physical bytes the backing occupies: the provider's allocation,
  // not a tensor's logical size.
  Bytes size;
  ContentKey content;
};

// Whether an eviction that writes nothing back keeps the extent's content
// generation, so a closure taken before still leases it once it is loaded
// again: artifact contents (the same bytes come back) and discardable
// scratch, which holds no contents from one job to the next (the shared
// workspace, engine/paged_node.h: a load brings fresh backing). Every other
// class's mutable contents are gone, at a new generation.
inline bool KeepsGenerationOnEviction(const ExtentDescriptor& descriptor) {
  return descriptor.recovery == Recovery::kFromArtifact ||
         (descriptor.recovery == Recovery::kDiscardable &&
          descriptor.memory_class == MemoryClass::kScratch);
}

// Occupancy of one domain, by bucket and by class: backing that exists,
// counted once per extent. Nonresident extents occupy nothing. An extent
// counts in by_class under its AccountedClass.
struct Occupancy {
  Bytes held;      // resident, with a lease or a registration, or unclaimed
                   // with an alias place still mapped (its unmap pending)
  Bytes retained;  // resident, held only by retention claims (freed once
                   // the claiming entries are dropped, D-055)
  Bytes idle;      // resident and unheld (reclaimable if evictable)
  Bytes pinned;    // resident and never evictable (unknown, runtime)
  Bytes loading;
  Bytes evicting;
  Bytes quarantined;
  std::array<Bytes, kMemoryClassCount> by_class{};

  // Everything above: what the domain's backing occupies.
  Bytes Total() const;
};

enum class CatalogError : std::uint8_t {
  kUnknownDomain,
  kUnknownId,     // stale or invalid identity
  kWrongState,    // the extent is not in the state the transition needs
  kStaleTicket,   // a ticket of an earlier or different operation
  kStaleContent,  // a closure recorded contents that have since changed
  kHeld,          // leased, registered, claimed or aliased (an alias place)
  kNotEvictable,  // pinned, or mutable contents neither preserved nor invalidated
  kNotResident,   // a lease needs every extent resident
  kBadRange,      // a range outside its extent or domain, or a bad descriptor
  kOverBudget,    // the domain's occupancy would exceed its budget
  kExhausted,     // an identity table is full
};

std::string ToString(CatalogError error);

enum class Operation : std::uint8_t { kLoad, kEvict };

// A started load or eviction: the only handle that can finish it.
struct Ticket {
  ExtentId extent;
  Operation operation = Operation::kLoad;
  std::uint64_t serial = 0;  // the extent's operation counter when it began
};

struct ExtentView {
  ExtentDescriptor descriptor;
  ExtentState state = ExtentState::kNonresident;
  std::uint64_t backing_generation = 1;
  std::uint64_t content_generation = 1;
  // The current contents were deliberately invalidated: the extent may be
  // released without preserving them. Cleared when new contents arrive.
  bool discarded = false;
  // A nonresident kPreserve extent whose current contents a write-back
  // eviction preserved whole (BeginEvict with write-back): a load restores
  // them at the same content generation. Cleared when a load completes,
  // since the resident copy is then the live one.
  bool preserved = false;
  // The content generation a write-back eviction last saved at its place
  // (0: none). While it equals content_generation, the place holds these
  // contents unless a job wrote them in place since they were restored
  // (which only their owner knows): an eviction its owner declares
  // unchanged then writes nothing (scheduler::EvictOptions::unchanged).
  std::uint64_t saved_generation = 0;
  std::uint32_t leases = 0;
  std::uint32_t registrations = 0;
  std::uint32_t claims = 0;  // retention claims
  // Alias places (D-146): places in other branches' regions that map this
  // extent's backing besides its home place, recorded by AddPlace and
  // removed by RemovePlace. The provider's mapping count of the backing is
  // one more while its home place is mapped.
  std::uint32_t places = 0;
  // The block's lineage (docs/state-block-sharing.md "Terms"): a nonzero
  // number unique in this catalog's lifetime, assigned when its contents
  // are sealed (first claimed), kept while a claim holds it, and 0 again
  // once its last claim ends or its contents change (unsealed: an
  // unclaimed block's writer may append in place, unseen). 0 for an
  // extent no claim holds.
  std::uint64_t lineage = 0;
  // The last *actual* use (a consumer ran against it), as a logical tick;
  // 0 when never used. Prefetch does not count (D-055).
  std::uint64_t last_use = 0;
};

// The class an extent's bytes count under in occupancy: a live-state block
// that retention claims hold and no lease does is retained state (against
// M_state); while any admitted request leases it, it is live state (R(G);
// docs/state-block-sharing.md "Catalog accounting and recovery").
inline MemoryClass AccountedClass(const ExtentView& extent) {
  return extent.claims > 0 && extent.leases == 0 ? MemoryClass::kRetainedState
                                                 : extent.descriptor.memory_class;
}

// A logical resource's placement: a byte range of one extent.
struct Range {
  ExtentId extent;
  Bytes offset;
  Bytes length;
};

// The unique extents a set of resources depends on, the content generation
// each held when the closure was taken, and their physical bytes counted
// once per domain.
struct Closure {
  std::vector<std::pair<ExtentId, std::uint64_t>> extents;  // sorted by extent, unique
  std::map<DomainId, Bytes> bytes_by_domain;
  // Optional monotonic revision stamped by an owner that never mutates
  // `extents` in place after stamping (0 = unversioned, compare `extents`).
  std::uint64_t revision = 0;

  static std::uint64_t NextRevision() {
    static std::atomic<std::uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
  }
};

class Catalog {
 public:
  Catalog();

  // This catalog's incarnation: nonzero and unique in the process, so a
  // lineage (unique only within one catalog) names one block in the
  // process together with it (the entry spill store's BlockKey).
  std::uint64_t incarnation() const { return incarnation_; }

  DomainId AddDomain(std::string name);
  // The domain's occupancy; empty for an unknown domain.
  Occupancy OccupancyOf(DomainId domain) const;

  // Registers backing that does not exist yet (NONRESIDENT), or, with
  // `resident`, backing that already does, such as an allocation the
  // catalog must count but cannot classify. An unknown allocation must be
  // pinned. Sizes come from untrusted manifests: a descriptor out of range,
  // or one that would overflow the domain's total, is refused.
  std::expected<ExtentId, CatalogError> AddExtent(const ExtentDescriptor& descriptor,
                                                  bool resident = false);
  // Increase an owner's unreferenced pinned runtime accounting extent. This
  // changes a host-payment high-water mark, not provider backing or a resource
  // range. The caller admits the delta before allocating against it.
  std::expected<void, CatalogError> GrowRuntimeCharge(ExtentId extent, Bytes bytes);
  // Decrease it again (its owner gave back transient construction payment,
  // ExecutionMetadataAllowance::Trim): the same preconditions, to a nonzero
  // size no larger than its current one.
  std::expected<void, CatalogError> ShrinkRuntimeCharge(ExtentId extent, Bytes bytes);
  // Forgets a NONRESIDENT extent that no resource uses.
  std::expected<void, CatalogError> RemoveExtent(ExtentId extent);
  // RESIDENT -> NONRESIDENT for a pinned extent whose owner has freed it,
  // once nothing holds it. The owner proves its retirement.
  std::expected<void, CatalogError> ReleasePinned(ExtentId extent);
  // Preflight for removing an owner's pinned allocation: no logical
  // resource, lease or registration may still name it. Does not mutate.
  std::expected<void, CatalogError> CanRetirePinned(ExtentId extent) const;
  // Owner retirement, not policy eviction: exclude new leases while an
  // unreferenced pinned allocation is freed on its provider lane. Complete,
  // cancel-before-touch and unknown use the existing eviction ticket protocol.
  std::expected<Ticket, CatalogError> BeginRetirePinned(ExtentId extent);

  std::expected<ResourceId, CatalogError> AddResource(std::span<const Range> ranges);
  std::expected<void, CatalogError> RemoveResource(ResourceId resource);

  // The closure of some resources, or of extents directly.
  std::expected<Closure, CatalogError> ClosureOf(std::span<const ResourceId> resources) const;
  std::expected<Closure, CatalogError> ClosureOfExtents(std::span<const ExtentId> extents) const;

  // NONRESIDENT -> LOADING: a new load operation, refused if the domain's
  // occupancy would exceed `budget`, its execution budget B: every
  // materialization checks actual occupancy against B (D-050). Extents
  // still evicting count until their eviction completes. A second request
  // for a load in progress joins it through the resource service, not here.
  std::expected<Ticket, CatalogError> BeginLoad(ExtentId extent, Bytes budget);
  // LOADING -> RESIDENT: the contents of the current content generation
  // are in place and verified.
  std::expected<void, CatalogError> CompleteLoad(const Ticket& ticket);
  // A load that ended without contents. If the provider proved no further
  // access, the backing is released (NONRESIDENT); otherwise the extent is
  // QUARANTINED and stays charged (D-048).
  std::expected<void, CatalogError> FailLoad(const Ticket& ticket, bool completion_known);

  // Leases every extent of a closure, all or none: each must be RESIDENT
  // with the contents the closure recorded.
  std::expected<LeaseId, CatalogError> AcquireLease(const Closure& closure);
  // Atomically replace a resident lease's closure at recorded contents. The
  // caller authenticates its holder and proves all work under it has retired.
  // Failure leaves the complete old lease unchanged; overlap counts once.
  std::expected<void, CatalogError> ReplaceLease(LeaseId lease, const Closure& closure);
  // Caller-paid exact candidate IDs. Validation grants the same authority as
  // ReplaceLease; successful exchange leaves the previous capacity in next.
  std::expected<void, CatalogError> ReplaceLease(LeaseId lease, const Closure& closure,
                                                 std::vector<ExtentId>& next);
  // Allocation-free removal from an authenticated resident lease. Every
  // removed content generation is checked before the first lease mutation.
  std::expected<void, CatalogError> RemoveLeaseExtents(
      LeaseId lease, std::span<const std::pair<ExtentId, std::uint64_t>> removed);
  // Adds one RESIDENT extent at its recorded content generation to a live
  // lease (M6 P5c: progressive loading leases). Idempotent if the lease
  // already holds `extent`. Keeps lease extents sorted and unique.
  std::expected<void, CatalogError> ExtendLease(LeaseId lease, ExtentId extent,
                                                std::uint64_t content_generation);

  // Ends a lease; its extents stay resident (release is not eviction).
  std::expected<void, CatalogError> ReleaseLease(LeaseId lease);
  // Records an actual use of every extent a lease covers, at tick.
  std::expected<void, CatalogError> RecordUse(LeaseId lease, std::uint64_t tick);

  // A retention claim on every extent of a closure, all or none: each must
  // be a RESIDENT live-state extent (kLiveState, kPreserve) of one domain
  // with the contents the closure recorded. Claimed backing stays in
  // place, and the catalog refuses to evict, invalidate or replace the
  // claimed contents, until the last claim, lease, registration and alias
  // place ends (in-place writers outside the catalog follow the sole-lease
  // rule above). Leasing claimed extents (promotion to
  // admitted work) and claiming leased ones (publication at retirement)
  // need no other step; the accounting follows (AccountedClass).
  std::expected<ClaimId, CatalogError> AddClaim(const Closure& closure);
  // Ends a claim; its extents stay resident (release is not eviction).
  // Refused for a claim already dropped (kUnknownId).
  std::expected<void, CatalogError> DropClaim(ClaimId claim);
  // The claim's extents at the generations it recorded, with their bytes:
  // what a request adopting the entry leases.
  std::expected<Closure, CatalogError> ClaimClosure(ClaimId claim) const;
  // The bytes dropping the claim would make reclaimable: its extents that no
  // other claim, no lease, no registration and no alias place holds: only
  // extents for which this claim is the last holder (D-055 victim credit).
  std::expected<Bytes, CatalogError> BytesFreedByDropping(ClaimId claim) const;
  bool HasClaim(ClaimId claim) const { return claims_.Find(claim) != nullptr; }
  // Pre-R5 recovery of a claimed block chosen as a reclaim victim
  // (docs/state-block-sharing.md "Catalog accounting and recovery"):
  // drops, whole, every claim naming it, so those entries miss, and
  // returns them, in identity order. Refused (kHeld) while a lease or
  // registration holds it: leased state is preserved, never dropped from
  // under an admitted request. Its contents and residency are untouched
  // (D-007): its owner then evicts it with write-back if its own state
  // still uses it, or invalidates it, once no alias place maps it.
  std::expected<std::vector<ClaimId>, CatalogError> DropClaimsOn(ExtentId extent);

  // Records an alias place (D-146) before the VMM lane maps `extent`'s
  // backing there: `lease` must be live and name the extent, a resident
  // live-state block (kLiveState, kPreserve) still at `content_generation`
  // (the contents the fork looked up and leased; kStaleContent otherwise),
  // so no eviction, invalidation or replacement can intervene between the
  // lookup that leased it and the mapping. The place outlives the lease: until
  // RemovePlace, the backing is not released (no BeginEvict) and the
  // contents are not invalidated or replaced (kHeld), since bytes the place
  // shows must stay the block's.
  std::expected<PlaceId, CatalogError> AddPlace(LeaseId lease, ExtentId extent,
                                                std::uint64_t content_generation);
  // Called only once the place maps nothing: the VMM lane unmapped it,
  // after the retirement of every operation that used it (their leases'
  // end), or its map was refused or rolled back with no mapping left. The
  // catalog never waits for that proof (D-007), its holder brings it. A
  // place whose map or unmap outcome is unknown is never removed: the block
  // stays resident and charged (invariant 8).
  std::expected<void, CatalogError> RemovePlace(PlaceId place);
  bool HasPlace(PlaceId place) const { return places_.Find(place) != nullptr; }

  // Refused for discarded contents (kStaleContent): nothing may write them.
  std::expected<RegistrationId, CatalogError> AddRegistration(ExtentId extent);
  // Called only once the registration's retirement is confirmed.
  std::expected<void, CatalogError> RetireRegistration(RegistrationId registration);

  // Deliberately invalidates an unheld, unclaimed, unaliased extent's
  // mutable contents: the content generation advances and the extent may be
  // released without preserving them. Artifact contents are immutable (evict them instead),
  // and pinned ones belong to their owner.
  std::expected<void, CatalogError> InvalidateContents(ExtentId extent);
  // Discards the saved contents of an unheld NONRESIDENT kPreserve extent.
  // Its next materialization starts a new content generation. An owner
  // replaces its external source before making it readable again.
  std::expected<void, CatalogError> ForgetPreserved(ExtentId extent);
  // Its place no longer holds what a write-back last saved there (its owner
  // gave the place's storage back): from now on no eviction of this RESIDENT
  // kPreserve extent may skip writing it (scheduler::EvictOptions::unchanged).
  std::expected<void, CatalogError> ForgetSaved(ExtentId extent);
  // Its owner takes back an unheld RESIDENT kPreserve extent it invalidated
  // after filling it with its initial contents (a cleared conversation's
  // zeroed state, kept for reuse): since a discarded extent can be neither
  // leased nor registered, nothing has written it since. The contents become current
  // again at a new content generation, so no closure taken before can
  // lease them.
  std::expected<void, CatalogError> ReviveDiscarded(ExtentId extent);
  // A writer, holding the sole lease with no registrations live and no
  // claim (retained contents are immutable: they are copied on write),
  // replaced a kPreserve extent's contents in place: the content
  // generation advances, so closures taken before cannot lease the new
  // contents. The caller establishes exclusive access before writing.
  // Artifact and pinned contents are never replaced this way. A reload of
  // a kPreserve extent restores its contents only if a write-back eviction
  // preserved them (ExtentView::preserved); otherwise it is fresh backing
  // for new contents at a new generation.
  std::expected<void, CatalogError> ReplaceContents(ExtentId extent);

  // RESIDENT -> EVICTING: a new eviction operation, which excludes new
  // leases. The extent must be unheld, unclaimed, mapped at no alias place
  // and evictable. With
  // `write_back`, a kPreserve extent whose contents were not invalidated
  // may be evicted too: its owner writes the contents back before releasing
  // the backing, and a completed eviction then keeps its content generation
  // and marks it preserved (invariant 4). An abandoned write-back is
  // CancelEvict.
  std::expected<Ticket, CatalogError> BeginEvict(ExtentId extent, bool write_back = false);
  // EVICTING -> NONRESIDENT once every consumer and registration is gone
  // and the backing is released or handed off; the backing generation
  // advances. Mutable contents are gone (the content generation advances)
  // unless the eviction wrote them back or KeepsGenerationOnEviction.
  std::expected<void, CatalogError> CompleteEvict(const Ticket& ticket);
  // EVICTING -> RESIDENT: the eviction was abandoned before the backing
  // was touched.
  std::expected<void, CatalogError> CancelEvict(const Ticket& ticket);
  // An eviction whose release did not complete knowably.
  std::expected<void, CatalogError> QuarantineEviction(const Ticket& ticket);

  // The sorted, unique extents a live lease holds; empty for a stale one.
  // Valid until the next mutation of the catalog.
  std::span<const ExtentId> LeaseExtents(LeaseId lease) const {
    const Lease* found = leases_.Find(lease);
    return found != nullptr ? std::span<const ExtentId>(found->extents)
                            : std::span<const ExtentId>();
  }
  bool HasLease(LeaseId lease) const { return leases_.Find(lease) != nullptr; }
  std::expected<ExtentView, CatalogError> Describe(ExtentId extent) const;
  // Every extent of a domain, in identity order.
  std::vector<std::pair<ExtentId, ExtentView>> ExtentsOf(DomainId domain) const;
  // Scheduler-owned observation for prepaid runtime extent-table growth.
  std::uint64_t ExtentStorageBytes() const { return extents_.storage_bytes(); }

  // Whether an extent could start eviction now.
  static bool Evictable(const ExtentView& extent);

  // The accounting audit (the debug-build invariant pass, docs/architecture.md
  // "Step-boundary invariant pass"): recomputes from the per-allocation
  // records what the running totals claim and returns the first
  // disagreement, naming the invariant and the values. Checked: each
  // domain's occupancy buckets and by-class sums against its extents (the
  // physical bytes counted once, by accounted class), its registered bytes;
  // each extent's lease, registration, claim, alias-place and resource
  // counts against the live leases, registrations, claims, places and
  // resources that name it; held, claimed and aliased extents are resident;
  // a claim lists live-state extents of its domain once each, sorted, at
  // their current contents; a place names live state at current contents;
  // an extent is sealed (a lineage) exactly while claimed, and no two share one.
  // Read-only; it tallies every extent (and so allocates), on the thread
  // that owns the catalog, holding no lock and with no wait of any kind.
  std::expected<void, std::string> CheckInvariants() const;

 private:
  friend struct CatalogTestAccess;  // tests corrupt the books to prove the audit fires
  std::expected<void, CatalogError> ReplaceLeaseImpl(LeaseId lease, const Closure& closure,
                                                     std::vector<ExtentId>& next,
                                                     bool check_prepared_inventory);
  struct Domain {
    std::string name;
    Occupancy occupancy;
    // Every extent's size, resident or not: it bounds every occupancy sum
    // and closure total in the domain, so none of them can overflow.
    Bytes registered;
  };
  struct ExtentRecord {
    ExtentView view;
    std::uint32_t resources = 0;             // resources placed in it
    std::uint64_t operations = 0;            // loads and evictions begun
    Operation operation = Operation::kLoad;  // the kind of the latest
    bool writing_back = false;               // the eviction in progress preserves contents
  };
  struct Resource {
    std::vector<Range> ranges;
  };
  struct Lease {
    std::vector<ExtentId> extents;
  };
  struct Registration {
    ExtentId extent;
  };
  struct Claim {
    DomainId domain;
    std::vector<std::pair<ExtentId, std::uint64_t>> extents;  // sorted, unique
  };
  struct Place {
    ExtentId extent;
  };

  // Moves an extent's bytes between occupancy buckets and classes as its
  // state or holds change; the only place occupancy changes.
  enum class Bucket : std::uint8_t {
    kNone,
    kHeld,
    kRetained,
    kIdle,
    kPinned,
    kLoading,
    kEvicting,
    kQuarantined
  };
  struct Charge {
    Bucket bucket = Bucket::kNone;
    MemoryClass memory_class = MemoryClass::kUnknown;
    bool operator==(const Charge&) const = default;
  };
  static Charge ChargeOf(const ExtentView& view);
  void Recount(ExtentRecord& record, Charge before);
  // The extent a ticket's operation is still in progress on, or the error.
  std::expected<ExtentRecord*, CatalogError> Current(const Ticket& ticket, Operation operation,
                                                     ExtentState state);
  static Ticket Begin(ExtentId id, ExtentRecord& record, Operation operation);

  // The extent's contents change: a new content generation, unsealed.
  static void NewContents(ExtentView& view);

  ExtentRecord* Extent(ExtentId id) { return extents_.Find(id); }
  const ExtentRecord* Extent(ExtentId id) const { return extents_.Find(id); }

  base::SlotTable<DomainTag, Domain> domains_;
  base::SlotTable<ExtentTag, ExtentRecord> extents_;
  base::SlotTable<ResourceTag, Resource> resources_;
  base::SlotTable<LeaseTag, Lease> leases_;
  base::SlotTable<RegistrationTag, Registration> registrations_;
  base::SlotTable<ClaimTag, Claim> claims_;
  base::SlotTable<PlaceTag, Place> places_;
  std::uint64_t next_lineage_ = 1;
  std::uint64_t incarnation_ = 0;
};

}  // namespace llmp::catalog

#endif  // LLMP_CATALOG_CATALOG_H_
