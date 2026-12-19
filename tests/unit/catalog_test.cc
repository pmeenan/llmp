// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The base identities and byte counts, and the catalog's state machine,
// closures, leases, registrations and occupancy, against the pager
// invariants they carry (docs/architecture.md#mandatory-pager-invariants-18).

#include "catalog/catalog.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

#include "base/bytes.h"
#include "base/check.h"
#include "base/ids.h"
#include "expected_error.h"
#include "providers/fake/fake_device_memory.h"

namespace llmp::catalog {
// Corrupts one piece of the catalog's books at a time, to prove the audit
// names it.
struct CatalogTestAccess {
  static void SetLeases(Catalog& c, ExtentId e, std::uint32_t n) {
    c.extents_.Find(e)->view.leases = n;
  }
  static void SetRegistrations(Catalog& c, ExtentId e, std::uint32_t n) {
    c.extents_.Find(e)->view.registrations = n;
  }
  static void SetResources(Catalog& c, ExtentId e, std::uint32_t n) {
    c.extents_.Find(e)->resources = n;
  }
  static void SetIdle(Catalog& c, DomainId d, Bytes b) { c.domains_.Find(d)->occupancy.idle = b; }
  static void SetHeldClass(Catalog& c, DomainId d, MemoryClass k, Bytes b) {
    c.domains_.Find(d)->occupancy.by_class.at(static_cast<std::size_t>(k)) = b;
  }
  static void SetRegistered(Catalog& c, DomainId d, Bytes b) { c.domains_.Find(d)->registered = b; }
  static void EraseLease(Catalog& c, LeaseId l) { (void)c.leases_.Erase(l); }
  static void SetState(Catalog& c, ExtentId e, ExtentState s) {
    c.extents_.Find(e)->view.state = s;
  }
  static std::vector<ExtentId>& LeaseExtents(Catalog& c, LeaseId l) {
    return c.leases_.Find(l)->extents;
  }
  static std::vector<Range>& Ranges(Catalog& c, ResourceId r) {
    return c.resources_.Find(r)->ranges;
  }
  static void SetPinned(Catalog& c, DomainId d, Bytes b) {
    c.domains_.Find(d)->occupancy.pinned = b;
  }
  static void SetQuarantined(Catalog& c, DomainId d, Bytes b) {
    c.domains_.Find(d)->occupancy.quarantined = b;
  }
  static void SetClaims(Catalog& c, ExtentId e, std::uint32_t n) {
    c.extents_.Find(e)->view.claims = n;
  }
  static void SetRetained(Catalog& c, DomainId d, Bytes b) {
    c.domains_.Find(d)->occupancy.retained = b;
  }
  static void SetContentGeneration(Catalog& c, ExtentId e, std::uint64_t g) {
    c.extents_.Find(e)->view.content_generation = g;
  }
  static void SetPlaces(Catalog& c, ExtentId e, std::uint32_t n) {
    c.extents_.Find(e)->view.places = n;
  }
  static void SetLineage(Catalog& c, ExtentId e, std::uint64_t l) {
    c.extents_.Find(e)->view.lineage = l;
  }
};
}  // namespace llmp::catalog

namespace {

using llmp::base::Bytes;
using llmp::catalog::CatalogTestAccess;
using llmp::catalog::ClaimId;
using llmp::catalog::LeaseId;
using llmp::test_support::Failed;
using llmp::base::operator""_KiB;
using llmp::base::operator""_MiB;
using llmp::catalog::Catalog;
using llmp::catalog::CatalogError;
using llmp::catalog::Closure;
using llmp::catalog::DomainId;
using llmp::catalog::ExtentDescriptor;
using llmp::catalog::ExtentId;
using llmp::catalog::ExtentState;
using llmp::catalog::ExtentView;
using llmp::catalog::MemoryClass;
using llmp::catalog::Operation;
using llmp::catalog::Range;
using llmp::catalog::Recovery;
using llmp::catalog::ResourceId;
using llmp::providers::fake::FakeDeviceMemory;
using ::testing::ElementsAre;
using ::testing::Pair;

// Large enough that no test here meets it.
constexpr Bytes kBudget = 1024_MiB;

struct ThingTag {
  static constexpr const char* kName = "thing";
};

TEST(SlotTable, StaleIdentitiesNameNothing) {
  llmp::base::SlotTable<ThingTag, int> table;
  const auto first = table.Insert(1);
  ASSERT_TRUE(first.valid());
  EXPECT_EQ(*table.Find(first), 1);
  EXPECT_TRUE(table.Erase(first));
  EXPECT_EQ(table.Find(first), nullptr);
  EXPECT_FALSE(table.Erase(first));
  const auto second = table.Insert(2);  // reuses the slot, a new generation
  EXPECT_EQ(second.index(), first.index());
  EXPECT_NE(second.generation(), first.generation());
  EXPECT_EQ(table.Find(first), nullptr);
  EXPECT_EQ(*table.Find(second), 2);
  EXPECT_EQ(table.Find({}), nullptr);
  EXPECT_EQ(second.ToString(), std::string("thing#0.2"));
}

TEST(Bytes, ArithmeticIsChecked) {
  static_assert(0_KiB == Bytes());
  static_assert(0_MiB == Bytes());
  static_assert(2_KiB == Bytes(2048));
  static_assert(18014398509481983_KiB == Bytes(UINT64_MAX - 1023));
  static_assert(17592186044415_MiB == Bytes(UINT64_MAX - 1048575));
  EXPECT_EQ(Bytes(2).Plus(Bytes(3)), Bytes(5));
  EXPECT_FALSE(Bytes(UINT64_MAX).Plus(Bytes(1)).has_value());
  EXPECT_EQ(Bytes(5).Minus(Bytes(3)), Bytes(2));
  EXPECT_FALSE(Bytes(3).Minus(Bytes(5)).has_value());
  EXPECT_EQ(2_MiB, Bytes(std::uint64_t{2} * 1024 * 1024));
}

TEST(CheckDeathTest, AViolatedInvariantIsFatal) {
  EXPECT_DEATH(llmp::base::Check(false, "the test's invariant"),
               "internal invariant violated: the test's invariant");
}

class CatalogTest : public ::testing::Test {
 protected:
  void SetUp() override { domain_ = catalog_.AddDomain("spark"); }

  ExtentId Weights(std::uint32_t chunk, Bytes size = 2_MiB) {
    ExtentDescriptor descriptor{.domain = domain_,
                                .memory_class = MemoryClass::kWeights,
                                .recovery = Recovery::kFromArtifact,
                                .size = size,
                                .content = {}};
    descriptor.content.chunk = chunk;
    auto extent = catalog_.AddExtent(descriptor);
    EXPECT_TRUE(extent.has_value());
    return extent.value_or(ExtentId{});
  }

  void Load(ExtentId extent) {
    auto ticket = catalog_.BeginLoad(extent, kBudget);
    ASSERT_TRUE(ticket.has_value());
    ASSERT_TRUE(catalog_.CompleteLoad(*ticket).has_value());
  }

  ExtentState State(ExtentId extent) { return catalog_.Describe(extent).value().state; }

  Closure Of(std::initializer_list<ExtentId> extents) {
    const std::vector<ExtentId> list(extents);
    return catalog_.ClosureOfExtents(list).value();
  }

  Catalog catalog_;
  DomainId domain_;
};

TEST_F(CatalogTest, LoadsEvictsAndAdvancesGenerations) {
  const ExtentId extent = Weights(0);
  EXPECT_EQ(State(extent), ExtentState::kNonresident);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), Bytes());
  auto ticket = catalog_.BeginLoad(extent, kBudget);
  ASSERT_TRUE(ticket.has_value());
  EXPECT_EQ(catalog_.OccupancyOf(domain_).loading, 2_MiB);
  ASSERT_TRUE(catalog_.CompleteLoad(*ticket).has_value());
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, 2_MiB);
  auto evict = catalog_.BeginEvict(extent);
  ASSERT_TRUE(evict.has_value());
  EXPECT_EQ(catalog_.OccupancyOf(domain_).evicting, 2_MiB);
  ASSERT_TRUE(catalog_.CompleteEvict(*evict).has_value());
  const auto view = catalog_.Describe(extent).value();
  EXPECT_EQ(view.state, ExtentState::kNonresident);
  EXPECT_EQ(view.backing_generation, 2U);
  EXPECT_EQ(view.content_generation, 1U);  // artifact contents are unchanged
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), Bytes());
}

// Invariants 2 and 3: a ticket names one operation. A late completion of
// an earlier load or eviction cannot publish or release anything, even
// when a newer operation of the same kind is in progress.
TEST_F(CatalogTest, StaleTicketsCannotTouchANewerOperation) {
  const ExtentId extent = Weights(0);
  auto first = catalog_.BeginLoad(extent, kBudget).value();
  ASSERT_TRUE(catalog_.FailLoad(first, /*completion_known=*/true).has_value());
  auto second = catalog_.BeginLoad(extent, kBudget).value();
  EXPECT_EQ(Failed(catalog_.CompleteLoad(first)), CatalogError::kStaleTicket);
  EXPECT_EQ(Failed(catalog_.FailLoad(first, false)), CatalogError::kStaleTicket);
  EXPECT_EQ(State(extent), ExtentState::kLoading);
  ASSERT_TRUE(catalog_.CompleteLoad(second).has_value());
  // An eviction cancelled, then begun again: the first ticket is dead.
  auto cancelled = catalog_.BeginEvict(extent).value();
  ASSERT_TRUE(catalog_.CancelEvict(cancelled).has_value());
  auto evict = catalog_.BeginEvict(extent).value();
  EXPECT_EQ(Failed(catalog_.CompleteEvict(cancelled)), CatalogError::kStaleTicket);
  EXPECT_EQ(Failed(catalog_.QuarantineEviction(cancelled)), CatalogError::kStaleTicket);
  EXPECT_EQ(State(extent), ExtentState::kEvicting);
  // A load ticket cannot finish an eviction, nor the reverse.
  const llmp::catalog::Ticket as_load{
      .extent = extent, .operation = Operation::kLoad, .serial = evict.serial};
  EXPECT_EQ(Failed(catalog_.CompleteLoad(as_load)), CatalogError::kStaleTicket);
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  EXPECT_EQ(Failed(catalog_.CompleteEvict(evict)), CatalogError::kWrongState);
  auto reload = catalog_.BeginLoad(extent, kBudget).value();
  EXPECT_EQ(Failed(catalog_.CancelEvict(evict)), CatalogError::kStaleTicket);
  EXPECT_TRUE(catalog_.CompleteLoad(reload).has_value());
}

// Joining a load in progress is the resource service's job (D-048): the
// catalog starts one operation and refuses a second.
TEST_F(CatalogTest, ALoadInProgressIsNotStartedTwice) {
  const ExtentId extent = Weights(0);
  auto ticket = catalog_.BeginLoad(extent, kBudget).value();
  EXPECT_EQ(Failed(catalog_.BeginLoad(extent, kBudget)), CatalogError::kWrongState);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).loading, 2_MiB);  // charged once
  ASSERT_TRUE(catalog_.CompleteLoad(ticket).has_value());
  EXPECT_EQ(Failed(catalog_.CompleteLoad(ticket)), CatalogError::kWrongState);
}

// Every materialization checks actual occupancy against B (D-050), and
// capacity an eviction will free is not available until it completes.
TEST_F(CatalogTest, LoadsNeverExceedTheBudget) {
  const ExtentId first = Weights(0);
  const ExtentId second = Weights(1);
  auto ticket = catalog_.BeginLoad(first, 3_MiB).value();
  EXPECT_EQ(Failed(catalog_.BeginLoad(second, 3_MiB)), CatalogError::kOverBudget);
  EXPECT_EQ(State(second), ExtentState::kNonresident);
  ASSERT_TRUE(catalog_.CompleteLoad(ticket).has_value());
  auto evict = catalog_.BeginEvict(first).value();
  EXPECT_EQ(Failed(catalog_.BeginLoad(second, 3_MiB)), CatalogError::kOverBudget);
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  EXPECT_TRUE(catalog_.BeginLoad(second, 4_MiB).has_value());  // exactly B
}

// Invariant 8: an unknown completion is not reclaimed memory.
TEST_F(CatalogTest, UnknownCompletionQuarantinesAndStaysCharged) {
  const ExtentId extent = Weights(0);
  auto ticket = catalog_.BeginLoad(extent, kBudget).value();
  ASSERT_TRUE(catalog_.FailLoad(ticket, /*completion_known=*/false).has_value());
  EXPECT_EQ(State(extent), ExtentState::kQuarantined);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).quarantined, 2_MiB);
  EXPECT_EQ(Failed(catalog_.BeginLoad(extent, kBudget)), CatalogError::kWrongState);
  EXPECT_EQ(Failed(catalog_.BeginEvict(extent)), CatalogError::kWrongState);
  EXPECT_EQ(Failed(catalog_.RemoveExtent(extent)), CatalogError::kWrongState);

  const ExtentId other = Weights(1);
  Load(other);
  auto evict = catalog_.BeginEvict(other).value();
  ASSERT_TRUE(catalog_.QuarantineEviction(evict).has_value());
  EXPECT_EQ(catalog_.OccupancyOf(domain_).quarantined, 4_MiB);
}

// Invariant 5: shared backing is counted once.
TEST_F(CatalogTest, ClosuresCountSharedExtentsOnce) {
  const ExtentId shared = Weights(0);
  const ExtentId own = Weights(1);
  const std::vector<Range> tied = {{.extent = shared, .offset = Bytes(0), .length = 1_MiB}};
  const std::vector<Range> embedding = {{.extent = shared, .offset = 1_MiB, .length = 1_MiB},
                                        {.extent = own, .offset = Bytes(0), .length = 2_MiB}};
  const ResourceId a = catalog_.AddResource(tied).value();
  const ResourceId b = catalog_.AddResource(embedding).value();
  const std::vector<ResourceId> both = {a, b, a};
  const Closure closure = catalog_.ClosureOf(both).value();
  EXPECT_THAT(closure.extents, ElementsAre(Pair(shared, 1U), Pair(own, 1U)));
  EXPECT_EQ(closure.bytes_by_domain.at(domain_), 4_MiB);
  // A range must lie inside its extent.
  const std::vector<Range> outside = {{.extent = own, .offset = 1_MiB, .length = 2_MiB}};
  EXPECT_EQ(Failed(catalog_.AddResource(outside)), CatalogError::kBadRange);
  // An extent a resource uses cannot be forgotten.
  EXPECT_EQ(Failed(catalog_.RemoveExtent(own)), CatalogError::kWrongState);
  ASSERT_TRUE(catalog_.RemoveResource(b).has_value());
  EXPECT_TRUE(catalog_.RemoveExtent(own).has_value());
}

// Invariant 6: leasing and starting an eviction exclude each other, and a
// lease is all or none.
TEST_F(CatalogTest, LeasesAndEvictionExcludeEachOther) {
  const ExtentId a = Weights(0);
  const ExtentId b = Weights(1);
  Load(a);
  const Closure only_a = Of({a});
  const Closure both = Of({a, b});
  EXPECT_EQ(Failed(catalog_.AcquireLease(both)), CatalogError::kNotResident);
  EXPECT_EQ(catalog_.Describe(a).value().leases, 0U);  // nothing half-leased
  const auto lease = catalog_.AcquireLease(only_a).value();
  EXPECT_EQ(catalog_.OccupancyOf(domain_).held, 2_MiB);
  EXPECT_EQ(Failed(catalog_.BeginEvict(a)), CatalogError::kHeld);
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
  // Releasing is not evicting: the contents stay resident and eligible.
  EXPECT_EQ(State(a), ExtentState::kResident);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, 2_MiB);
  EXPECT_EQ(Failed(catalog_.ReleaseLease(lease)), CatalogError::kUnknownId);
  auto evict = catalog_.BeginEvict(a).value();
  EXPECT_EQ(Failed(catalog_.AcquireLease(only_a)), CatalogError::kNotResident);
  ASSERT_TRUE(catalog_.CancelEvict(evict).has_value());
  EXPECT_TRUE(catalog_.AcquireLease(only_a).has_value());
}

TEST_F(CatalogTest, ALeaseReplacementIsAtomicAndCountsSharedBackingOnce) {
  const auto a = Weights(0);
  const auto b = Weights(1);
  const auto absent = Weights(2);
  Load(a);
  Load(b);
  auto lease = catalog_.AcquireLease(Of({a}));
  ASSERT_TRUE(lease);
  auto peer = catalog_.AcquireLease(Of({a}));
  ASSERT_TRUE(peer);
  const auto before = catalog_.OccupancyOf(domain_);
  EXPECT_EQ(Failed(catalog_.ReplaceLease(*lease, Of({a, absent}))), CatalogError::kNotResident);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).held, before.held);
  EXPECT_EQ(catalog_.Describe(a)->leases, 2U);
  EXPECT_EQ(catalog_.Describe(b)->leases, 0U);
  auto stale = Of({a, b});
  ++stale.extents.back().second;
  EXPECT_EQ(Failed(catalog_.ReplaceLease(*lease, stale)), CatalogError::kStaleContent);
  EXPECT_EQ(catalog_.Describe(a)->leases, 2U);
  ASSERT_TRUE(catalog_.ReplaceLease(*lease, Of({a, b})));
  EXPECT_EQ(catalog_.Describe(a)->leases, 2U);
  EXPECT_EQ(catalog_.Describe(b)->leases, 1U);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).held, 4_MiB);
  ASSERT_TRUE(catalog_.ReplaceLease(*lease, Of({b})));
  EXPECT_EQ(catalog_.Describe(a)->leases, 1U);
  EXPECT_EQ(catalog_.Describe(b)->leases, 1U);
  ASSERT_TRUE(catalog_.ReleaseLease(*lease));
  ASSERT_TRUE(catalog_.ReleaseLease(*peer));
  EXPECT_EQ(catalog_.OccupancyOf(domain_).held, Bytes{});
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, 4_MiB);
}

TEST_F(CatalogTest, PreparedLeaseStorageAndPrivateRemovalRefuseBeforeAnyMutation) {
  const auto a = Weights(0);
  const auto b = Weights(1);
  const auto foreign = Weights(2);
  Load(a);
  Load(b);
  Load(foreign);
  const auto original = Of({a});
  const auto candidate = Of({a, b});
  const auto lease = catalog_.AcquireLease(original);
  ASSERT_TRUE(lease);
  std::vector<ExtentId> wrong = {b, a};
  EXPECT_FALSE(catalog_.ReplaceLease(*lease, candidate, wrong));
  EXPECT_EQ(catalog_.Describe(a)->leases, 1U);
  EXPECT_EQ(catalog_.Describe(b)->leases, 0U);
  std::vector<ExtentId> storage = {a, b};
  const auto* allocation = storage.data();
  ASSERT_TRUE(catalog_.ReplaceLease(*lease, candidate, storage));
  EXPECT_THAT(storage, ElementsAre(a));  // original capacity/IDs returned to its payer
  auto stale = Of({b});
  ++stale.extents.front().second;
  EXPECT_EQ(Failed(catalog_.RemoveLeaseExtents(*lease, stale.extents)),
            CatalogError::kStaleContent);
  EXPECT_FALSE(catalog_.RemoveLeaseExtents(*lease, Of({foreign}).extents));
  auto duplicate = Of({b});
  duplicate.extents.push_back(duplicate.extents.front());
  EXPECT_FALSE(catalog_.RemoveLeaseExtents(*lease, duplicate.extents));
  EXPECT_EQ(catalog_.Describe(a)->leases, 1U);
  EXPECT_EQ(catalog_.Describe(b)->leases, 1U);
  const auto removed = Of({b});
  ASSERT_TRUE(catalog_.RemoveLeaseExtents(*lease, removed.extents));
  EXPECT_EQ(catalog_.Describe(a)->leases, 1U);
  EXPECT_EQ(catalog_.Describe(b)->leases, 0U);
  // The installed vector is retained in place. A prepared replacement returns
  // its original allocation, proving reverse did not swap in a new container.
  std::vector<ExtentId> next = {a, b};
  ASSERT_TRUE(catalog_.ReplaceLease(*lease, candidate, next));
  EXPECT_EQ(next.data(), allocation);
  EXPECT_THAT(next, ElementsAre(a));
  ASSERT_TRUE(catalog_.ReleaseLease(*lease));
  EXPECT_EQ(catalog_.OccupancyOf(domain_).held, Bytes{});
}

TEST_F(CatalogTest, RegistrationsHoldLikeLeases) {
  const ExtentId extent = Weights(0);
  EXPECT_EQ(Failed(catalog_.AddRegistration(extent)), CatalogError::kNotResident);
  Load(extent);
  const auto registration = catalog_.AddRegistration(extent).value();
  EXPECT_EQ(Failed(catalog_.BeginEvict(extent)), CatalogError::kHeld);
  ASSERT_TRUE(catalog_.RetireRegistration(registration).has_value());
  EXPECT_TRUE(catalog_.BeginEvict(extent).has_value());
}

// Invariant 4: mutable contents are preserved or deliberately invalidated,
// and a closure taken before contents changed cannot lease the new ones.
TEST_F(CatalogTest, MutableStateMustBeInvalidatedBeforeEviction) {
  const auto state = catalog_
                         .AddExtent({.domain = domain_,
                                     .memory_class = MemoryClass::kLiveState,
                                     .recovery = Recovery::kPreserve,
                                     .size = 2_MiB,
                                     .content = {}})
                         .value();
  Load(state);
  EXPECT_EQ(Failed(catalog_.BeginEvict(state)), CatalogError::kNotEvictable);
  const Closure old = Of({state});
  const auto before = catalog_.Describe(state).value().content_generation;
  ASSERT_TRUE(catalog_.InvalidateContents(state).has_value());
  EXPECT_EQ(catalog_.Describe(state).value().content_generation, before + 1);
  EXPECT_TRUE(catalog_.Describe(state).value().discarded);
  // Recovery is intrinsic: invalidating does not relabel the extent.
  EXPECT_EQ(catalog_.Describe(state).value().descriptor.recovery, Recovery::kPreserve);
  EXPECT_EQ(Failed(catalog_.AcquireLease(old)), CatalogError::kStaleContent);
  EXPECT_EQ(Failed(catalog_.AcquireLease(Of({state}))), CatalogError::kStaleContent);  // discarded
  auto evict = catalog_.BeginEvict(state).value();
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  EXPECT_EQ(catalog_.Describe(state).value().content_generation, before + 2);  // gone
  // New contents are preserved again: not evictable until invalidated.
  Load(state);
  EXPECT_FALSE(catalog_.Describe(state).value().discarded);
  EXPECT_EQ(Failed(catalog_.BeginEvict(state)), CatalogError::kNotEvictable);
  const auto lease = catalog_.AcquireLease(Of({state})).value();
  const Closure taken = Of({state});
  ASSERT_TRUE(catalog_.ReplaceContents(state).has_value());  // the writer, under its lease
  EXPECT_EQ(Failed(catalog_.AcquireLease(taken)), CatalogError::kStaleContent);
  EXPECT_EQ(Failed(catalog_.BeginEvict(state)), CatalogError::kHeld);
  // Leased contents cannot be invalidated under their readers.
  EXPECT_EQ(Failed(catalog_.InvalidateContents(state)), CatalogError::kHeld);
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
  EXPECT_EQ(Failed(catalog_.BeginEvict(state)), CatalogError::kNotEvictable);
}

// An owner may take back resident state it zeroed and then invalidated
// (a cleared conversation's backing kept for reuse): only unheld, only
// discarded, and at a new generation that no earlier closure can lease.
TEST_F(CatalogTest, DiscardedStateIsRevivedOnlyByItsUnheldOwnerAtANewGeneration) {
  const auto state = catalog_
                         .AddExtent({.domain = domain_,
                                     .memory_class = MemoryClass::kLiveState,
                                     .recovery = Recovery::kPreserve,
                                     .size = 2_MiB,
                                     .content = {}})
                         .value();
  Load(state);
  EXPECT_EQ(Failed(catalog_.ReviveDiscarded(state)), CatalogError::kWrongState);  // live
  ASSERT_TRUE(catalog_.InvalidateContents(state).has_value());
  const Closure discarded = Of({state});
  const auto before = catalog_.Describe(state).value().content_generation;
  ASSERT_TRUE(catalog_.ReviveDiscarded(state).has_value());
  EXPECT_FALSE(catalog_.Describe(state).value().discarded);
  EXPECT_EQ(catalog_.Describe(state).value().content_generation, before + 1);
  EXPECT_EQ(Failed(catalog_.AcquireLease(discarded)), CatalogError::kStaleContent);
  // Live again: preserved, so not evictable until invalidated.
  EXPECT_EQ(Failed(catalog_.BeginEvict(state)), CatalogError::kNotEvictable);
  EXPECT_EQ(Failed(catalog_.ReviveDiscarded(state)), CatalogError::kWrongState);
  const auto lease = catalog_.AcquireLease(Of({state})).value();
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
  // Registered: not revivable. Discarded: not registrable.
  const auto registration = catalog_.AddRegistration(state).value();
  EXPECT_EQ(Failed(catalog_.InvalidateContents(state)), CatalogError::kHeld);
  ASSERT_TRUE(catalog_.RetireRegistration(registration).has_value());
  ASSERT_TRUE(catalog_.InvalidateContents(state).has_value());
  EXPECT_EQ(Failed(catalog_.AddRegistration(state)), CatalogError::kStaleContent);
  // Reclaimed meanwhile: nothing resident to take back.
  auto evict = catalog_.BeginEvict(state).value();
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  EXPECT_EQ(Failed(catalog_.ReviveDiscarded(state)), CatalogError::kWrongState);
  const auto weights = catalog_
                           .AddExtent({.domain = domain_,
                                       .memory_class = MemoryClass::kWeights,
                                       .recovery = Recovery::kFromArtifact,
                                       .size = 2_MiB,
                                       .content = {}})
                           .value();
  Load(weights);
  EXPECT_EQ(Failed(catalog_.ReviveDiscarded(weights)), CatalogError::kWrongState);
}

// Write-back (invariant 4): live mutable contents may be evicted only by
// an eviction that writes them back. A completed one keeps the content
// generation and marks the contents preserved, so a closure taken before
// is still current and a load restores it; an abandoned one leaves them
// resident and unpreserved. Invalidated contents and other classes are
// never written back.
TEST_F(CatalogTest, AWriteBackEvictionPreservesTheContentGeneration) {
  const auto state = catalog_
                         .AddExtent({.domain = domain_,
                                     .memory_class = MemoryClass::kLiveState,
                                     .recovery = Recovery::kPreserve,
                                     .size = 2_MiB,
                                     .content = {}})
                         .value();
  const auto weights = catalog_
                           .AddExtent({.domain = domain_,
                                       .memory_class = MemoryClass::kWeights,
                                       .recovery = Recovery::kFromArtifact,
                                       .size = 2_MiB,
                                       .content = {}})
                           .value();
  Load(state);
  Load(weights);
  EXPECT_EQ(Failed(catalog_.BeginEvict(weights, true)), CatalogError::kNotEvictable);
  const Closure taken = Of({state});
  const auto contents = catalog_.Describe(state).value().content_generation;

  // Abandoned: resident again, nothing preserved.
  auto abandoned = catalog_.BeginEvict(state, true).value();
  EXPECT_EQ(Failed(catalog_.AcquireLease(taken)), CatalogError::kNotResident);
  ASSERT_TRUE(catalog_.CancelEvict(abandoned).has_value());
  EXPECT_EQ(catalog_.Describe(state).value().state, ExtentState::kResident);
  EXPECT_FALSE(catalog_.Describe(state).value().preserved);
  // A plain eviction of the same contents is still refused.
  EXPECT_EQ(Failed(catalog_.BeginEvict(state)), CatalogError::kNotEvictable);

  auto written = catalog_.BeginEvict(state, true).value();
  ASSERT_TRUE(catalog_.CompleteEvict(written).has_value());
  EXPECT_EQ(catalog_.Describe(state).value().state, ExtentState::kNonresident);
  EXPECT_TRUE(catalog_.Describe(state).value().preserved);
  EXPECT_EQ(catalog_.Describe(state).value().content_generation, contents);
  // A failed restore keeps them preserved; a completed one hands the live
  // copy back, under the closure taken before.
  auto failed = catalog_.BeginLoad(state, kBudget).value();
  ASSERT_TRUE(catalog_.FailLoad(failed, true).has_value());
  EXPECT_TRUE(catalog_.Describe(state).value().preserved);
  Load(state);
  EXPECT_FALSE(catalog_.Describe(state).value().preserved);
  const auto lease = catalog_.AcquireLease(taken).value();
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());

  // Invalidated contents are evicted plainly, never written back.
  ASSERT_TRUE(catalog_.InvalidateContents(state).has_value());
  EXPECT_EQ(Failed(catalog_.BeginEvict(state, true)), CatalogError::kNotEvictable);
  auto plain = catalog_.BeginEvict(state).value();
  ASSERT_TRUE(catalog_.CompleteEvict(plain).has_value());
  EXPECT_FALSE(catalog_.Describe(state).value().preserved);
  EXPECT_EQ(catalog_.Describe(state).value().content_generation, contents + 2);
}

TEST_F(CatalogTest, ReplacingContentsRequiresExclusiveAccess) {
  const auto state = catalog_
                         .AddExtent({.domain = domain_,
                                     .memory_class = MemoryClass::kLiveState,
                                     .recovery = Recovery::kPreserve,
                                     .size = 2_MiB,
                                     .content = {}},
                                    /*resident=*/true)
                         .value();
  const Closure contents = Of({state});
  const auto writer = catalog_.AcquireLease(contents).value();
  const auto reader = catalog_.AcquireLease(contents).value();
  EXPECT_EQ(Failed(catalog_.ReplaceContents(state)), CatalogError::kHeld);
  EXPECT_EQ(catalog_.Describe(state).value().content_generation, 1U);
  ASSERT_TRUE(catalog_.ReleaseLease(reader).has_value());
  const auto registration = catalog_.AddRegistration(state).value();
  EXPECT_EQ(Failed(catalog_.ReplaceContents(state)), CatalogError::kHeld);
  EXPECT_EQ(catalog_.Describe(state).value().content_generation, 1U);
  ASSERT_TRUE(catalog_.RetireRegistration(registration).has_value());
  ASSERT_TRUE(catalog_.ReplaceContents(state).has_value());
  EXPECT_EQ(Failed(catalog_.AcquireLease(contents)), CatalogError::kStaleContent);
  EXPECT_TRUE(catalog_.ReleaseLease(writer).has_value());
}

// Artifact contents are never replaced in place; a reload restores them
// at the same content generation.
TEST_F(CatalogTest, ForgettingSavedStateInvalidatesOldClosuresAndCannotForgetImmutableContents) {
  const auto state = catalog_
                         .AddExtent({.domain = domain_,
                                     .memory_class = MemoryClass::kLiveState,
                                     .recovery = Recovery::kPreserve,
                                     .size = 2_MiB,
                                     .content = {}})
                         .value();
  Load(state);
  EXPECT_EQ(Failed(catalog_.ForgetPreserved(state)), CatalogError::kWrongState);
  const auto before = Of({state});
  const auto ticket = catalog_.BeginEvict(state, true).value();
  EXPECT_EQ(Failed(catalog_.ForgetPreserved(state)), CatalogError::kWrongState);
  ASSERT_TRUE(catalog_.CompleteEvict(ticket));
  ASSERT_TRUE(catalog_.Describe(state)->preserved);
  const auto generation = catalog_.Describe(state)->content_generation;
  ASSERT_TRUE(catalog_.ForgetPreserved(state));
  EXPECT_FALSE(catalog_.Describe(state)->preserved);
  EXPECT_GT(catalog_.Describe(state)->content_generation, generation);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), Bytes());
  Load(state);
  EXPECT_EQ(Failed(catalog_.AcquireLease(before)), CatalogError::kStaleContent);
  EXPECT_EQ(Failed(catalog_.ForgetPreserved(Weights(7))), CatalogError::kWrongState);
  EXPECT_EQ(Failed(catalog_.ForgetPreserved({})), CatalogError::kUnknownId);
}

TEST_F(CatalogTest, ArtifactContentsAreNotReplaced) {
  const ExtentId extent = Weights(0);
  Load(extent);
  EXPECT_EQ(Failed(catalog_.ReplaceContents(extent)), CatalogError::kWrongState);
  const Closure closure = Of({extent});
  auto evict = catalog_.BeginEvict(extent).value();
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  Load(extent);
  EXPECT_TRUE(catalog_.AcquireLease(closure).has_value());
}

// Unknown allocations are charged and never evictable (D-006).
TEST_F(CatalogTest, UnknownAllocationsArePinned) {
  const auto unknown = catalog_
                           .AddExtent({.domain = domain_,
                                       .memory_class = MemoryClass::kUnknown,
                                       .recovery = Recovery::kPinned,
                                       .size = 3_MiB,
                                       .content = {}},
                                      /*resident=*/true)
                           .value();
  const auto occupancy = catalog_.OccupancyOf(domain_);
  EXPECT_EQ(occupancy.pinned, 3_MiB);
  EXPECT_EQ(occupancy.by_class.at(static_cast<std::size_t>(MemoryClass::kUnknown)), 3_MiB);
  EXPECT_EQ(Failed(catalog_.BeginEvict(unknown)), CatalogError::kNotEvictable);
  EXPECT_EQ(Failed(catalog_.InvalidateContents(unknown)), CatalogError::kWrongState);
  EXPECT_EQ(Failed(catalog_.ReplaceContents(unknown)), CatalogError::kWrongState);
  EXPECT_FALSE(Catalog::Evictable(catalog_.Describe(unknown).value()));
  // An unknown allocation that is not pinned is refused.
  EXPECT_EQ(Failed(catalog_.AddExtent({.domain = domain_,
                                       .memory_class = MemoryClass::kUnknown,
                                       .recovery = Recovery::kFromArtifact,
                                       .size = 2_MiB,
                                       .content = {}},
                                      /*resident=*/true)),
            CatalogError::kBadRange);
  // Its owner releases it once nothing holds it.
  const auto registration = catalog_.AddRegistration(unknown).value();
  EXPECT_EQ(Failed(catalog_.ReleasePinned(unknown)), CatalogError::kHeld);
  ASSERT_TRUE(catalog_.RetireRegistration(registration).has_value());
  ASSERT_TRUE(catalog_.ReleasePinned(unknown).has_value());
  EXPECT_EQ(State(unknown), ExtentState::kNonresident);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), Bytes());
  EXPECT_EQ(Failed(catalog_.ReleasePinned(Weights(1))), CatalogError::kWrongState);
}

// Descriptors come from untrusted manifests: out-of-range fields and sizes
// that would overflow the domain's total are refused, never fatal.
TEST_F(CatalogTest, DescriptorsAreChecked) {
  const auto add = [&](MemoryClass memory_class, Recovery recovery, Bytes size) {
    return catalog_.AddExtent({.domain = domain_,
                               .memory_class = memory_class,
                               .recovery = recovery,
                               .size = size,
                               .content = {}},
                              /*resident=*/true);
  };
  // Deliberately out of range, as a corrupt manifest could be.
  const auto bad_class =
      static_cast<MemoryClass>(9);  // NOLINT(clang-analyzer-optin.core.EnumCastOutOfRange)
  const auto bad_recovery =
      static_cast<Recovery>(4);  // NOLINT(clang-analyzer-optin.core.EnumCastOutOfRange)
  EXPECT_EQ(Failed(add(bad_class, Recovery::kPinned, 2_MiB)), CatalogError::kBadRange);
  EXPECT_EQ(Failed(add(MemoryClass::kScratch, bad_recovery, 2_MiB)), CatalogError::kBadRange);
  EXPECT_EQ(Failed(add(MemoryClass::kScratch, Recovery::kDiscardable, Bytes())),
            CatalogError::kBadRange);
  const Bytes half(std::uint64_t{1} << 63);
  ASSERT_TRUE(add(MemoryClass::kScratch, Recovery::kDiscardable, half).has_value());
  EXPECT_EQ(Failed(add(MemoryClass::kScratch, Recovery::kDiscardable, half)),
            CatalogError::kBadRange);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), half);
}

// Only the writer holding a lease replaces preserved contents; artifact
// contents cannot be invalidated; discarded scratch is usable once reloaded.
TEST_F(CatalogTest, ContentChangesNeedTheRightHolder) {
  const auto scratch = catalog_
                           .AddExtent({.domain = domain_,
                                       .memory_class = MemoryClass::kScratch,
                                       .recovery = Recovery::kDiscardable,
                                       .size = 2_MiB,
                                       .content = {}})
                           .value();
  const auto state = catalog_
                         .AddExtent({.domain = domain_,
                                     .memory_class = MemoryClass::kLiveState,
                                     .recovery = Recovery::kPreserve,
                                     .size = 2_MiB,
                                     .content = {}})
                         .value();
  const ExtentId weights = Weights(0);
  Load(scratch);
  Load(state);
  Load(weights);
  EXPECT_EQ(Failed(catalog_.ReplaceContents(state)), CatalogError::kWrongState);  // no lease
  EXPECT_EQ(Failed(catalog_.InvalidateContents(weights)), CatalogError::kWrongState);
  // Scratch is no one's: evicting it keeps its generation, so a closure
  // taken before leases it once it is loaded again; an explicit
  // invalidation advances it.
  const auto before = Of({scratch});
  auto dropped = catalog_.BeginEvict(scratch).value();
  ASSERT_TRUE(catalog_.CompleteEvict(dropped).has_value());
  EXPECT_EQ(catalog_.Describe(scratch).value().content_generation, before.extents.front().second);
  Load(scratch);
  const auto again = catalog_.AcquireLease(before);
  ASSERT_TRUE(again.has_value());
  ASSERT_TRUE(catalog_.ReleaseLease(*again).has_value());
  ASSERT_TRUE(catalog_.InvalidateContents(scratch).has_value());
  EXPECT_GT(catalog_.Describe(scratch).value().content_generation, before.extents.front().second);
  auto evict = catalog_.BeginEvict(scratch).value();
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  EXPECT_FALSE(catalog_.Describe(scratch).value().discarded);
  Load(scratch);
  EXPECT_FALSE(catalog_.AcquireLease(before).has_value());
  EXPECT_TRUE(catalog_.AcquireLease(Of({scratch})).has_value());
}

TEST_F(CatalogTest, DomainsAreSeparateAndIdentitiesChecked) {
  const DomainId other = catalog_.AddDomain("spark-b");
  const ExtentId here = Weights(0);
  const auto there = catalog_
                         .AddExtent({.domain = other,
                                     .memory_class = MemoryClass::kWeights,
                                     .recovery = Recovery::kFromArtifact,
                                     .size = 2_MiB,
                                     .content = {}})
                         .value();
  Load(there);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), Bytes());
  EXPECT_EQ(catalog_.OccupancyOf(other).Total(), 2_MiB);
  // A resource cannot span domains.
  const std::vector<Range> spanning = {{.extent = here, .offset = Bytes(0), .length = 1_MiB},
                                       {.extent = there, .offset = Bytes(0), .length = 1_MiB}};
  EXPECT_EQ(Failed(catalog_.AddResource(spanning)), CatalogError::kBadRange);
  EXPECT_EQ(Failed(catalog_.AddExtent({.domain = DomainId{},
                                       .memory_class = MemoryClass::kWeights,
                                       .recovery = Recovery::kFromArtifact,
                                       .size = 2_MiB,
                                       .content = {}})),
            CatalogError::kUnknownDomain);
  EXPECT_EQ(Failed(catalog_.Describe(ExtentId{})), CatalogError::kUnknownId);
}

TEST_F(CatalogTest, UseIsRecordedThroughLeases) {
  const ExtentId extent = Weights(0);
  Load(extent);
  const auto lease = catalog_.AcquireLease(Of({extent})).value();
  ASSERT_TRUE(catalog_.RecordUse(lease, 7).has_value());
  ASSERT_TRUE(catalog_.RecordUse(lease, 5).has_value());  // never backwards
  EXPECT_EQ(catalog_.Describe(extent).value().last_use, 7U);
}

TEST_F(CatalogTest, OwnedPinnedRetirementExcludesNewLeasesWithoutBecomingEvictable) {
  auto extent = catalog_
                    .AddExtent({.domain = domain_,
                                .memory_class = MemoryClass::kRuntime,
                                .recovery = Recovery::kPinned,
                                .size = 2_MiB,
                                .content = {}},
                               true)
                    .value();
  const auto closure = Of({extent});
  const auto lease = catalog_.AcquireLease(closure).value();
  EXPECT_FALSE(catalog_.BeginRetirePinned(extent));
  ASSERT_TRUE(catalog_.ReleaseLease(lease));
  EXPECT_FALSE(catalog_.BeginEvict(extent));
  const auto ticket = catalog_.BeginRetirePinned(extent).value();
  EXPECT_FALSE(catalog_.AcquireLease(closure));
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), 2_MiB);
  ASSERT_TRUE(catalog_.CancelEvict(ticket));
  ASSERT_TRUE(catalog_.CanRetirePinned(extent));
  const auto next = catalog_.BeginRetirePinned(extent).value();
  ASSERT_TRUE(catalog_.CompleteEvict(next));
  ASSERT_TRUE(catalog_.RemoveExtent(extent));
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), Bytes());
}

// Retention claims (D-055; docs/retention-policy.md "Branches and
// sharing", docs/state-block-sharing.md "Catalog accounting and recovery"):
// a retained entry's hold on the state blocks it covers.
class ClaimTest : public CatalogTest {
 protected:
  // A resident live-state block, as LiveState allocates them.
  ExtentId Block(Bytes size = 2_MiB) {
    const auto extent = catalog_.AddExtent({.domain = domain_,
                                            .memory_class = MemoryClass::kLiveState,
                                            .recovery = Recovery::kPreserve,
                                            .size = size,
                                            .content = {}});
    EXPECT_TRUE(extent.has_value());
    Load(extent.value_or(ExtentId{}));
    return extent.value_or(ExtentId{});
  }
  ClaimId Claim(std::initializer_list<ExtentId> extents) {
    auto claim = catalog_.AddClaim(Of(extents));
    EXPECT_TRUE(claim.has_value());
    return claim.value_or(ClaimId{});
  }
  LeaseId Lease(std::initializer_list<ExtentId> extents) {
    auto lease = catalog_.AcquireLease(Of(extents));
    EXPECT_TRUE(lease.has_value());
    return lease.value_or(LeaseId{});
  }
  Bytes Freed(ClaimId claim) { return catalog_.BytesFreedByDropping(claim).value(); }
  Bytes Class(MemoryClass memory_class) {
    return catalog_.OccupancyOf(domain_).by_class.at(static_cast<std::size_t>(memory_class));
  }
  bool Evictable(ExtentId extent) { return Catalog::Evictable(catalog_.Describe(extent).value()); }
  void Audit() {
    const auto audit = catalog_.CheckInvariants();
    EXPECT_TRUE(audit.has_value()) << (audit ? std::string() : audit.error());
  }
};

// A claim keeps the backing and contents; dropping it changes eligibility,
// never residency (D-007). The handle round-trips through the retention
// index's opaque StateHandle, and a dropped claim cannot be dropped again.
TEST_F(ClaimTest, AClaimHoldsStateUntilDroppedAndDroppingIsNotEviction) {
  const ExtentId block = Block();
  const auto generation = catalog_.Describe(block).value().content_generation;
  const ClaimId claim = Claim({block});
  EXPECT_EQ(llmp::catalog::ClaimFromHandle(llmp::catalog::ClaimHandle(claim)), claim);
  EXPECT_FALSE(llmp::catalog::ClaimFromHandle(0).valid());
  EXPECT_EQ(catalog_.Describe(block).value().claims, 1U);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).retained, 2_MiB);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, Bytes());
  EXPECT_FALSE(Evictable(block));
  EXPECT_EQ(Failed(catalog_.BeginEvict(block)), CatalogError::kHeld);
  EXPECT_EQ(Failed(catalog_.BeginEvict(block, /*write_back=*/true)), CatalogError::kHeld);
  EXPECT_EQ(Failed(catalog_.InvalidateContents(block)), CatalogError::kHeld);
  Audit();

  ASSERT_TRUE(catalog_.DropClaim(claim).has_value());
  EXPECT_FALSE(catalog_.HasClaim(claim));
  EXPECT_EQ(Failed(catalog_.DropClaim(claim)), CatalogError::kUnknownId);
  EXPECT_EQ(Failed(catalog_.ClaimClosure(claim)), CatalogError::kUnknownId);
  EXPECT_EQ(Failed(catalog_.BytesFreedByDropping(claim)), CatalogError::kUnknownId);
  const auto view = catalog_.Describe(block).value();
  EXPECT_EQ(view.state, ExtentState::kResident);
  EXPECT_EQ(view.content_generation, generation);
  EXPECT_EQ(view.claims, 0U);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, 2_MiB);
  EXPECT_EQ(Class(MemoryClass::kLiveState), 2_MiB);
  EXPECT_EQ(Class(MemoryClass::kRetainedState), Bytes());
  // Eligible now: its owner may invalidate and evict it.
  ASSERT_TRUE(catalog_.InvalidateContents(block).has_value());
  EXPECT_TRUE(catalog_.BeginEvict(block).has_value());
  Audit();
}

// A claim is all or none, over resident live state of one domain at the
// contents it recorded; a refused claim changes nothing.
TEST_F(ClaimTest, ClaimsAreAllOrNoneOverResidentStateAtRecordedContents) {
  const ExtentId block = Block();
  const ExtentId weights = Weights(0);
  Load(weights);
  EXPECT_EQ(Failed(catalog_.AddClaim(Of({block, weights}))), CatalogError::kWrongState);
  const ExtentId absent = catalog_
                              .AddExtent({.domain = domain_,
                                          .memory_class = MemoryClass::kLiveState,
                                          .recovery = Recovery::kPreserve,
                                          .size = 2_MiB,
                                          .content = {}})
                              .value();
  EXPECT_EQ(Failed(catalog_.AddClaim(Of({block, absent}))), CatalogError::kNotResident);
  const Closure stale = Of({block});
  const auto lease = Lease({block});
  ASSERT_TRUE(catalog_.ReplaceContents(block).has_value());
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
  EXPECT_EQ(Failed(catalog_.AddClaim(stale)), CatalogError::kStaleContent);
  const ExtentId discarded = Block();
  ASSERT_TRUE(catalog_.InvalidateContents(discarded).has_value());
  EXPECT_EQ(Failed(catalog_.AddClaim(Of({block, discarded}))), CatalogError::kStaleContent);
  Closure twice = Of({block});
  twice.extents.emplace_back(block, twice.extents.front().second + 1);
  EXPECT_EQ(Failed(catalog_.AddClaim(twice)), CatalogError::kStaleContent);
  EXPECT_EQ(Failed(catalog_.AddClaim(Closure{})), CatalogError::kBadRange);
  Closure invalid;
  invalid.extents.emplace_back(ExtentId{}, 1);
  EXPECT_EQ(Failed(catalog_.AddClaim(invalid)), CatalogError::kUnknownId);
  const DomainId other = catalog_.AddDomain("spark-b");
  const ExtentId remote = catalog_
                              .AddExtent({.domain = other,
                                          .memory_class = MemoryClass::kLiveState,
                                          .recovery = Recovery::kPreserve,
                                          .size = 2_MiB,
                                          .content = {}},
                                         /*resident=*/true)
                              .value();
  EXPECT_EQ(Failed(catalog_.AddClaim(Of({block, remote}))), CatalogError::kBadRange);
  EXPECT_EQ(catalog_.Describe(block).value().claims, 0U);  // nothing half-claimed
  EXPECT_EQ(catalog_.OccupancyOf(domain_).retained, Bytes());
  // Repeats in a closure count once.
  Closure repeated = Of({block});
  repeated.extents.push_back(repeated.extents.front());
  const ClaimId claim = catalog_.AddClaim(repeated).value();
  EXPECT_EQ(catalog_.Describe(block).value().claims, 1U);
  const Closure resolved = catalog_.ClaimClosure(claim).value();
  EXPECT_EQ(resolved.extents, Of({block}).extents);
  EXPECT_EQ(resolved.bytes_by_domain.at(domain_), 2_MiB);
  Audit();
}

// Claims, leases and registrations combine: an extent becomes eligible only
// once the last of them ends, in any order, and it never leaves residency
// or changes its charge on the way (invariants 2 and 5).
TEST_F(ClaimTest, AnExtentIsEligibleOnlyOnceItsLastHolderEnds) {
  enum Holder : std::uint8_t { kClaimA, kClaimB, kLease, kRegistration };
  std::array<Holder, 4> order = {kClaimA, kClaimB, kLease, kRegistration};
  do {
    const ExtentId block = Block();
    const ClaimId a = Claim({block});
    const ClaimId b = Claim({block});
    const LeaseId lease = Lease({block});
    const auto registration = catalog_.AddRegistration(block).value();
    const Bytes total = catalog_.OccupancyOf(domain_).Total();
    for (const Holder holder : order) {
      EXPECT_FALSE(Evictable(block));
      switch (holder) {
        case kClaimA:
          ASSERT_TRUE(catalog_.DropClaim(a).has_value());
          break;
        case kClaimB:
          ASSERT_TRUE(catalog_.DropClaim(b).has_value());
          break;
        case kLease:
          ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
          break;
        case kRegistration:
          ASSERT_TRUE(catalog_.RetireRegistration(registration).has_value());
          break;
      }
      EXPECT_EQ(catalog_.Describe(block).value().state, ExtentState::kResident);
      EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), total);
      Audit();
    }
    EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, total);
    ASSERT_TRUE(catalog_.InvalidateContents(block).has_value());
    EXPECT_TRUE(Evictable(block));
    auto evict = catalog_.BeginEvict(block).value();
    ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
    ASSERT_TRUE(catalog_.RemoveExtent(block).has_value());
  } while (std::ranges::next_permutation(order).found);
}

// A claimed block no lease holds is retained state (against M_state); any
// lease makes it live state (R(G)), and the last lease ending returns it.
// The bytes move between classes and buckets, never counted twice.
TEST_F(ClaimTest, AccountingMovesBetweenLiveAndRetainedState) {
  const ExtentId a = Block();
  const ExtentId b = Block(4_MiB);
  const Bytes total = catalog_.OccupancyOf(domain_).Total();
  const auto expect = [&](Bytes live, Bytes retained, Bytes held, Bytes retained_bucket) {
    EXPECT_EQ(Class(MemoryClass::kLiveState), live);
    EXPECT_EQ(Class(MemoryClass::kRetainedState), retained);
    EXPECT_EQ(catalog_.OccupancyOf(domain_).held, held);
    EXPECT_EQ(catalog_.OccupancyOf(domain_).retained, retained_bucket);
    EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), total);
    Audit();
  };
  // A running request's state, then its entry claims it at retirement.
  const LeaseId running = Lease({a, b});
  expect(6_MiB, Bytes(), 6_MiB, Bytes());
  const ClaimId entry = Claim({a, b});
  expect(6_MiB, Bytes(), 6_MiB, Bytes());
  ASSERT_TRUE(catalog_.ReleaseLease(running).has_value());
  expect(Bytes(), 6_MiB, Bytes(), 6_MiB);
  // The next turn adopts the entry: its blocks are leased again.
  const LeaseId next = catalog_.AcquireLease(catalog_.ClaimClosure(entry).value()).value();
  expect(6_MiB, Bytes(), 6_MiB, Bytes());
  ASSERT_TRUE(catalog_.RemoveLeaseExtents(next, Of({a}).extents).has_value());
  expect(4_MiB, 2_MiB, 4_MiB, 2_MiB);
  // A registration holds without making retained state live.
  const auto registration = catalog_.AddRegistration(a).value();
  expect(4_MiB, 2_MiB, 6_MiB, Bytes());
  ASSERT_TRUE(catalog_.RetireRegistration(registration).has_value());
  ASSERT_TRUE(catalog_.ReleaseLease(next).has_value());
  expect(Bytes(), 6_MiB, Bytes(), 6_MiB);
  ASSERT_TRUE(catalog_.DropClaim(entry).has_value());
  expect(6_MiB, Bytes(), Bytes(), Bytes());
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, 6_MiB);
}

// Victim credit (D-055): dropping a claim frees only its extents that no
// other claim, lease or registration holds, exactly, with overlapping
// claims, never the claim's whole size.
TEST_F(ClaimTest, DroppingAClaimIsCreditedOnlyWithWhatNoOtherHolderKeeps) {
  const ExtentId s1 = Block(2_MiB);
  const ExtentId s2 = Block(4_MiB);
  const ExtentId c = Block(8_MiB);
  const ExtentId d = Block(16_MiB);
  const ExtentId e = Block(32_MiB);
  const ClaimId prefix = Claim({s1, s2});
  const ClaimId first = Claim({s1, s2, c});
  const ClaimId second = Claim({s1, s2, d, e});
  const LeaseId lease = Lease({d});
  const auto registration = catalog_.AddRegistration(e).value();
  EXPECT_EQ(catalog_.ClaimClosure(second).value().bytes_by_domain.at(domain_), 54_MiB);
  EXPECT_EQ(Freed(prefix), Bytes());
  EXPECT_EQ(Freed(first), 8_MiB);
  EXPECT_EQ(Freed(second), Bytes());
  ASSERT_TRUE(catalog_.DropClaim(first).has_value());
  EXPECT_EQ(Freed(prefix), Bytes());
  EXPECT_EQ(Freed(second), Bytes());
  ASSERT_TRUE(catalog_.DropClaim(prefix).has_value());
  EXPECT_EQ(Freed(second), 6_MiB);
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
  EXPECT_EQ(Freed(second), 22_MiB);
  ASSERT_TRUE(catalog_.RetireRegistration(registration).has_value());
  EXPECT_EQ(Freed(second), 54_MiB);
  // The credit is what eligibility actually becomes.
  const Bytes idle = catalog_.OccupancyOf(domain_).idle;
  ASSERT_TRUE(catalog_.DropClaim(second).has_value());
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, idle.Plus(54_MiB));
  Audit();
}

// D-050's matrix, M6 row "Continuation/prefix expires while an admitted
// request is suspended": the request's leased state and an independent
// shared-prefix claim survive the expiry; expiry releases no allowance and
// no backing.
TEST_F(ClaimTest, ExpiryWhileAnAdmittedRequestIsSuspendedKeepsItsStateAndOtherClaims) {
  const ExtentId s1 = Block();
  const ExtentId s2 = Block();
  const ExtentId tail = Block();
  const ExtentId own = Block();  // the request's private growth
  const ClaimId prefix = Claim({s1, s2});
  const ClaimId continuation = Claim({s1, s2, tail});
  const LeaseId suspended = Lease({s1, s2, tail, own});
  const Bytes total = catalog_.OccupancyOf(domain_).Total();
  ASSERT_TRUE(catalog_.DropClaim(continuation).has_value());  // idle expiry
  for (const ExtentId extent : {s1, s2, tail, own}) {
    EXPECT_EQ(catalog_.Describe(extent).value().state, ExtentState::kResident);
    EXPECT_FALSE(Evictable(extent));
  }
  EXPECT_TRUE(catalog_.HasLease(suspended));
  EXPECT_EQ(Class(MemoryClass::kLiveState), total);  // all still the request's
  // The shared prefix stays reusable by a new conversation meanwhile.
  const LeaseId other = catalog_.AcquireLease(catalog_.ClaimClosure(prefix).value()).value();
  ASSERT_TRUE(catalog_.ReleaseLease(other).has_value());
  ASSERT_TRUE(catalog_.DropClaim(prefix).has_value());  // the prefix expires too
  EXPECT_FALSE(Evictable(s1));
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), total);
  ASSERT_TRUE(catalog_.ReleaseLease(suspended).has_value());
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, total);  // eligible, not evicted
  Audit();
}

// D-050's matrix, M6 part of "Shared/tied extents, a fork, ...": forks of one
// entry lease its blocks, which are charged once, and grow divergently into
// private extents; the entry is credited only with blocks no fork leases.
// (Mapping the shared blocks into each fork's region is R3c-e's.)
TEST_F(ClaimTest, ForksShareAnEntrysBlocksChargedOnceAndGrowPrivately) {
  const ExtentId s1 = Block();
  const ExtentId s2 = Block();
  const ExtentId tail = Block();
  const ClaimId entry = Claim({s1, s2, tail});
  // Each fork leases the whole blocks and copies the tail into its own.
  const ExtentId copy1 = Block();
  const ExtentId copy2 = Block();
  const LeaseId fork1 = Lease({s1, s2, copy1});
  const LeaseId fork2 = Lease({s1, s2, copy2});
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), 10_MiB);
  EXPECT_EQ(Class(MemoryClass::kLiveState), 8_MiB);
  EXPECT_EQ(Class(MemoryClass::kRetainedState), 2_MiB);  // the entry's tail
  EXPECT_EQ(Freed(entry), 2_MiB);
  // Divergent growth: each fork's new state is its own.
  const ExtentId grow1 = Block(4_MiB);
  ASSERT_TRUE(catalog_.ReplaceLease(fork1, Of({s1, s2, copy1, grow1})).has_value());
  EXPECT_EQ(catalog_.Describe(grow1).value().claims, 0U);
  EXPECT_EQ(Freed(entry), 2_MiB);
  ASSERT_TRUE(catalog_.ReleaseLease(fork1).has_value());
  EXPECT_EQ(Class(MemoryClass::kLiveState), 12_MiB);  // fork2 still leases s1, s2
  EXPECT_EQ(Freed(entry), 2_MiB);
  ASSERT_TRUE(catalog_.ReleaseLease(fork2).has_value());
  EXPECT_EQ(Class(MemoryClass::kRetainedState), 6_MiB);
  EXPECT_EQ(Freed(entry), 6_MiB);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), 14_MiB);
  Audit();
}

// D-050's matrix, M6 part of "State grows ... to the admitted limit": the
// catalog refuses to replace a claimed block's contents, even under its
// writer's sole lease (copy on write); growth goes to private extents, and
// once the entry is gone the contents may be replaced again. (Appends that
// bypass the catalog are LiveState's copy-on-write guard, R3d.)
TEST_F(ClaimTest, ClaimedContentsAreCopiedOnWriteNeverReplaced) {
  const ExtentId tail = Block();
  const ClaimId entry = Claim({tail});
  const LeaseId writer = Lease({tail});
  EXPECT_EQ(Failed(catalog_.ReplaceContents(tail)), CatalogError::kHeld);
  const ExtentId copy = Block();
  ASSERT_TRUE(catalog_.ReplaceLease(writer, Of({copy})).has_value());
  EXPECT_TRUE(catalog_.ReplaceContents(copy).has_value());
  EXPECT_TRUE(catalog_.ClaimClosure(entry).has_value());  // the entry still holds its contents
  ASSERT_TRUE(catalog_.ReplaceLease(writer, Of({tail})).has_value());
  ASSERT_TRUE(catalog_.DropClaim(entry).has_value());
  EXPECT_TRUE(catalog_.ReplaceContents(tail).has_value());
  Audit();
}

// D-050's matrix, M6 part of "Envelope upgrade, grant retirement and
// cached-state promotion race": promotion (a request leasing an entry's
// claimed blocks), the entry's expiry, the request's retirement and its
// publication of a new entry, in every order. The blocks stay protected
// while anything holds them, the charge never changes, and a promotion
// after expiry is a miss that leases nothing.
TEST_F(ClaimTest, PromotionRacesExpiryRetirementAndPublicationWithoutAGap) {
  enum Event : std::uint8_t { kPromote, kExpire, kRetire, kPublish };
  std::array<Event, 4> order = {kPromote, kExpire, kRetire, kPublish};
  do {
    if (std::ranges::find(order, kRetire) < std::ranges::find(order, kPromote)) {
      continue;  // a request retires only after its admission
    }
    const ExtentId a = Block();
    const ExtentId b = Block();
    const ClaimId entry = Claim({a, b});
    const Bytes total = catalog_.OccupancyOf(domain_).Total();
    LeaseId lease;
    ClaimId published;
    bool expired = false;
    bool retired = false;
    for (const Event event : order) {
      switch (event) {
        case kPromote: {
          auto closure = catalog_.ClaimClosure(entry);
          if (expired) {
            EXPECT_EQ(Failed(closure), CatalogError::kUnknownId);  // a miss
          } else {
            lease = catalog_.AcquireLease(closure.value()).value();
          }
          break;
        }
        case kExpire:
          ASSERT_TRUE(catalog_.DropClaim(entry).has_value());
          expired = true;
          break;
        case kRetire:
          if (lease.valid()) ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
          retired = true;
          break;
        case kPublish:
          published = Claim({a, b});
          break;
      }
      const bool leased = lease.valid() && !retired;
      const bool claimed = !expired || published.valid();
      for (const ExtentId extent : {a, b}) {
        EXPECT_EQ(catalog_.Describe(extent).value().state, ExtentState::kResident);
        EXPECT_EQ(catalog_.Describe(extent).value().leases > 0, leased);
        EXPECT_EQ(catalog_.Describe(extent).value().claims > 0, claimed);
      }
      EXPECT_EQ(Class(MemoryClass::kLiveState), leased || !claimed ? total : Bytes());
      EXPECT_EQ(Class(MemoryClass::kRetainedState), !leased && claimed ? total : Bytes());
      EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), total);
      Audit();
    }
    ASSERT_TRUE(catalog_.DropClaim(published).has_value());
    for (const ExtentId extent : {a, b}) {
      ASSERT_TRUE(catalog_.InvalidateContents(extent).has_value());
      auto evict = catalog_.BeginEvict(extent).value();
      ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
      ASSERT_TRUE(catalog_.RemoveExtent(extent).has_value());
    }
  } while (std::ranges::next_permutation(order).found);
}

// The debug-build invariant pass (docs/architecture.md "Step-boundary
// invariant pass"): a consistent catalog passes, and each book corrupted in
// turn is named with its values.
class CatalogInvariantTest : public CatalogTest {
 protected:
  void SetUp() override {
    CatalogTest::SetUp();
    a_ = Weights(0);
    b_ = Weights(1);
    c_ = Weights(2);
    Load(a_);
    Load(b_);  // c_ stays nonresident
    lease_ = catalog_.AcquireLease(Of({a_})).value();
    registration_ = catalog_.AddRegistration(b_).value();
    const llmp::catalog::Range range{.extent = a_, .offset = Bytes(), .length = 1_MiB};
    resource_ = catalog_.AddResource(std::span(&range, 1)).value();
    ASSERT_TRUE(catalog_.CheckInvariants().has_value());
  }
  std::string Violation() {
    const auto audit = catalog_.CheckInvariants();
    return audit ? std::string() : audit.error();
  }
  ExtentId a_, b_, c_;
  LeaseId lease_;
  llmp::catalog::RegistrationId registration_;
  llmp::catalog::ResourceId resource_;
};

TEST_F(CatalogInvariantTest, AConsistentCatalogPassesThroughTheWholeLifecycle) {
  ASSERT_TRUE(catalog_.ReleaseLease(lease_));
  ASSERT_TRUE(catalog_.RetireRegistration(registration_));
  ASSERT_TRUE(catalog_.CheckInvariants());
  auto evict = catalog_.BeginEvict(a_).value();
  EXPECT_TRUE(catalog_.CheckInvariants());  // evicting
  ASSERT_TRUE(catalog_.CompleteEvict(evict));
  auto loading = catalog_.BeginLoad(c_, kBudget).value();
  EXPECT_TRUE(catalog_.CheckInvariants());  // loading
  ASSERT_TRUE(catalog_.CompleteLoad(loading));
  EXPECT_TRUE(catalog_.CheckInvariants());
}

TEST_F(CatalogInvariantTest, ALeaseCountThatNoLiveLeaseBacksIsNamed) {
  CatalogTestAccess::SetLeases(catalog_, b_, 1);
  EXPECT_THAT(Violation(),
              ::testing::AllOf(::testing::HasSubstr("catalog invariant"),
                               ::testing::HasSubstr("counts 1 leases, 0 live leases")));
}

TEST_F(CatalogInvariantTest, ALiveLeaseTheCountsMissIsNamed) {
  CatalogTestAccess::SetLeases(catalog_, a_, 0);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("counts 0 leases, 1 live leases name it"));
}

TEST_F(CatalogInvariantTest, ALeaseOverAnExtentThatIsNotResidentIsNamed) {
  CatalogTestAccess::SetState(catalog_, a_, ExtentState::kNonresident);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("is held (1 leases, 0 registrations)"));
}

TEST_F(CatalogInvariantTest, ARegistrationCountThatNoRegistrationBacksIsNamed) {
  CatalogTestAccess::SetRegistrations(catalog_, a_, 2);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("counts 2 registrations, 0 live registrations"));
}

TEST_F(CatalogInvariantTest, AResourceCountThatNoRangeBacksIsNamed) {
  CatalogTestAccess::SetResources(catalog_, a_, 3);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("counts 3 resource ranges, 1 live ranges"));
}

TEST_F(CatalogInvariantTest, ALeaseErasedWhileItsExtentsStillCountItIsNamed) {
  CatalogTestAccess::EraseLease(catalog_, lease_);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("counts 1 leases, 0 live leases"));
}

TEST_F(CatalogInvariantTest, OccupancyThatDriftsFromItsExtentsIsNamedPerBucket) {
  CatalogTestAccess::SetIdle(catalog_, domain_, 6_MiB);
  EXPECT_THAT(Violation(),
              ::testing::HasSubstr("idle is 6291456 bytes but its extents add up to 0"));
}

TEST_F(CatalogInvariantTest, ABucketTheClassSumsDisagreeWithIsNamedPerClass) {
  CatalogTestAccess::SetHeldClass(catalog_, domain_, MemoryClass::kWeights, 2_MiB);
  EXPECT_THAT(Violation(),
              ::testing::HasSubstr("class 0 is 2097152 bytes but its extents add up to 4194304"));
}

TEST_F(CatalogInvariantTest, ALeaseOverAnExtentNoLongerCatalogedIsNamed) {
  const ExtentId gone = Weights(3);
  ASSERT_TRUE(catalog_.RemoveExtent(gone));
  CatalogTestAccess::LeaseExtents(catalog_, lease_).push_back(gone);
  EXPECT_THAT(Violation(), ::testing::AllOf(::testing::HasSubstr(lease_.ToString()),
                                            ::testing::HasSubstr("which is not in the catalog")));
}

TEST_F(CatalogInvariantTest, ALeaseListingAnExtentTwiceIsNamed) {
  CatalogTestAccess::LeaseExtents(catalog_, lease_).push_back(a_);
  EXPECT_THAT(Violation(),
              ::testing::HasSubstr("lists " + a_.ToString() + " twice or out of order"));
}

TEST_F(CatalogInvariantTest, AResourceRangePastItsExtentIsNamed) {
  CatalogTestAccess::Ranges(catalog_, resource_).at(0).offset = 2_MiB;
  EXPECT_THAT(Violation(), ::testing::HasSubstr("range [2097152, +1048576) leaves"));
}

// The pinned and quarantined buckets hold real extents here: a pinned
// runtime object, and an eviction whose release did not complete knowably.
TEST_F(CatalogInvariantTest, PinnedAndQuarantinedExtentsAgreeAndTheirBucketsAreNamed) {
  const ExtentId pinned = catalog_
                              .AddExtent({.domain = domain_,
                                          .memory_class = MemoryClass::kRuntime,
                                          .recovery = Recovery::kPinned,
                                          .size = 2_MiB,
                                          .content = {}},
                                         /*resident=*/true)
                              .value();
  ASSERT_TRUE(catalog_.ReleaseLease(lease_));
  auto evict = catalog_.BeginEvict(a_).value();
  ASSERT_TRUE(catalog_.QuarantineEviction(evict));
  ASSERT_EQ(catalog_.OccupancyOf(domain_).pinned, 2_MiB);
  ASSERT_EQ(catalog_.OccupancyOf(domain_).quarantined, 2_MiB);
  EXPECT_EQ(Violation(), "");
  CatalogTestAccess::SetPinned(catalog_, domain_, 4_MiB);
  EXPECT_THAT(Violation(),
              ::testing::HasSubstr("pinned is 4194304 bytes but its extents add up to 2097152"));
  CatalogTestAccess::SetPinned(catalog_, domain_, 2_MiB);
  CatalogTestAccess::SetQuarantined(catalog_, domain_, Bytes());
  EXPECT_THAT(Violation(),
              ::testing::HasSubstr("quarantined is 0 bytes but its extents add up to 2097152"));
  (void)pinned;
}

TEST_F(CatalogInvariantTest, RegisteredBytesThatDriftAreNamed) {
  CatalogTestAccess::SetRegistered(catalog_, domain_, 2_MiB);
  EXPECT_THAT(Violation(), ::testing::HasSubstr(
                               "registered is 2097152 bytes but its extents add up to 6291456"));
}

TEST_F(CatalogInvariantTest, ClaimBooksThatDriftAreNamed) {
  const ExtentId block = catalog_
                             .AddExtent({.domain = domain_,
                                         .memory_class = MemoryClass::kLiveState,
                                         .recovery = Recovery::kPreserve,
                                         .size = 2_MiB,
                                         .content = {}},
                                        /*resident=*/true)
                             .value();
  const ClaimId claim = catalog_.AddClaim(Of({block})).value();
  ASSERT_EQ(catalog_.OccupancyOf(domain_).retained, 2_MiB);
  EXPECT_EQ(Violation(), "");
  CatalogTestAccess::SetRetained(catalog_, domain_, Bytes());
  EXPECT_THAT(Violation(),
              ::testing::HasSubstr("retained is 0 bytes but its extents add up to 2097152"));
  CatalogTestAccess::SetRetained(catalog_, domain_, 2_MiB);
  CatalogTestAccess::SetClaims(catalog_, block, 2);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("counts 2 claims, 1 live claims name it"));
  CatalogTestAccess::SetClaims(catalog_, block, 1);
  CatalogTestAccess::SetContentGeneration(catalog_, block, 7);
  EXPECT_THAT(Violation(), ::testing::AllOf(::testing::HasSubstr(claim.ToString()),
                                            ::testing::HasSubstr("which is now 7")));
  CatalogTestAccess::SetContentGeneration(catalog_, block, 1);
  CatalogTestAccess::SetState(catalog_, block, ExtentState::kNonresident);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("is claimed 1 times but its state is"));
}

// --------------------------------------------------- shared state blocks (R3c)

using llmp::catalog::PlaceId;

class SharedBlockTest : public ClaimTest {
 protected:
  PlaceId Place(LeaseId lease, ExtentId extent) {
    auto place = catalog_.AddPlace(lease, extent, View(extent).content_generation);
    EXPECT_TRUE(place.has_value());
    return place.value_or(PlaceId{});
  }
  ExtentView View(ExtentId extent) { return catalog_.Describe(extent).value(); }
  std::uint64_t Generation(ExtentId extent) { return View(extent).content_generation; }
};

// One block, an entry's claim and two forks mapping it (D-146): its bytes
// count once whatever holds or maps it, it is retained state while only
// claims hold it, and its backing is not released, nor its contents
// invalidated or replaced, while any alias place maps it, though its
// leases and claims are gone (the place's unmap is still pending).
TEST_F(SharedBlockTest, ABlockMappedAtSeveralPlacesIsChargedOnceAndKeptUntilEveryPlaceIsGone) {
  const ExtentId block = Block();
  const ClaimId entry = Claim({block});
  const LeaseId first = Lease({block});
  const LeaseId second = Lease({block});
  const PlaceId one = Place(first, block);
  const PlaceId two = Place(second, block);
  EXPECT_EQ(View(block).places, 2U);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).Total(), 2_MiB);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).held, 2_MiB);
  EXPECT_EQ(Class(MemoryClass::kLiveState), 2_MiB);  // leased: live state
  Audit();

  ASSERT_TRUE(catalog_.ReleaseLease(first).has_value());
  ASSERT_TRUE(catalog_.ReleaseLease(second).has_value());
  EXPECT_EQ(catalog_.OccupancyOf(domain_).retained, 2_MiB);  // only the claim holds it
  EXPECT_EQ(Class(MemoryClass::kRetainedState), 2_MiB);
  EXPECT_EQ(Freed(entry), Bytes());  // still mapped elsewhere: dropping frees nothing yet
  ASSERT_TRUE(catalog_.DropClaim(entry).has_value());
  // No holder, two places: held, not reclaimable, live state.
  EXPECT_EQ(catalog_.OccupancyOf(domain_).held, 2_MiB);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, Bytes());
  EXPECT_EQ(Class(MemoryClass::kLiveState), 2_MiB);
  EXPECT_FALSE(Evictable(block));
  EXPECT_EQ(Failed(catalog_.BeginEvict(block)), CatalogError::kHeld);
  EXPECT_EQ(Failed(catalog_.BeginEvict(block, /*write_back=*/true)), CatalogError::kHeld);
  EXPECT_EQ(Failed(catalog_.InvalidateContents(block)), CatalogError::kHeld);
  const LeaseId writer = Lease({block});
  EXPECT_EQ(Failed(catalog_.ReplaceContents(block)), CatalogError::kHeld);  // others see it
  ASSERT_TRUE(catalog_.ReleaseLease(writer).has_value());
  Audit();

  ASSERT_TRUE(catalog_.RemovePlace(one).has_value());
  EXPECT_FALSE(catalog_.HasPlace(one));
  EXPECT_EQ(Failed(catalog_.RemovePlace(one)), CatalogError::kUnknownId);
  EXPECT_EQ(Failed(catalog_.BeginEvict(block, /*write_back=*/true)), CatalogError::kHeld);
  ASSERT_TRUE(catalog_.RemovePlace(two).has_value());
  EXPECT_EQ(View(block).places, 0U);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).idle, 2_MiB);
  EXPECT_TRUE(catalog_.BeginEvict(block, /*write_back=*/true).has_value());
  Audit();
}

// A place is recorded only under a live lease that names a state block:
// the lease is what keeps eviction, invalidation and replacement out
// between the lookup and the mapping. A refusal records nothing.
TEST_F(SharedBlockTest, APlaceNeedsALiveLeaseOnAStateBlock) {
  const ExtentId block = Block();
  const ExtentId other = Block();
  const ExtentId weights = Weights(0);
  Load(weights);
  const LeaseId lease = Lease({other, weights});
  EXPECT_EQ(Failed(catalog_.AddPlace(lease, block, Generation(block))),
            CatalogError::kUnknownId);  // not its block
  EXPECT_EQ(Failed(catalog_.AddPlace(lease, weights, Generation(weights))),
            CatalogError::kWrongState);
  EXPECT_EQ(Failed(catalog_.AddPlace(LeaseId{}, other, Generation(other))),
            CatalogError::kUnknownId);
  // Contents replaced in place since the lookup: not what the fork looked up.
  const auto looked_up = Generation(other);
  const LeaseId writer = Lease({other});
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
  ASSERT_TRUE(catalog_.ReplaceContents(other).has_value());
  EXPECT_EQ(Failed(catalog_.AddPlace(writer, other, looked_up)), CatalogError::kStaleContent);
  ASSERT_TRUE(catalog_.ReleaseLease(writer).has_value());
  EXPECT_EQ(Failed(catalog_.AddPlace(lease, ExtentId{}, 1)), CatalogError::kUnknownId);
  EXPECT_EQ(Failed(catalog_.AddPlace(lease, other, Generation(other))),
            CatalogError::kUnknownId);  // stale lease
  EXPECT_EQ(Failed(catalog_.RemovePlace(PlaceId{})), CatalogError::kUnknownId);
  EXPECT_EQ(View(block).places, 0U);
  EXPECT_EQ(View(other).places, 0U);
  EXPECT_EQ(catalog_.OccupancyOf(domain_).held, Bytes());
  Audit();
}

// A block is sealed by its first claim: a lineage, kept by later claims,
// and gone once its last claim ends (its owner may then append in place,
// unseen by the catalog) or its contents change; a new seal is a new
// lineage, so a lineage never names two contents.
TEST_F(SharedBlockTest, LineageIsAssignedAtSealAndEndsWithTheContents) {
  const ExtentId block = Block();
  const ExtentId other = Block();
  EXPECT_EQ(View(block).lineage, 0U);
  const ClaimId first = Claim({block});
  const std::uint64_t lineage = View(block).lineage;
  EXPECT_NE(lineage, 0U);
  const ClaimId second = Claim({block, other});
  EXPECT_EQ(View(block).lineage, lineage);
  EXPECT_NE(View(other).lineage, 0U);
  EXPECT_NE(View(other).lineage, lineage);
  Audit();

  ASSERT_TRUE(catalog_.DropClaim(first).has_value());
  EXPECT_EQ(View(block).lineage, lineage);  // still claimed: no in-place write
  ASSERT_TRUE(catalog_.DropClaim(second).has_value());
  // Unclaimed: its lease-holding writer may now append in place, which the
  // catalog cannot see (same generation), so the lineage ends here.
  EXPECT_EQ(View(block).lineage, 0U);
  EXPECT_EQ(View(other).lineage, 0U);
  const ClaimId resealed = Claim({block});
  EXPECT_NE(View(block).lineage, 0U);
  EXPECT_NE(View(block).lineage, lineage);
  ASSERT_TRUE(catalog_.DropClaim(resealed).has_value());
  auto evict = catalog_.BeginEvict(block, /*write_back=*/true).value();
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  Load(block);
  EXPECT_EQ(View(block).lineage, 0U);  // restored private (pre-R5): sharing lost
  Audit();

  const ClaimId again = Claim({block});
  const std::uint64_t sealed = View(block).lineage;
  EXPECT_NE(sealed, 0U);
  EXPECT_NE(sealed, lineage);
  ASSERT_TRUE(catalog_.DropClaim(again).has_value());
  const LeaseId writer = Lease({other});
  ASSERT_TRUE(catalog_.ReplaceContents(other).has_value());  // unclaimed: replaced in place
  EXPECT_EQ(View(other).lineage, 0U);
  const ClaimId after = Claim({other});
  EXPECT_GT(View(other).lineage, sealed);  // never reissued
  ASSERT_TRUE(catalog_.DropClaim(after).has_value());
  ASSERT_TRUE(catalog_.ReleaseLease(writer).has_value());
  Audit();
}

// Pre-R5 recovery: a claimed block no lease holds, chosen as a victim, is
// dropped (every claim naming it ends whole, so those entries miss) while
// its contents and residency stay for its owner to write back or
// invalidate; a leased or registered block is preserved, its claims kept.
TEST_F(SharedBlockTest, RecoveryDropsAnUnleasedBlocksClaimsAndPreservesALeasedOne) {
  const ExtentId shared = Block();
  const ExtentId tail = Block();
  const ExtentId alone = Block();
  const ClaimId parent = Claim({shared, tail});
  const ClaimId child = Claim({shared});
  const ClaimId unrelated = Claim({alone});
  const auto generation = View(shared).content_generation;
  const LeaseId fork = Lease({shared});
  EXPECT_EQ(Failed(catalog_.DropClaimsOn(shared)), CatalogError::kHeld);
  EXPECT_TRUE(catalog_.HasClaim(parent));
  EXPECT_TRUE(catalog_.HasClaim(child));
  ASSERT_TRUE(catalog_.ReleaseLease(fork).has_value());
  const auto registration = catalog_.AddRegistration(shared).value();
  EXPECT_EQ(Failed(catalog_.DropClaimsOn(shared)), CatalogError::kHeld);
  ASSERT_TRUE(catalog_.RetireRegistration(registration).has_value());

  const auto dropped = catalog_.DropClaimsOn(shared);
  ASSERT_TRUE(dropped.has_value());
  std::vector<ClaimId> want{parent, child};
  std::ranges::sort(want);
  EXPECT_EQ(*dropped, want);
  EXPECT_FALSE(catalog_.HasClaim(parent));  // whole: the parent's tail is released too
  EXPECT_FALSE(catalog_.HasClaim(child));
  EXPECT_TRUE(catalog_.HasClaim(unrelated));
  EXPECT_EQ(View(tail).claims, 0U);
  const ExtentView view = View(shared);
  EXPECT_EQ(view.state, ExtentState::kResident);
  EXPECT_EQ(view.content_generation, generation);  // contents untouched (D-007)
  EXPECT_EQ(view.claims, 0U);
  EXPECT_EQ(catalog_.DropClaimsOn(shared).value(), std::vector<ClaimId>{});  // nothing left
  EXPECT_EQ(Failed(catalog_.DropClaimsOn(ExtentId{})), CatalogError::kUnknownId);
  // Its owner's state still uses it: preserved by a write-back eviction.
  EXPECT_TRUE(catalog_.BeginEvict(shared, /*write_back=*/true).has_value());

  // An idle entry's block still mapped at a branch's alias place (the lane
  // unmaps lazily): the claims drop, its bytes move from retained to held
  // live state, and the backing stays until the place is removed.
  const ExtentId mapped = Block();
  const ClaimId idle = Claim({mapped});
  const LeaseId adopt = Lease({mapped});
  const PlaceId place = Place(adopt, mapped);
  ASSERT_TRUE(catalog_.ReleaseLease(adopt).has_value());
  const auto before = catalog_.OccupancyOf(domain_);
  EXPECT_EQ(AccountedClass(View(mapped)), MemoryClass::kRetainedState);
  EXPECT_EQ(catalog_.DropClaimsOn(mapped).value(), std::vector<ClaimId>{idle});
  const auto after = catalog_.OccupancyOf(domain_);
  EXPECT_EQ(after.retained.Plus(2_MiB), before.retained);
  EXPECT_EQ(after.held, before.held.Plus(2_MiB));
  EXPECT_EQ(AccountedClass(View(mapped)), MemoryClass::kLiveState);
  EXPECT_EQ(Failed(catalog_.BeginEvict(mapped, /*write_back=*/true)), CatalogError::kHeld);
  ASSERT_TRUE(catalog_.RemovePlace(place).has_value());
  EXPECT_TRUE(catalog_.BeginEvict(mapped, /*write_back=*/true).has_value());
  Audit();
}

// A fork that looks a claim up and leases it later can see the entry
// expire, be dropped as a victim, or its block be evicted or reused in
// between. Every catalog-visible change makes the saved closure miss; an
// in-place append to a block whose claims were dropped is invisible to the
// catalog, so a saved closure alone cannot authorize adoption and a fork
// leases in its lookup's transaction. Once leased, nothing can take the
// block until its places are gone, whatever happens to the claim or the
// lease.
TEST_F(SharedBlockTest, ExpiryEvictionAndDropRacingAForkBetweenLookupAndMapping) {
  // Expiry, then eviction of the now unheld block: a miss.
  {
    const ExtentId block = Block();
    const ClaimId entry = Claim({block});
    const Closure looked_up = catalog_.ClaimClosure(entry).value();
    ASSERT_TRUE(catalog_.DropClaim(entry).has_value());
    ASSERT_TRUE(catalog_.InvalidateContents(block).has_value());
    auto evict = catalog_.BeginEvict(block).value();
    EXPECT_EQ(Failed(catalog_.AcquireLease(looked_up)), CatalogError::kNotResident);
    ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
    Load(block);  // fresh backing, new contents
    EXPECT_EQ(Failed(catalog_.AcquireLease(looked_up)), CatalogError::kStaleContent);
  }
  // A victim drop, then the owner reuses the block for new contents: a miss.
  {
    const ExtentId block = Block();
    const ClaimId entry = Claim({block});
    const Closure looked_up = catalog_.ClaimClosure(entry).value();
    ASSERT_EQ(catalog_.DropClaimsOn(block).value(), std::vector<ClaimId>{entry});
    EXPECT_EQ(Failed(catalog_.ClaimClosure(entry)), CatalogError::kUnknownId);
    ASSERT_TRUE(catalog_.InvalidateContents(block).has_value());
    ASSERT_TRUE(catalog_.ReviveDiscarded(block).has_value());
    EXPECT_EQ(Failed(catalog_.AcquireLease(looked_up)), CatalogError::kStaleContent);
  }
  // A victim drop that left the contents in place: the generation alone
  // cannot prove them, since the owner may since have appended to the
  // unclaimed block in place, unseen; the block is unsealed, so the
  // physical identity the fork looked up (lineage and generation) no longer
  // matches. A fork therefore leases in its lookup's transaction.
  {
    const ExtentId block = Block();
    (void)Claim({block});
    const std::uint64_t lineage = View(block).lineage;
    const std::uint64_t generation = Generation(block);
    ASSERT_TRUE(catalog_.DropClaimsOn(block).has_value());
    EXPECT_EQ(Generation(block), generation);
    EXPECT_NE(View(block).lineage, lineage);
    EXPECT_EQ(View(block).lineage, 0U);
  }
  // Leased in the lookup's transaction: expiry, a victim drop, eviction and
  // invalidation between the lease and the mapping all fail to take it.
  {
    const ExtentId block = Block();
    const ClaimId entry = Claim({block});
    const LeaseId fork = catalog_.AcquireLease(catalog_.ClaimClosure(entry).value()).value();
    EXPECT_EQ(Failed(catalog_.DropClaimsOn(block)), CatalogError::kHeld);  // not a victim
    ASSERT_TRUE(catalog_.DropClaim(entry).has_value());                    // expiry
    EXPECT_EQ(Failed(catalog_.BeginEvict(block)), CatalogError::kHeld);
    EXPECT_EQ(Failed(catalog_.InvalidateContents(block)), CatalogError::kHeld);
    const PlaceId place = Place(fork, block);
    // The fork is cancelled after mapping: its lease ends once its work
    // retired, but the place still maps the backing.
    ASSERT_TRUE(catalog_.ReleaseLease(fork).has_value());
    EXPECT_FALSE(Evictable(block));
    EXPECT_EQ(Failed(catalog_.InvalidateContents(block)), CatalogError::kHeld);
    ASSERT_TRUE(catalog_.RemovePlace(place).has_value());  // the lane unmapped it
    ASSERT_TRUE(catalog_.InvalidateContents(block).has_value());
    EXPECT_TRUE(Evictable(block));
  }
  // Cancelled between the lease and the mapping: no place can be recorded
  // under the ended lease, so nothing is mapped.
  {
    const ExtentId block = Block();
    const ClaimId entry = Claim({block});
    const LeaseId fork = catalog_.AcquireLease(catalog_.ClaimClosure(entry).value()).value();
    ASSERT_TRUE(catalog_.ReleaseLease(fork).has_value());
    EXPECT_EQ(Failed(catalog_.AddPlace(fork, block, Generation(block))), CatalogError::kUnknownId);
    EXPECT_EQ(View(block).places, 0U);
    ASSERT_TRUE(catalog_.DropClaim(entry).has_value());
  }
  Audit();
}

// The catalog's places track the provider's (D-146, R3a): with the fake
// backend, a block's backing maps at its home place and one alias per
// recorded place, the catalog refuses the eviction while an alias remains
// (as the provider would refuse the release), and the backing is released
// only after the last alias is unmapped and removed.
TEST_F(SharedBlockTest, CatalogPlacesTrackTheProvidersMappings) {
  FakeDeviceMemory memory(2_MiB, 16_MiB);
  const auto home = memory.Reserve(4_MiB).value();
  const auto branch_a = memory.Reserve(4_MiB).value();
  const auto branch_b = memory.Reserve(4_MiB).value();
  const ExtentId block = Block();
  const auto backing = memory.Create(0, 2_MiB).value();
  ASSERT_TRUE(memory.Map(home, 2_MiB, backing).has_value());  // its load's place
  const auto consistent = [&] { return memory.Mappings(backing) == 1U + View(block).places; };
  const ClaimId entry = Claim({block});
  std::vector<std::pair<PlaceId, llmp::providers::ReservationId>> places;
  for (const auto branch : {branch_a, branch_b}) {
    const LeaseId fork = Lease({block});
    places.emplace_back(Place(fork, block), branch);  // recorded before the lane maps it
    ASSERT_TRUE(memory.MapAlias(branch, 2_MiB, backing).has_value());
    EXPECT_TRUE(consistent());
    ASSERT_TRUE(catalog_.ReleaseLease(fork).has_value());
  }
  ASSERT_TRUE(catalog_.DropClaim(entry).has_value());
  for (const auto& [place, branch] : places) {
    EXPECT_EQ(Failed(catalog_.BeginEvict(block, /*write_back=*/true)), CatalogError::kHeld);
    EXPECT_FALSE(memory.Release(backing).has_value());  // still mapped
    ASSERT_TRUE(memory.Unmap(branch, 2_MiB, 2_MiB).has_value());
    ASSERT_TRUE(catalog_.RemovePlace(place).has_value());  // after the unmap
    EXPECT_TRUE(consistent());
  }
  auto evict = catalog_.BeginEvict(block, /*write_back=*/true).value();
  ASSERT_TRUE(memory.Unmap(home, 2_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory.Release(backing).has_value());
  ASSERT_TRUE(catalog_.CompleteEvict(evict).has_value());
  for (const auto reservation : {home, branch_a, branch_b}) {
    ASSERT_TRUE(memory.Free(reservation).has_value());
  }
  Audit();
}

TEST_F(CatalogInvariantTest, SharedBlockBooksThatDriftAreNamed) {
  const auto add = [&] {
    return catalog_
        .AddExtent({.domain = domain_,
                    .memory_class = MemoryClass::kLiveState,
                    .recovery = Recovery::kPreserve,
                    .size = 2_MiB,
                    .content = {}},
                   /*resident=*/true)
        .value();
  };
  const ExtentId block = add();
  const ExtentId other = add();
  const ClaimId claim = catalog_.AddClaim(Of({block})).value();
  const ClaimId other_claim = catalog_.AddClaim(Of({other})).value();
  const LeaseId lease = catalog_.AcquireLease(Of({block})).value();
  ASSERT_TRUE(catalog_.AddPlace(lease, block, 1).has_value());
  EXPECT_EQ(Violation(), "");
  CatalogTestAccess::SetPlaces(catalog_, block, 2);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("counts 2 alias places, 1 live places map it"));
  CatalogTestAccess::SetPlaces(catalog_, block, 1);
  const std::uint64_t lineage = catalog_.Describe(block).value().lineage;
  CatalogTestAccess::SetLineage(catalog_, other, lineage);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("share lineage"));
  CatalogTestAccess::SetLineage(catalog_, other, lineage + 100);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("which was never assigned"));
  CatalogTestAccess::SetLineage(catalog_, other, 0);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("never sealed"));
  ASSERT_TRUE(catalog_.DropClaim(other_claim).has_value());
  EXPECT_EQ(Violation(), "");
  CatalogTestAccess::SetLineage(catalog_, other, lineage + 1);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("with no claim"));
  CatalogTestAccess::SetLineage(catalog_, other, 0);
  EXPECT_EQ(Violation(), "");
  // Only the place left: it must map resident state.
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
  ASSERT_TRUE(catalog_.DropClaim(claim).has_value());
  EXPECT_EQ(Violation(), "");
  CatalogTestAccess::SetState(catalog_, block, ExtentState::kNonresident);
  EXPECT_THAT(Violation(), ::testing::HasSubstr("mapped at 1 alias places but its state is"));
}

// M6 P5c: progressive loading leases add resident extents incrementally.
TEST_F(CatalogTest, ExtendLeaseAddsResidentSortedUniqueAndRejectsInvalid) {
  const ExtentId a = Weights(0);
  const ExtentId b = Weights(1);
  const ExtentId c = Weights(2);
  Load(a);
  Load(c);
  // Empty initial lease is valid and grows as extents land.
  const LeaseId lease = catalog_.AcquireLease(Closure{}).value();
  EXPECT_TRUE(catalog_.LeaseExtents(lease).empty());
  const std::uint64_t gen_a = catalog_.Describe(a).value().content_generation;
  const std::uint64_t gen_b = catalog_.Describe(b).value().content_generation;
  const std::uint64_t gen_c = catalog_.Describe(c).value().content_generation;
  // Insert out of order: stays sorted and unique.
  ASSERT_TRUE(catalog_.ExtendLease(lease, c, gen_c).has_value());
  ASSERT_TRUE(catalog_.ExtendLease(lease, a, gen_a).has_value());
  ASSERT_TRUE(catalog_.ExtendLease(lease, a, gen_a).has_value());  // idempotent
  const auto held = catalog_.LeaseExtents(lease);
  ASSERT_EQ(held.size(), 2U);
  EXPECT_EQ(held[0], a);
  EXPECT_EQ(held[1], c);
  EXPECT_EQ(catalog_.Describe(a).value().leases, 1U);
  EXPECT_EQ(catalog_.Describe(c).value().leases, 1U);
  EXPECT_TRUE(catalog_.CheckInvariants().has_value());
  // Nonresident, stale, unknown lease, unknown extent are rejected without mutation.
  EXPECT_EQ(Failed(catalog_.ExtendLease(lease, b, gen_b)), CatalogError::kNotResident);
  const auto loading = catalog_.BeginLoad(b, kBudget).value();
  EXPECT_EQ(Failed(catalog_.ExtendLease(lease, b, gen_b)), CatalogError::kNotResident);
  ASSERT_TRUE(catalog_.CompleteLoad(loading).has_value());
  EXPECT_EQ(Failed(catalog_.ExtendLease(lease, b, gen_b + 1)), CatalogError::kStaleContent);
  EXPECT_EQ(Failed(catalog_.ExtendLease(LeaseId{}, b, gen_b)), CatalogError::kUnknownId);
  EXPECT_EQ(Failed(catalog_.ExtendLease(lease, ExtentId{}, 1)), CatalogError::kUnknownId);
  EXPECT_EQ(catalog_.LeaseExtents(lease).size(), 2U);
  ASSERT_TRUE(catalog_.ExtendLease(lease, b, gen_b).has_value());
  EXPECT_EQ(catalog_.LeaseExtents(lease).size(), 3U);
  ASSERT_TRUE(catalog_.ReleaseLease(lease).has_value());
  EXPECT_TRUE(catalog_.CheckInvariants().has_value());
}

}  // namespace
