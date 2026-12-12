// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// D-050 adversarial matrix rows moved to M5
// (docs/reservation-policy.md#worked-cases-and-implementation-gates):
//   1. Suballocation holes, pinned slabs and padded tails (line 393):
//      logical free bytes scattered in suballocation holes never authorize
//      an impossible physical allocation.
//   2. Capacity-loss injection (line 400): dynamic physical capacity
//      shrinkage while allocations are live faults subsequent backing
//      allocations cleanly without corrupting live mappings, leaking
//      handles/leases/grants, or violating catalog/ledger invariants, and
//      recovers once capacity returns or pressure clears.

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/wake.h"
#include "catalog/catalog.h"
#include "expected_error.h"
#include "memory/commitment.h"
#include "memory/materialize.h"
#include "memory/suballocator.h"
#include "paged_programs.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"
#include "providers/direct_reader.h"
#include "providers/fake/fake_device_execution.h"
#include "providers/fake/fake_device_memory.h"
#include "providers/fake/fake_storage.h"
#include "scheduler/commands.h"
#include "scheduler/completions.h"
#include "scheduler/scheduler.h"
#include "scheduler/services.h"

namespace {

namespace sc = llmp::scheduler;
namespace ts = llmp::test_support;
using llmp::base::Bytes;
using llmp::base::operator""_B;
using llmp::base::operator""_KiB;
using llmp::base::operator""_MiB;
using llmp::catalog::Catalog;
using llmp::catalog::Closure;
using llmp::catalog::DomainId;
using llmp::catalog::ExtentId;
using llmp::catalog::ExtentState;
using llmp::catalog::MemoryClass;
using llmp::catalog::Recovery;
using llmp::memory::BlockId;
using llmp::memory::CommitmentError;
using llmp::memory::CommitmentLedger;
using llmp::memory::Envelope;
using llmp::memory::ExtentSuballocator;
using llmp::memory::GrantId;
using llmp::memory::MaterializationPlan;
using llmp::memory::PlanMaterialization;
using llmp::memory::SlabId;
using llmp::memory::Suballocation;
using llmp::memory::SuballocatorStats;
using llmp::memory::SuballocError;
using llmp::providers::Access;
using llmp::providers::BackingId;
using llmp::providers::ProviderError;
using llmp::providers::ReservationId;
using llmp::providers::StreamId;
using llmp::providers::fake::FakeDeviceExecution;
using llmp::providers::fake::FakeDeviceMemory;
using llmp::providers::fake::FakeStorage;
using llmp::providers::fake::Operation;
using llmp::test_support::Failed;
using llmp::test_support::FailedCode;

std::byte* At(std::uint64_t address) {
  return reinterpret_cast<std::byte*>(address);  // NOLINT(performance-no-int-to-ptr)
}

// ============================================================================
// Row 393: Suballocation holes, pinned slabs, and padded tails
// ============================================================================

TEST(D050SuballocationHoles, CheckerboardHolesNeverAuthorizeLargerAllocation) {
  // 4 physical extents of 2 MiB each (8 MiB budget), 64 KiB alignment.
  ExtentSuballocator alloc(2_MiB, 64_KiB, 8_MiB);
  ASSERT_TRUE(alloc.CheckInvariants().has_value());

  // Fill all 4 extents with alternating 64 KiB and 192 KiB blocks:
  // 8 pairs * 256 KiB = 2 MiB per extent -> 32 pairs across 4 extents.
  std::vector<Suballocation> kept;
  std::vector<Suballocation> freed_candidates;
  for (int i = 0; i < 32; ++i) {
    auto small = alloc.Allocate(64_KiB);
    ASSERT_TRUE(small.has_value());
    kept.push_back(*small);
    auto medium = alloc.Allocate(192_KiB);
    ASSERT_TRUE(medium.has_value());
    freed_candidates.push_back(*medium);
  }
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  {
    const SuballocatorStats s = alloc.Stats();
    EXPECT_EQ(s.physical_occupied, 8_MiB);
    EXPECT_EQ(s.unallocated_physical, 0_B);
    EXPECT_EQ(s.slab_count, 4U);
    EXPECT_EQ(s.hole_bytes, 0_B);
  }

  // Free all 32 of the 192 KiB blocks: leaves 6 MiB (75%!) logical free bytes
  // scattered across 32 non-adjacent 192 KiB holes inside 4 occupied extents.
  for (const Suballocation& block : freed_candidates) {
    ASSERT_TRUE(alloc.Free(block.id).has_value());
  }
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  {
    const SuballocatorStats s = alloc.Stats();
    EXPECT_EQ(s.physical_occupied, 8_MiB);
    EXPECT_EQ(s.unallocated_physical, 0_B);
    EXPECT_EQ(s.live_allocated, 2_MiB);
    EXPECT_EQ(s.hole_bytes, 6_MiB);
    EXPECT_EQ(s.logical_free_bytes, 6_MiB);
    EXPECT_EQ(s.largest_contiguous_hole, 192_KiB);
    EXPECT_EQ(s.slab_count, 4U);
  }

  // Adversarial check: 256 KiB is << 6 MiB logical free, but > 192 KiB
  // largest contiguous hole and unallocated_physical == 0. Must refuse!
  EXPECT_FALSE(alloc.CanFit(256_KiB));
  EXPECT_EQ(Failed(alloc.Allocate(256_KiB)), SuballocError::kOutOfMemory);
  EXPECT_FALSE(alloc.CanFit(2_MiB));
  EXPECT_EQ(Failed(alloc.Allocate(2_MiB)), SuballocError::kOutOfMemory);
  EXPECT_FALSE(alloc.CanFitPhysicalExtents(1));

  // A request that truly fits a single contiguous hole (<= 192 KiB) succeeds
  // without changing physical occupancy.
  EXPECT_TRUE(alloc.CanFit(192_KiB));
  auto fit = alloc.Allocate(192_KiB);
  ASSERT_TRUE(fit.has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 8_MiB);
  ASSERT_TRUE(alloc.Free(fit->id).has_value());
  ASSERT_TRUE(alloc.CheckInvariants().has_value());

  // Free all remaining live blocks in the first slab: that entire 2 MiB
  // physical extent is reclaimed, unlocking both 256 KiB and 2 MiB requests.
  const SlabId target_slab = kept.front().slab;
  for (const Suballocation& block : kept) {
    if (block.slab == target_slab) {
      ASSERT_TRUE(alloc.Free(block.id).has_value());
    }
  }
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  EXPECT_EQ(alloc.Stats().slab_count, 3U);
  EXPECT_EQ(alloc.Stats().physical_occupied, 6_MiB);
  EXPECT_EQ(alloc.Stats().unallocated_physical, 2_MiB);
  EXPECT_TRUE(alloc.CanFitPhysicalExtents(1));
  EXPECT_TRUE(alloc.CanFit(2_MiB));

  auto large = alloc.Allocate(2_MiB);
  ASSERT_TRUE(large.has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 8_MiB);
  ASSERT_TRUE(alloc.Free(large->id).has_value());
  for (const Suballocation& block : kept) {
    if (block.slab != target_slab) {
      ASSERT_TRUE(alloc.Free(block.id).has_value());
    }
  }
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 0_B);
  EXPECT_EQ(alloc.Stats().slab_count, 0U);
  EXPECT_EQ(alloc.Stats().live_block_count, 0U);
}

TEST(D050SuballocationHoles, PaddedTailsPreventOvercommit) {
  ExtentSuballocator alloc(2_MiB, 64_KiB, 2_MiB);
  // 32 allocations of 4097 bytes each pad to 64 KiB, exhausting the 2 MiB slab.
  std::vector<BlockId> blocks;
  for (int i = 0; i < 32; ++i) {
    auto allocated = alloc.Allocate(Bytes(4097));
    ASSERT_TRUE(allocated.has_value());
    EXPECT_EQ(allocated->requested, Bytes(4097));
    EXPECT_EQ(allocated->allocated, 64_KiB);
    blocks.push_back(allocated->id);
  }
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  const SuballocatorStats s = alloc.Stats();
  EXPECT_EQ(s.live_requested, Bytes(32U * 4097U));
  EXPECT_EQ(s.live_allocated, 2_MiB);
  EXPECT_EQ(s.padded_tail_bytes, Bytes((2_MiB).value() - (32U * 4097U)));
  EXPECT_EQ(s.hole_bytes, 0_B);
  EXPECT_FALSE(alloc.CanFit(1_B));
  EXPECT_EQ(Failed(alloc.Allocate(1_B)), SuballocError::kOutOfMemory);
  EXPECT_EQ(Failed(alloc.Allocate(0_B)), SuballocError::kInvalid);

  for (const BlockId id : blocks) {
    ASSERT_TRUE(alloc.Free(id).has_value());
  }
  EXPECT_EQ(Failed(alloc.Free(blocks.front())), SuballocError::kUnknownBlock);
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 0_B);
}

TEST(D050SuballocationHoles, PinnedSlabRemainsNonReclaimableUntilUnpinned) {
  ExtentSuballocator alloc(2_MiB, 64_KiB, 4_MiB);
  auto first = alloc.Allocate(64_KiB);
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(alloc.PinSlab(first->slab).has_value());
  // Free the only block in the pinned slab: physical backing stays occupied!
  ASSERT_TRUE(alloc.Free(first->id).has_value());
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  EXPECT_EQ(alloc.Stats().slab_count, 1U);
  EXPECT_EQ(alloc.Stats().pinned_slab_count, 1U);
  EXPECT_EQ(alloc.Stats().physical_occupied, 2_MiB);
  EXPECT_EQ(alloc.Stats().hole_bytes, 2_MiB);

  // Occupy the second physical extent.
  auto second = alloc.Allocate(2_MiB);
  ASSERT_TRUE(second.has_value());
  // Note: second fit into the 2 MiB contiguous hole of the pinned slab!
  EXPECT_EQ(second->slab, first->slab);
  EXPECT_EQ(alloc.Stats().physical_occupied, 2_MiB);

  // Now allocate another 2 MiB to occupy the second physical extent.
  auto third = alloc.Allocate(2_MiB);
  ASSERT_TRUE(third.has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 4_MiB);
  ASSERT_TRUE(alloc.Free(second->id).has_value());

  // Pinned slab is empty again (2 MiB hole), second slab holds `third` (2 MiB).
  EXPECT_EQ(alloc.Stats().physical_occupied, 4_MiB);
  EXPECT_EQ(alloc.Stats().unallocated_physical, 0_B);
  EXPECT_FALSE(alloc.CanFitPhysicalExtents(1));
  // Budget cannot shrink below physical_occupied (D-050).
  EXPECT_EQ(Failed(alloc.SetBudget(2_MiB)), SuballocError::kDoesNotFit);

  // Unpinning the empty slab immediately releases its 2 MiB physical backing.
  ASSERT_TRUE(alloc.UnpinSlab(first->slab).has_value());
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 2_MiB);
  EXPECT_EQ(alloc.Stats().unallocated_physical, 2_MiB);
  EXPECT_TRUE(alloc.CanFitPhysicalExtents(1));
  ASSERT_TRUE(alloc.SetBudget(2_MiB).has_value());
  // Stale slab identity is rejected after release; unpinning an unpinned live
  // slab is rejected as invalid.
  EXPECT_EQ(Failed(alloc.PinSlab(first->slab)), SuballocError::kUnknownSlab);
  EXPECT_EQ(Failed(alloc.UnpinSlab(first->slab)), SuballocError::kUnknownSlab);
  EXPECT_EQ(Failed(alloc.UnpinSlab(third->slab)), SuballocError::kInvalid);

  // Nested pins are reference-counted: two pins require two unpins before an
  // empty slab releases its physical backing.
  ASSERT_TRUE(alloc.PinSlab(third->slab).has_value());
  ASSERT_TRUE(alloc.PinSlab(third->slab).has_value());
  ASSERT_TRUE(alloc.Free(third->id).has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 2_MiB);
  EXPECT_EQ(alloc.Stats().pinned_slab_count, 1U);
  ASSERT_TRUE(alloc.UnpinSlab(third->slab).has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 2_MiB);
  EXPECT_EQ(alloc.Stats().pinned_slab_count, 1U);
  ASSERT_TRUE(alloc.UnpinSlab(third->slab).has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 0_B);
  EXPECT_EQ(alloc.Stats().pinned_slab_count, 0U);
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
}

TEST(D050SuballocationHoles, BothSidesCoalescingAndOverflowBoundaries) {
  ExtentSuballocator alloc(2_MiB, 64_KiB, 2_MiB);
  // Overflow boundaries must never wrap or authorize impossible allocations.
  constexpr Bytes kMaxBytes(std::numeric_limits<std::uint64_t>::max());
  EXPECT_FALSE(alloc.CanFit(kMaxBytes));
  EXPECT_EQ(Failed(alloc.Allocate(kMaxBytes)), SuballocError::kOverflow);
  constexpr Bytes kAlignedNearMax(std::numeric_limits<std::uint64_t>::max() - (64_KiB).value() + 1);
  EXPECT_FALSE(alloc.CanFit(kAlignedNearMax));
  EXPECT_EQ(Failed(alloc.Allocate(kAlignedNearMax)), SuballocError::kOverflow);
  EXPECT_FALSE(alloc.CanFitPhysicalExtents(std::numeric_limits<std::size_t>::max()));

  // Four 512 KiB blocks fill the 2 MiB slab: free #0 and #2, then #1 to verify
  // simultaneous left-and-right hole coalescing into a single 1.5 MiB hole.
  auto b0 = alloc.Allocate(512_KiB);
  auto b1 = alloc.Allocate(512_KiB);
  auto b2 = alloc.Allocate(512_KiB);
  auto b3 = alloc.Allocate(512_KiB);
  ASSERT_TRUE(b0.has_value() && b1.has_value() && b2.has_value() && b3.has_value());
  ASSERT_TRUE(alloc.Free(b0->id).has_value());
  ASSERT_TRUE(alloc.Free(b2->id).has_value());
  EXPECT_EQ(alloc.Stats().largest_contiguous_hole, 512_KiB);
  EXPECT_FALSE(alloc.CanFit(1536_KiB));

  ASSERT_TRUE(alloc.Free(b1->id).has_value());
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  EXPECT_EQ(alloc.Stats().largest_contiguous_hole, 1536_KiB);
  EXPECT_TRUE(alloc.CanFit(1536_KiB));
  auto merged = alloc.Allocate(1536_KiB);
  ASSERT_TRUE(merged.has_value());
  EXPECT_EQ(merged->offset, 0_B);
  ASSERT_TRUE(alloc.Free(merged->id).has_value());
  ASSERT_TRUE(alloc.Free(b3->id).has_value());
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
}

TEST(D050SuballocationHoles, MultiExtentAllocationCannotStitchHolesAcrossSlabs) {
  ExtentSuballocator alloc(2_MiB, 64_KiB, 6_MiB);
  std::vector<Suballocation> halves;
  for (int i = 0; i < 6; ++i) {
    auto b = alloc.Allocate(1_MiB);
    ASSERT_TRUE(b.has_value());
    halves.push_back(*b);
  }
  // Free one 1 MiB block from each of the 3 slabs -> 3 MiB logical free in holes.
  ASSERT_TRUE(alloc.Free(halves[0].id).has_value());
  ASSERT_TRUE(alloc.Free(halves[2].id).has_value());
  ASSERT_TRUE(alloc.Free(halves[4].id).has_value());
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  EXPECT_EQ(alloc.Stats().hole_bytes, 3_MiB);
  EXPECT_EQ(alloc.Stats().unallocated_physical, 0_B);

  // 3 MiB contiguous request cannot stitch three 1 MiB holes across slabs.
  EXPECT_FALSE(alloc.CanFit(3_MiB));
  EXPECT_EQ(Failed(alloc.Allocate(3_MiB)), SuballocError::kOutOfMemory);

  // Free remaining blocks in two slabs -> 4 MiB unallocated physical -> fits!
  ASSERT_TRUE(alloc.Free(halves[1].id).has_value());
  ASSERT_TRUE(alloc.Free(halves[3].id).has_value());
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
  EXPECT_TRUE(alloc.CanFit(3_MiB));
  auto big = alloc.Allocate(3_MiB);
  ASSERT_TRUE(big.has_value());
  EXPECT_EQ(alloc.Stats().physical_occupied, 6_MiB);
  EXPECT_EQ(alloc.Stats().hole_bytes, 2_MiB);  // 1 MiB in remaining slab + 1 MiB tail in 4 MiB slab
  ASSERT_TRUE(alloc.Free(big->id).has_value());
  ASSERT_TRUE(alloc.Free(halves[5].id).has_value());
  ASSERT_TRUE(alloc.CheckInvariants().has_value());
}

TEST(D050SuballocationHoles, CatalogMaterializationChargesPhysicalSlabsNotLogicalLiveBytes) {
  // 8 MiB domain budget (4 extents of 2 MiB).
  constexpr Bytes kBudget = 8_MiB;
  ExtentSuballocator suballoc(2_MiB, 64_KiB, kBudget);
  Catalog catalog;
  const DomainId domain = catalog.AddDomain("spark");

  // Suballocate 3 extents with checkerboard holes: 1.5 MiB live, 4.5 MiB holes,
  // 6 MiB physically occupied.
  std::vector<Suballocation> live_blocks;
  std::vector<Suballocation> hole_blocks;
  for (int i = 0; i < 24; ++i) {
    auto a = suballoc.Allocate(64_KiB);
    auto b = suballoc.Allocate(192_KiB);
    ASSERT_TRUE(a.has_value() && b.has_value());
    live_blocks.push_back(*a);
    hole_blocks.push_back(*b);
  }
  for (const Suballocation& b : hole_blocks) {
    ASSERT_TRUE(suballoc.Free(b.id).has_value());
  }
  ASSERT_EQ(suballoc.Stats().physical_occupied, 6_MiB);
  ASSERT_EQ(suballoc.Stats().live_allocated, Bytes(24ULL * (64_KiB).value()));
  ASSERT_EQ(suballoc.Stats().hole_bytes, Bytes(24ULL * (192_KiB).value()));

  // Register the 3 physically occupied state-block slabs as resident, leased
  // catalog extents (whole 2 MiB physical backing each), plus 2 nonresident
  // weight extents (4 MiB total).
  std::vector<ExtentId> slab_extents;
  for (int i = 0; i < 3; ++i) {
    auto id = catalog.AddExtent({.domain = domain,
                                 .memory_class = MemoryClass::kLiveState,
                                 .recovery = Recovery::kPreserve,
                                 .size = 2_MiB,
                                 .content = {}},
                                /*resident=*/true);
    ASSERT_TRUE(id.has_value());
    slab_extents.push_back(*id);
  }
  auto slab_closure = catalog.ClosureOfExtents(slab_extents);
  ASSERT_TRUE(slab_closure.has_value());
  auto slab_lease = catalog.AcquireLease(*slab_closure);
  ASSERT_TRUE(slab_lease.has_value());

  std::vector<ExtentId> weight_extents;
  for (std::uint32_t i = 0; i < 2; ++i) {
    auto id = catalog.AddExtent({.domain = domain,
                                 .memory_class = MemoryClass::kWeights,
                                 .recovery = Recovery::kFromArtifact,
                                 .size = 2_MiB,
                                 .content = {.artifact = {1}, .group = 0, .chunk = i}},
                                /*resident=*/false);
    ASSERT_TRUE(id.has_value());
    weight_extents.push_back(*id);
  }
  auto weight_closure = catalog.ClosureOfExtents(weight_extents);
  ASSERT_TRUE(weight_closure.has_value());

  // Even though logical free bytes = 2 MiB unallocated + 4.5 MiB holes = 6.5 MiB
  // >= 4 MiB, physical occupancy is 6 MiB + 4 MiB missing = 10 MiB > 8 MiB,
  // and no slab is evictable while leased -> MUST refuse honestly!
  const MaterializationPlan refused =
      PlanMaterialization(catalog, domain, kBudget, *weight_closure);
  EXPECT_FALSE(refused.feasible);
  EXPECT_EQ(refused.missing, 4_MiB);
  EXPECT_EQ(refused.shortfall, 2_MiB);
  EXPECT_FALSE(suballoc.CanFitPhysicalExtents(2));
  ASSERT_TRUE(catalog.CheckInvariants().has_value());

  // Releasing one slab's blocks and freeing that extent drops physical
  // occupancy to 4 MiB -> 4 MiB + 4 MiB == 8 MiB -> materialization feasible.
  ASSERT_TRUE(catalog.ReleaseLease(*slab_lease).has_value());
  const SlabId victim_slab = live_blocks.front().slab;
  for (const Suballocation& b : live_blocks) {
    if (b.slab == victim_slab) {
      ASSERT_TRUE(suballoc.Free(b.id).has_value());
    }
  }
  ASSERT_EQ(suballoc.Stats().physical_occupied, 4_MiB);
  EXPECT_TRUE(suballoc.CanFitPhysicalExtents(2));

  // Mark the freed slab's catalog extent nonresident via invalidate + evict.
  ASSERT_TRUE(catalog.InvalidateContents(slab_extents[0]).has_value());
  const auto ticket = catalog.BeginEvict(slab_extents[0]);
  ASSERT_TRUE(ticket.has_value());
  ASSERT_TRUE(catalog.CompleteEvict(*ticket).has_value());
  const MaterializationPlan admitted =
      PlanMaterialization(catalog, domain, kBudget, *weight_closure);
  EXPECT_TRUE(admitted.feasible);
  EXPECT_EQ(admitted.shortfall, 0_B);
  ASSERT_TRUE(catalog.CheckInvariants().has_value());
  ASSERT_TRUE(suballoc.CheckInvariants().has_value());
}

// ============================================================================
// Row 400: Capacity-loss injection
// ============================================================================

TEST(D050CapacityLossInjection, FakeDeviceMemoryDynamicShrinkPreservesLiveMappingsAndRecovers) {
  FakeDeviceMemory memory(2_MiB, 8_MiB);
  EXPECT_EQ(memory.capacity(), 8_MiB);
  EXPECT_EQ(memory.initial_capacity(), 8_MiB);

  const ReservationId res = memory.Reserve(8_MiB).value();
  const std::uint64_t base = memory.RangeOf(res).value().base;
  const BackingId b0 = memory.Create(1, 2_MiB).value();
  const BackingId b1 = memory.Create(1, 2_MiB).value();
  ASSERT_TRUE(memory.Map(res, 0_MiB, b0).has_value());
  ASSERT_TRUE(memory.Map(res, 2_MiB, b1).has_value());
  ASSERT_TRUE(memory.SetAccess(res, 0_MiB, 4_MiB, Access::kReadWrite).has_value());
  std::memset(At(base), 0x3c, (2_MiB).value());
  std::memset(At(base + (2_MiB).value()), 0x7e, (2_MiB).value());
  EXPECT_EQ(memory.in_use(), 4_MiB);

  // Shrink capacity below current live in_use (4 MiB -> 2 MiB ceiling).
  memory.SetCapacity(2_MiB);
  EXPECT_EQ(memory.capacity(), 2_MiB);

  // Live mappings stay intact and readable/writable; new Create fails cleanly.
  EXPECT_EQ(At(base)[0], std::byte{0x3c});
  EXPECT_EQ(At(base + (2_MiB).value())[0], std::byte{0x7e});
  EXPECT_EQ(FailedCode(memory.Create(0, 2_MiB)), ProviderError::kOutOfMemory);
  EXPECT_EQ(memory.in_use(), 4_MiB);
  EXPECT_EQ(memory.backings(), 2U);
  EXPECT_EQ(memory.UndeterminedBytes(), 0_B);

  // Release b1: in_use drops to 2 MiB (still at the 2 MiB ceiling).
  ASSERT_TRUE(memory.Unmap(res, 2_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory.Release(b1).has_value());
  EXPECT_EQ(memory.in_use(), 2_MiB);
  EXPECT_EQ(FailedCode(memory.Create(0, 2_MiB)), ProviderError::kOutOfMemory);

  // Release b0: in_use drops to 0; creating 2 MiB now fits the reduced ceiling.
  ASSERT_TRUE(memory.Unmap(res, 0_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory.Release(b0).has_value());
  EXPECT_EQ(memory.in_use(), 0_B);
  const BackingId b2 = memory.Create(0, 2_MiB).value();
  EXPECT_EQ(memory.in_use(), 2_MiB);

  // InjectCapacityLoss saturates at 0 without underflow.
  EXPECT_EQ(memory.InjectCapacityLoss(10_MiB), 0_B);
  EXPECT_EQ(memory.capacity(), 0_B);
  EXPECT_EQ(FailedCode(memory.Create(0, 2_MiB)), ProviderError::kOutOfMemory);

  // RestoreCapacity returns to initial 8 MiB ceiling.
  memory.RestoreCapacity();
  EXPECT_EQ(memory.capacity(), 8_MiB);
  const BackingId b3 = memory.Create(0, 6_MiB).value();
  EXPECT_EQ(memory.in_use(), 8_MiB);

  ASSERT_TRUE(memory.Release(b3).has_value());
  ASSERT_TRUE(memory.Release(b2).has_value());
  ASSERT_TRUE(memory.Free(res).has_value());
  EXPECT_EQ(memory.in_use(), 0_B);
  EXPECT_EQ(memory.backings(), 0U);
  EXPECT_EQ(memory.reservations(), 0U);
}

class CapacityLossWorkloadTest : public ::testing::Test {
 protected:
  static constexpr std::uint64_t kSize = 64ULL * 1024;
  static constexpr std::size_t kPerModel = 3;
  static constexpr std::size_t kSlots = 2;
  static constexpr std::size_t kDeviceClass = 0;
  static constexpr std::size_t kHostClass = 1;

  void SetUp() override {
    zone_ = memory_.Reserve(Bytes(kSize * kSlots)).value();
    zone_backing_ = memory_.Create(kHostClass, Bytes(kSize * kSlots)).value();
    ASSERT_TRUE(memory_.Map(zone_, Bytes(0), zone_backing_).has_value());
    ASSERT_TRUE(
        memory_.SetAccess(zone_, Bytes(0), Bytes(kSize * kSlots), Access::kReadWrite).has_value());
    domain_ = catalog_.AddDomain("node");
    workspace_ = catalog_
                     .AddExtent({.domain = domain_,
                                 .memory_class = MemoryClass::kScratch,
                                 .recovery = Recovery::kDiscardable,
                                 .size = Bytes(kSize),
                                 .content = {}},
                                /*resident=*/true)
                     .value();
    for (std::size_t m = 0; m < 2; ++m) {
      places_.at(m) = memory_.Reserve(Bytes(kSize * kPerModel)).value();
      bases_.at(m) = memory_.RangeOf(places_.at(m)).value().base;
      files_.at(m).resize(kSize * kPerModel);
      for (std::size_t i = 0; i < files_.at(m).size(); ++i) {
        files_.at(m)[i] = static_cast<std::byte>((i * 97) + (m * 53) + 3);
      }
      fds_.at(m) = storage_.AddFile(files_.at(m));
      std::array<std::uint8_t, 32> artifact{};
      artifact[0] = static_cast<std::uint8_t>(m + 1);
      for (std::size_t i = 0; i < kPerModel; ++i) {
        weights_.at(m).push_back(
            catalog_
                .AddExtent({.domain = domain_,
                            .memory_class = MemoryClass::kWeights,
                            .recovery = Recovery::kFromArtifact,
                            .size = Bytes(kSize),
                            .content = {.artifact = artifact,
                                        .group = 0,
                                        .chunk = static_cast<std::uint32_t>(i)}})
                .value());
      }
    }
    stream_ = execution_.CreateStream().value();
  }

  void Build(std::uint64_t budget_extents) {
    budget_ = Bytes(budget_extents * kSize);
    ASSERT_TRUE(ledger_.AddDomain(domain_, budget_).has_value());
    board_ = std::make_unique<sc::CompletionBoard>(32, wake_);
    storage_lane_ = std::make_unique<sc::StorageService>(
        storage_,
        llmp::providers::ReaderSettings{.alignment = 4096,
                                        .request_bytes = 16 * 1024,
                                        .retries = 2,
                                        .reads = 32,
                                        .waiters = 8,
                                        .span_bytes = llmp::providers::kNoCoalescing,
                                        .span_segments = llmp::providers::kMaxSegments},
        *board_, sc::QueueSettings{.capacity = 16, .reserved = 4, .batch = 16});
    device_lane_ = std::make_unique<sc::DeviceService>(
        execution_, std::span<const StreamId>(&stream_, 1), *board_,
        sc::DeviceSettings{.queue = {.capacity = 16, .reserved = 4, .batch = 16}, .handoff = 16},
        &memory_);
    sc::LandingZone landing{.slots = {}, .slot_bytes = Bytes(kSize), .stream = 0};
    const std::uint64_t zone_base = memory_.RangeOf(zone_).value().base;
    for (std::size_t i = 0; i < kSlots; ++i) {
      landing.slots.push_back(zone_base + (i * kSize));
    }
    scheduler_ = std::make_unique<sc::Scheduler>(
        catalog_, *board_, wake_,
        sc::Lanes{.storage = storage_lane_.get(), .device = device_lane_.get(), .cpu = nullptr},
        sc::SchedulerSettings{.tasks = 16, .budget = budget_, .landing = landing});
    for (std::size_t m = 0; m < 2; ++m) {
      for (std::size_t i = 0; i < kPerModel; ++i) {
        ASSERT_TRUE(
            scheduler_
                ->SetSource(
                    weights_.at(m)[i],
                    sc::PageSource{.read = {.fd = fds_.at(m),
                                            .offset = i * kSize,
                                            .memory = nullptr,
                                            .length = kSize},
                                   .landed = true,
                                   .destination = bases_.at(m) + (i * kSize),
                                   .backing = sc::BackingPlace{.reservation = places_.at(m),
                                                               .offset = Bytes(i * kSize),
                                                               .size = Bytes(kSize),
                                                               .allocation_class = kDeviceClass}})
                .has_value());
      }
    }
  }

  void TearDown() override {
    memory_.Hook(Operation::kCreate, nullptr);
    memory_.RestoreCapacity();
    if (scheduler_ == nullptr) {
      return;
    }
    std::vector<ExtentId> all = weights_[0];
    all.insert(all.end(), weights_[1].begin(), weights_[1].end());
    ts::Done done;
    EXPECT_TRUE(Run(std::make_unique<ts::EvictProgram>(done, all), done));
    scheduler_->RequestShutdown();
    for (int i = 0; i < 1000 && !scheduler_->Stopped(); ++i) {
      Round();
    }
    EXPECT_TRUE(scheduler_->Stopped().has_value());
    storage_lane_->Close();
    device_lane_->Close();
    for (int i = 0; i < 100; ++i) {
      Round();
    }
    EXPECT_TRUE(catalog_.CheckInvariants().has_value());
    EXPECT_TRUE(ledger_.CheckInvariants().has_value());
    EXPECT_EQ(memory_.UndeterminedBytes(), 0_B);
    // Only the landing-zone backing remains live.
    EXPECT_EQ(memory_.backings(), 1U);
  }

  bool Round() {
    bool progress = storage_lane_->Turn(false);
    progress = device_lane_->SubmissionTurn() || progress;
    execution_.Drain();
    progress = device_lane_->CompletionTurn() || progress;
    return scheduler_->Turn() || progress;
  }

  bool Run(std::unique_ptr<sc::TaskProgram> program, ts::Done& done) {
    if (!scheduler_->Start(++request_, std::move(program), 1)) {
      return false;
    }
    for (int i = 0; i < 10000 && !done.gone.load(); ++i) {
      Round();
    }
    EXPECT_TRUE(done.gone.load());
    return done.outcome.load() == static_cast<int>(sc::TaskOutcome::kSucceeded);
  }

  Closure ModelClosure(std::size_t m) const {
    std::vector<ExtentId> extents = weights_.at(m);
    extents.push_back(workspace_);
    return catalog_.ClosureOfExtents(extents).value();
  }

  bool Loaded(std::size_t m) const {
    return std::memcmp(At(bases_.at(m)), files_.at(m).data(), kSize * kPerModel) == 0;
  }

  std::size_t ResidentCount(std::size_t m) const {
    std::size_t count = 0;
    for (const ExtentId id : weights_.at(m)) {
      if (catalog_.Describe(id).value().state == ExtentState::kResident) {
        ++count;
      }
    }
    return count;
  }

  // Initial physical capacity: 12 extents (2 zone + 3 model0 + 3 model1 + 4 spare).
  FakeDeviceMemory memory_{Bytes(kSize), Bytes(kSize * 12)};
  FakeStorage storage_{8, 4096};
  FakeDeviceExecution execution_;
  Catalog catalog_;
  CommitmentLedger ledger_;
  llmp::base::WakeFlag wake_;
  std::unique_ptr<sc::CompletionBoard> board_;
  std::unique_ptr<sc::StorageService> storage_lane_;
  std::unique_ptr<sc::DeviceService> device_lane_;
  std::unique_ptr<sc::Scheduler> scheduler_;

  ReservationId zone_;
  BackingId zone_backing_;
  DomainId domain_;
  ExtentId workspace_;
  std::array<ReservationId, 2> places_{};
  std::array<std::uint64_t, 2> bases_{};
  std::array<std::vector<std::byte>, 2> files_;
  std::array<int, 2> fds_{};
  std::array<std::vector<ExtentId>, 2> weights_;
  StreamId stream_;
  Bytes budget_;
  std::uint64_t request_ = 0;
};

TEST_F(CapacityLossWorkloadTest, MidFlightCapacityLossFaultsCleanlyWithoutLeaksAndRecovers) {
  // Budget fits both models + workspace (8 extents).
  Build(8);

  // Admit Grant A and acquire Model 0.
  const GrantId grant_a =
      ledger_.Grant(domain_, Envelope{.retained = Bytes(kSize), .phase = Bytes(3 * kSize)}).value();
  ts::Done load0;
  ts::AcquireReport report0;
  ASSERT_TRUE(
      Run(std::make_unique<ts::AcquireProgram>(load0, ModelClosure(0), domain_, report0), load0));
  ASSERT_EQ(ResidentCount(0), kPerModel);
  ASSERT_TRUE(Loaded(0));
  ASSERT_TRUE(catalog_.CheckInvariants().has_value());
  ASSERT_TRUE(ledger_.CheckInvariants().has_value());

  // Admit Grant B for Model 1, then inject mid-flight capacity loss on the
  // second Create call of Model 1's page-in!
  const GrantId grant_b =
      ledger_.Grant(domain_, Envelope{.retained = Bytes(kSize), .phase = Bytes(3 * kSize)}).value();
  std::atomic<int> creates{0};
  memory_.Hook(Operation::kCreate, [&] {
    if (creates.fetch_add(1) == 1) {
      // Drop physical ceiling to current in_use so this Create (and any
      // subsequent one) fails with ProviderError::kOutOfMemory mid-flight.
      memory_.SetCapacity(memory_.in_use());
    }
  });

  ts::Done load1_fail;
  ts::AcquireReport report1_fail;
  EXPECT_FALSE(Run(
      std::make_unique<ts::AcquireProgram>(load1_fail, ModelClosure(1), domain_, report1_fail),
      load1_fail));
  memory_.Hook(Operation::kCreate, nullptr);

  // Verify clean fault state:
  // 1. Model 0's live resident extents and bytes are completely uncorrupted.
  EXPECT_EQ(ResidentCount(0), kPerModel);
  EXPECT_TRUE(Loaded(0));
  // 2. No leases leaked, no extent stuck in kLoading or kQuarantined.
  for (std::size_t m = 0; m < 2; ++m) {
    for (const ExtentId id : weights_.at(m)) {
      const auto view = catalog_.Describe(id).value();
      EXPECT_EQ(view.leases, 0U);
      EXPECT_NE(view.state, ExtentState::kLoading);
      EXPECT_NE(view.state, ExtentState::kQuarantined);
    }
  }
  EXPECT_EQ(catalog_.Describe(workspace_).value().leases, 0U);
  EXPECT_TRUE(catalog_.CheckInvariants().has_value());
  EXPECT_TRUE(ledger_.CheckInvariants().has_value());
  EXPECT_EQ(memory_.UndeterminedBytes(), 0_B);
  // Backing count matches exactly: 1 zone + resident weights of model 0 & any
  // completed extent of model 1.
  EXPECT_EQ(memory_.backings(), 1U + ResidentCount(0) + ResidentCount(1));

  // D-050: never shrink accounting budget below outstanding claims.
  EXPECT_EQ(Failed(ledger_.SetBudget(domain_, Bytes(4 * kSize))), CommitmentError::kDoesNotFit);
  // Retiring Grant B is never refused.
  ASSERT_TRUE(ledger_.Retire(grant_b).has_value());

  // Recovery: restore physical capacity, re-admit Grant B, acquire Model 1.
  memory_.RestoreCapacity();
  const GrantId grant_b2 =
      ledger_.Grant(domain_, Envelope{.retained = Bytes(kSize), .phase = Bytes(3 * kSize)}).value();
  ts::Done load1_ok;
  ts::AcquireReport report1_ok;
  ASSERT_TRUE(
      Run(std::make_unique<ts::AcquireProgram>(load1_ok, ModelClosure(1), domain_, report1_ok),
          load1_ok));
  EXPECT_EQ(ResidentCount(1), kPerModel);
  EXPECT_TRUE(Loaded(1));
  EXPECT_TRUE(Loaded(0));

  ASSERT_TRUE(ledger_.Retire(grant_b2).has_value());
  ASSERT_TRUE(ledger_.Retire(grant_a).has_value());
}

TEST_F(CapacityLossWorkloadTest, CapacityLossRecoversWhenPressureClearsWithoutCapacityRestore) {
  Build(8);

  // Load Model 0 (3 extents resident; 2 zone + 3 model0 = 5 extents in_use).
  ts::Done load0;
  ts::AcquireReport report0;
  ASSERT_TRUE(
      Run(std::make_unique<ts::AcquireProgram>(load0, ModelClosure(0), domain_, report0), load0));
  ASSERT_EQ(ResidentCount(0), kPerModel);

  // Shrink physical capacity to 5 extents (exact fit for zone + one model,
  // cannot hold both models simultaneously).
  memory_.SetCapacity(Bytes(5 * kSize));

  // With Model 0 still resident and budget=8 (so scheduler expects no eviction
  // needed), trying to load Model 1 hits physical OOM cleanly.
  ts::Done load1_fail;
  ts::AcquireReport report1_fail;
  EXPECT_FALSE(Run(
      std::make_unique<ts::AcquireProgram>(load1_fail, ModelClosure(1), domain_, report1_fail),
      load1_fail));
  EXPECT_EQ(ResidentCount(0), kPerModel);
  EXPECT_TRUE(Loaded(0));
  EXPECT_TRUE(catalog_.CheckInvariants().has_value());
  EXPECT_EQ(memory_.UndeterminedBytes(), 0_B);

  // Clear pressure by evicting Model 0 WITHOUT restoring physical capacity!
  ts::Done evict0;
  ASSERT_TRUE(Run(std::make_unique<ts::EvictProgram>(evict0, weights_[0]), evict0));
  EXPECT_EQ(ResidentCount(0), 0U);
  EXPECT_EQ(memory_.in_use(), Bytes(2 * kSize));  // only landing zone

  // Now Model 1 fits within the reduced 5-extent physical ceiling and loads cleanly!
  ts::Done load1_ok;
  ts::AcquireReport report1_ok;
  ASSERT_TRUE(
      Run(std::make_unique<ts::AcquireProgram>(load1_ok, ModelClosure(1), domain_, report1_ok),
          load1_ok));
  EXPECT_EQ(ResidentCount(1), kPerModel);
  EXPECT_TRUE(Loaded(1));
  EXPECT_TRUE(catalog_.CheckInvariants().has_value());
}

}  // namespace
