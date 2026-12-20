// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Physical memory modes (D-124 as amended 2026-10-25): the handle pool held
// within the budget's headroom (invariant 5: what it holds beside the
// occupancy never exceeds the budget), best-effort preallocation, the pool
// given back first by a drain, the budget as a scheduler command clamped to
// outstanding claims, the device-aware policy and the budget's headroom on a
// discrete device.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "base/bytes.h"
#include "config/node_config.h"
#include "engine/execution_contract.h"
#include "engine/paged_node.h"
#include "engine/ple_rows.h"
#include "providers/device_runtime.h"
#include "providers/fake/fake_device_memory.h"
#include "providers/fake/fake_device_runtime.h"
#include "runtime/memory_guard.h"
#include "runtime/memory_policy.h"
#include "runtime/pressure_trim.h"
#include "runtime/serving.h"
#include "scheduler/services.h"

namespace {

namespace en = llmp::engine;
namespace sc = llmp::scheduler;
namespace pr = llmp::providers;
namespace rt = llmp::runtime;
using llmp::base::Bytes;
using llmp::base::operator""_MiB;
using pr::ProviderError;

constexpr std::uint64_t kExtent = en::kPagedExtent;

// One VMM command through a lane driven by the test, and whether it succeeded.
class Lane {
 public:
  Lane(sc::BackingService& service, sc::CompletionBoard& board)
      : service_(service), board_(board) {}
  bool Run(sc::BackingWork::Kind kind, pr::ReservationId place, std::uint64_t at) {
    const auto operation = board_.Open();
    if (service_.Submit(sc::DeviceCommand{.operation = operation,
                                          .work = sc::BackingWork{.kind = kind,
                                                                  .reservation = place,
                                                                  .offset = Bytes(at * kExtent),
                                                                  .size = Bytes(kExtent),
                                                                  .allocation_class = 0,
                                                                  .retain = false,
                                                                  .reuse = false}}) !=
        llmp::base::PushResult::kAccepted) {
      return false;
    }
    (void)service_.Turn();
    const auto seen = board_.Harvest(4);
    (void)board_.Close(operation);
    return seen.size() == 1 && seen[0].terminal.has_value() &&
           seen[0].terminal->outcome == sc::Outcome::kSucceeded;
  }

 private:
  sc::BackingService& service_;
  sc::CompletionBoard& board_;
};

sc::ReserveSettings Pool(std::size_t ceiling) {
  return {.allocation_class = 0, .size = Bytes(kExtent), .count = ceiling};
}

bool RunRegion(sc::BackingService& lane, sc::CompletionBoard& board, sc::RegionWork work) {
  const auto operation = board.Open();
  if (lane.Submit({.operation = operation, .work = std::move(work)}) !=
      llmp::base::PushResult::kAccepted)
    return false;
  (void)lane.Turn();
  const auto seen = board.Harvest(4);
  (void)board.Close(operation);
  return seen.size() == 1 && seen[0].terminal &&
         seen[0].terminal->outcome == sc::Outcome::kSucceeded;
}

// These direct-lane controls stand in for catalog transactions: settle every
// test token even when a test assertion returns before its explicit publication.
struct SettleTransfer {
  std::shared_ptr<sc::RegionPoolTransfer> transfer;
  ~SettleTransfer() {
    if (transfer) transfer->Settle();
  }
};

TEST(BackingServicePool, RegionTransfersPreserveOnlyBackingStillCountedTwice) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
  const auto place = memory.Reserve(Bytes(3 * kExtent)).value();
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(16, wake);
  sc::BackingService lane(&memory, board, {}, Pool(4));
  ASSERT_EQ(lane.Preallocate(4), 4U);
  lane.ManageReserve(0);
  auto result = std::make_shared<sc::RegionResult>();
  result->backings.reserve(3);
  result->pool_transfer = lane.BeginRegionTransfer(0, Bytes(kExtent), 3, true);
  SettleTransfer growth{result->pool_transfer};
  ASSERT_TRUE(growth.transfer);
  // BeginLoad charged three, but the lane has not taken their backing yet.
  lane.Rebalance(Bytes(kExtent), 0);
  EXPECT_FALSE(lane.Turn());
  EXPECT_EQ(lane.ReserveAvailable(), 4U);
  EXPECT_TRUE(RunRegion(lane, board,
                        {.kind = sc::RegionWork::Kind::kGrow,
                         .size = Bytes(3 * kExtent),
                         .extent_size = Bytes(kExtent),
                         .offset = {},
                         .allocation_class = 0,
                         .reservation = place,
                         .result = result}));
  EXPECT_EQ(growth.transfer->pending(), 0U);
  EXPECT_EQ(lane.ReserveAvailable(), 1U);
  EXPECT_EQ(lane.create_counts().post_init_creates(), 0U);
  EXPECT_EQ(memory.released_backings(), 0U);
  // Consumed transfers must not shelter this remaining handle from unrelated
  // pressure while the region is still awaiting catalog publication.
  lane.Rebalance(Bytes(), 0);
  EXPECT_TRUE(lane.Turn());
  EXPECT_EQ(lane.ReserveAvailable(), 0U);
  EXPECT_EQ(memory.released_backings(), 1U);
  growth.transfer->Settle();

  result->pool_transfer = lane.BeginRegionTransfer(0, Bytes(kExtent), 3, false);
  SettleTransfer retirement{result->pool_transfer};
  ASSERT_TRUE(retirement.transfer);
  EXPECT_EQ(retirement.transfer->pending(), 0U);
  EXPECT_TRUE(RunRegion(lane, board,
                        {.kind = sc::RegionWork::Kind::kRetire,
                         .size = Bytes(3 * kExtent),
                         .extent_size = Bytes(kExtent),
                         .offset = {},
                         .allocation_class = 0,
                         .reservation = place,
                         .result = result}));
  EXPECT_EQ(retirement.transfer->pending(), 3U);
  lane.Rebalance(Bytes(), 0);  // EVICTING still charges all three.
  EXPECT_FALSE(lane.Turn());
  EXPECT_EQ(lane.ReserveAvailable(), 3U);
  retirement.transfer->Settle();  // CompleteEvict restores three headroom.
  lane.Rebalance(Bytes(3 * kExtent), 0);
  EXPECT_FALSE(lane.Turn());
  EXPECT_EQ(lane.create_counts().post_init_creates(), 0U);
  EXPECT_TRUE(memory.Free(place));
  lane.Close();
  lane.Run();
  EXPECT_TRUE(lane.ReleaseReserve());
  EXPECT_EQ(memory.backings(), 0U);
}

TEST(BackingServicePool, RefusedRegionGrowthReturnsItsConsumedTransferUntilRollback) {
  for (const bool drained : {false, true}) {
    SCOPED_TRACE(drained);
    pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
    const auto place = memory.Reserve(Bytes(3 * kExtent)).value();
    llmp::base::WakeFlag wake;
    sc::CompletionBoard board(16, wake);
    sc::BackingService lane(&memory, board, {}, Pool(4));
    ASSERT_EQ(lane.Preallocate(4), 4U);
    lane.ManageReserve(0);
    auto result = std::make_shared<sc::RegionResult>();
    result->backings.reserve(3);
    result->pool_transfer = lane.BeginRegionTransfer(0, Bytes(kExtent), 3, true);
    SettleTransfer transfer{result->pool_transfer};
    ASSERT_TRUE(transfer.transfer);
    if (drained) EXPECT_EQ(lane.DrainReserve(0), 4U);
    memory.FailNext(pr::fake::Operation::kMap, ProviderError::kFailed);
    lane.Rebalance(Bytes(kExtent), 0);
    EXPECT_FALSE(RunRegion(lane, board,
                           {.kind = sc::RegionWork::Kind::kGrow,
                            .size = Bytes(3 * kExtent),
                            .extent_size = Bytes(kExtent),
                            .offset = {},
                            .allocation_class = 0,
                            .reservation = place,
                            .result = result}));
    EXPECT_EQ(result->outcome, sc::RegionResult::Outcome::kRolledBack);
    EXPECT_TRUE(result->backings.empty());
    EXPECT_EQ(result->mapped, 0U);
    // Drained: the new handle is released, and only the two untouched
    // admissions remain. Otherwise the taken handle was kept again.
    EXPECT_EQ(transfer.transfer->pending(), drained ? 2U : 3U);
    lane.Rebalance(Bytes(kExtent), 0);
    EXPECT_FALSE(lane.Turn());
    EXPECT_EQ(lane.ReserveAvailable(), drained ? 0U : 4U);
    EXPECT_EQ(lane.create_counts().ordinary_attempts, drained ? 1U : 0U);
    transfer.transfer->Settle();  // FailLoad refunds the admission.
    lane.Rebalance(Bytes(4 * kExtent), 0);
    EXPECT_FALSE(lane.Turn());  // a drain remains authoritative
    EXPECT_TRUE(memory.Free(place));
    lane.Close();
    lane.Run();
    EXPECT_TRUE(lane.ReleaseReserve());
    EXPECT_EQ(memory.backings(), 0U);
  }
}

TEST(BackingServicePool, RegionTransfersAreScopedToTheManagedPoolAndCanOutliveItsLane) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(16, wake);
  std::shared_ptr<sc::RegionPoolTransfer> retained;
  {
    sc::BackingService lane(&memory, board, {}, Pool(4));
    EXPECT_FALSE(lane.BeginRegionTransfer(0, Bytes(kExtent), 1, true));
    lane.ManageReserve(0);
    EXPECT_FALSE(lane.BeginRegionTransfer(1, Bytes(kExtent), 1, true));
    EXPECT_FALSE(lane.BeginRegionTransfer(0, Bytes(2 * kExtent), 1, true));
    retained = lane.BeginRegionTransfer(0, Bytes(kExtent), 3, true);
    ASSERT_TRUE(retained);
    lane.Rebalance(Bytes(), 0);
    EXPECT_FALSE(lane.Turn());  // overlap never grants refill
    EXPECT_EQ(memory.created_backings(), 0U);
    lane.Close();
    lane.Run();
    EXPECT_TRUE(lane.ReleaseReserve());
  }
  EXPECT_EQ(retained->pending(), 3U);
  retained->Settle();  // the ledger survives provider/lane teardown
  EXPECT_EQ(retained->pending(), 0U);
  sc::BackingService shared(&memory, board, {}, Pool(0));
  shared.ManageReserve(0);
  EXPECT_FALSE(shared.BeginRegionTransfer(0, Bytes(kExtent), 1, true));
  shared.Close();
  shared.Run();
}

TEST(BackingServicePool, UnknownRegionWorkRetainsUnconsumedTransfersAndPhysicalOwnership) {
  std::shared_ptr<sc::RegionPoolTransfer> retained;
  {
    pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
    const auto place = memory.Reserve(Bytes(3 * kExtent)).value();
    llmp::base::WakeFlag wake;
    sc::CompletionBoard board(16, wake);
    sc::BackingService lane(&memory, board, {}, Pool(4));
    ASSERT_EQ(lane.Preallocate(4), 4U);
    lane.ManageReserve(0);
    auto result = std::make_shared<sc::RegionResult>();
    result->backings.reserve(3);
    result->pool_transfer = lane.BeginRegionTransfer(0, Bytes(kExtent), 3, true);
    retained = result->pool_transfer;
    ASSERT_TRUE(retained);
    memory.FailNext(pr::fake::Operation::kMap, ProviderError::kUnknown, true);
    const auto operation = board.Open();
    ASSERT_EQ(lane.Submit({.operation = operation,
                           .work = sc::RegionWork{.kind = sc::RegionWork::Kind::kGrow,
                                                  .size = Bytes(3 * kExtent),
                                                  .extent_size = Bytes(kExtent),
                                                  .offset = {},
                                                  .allocation_class = 0,
                                                  .reservation = place,
                                                  .result = result}}),
              llmp::base::PushResult::kAccepted);
    EXPECT_TRUE(lane.Turn());
    const auto seen = board.Harvest(4);
    ASSERT_EQ(seen.size(), 1U);
    ASSERT_TRUE(seen[0].terminal);
    EXPECT_FALSE(seen[0].terminal->no_further_access);
    EXPECT_EQ(result->outcome, sc::RegionResult::Outcome::kUnknown);
    EXPECT_EQ(result->backings.size(), 1U);
    EXPECT_EQ(result->mapped, 0U);
    EXPECT_EQ(retained->pending(), 2U);
    lane.Rebalance(Bytes(kExtent), 0);
    EXPECT_FALSE(lane.Turn());
    EXPECT_EQ(lane.ReserveAvailable(), 3U);
    EXPECT_EQ(memory.released_backings(), 0U);
    EXPECT_FALSE(memory.RangeOf(place));
    lane.Close();
    lane.Run();
    EXPECT_TRUE(lane.ReleaseReserve());
    EXPECT_EQ(memory.backings(), 1U);  // the uncertain mapped handle is retained
    // Only the enclosing fake owner's destruction reclaims its OS resources.
    // No provider retirement or catalog rollback is claimed while it lives.
  }
  retained->Settle();
}

TEST(BackingServicePool, MultiExtentGrowRollsBackKnownBatchedSetAccessFailure) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
  const auto place = memory.Reserve(Bytes(3 * kExtent)).value();
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(16, wake);
  sc::BackingService lane(&memory, board, {}, Pool(4));
  ASSERT_EQ(lane.Preallocate(4), 4U);
  lane.ManageReserve(0);
  auto result = std::make_shared<sc::RegionResult>();
  result->backings.reserve(3);
  result->pool_transfer = lane.BeginRegionTransfer(0, Bytes(kExtent), 3, true);
  memory.FailNext(pr::fake::Operation::kSetAccess, ProviderError::kFailed, true);
  const auto operation = board.Open();
  ASSERT_EQ(lane.Submit({.operation = operation,
                         .work = sc::RegionWork{.kind = sc::RegionWork::Kind::kGrow,
                                                .size = Bytes(3 * kExtent),
                                                .extent_size = Bytes(kExtent),
                                                .offset = {},
                                                .allocation_class = 0,
                                                .reservation = place,
                                                .result = result}}),
            llmp::base::PushResult::kAccepted);
  EXPECT_TRUE(lane.Turn());
  const auto seen = board.Harvest(4);
  ASSERT_EQ(seen.size(), 1U);
  EXPECT_FALSE(seen[0].terminal);
  EXPECT_EQ(result->outcome, sc::RegionResult::Outcome::kRolledBack);
  EXPECT_TRUE(result->backings.empty());
  EXPECT_EQ(result->mapped, 0U);
  EXPECT_EQ(lane.ReserveAvailable(), 4U);
  EXPECT_EQ(memory.released_backings(), 0U);
  result->pool_transfer->Settle();
  lane.Close();
  lane.Run();
  EXPECT_TRUE(lane.ReleaseReserve());
}

// A branch's alias places (D-146): an unknown map outcome concludes with no
// further access (the call returned; it leases nothing), so the caller
// hears of it and keeps the places charged, while the provider keeps the
// reservation and the backing undetermined; an unmap there is refused as
// undetermined and concludes the same way, never left unproven.
TEST(BackingServicePool, UnknownAliasOutcomesConcludeWithTheReservationUndetermined) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
  const auto home = memory.Reserve(Bytes(kExtent)).value();
  const auto branch = memory.Reserve(Bytes(2 * kExtent)).value();
  const auto backing = memory.Create(0, Bytes(kExtent)).value();
  ASSERT_TRUE(memory.Map(home, Bytes(0), backing));
  ASSERT_TRUE(memory.SetAccess(home, Bytes(0), Bytes(kExtent), pr::Access::kReadWrite));
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(16, wake);
  sc::BackingService lane(&memory, board, {}, Pool(4));
  const auto run = [&](sc::RegionWork::Kind kind) {
    auto result = std::make_shared<sc::RegionResult>();
    const auto operation = board.Open();
    EXPECT_EQ(lane.Submit({.operation = operation,
                           .work = sc::RegionWork{.kind = kind,
                                                  .size = Bytes(kExtent),
                                                  .extent_size = Bytes(kExtent),
                                                  .offset = Bytes(kExtent),
                                                  .allocation_class = 0,
                                                  .reservation = branch,
                                                  .result = result,
                                                  .sources = {{home, Bytes(0)}}}}),
              llmp::base::PushResult::kAccepted);
    EXPECT_TRUE(lane.Turn());
    const auto seen = board.Harvest(4);
    EXPECT_EQ(seen.size(), 1U);
    if (seen.size() == 1) {
      EXPECT_TRUE(seen[0].terminal);
      if (seen[0].terminal) EXPECT_TRUE(seen[0].terminal->no_further_access);
    }
    EXPECT_TRUE(board.Close(operation));
    return result->outcome;
  };
  memory.FailNext(pr::fake::Operation::kMap, ProviderError::kUnknown, /*applied=*/true);
  EXPECT_EQ(run(sc::RegionWork::Kind::kAlias), sc::RegionResult::Outcome::kUnknown);
  EXPECT_TRUE(memory.Undetermined(branch));
  EXPECT_TRUE(memory.Undetermined(backing));
  EXPECT_EQ(run(sc::RegionWork::Kind::kUnalias), sc::RegionResult::Outcome::kUnknown);
  EXPECT_TRUE(memory.Unmap(home, Bytes(0), Bytes(kExtent))) << "its other places still unmap";
  lane.Close();
  lane.Run();
}

// Scattered alias places in one command (R3e2's forks: one wait on the
// lane): each source maps at its own place, in runs of adjacent ones; a
// later run's known failure unmaps the earlier runs (all or nothing).
TEST(BackingServicePool, ScatteredAliasPlacesMapAllOrNothing) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
  const auto home = memory.Reserve(Bytes(3 * kExtent)).value();
  const auto branch = memory.Reserve(Bytes(4 * kExtent)).value();
  std::vector<pr::BackingId> homes;
  for (std::uint64_t i = 0; i < 3; ++i) {
    homes.push_back(memory.Create(0, Bytes(kExtent)).value());
    ASSERT_TRUE(memory.Map(home, Bytes(i * kExtent), homes.back()));
  }
  ASSERT_TRUE(memory.SetAccess(home, Bytes(0), Bytes(3 * kExtent), pr::Access::kReadWrite));
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(16, wake);
  sc::BackingService lane(&memory, board, {}, Pool(4));
  const auto run = [&](std::vector<Bytes> places) {
    auto result = std::make_shared<sc::RegionResult>();
    const auto operation = board.Open();
    EXPECT_EQ(lane.Submit({.operation = operation,
                           .work = sc::RegionWork{.kind = sc::RegionWork::Kind::kAlias,
                                                  .size = Bytes(3 * kExtent),
                                                  .extent_size = Bytes(kExtent),
                                                  .offset = places.front(),
                                                  .allocation_class = 0,
                                                  .reservation = branch,
                                                  .result = result,
                                                  .sources = {{home, Bytes(0)},
                                                              {home, Bytes(kExtent)},
                                                              {home, Bytes(2 * kExtent)}},
                                                  .places = std::move(places)}}),
              llmp::base::PushResult::kAccepted);
    EXPECT_TRUE(lane.Turn());
    EXPECT_EQ(board.Harvest(4).size(), 1U);
    EXPECT_TRUE(board.Close(operation));
    return result->outcome;
  };
  // Places 0, 1 and 3: two runs.
  EXPECT_EQ(run({Bytes(0), Bytes(kExtent), Bytes(3 * kExtent)}),
            sc::RegionResult::Outcome::kComplete);
  EXPECT_EQ(memory.MappedAt(branch, Bytes(0)).value(), homes[0]);
  EXPECT_EQ(memory.MappedAt(branch, Bytes(kExtent)).value(), homes[1]);
  EXPECT_FALSE(memory.MappedAt(branch, Bytes(2 * kExtent)));
  EXPECT_EQ(memory.MappedAt(branch, Bytes(3 * kExtent)).value(), homes[2]);
  ASSERT_TRUE(memory.Unmap(branch, Bytes(0), Bytes(2 * kExtent)));
  // Place 3 still mapped: the second run (2 and 3) fails, the first (0)
  // is unmapped again.
  EXPECT_EQ(run({Bytes(0), Bytes(2 * kExtent), Bytes(3 * kExtent)}),
            sc::RegionResult::Outcome::kRolledBack);
  EXPECT_FALSE(memory.MappedAt(branch, Bytes(0)));
  EXPECT_FALSE(memory.MappedAt(branch, Bytes(2 * kExtent)));
  EXPECT_EQ(memory.MappedAt(branch, Bytes(3 * kExtent)).value(), homes[2]);
  // Places out of order are refused, nothing mapped.
  EXPECT_EQ(run({Bytes(kExtent), Bytes(0), Bytes(2 * kExtent)}),
            sc::RegionResult::Outcome::kUntouched);
  EXPECT_FALSE(memory.MappedAt(branch, Bytes(0)));
  ASSERT_TRUE(memory.Unmap(branch, Bytes(3 * kExtent), Bytes(kExtent)));
  for (std::uint64_t i = 0; i < 3; ++i)
    ASSERT_TRUE(memory.Unmap(home, Bytes(i * kExtent), Bytes(kExtent)));
  lane.Close();
  lane.Run();
}

TEST(BackingServicePool, PreallocatedHandlesAreTakenAndKeptOneForOne) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
  const auto place = memory.Reserve(Bytes(4 * kExtent)).value();
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(64, wake);
  sc::BackingService service(&memory, board, {.capacity = 64, .reserved = 16, .batch = 8}, Pool(8));
  Lane lane(service, board);

  std::string failure;
  EXPECT_EQ(service.Preallocate(4, &failure), 4U);
  EXPECT_TRUE(failure.empty());
  service.ManageReserve(0);  // the headroom is exactly what it holds
  EXPECT_EQ(service.ReserveAvailable(), 4U);
  EXPECT_EQ(service.create_stats().startup_pool_creates, 4U);
  EXPECT_EQ(memory.backings(), 4U);

  // A map takes one and a plain unmap keeps it again: no create or release.
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kMap, place, 0));
  EXPECT_EQ(service.ReserveAvailable(), 3U);
  EXPECT_FALSE(service.Turn());  // managed with no grant: no refill
  EXPECT_EQ(memory.created_backings(), 4U);
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kUnmap, place, 0));
  EXPECT_EQ(service.ReserveAvailable(), 4U);
  EXPECT_EQ(memory.created_backings(), 4U);
  EXPECT_EQ(memory.released_backings(), 0U);
  EXPECT_EQ(service.create_stats().post_init_creates(), 0U);

  service.Close();
  service.Run();
  EXPECT_TRUE(service.ReleaseReserve());
  EXPECT_EQ(memory.backings(), 0U);
  ASSERT_TRUE(memory.Free(place).has_value());
}

// D-124 as amended: a device short of memory gives a smaller pool, never a
// refused start; what was made is kept, and the pool grows no further.
TEST(BackingServicePool, PreallocationIsBestEffort) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 4_MiB);  // two extents at most
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(64, wake);
  sc::BackingService service(&memory, board, {.capacity = 64, .reserved = 16, .batch = 8}, Pool(4));
  std::string failure;
  EXPECT_EQ(service.Preallocate(4, &failure), 2U);
  EXPECT_FALSE(failure.empty());
  EXPECT_EQ(service.ReserveAvailable(), 2U);
  EXPECT_EQ(service.create_stats().startup_pool_creates, 2U);
  EXPECT_EQ(memory.backings(), 2U);
  service.ManageReserve(2);
  EXPECT_FALSE(service.Turn());  // the ceiling fell to what it holds
  EXPECT_EQ(service.ReserveTarget(), 2U);
  service.Close();
  service.Run();
  EXPECT_TRUE(service.ReleaseReserve());
  EXPECT_EQ(memory.backings(), 0U);
}

// A create of unknown outcome ends the preallocation too: the backing it
// may have made counts against the ceiling, and nothing already made is
// shed for it.
TEST(BackingServicePool, AnUnknownPreallocationKeepsWhatItMade) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(64, wake);
  sc::BackingService service(&memory, board, {.capacity = 64, .reserved = 16, .batch = 8}, Pool(8));
  EXPECT_EQ(service.Preallocate(2), 2U);
  memory.FailNext(pr::fake::Operation::kCreate, ProviderError::kUnknown, /*applied=*/true);
  std::string failure;
  EXPECT_EQ(service.Preallocate(2, &failure), 0U);
  EXPECT_FALSE(failure.empty());
  EXPECT_EQ(service.ReserveAvailable(), 2U);
  service.ManageReserve(4);
  EXPECT_FALSE(service.Turn());  // nothing shed, and no refill past the ceiling
  EXPECT_EQ(service.ReserveAvailable(), 2U);
  EXPECT_EQ(memory.released_backings(), 0U);
  service.Close();
  service.Run();
  EXPECT_TRUE(service.ReleaseReserve());
}

// The pool holds at most the budget's headroom: past it, it sheds (unless
// paging in flight may count handles twice); within it, it may refill.
TEST(BackingServicePool, RebalanceShedsPastTheHeadroomAndGrantsWithinIt) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 64_MiB);
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(64, wake);
  sc::BackingService service(&memory, board, {.capacity = 64, .reserved = 16, .batch = 8}, Pool(8));
  ASSERT_EQ(service.Preallocate(6), 6U);
  service.ManageReserve(0);

  // Four page-ins and evictions in flight: the six may all be counted twice.
  service.Rebalance(Bytes(2 * kExtent), 4);
  EXPECT_FALSE(service.Turn());
  EXPECT_EQ(service.ReserveAvailable(), 6U);

  // None in flight: the four past the headroom go, released by the lane.
  service.Rebalance(Bytes(2 * kExtent), 0);
  EXPECT_TRUE(service.Turn());
  EXPECT_EQ(service.ReserveAvailable(), 2U);
  EXPECT_EQ(memory.released_backings(), 4U);
  EXPECT_EQ(memory.backings(), 2U);

  // The headroom grows to seven: the pool may make five more, lazily.
  service.Rebalance(Bytes(7 * kExtent), 0);
  EXPECT_EQ(service.ReserveTarget(), 7U);
  while (service.Turn()) {
  }
  EXPECT_EQ(service.ReserveAvailable(), 7U);
  EXPECT_EQ(service.create_stats().reserve_attempts, 5U);

  // Never past its ceiling, however large the headroom.
  service.Rebalance(Bytes(64 * kExtent), 0);
  EXPECT_EQ(service.ReserveTarget(), 8U);

  service.Close();
  service.Run();
  EXPECT_TRUE(service.ReleaseReserve());
  EXPECT_EQ(memory.backings(), 0U);
}

// A drain gives the pool's empty handles back, waits for the provider to
// release them on the running lane, and keeps the pool from refilling (an
// unmap's backing is then released) until it is restored.
TEST(BackingServicePool, DrainReleasesOnARunningLaneAndLowersTheCeiling) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 32_MiB);
  const auto place = memory.Reserve(Bytes(2 * kExtent)).value();
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(64, wake);
  sc::BackingService service(&memory, board, {.capacity = 64, .reserved = 16, .batch = 8}, Pool(8));
  ASSERT_EQ(service.Preallocate(4), 4U);
  service.ManageReserve(0);

  service.Starting();  // before its thread: a drain meanwhile waits for the lane
  std::thread worker([&] { service.Run(); });
  EXPECT_EQ(service.DrainReserve(1), 3U);
  EXPECT_EQ(service.ReserveAvailable(), 1U);
  EXPECT_EQ(memory.released_backings(), 3U);
  service.Close();
  worker.join();
  EXPECT_EQ(board.publications(), 0U);  // the lane's wakes publish nothing
  EXPECT_TRUE(board.Harvest(16).empty());

  // Lowered: a map takes the one it holds, and its unmap releases it.
  sc::BackingService again(&memory, board, {.capacity = 64, .reserved = 16, .batch = 8}, Pool(8));
  Lane lane(again, board);
  ASSERT_EQ(again.Preallocate(1), 1U);
  again.ManageReserve(0);
  EXPECT_EQ(again.DrainReserve(0), 1U);  // no lane running: released here
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kMap, place, 0));
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kUnmap, place, 0));
  EXPECT_EQ(again.ReserveAvailable(), 0U);
  again.RestoreReserve();
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kMap, place, 0));
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kUnmap, place, 0));
  EXPECT_EQ(again.ReserveAvailable(), 1U);  // restored: kept again
  again.Close();
  again.Run();
  EXPECT_TRUE(again.ReleaseReserve());
  EXPECT_TRUE(service.ReleaseReserve());
  EXPECT_EQ(memory.backings(), 0U);
  ASSERT_TRUE(memory.Free(place).has_value());
}

// A drain that keeps some handles (pressure from outside) keeps the pool
// from growing back until restored: a load taking one leaves room under the
// lowered ceiling, but the pool never refills it with a create; only an
// unmap's backing may come back into it, which adds no physical memory.
TEST(BackingServicePool, ADrainedPoolCreatesNothingUntilRestored) {
  pr::fake::FakeDeviceMemory memory(2_MiB, 64_MiB);
  const auto place = memory.Reserve(Bytes(2 * kExtent)).value();
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(64, wake);
  sc::BackingService service(&memory, board, {.capacity = 64, .reserved = 16, .batch = 8}, Pool(8));
  Lane lane(service, board);
  ASSERT_EQ(service.Preallocate(4), 4U);
  service.ManageReserve(0);
  EXPECT_EQ(service.DrainReserve(2), 2U);  // no lane running: released here
  EXPECT_EQ(service.ReserveAvailable(), 2U);

  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kMap, place, 0));
  EXPECT_EQ(service.ReserveAvailable(), 1U);
  service.Rebalance(Bytes(16 * kExtent), 0);  // headroom to spare
  while (service.Turn()) {
  }
  EXPECT_EQ(memory.created_backings(), 4U);  // no refill while drained
  EXPECT_EQ(service.ReserveAvailable(), 1U);
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kUnmap, place, 0));
  EXPECT_EQ(service.ReserveAvailable(), 2U);  // kept: back under the ceiling
  EXPECT_EQ(memory.released_backings(), 2U);
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kMap, place, 0));
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kMap, place, 1));
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kUnmap, place, 0));
  ASSERT_TRUE(lane.Run(sc::BackingWork::Kind::kUnmap, place, 1));
  EXPECT_EQ(service.ReserveAvailable(), 2U);  // never past the lowered ceiling
  EXPECT_EQ(memory.created_backings(), 4U);
  EXPECT_EQ(memory.backings(), 2U);

  service.RestoreReserve();
  service.Rebalance(Bytes(6 * kExtent), 0);
  while (service.Turn()) {
  }
  EXPECT_EQ(service.ReserveAvailable(), 6U);  // grows back within the headroom
  service.Close();
  service.Run();
  EXPECT_TRUE(service.ReleaseReserve());
  EXPECT_EQ(memory.backings(), 0U);
  ASSERT_TRUE(memory.Free(place).has_value());
}

// A provider whose creates wait, once armed, until the test opens them:
// a refill held in flight while a drain begins.
class GatedMemory final : public pr::DeviceMemory {
 public:
  explicit GatedMemory(pr::fake::FakeDeviceMemory& inner) : inner_(inner) {}
  void Arm() {
    std::lock_guard lock(mutex_);
    armed_ = true;
  }
  void WaitEntered() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return entered_; });
  }
  void Open() {
    {
      std::lock_guard lock(mutex_);
      armed_ = false;
    }
    cv_.notify_all();
  }

  std::span<const pr::AllocationClass> Classes() const override { return inner_.Classes(); }
  Bytes Granularity() const override { return inner_.Granularity(); }
  Bytes ReservationAlignment() const override { return inner_.ReservationAlignment(); }
  std::expected<pr::ReservationId, pr::Failure> Reserve(Bytes size) override {
    return inner_.Reserve(size);
  }
  std::expected<pr::AddressRange, pr::Failure> RangeOf(pr::ReservationId r) const override {
    return inner_.RangeOf(r);
  }
  std::expected<void, pr::Failure> Free(pr::ReservationId r) override { return inner_.Free(r); }
  std::expected<pr::BackingId, pr::Failure> Create(std::size_t allocation_class,
                                                   Bytes size) override {
    {
      std::unique_lock lock(mutex_);
      if (armed_) {
        entered_ = true;
        cv_.notify_all();
        cv_.wait(lock, [&] { return !armed_; });
      }
    }
    return inner_.Create(allocation_class, size);
  }
  std::expected<void, pr::Failure> Release(pr::BackingId backing) override {
    return inner_.Release(backing);
  }
  std::expected<void, pr::Failure> Map(pr::ReservationId r, Bytes offset,
                                       pr::BackingId backing) override {
    return inner_.Map(r, offset, backing);
  }
  std::expected<void, pr::Failure> MapAlias(pr::ReservationId r, Bytes offset,
                                            pr::BackingId backing) override {
    return inner_.MapAlias(r, offset, backing);
  }
  std::expected<void, pr::Failure> MapAliases(pr::ReservationId r, Bytes offset,
                                              std::span<const pr::BackingId> backings,
                                              pr::Access access) override {
    return inner_.MapAliases(r, offset, backings, access);
  }
  std::expected<void, pr::Failure> SetAccess(pr::ReservationId r, Bytes offset, Bytes size,
                                             pr::Access access) override {
    return inner_.SetAccess(r, offset, size, access);
  }
  std::expected<void, pr::Failure> Unmap(pr::ReservationId r, Bytes offset, Bytes size) override {
    return inner_.Unmap(r, offset, size);
  }
  std::optional<pr::BackingId> MappedAt(pr::ReservationId r, Bytes offset) const override {
    return inner_.MappedAt(r, offset);
  }
  std::size_t Mappings(pr::BackingId backing) const override { return inner_.Mappings(backing); }
  std::optional<Bytes> SizeOf(pr::BackingId backing) const override {
    return inner_.SizeOf(backing);
  }

 private:
  pr::fake::FakeDeviceMemory& inner_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool armed_ = false;
  bool entered_ = false;
};

// Three pooled, a refill's create held in flight on the running lane, and
// a drain to two begun meanwhile (seen once the pool's target falls to its
// ceiling); then the create is let through.
struct InFlightDrain {
  pr::fake::FakeDeviceMemory fake{2_MiB, 64_MiB};
  GatedMemory memory{fake};
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board{64, wake};
  sc::BackingService service{&memory, board, {.capacity = 64, .reserved = 16, .batch = 8}, Pool(8)};
  std::thread worker;
  std::size_t released = 0;

  void Run(bool refuse_a_release) {
    ASSERT_EQ(service.Preallocate(3), 3U);
    service.ManageReserve(0);
    service.Starting();
    worker = std::thread([&] { service.Run(); });
    memory.Arm();
    service.Rebalance(Bytes(8 * kExtent), 0);  // grants refills: the lane creates
    memory.WaitEntered();
    if (refuse_a_release) fake.FailNext(pr::fake::Operation::kRelease, ProviderError::kFailed);
    std::thread drain([&] { released = service.DrainReserve(2); });
    while (service.ReserveTarget() != 2) std::this_thread::yield();  // drained
    memory.Open();
    drain.join();
  }
  void Stop() {
    service.Close();
    worker.join();
    EXPECT_TRUE(service.ReleaseReserve());
    EXPECT_EQ(fake.backings(), 0U);
  }
};

// The create in flight is not counted against the lowered ceiling (it is
// shed when it ends), so the drain keeps the two it was asked to, and it
// waits for that create: once it returns, the provider holds only them.
TEST(BackingServicePool, ADrainShedsACreateInFlightAndWaitsForIt) {
  InFlightDrain run;
  run.Run(false);
  EXPECT_EQ(run.released, 2U);  // one pooled, and the one created meanwhile
  EXPECT_EQ(run.service.ReserveAvailable(), 2U);
  EXPECT_EQ(run.fake.backings(), 2U);
  EXPECT_EQ(run.fake.created_backings(), 4U);
  run.Stop();
}

// A create in flight shed by a drain goes through the pool's release, so a
// refused release keeps it (released at teardown, never leaked), and the
// scheduler's next Rebalance after the lane's next command sheds again
// what the refusal left past the ceiling, even with its inputs unchanged.
TEST(BackingServicePool, ARefusedReleaseOfAShedCreateIsKeptAndShedAgain) {
  InFlightDrain run;
  run.Run(true);
  EXPECT_EQ(run.service.ReserveAvailable(), 3U);  // the refused one came back
  EXPECT_EQ(run.fake.backings(), 3U);
  run.service.Rebalance(Bytes(8 * kExtent), 0);  // refused: no shed before a command
  EXPECT_EQ(run.service.ReserveAvailable(), 3U);

  const auto operation = run.board.Open();  // a command that is not VMM work
  ASSERT_EQ(run.service.Submit(sc::DeviceCommand{.operation = operation, .work = sc::DeviceWork{}}),
            llmp::base::PushResult::kAccepted);
  bool seen = false;
  while (!seen) {
    for (const auto& o : run.board.Harvest(8)) seen = seen || o.operation == operation;
    if (!seen) std::this_thread::yield();
  }
  (void)run.board.Close(operation);
  run.service.Rebalance(Bytes(8 * kExtent), 0);  // the same inputs: shed again
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (run.fake.backings() != 2U && std::chrono::steady_clock::now() < give_up) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_EQ(run.service.ReserveAvailable(), 2U);
  EXPECT_EQ(run.fake.backings(), 2U);
  run.Stop();
}

// The pool's bookkeeping under every thread at once: the lane running,
// the scheduler's thread mapping and unmapping through it while it moves
// the headroom, and the driver draining and restoring. No handle is lost
// or released twice (every map and unmap succeeds, and the provider's
// backings are always what the pool and the mapped places hold once it
// settles), and the settled pool is within the last headroom.
TEST(BackingServicePool, ConcurrentPagingRebalancesAndDrainsLoseNoHandle) {
  constexpr std::uint64_t kPlaces = 8;
  pr::fake::FakeDeviceMemory memory(2_MiB, 128_MiB);
  const auto place = memory.Reserve(Bytes(kPlaces * kExtent)).value();
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(256, wake);
  sc::BackingService service(&memory, board, {.capacity = 64, .reserved = 16, .batch = 8},
                             Pool(24));
  ASSERT_EQ(service.Preallocate(12), 12U);
  service.ManageReserve(0);
  service.Starting();  // before its thread: a drain meanwhile waits for the lane
  std::thread worker([&] { service.Run(); });

  std::atomic<bool> paging = true;
  std::atomic<std::uint64_t> failures = 0;
  std::array<bool, kPlaces> mapped{};
  std::thread scheduler([&] {
    std::uint64_t seed = 12345;
    const auto next = [&seed] {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      return seed >> 33U;
    };
    for (int round = 0; round < 4000; ++round) {
      const std::uint64_t at = next() % kPlaces;
      const auto kind = mapped[at] ? sc::BackingWork::Kind::kUnmap : sc::BackingWork::Kind::kMap;
      const auto operation = board.Open();
      if (service.Submit(sc::DeviceCommand{.operation = operation,
                                           .work = sc::BackingWork{.kind = kind,
                                                                   .reservation = place,
                                                                   .offset = Bytes(at * kExtent),
                                                                   .size = Bytes(kExtent),
                                                                   .allocation_class = 0,
                                                                   .retain = false,
                                                                   .reuse = false}}) !=
          llmp::base::PushResult::kAccepted) {
        ++failures;
        (void)board.Close(operation);
        continue;
      }
      bool done = false;
      while (!done) {
        for (const auto& seen : board.Harvest(8)) {
          if (seen.operation != operation) continue;
          if (seen.acceptance == sc::Acceptance::kNotStarted) {
            done = true;  // refused: nothing changed
            ++failures;
          } else if (seen.terminal) {
            done = true;
            if (seen.terminal->outcome != sc::Outcome::kSucceeded) ++failures;
          }
        }
        service.Rebalance(Bytes((next() % 20) * kExtent), next() % 3);
        if (!done) std::this_thread::yield();
      }
      (void)board.Close(operation);
      mapped[at] = !mapped[at];
    }
    paging = false;
  });
  std::uint64_t drains = 0;
  while (paging) {
    (void)service.DrainReserve(drains % 5);
    service.RestoreReserve();
    ++drains;
    std::this_thread::yield();
  }
  scheduler.join();
  EXPECT_EQ(failures.load(), 0U);
  EXPECT_GT(drains, 0U);

  // Settled at a headroom of five: the pool sheds to it or grows to it.
  std::size_t held = 0;
  for (const bool at : mapped) held += at ? 1 : 0;
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool settled = false;
  while (!settled && std::chrono::steady_clock::now() < give_up) {
    service.Rebalance(Bytes(5 * kExtent), 0);
    settled = service.ReserveAvailable() == 5 && memory.backings() == held + 5;
    if (!settled) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_TRUE(settled) << service.ReserveAvailable() << " pooled, " << memory.backings()
                       << " backings, " << held << " mapped";
  service.Close();
  worker.join();
  EXPECT_TRUE(service.ReleaseReserve());
  EXPECT_EQ(memory.backings(), held);
}

// ---- the paged node's pool against its budget

class PagedNodePool : public ::testing::Test {
 protected:
  void Open(std::optional<en::NodePool> pool, std::uint64_t extents,
            std::chrono::milliseconds quiet = std::chrono::minutes(10)) {
    node_ = std::make_unique<en::PagedNode>(
        en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent, .quiet = quiet});
    ASSERT_TRUE(node_->Open());
    fixed_ = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    fixed_backings_ = node_->LiveBackings();
    budget_ = fixed_ + extents * kExtent;
    ASSERT_TRUE(node_->Start(Bytes(budget_), pool));
  }
  void TearDown() override {
    pr::fake::BeforePinnedAllocation(nullptr);
    if (node_ != nullptr) {
      Fake().Hook(pr::fake::Operation::kCreate, nullptr);
      Fake().Hook(pr::fake::Operation::kRelease, nullptr);
      EXPECT_TRUE(node_->TearDown({}));
      EXPECT_EQ(node_->LiveBackings(), 0U);
    }
  }
  std::uint64_t Occupancy() {
    std::uint64_t occupancy = 0;
    EXPECT_TRUE(node_->Call(
        [&]() -> en::Status {
          occupancy = node_->catalog().OccupancyOf(node_->domain()).Total().value();
          return {};
        },
        "reading the occupancy"));
    return occupancy;
  }
  // Invariant 5 with the pool counted once: what it holds beside the
  // occupancy within the budget. Waits (a few seconds at most) for the
  // scheduler's turns and the lane to settle.
  bool WithinBudget() {
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < give_up) {
      const std::uint64_t pooled = node_->ReserveAvailable() * kExtent;
      if (Occupancy() + pooled <= node_->budget().value() &&
          node_->LiveBackings() == fixed_backings_ + node_->ReserveAvailable()) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
  bool Holds(std::size_t handles) {
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < give_up) {
      (void)Occupancy();  // a scheduler turn
      if (node_->ReserveAvailable() == handles &&
          node_->LiveBackings() == fixed_backings_ + handles) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }

  pr::fake::FakeDeviceMemory& Fake() {
    return static_cast<pr::fake::FakeDeviceMemory&>(node_->memory());
  }
  // The pool's empty handles the provider holds now (no scheduler turn).
  std::uint64_t Pooled() { return node_->LiveBackings() - fixed_backings_; }

  std::unique_ptr<en::PagedNode> node_;
  std::uint64_t fixed_ = 0;
  std::uint64_t budget_ = 0;
  std::size_t fixed_backings_ = 0;
};

TEST_F(PagedNodePool, ADedicatedPoolFillsTheHeadroomAtStart) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 6);
  EXPECT_TRUE(node_->pool_shortfall().empty());
  EXPECT_EQ(node_->ReserveAvailable(), 6U);
  EXPECT_EQ(node_->ReserveTarget(), 6U);
  EXPECT_EQ(node_->LiveBackings(), fixed_backings_ + 6U);
  EXPECT_EQ(node_->backing_create_counts().startup_pool_creates, 6U);
  node_->Run();
  EXPECT_TRUE(WithinBudget());
}

TEST_F(PagedNodePool, OwnedRegionsRecycleTheDedicatedPoolAcrossCatalogTransactions) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 20);
  node_->Run();
  en::Mapped region;
  const auto created = node_->backing_create_counts().post_init_creates();
  const auto released = node_->ReleasedBackings();
  ASSERT_TRUE(node_->MapResident(region, "owned region", 10 * kExtent, pr::BackingKind::kDevice,
                                 llmp::catalog::MemoryClass::kScratch,
                                 llmp::catalog::Recovery::kPinned, 0));
  EXPECT_EQ(node_->ReserveAvailable(), 10U);
  EXPECT_EQ(node_->LiveBackings(), fixed_backings_ + 20U);
  EXPECT_EQ(node_->backing_create_counts().post_init_creates(), created);
  EXPECT_EQ(node_->ReleasedBackings(), released);
  EXPECT_TRUE(node_->Call(
      [&]() -> en::Status {
        EXPECT_FALSE(node_->scheduler().BeginRegionTransfer({}, node_->device_class(),
                                                            Bytes(kExtent), 1, true));
        return {};
      },
      "refusing another domain's pool transfer"));
  ASSERT_TRUE(node_->RetireMapped(region));
  EXPECT_TRUE(Holds(20));
  EXPECT_TRUE(WithinBudget());
  EXPECT_EQ(node_->backing_create_counts().post_init_creates(), created);
  EXPECT_EQ(node_->ReleasedBackings(), released);
}

// A2: charges outside the pool (plans, graphs, token and request memory,
// pinned staging) take budget the pool held: it gives that much back, so
// physical use never exceeds the budget as they grow, and grows back as
// they shrink.
TEST_F(PagedNodePool, ChargesOutsideThePoolShrinkItAndPhysicalUseStaysWithinTheBudget) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 6);
  node_->Run();
  const std::uint64_t released = node_->ReleasedBackings();
  std::uint64_t shortfall = 0;
  ASSERT_TRUE(node_->SetTokenCharge(2 * kExtent, &shortfall));
  ASSERT_TRUE(node_->SetRequestCharge(kExtent, &shortfall));
  EXPECT_TRUE(Holds(3));
  EXPECT_TRUE(WithinBudget());
  EXPECT_EQ(node_->ReleasedBackings(), released + 3);
  EXPECT_EQ(Occupancy(), fixed_ + 3 * kExtent);

  // Given back: the pool refills lazily, within the headroom again.
  ASSERT_TRUE(node_->SetTokenCharge(0, &shortfall));
  EXPECT_TRUE(Holds(5));
  EXPECT_TRUE(WithinBudget());
  ASSERT_TRUE(node_->SetRequestCharge(0, &shortfall));
  EXPECT_TRUE(Holds(6));
}

// G3: a charge outside the pool returns only once the pool's handles it
// displaced are released, so the memory its caller allocates next (host
// payments, pinned staging) never sits beside them: physical use is within
// the budget at that allocation, not only after the lane's next turn. In
// dedicated mode the pool fills the budget's headroom, and gpt-oss-120b's
// 6,144-row scoring chunk (several GB of pinned outputs and host results)
// exhausted the host before the lane shed, and the OOM killer ended the
// runtime. The provider's live backings are read first, before the
// occupancy's Call gives the scheduler and the lane another turn.
TEST_F(PagedNodePool, AChargeOutsideThePoolReleasesTheHandlesItDisplacesBeforeItReturns) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 12);
  node_->SetHostFloor(0);  // every host byte charged (the runtime sets its plan floor)
  node_->Run();
  const auto within_now = [&] {
    const std::uint64_t pooled = node_->LiveBackings() - fixed_backings_;
    return Occupancy() + (pooled * kExtent) <= node_->budget().value();
  };
  ASSERT_TRUE(within_now());
  const std::uint64_t before = Occupancy();
  std::uint64_t shortfall = 0;
  ASSERT_TRUE(node_->SetTokenCharge(2 * kExtent, &shortfall));
  EXPECT_TRUE(within_now());
  ASSERT_TRUE(node_->SetRequestCharge(kExtent, &shortfall));
  EXPECT_TRUE(within_now());
  ASSERT_TRUE(node_->ChargeHost(3 * kExtent, false));
  EXPECT_TRUE(within_now());
  // At the allocation itself (S3), not only once Pinned returns: the
  // handles the staging displaced are already gone when the provider
  // allocates it, and its charge is already booked.
  std::vector<llmp::catalog::ExtentId> staging;
  std::optional<std::uint64_t> pooled_at_allocation;
  pr::fake::BeforePinnedAllocation(
      [&](std::size_t) {  // the most at any pinned allocation in the call
        pooled_at_allocation = std::max<std::uint64_t>(pooled_at_allocation.value_or(0),
                                                       node_->LiveBackings() - fixed_backings_);
      });
  const std::uint64_t charged_before = Occupancy();
  auto pinned = node_->Pinned(3 * kExtent, 0, staging);
  pr::fake::BeforePinnedAllocation(nullptr);
  ASSERT_TRUE(pinned) << pinned.error();
  ASSERT_TRUE(pooled_at_allocation.has_value());
  EXPECT_LE(charged_before + (3 * kExtent) + (*pooled_at_allocation * kExtent),
            node_->budget().value());
  EXPECT_TRUE(within_now());
  EXPECT_EQ(staging.size(), 1U);
  const std::uint64_t charged = Occupancy();
  EXPECT_GE(charged, before + 9 * kExtent);
  const std::uint64_t left = node_->budget().value() - charged;
  EXPECT_TRUE(Holds(left / kExtent));
  // Past the budget's headroom, pinned staging is refused before anything
  // is allocated or charged, and the pool keeps what it holds.
  bool over = false;
  EXPECT_FALSE(node_->Pinned(left + kExtent, 0, staging, &over));
  EXPECT_TRUE(over);
  EXPECT_EQ(staging.size(), 1U);
  EXPECT_EQ(Occupancy(), charged);
  EXPECT_TRUE(WithinBudget());
  node_->UnchargeHost(3 * kExtent);
  ASSERT_TRUE(node_->SetTokenCharge(0, &shortfall));
  ASSERT_TRUE(node_->SetRequestCharge(0, &shortfall));
  EXPECT_TRUE(Holds((left / kExtent) + 6));  // the pool grows back, lazily, within the headroom
  EXPECT_TRUE(WithinBudget());
}

// G7: the pool's refills stop `refill_gap` short of the headroom, so a
// transient charge within that gap (a decode step's host payments) neither
// sheds a handle nor, once returned, makes the lane create one: no
// release-and-create churn beside the step. A charge past the gap still
// sheds what it displaces at once (G3), and the pool regrows only to the
// gap's edge. Without the gap every cycle below releases and creates.
TEST_F(PagedNodePool, TransientChargesWithinTheRefillGapCauseNoChurn) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true, .refill_gap = Bytes(4 * kExtent)},
       12);
  node_->Run();
  std::uint64_t shortfall = 0;
  // The first charge sheds what it displaces from the full pool; returned,
  // the pool regrows no further than the gap's edge (it holds more).
  ASSERT_TRUE(node_->SetTokenCharge(2 * kExtent, &shortfall));
  EXPECT_TRUE(Holds(10));
  ASSERT_TRUE(node_->SetTokenCharge(0, &shortfall));
  const auto settle = [&] {
    for (int i = 0; i < 20; ++i) {
      (void)Occupancy();  // scheduler turns, each a Rebalance
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  };
  settle();
  EXPECT_TRUE(Holds(10));
  const auto created = node_->backing_create_counts().post_init_creates();
  const auto released = node_->ReleasedBackings();
  const auto churn = node_->pool_churn();
  for (int cycle = 0; cycle < 4; ++cycle) {
    ASSERT_TRUE(node_->SetTokenCharge(2 * kExtent, &shortfall));
    EXPECT_TRUE(WithinBudget());
    ASSERT_TRUE(node_->SetTokenCharge(0, &shortfall));
    settle();
  }
  EXPECT_EQ(node_->backing_create_counts().post_init_creates(), created);
  EXPECT_EQ(node_->ReleasedBackings(), released);
  EXPECT_EQ(node_->pool_churn().refills, churn.refills);
  EXPECT_EQ(node_->pool_churn().sheds, churn.sheds);
  // Past the gap: shed at once, then regrown to the gap's edge (8), not
  // to the headroom (12).
  ASSERT_TRUE(node_->SetTokenCharge(6 * kExtent, &shortfall));
  EXPECT_LE(Occupancy() + (Pooled() * kExtent), node_->budget().value());
  EXPECT_TRUE(Holds(6));
  ASSERT_TRUE(node_->SetTokenCharge(0, &shortfall));
  EXPECT_TRUE(Holds(8));
  settle();
  EXPECT_TRUE(Holds(8));
  EXPECT_TRUE(WithinBudget());
}

// G8: when total_device_ceiling caps refills to `max(0, cap - resident_device)`,
// taking handles from the pool for a model load does not trigger redundant
// post-load refills even when budget headroom is much larger. After a drain
// and restore, the pool regrows only up to the remaining device demand.
TEST_F(PagedNodePool, TotalDeviceCeilingStopsRedundantPostLoadRefills) {
  Open(en::NodePool{.ceiling = Bytes(8 * kExtent),
                    .fill = true,
                    .refill_gap = Bytes(kExtent),
                    .total_device_ceiling = Bytes(8 * kExtent)},
       20);
  ASSERT_EQ(node_->ReserveAvailable(), 8U);
  node_->Run();
  en::Mapped weights;
  ASSERT_TRUE(node_->MapResident(weights, "weights", 6 * kExtent, pr::BackingKind::kDevice,
                                 llmp::catalog::MemoryClass::kWeights,
                                 llmp::catalog::Recovery::kPinned, 1));
  const auto settle = [&] {
    for (int i = 0; i < 20; ++i) {
      (void)Occupancy();
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  };
  settle();
  // 6 resident + 2 pooled = 8 == total_device_ceiling: zero redundant refills
  // despite 14 extents of budget headroom.
  EXPECT_EQ(node_->ReserveAvailable(), 2U);
  EXPECT_EQ(node_->LiveBackings(), fixed_backings_ + 8U);
  EXPECT_EQ(node_->pool_churn().refills, 0U);
  EXPECT_LE(Occupancy() + (node_->ReserveAvailable() * kExtent), node_->budget().value());

  // Drain the pool and restore: it regrows only to the remaining demand (2),
  // not to ceiling (8) or headroom - gap (13).
  EXPECT_EQ(node_->DrainPool(0), 2U);
  EXPECT_EQ(node_->ReserveAvailable(), 0U);
  node_->RestorePool();
  const auto wait_reserve = [&](std::size_t want) {
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < give_up) {
      (void)Occupancy();
      if (node_->ReserveAvailable() == want) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return node_->ReserveAvailable() == want;
  };
  EXPECT_TRUE(wait_reserve(2U));
  settle();
  EXPECT_EQ(node_->ReserveAvailable(), 2U);
  EXPECT_EQ(node_->pool_churn().refills, 2U);
  EXPECT_LE(Occupancy() + (node_->ReserveAvailable() * kExtent), node_->budget().value());
  ASSERT_TRUE(node_->RetireMapped(weights));
  // Retiring returns the 6 handles to the pool (2 + 6 = 8), with no creates.
  EXPECT_TRUE(Holds(8));
  EXPECT_EQ(node_->pool_churn().refills, 2U);
}

// G8: batched regrowth on the running backing lane fills large grants cleanly
// and respects lowered headroom mid-batch without exceeding the budget.
TEST(HandleReserveBatch, BatchedRefillRespectsLoweredHeadroomAndReturnsUnusedGrant) {
  sc::HandleReserve reserve(
      {.allocation_class = 0, .size = Bytes(kExtent), .count = 32, .refill_batch = 16});
  for (std::uint32_t i = 0; i < 4; ++i) reserve.KeepUnchecked(pr::BackingId(i, 1));
  reserve.Manage(0);
  ASSERT_TRUE(reserve.Rebalance(12, 0));  // grants 8
  EXPECT_EQ(reserve.BeginRefillBatch(16), 8U);
  // First create is in flight (in_flight=1, kept=4 -> 5 <= 12). Lowering
  // headroom to 10 leaves room for 6 creates total, not 8, and sheds nothing.
  (void)reserve.Rebalance(10, 0);
  const auto mark = reserve.Mark();
  EXPECT_TRUE(reserve.Settled(mark));  // non-shedding charge does not wait!
  std::vector<pr::BackingId> made;
  made.push_back(pr::BackingId(100, 1));  // create #0
  for (std::size_t i = 1; i < 8; ++i) {
    if (!reserve.AdvanceBatchCreate()) break;
    made.push_back(pr::BackingId(static_cast<std::uint32_t>(100 + i), 1));
  }
  EXPECT_EQ(made.size(), 6U);  // stopped at lowered headroom (4 + 6 == 10)
  EXPECT_TRUE(reserve.EndRefillBatch(made, 8U - made.size(), false, false));
  EXPECT_EQ(reserve.size(), 10U);
  EXPECT_EQ(reserve.shedding(), 0U);
  EXPECT_EQ(reserve.target(), 10U);  // unused 2 slots did NOT resurrect stale grant
}

// G8: yielding early from a refill batch while headroom is unchanged returns
// the unused slots to the grant so the remaining handles can still be refilled.
TEST(HandleReserveBatch, BatchedRefillReturnsUnusedGrantWhenYieldingEarly) {
  sc::HandleReserve reserve(
      {.allocation_class = 0, .size = Bytes(kExtent), .count = 32, .refill_batch = 16});
  reserve.Manage(0);
  ASSERT_TRUE(reserve.Rebalance(10, 0));  // grants 10
  EXPECT_EQ(reserve.BeginRefillBatch(16), 10U);
  // Create 3 handles, then yield early (7 unused) without headroom dropping.
  std::vector<pr::BackingId> made;
  made.push_back(pr::BackingId(1, 1));
  ASSERT_TRUE(reserve.AdvanceBatchCreate());
  made.push_back(pr::BackingId(2, 1));
  ASSERT_TRUE(reserve.AdvanceBatchCreate());
  made.push_back(pr::BackingId(3, 1));
  EXPECT_TRUE(reserve.EndRefillBatch(made, 7U, false, false));
  EXPECT_EQ(reserve.size(), 3U);
  EXPECT_EQ(reserve.target(), 10U);  // unused 7 returned to grant (target_grant > 0)
  EXPECT_EQ(reserve.BeginRefillBatch(16), 7U);
  EXPECT_FALSE(reserve.EndRefillBatch({}, 7U, false, false));
  EXPECT_EQ(reserve.settling(), 0U);
}

// G8: a mid-batch create failure (known or unknown) keeps the handles created
// before the failure, accounts for `unused = claimed - attempted`, and clamps
// the managed ceiling (or counts lost backing) cleanly.
TEST(HandleReserveBatch, BatchedRefillMidBatchFailureKeepsCreatedAndClampsCeiling) {
  for (const bool unknown : {false, true}) {
    SCOPED_TRACE(unknown);
    sc::HandleReserve reserve(
        {.allocation_class = 0, .size = Bytes(kExtent), .count = 16, .refill_batch = 8});
    reserve.Manage(0);
    ASSERT_TRUE(reserve.Rebalance(10, 0));  // grants 10
    ASSERT_EQ(reserve.BeginRefillBatch(8), 8U);
    // 3 succeeded, 4th failed (`attempted = 4`, `unused = 4`).
    std::vector<pr::BackingId> made;
    made.push_back(pr::BackingId(10, 1));
    ASSERT_TRUE(reserve.AdvanceBatchCreate());
    made.push_back(pr::BackingId(11, 1));
    ASSERT_TRUE(reserve.AdvanceBatchCreate());
    made.push_back(pr::BackingId(12, 1));
    ASSERT_TRUE(reserve.AdvanceBatchCreate());
    EXPECT_TRUE(reserve.EndRefillBatch(made, 4U, unknown, !unknown));
    EXPECT_EQ(reserve.size(), 3U);
    EXPECT_EQ(reserve.settling(), 0U);
    if (!unknown) {
      // Known failure clamped managed ceiling to 3 and zeroed grant.
      EXPECT_EQ(reserve.target(), 3U);
      EXPECT_EQ(reserve.BeginRefillBatch(8), 0U);
    } else {
      // Unknown failure counted 1 lost handle and did not return unused grant.
      EXPECT_EQ(reserve.target(), 6U);  // 3 kept + 1 lost + 2 remaining unbatched grant
    }
  }
}

// G8: live BackingService::Run() batch preemption: when a command is queued
// while create #0 of a refill batch is in flight, the lane stops the batch
// after that single create, executes the command, and then resumes refilling
// the returned unused grant up to the full headroom.
TEST(BackingServicePool, RunningLaneBatchedRefillPreemptsOnQueuedCommandAndResumes) {
  pr::fake::FakeDeviceMemory fake(2_MiB, 64_MiB);
  GatedMemory memory(fake);
  llmp::base::WakeFlag wake;
  sc::CompletionBoard board(64, wake);
  sc::BackingService service(
      &memory, board, {.capacity = 64, .reserved = 16, .batch = 8},
      sc::ReserveSettings{
          .allocation_class = 0, .size = Bytes(kExtent), .count = 16, .refill_batch = 16});
  service.ManageReserve(0);
  service.Starting();
  std::thread worker([&] { service.Run(); });

  memory.Arm();
  service.Rebalance(Bytes(10 * kExtent), 0);  // starts a batch of 10; create #0 blocks
  memory.WaitEntered();

  // Queue a command while create #0 is in flight: the batch must stop after
  // create #0 (not after all 10) so the command runs immediately.
  const auto op = board.Open();
  ASSERT_EQ(service.Submit(sc::DeviceCommand{.operation = op, .work = sc::DeviceWork{}}),
            llmp::base::PushResult::kAccepted);
  memory.Open();

  bool command_done = false;
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!command_done && std::chrono::steady_clock::now() < give_up) {
    for (const auto& seen : board.Harvest(8)) {
      if (seen.operation == op) command_done = true;
    }
    if (!command_done) std::this_thread::yield();
  }
  ASSERT_TRUE(command_done);
  (void)board.Close(op);

  // Unused grant was returned, so the lane finishes refilling all 10 handles.
  while (service.ReserveAvailable() != 10U && std::chrono::steady_clock::now() < give_up) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_EQ(service.ReserveAvailable(), 10U);
  EXPECT_EQ(fake.created_backings(), 10U);

  service.Close();
  worker.join();
  EXPECT_TRUE(service.ReleaseReserve());
  EXPECT_EQ(fake.backings(), 0U);
}

namespace {
// Holds a provider call (a hook on the lane's thread) until opened.
class Gate {
 public:
  void Enter() {
    std::unique_lock lock(mutex_);
    ++entered_;
    cv_.notify_all();
    cv_.wait(lock, [&] { return open_; });
  }
  bool WaitEntered(std::chrono::milliseconds most) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, most, [&] { return entered_ != 0; });
  }
  void Open() {
    std::lock_guard lock(mutex_);
    open_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  int entered_ = 0;
  bool open_ = false;
};
}  // namespace

// G3's B1: a charge waits for the sheds it caused, never for the pool
// regrowing within its headroom. Regrowth here is a create held at the
// provider: a charge that sheds nothing returns while that create is still
// in flight (the old wait, for the pool to settle, blocked until it ended).
TEST_F(PagedNodePool, AChargeDoesNotWaitForThePoolRegrowingWithinItsHeadroom) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 12);
  node_->SetHostFloor(0);
  node_->Run();
  std::uint64_t shortfall = 0;
  ASSERT_TRUE(node_->SetTokenCharge(8 * kExtent, &shortfall));
  ASSERT_TRUE(Holds(4));
  Gate gate;
  Fake().Hook(pr::fake::Operation::kCreate, [&] { gate.Enter(); });
  ASSERT_TRUE(node_->SetTokenCharge(0, &shortfall));  // the next turn grants 8 creates
  (void)Occupancy();                                  // that turn
  ASSERT_TRUE(gate.WaitEntered(std::chrono::seconds(5)));
  std::atomic<bool> done = false;
  bool fits = false;
  std::thread charge([&] {
    std::uint64_t missing = 0;
    fits = node_->SetRequestCharge(kExtent, &missing);
    done = true;
  });
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!done && std::chrono::steady_clock::now() < give_up)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const bool returned_during_regrowth = done;
  gate.Open();
  Fake().Hook(pr::fake::Operation::kCreate, nullptr);
  charge.join();
  EXPECT_TRUE(returned_during_regrowth);
  EXPECT_TRUE(fits);
  EXPECT_TRUE(Holds(11));  // the regrowth ends within the smaller headroom
  EXPECT_TRUE(WithinBudget());
  EXPECT_GE(node_->shed_wait_counts().calls, 1U);
}

// A create in flight while the pool keeps nothing, then a charge that
// leaves no headroom: the create is shed when it lands (EndRefill), and
// the charge returns only once it is released.
TEST_F(PagedNodePool, AChargeWaitsForACreateInFlightPastItsHeadroom) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 12);
  node_->SetHostFloor(0);
  node_->Run();
  std::uint64_t shortfall = 0;
  ASSERT_TRUE(node_->SetTokenCharge(12 * kExtent, &shortfall));
  ASSERT_TRUE(Holds(0));
  Gate gate;
  Fake().Hook(pr::fake::Operation::kCreate, [&] { gate.Enter(); });
  ASSERT_TRUE(node_->SetTokenCharge(11 * kExtent, &shortfall));  // a grant of one
  (void)Occupancy();
  ASSERT_TRUE(gate.WaitEntered(std::chrono::seconds(5)));
  std::atomic<bool> done = false;
  bool fits = false;
  std::uint64_t pooled_at_return = ~std::uint64_t{0};
  std::thread charge([&] {
    std::uint64_t missing = 0;
    fits = node_->SetRequestCharge(kExtent, &missing);
    pooled_at_return = Pooled();
    done = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_FALSE(done);  // the create it displaced is still in flight
  gate.Open();
  Fake().Hook(pr::fake::Operation::kCreate, nullptr);
  charge.join();
  EXPECT_TRUE(fits);
  EXPECT_EQ(pooled_at_return, 0U);
  EXPECT_GE(node_->shed_wait_counts().blocked, 1U);
  EXPECT_TRUE(WithinBudget());
}

// Flake2: the shed a charge's Rebalance posts wakes the lane, which may
// refuse its release before the charging thread takes its mark. The mark
// still counts that refusal as since its shed, so the charge is refused
// (the timing AChargeWhoseShedIsRefusedIsRefusedItself met only under
// load, here in order on one thread); a release that succeeded first fits.
TEST(HandleReserveMark, ARefusalBeforeTheMarkOfItsShedStillDoesNotFit) {
  for (const bool refuse : {true, false}) {
    sc::HandleReserve reserve({.allocation_class = 0, .size = Bytes(kExtent), .count = 12});
    for (std::uint32_t i = 0; i < 12; ++i) reserve.KeepUnchecked(pr::BackingId(i, 1));
    reserve.Manage(0);
    ASSERT_TRUE(reserve.Rebalance(10, 0));  // the charge's: sheds two
    const std::vector<pr::BackingId> shed = reserve.TakeShed();
    ASSERT_EQ(shed.size(), 2U);
    if (refuse) {
      reserve.Shed(0, shed, 0);
    } else {
      reserve.Shed(shed.size(), {}, 0);
    }
    const auto mark = reserve.Mark();  // only now, on the charging thread
    EXPECT_TRUE(reserve.Settled(mark));
    std::size_t excess = 0;
    EXPECT_EQ(reserve.Fits(mark, &excess), !refuse);
    if (refuse) EXPECT_EQ(excess, 2U);
  }
}

// G3's S2: a release the provider refuses leaves the handle in the pool, so
// the charge that displaced it is refused cleanly (its catalog charge
// returned, a shortfall reported, nothing allocated) instead of letting
// memory be allocated beside it.
TEST_F(PagedNodePool, AChargeWhoseShedIsRefusedIsRefusedItself) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 12);
  node_->SetHostFloor(0);
  node_->Run();
  ASSERT_TRUE(Holds(12));
  const std::uint64_t before = Occupancy();
  Fake().FailNext(pr::fake::Operation::kRelease, ProviderError::kFailed);
  std::uint64_t shortfall = 0;
  EXPECT_FALSE(node_->SetRequestCharge(2 * kExtent, &shortfall));
  EXPECT_GE(shortfall, kExtent);
  EXPECT_EQ(Occupancy(), before);
  EXPECT_EQ(node_->shed_wait_counts().refused, 1U);
  EXPECT_TRUE(WithinBudget());
  // Pinned staging the same way: refused before anything is allocated.
  ASSERT_TRUE(Holds(12));
  // The refusal stands until the lane's next command: the charge's
  // Rebalance skips the shed, and the pool is past the headroom at once.
  int allocations = 0;
  pr::fake::BeforePinnedAllocation([&](std::size_t) { ++allocations; });
  std::vector<llmp::catalog::ExtentId> staging;
  bool over = false;
  EXPECT_FALSE(node_->Pinned(2 * kExtent, 0, staging, &over));
  pr::fake::BeforePinnedAllocation(nullptr);
  EXPECT_TRUE(over);
  EXPECT_EQ(allocations, 0);
  EXPECT_TRUE(staging.empty());
  EXPECT_EQ(Occupancy(), before);
  EXPECT_EQ(node_->shed_wait_counts().refused, 2U);
  EXPECT_TRUE(WithinBudget());
}

// A forced charge past the budget (a required host payment) sheds the
// whole pool and returns only once every handle is released.
TEST_F(PagedNodePool, AForcedChargePastTheBudgetReleasesTheWholePoolFirst) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 12);
  node_->SetHostFloor(0);
  node_->Run();
  ASSERT_TRUE(Holds(12));
  ASSERT_TRUE(node_->ChargeHost(20 * kExtent, true));
  EXPECT_EQ(Pooled(), 0U);
  EXPECT_EQ(node_->host_overcharges(), 1U);
  node_->UnchargeHost(20 * kExtent);
  EXPECT_TRUE(WithinBudget());
}

// Inline lanes (no lane threads): the charge's own thread releases what it shed.
TEST_F(PagedNodePool, InlineLanesReleaseTheShedOnTheChargingThread) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 12);
  node_->SetHostFloor(0);
  ASSERT_EQ(Pooled(), 12U);
  std::uint64_t shortfall = 0;
  ASSERT_TRUE(node_->SetRequestCharge(3 * kExtent, &shortfall));
  EXPECT_LE(Pooled(), 9U);
}

// G3's N4: a lane hung in a provider release never settles the shed; the
// node's patience cancels the wait and the charge is refused (a hang the
// runtime's ladder then recovers), instead of hanging the driver.
TEST_F(PagedNodePool, AChargeWhoseShedHangsIsCancelledByThePatience) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 12,
       std::chrono::milliseconds(300));
  node_->SetHostFloor(0);
  node_->Run();
  ASSERT_TRUE(Holds(12));
  Gate gate;
  Fake().Hook(pr::fake::Operation::kRelease, [&] { gate.Enter(); });
  std::uint64_t shortfall = 0;
  const auto began = std::chrono::steady_clock::now();
  const bool fits = node_->SetRequestCharge(2 * kExtent, &shortfall);
  const auto waited = std::chrono::steady_clock::now() - began;
  gate.Open();
  Fake().Hook(pr::fake::Operation::kRelease, nullptr);
  EXPECT_FALSE(fits);
  EXPECT_GE(waited, std::chrono::milliseconds(300));
  EXPECT_LT(waited, std::chrono::seconds(10));
  EXPECT_TRUE(node_->TakeHangCancelled());
  EXPECT_EQ(node_->shed_wait_counts().refused, 1U);
  EXPECT_TRUE(WithinBudget());
}

// A lower budget sheds the pool too; the budget never drops below what
// the domain's extents hold (D-050).
TEST_F(PagedNodePool, ALowerBudgetShedsThePoolAndStopsAtTheClaims) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 6);
  node_->Run();
  const auto lowered = node_->SetBudget(Bytes(fixed_ + 2 * kExtent));
  ASSERT_TRUE(lowered);
  EXPECT_EQ(lowered->value(), fixed_ + 2 * kExtent);
  EXPECT_TRUE(Holds(2));
  EXPECT_TRUE(WithinBudget());
  // Below the pinned fixed memory: clamped to it.
  const auto clamped = node_->SetBudget(Bytes(fixed_ / 2));
  ASSERT_TRUE(clamped);
  EXPECT_EQ(clamped->value(), fixed_);
  EXPECT_EQ(node_->budget().value(), fixed_);
  EXPECT_TRUE(Holds(0));
  ASSERT_TRUE(node_->SetBudget(Bytes(budget_)));
  EXPECT_TRUE(Holds(6));
}

// A3: the release route and pressure from outside free physical memory in
// dedicated mode: the drain releases the pool's handles to the system, and
// the pool stays empty until restored.
TEST_F(PagedNodePool, TheDrainReleasesThePoolUntilRestored) {
  Open(en::NodePool{.ceiling = Bytes(64 * kExtent), .fill = true}, 6);
  node_->Run();
  const std::uint64_t released = node_->ReleasedBackings();
  EXPECT_EQ(node_->DrainPool(4), 2U);
  EXPECT_EQ(node_->ReserveAvailable(), 4U);
  EXPECT_EQ(node_->DrainPool(0), 4U);
  EXPECT_EQ(node_->ReleasedBackings(), released + 6);
  EXPECT_EQ(node_->LiveBackings(), fixed_backings_);
  EXPECT_TRUE(Holds(0));  // the scheduler's turns do not refill it
  node_->RestorePool();
  EXPECT_TRUE(Holds(6));
  EXPECT_TRUE(WithinBudget());
}

TEST_F(PagedNodePool, SharedModeKeepsNoPool) {
  Open(std::nullopt, 6);
  EXPECT_EQ(node_->ReserveAvailable(), 0U);
  EXPECT_EQ(node_->ReserveTarget(), 0U);
  EXPECT_EQ(node_->LiveBackings(), fixed_backings_);
  EXPECT_EQ(node_->DrainPool(0), 0U);
  node_->Run();
  EXPECT_TRUE(Holds(0));
}

// A device short of memory starts the node with a smaller pool.
TEST_F(PagedNodePool, APoolTheDeviceCannotFillStartsSmaller) {
  pr::fake::ConfigureFakeDevice({.capacity = Bytes(64 * kExtent)});
  struct Restore {
    ~Restore() { pr::fake::ConfigureFakeDevice({}); }
  } restore;
  node_ = std::make_unique<en::PagedNode>(
      en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  fixed_ = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  fixed_backings_ = node_->LiveBackings();
  const std::size_t room = 64 - fixed_backings_;
  budget_ = fixed_ + (room + 16) * kExtent;
  ASSERT_TRUE(node_->Start(Bytes(budget_), en::NodePool{.ceiling = Bytes(1024 * kExtent)}));
  EXPECT_FALSE(node_->pool_shortfall().empty());
  EXPECT_EQ(node_->ReserveAvailable(), room);
}

TEST(PagedNodeModes, TheBudgetBeforeRunIsAppliedAtOnce) {
  en::PagedNode node(en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  const Bytes original(fixed + 10 * kExtent);
  ASSERT_TRUE(node.Start(original));
  EXPECT_EQ(node.budget(), original);
  const Bytes trimmed(fixed + 4 * kExtent);
  EXPECT_EQ(node.SetBudget(trimmed).value_or(Bytes()), trimmed);
  EXPECT_EQ(node.budget(), trimmed);
  EXPECT_EQ(node.SetBudget(original).value_or(Bytes()), original);
  EXPECT_EQ(node.budget(), original);
  EXPECT_TRUE(node.TearDown({}));
}

TEST(PagedNodeModes, TransferLedgerIsPaidInFixedMetadataBeforeEitherMemoryModeStarts) {
  for (const bool dedicated : {false, true}) {
    SCOPED_TRACE(dedicated);
    en::PagedNode node(en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent});
    ASSERT_TRUE(node.Open());
    const auto metadata =
        en::ExecutionMetadataAllowance::OverheadBytes() + sc::HandleReserve::MetadataBytes();
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    EXPECT_EQ(fixed, node.zone().bytes + metadata);
    ASSERT_TRUE(node.Start(
        Bytes(fixed + 4 * kExtent),
        dedicated ? std::optional(en::NodePool{.ceiling = Bytes(4 * kExtent), .fill = true})
                  : std::nullopt));
    EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), fixed);
    EXPECT_EQ(node.ReserveAvailable(), dedicated ? 4U : 0U);
    EXPECT_TRUE(node.TearDown({}));
  }
}

// ---- the runtime's policy

TEST(MemoryPolicy, TheDeviceChoosesUnlessConfigured) {
  llmp::config::MemoryConfig memory;
  const auto unified = rt::ChooseMemoryPolicy(memory, true);
  EXPECT_EQ(unified.mode, llmp::config::MemoryMode::kDedicated);
  EXPECT_FALSE(unified.configured);
  EXPECT_TRUE(unified.pool);
  EXPECT_FALSE(unified.pageable_workspace);
  EXPECT_FALSE(unified.idle_release);
  EXPECT_FALSE(unified.shrink_budget);

  const auto discrete = rt::ChooseMemoryPolicy(memory, false);
  EXPECT_EQ(discrete.mode, llmp::config::MemoryMode::kShared);
  EXPECT_FALSE(discrete.pool);
  EXPECT_TRUE(discrete.pageable_workspace);
  EXPECT_TRUE(discrete.idle_release);
  EXPECT_TRUE(discrete.shrink_budget);
  EXPECT_TRUE(discrete.release_under_pressure);

  memory.mode = {llmp::config::MemoryMode::kDedicated, true};
  const auto configured = rt::ChooseMemoryPolicy(memory, false);
  EXPECT_EQ(configured.mode, llmp::config::MemoryMode::kDedicated);
  EXPECT_TRUE(configured.configured);
  EXPECT_TRUE(configured.pool);

  memory.mode = {llmp::config::MemoryMode::kShared, true};
  memory.idle_release_seconds = {0, true};
  const auto shared = rt::ChooseMemoryPolicy(memory, true);
  EXPECT_EQ(shared.mode, llmp::config::MemoryMode::kShared);
  EXPECT_FALSE(shared.idle_release);  // 0 disables it
}

TEST(MemoryPolicy, TheHeadroomOnAUnifiedDeviceIsTheHostsAlone) {
  const auto headroom = rt::BudgetHeadroom(
      {.host_available = 100 * kExtent + 5, .host_reserve = 10 * kExtent, .extent = kExtent});
  ASSERT_TRUE(headroom.has_value());
  EXPECT_EQ(*headroom, 90 * kExtent);  // whole extents
  EXPECT_EQ(
      rt::BudgetHeadroom({.host_available = 4 * kExtent, .host_reserve = 10 * kExtent}).value_or(1),
      0U);
  EXPECT_FALSE(rt::BudgetHeadroom({}).has_value());  // nothing known
}

// A5: on a discrete device the budget is sized from the device's free
// memory, not the host's MemAvailable (the fake device reports a small one).
TEST(MemoryPolicy, ADiscreteDevicesBudgetIsSizedFromItsFreeMemory) {
  pr::fake::ConfigureFakeDevice({.capacity = Bytes(std::uint64_t{12} << 30U),
                                 .unified = false,
                                 .free = Bytes(std::uint64_t{6} << 30U)});
  struct Restore {
    ~Restore() { pr::fake::ConfigureFakeDevice({}); }
  } restore;
  const auto facts = pr::QueryDeviceFacts(0);
  ASSERT_TRUE(facts.has_value());
  EXPECT_FALSE(facts->unified);
  const auto info = pr::QueryDeviceMemory();
  ASSERT_TRUE(info.has_value());
  EXPECT_EQ(info->free, std::uint64_t{6} << 30U);

  llmp::config::MemoryConfig memory;
  EXPECT_EQ(rt::ChooseMemoryPolicy(memory, facts->unified).mode, llmp::config::MemoryMode::kShared);
  // 120 GiB of host memory available, 6 GiB free on the device: the
  // device's free memory less its reserve bounds the budget.
  const std::uint64_t reserve = (std::uint64_t{512} << 20U) + rt::kDeviceUncountedMargin;
  const auto headroom = rt::BudgetHeadroom({.host_available = std::uint64_t{120} << 30U,
                                            .host_reserve = std::uint64_t{8} << 30U,
                                            .device_free = info->free,
                                            .device_reserve = reserve,
                                            .extent = kExtent});
  ASSERT_TRUE(headroom.has_value());
  EXPECT_EQ(*headroom, (info->free - reserve) / kExtent * kExtent);
  // Host memory short of the device's: the host bounds it.
  EXPECT_EQ(rt::BudgetHeadroom({.host_available = std::uint64_t{3} << 30U,
                                .host_reserve = std::uint64_t{1} << 30U,
                                .device_free = info->free,
                                .device_reserve = reserve,
                                .extent = kExtent})
                .value_or(0),
            std::uint64_t{2} << 30U);
}

TEST(MemoryPolicy, StartupBudgetCapUsesDiscreteVramAndPreservesUnifiedHostCap) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  constexpr std::uint64_t kHostCap = 56ULL * kGiB;
  // 16 GiB discrete GPU (e.g. RTX 4080 Super) with ~15.54 GiB free VRAM and 64 GiB host RAM.
  constexpr std::uint64_t kDiscreteFree = (15ULL * kGiB) + (553ULL << 20U);

  // Unified memory (e.g. GB10 Spark): keeps host cap unchanged.
  EXPECT_EQ(rt::StartupBudgetCap(kHostCap, /*unified=*/true, kDiscreteFree), kHostCap);
  EXPECT_EQ(rt::StartupBudgetCap(kHostCap, /*unified=*/false, std::nullopt), kHostCap);

  // Discrete GPU: caps to whole-extent (device_free - kDeviceUncountedMargin).
  const std::uint64_t discrete_cap =
      rt::StartupBudgetCap(kHostCap, /*unified=*/false, kDiscreteFree);
  const std::uint64_t expected_cap =
      ((kDiscreteFree - rt::kDeviceUncountedMargin) / kExtent) * kExtent;
  EXPECT_EQ(discrete_cap, expected_cap);
  EXPECT_LT(discrete_cap, 15ULL * kGiB);

  // A model with 11.5 GiB base weights + 20.8 GiB PLE table would wrongly fit
  // under host_cap (56 GiB), but auto-pages PLE under discrete_cap (~14.54 GiB).
  constexpr std::uint64_t kTotalWeights = (32ULL * kGiB) + (307ULL << 20U);
  constexpr std::uint64_t kStateBytes = 1ULL * kGiB;
  constexpr std::uint64_t kHeadroom = 2ULL * kGiB;
  EXPECT_TRUE(llmp::engine::RowTableFitsResident(kTotalWeights, kStateBytes, kHostCap, kHeadroom));
  EXPECT_FALSE(
      llmp::engine::RowTableFitsResident(kTotalWeights, kStateBytes, discrete_cap, kHeadroom));

  // Explicit smaller host/budget cap is preserved on discrete GPUs too.
  EXPECT_EQ(rt::StartupBudgetCap(10ULL * kGiB, /*unified=*/false, kDiscreteFree), 10ULL * kGiB);

  // Free VRAM at or below kDeviceUncountedMargin yields 0.
  EXPECT_EQ(rt::StartupBudgetCap(kHostCap, /*unified=*/false, rt::kDeviceUncountedMargin), 0U);
}

TEST(MemoryPolicy, StartupHostExecutionCapDoesNotClampDiscreteHostLoanByVramBudget) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  constexpr std::uint64_t kHostCeiling = 48ULL * kGiB;
  const auto bootstrap = rt::StartupBootstrapBytes(2);
  ASSERT_TRUE(bootstrap.has_value());
  ASSERT_GT(*bootstrap, 8ULL * kGiB);

  // Discrete GPU with `[memory] budget_gib = 6` (smaller than the host parser
  // loan): host startup cap stays at host headroom so startup succeeds while
  // the device budget cap is applied separately to VRAM.
  const std::uint64_t discrete_host_cap = rt::StartupHostExecutionCap(
      kHostCeiling, /*unified=*/false, /*automatic_startup=*/true, std::nullopt, 6);
  EXPECT_EQ(discrete_host_cap, kHostCeiling);
  EXPECT_TRUE(rt::CheckStartupHostAllowance(*bootstrap, discrete_host_cap, 54ULL * kGiB));

  // Unified memory (e.g. GB10 Spark): `[memory] budget_gib` still narrows the
  // shared host+device startup cap.
  const std::uint64_t unified_cap = rt::StartupHostExecutionCap(
      kHostCeiling, /*unified=*/true, /*automatic_startup=*/true, std::nullopt, 6);
  EXPECT_EQ(unified_cap, 6ULL * kGiB);
  EXPECT_FALSE(rt::CheckStartupHostAllowance(*bootstrap, unified_cap, 54ULL * kGiB));

  // Explicit diagnostic cap still applies on both unified and discrete hosts.
  EXPECT_EQ(rt::StartupHostExecutionCap(kHostCeiling, /*unified=*/false,
                                        /*automatic_startup=*/true, 10ULL * kGiB, 6),
            10ULL * kGiB);
  EXPECT_EQ(rt::StartupHostExecutionCap(kHostCeiling, /*unified=*/false,
                                        /*automatic_startup=*/false, std::nullopt, 6),
            0U);
}

TEST(MemoryPolicy, ResolveStartupResidencyBudgetSeparatesDiscreteVramFromHostStartupLoan) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  // 12 GiB discrete GPU (e.g. RTX 3080 Ti) with 11.37 GiB free VRAM and 32 GiB host RAM.
  constexpr std::uint64_t kHostCap = (24ULL * kGiB) + (604ULL << 20U);
  constexpr std::uint64_t kDiscreteFree = (11ULL * kGiB) + (379ULL << 20U);
  const auto bootstrap = rt::StartupBootstrapBytes(1);
  ASSERT_TRUE(bootstrap.has_value());
  const std::uint64_t device_cap = rt::StartupBudgetCap(kHostCap, /*unified=*/false, kDiscreteFree);
  ASSERT_GT(device_cap, 10ULL * kGiB);
  ASSERT_LT(device_cap, 11ULL * kGiB);

  // Pre-Start discrete GPU: residency budget is net discrete VRAM and does NOT
  // charge the host-RAM startup parser loan (`fixed_catalog_bytes`) against VRAM.
  const auto discrete = rt::ResolveStartupResidencyBudget({
      .node_budget = 0,
      .host_startup_cap = kHostCap,
      .device_startup_cap = device_cap,
      .fixed_catalog_bytes = *bootstrap,
      .unified = false,
      .device_free = kDiscreteFree,
  });
  EXPECT_EQ(discrete.budget, device_cap);
  EXPECT_EQ(discrete.fixed_bytes, 0U);

  // Small 0.8 GiB model fits resident in discrete VRAM; oversized 12 GiB model does not.
  EXPECT_TRUE(llmp::engine::RowTableFitsResident(800ULL << 20U, 256ULL << 20U, discrete.budget,
                                                 discrete.fixed_bytes + (512ULL << 20U)));
  EXPECT_FALSE(llmp::engine::RowTableFitsResident(12ULL * kGiB, 256ULL << 20U, discrete.budget,
                                                  discrete.fixed_bytes + (512ULL << 20U)));

  // Fallback when device_startup_cap is 0 on a discrete GPU still caps to VRAM
  // and excludes host-RAM fixed_catalog_bytes.
  const auto discrete_fallback = rt::ResolveStartupResidencyBudget({
      .node_budget = 0,
      .host_startup_cap = kHostCap,
      .device_startup_cap = 0,
      .fixed_catalog_bytes = *bootstrap,
      .unified = false,
      .device_free = kDiscreteFree,
  });
  EXPECT_EQ(discrete_fallback.budget, device_cap);
  EXPECT_EQ(discrete_fallback.fixed_bytes, 0U);

  // Unified memory (e.g. GB10 Spark): keeps host cap and fixed catalog occupancy,
  // even if a caller passes a nonzero device_startup_cap.
  const auto unified = rt::ResolveStartupResidencyBudget({
      .node_budget = 0,
      .host_startup_cap = 112ULL * kGiB,
      .device_startup_cap = device_cap,
      .fixed_catalog_bytes = *bootstrap,
      .unified = true,
      .device_free = kDiscreteFree,
  });
  EXPECT_EQ(unified.budget, 112ULL * kGiB);
  EXPECT_EQ(unified.fixed_bytes, *bootstrap);

  // Post-Start node (`node_budget != 0`): preserves node budget and fixed occupancy.
  const auto post_start = rt::ResolveStartupResidencyBudget({
      .node_budget = 10ULL * kGiB,
      .host_startup_cap = kHostCap,
      .device_startup_cap = device_cap,
      .fixed_catalog_bytes = 64ULL << 20U,
      .unified = false,
      .device_free = kDiscreteFree,
  });
  EXPECT_EQ(post_start.budget, 10ULL * kGiB);
  EXPECT_EQ(post_start.fixed_bytes, 64ULL << 20U);
}

TEST(MemoryPolicy, TwelveGiBDiscreteGpuFundsConstructionMetadataAndRefusesOversizedModel) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  constexpr std::uint64_t kHostAvailable = 30ULL * kGiB;
  constexpr std::uint64_t kDiscreteFree = (11ULL * kGiB) + (379ULL << 20U);  // ~11.37 GiB
  pr::fake::ConfigureFakeDevice(
      {.capacity = Bytes(12ULL * kGiB), .unified = false, .free = Bytes(kDiscreteFree)});
  struct Restore {
    ~Restore() { pr::fake::ConfigureFakeDevice({}); }
  } restore;

  en::PagedNode node(en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  const std::uint64_t host_cap = rt::MeasuredStartupCeiling(kHostAvailable);
  ASSERT_GT(host_cap, 20ULL * kGiB);
  const auto info = pr::QueryDeviceMemory();
  ASSERT_TRUE(info.has_value());
  const std::uint64_t device_cap = rt::StartupBudgetCap(host_cap, /*unified=*/false, info->free,
                                                        rt::kDeviceUncountedMargin, kExtent);
  ASSERT_GT(device_cap, 10ULL * kGiB);
  ASSERT_LT(device_cap, 11ULL * kGiB);

  // Admit the real host-RAM startup parser loan into the domain, matching Server::Start.
  const auto bootstrap = rt::StartupBootstrapBytes(1);
  ASSERT_TRUE(bootstrap.has_value());
  auto loan = node.catalog().AddExtent({.domain = node.domain(),
                                        .memory_class = llmp::catalog::MemoryClass::kRuntime,
                                        .recovery = llmp::catalog::Recovery::kPinned,
                                        .size = Bytes(*bootstrap),
                                        .content = {}},
                                       /*resident=*/true);
  ASSERT_TRUE(loan.has_value());

  // Reproduces the 03b885a3 bug: capping host-RAM execution metadata by discrete
  // VRAM (`device_cap` ~ 10.37 GiB) while the host parser loan (~9-10 GiB) is held
  // refuses compiler + GGML construction inventory (1 GiB) on a 12 GiB discrete GPU.
  const std::uint64_t initial = en::ExecutionMetadataAllowance::OverheadBytes() + 1;
  const std::uint64_t construction_bytes = 1ULL * kGiB;
  if (auto bad = en::ExecutionMetadataAllowance::AdmitWithin(
          node.catalog(), node.domain(), initial, device_cap, kHostAvailable, rt::kUncountedMargin);
      bad.has_value()) {
    EXPECT_FALSE((*bad)
                     ->ChargeOrGrow(node.catalog(), node.domain(), construction_bytes, device_cap,
                                    kHostAvailable, rt::kUncountedMargin)
                     .has_value());
  }

  // With host startup cap preserved separately from discrete VRAM residency cap,
  // construction metadata funds cleanly on a 12 GiB discrete GPU.
  auto good = en::ExecutionMetadataAllowance::AdmitWithin(
      node.catalog(), node.domain(), initial, host_cap, kHostAvailable, rt::kUncountedMargin);
  ASSERT_TRUE(good.has_value()) << good.error();
  auto charged = (*good)->ChargeOrGrow(node.catalog(), node.domain(), construction_bytes, host_cap,
                                       kHostAvailable, rt::kUncountedMargin);
  EXPECT_TRUE(charged.has_value()) << (charged ? "" : charged.error());

  // Retire the parser loan (matching Server::Start after Setup) and verify that
  // discrete VRAM headroom still admits a small model (0.8 GiB) and refuses an
  // oversized model (12 GiB) that genuinely exceeds discrete VRAM.
  ASSERT_TRUE(node.catalog().ReleasePinned(*loan).has_value());
  ASSERT_TRUE(node.catalog().RemoveExtent(*loan).has_value());
  const std::uint64_t fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  const auto headroom = rt::BudgetHeadroom({.host_available = kHostAvailable,
                                            .host_reserve = rt::kUncountedMargin,
                                            .device_free = info->free,
                                            .device_reserve = rt::kDeviceUncountedMargin,
                                            .extent = kExtent});
  ASSERT_TRUE(headroom.has_value());
  const std::uint64_t budget = fixed + *headroom;
  EXPECT_GE(budget, fixed + (800ULL << 20U));  // 0.8 GiB model fits
  EXPECT_LT(budget, fixed + (12ULL * kGiB));   // 12 GiB model is refused

  EXPECT_TRUE(node.TearDown({}));
}

TEST(MemoryPolicy, DeviceUncountedMarginScalesProportionallyAndClamps) {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  EXPECT_EQ(rt::DeviceUncountedMargin(std::nullopt), 1ULL * kGiB);
  EXPECT_EQ(rt::DeviceUncountedMargin(0U), 1ULL * kGiB);
  EXPECT_EQ(rt::DeviceUncountedMargin(4ULL * kGiB), 384ULL * kMiB);
  EXPECT_EQ(rt::DeviceUncountedMargin(6ULL * kGiB), 384ULL * kMiB);
  EXPECT_EQ(rt::DeviceUncountedMargin(12ULL * kGiB), 768ULL * kMiB);
  EXPECT_EQ(rt::DeviceUncountedMargin(16ULL * kGiB), 1ULL * kGiB);
  EXPECT_EQ(rt::DeviceUncountedMargin(24ULL * kGiB), 1ULL * kGiB);
  EXPECT_EQ(rt::DeviceUncountedMargin(80ULL * kGiB), 1ULL * kGiB);
}

TEST(MemoryPolicy, DiscreteRuntimeChargesSplitHostDomainFromDeviceVram) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  pr::fake::ConfigureFakeDevice(
      {.capacity = Bytes(12ULL * kGiB), .unified = false, .free = Bytes(10ULL * kGiB)});
  struct Restore {
    ~Restore() { pr::fake::ConfigureFakeDevice({}); }
  } restore;

  en::PagedNode node(en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  ASSERT_FALSE(node.unified_memory());
  ASSERT_NE(node.host_domain(), node.domain());
  const std::uint64_t base_dev_init = node.catalog().OccupancyOf(node.domain()).Total().value();
  node.SetHostFloor(0);
  node.SetDeviceGraphFloor(0);
  node.SetHostBudget(Bytes(16ULL * kExtent));
  ASSERT_TRUE(node.Start(Bytes(base_dev_init + (8ULL * kExtent)), std::nullopt));
  node.Run();

  const std::uint64_t base_dev = node.catalog().OccupancyOf(node.domain()).Total().value();
  const std::uint64_t base_host = node.catalog().OccupancyOf(node.host_domain()).Total().value();

  // Host-RAM charges (plans, token histories, request buffers) land in host_domain().
  std::uint64_t shortfall = 0;
  ASSERT_TRUE(node.ChargeHost(3 * kExtent, false));
  ASSERT_TRUE(node.SetTokenCharge(2 * kExtent, &shortfall));
  ASSERT_TRUE(node.SetRequestCharge(2 * kExtent, &shortfall));
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), base_dev);
  EXPECT_EQ(node.catalog().OccupancyOf(node.host_domain()).Total().value(),
            base_host + (7 * kExtent));

  // Device-side CUDA graph charges land in domain_() (discrete VRAM).
  ASSERT_TRUE(node.ChargeDeviceGraph(4 * kExtent, false));
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), base_dev + (4 * kExtent));
  EXPECT_EQ(node.catalog().OccupancyOf(node.host_domain()).Total().value(),
            base_host + (7 * kExtent));

  // Device graph charge exceeding VRAM budget is refused without disturbing host charges.
  EXPECT_FALSE(node.ChargeDeviceGraph(5 * kExtent, false));
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), base_dev + (4 * kExtent));

  // Host-domain charge exceeding host budget is refused without disturbing device VRAM.
  EXPECT_FALSE(node.SetTokenCharge(12 * kExtent, &shortfall));
  EXPECT_GT(shortfall, 0U);
  EXPECT_EQ(node.catalog().OccupancyOf(node.host_domain()).Total().value(),
            base_host + (7 * kExtent));

  // Release symmetry returns both domains to baseline.
  node.UnchargeDeviceGraph(4 * kExtent);
  node.UnchargeHost(3 * kExtent);
  ASSERT_TRUE(node.SetTokenCharge(0, &shortfall));
  ASSERT_TRUE(node.SetRequestCharge(0, &shortfall));
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), base_dev);
  EXPECT_EQ(node.catalog().OccupancyOf(node.host_domain()).Total().value(), base_host);

  // Explicit host_budget = 0 means zero headroom, not unlimited.
  node.SetHostBudget(Bytes(0));
  ASSERT_TRUE(node.host_budget_set());
  EXPECT_FALSE(node.ChargeHost(kExtent, false));
  EXPECT_FALSE(node.SetTokenCharge(kExtent, &shortfall));
  EXPECT_GT(shortfall, 0U);
  EXPECT_EQ(node.catalog().OccupancyOf(node.host_domain()).Total().value(), base_host);
  EXPECT_TRUE(node.TearDown({}));
}

TEST(MemoryPolicy, DiscreteReclaimIsolatesHostDomainFromDeviceVram) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  pr::fake::ConfigureFakeDevice(
      {.capacity = Bytes(12ULL * kGiB), .unified = false, .free = Bytes(10ULL * kGiB)});
  struct Restore {
    ~Restore() { pr::fake::ConfigureFakeDevice({}); }
  } restore;

  en::PagedNode node(en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  ASSERT_FALSE(node.unified_memory());
  ASSERT_NE(node.host_domain(), node.domain());
  const std::uint64_t base_dev_init = node.catalog().OccupancyOf(node.domain()).Total().value();
  node.SetHostFloor(0);
  node.SetDeviceGraphFloor(0);
  // Pre-existing host occupancy (e.g. PLE pinned buffer) must fit beside the headroom.
  node.SetHostBudget(Bytes(6ULL * kExtent));
  ASSERT_TRUE(node.Start(Bytes(base_dev_init + (8ULL * kExtent)), std::nullopt));
  node.Run();

  llmp::catalog::ExtentId weight_extent;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        auto added = node.catalog().AddExtent(
            {.domain = node.domain(),
             .memory_class = llmp::catalog::MemoryClass::kWeights,
             .recovery = llmp::catalog::Recovery::kFromArtifact,
             .size = Bytes(4 * kExtent),
             .content = {}},
            /*resident=*/true);
        if (!added) return std::unexpected("failed to add weight extent");
        weight_extent = *added;
        return {};
      },
      "adding test VRAM weight extent"));

  // Fill host domain (3 plan + 2 token = 5 of 6) and VRAM (4 weight + 3 graph = 7 of 8).
  ASSERT_TRUE(node.ChargeHost(3 * kExtent, false));
  std::uint64_t shortfall = 0;
  ASSERT_TRUE(node.SetTokenCharge(2 * kExtent, &shortfall));
  ASSERT_TRUE(node.ChargeDeviceGraph(3 * kExtent, false));

  bool plan_held = true;
  bool token_held = true;
  bool graph_held = true;
  int host_reclaim_calls = 0;
  int vram_reclaim_calls = 0;
  std::vector<llmp::memory::ReclaimKind> host_seen_kinds;
  std::vector<llmp::memory::ReclaimKind> vram_seen_kinds;

  node.SetReclaimer([&](std::uint64_t needed, en::PagedNode::ReclaimFor what,
                        std::span<const llmp::catalog::ExtentId> /*protect*/) -> std::uint64_t {
    using K = llmp::memory::ReclaimKind;
    const bool host_reclaim = node.host_asking();
    std::vector<llmp::memory::ReclaimCandidate> candidates;
    if (plan_held) {
      candidates.push_back({.kind = K::kPlan, .owner = 0, .id = 1, .bytes = 3 * kExtent});
    }
    if (token_held) {
      candidates.push_back({.kind = K::kTokenHistory, .owner = 0, .id = 2, .bytes = 2 * kExtent});
    }
    if (graph_held) {
      candidates.push_back({.kind = K::kGraph, .owner = 0, .id = 3, .bytes = 3 * kExtent});
    }
    candidates.push_back({.kind = K::kIdleWeights, .owner = 0, .id = 4, .bytes = 4 * kExtent});
    candidates.push_back({.kind = K::kIdleState, .owner = 0, .id = 5, .bytes = 2 * kExtent});
    candidates.push_back({.kind = K::kRetainedEntry, .owner = 0, .id = 6, .bytes = 2 * kExtent});
    rt::FilterReclaimCandidatesForDomain(candidates, 0, node.unified_memory(), host_reclaim);

    if (host_reclaim) {
      EXPECT_FALSE(node.device_graph_asking());
      EXPECT_EQ(what, en::PagedNode::ReclaimFor::kPlan);
      ++host_reclaim_calls;
      std::uint64_t freed = 0;
      for (const auto& c : candidates) {
        host_seen_kinds.push_back(c.kind);
        if (c.kind == K::kPlan && plan_held && freed < needed) {
          plan_held = false;
          node.UnchargeHost(3 * kExtent);
          freed += 3 * kExtent;
        }
      }
      return freed;
    }

    EXPECT_TRUE(node.device_graph_asking());
    EXPECT_EQ(what, en::PagedNode::ReclaimFor::kGraph);
    ++vram_reclaim_calls;
    std::uint64_t freed = 0;
    for (const auto& c : candidates) {
      vram_seen_kinds.push_back(c.kind);
      if (c.kind == K::kGraph && graph_held && freed < needed) {
        graph_held = false;
        node.UnchargeDeviceGraph(3 * kExtent);
        freed += 3 * kExtent;
      }
    }
    return freed;
  });

  const std::uint64_t vram_before_host_pressure =
      node.catalog().OccupancyOf(node.domain()).Total().value();

  // (a) Host-domain pressure reclaims host candidates and never touches VRAM.
  ASSERT_TRUE(node.ChargeHost(3 * kExtent, /*required=*/true));
  EXPECT_EQ(host_reclaim_calls, 1);
  EXPECT_EQ(vram_reclaim_calls, 0);
  EXPECT_FALSE(plan_held);
  EXPECT_TRUE(graph_held);
  EXPECT_TRUE(token_held);
  ASSERT_FALSE(host_seen_kinds.empty());
  for (const auto kind : host_seen_kinds) {
    EXPECT_TRUE(kind == llmp::memory::ReclaimKind::kPlan ||
                kind == llmp::memory::ReclaimKind::kTokenHistory);
  }
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), vram_before_host_pressure);
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        const auto view = node.catalog().Describe(weight_extent);
        if (!view || view->state != llmp::catalog::ExtentState::kResident) {
          return std::unexpected("VRAM weight extent was evicted during host-domain reclaim");
        }
        return {};
      },
      "checking VRAM weight extent residency after host reclaim"));

  const std::uint64_t host_before_vram_pressure =
      node.catalog().OccupancyOf(node.host_domain()).Total().value();

  // (b) VRAM pressure reclaims VRAM candidates and never touches host plans/tokens.
  ASSERT_TRUE(node.ChargeDeviceGraph(3 * kExtent, /*required=*/false));
  EXPECT_EQ(vram_reclaim_calls, 1);
  EXPECT_FALSE(graph_held);
  EXPECT_TRUE(token_held);
  ASSERT_FALSE(vram_seen_kinds.empty());
  for (const auto kind : vram_seen_kinds) {
    EXPECT_NE(kind, llmp::memory::ReclaimKind::kPlan);
    EXPECT_NE(kind, llmp::memory::ReclaimKind::kTokenHistory);
  }
  EXPECT_EQ(node.catalog().OccupancyOf(node.host_domain()).Total().value(),
            host_before_vram_pressure);

  // Clean up test holdings.
  node.SetReclaimer({});
  node.UnchargeDeviceGraph(3 * kExtent);
  node.UnchargeHost(3 * kExtent);
  ASSERT_TRUE(node.SetTokenCharge(0, &shortfall));
  EXPECT_TRUE(node.TearDown({}));
}

TEST(PressureTrimModes, ObserveAndHysteresisRecovery) {
  rt::PressureTrim trim;
  rt::PressureTrim::Clock::time_point now{};
  constexpr auto kLook = std::chrono::milliseconds(250);

  EXPECT_FALSE(trim.Observe({.available = 4096 * (1ULL << 20U), .stall = {}}, now).now);
  EXPECT_FALSE(trim.pressed());
  now += kLook;
  auto t = trim.Observe({.available = 300 * (1ULL << 20U), .stall = {}}, now);
  ASSERT_TRUE(t.now);
  EXPECT_TRUE(trim.pressed());
  EXPECT_GT(t.needed, 0U);
  EXPECT_FALSE(trim.Trimmed(t.needed, t.needed, now));
  now += kLook;
  EXPECT_FALSE(trim.Observe({.available = 900 * (1ULL << 20U), .stall = {}}, now).now);
  EXPECT_TRUE(trim.pressed());
  now += kLook;
  EXPECT_FALSE(trim.Observe({.available = 1600 * (1ULL << 20U), .stall = {}}, now).now);
  EXPECT_FALSE(trim.pressed());
}

}  // namespace
