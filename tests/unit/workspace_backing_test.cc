// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Models' own workspaces (M6, D-144; engine/paged_node.h "Model
// workspaces") on the fake device: two models' workspaces at disjoint
// ranges live at once, each grown, paged and released apart from the
// other; requests over one ended before it goes; provider refusals at
// reservation, growth and page-in leave nothing behind or the rest intact.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "base/bytes.h"
#include "catalog/catalog.h"
#include "engine/paged_node.h"
#include "providers/fake/fake_device_memory.h"
#include "scheduler/programs.h"

namespace {

namespace en = llmp::engine;
namespace pr = llmp::providers;
namespace ct = llmp::catalog;
using llmp::base::Bytes;

constexpr std::uint64_t kExtent = en::kPagedExtent;

class WorkspaceBacking : public ::testing::Test {
 protected:
  // A node with two models' streams and room for `extents` beyond what it
  // holds at Start.
  void Open(std::uint64_t extents = 32) {
    node_ = std::make_unique<en::PagedNode>(
        en::NodeSettings{.compute_streams = 2, .slots = 1, .slot_bytes = kExtent});
    ASSERT_TRUE(node_->Open());
    fixed_backings_ = node_->LiveBackings();
    extents_ = extents;
  }
  void Start() {
    fixed_ = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    ASSERT_TRUE(node_->Start(Bytes(fixed_ + (extents_ * kExtent))));
    node_->Run();
  }
  void TearDown() override {
    if (node_ != nullptr) {
      EXPECT_TRUE(node_->TearDown({}));
      EXPECT_EQ(node_->LiveBackings(), 0U);
      EXPECT_EQ(node_->memory().reservations(), 0U);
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
  std::size_t Resident(const std::vector<ct::ExtentId>& extents) {
    std::size_t resident = 0;
    EXPECT_TRUE(node_->Call(
        [&]() -> en::Status {
          for (const auto extent : extents) {
            const auto view = node_->catalog().Describe(extent);
            if (view && view->state == ct::ExtentState::kResident) ++resident;
          }
          return {};
        },
        "counting resident extents"));
    return resident;
  }
  bool Known(ct::ExtentId extent) {
    bool known = false;
    EXPECT_TRUE(node_->Call(
        [&]() -> en::Status {
          known = node_->catalog().Describe(extent).has_value();
          return {};
        },
        "describing an extent"));
    return known;
  }
  ct::Closure ClosureOf(const std::vector<ct::ExtentId>& extents) {
    ct::Closure closure;
    EXPECT_TRUE(node_->Call(
        [&]() -> en::Status {
          auto made = node_->catalog().ClosureOfExtents(extents);
          if (!made) return std::unexpected("no closure");
          closure = *made;
          return {};
        },
        "a workspace's closure"));
    return closure;
  }
  // Pages in the workspace `owner` draws on.
  en::Status PageIn(int owner) {
    llmp::scheduler::AcquireReport report;
    return node_->Acquire(ClosureOf(node_->workspace_extents(owner)), report, "a workspace");
  }
  // Backings settle once the lanes released what an eviction gave back.
  bool BackingsSettle(std::size_t expected) {
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < give_up) {
      (void)Occupancy();  // a scheduler turn
      if (node_->LiveBackings() == expected) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
  pr::fake::FakeDeviceMemory& Fake() {
    return static_cast<pr::fake::FakeDeviceMemory&>(node_->memory());
  }
  static bool Disjoint(const en::Mapped& a, const en::Mapped& b) {
    return a.base + a.capacity_bytes <= b.base || b.base + b.capacity_bytes <= a.base;
  }

  std::unique_ptr<en::PagedNode> node_;
  std::uint64_t fixed_ = 0;
  std::size_t fixed_backings_ = 0;
  std::uint64_t extents_ = 0;
};

TEST_F(WorkspaceBacking, TwoModelsWorkspacesAreDisjointAndLiveAtOnce) {
  Open();
  ASSERT_TRUE(node_->MapWorkspace(kExtent, kExtent, 0, /*pageable=*/true));
  ASSERT_TRUE(node_->MapModelWorkspace(0, 2 * kExtent, kExtent, 8 * kExtent, true));
  ASSERT_TRUE(node_->MapModelWorkspace(1, 3 * kExtent, 2 * kExtent, 8 * kExtent, true));
  Start();
  EXPECT_TRUE(node_->has_model_workspace(0));
  EXPECT_FALSE(node_->has_model_workspace(2));
  const en::Mapped* regions[] = {&node_->activations(0), &node_->pool(0),
                                 &node_->activations(1), &node_->pool(1),
                                 &node_->activations(),  &node_->pool()};
  for (std::size_t i = 0; i < std::size(regions); ++i)
    for (std::size_t j = i + 1; j < std::size(regions); ++j)
      EXPECT_TRUE(Disjoint(*regions[i], *regions[j])) << i << " and " << j;
  // A model without a workspace of its own draws on the shared one.
  EXPECT_EQ(node_->activations(2).base, node_->activations().base);
  EXPECT_EQ(node_->pool(2).base, node_->pool().base);
  EXPECT_EQ(node_->workspace_extents(2), node_->workspace_extents(en::kShared));
  EXPECT_EQ(node_->workspace_extents(0).size(), 3U);
  EXPECT_EQ(node_->workspace_extents(1).size(), 5U);
  EXPECT_EQ(node_->workspace_extents().size(), 10U);  // every workspace's

  // Pageable: nothing is backed until a closure naming it pages in, and
  // paging one model's in takes nothing of the other's.
  EXPECT_EQ(Occupancy(), fixed_);
  ASSERT_TRUE(PageIn(0));
  ASSERT_TRUE(PageIn(1));
  EXPECT_EQ(Resident(node_->workspace_extents(0)), 3U);
  EXPECT_EQ(Resident(node_->workspace_extents(1)), 5U);
  EXPECT_EQ(Resident(node_->workspace_extents(en::kShared)), 0U);
  EXPECT_EQ(Occupancy(), fixed_ + (8 * kExtent));
  // Each model's spans are its own, not the other's.
  EXPECT_TRUE(node_->Covered(node_->activations(0).base, kExtent, 0).has_value());
  EXPECT_FALSE(node_->Covered(node_->activations(0).base, kExtent, 1).has_value());
  EXPECT_TRUE(node_->Covered(node_->pool(1).base, kExtent, 1).has_value());
  EXPECT_FALSE(node_->Covered(node_->pool(1).base, kExtent, 0).has_value());
}

TEST_F(WorkspaceBacking, EachGrowsApartFromTheOtherAtItsOwnPlace) {
  Open();
  Start();
  ASSERT_TRUE(node_->MapModelWorkspace(0, kExtent, kExtent, 8 * kExtent, true));
  ASSERT_TRUE(node_->MapModelWorkspace(1, kExtent, kExtent, 8 * kExtent, true));
  const auto base = node_->activations(0).base;
  const auto other = node_->workspace_extents(1);
  ASSERT_TRUE(node_->GrowWorkspace(0, 4 * kExtent, 2 * kExtent));
  EXPECT_EQ(node_->activations(0).base, base);
  EXPECT_EQ(node_->activations(0).bytes, 4 * kExtent);
  EXPECT_EQ(node_->pool(0).bytes, 2 * kExtent);
  EXPECT_EQ(node_->workspace_extents(1), other);
  EXPECT_EQ(node_->activations().bytes, 0U);  // the shared one: never mapped
  // Past its virtual reservation: refused, as it was.
  EXPECT_FALSE(node_->GrowWorkspace(0, 9 * kExtent, 2 * kExtent));
  EXPECT_EQ(node_->activations(0).bytes, 4 * kExtent);
  // The growth is only cataloged; its closure pages it in.
  EXPECT_EQ(Occupancy(), fixed_);
  ASSERT_TRUE(PageIn(0));
  EXPECT_EQ(Occupancy(), fixed_ + (6 * kExtent));
  EXPECT_EQ(Resident(other), 0U);
}

TEST_F(WorkspaceBacking, ReleasingOneGivesBackOnlyItsOwn) {
  Open();
  Start();
  const auto reservations = node_->memory().reservations();
  ASSERT_TRUE(node_->MapModelWorkspace(0, 2 * kExtent, kExtent, 8 * kExtent, true));
  ASSERT_TRUE(node_->MapModelWorkspace(1, 3 * kExtent, 2 * kExtent, 8 * kExtent, true));
  ASSERT_TRUE(PageIn(0));
  ASSERT_TRUE(PageIn(1));
  const auto released = node_->workspace_extents(0);
  const auto kept = node_->workspace_extents(1);
  EXPECT_TRUE(BackingsSettle(fixed_backings_ + 8));

  ASSERT_TRUE(node_->ReleaseModelWorkspace(0));
  EXPECT_FALSE(node_->has_model_workspace(0));
  for (const auto extent : released) EXPECT_FALSE(Known(extent));
  EXPECT_EQ(Resident(kept), 5U);
  EXPECT_EQ(Occupancy(), fixed_ + (5 * kExtent));
  EXPECT_TRUE(BackingsSettle(fixed_backings_ + 5));
  EXPECT_EQ(node_->memory().reservations(), reservations + 2);
  // It now draws on the shared workspace, and can be given one again.
  EXPECT_FALSE(node_->activations(0).reservation.valid());
  EXPECT_FALSE(node_->ReleaseModelWorkspace(0));
  ASSERT_TRUE(node_->MapModelWorkspace(0, kExtent, kExtent, 8 * kExtent, true));
  ASSERT_TRUE(PageIn(0));
  EXPECT_EQ(Occupancy(), fixed_ + (7 * kExtent));
  EXPECT_EQ(Resident(kept), 5U);
}

TEST_F(WorkspaceBacking, ARequestHoldingItEndsBeforeItGoesAndOthersStay) {
  Open();
  Start();
  ASSERT_TRUE(node_->MapModelWorkspace(0, kExtent, kExtent, 8 * kExtent, true));
  ASSERT_TRUE(node_->MapModelWorkspace(1, kExtent, kExtent, 8 * kExtent, true));
  ASSERT_TRUE(node_->BeginRequest(0, ClosureOf(node_->workspace_extents(0)), "model 0"));
  ASSERT_TRUE(node_->BeginRequest(1, ClosureOf(node_->workspace_extents(1)), "model 1"));
  ASSERT_TRUE(node_->ReleaseModelWorkspace(0));
  EXPECT_FALSE(node_->InRequest(0));
  EXPECT_TRUE(node_->InRequest(1));
  EXPECT_EQ(Resident(node_->workspace_extents(1)), 2U);
  EXPECT_EQ(Occupancy(), fixed_ + (2 * kExtent));
  EXPECT_TRUE(node_->EndRequest(1));
}

TEST_F(WorkspaceBacking, AResidentOneIsBackedWhenMappedAndRetiredWhenReleased) {
  Open();
  const auto before = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  ASSERT_TRUE(node_->MapModelWorkspace(0, 2 * kExtent, kExtent, 8 * kExtent, false));
  Start();
  EXPECT_EQ(Occupancy(), before + (3 * kExtent));
  // After Start: reserved on the backing lane and backed at once.
  ASSERT_TRUE(node_->MapModelWorkspace(1, kExtent, 2 * kExtent, 8 * kExtent, false));
  EXPECT_EQ(Occupancy(), before + (6 * kExtent));
  EXPECT_EQ(node_->LiveBackings(), fixed_backings_ + 6);
  ASSERT_TRUE(node_->GrowWorkspace(1, 2 * kExtent, 2 * kExtent));
  EXPECT_EQ(Occupancy(), before + (7 * kExtent));
  // A resident workspace leased by a request ends it first.
  ASSERT_TRUE(node_->BeginRequest(0, ClosureOf(node_->workspace_extents(0)), "model 0"));
  ASSERT_TRUE(node_->ReleaseModelWorkspace(0));
  EXPECT_FALSE(node_->InRequest(0));
  EXPECT_EQ(Occupancy(), before + (4 * kExtent));
  EXPECT_TRUE(BackingsSettle(fixed_backings_ + 4));
  ASSERT_TRUE(node_->ReleaseModelWorkspace(1));
  EXPECT_EQ(Occupancy(), before);
  EXPECT_TRUE(BackingsSettle(fixed_backings_));
}

TEST_F(WorkspaceBacking, OneModeOneWorkspaceEachAndOnlyModelsOwnOne) {
  Open();
  ASSERT_TRUE(node_->MapWorkspace(kExtent, kExtent, 0, /*pageable=*/true));
  EXPECT_FALSE(node_->MapModelWorkspace(0, kExtent, kExtent, 0, /*pageable=*/false));
  EXPECT_FALSE(node_->MapModelWorkspace(en::kShared, kExtent, kExtent, 0, true));
  ASSERT_TRUE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, true));
  EXPECT_FALSE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, true));
  // Before Start only TearDown releases it.
  EXPECT_FALSE(node_->ReleaseModelWorkspace(0));
  EXPECT_FALSE(node_->ReleaseModelWorkspace(1));
  Start();
  EXPECT_FALSE(node_->ReleaseModelWorkspace(1));
}

TEST_F(WorkspaceBacking, RefusedReservationsAndGrowthsLeaveNothingBehind) {
  Open();
  Start();
  const auto reservations = node_->memory().reservations();
  // The activations' reservation refused (a capacity given: no fallback).
  Fake().FailNext(pr::fake::Operation::kReserve, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, false));
  EXPECT_FALSE(node_->has_model_workspace(0));
  EXPECT_EQ(node_->memory().reservations(), reservations);
  // Both reserved, the activations' backing refused: both reservations go.
  Fake().FailNext(pr::fake::Operation::kCreate, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, false));
  EXPECT_FALSE(node_->has_model_workspace(0));
  EXPECT_EQ(node_->memory().reservations(), reservations);
  EXPECT_EQ(Occupancy(), fixed_);
  EXPECT_TRUE(BackingsSettle(fixed_backings_));
  // Then it maps, and a refused growth keeps what it had.
  ASSERT_TRUE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, false));
  Fake().FailNext(pr::fake::Operation::kCreate, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(node_->GrowWorkspace(0, 3 * kExtent, kExtent));
  EXPECT_EQ(node_->activations(0).bytes, kExtent);
  EXPECT_EQ(Occupancy(), fixed_ + (2 * kExtent));
  ASSERT_TRUE(node_->GrowWorkspace(0, 3 * kExtent, kExtent));
  EXPECT_EQ(Occupancy(), fixed_ + (4 * kExtent));
}

TEST_F(WorkspaceBacking, ARefusedPageInLeavesItNonresidentAndReleasable) {
  Open();
  Start();
  ASSERT_TRUE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, true));
  ASSERT_TRUE(node_->MapModelWorkspace(1, kExtent, kExtent, 4 * kExtent, true));
  ASSERT_TRUE(PageIn(1));
  Fake().FailNext(pr::fake::Operation::kCreate, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(PageIn(0));
  EXPECT_EQ(Resident(node_->workspace_extents(1)), 2U);
  ASSERT_TRUE(node_->ReleaseModelWorkspace(0));
  EXPECT_EQ(Occupancy(), fixed_ + (2 * kExtent));
  EXPECT_TRUE(BackingsSettle(fixed_backings_ + 2));
}

TEST_F(WorkspaceBacking, ARefusedReservationFreeIsRetriedAndTornDown) {
  Open();
  Start();
  const auto reservations = node_->memory().reservations();
  ASSERT_TRUE(node_->MapModelWorkspace(0, 2 * kExtent, kExtent, 8 * kExtent, true));
  ASSERT_TRUE(node_->MapModelWorkspace(1, kExtent, kExtent, 8 * kExtent, true));
  ASSERT_TRUE(PageIn(0));
  const auto released = node_->workspace_extents(0);
  // The activations' reservation free refused after every extent was
  // forgotten: no region keeps an extent the catalog no longer knows, and
  // a retry frees what is left.
  Fake().FailNext(pr::fake::Operation::kFree, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(node_->ReleaseModelWorkspace(0));
  for (const auto extent : released) EXPECT_FALSE(Known(extent));
  EXPECT_TRUE(node_->workspace_extents(0).empty());
  EXPECT_EQ(node_->workspace_extents().size(), node_->workspace_extents(1).size());
  ASSERT_TRUE(node_->ReleaseModelWorkspace(0));
  EXPECT_FALSE(node_->has_model_workspace(0));
  EXPECT_EQ(node_->memory().reservations(), reservations + 2);
  // A refusal left to TearDown (the fixture checks nothing is left).
  Fake().FailNext(pr::fake::Operation::kFree, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(node_->ReleaseModelWorkspace(1));
}

TEST_F(WorkspaceBacking, AResidentOnesRefusedFreeIsRetried) {
  Open();
  Start();
  const auto reservations = node_->memory().reservations();
  ASSERT_TRUE(node_->MapModelWorkspace(0, 2 * kExtent, kExtent, 8 * kExtent, false));
  Fake().FailNext(pr::fake::Operation::kFree, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(node_->ReleaseModelWorkspace(0));
  EXPECT_TRUE(node_->has_model_workspace(0));
  ASSERT_TRUE(node_->ReleaseModelWorkspace(0));
  EXPECT_EQ(node_->memory().reservations(), reservations);
  EXPECT_EQ(Occupancy(), fixed_);
  EXPECT_TRUE(BackingsSettle(fixed_backings_));
}

TEST_F(WorkspaceBacking, ARefusedMapBeforeStartLeavesOnlyMappedBackingForTearDown) {
  Open();
  // The activations' first backing created, its map refused: it is
  // released then, never left in the region for TearDown to unmap.
  Fake().FailNext(pr::fake::Operation::kMap, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(node_->MapModelWorkspace(0, 2 * kExtent, kExtent, 8 * kExtent, false));
  EXPECT_EQ(node_->LiveBackings(), fixed_backings_);
  EXPECT_TRUE(node_->activations(0).backings.empty());
}

TEST_F(WorkspaceBacking, ARefusedReservationBeforeStartLeavesNoWorkspace) {
  Open();
  Fake().FailNext(pr::fake::Operation::kReserve, pr::ProviderError::kOutOfMemory);
  EXPECT_FALSE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, true));
  EXPECT_FALSE(node_->has_model_workspace(0));
  EXPECT_EQ(node_->activations(0).base, node_->activations().base);
  ASSERT_TRUE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, true));
  EXPECT_TRUE(node_->has_model_workspace(0));
  Start();
}

TEST_F(WorkspaceBacking, AReservationRefusedForRoomSaysSo) {
  Open(/*extents=*/0);
  Start();
  // Every host charge now takes budget, and none is left.
  node_->SetHostFloor(0);
  bool over_budget = false;
  EXPECT_FALSE(node_->MapModelWorkspace(0, kExtent, kExtent, 4 * kExtent, true, &over_budget));
  EXPECT_TRUE(over_budget);
  EXPECT_GT(node_->refused_shortfall(), 0U);
  EXPECT_FALSE(node_->has_model_workspace(0));
}

}  // namespace
