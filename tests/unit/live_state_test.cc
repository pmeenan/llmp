// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/live_state.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/xxh3.h"
#include "engine/checkpoint_file.h"
#include "engine/paged_node.h"
#include "engine/runner_memory.h"
#include "engine/support.h"
#include "expected_error.h"
#include "memory/reclaim.h"
#include "platform/direct_io.h"
#include "providers/device_runtime.h"
#if defined(LLMP_TEST_FAKE_DEVICE)
#include "providers/fake/fake_device_execution.h"
#include "providers/fake/fake_device_memory.h"
#include "providers/fake/fake_device_runtime.h"
#endif
#include "model/state_contract.h"
#include "runtime/intake_limits.h"
#include "scheduler/commands.h"

namespace llmp::engine {
struct LiveStatePlacementTestAccess {
  static bool Check(LiveState& state, const scheduler::Scheduler& scheduler, PlaceCheck& check) {
    return state.CheckPlacesImpl(scheduler, check);
  }
};
}  // namespace llmp::engine

namespace {

namespace en = llmp::engine;
namespace pr = llmp::providers;
using llmp::base::Bytes;
constexpr std::uint64_t kExtent = en::kPagedExtent;

class BareState final : public en::PagedModel {
 public:
  explicit BareState(en::PagedNode& node) : node_(node) {}
  en::LiveState live{"test"};

  std::uint32_t stream() const override { return 0; }
  const llmp::catalog::Closure& fence_closure() const override { return fence_; }
  std::vector<llmp::catalog::ExtentId> managed_extents() const override {
    // Its own extents only: a block mapped from another branch is that
    // branch's to evict.
    std::vector<llmp::catalog::ExtentId> result;
    for (const auto id : live.extents()) {
      if (!live.Maps(id)) result.push_back(id);
    }
    const auto kept = live.kept_extents();
    result.insert(result.end(), kept.begin(), kept.end());
    const auto detached = live.detached_extents();
    result.insert(result.end(), detached.begin(), detached.end());
    return result;
  }
  en::Status Refresh() {
    return node_.Call(
        [&]() -> en::Status {
          auto closure = node_.catalog().ClosureOfExtents(live.extents());
          if (!closure) {
            return std::unexpected("test state closure");
          }
          fence_ = std::move(*closure);
          return {};
        },
        "test state closure");
  }
  en::Status Release() override {
    std::vector<std::string> errors;
    live.Release(node_.memory(), errors);
    if (!errors.empty()) {
      return std::unexpected(errors.front());
    }
    return {};
  }

 private:
  en::PagedNode& node_;
  llmp::catalog::Closure fence_;
};

class LiveStateTest : public ::testing::Test {
 protected:
  static en::NodeSettings Settings() {
    return {.compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent};
  }
  LiveStateTest() : LiveStateTest(Settings()) {}
  explicit LiveStateTest(const en::NodeSettings& settings) : node_(settings) {}
  en::PagedNode node_;
  BareState model_{node_};
  std::uint64_t fixed_ = 0;
  bool running_ = false;
  virtual std::uint64_t BudgetExtents() const { return 16; }
  virtual en::Status RegisterState(const std::filesystem::path& scratch) {
    return model_.live.RegisterSpill(node_, scratch);
  }
  // More branches' states (ForkStateTest): added before Start, registered
  // after it, and torn down with the model's.
  virtual std::vector<BareState*> Branches() { return {}; }

  void SetUp() override {
    auto opened = node_.Open();
    ASSERT_TRUE(opened) << llmp::test_support::Failed(opened).value_or("");
    fixed_ = node_.catalog().OccupancyOf(node_.domain()).Total().value();
    auto added = model_.live.AddGrowing(node_, "a cache", 8 * kExtent, 0);
    ASSERT_TRUE(added) << llmp::test_support::Failed(added).value_or("");
    for (BareState* branch : Branches()) {
      auto more = branch->live.AddGrowing(node_, "a cache", 8 * kExtent, 0);
      ASSERT_TRUE(more) << llmp::test_support::Failed(more).value_or("");
    }
    auto started = node_.Start(Bytes(fixed_ + (BudgetExtents() * kExtent)));
    ASSERT_TRUE(started) << llmp::test_support::Failed(started).value_or("");
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    auto registered = RegisterState(std::filesystem::path(scratch));
    ASSERT_TRUE(registered) << llmp::test_support::Failed(registered).value_or("");
    for (BareState* branch : Branches()) {
      auto spill = branch->live.RegisterSpill(node_, std::filesystem::path(scratch));
      ASSERT_TRUE(spill) << llmp::test_support::Failed(spill).value_or("");
    }
    node_.Run();
    running_ = true;
  }
  void TearDown() override {
    if (running_) {
      // A branch's places go before the blocks they map can be evicted.
      for (BareState* branch : Branches()) {
        if (!branch->live.extents().empty() && !branch->live.quarantined()) {
          auto cleared = branch->live.DiscardGrowingState(node_);
          EXPECT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
        }
        EXPECT_TRUE(branch->Refresh());
      }
      auto refreshed = model_.Refresh();
      EXPECT_TRUE(refreshed) << llmp::test_support::Failed(refreshed).value_or("");
    }
    std::vector<en::PagedModel*> models = {&model_};
    for (BareState* branch : Branches()) models.push_back(branch);
    auto closed = node_.TearDown(models);
    if (leaks_) {
      // Undetermined backing (an unknown provider outcome) is left as it is.
      EXPECT_FALSE(closed);
      if (!closed && !leak_report_.empty()) {
        EXPECT_NE(closed.error().find(leak_report_), std::string::npos) << closed.error();
      }
    } else {
      EXPECT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
    }
  }
  // An unknown provider outcome left undetermined backing (the test
  // asserts it): teardown leaves it and reports so.
  bool leaks_ = false;
  std::string leak_report_;  // what the teardown's report says, if set

  bool PlacementMemoHit() {
    bool hit = false;
    en::PlaceCheck check;
    auto checked = node_.Call(
        [&]() -> en::Status {
          hit = en::LiveStatePlacementTestAccess::Check(model_.live, node_.scheduler(), check);
          return {};
        },
        "test state placement check");
    EXPECT_TRUE(checked) << llmp::test_support::Failed(checked).value_or("");
    EXPECT_EQ(check.moved, 0U) << check.first;
    return hit;
  }

  llmp::catalog::ExtentView Describe(llmp::catalog::ExtentId id) {
    llmp::catalog::ExtentView view;
    auto read = node_.Call(
        [&]() -> en::Status {
          view = node_.catalog().Describe(id).value();
          return {};
        },
        "test extent view");
    EXPECT_TRUE(read) << llmp::test_support::Failed(read).value_or("");
    return view;
  }

  // Every one of `ids` nonresident: its backing released.
  bool Released(const std::vector<llmp::catalog::ExtentId>& ids) {
    return std::ranges::all_of(ids, [&](auto id) {
      return Describe(id).state == llmp::catalog::ExtentState::kNonresident;
    });
  }

  // Every used extent filled with `value` (a job over the state's fence).
  en::Status Pattern(std::uint8_t value) {
    std::vector<std::uint64_t> bases;
    for (const auto& range : model_.live.used_ranges())
      bases.push_back(model_.live.base(range.region) + range.offset);
    return node_.Job(
        model_.fence_closure(),
        [bases, value](pr::NativeStream native) {
          for (const auto base : bases)
            if (!pr::FillAsync(native, en::support::Pointer(base), value, kExtent).ok())
              return llmp::scheduler::JobResult::kUnknown;
          return llmp::scheduler::JobResult::kQueued;
        },
        "test pattern", 0);
  }

  // The region's bytes as the state holds them: its used ranges read to
  // pinned memory in one copy (LiveState::Copy), the rest zero.
  en::Status ReadState(std::vector<std::byte>& out) {
    const auto ranges = model_.live.used_ranges();
    std::uint64_t total = 0;
    for (const auto& range : ranges) total += range.bytes;
    out.assign(static_cast<std::size_t>(model_.live.bytes(0)), std::byte{0});
    if (total == 0) return {};
    std::vector<llmp::catalog::ExtentId> staging;
    auto host = node_.Pinned((total + kExtent - 1) / kExtent * kExtent, 0, staging);
    if (!host) return std::unexpected(host.error());
    auto copied = model_.live.Copy(node_, model_.fence_closure(), 0, *host, ranges, true);
    if (!copied) return copied;
    std::uint64_t at = 0;
    for (const auto& range : ranges) {
      std::memcpy(out.data() + range.offset, static_cast<const std::byte*>(*host) + at,
                  static_cast<std::size_t>(range.bytes));
      at += range.bytes;
    }
    return node_.FreePinned(*host);
  }
  std::vector<std::byte> Read() {
    std::vector<std::byte> copy;
    auto read = ReadState(copy);
    EXPECT_TRUE(read) << llmp::test_support::Failed(read).value_or("");
    return copy;
  }
  std::byte Contents(std::size_t at) {
    const auto copy = Read();
    return at < copy.size() ? copy[at] : std::byte{0xFF};
  }
  bool AllZero() {
    const auto copy = Read();
    return !copy.empty() &&
           std::ranges::all_of(copy, [](std::byte b) { return b == std::byte{0}; });
  }

  std::uint64_t Occupancy() {
    std::uint64_t bytes = 0;
    auto read = node_.Call(
        [&]() -> en::Status {
          bytes = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "test occupancy");
    EXPECT_TRUE(read) << llmp::test_support::Failed(read).value_or("");
    return bytes;
  }

  bool WaitResident(llmp::catalog::ExtentId id) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
      if (Describe(id).state == llmp::catalog::ExtentState::kResident) return true;
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    } while (std::chrono::steady_clock::now() < until);
    return false;
  }
};

TEST_F(LiveStateTest, PreparationIsUnpublishedReclaimableZeroBackingUntilUse) {
  const std::array first = {en::LiveState::Range{0, 0, 16}};
  ASSERT_TRUE(model_.live.Use(node_, first));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(Pattern(0x37));
  const auto before = node_.host_counted();
  const std::array next = {en::LiveState::Range{0, 4 * kExtent, kExtent + 16},
                           en::LiveState::Range{0, 4 * kExtent + 8, 16}};
  auto prepared = model_.live.Prepare(node_, next);
  ASSERT_TRUE(prepared);
  ASSERT_TRUE(*prepared);
  EXPECT_TRUE(model_.live.preparing());
  EXPECT_EQ(model_.live.used_bytes(), kExtent);
  EXPECT_EQ(model_.live.extents().size(), 1U);
  EXPECT_GT(node_.host_counted(), before);
  // Current work remains legal and touches only its initialized closure.
  ASSERT_TRUE(Pattern(0x59));
  ASSERT_TRUE(model_.live.FinishPreparation());
  EXPECT_FALSE(model_.live.preparing());
  EXPECT_EQ(node_.host_counted(), before);
  EXPECT_EQ(model_.live.used_bytes(), kExtent);
  const auto kept = model_.live.kept_extents();
  ASSERT_EQ(kept.size(), 2U);
  for (const auto id : kept) {
    const auto view = Describe(id);
    EXPECT_TRUE(view.discarded);
    EXPECT_TRUE(llmp::catalog::Catalog::Evictable(view));
  }
  const auto occupancy = Occupancy();
  ASSERT_TRUE(model_.live.Use(node_, next));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_EQ(Occupancy(), occupancy);  // adoption does not allocate backing again
  EXPECT_EQ(model_.live.used_bytes(), 3 * kExtent);
  EXPECT_EQ(model_.live.preparation_stats().completed_extents, 2U);
  EXPECT_EQ(model_.live.preparation_stats().adopted_extents, 2U);
  EXPECT_EQ(Contents(0), std::byte{0x59});
  EXPECT_EQ(Contents(4 * kExtent), std::byte{0});
  EXPECT_EQ(Contents(5 * kExtent), std::byte{0});
}

TEST_F(LiveStateTest, ReclaimedPreparationRegrowsNormallyAndClearDrainsAnOutstandingTicket) {
  const std::array next = {en::LiveState::Range{0, 4 * kExtent, 2 * kExtent}};
  ASSERT_TRUE(model_.live.Prepare(node_, next).value_or(false));
  ASSERT_TRUE(model_.live.FinishPreparation());
  const auto kept = model_.live.kept_extents();
  ASSERT_EQ(kept.size(), 2U);
  ASSERT_TRUE(node_.Evict({kept.front()}));
  ASSERT_TRUE(model_.live.Use(node_, next));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_EQ(model_.live.preparation_stats().adopted_extents, 1U);
  EXPECT_TRUE(AllZero());
  const std::array later = {en::LiveState::Range{0, 7 * kExtent, 16}};
  ASSERT_TRUE(model_.live.Prepare(node_, later).value_or(false));
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "clear prepared state"));
  EXPECT_FALSE(model_.live.preparing());
  EXPECT_TRUE(model_.live.extents().empty());
  EXPECT_TRUE(model_.live.kept_extents().empty());
  EXPECT_TRUE(Released(model_.live.reserved_extents()));
  ASSERT_TRUE(model_.live.Use(node_, later));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_TRUE(AllZero());
}

TEST_F(LiveStateTest, RepeatedSpillRegistrationRefusesWithoutSettlingOrReplacingPreparedState) {
  const std::array next = {en::LiveState::Range{0, 4 * kExtent, 16}};
  ASSERT_TRUE(model_.live.Prepare(node_, next).value());
  const auto id = model_.live.reserved_extents()[4];
  ASSERT_TRUE(WaitResident(id));
  const auto before = Describe(id);
  llmp::scheduler::PageSource original;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        original = *node_.scheduler().SourceOf(id);
        return {};
      },
      "original prepared source"));
  const auto host = node_.host_counted();
  EXPECT_FALSE(model_.live.RegisterSpill(
      node_,
      en::LiveState::SpillPlace{
          .directory = "/this-path-must-not-be-opened", .dir = -1, .name = {}, .keep = true}));
  EXPECT_TRUE(model_.live.preparing());
  EXPECT_EQ(node_.host_counted(), host);
  EXPECT_EQ(Describe(id).content_generation, before.content_generation);
  EXPECT_FALSE(Describe(id).discarded);
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        const auto* source = node_.scheduler().SourceOf(id);
        EXPECT_TRUE(llmp::scheduler::SamePlace(*source, original));
        EXPECT_EQ(source->read.fd, original.read.fd);
        EXPECT_EQ(source->zero, original.zero);
        return {};
      },
      "unchanged prepared source"));
  ASSERT_TRUE(model_.live.FinishPreparation());
  ASSERT_TRUE(model_.live.Use(node_, next));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_EQ(Contents(4 * kExtent + 7), std::byte{0});
}

TEST_F(LiveStateTest, PreparationValidatesWholeRangeAndSourceBeforeSubmitting) {
  const auto before = Occupancy();
  const std::array invalid = {en::LiveState::Range{0, 4 * kExtent, 16},
                              en::LiveState::Range{0, 8 * kExtent, 1}};
  EXPECT_FALSE(model_.live.Prepare(node_, invalid));
  const auto ids = model_.live.reserved_extents();
  const std::array next = {en::LiveState::Range{0, 4 * kExtent, 2 * kExtent}};
  llmp::scheduler::PageSource original;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        original = *node_.scheduler().SourceOf(ids[5]);
        auto changed = original;
        changed.zero = false;
        return node_.scheduler().SetSource(ids[5], changed) ? en::Status{}
                                                            : std::unexpected("test source");
      },
      "change one preparation source"));
  const auto refused = model_.live.Prepare(node_, next);
  ASSERT_TRUE(refused);
  EXPECT_FALSE(*refused);
  EXPECT_EQ(model_.live.preparation_stats().submitted, 0U);
  EXPECT_EQ(Occupancy(), before);
  EXPECT_TRUE(Released(ids));
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        return node_.scheduler().SetSource(ids[5], original) ? en::Status{}
                                                             : std::unexpected("restore source");
      },
      "restore preparation source"));
}

TEST_F(LiveStateTest, ChangedPreparedGenerationIsRetainedQuarantinedAndClearRecovers) {
  const std::array next = {en::LiveState::Range{0, 4 * kExtent, 16}};
  ASSERT_TRUE(model_.live.Prepare(node_, next).value_or(false));
  const auto id = model_.live.reserved_extents()[4];
  ASSERT_TRUE(WaitResident(id));
  llmp::catalog::Closure changed;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().InvalidateContents(id) || !node_.catalog().ReviveDiscarded(id))
          return std::unexpected("test content generation change");
        changed = node_.catalog().ClosureOfExtents(std::array{id}).value();
        return {};
      },
      "replace prepared generation"));
  ASSERT_TRUE(node_.Job(
      changed,
      [&](pr::NativeStream native) {
        return pr::FillAsync(native, en::support::Pointer(model_.live.base(0) + 4 * kExtent), 0xD7,
                             kExtent)
                       .ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "write changed authority", 0));
  const auto generation = Describe(id).content_generation;
  EXPECT_FALSE(model_.live.FinishPreparation());
  EXPECT_TRUE(model_.live.quarantined());
  EXPECT_EQ(Describe(id).content_generation, generation);
  EXPECT_FALSE(Describe(id).discarded);  // collection must not erase changed authority
  EXPECT_FALSE(model_.live.Use(node_, next));
  std::vector<llmp::catalog::ExtentId> staging;
  auto buffer = node_.Pinned(256, 0, staging);
  ASSERT_TRUE(buffer);
  ASSERT_TRUE(node_.Job(
      changed,
      [&](pr::NativeStream native) {
        return pr::CopyAsync(native, *buffer,
                             en::support::Pointer(model_.live.base(0) + 4 * kExtent), 256,
                             pr::CopyKind::kDeviceToHost)
                       .ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "read changed authority", 0));
  EXPECT_EQ(static_cast<const std::byte*>(*buffer)[0], std::byte{0xD7});
  ASSERT_TRUE(node_.FreePinned(*buffer));
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "clear changed preparation"));
  EXPECT_TRUE(model_.live.Usable());
  EXPECT_TRUE(Released(model_.live.reserved_extents()));
}

TEST_F(LiveStateTest, PreparationInvalidationRefusalRetainsOwnerUntilHoldReleasedAndClear) {
  const std::array next = {en::LiveState::Range{0, 4 * kExtent, 16}};
  ASSERT_TRUE(model_.live.Prepare(node_, next).value_or(false));
  const auto id = model_.live.reserved_extents()[4];
  ASSERT_TRUE(WaitResident(id));
  llmp::catalog::RegistrationId held;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        held = node_.catalog().AddRegistration(id).value();
        return {};
      },
      "hold prepared backing"));
  EXPECT_FALSE(model_.live.FinishPreparation());
  EXPECT_TRUE(model_.live.quarantined());
  EXPECT_FALSE(Describe(id).discarded);
  EXPECT_EQ(model_.live.kept_extents(), std::vector{id});
  EXPECT_FALSE(model_.live.Clear(node_, model_.fence_closure(), 0, "held clear refusal"));
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        return node_.catalog().RetireRegistration(held) ? en::Status{}
                                                        : std::unexpected("test unregistration");
      },
      "release prepared hold"));
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "clear after hold"));
  EXPECT_TRUE(model_.live.Usable());
  EXPECT_TRUE(Released(model_.live.reserved_extents()));
}

TEST_F(LiveStateTest, TeardownDrainsPreparationBeforeCollectingManagedExtents) {
  const std::array next = {en::LiveState::Range{0, 0, 8 * kExtent}};
  ASSERT_TRUE(model_.live.Prepare(node_, next).value_or(false));
  EXPECT_TRUE(node_.has_pending_state_preparation());
  const std::array<en::PagedModel*, 1> models = {&model_};
  ASSERT_TRUE(node_.TearDown(models));
  EXPECT_FALSE(node_.has_pending_state_preparation());
  running_ = false;
  EXPECT_FALSE(model_.live.preparing());
  EXPECT_EQ(node_.host_counted(), 0U);
  EXPECT_EQ(model_.live.preparation_stats().cancel_requested, 1U);
  EXPECT_TRUE(model_.live.extents().empty());
  for (const auto id : model_.live.reserved_extents())
    EXPECT_EQ(node_.catalog().Describe(id)->state, llmp::catalog::ExtentState::kNonresident);
}

TEST_F(LiveStateTest, PlacementMemoRechecksGrowthTrimClearAndRestoreWithoutCachingResidency) {
  // Runners pin registered source places during Setup. This does not make the
  // pages resident or acquire a request lease.
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (auto r = node_.scheduler().PinPlaces(model_.live.reserved_extents()); !r)
          return std::unexpected("test pin state places");
        return {};
      },
      "test pin state places"));
  EXPECT_FALSE(PlacementMemoHit());
  EXPECT_TRUE(PlacementMemoHit());
  const std::array<en::LiveState::Range, 2> ranges = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16},
      en::LiveState::Range{.region = 0, .offset = 4 * kExtent, .bytes = 16}};
  ASSERT_TRUE(model_.live.Use(node_, ranges));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_FALSE(PlacementMemoHit());
  EXPECT_TRUE(PlacementMemoHit());
  auto again = model_.live.Use(node_, ranges);
  ASSERT_TRUE(again);
  EXPECT_FALSE(*again);
  EXPECT_TRUE(PlacementMemoHit());  // Already initialized: no local mutation.

  ASSERT_TRUE(node_.Evict(model_.live.extents()));
  EXPECT_EQ(Occupancy(), fixed_);
  EXPECT_TRUE(PlacementMemoHit());  // Sources/pins still match; pages are absent.
  ASSERT_TRUE(model_.Refresh());
  std::vector<llmp::catalog::ExtentId> pinned_staging;
  auto pinned_buffer = node_.Pinned(kExtent, 0, pinned_staging);
  ASSERT_TRUE(pinned_buffer);
  void* pinned = *pinned_buffer;
  ASSERT_TRUE(
      model_.live.Copy(node_, model_.fence_closure(), 0, pinned, std::span(ranges).first(1), true));
  EXPECT_TRUE(PlacementMemoHit());  // Actual page-in still does not relocate.
  std::memset(pinned, 0x5A, 16);
  ASSERT_TRUE(model_.live.Copy(node_, model_.fence_closure(), 0, pinned, std::span(ranges).first(1),
                               false));
  EXPECT_FALSE(PlacementMemoHit());
  EXPECT_TRUE(PlacementMemoHit());
  std::memset(pinned, 0, 16);
  ASSERT_TRUE(
      model_.live.Copy(node_, model_.fence_closure(), 0, pinned, std::span(ranges).first(1), true));
  EXPECT_TRUE(std::all_of(static_cast<std::byte*>(pinned), static_cast<std::byte*>(pinned) + 16,
                          [](std::byte b) { return b == std::byte{0x5A}; }));

  ASSERT_TRUE(model_.live.Retain(node_, std::span(ranges).first(1)));
  EXPECT_FALSE(PlacementMemoHit());
  EXPECT_TRUE(PlacementMemoHit());
  EXPECT_EQ(model_.live.extents().size(), 1U);
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "clear memo test"));
  EXPECT_FALSE(PlacementMemoHit());
  EXPECT_TRUE(PlacementMemoHit());
  EXPECT_TRUE(model_.live.extents().empty());
  ASSERT_TRUE(model_.live.Use(node_, std::span(ranges).first(1)));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_FALSE(PlacementMemoHit());
  EXPECT_TRUE(PlacementMemoHit());
  ASSERT_TRUE(
      model_.live.Copy(node_, model_.fence_closure(), 0, pinned, std::span(ranges).first(1), true));
  EXPECT_TRUE(std::all_of(static_cast<std::byte*>(pinned), static_cast<std::byte*>(pinned) + 16,
                          [](std::byte b) { return b == std::byte{0}; }));
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        node_.scheduler().UnpinPlaces(model_.live.reserved_extents());
        return {};
      },
      "test unpin state places"));
  ASSERT_TRUE(node_.FreePinned(pinned));
}

TEST_F(LiveStateTest, OnlyUsedExtentsAreMappedAndTheirFirstContentsAreZero) {
  EXPECT_TRUE(model_.live.extents().empty());
  EXPECT_EQ(model_.live.reserved_extents().size(), 8);
  EXPECT_EQ(Occupancy(), fixed_);
  const std::array<en::LiveState::Range, 2> ranges = {
      en::LiveState::Range{.region = 0, .offset = 7 * kExtent, .bytes = 16},
      en::LiveState::Range{.region = 0, .offset = (7 * kExtent) + 8, .bytes = 16}};
  auto used = model_.live.Use(node_, ranges);
  ASSERT_TRUE(used) << llmp::test_support::Failed(used).value_or("");
  EXPECT_TRUE(*used);
  EXPECT_EQ(model_.live.extents().size(), 1);
  EXPECT_EQ(Occupancy(), fixed_ + kExtent);
  ASSERT_TRUE(model_.Refresh());
  std::vector<std::byte> copy;
  ASSERT_TRUE(ReadState(copy));
  EXPECT_EQ(copy.size(), 8 * kExtent);
  EXPECT_TRUE(std::ranges::all_of(copy, [](std::byte b) { return b == std::byte{0}; }));
  auto again = model_.live.Use(node_, ranges);
  ASSERT_TRUE(again);
  EXPECT_FALSE(*again);
}

// An admission's estimate (Llm::StateBytesThrough): what used_bytes() would
// be with only these ranges used, each extent once, materializing nothing.
TEST_F(LiveStateTest, UsedBytesOfIsWhatUseWouldLeaveAndMapsNothing) {
  const std::array<en::LiveState::Range, 3> ranges = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16},
      en::LiveState::Range{.region = 0, .offset = 8, .bytes = 16},  // the same extent
      en::LiveState::Range{.region = 0, .offset = (3 * kExtent) + 5, .bytes = kExtent}};
  auto estimate = model_.live.UsedBytesOf(ranges);
  ASSERT_TRUE(estimate) << llmp::test_support::Failed(estimate).value_or("");
  EXPECT_EQ(*estimate, 3 * kExtent);
  EXPECT_TRUE(model_.live.extents().empty());
  EXPECT_EQ(Occupancy(), fixed_);
  ASSERT_TRUE(model_.live.Use(node_, ranges));
  EXPECT_EQ(model_.live.used_bytes(), *estimate);
  const std::array<en::LiveState::Range, 1> outside = {
      en::LiveState::Range{.region = 0, .offset = 8 * kExtent, .bytes = 1}};
  EXPECT_FALSE(model_.live.UsedBytesOf(outside));
}

TEST_F(LiveStateTest, InvalidRangesCannotPartiallyGrowState) {
  const std::array<en::LiveState::Range, 2> ranges = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 1},
      en::LiveState::Range{.region = 0, .offset = 8 * kExtent, .bytes = 1}};
  EXPECT_FALSE(model_.live.Use(node_, ranges));
  EXPECT_TRUE(model_.live.extents().empty());
  EXPECT_EQ(Occupancy(), fixed_);
}

TEST_F(LiveStateTest, GrowthAndEvictionPreserveTheInitializedRangesAtTheirAddresses) {
  const std::uint64_t address = model_.live.base(0);
  const std::array<en::LiveState::Range, 1> first = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, first));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream stream) {
        return pr::FillAsync(stream, en::support::Pointer(address), 0x5A, kExtent).ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "test pattern", 0));
  const std::array<en::LiveState::Range, 1> later = {
      en::LiveState::Range{.region = 0, .offset = 4 * kExtent, .bytes = kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, later));
  EXPECT_EQ(model_.live.base(0), address);
  EXPECT_EQ(model_.live.extents().size(), 2);
  ASSERT_TRUE(node_.Evict(model_.live.extents()));
  EXPECT_EQ(Occupancy(), fixed_);
  ASSERT_TRUE(model_.Refresh());
  std::vector<std::byte> copy;
  ASSERT_TRUE(ReadState(copy));
  EXPECT_TRUE(std::all_of(copy.begin(), copy.begin() + kExtent,
                          [](std::byte b) { return b == std::byte{0x5A}; }));
  EXPECT_TRUE(std::all_of(copy.begin() + kExtent, copy.end(),
                          [](std::byte b) { return b == std::byte{0}; }));
  // Two live pages; the read's pinned copy went with the read.
  EXPECT_EQ(Occupancy(), fixed_ + (2 * kExtent));
}

TEST_F(LiveStateTest, ClearReleasesResidentAndSavedPagesAndRegrowthStartsWithZeros) {
  const std::array<en::LiveState::Range, 1> first = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, first));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream stream) {
        return pr::FillAsync(stream, en::support::Pointer(model_.live.base(0)), 0x5A, kExtent).ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "test pattern", 0));
  ASSERT_TRUE(node_.Evict(model_.live.extents()));
  const std::array<en::LiveState::Range, 1> second = {
      en::LiveState::Range{.region = 0, .offset = 4 * kExtent, .bytes = kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, second));
  ASSERT_TRUE(model_.Refresh());
  const auto used = model_.live.extents();
  ASSERT_TRUE(node_.Evict({used.front()}));
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "clear test"));
  EXPECT_TRUE(model_.live.extents().empty());
  EXPECT_EQ(Occupancy(), fixed_);
  ASSERT_TRUE(model_.live.Use(node_, first));
  ASSERT_TRUE(model_.Refresh());
  std::vector<std::byte> copy;
  ASSERT_TRUE(ReadState(copy));
  EXPECT_TRUE(std::ranges::all_of(copy, [](std::byte b) { return b == std::byte{0}; }));
}

// A clear zeroed for reuse keeps resident backing out of the state: the
// slot holds nothing, earlier closures and the saved copy cannot return,
// and growth takes the same backing back with no load.
TEST_F(LiveStateTest, ZeroedClearKeepsBackingOutsideTheStateAndGrowthTakesItBack) {
  const std::array<en::LiveState::Range, 2> both = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 1},
      en::LiveState::Range{.region = 0, .offset = 4 * kExtent, .bytes = 1}};
  ASSERT_TRUE(model_.live.Use(node_, both));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(Pattern(0x5A));
  // Written back and restored: the place saved these contents.
  ASSERT_TRUE(node_.Evict(model_.live.extents()));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_EQ(Contents(0), std::byte{0x5A});
  const auto ids = model_.live.extents();
  const llmp::catalog::Closure stale = model_.fence_closure();
  const std::uint64_t backing = Describe(ids.front()).backing_generation;
  const std::uint64_t occupied = Occupancy();
  auto zeroed = model_.live.ZeroForReuse(node_, model_.fence_closure(), 0);
  ASSERT_TRUE(zeroed) << llmp::test_support::Failed(zeroed).value_or("");
  EXPECT_TRUE(*zeroed);
  ASSERT_TRUE(model_.live.DiscardGrowingState(node_, true));
  EXPECT_TRUE(model_.live.extents().empty());
  EXPECT_EQ(model_.live.used_bytes(), 0U);
  EXPECT_EQ(model_.live.kept_extents(), ids);
  EXPECT_EQ(Occupancy(), occupied);
  EXPECT_TRUE(Describe(ids.front()).discarded);
  EXPECT_FALSE(node_.Job(
      stale, [](pr::NativeStream) { return llmp::scheduler::JobResult::kQueued; }, "stale closure",
      0));
  ASSERT_TRUE(model_.live.Use(node_, both));
  EXPECT_EQ(model_.live.extents(), ids);
  EXPECT_TRUE(model_.live.kept_extents().empty());
  EXPECT_EQ(Describe(ids.front()).backing_generation, backing);
  EXPECT_FALSE(Describe(ids.front()).discarded);
  EXPECT_EQ(Occupancy(), occupied);
  ASSERT_TRUE(model_.Refresh());
  EXPECT_TRUE(AllZero());
  // The saved copy is gone and the generation moved: an "unchanged"
  // eviction writes, and the restore is still zero.
  ASSERT_TRUE(node_.Evict(model_.live.extents(), {.unchanged = true}));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_TRUE(AllZero());
}

// Kept backing is a free victim; reclaimed, growth loads zeros as before.
// Anything changing the state between the zeroing and the discard cancels
// the keep, and a discard not zeroed for reuse releases kept backing too.
TEST_F(LiveStateTest, KeptBackingIsReclaimableAndOnlyAnUnchangedZeroingKeepsIt) {
  const std::array<en::LiveState::Range, 2> both = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 1},
      en::LiveState::Range{.region = 0, .offset = 4 * kExtent, .bytes = 1}};
  ASSERT_TRUE(model_.live.Use(node_, both));
  ASSERT_TRUE(model_.Refresh());
  const auto ids = model_.live.extents();
  ASSERT_TRUE(Pattern(0x5A));
  ASSERT_TRUE(model_.live.ZeroForReuse(node_, model_.fence_closure(), 0).value_or(false));
  ASSERT_TRUE(model_.live.DiscardGrowingState(node_, true));
  ASSERT_TRUE(node_.Evict(model_.live.kept_extents()));  // as the reclaim order would
  EXPECT_TRUE(Released(ids));
  ASSERT_TRUE(model_.live.Use(node_, both));
  EXPECT_TRUE(model_.live.kept_extents().empty());
  ASSERT_TRUE(model_.Refresh());
  EXPECT_TRUE(AllZero());
  // Grown after the zeroing: the discard evicts everything.
  ASSERT_TRUE(Pattern(0x5A));
  ASSERT_TRUE(model_.live.ZeroForReuse(node_, model_.fence_closure(), 0).value_or(false));
  const std::array<en::LiveState::Range, 1> third = {
      en::LiveState::Range{.region = 0, .offset = 6 * kExtent, .bytes = 1}};
  ASSERT_TRUE(model_.live.Use(node_, third));
  ASSERT_TRUE(model_.live.DiscardGrowingState(node_, true));
  EXPECT_TRUE(model_.live.kept_extents().empty());
  EXPECT_TRUE(Released(model_.live.reserved_extents()));
  // A nonresident extent: no zeroing, the discard evicts as before.
  ASSERT_TRUE(model_.live.Use(node_, both));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.Evict({model_.live.extents().front()}));
  auto declined = model_.live.ZeroForReuse(node_, model_.fence_closure(), 0);
  ASSERT_TRUE(declined);
  EXPECT_FALSE(*declined);
  ASSERT_TRUE(model_.live.DiscardGrowingState(node_, true));
  EXPECT_TRUE(model_.live.kept_extents().empty());
  EXPECT_TRUE(Released(model_.live.reserved_extents()));
  // Zeroed, but the discard does not ask to keep: released.
  ASSERT_TRUE(model_.live.Use(node_, both));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(model_.live.ZeroForReuse(node_, model_.fence_closure(), 0).value_or(false));
  ASSERT_TRUE(model_.live.DiscardGrowingState(node_));
  EXPECT_TRUE(model_.live.kept_extents().empty());
  EXPECT_TRUE(Released(model_.live.reserved_extents()));
  // Kept, half taken back, then discarded plainly: all released.
  ASSERT_TRUE(model_.live.Use(node_, both));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(model_.live.ZeroForReuse(node_, model_.fence_closure(), 0).value_or(false));
  ASSERT_TRUE(model_.live.DiscardGrowingState(node_, true));
  ASSERT_TRUE(model_.live.Use(node_, std::span(both).first(1)));
  EXPECT_EQ(model_.live.kept_extents().size(), 1);
  ASSERT_TRUE(model_.live.DiscardGrowingState(node_));
  EXPECT_TRUE(model_.live.kept_extents().empty());
  EXPECT_TRUE(Released(model_.live.reserved_extents()));
}

TEST_F(LiveStateTest, TrimDiscardsSavedTailAndRegrowthCannotRestoreItsOldContents) {
  const std::array<en::LiveState::Range, 2> both = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 1},
      en::LiveState::Range{.region = 0, .offset = 4 * kExtent, .bytes = 1}};
  ASSERT_TRUE(model_.live.Use(node_, both));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream native) {
        return pr::FillAsync(native, en::support::Pointer(model_.live.base(0)), 0x5A, kExtent)
                           .ok() &&
                       pr::FillAsync(native,
                                     en::support::Pointer(model_.live.base(0) + (4 * kExtent)),
                                     0x7B, kExtent)
                           .ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "trim patterns", 0));
  ASSERT_TRUE(node_.Evict(model_.live.extents()));
  ASSERT_TRUE(model_.live.Retain(node_, std::span(both).first(1)));
  EXPECT_EQ(model_.live.extents().size(), 1);
  ASSERT_TRUE(model_.live.Use(node_, both));
  ASSERT_TRUE(model_.Refresh());
  std::vector<std::byte> copy;
  ASSERT_TRUE(ReadState(copy));
  EXPECT_EQ(copy.front(), std::byte{0x5A});
  EXPECT_TRUE(std::ranges::all_of(std::span(copy).subspan(4 * kExtent, kExtent),
                                  [](std::byte b) { return b == std::byte{0}; }));
}

TEST_F(LiveStateTest, PackedSnapshotCopiesOnlyNamedPagesAndDynamicPinnedStagingRetires) {
  const std::array<en::LiveState::Range, 1> tail = {
      en::LiveState::Range{.region = 0, .offset = 7 * kExtent, .bytes = 16}};
  ASSERT_TRUE(model_.live.Use(node_, tail));
  ASSERT_TRUE(model_.Refresh());
  std::vector<llmp::catalog::ExtentId> staging;
  auto host = node_.Pinned(256, 0, staging);
  ASSERT_TRUE(host);
  EXPECT_EQ(Occupancy(), fixed_ + kExtent + 256);
  std::ranges::fill(std::span(static_cast<std::byte*>(*host), 256), std::byte{0x6C});
  ASSERT_TRUE(model_.live.Copy(node_, model_.fence_closure(), 0, *host, tail, false));
  std::ranges::fill(std::span(static_cast<std::byte*>(*host), 256), std::byte{0});
  ASSERT_TRUE(model_.live.Copy(node_, model_.fence_closure(), 0, *host, tail, true));
  EXPECT_TRUE(std::ranges::all_of(std::span(static_cast<std::byte*>(*host), 16),
                                  [](std::byte b) { return b == std::byte{0x6C}; }));
  EXPECT_EQ(static_cast<std::byte*>(*host)[16], std::byte{0});
  llmp::catalog::ResourceId resource;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        const std::array<llmp::catalog::Range, 1> ranges = {llmp::catalog::Range{
            .extent = staging.front(), .offset = Bytes(0), .length = Bytes(16)}};
        auto added = node_.catalog().AddResource(ranges);
        if (!added) {
          return std::unexpected("test pinned resource");
        }
        resource = *added;
        return {};
      },
      "test pinned resource"));
  EXPECT_FALSE(node_.FreePinned(*host));
  EXPECT_EQ(Occupancy(), fixed_ + kExtent + 256);
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        return node_.catalog().RemoveResource(resource) ? en::Status{}
                                                        : std::unexpected("test pinned removal");
      },
      "removing test pinned resource"));
  ASSERT_TRUE(node_.FreePinned(*host));
  EXPECT_EQ(Occupancy(), fixed_ + kExtent);
  EXPECT_FALSE(node_.FreePinned(*host));
}

class LowCapacityStateTest : public LiveStateTest {
 protected:
  std::uint64_t BudgetExtents() const override { return 1; }
};

TEST_F(LowCapacityStateTest, OptionalPreparationRefusesHeadroomWithoutReclaimOrOverflow) {
  const std::array first = {en::LiveState::Range{0, 0, 16}};
  ASSERT_TRUE(model_.live.Use(node_, first));
  ASSERT_TRUE(model_.Refresh());
  std::uint64_t reclaims = 0;
  node_.SetReclaimer(
      [&](std::uint64_t, en::PagedNode::ReclaimFor, std::span<const llmp::catalog::ExtentId>) {
        ++reclaims;
        return 0U;
      });
  const auto counted = node_.host_counted();
  const std::array next = {en::LiveState::Range{0, kExtent, 16}};
  auto prepared = model_.live.Prepare(node_, next);
  ASSERT_TRUE(prepared);
  EXPECT_FALSE(*prepared);
  EXPECT_FALSE(node_.TryChargeHost(UINT64_MAX));
  EXPECT_EQ(reclaims, 0U);
  EXPECT_EQ(node_.host_counted(), counted);
  EXPECT_EQ(Occupancy(), fixed_ + kExtent);
  EXPECT_EQ(model_.live.preparation_stats().submitted, 0U);
  node_.SetReclaimer({});
}

class KeptPreparationStateTest : public LiveStateTest {
 protected:
  std::filesystem::path directory_;
  en::Status RegisterState(const std::filesystem::path& scratch) override {
    directory_ = scratch / ("kept-prepare-" + std::to_string(::getpid()));
    auto dir = llmp::platform::OpenPrivateDirectory(-1, directory_.c_str());
    if (!dir) return std::unexpected("test kept directory");
    auto file = llmp::platform::OpenPrivateFile(*dir, "state",
                                                {.write = true, .create = true, .truncate = true});
    if (!file) {
      (void)::close(*dir);
      return std::unexpected("test kept file");
    }
    const char value = 0x5A;
    const bool wrote = ::ftruncate(file->fd, static_cast<off_t>(8 * kExtent)) == 0 &&
                       ::pwrite(file->fd, &value, 1, static_cast<off_t>(4 * kExtent + 7)) == 1;
    (void)::close(file->fd);
    auto registered =
        wrote ? model_.live.RegisterSpill(
                    node_, {.directory = {}, .dir = *dir, .name = "state", .keep = true})
              : en::Status{std::unexpected("test kept contents")};
    (void)::close(*dir);
    return registered;
  }
  void TearDown() override {
    LiveStateTest::TearDown();
    std::filesystem::remove_all(directory_);
  }
};

TEST_F(KeptPreparationStateTest, PreparationSkipsRestartSourceAndOrdinaryUseReadsItsBytes) {
  const std::array next = {en::LiveState::Range{0, 4 * kExtent, 16}};
  auto prepared = model_.live.Prepare(node_, next);
  ASSERT_TRUE(prepared);
  EXPECT_FALSE(*prepared);
  EXPECT_EQ(model_.live.preparation_stats().submitted, 0U);
  EXPECT_TRUE(Released(model_.live.reserved_extents()));
  ASSERT_TRUE(model_.live.Use(node_, next));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_EQ(Contents(4 * kExtent + 7), std::byte{0x5A});
}

TEST_F(LowCapacityStateTest, CleanCapacityRefusalPreservesTheExistingPrefix) {
  const std::array<en::LiveState::Range, 1> first = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  ASSERT_TRUE(model_.live.Use(node_, first));
  ASSERT_TRUE(model_.Refresh());
  const std::array<en::LiveState::Range, 1> next = {
      en::LiveState::Range{.region = 0, .offset = kExtent, .bytes = 16}};
  EXPECT_FALSE(model_.live.Use(node_, next));
  EXPECT_TRUE(model_.live.Usable());
  EXPECT_EQ(model_.live.extents().size(), 1);
  EXPECT_EQ(Occupancy(), fixed_ + kExtent);
  std::vector<llmp::catalog::ExtentId> staging;
  EXPECT_FALSE(node_.Pinned(256, 0, staging));
  EXPECT_TRUE(staging.empty());
}

// The refusal a cohort may wait out (Llm::StateRefusedFor, the runners'
// Slot::state_refused) is typed: only the budget's refusal of a growth,
// the state usable as it was; never an invalid range's.
TEST_F(LowCapacityStateTest, OnlyTheBudgetsRefusalIsTypedAsCapacity) {
  const std::array<en::LiveState::Range, 1> first = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  bool over_budget = true;
  ASSERT_TRUE(model_.live.Use(node_, first, nullptr, &over_budget));
  EXPECT_FALSE(over_budget);
  ASSERT_TRUE(model_.Refresh());
  const std::array<en::LiveState::Range, 1> next = {
      en::LiveState::Range{.region = 0, .offset = kExtent, .bytes = 16}};
  EXPECT_FALSE(model_.live.Use(node_, next, nullptr, &over_budget));
  EXPECT_TRUE(over_budget);
  EXPECT_TRUE(model_.live.Usable());
  const std::array<en::LiveState::Range, 1> outside = {
      en::LiveState::Range{.region = 0, .offset = 8 * kExtent, .bytes = 16}};
  EXPECT_FALSE(model_.live.Use(node_, outside, nullptr, &over_budget));
  EXPECT_FALSE(over_budget);
  // Once the held state is released, the same growth fits.
  ASSERT_TRUE(model_.live.DiscardGrowingState(node_));
  ASSERT_TRUE(model_.Refresh());
  EXPECT_TRUE(model_.live.Use(node_, next, nullptr, &over_budget));
  EXPECT_FALSE(over_budget);
}

TEST_F(LiveStateTest, DiskCheckpointRestoresTheWholeMutablePageAndDropsNewTailPages) {
  const std::array<en::LiveState::Range, 1> prefix = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 3 * kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, prefix));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream stream) {
        return pr::FillAsync(stream, en::support::Pointer(model_.live.base(0)), 0x21, 3 * kExtent)
                       .ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "checkpoint prefix", 0));
  const auto footprint = model_.live.used_ranges();
  const std::array<en::LiveState::Range, 1> writes = {en::LiveState::Range{
      .region = 0, .offset = (2 * kExtent) + 256, .bytes = (6 * kExtent) - 256}};
  auto pages = en::CheckpointPages(footprint, writes);
  ASSERT_TRUE(pages);
  ASSERT_EQ(pages->size(), 1);
  EXPECT_EQ(pages->front().bytes, kExtent);
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  auto checkpoint = en::CheckpointFile::Capture(
      node_, directory, *pages,
      [&](void* host, std::span<const en::LiveState::Range> ranges,
          en::LiveState::CopyRetirement* retirement) {
        return model_.live.Copy(node_, model_.fence_closure(), 0, host, ranges, true, retirement);
      });
  ASSERT_TRUE(checkpoint);
  EXPECT_EQ(Occupancy(), fixed_ + (3 * kExtent));  // staging is gone between turns
  const std::array<en::LiveState::Range, 1> grown = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 5 * kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, grown));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream stream) {
        return pr::FillAsync(stream, en::support::Pointer(model_.live.base(0) + (2 * kExtent)),
                             0x62, 3 * kExtent)
                       .ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "a newer branch", 0));
  ASSERT_TRUE(node_.Evict(model_.live.extents()));
  auto restored = checkpoint->Restore(
      node_,
      [&]() -> en::Status {
        if (auto retained = model_.live.Retain(node_, footprint); !retained) {
          return retained;
        }
        return model_.Refresh();
      },
      [&](void* host, std::span<const en::LiveState::Range> ranges,
          en::LiveState::CopyRetirement* retirement) {
        return model_.live.Copy(node_, model_.fence_closure(), 0, host, ranges, false, retirement);
      });
  ASSERT_TRUE(restored);
  EXPECT_EQ(model_.live.extents().size(), 3);
  std::vector<std::byte> copy;
  ASSERT_TRUE(ReadState(copy));
  EXPECT_TRUE(std::ranges::all_of(std::span(copy).first(3 * kExtent),
                                  [](std::byte b) { return b == std::byte{0x21}; }));
  EXPECT_TRUE(std::ranges::all_of(std::span(copy).subspan(3 * kExtent),
                                  [](std::byte b) { return b == std::byte{0}; }));
}

TEST_F(LiveStateTest, DiskCheckpointPadsFileTransfersButRestoresOnlyLogicalBytes) {
  const std::array<en::LiveState::Range, 2> ranges = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 123},
      en::LiveState::Range{.region = 0, .offset = kExtent, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  auto checkpoint = en::CheckpointFile::Capture(
      node_, directory, ranges,
      [](void* host, std::span<const en::LiveState::Range> page,
         en::LiveState::CopyRetirement*) -> en::Status {
        std::memset(host, page.front().offset == 0 ? 0x35 : 0x72, page.front().bytes);
        return {};
      });
  ASSERT_TRUE(checkpoint);
  EXPECT_EQ(checkpoint->bytes(), 139);
  std::size_t copied = 0;
  auto restored = checkpoint->Restore(
      node_, [] { return en::Status{}; },
      [&](void* host, std::span<const en::LiveState::Range> page,
          en::LiveState::CopyRetirement*) -> en::Status {
        const auto want = page.front().offset == 0 ? std::byte{0x35} : std::byte{0x72};
        EXPECT_TRUE(
            std::ranges::all_of(std::span(static_cast<const std::byte*>(host), page.front().bytes),
                                [&](std::byte byte) { return byte == want; }));
        copied += page.front().bytes;
        return {};
      });
  ASSERT_TRUE(restored);
  EXPECT_EQ(copied, 139);
  EXPECT_EQ(Occupancy(), fixed_);
}

TEST_F(LiveStateTest, CheckpointMutableRangesCapturesOnlyMutableSubrangesAndRestores) {
  const std::array<en::LiveState::Range, 1> prefix = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 3 * kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, prefix));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream stream) {
        return pr::FillAsync(stream, en::support::Pointer(model_.live.base(0)), 0x33, 3 * kExtent)
                       .ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "checkpoint prefix", 0));
  const auto footprint = model_.live.used_ranges();
  ASSERT_EQ(footprint.size(), 3U);

  // Writes overlap only 4 KiB and 8 KiB subranges in the 3rd extent (offset 2 * kExtent):
  const std::array<en::LiveState::Range, 2> writes = {
      en::LiveState::Range{.region = 0, .offset = (2 * kExtent) + 256, .bytes = 4096},
      en::LiveState::Range{.region = 0, .offset = (2 * kExtent) + 65536, .bytes = 8192},
  };

  auto whole_pages = en::CheckpointPages(footprint, writes);
  ASSERT_TRUE(whole_pages);
  ASSERT_EQ(whole_pages->size(), 1U);
  EXPECT_EQ(whole_pages->front().offset, 2 * kExtent);
  EXPECT_EQ(whole_pages->front().bytes, kExtent);

  auto mutable_ranges = en::CheckpointMutableRanges(footprint, writes);
  ASSERT_TRUE(mutable_ranges);
  ASSERT_EQ(mutable_ranges->size(), 2U);
  EXPECT_EQ((*mutable_ranges)[0].offset, (2 * kExtent) + 256);
  EXPECT_EQ((*mutable_ranges)[0].bytes, 4096U);
  EXPECT_EQ((*mutable_ranges)[1].offset, (2 * kExtent) + 65536);
  EXPECT_EQ((*mutable_ranges)[1].bytes, 8192U);

  auto comparison = en::MeasureMutableVsWholePageBytes(footprint, writes);
  ASSERT_TRUE(comparison);
  EXPECT_EQ(comparison->whole_page_count, 1U);
  EXPECT_EQ(comparison->whole_page_logical_bytes, kExtent);
  EXPECT_EQ(comparison->whole_page_file_bytes, kExtent);
  EXPECT_EQ(comparison->mutable_range_count, 2U);
  EXPECT_EQ(comparison->mutable_logical_bytes, 12288U);
  EXPECT_EQ(comparison->mutable_file_bytes, 12288U);

  // Write distinct byte patterns into the device subranges
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream stream) {
        if (!pr::FillAsync(stream, en::support::Pointer(model_.live.base(0) + (2 * kExtent) + 256),
                           0xAA, 4096)
                 .ok()) {
          return llmp::scheduler::JobResult::kUnknown;
        }
        return pr::FillAsync(stream,
                             en::support::Pointer(model_.live.base(0) + (2 * kExtent) + 65536),
                             0xBB, 8192)
                       .ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "fill mutable ranges", 0));

  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  std::size_t active_capture_windows = 0;
  auto checkpoint = en::CheckpointFile::CaptureWriteBehind(
      node_, directory, *mutable_ranges,
      [&](void* host, std::span<const en::LiveState::Range> ranges,
          en::LiveState::CopyRetirement* retirement) {
        return model_.live.Copy(node_, model_.fence_closure(), 0, host, ranges, true, retirement);
      },
      {}, &active_capture_windows);
  ASSERT_TRUE(checkpoint);
  EXPECT_EQ(active_capture_windows, 2U);
  EXPECT_EQ(checkpoint->ranges().size(), 2U);
  EXPECT_EQ(checkpoint->digests().size(), 2U);

  // Overwrite the ranges on device with garbage
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream stream) {
        return pr::FillAsync(stream, en::support::Pointer(model_.live.base(0) + (2 * kExtent)),
                             0xFF, kExtent)
                       .ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "corrupt with garbage", 0));

  // Restore using pipelined double-buffered restore
  std::size_t active_restore_windows = 0;
  auto restored = checkpoint->RestorePipelined(
      node_, [&]() -> en::Status { return model_.Refresh(); },
      [&](void* host, std::span<const en::LiveState::Range> ranges,
          en::LiveState::CopyRetirement* retirement) {
        return model_.live.Copy(node_, model_.fence_closure(), 0, host, ranges, false, retirement);
      },
      {}, &active_restore_windows);
  ASSERT_TRUE(restored);
  EXPECT_EQ(active_restore_windows, 2U);

  // Read back the restored device memory to host and verify
  std::vector<std::byte> readback(kExtent);
  const std::array<en::LiveState::Range, 1> extent_read = {
      en::LiveState::Range{.region = 0, .offset = 2 * kExtent, .bytes = kExtent}};
  ASSERT_TRUE(model_.live.Copy(node_, model_.fence_closure(), 0, readback.data(), extent_read, true,
                               nullptr));
  EXPECT_EQ(readback[256], std::byte{0xAA});
  EXPECT_EQ(readback[256 + 4095], std::byte{0xAA});
  EXPECT_EQ(readback[65536], std::byte{0xBB});
  EXPECT_EQ(readback[65536 + 8191], std::byte{0xBB});
  EXPECT_EQ(readback[0], std::byte{0xFF});
}

TEST_F(LowCapacityStateTest, OptionalCheckpointAllocationRefusesBeforeStateMutation) {
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  ASSERT_TRUE(model_.live.Use(node_, range));
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  bool copied = false;
  auto checkpoint = en::CheckpointFile::Capture(node_, directory, range,
                                                [&](void*, std::span<const en::LiveState::Range>,
                                                    en::LiveState::CopyRetirement*) -> en::Status {
                                                  copied = true;
                                                  return {};
                                                });
  ASSERT_FALSE(checkpoint);
  EXPECT_FALSE(checkpoint.error().invalid_state);
  EXPECT_FALSE(copied);
  EXPECT_TRUE(model_.live.Usable());
  EXPECT_EQ(Occupancy(), fixed_ + kExtent);
}

TEST_F(LiveStateTest, FailedCheckpointDeviceCopyRetainsItsOriginalStagingAllocation) {
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  auto checkpoint =
      en::CheckpointFile::Capture(node_, directory, range,
                                  [](void*, std::span<const en::LiveState::Range>,
                                     en::LiveState::CopyRetirement* retirement) -> en::Status {
                                    *retirement = en::LiveState::CopyRetirement::kUnproven;
                                    return std::unexpected("copy completion is unknown");
                                  });
  ASSERT_FALSE(checkpoint);
  EXPECT_TRUE(checkpoint.error().invalid_state);
  EXPECT_EQ(node_.kept_pinned(), 1);
  EXPECT_EQ(Occupancy(), fixed_ + kExtent + llmp::platform::kDirectIoAlignment);
}

TEST_F(LiveStateTest, CheckpointCopyRefusedBeforeItRanFreesItsStaging) {
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  auto checkpoint =
      en::CheckpointFile::Capture(node_, directory, range,
                                  [](void*, std::span<const en::LiveState::Range>,
                                     en::LiveState::CopyRetirement*) -> en::Status {
                                    return std::unexpected("the copy was refused before it ran");
                                  });
  ASSERT_FALSE(checkpoint);
  EXPECT_EQ(node_.kept_pinned(), 0);  // proven: nothing can reach it, so it is freed
  EXPECT_EQ(Occupancy(), fixed_);
}

TEST_F(LiveStateTest, CancelledCheckpointCaptureDropsItsCandidateAfterTheCurrentPage) {
  const std::array<en::LiveState::Range, 2> ranges = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16},
      en::LiveState::Range{.region = 0, .offset = kExtent, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  std::size_t copied = 0;
  auto checkpoint = en::CheckpointFile::Capture(
      node_, directory, ranges,
      [&](void* host, std::span<const en::LiveState::Range>,
          en::LiveState::CopyRetirement*) -> en::Status {
        std::memset(host, 0x45, 16);
        ++copied;
        return {};
      },
      [&]() { return copied == 0; });
  ASSERT_FALSE(checkpoint);
  EXPECT_TRUE(checkpoint.error().cancelled);
  EXPECT_FALSE(checkpoint.error().invalid_state);
  EXPECT_EQ(copied, 1);
  EXPECT_EQ(Occupancy(), fixed_);
  EXPECT_EQ(node_.kept_pinned(), 0);
}

TEST_F(LiveStateTest, RestoreCancellationReportsWhetherTheBranchNeedsClearing) {
  const std::array<en::LiveState::Range, 2> ranges = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16},
      en::LiveState::Range{.region = 0, .offset = kExtent, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  auto checkpoint =
      en::CheckpointFile::Capture(node_, directory, ranges,
                                  [](void* host, std::span<const en::LiveState::Range>,
                                     en::LiveState::CopyRetirement*) -> en::Status {
                                    std::memset(host, 0x45, 16);
                                    return {};
                                  });
  ASSERT_TRUE(checkpoint);
  bool prepared = false;
  std::size_t copied = 0;
  const auto prepare = [&]() -> en::Status {
    prepared = true;
    return {};
  };
  const auto copy = [&](void* host, std::span<const en::LiveState::Range>,
                        en::LiveState::CopyRetirement*) -> en::Status {
    EXPECT_EQ(static_cast<const std::byte*>(host)[0], std::byte{0x45});
    ++copied;
    return {};
  };
  auto early = checkpoint->Restore(node_, prepare, copy, [] { return false; });
  ASSERT_FALSE(early);
  EXPECT_TRUE(early.error().cancelled);
  EXPECT_FALSE(early.error().invalid_state);
  EXPECT_FALSE(prepared);
  EXPECT_EQ(copied, 0);
  auto partial = checkpoint->Restore(node_, prepare, copy, [&]() { return copied == 0; });
  ASSERT_FALSE(partial);
  EXPECT_TRUE(partial.error().cancelled);
  EXPECT_TRUE(partial.error().invalid_state);
  EXPECT_TRUE(prepared);
  EXPECT_EQ(copied, 1);
  EXPECT_EQ(Occupancy(), fixed_);
  EXPECT_EQ(node_.kept_pinned(), 0);
  copied = 0;
  ASSERT_TRUE(checkpoint->Restore(node_, prepare, copy));
  EXPECT_EQ(copied, 2);  // the immutable checkpoint remains usable
}

TEST_F(LiveStateTest, CheckpointCaptureHashesInlineAndRestoreRefusesCorruptPages) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory =
      std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH")) / "checkpoint-corrupt-pages";
  std::filesystem::create_directories(directory);
  int dir_fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  ASSERT_GE(dir_fd, 0);

  const std::array<en::LiveState::Range, 2> ranges = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 4096},
      en::LiveState::Range{.region = 0, .offset = 2097152, .bytes = 4096},
  };
  const std::string name = "slot-1.turn-1.state";
  en::CheckpointFile::Place place{
      .directory = directory,
      .dir = dir_fd,
      .name = name,
  };

  std::vector<std::vector<std::byte>> page_contents(2);
  page_contents[0].resize(4096, std::byte{0x42});
  page_contents[1].resize(4096, std::byte{0x73});

  auto checkpoint =
      en::CheckpointFile::Capture(node_, place, ranges,
                                  [&](void* host, std::span<const en::LiveState::Range> r,
                                      en::LiveState::CopyRetirement*) -> en::Status {
                                    const std::size_t idx = (r[0].offset == 0) ? 0 : 1;
                                    std::memcpy(host, page_contents[idx].data(), 4096);
                                    return {};
                                  });
  ASSERT_TRUE(checkpoint);
  ASSERT_EQ(checkpoint->digests().size(), 2U);
  EXPECT_EQ(checkpoint->digests()[0], llmp::base::Xxh3_128(page_contents[0]));
  EXPECT_EQ(checkpoint->digests()[1], llmp::base::Xxh3_128(page_contents[1]));

  const std::filesystem::path file_path = directory / name;
  const auto mutate_byte = [&](std::uint64_t offset, std::uint8_t byte) {
    int fd = ::open(file_path.c_str(), O_WRONLY | O_CLOEXEC);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::pwrite(fd, &byte, 1, static_cast<off_t>(offset)), 1);
    ::close(fd);
  };

  // 1. Corrupt byte 0 of page 0 on disk.
  mutate_byte(0, 0x99);
  bool prepared = false;
  std::size_t copied = 0;
  const auto prepare = [&]() -> en::Status {
    prepared = true;
    return {};
  };
  const auto copy = [&](void*, std::span<const en::LiveState::Range>,
                        en::LiveState::CopyRetirement*) -> en::Status {
    ++copied;
    return {};
  };

  auto res0 = checkpoint->Restore(node_, prepare, copy);
  ASSERT_FALSE(res0);
  EXPECT_FALSE(res0.error().invalid_state);
  EXPECT_FALSE(prepared);
  EXPECT_EQ(copied, 0U);

  // Restore page 0 byte.
  mutate_byte(0, 0x42);

  // 2. Corrupt byte 0 of page 1 on disk (offset 4096).
  mutate_byte(4096, 0x99);
  prepared = false;
  copied = 0;

  auto res1 = checkpoint->Restore(node_, prepare, copy);
  ASSERT_FALSE(res1);
  EXPECT_TRUE(res1.error().invalid_state);
  EXPECT_TRUE(prepared);
  EXPECT_EQ(copied, 1U);

  // Restore page 1 byte.
  mutate_byte(4096, 0x73);
  prepared = false;
  copied = 0;

  auto res2 = checkpoint->Restore(node_, prepare, copy);
  ASSERT_TRUE(res2);
  EXPECT_TRUE(prepared);
  EXPECT_EQ(copied, 2U);

  ::close(dir_fd);
  std::filesystem::remove_all(directory);
}

class CheckpointCapacityStateTest : public LiveStateTest {
 protected:
  std::uint64_t BudgetExtents() const override { return 2; }
};

TEST_F(CheckpointCapacityStateTest, RestoreStagingRefusalLeavesTheBranchUntouched) {
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  auto checkpoint =
      en::CheckpointFile::Capture(node_, directory, range,
                                  [](void* host, std::span<const en::LiveState::Range>,
                                     en::LiveState::CopyRetirement*) -> en::Status {
                                    std::memset(host, 0, 16);
                                    return {};
                                  });
  ASSERT_TRUE(checkpoint);
  ASSERT_TRUE(model_.live.Use(node_, range));
  bool prepared = false;
  auto restored = checkpoint->Restore(
      node_,
      [&]() -> en::Status {
        prepared = true;
        return {};
      },
      [](void*, std::span<const en::LiveState::Range>, en::LiveState::CopyRetirement*) {
        return en::Status{};
      });
  ASSERT_FALSE(restored);
  EXPECT_FALSE(restored.error().invalid_state);
  EXPECT_FALSE(prepared);
  EXPECT_TRUE(model_.live.Usable());
  EXPECT_EQ(Occupancy(), fixed_ + kExtent);
}

// A budget full of what the reclaim order can give back (plans and graphs
// charged past their floor, PagedNode::ChargeHost) never refuses a turn
// checkpoint: its staging has the node's reclaimer free room first.
TEST_F(CheckpointCapacityStateTest, ABudgetFullOfPlansAndGraphsStillCheckpoints) {
  node_.SetHostFloor(0);
  ASSERT_TRUE(node_.ChargeHost(2 * kExtent, true));
  EXPECT_EQ(Occupancy(), fixed_ + (2 * kExtent));
  std::uint64_t asked = 0;
  node_.SetReclaimer([&](std::uint64_t needed, en::PagedNode::ReclaimFor what,
                         std::span<const llmp::catalog::ExtentId>) {
    EXPECT_EQ(what, en::PagedNode::ReclaimFor::kStaging);  // a state need: whole
    asked += needed;
    const std::uint64_t freed =
        std::min(node_.host_counted(), (needed + kExtent - 1) / kExtent * kExtent);
    node_.UnchargeHost(freed);
    return freed;
  });
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  auto checkpoint =
      en::CheckpointFile::Capture(node_, directory, range,
                                  [](void* host, std::span<const en::LiveState::Range>,
                                     en::LiveState::CopyRetirement*) -> en::Status {
                                    std::memset(host, 0x5a, 16);
                                    return {};
                                  });
  ASSERT_TRUE(checkpoint);
  EXPECT_GT(asked, 0U);
  node_.SetReclaimer({});
}

// RE-155: the reclaim order offers plans and graphs only up to what the
// node says they can give back (PagedNode::host_reclaimable). Outside a
// host charge that is the charge past the floor; inside one (a plan or a
// graph past the free budget, ChargeHost) it is the charge the counted and
// new bytes would need: freeing plans below the floor then shrinks it, and
// a dropped plan gives back what it fell. The ask is the shortfall in
// whole extents, so the real order (memory::RunReclaim with the runtime's
// limit, Server::Reclamation) finds the old plan enough. Capped at the
// current charge (0 here) the order had nothing to take, and the plan was
// forced past the budget (or a graph refused) beside plans it could
// displace.
TEST_F(CheckpointCapacityStateTest, AHostChargesReclaimMayTakePlansBelowTheFloor) {
  using llmp::memory::ReclaimCandidate;
  using llmp::memory::ReclaimKind;
  node_.SetHostFloor(3 * (kExtent / 2));           // 3 MiB
  ASSERT_TRUE(node_.SetTokenCharge(2 * kExtent));  // the budget full of other memory
  ASSERT_TRUE(node_.ChargeHost(kExtent, true));    // an old plan, below the floor
  EXPECT_EQ(node_.host_charged(), 0U);
  EXPECT_EQ(node_.host_reclaimable(), 0U);
  bool old_plan = true;
  std::uint64_t asked = 0;
  std::uint64_t reclaimable = 0;
  // The old plan, and idle weights the order would take were it not offered.
  const auto gather = [&](std::vector<ReclaimCandidate>& out, double&) {
    if (old_plan)
      out.push_back({.kind = ReclaimKind::kPlan,
                     .owner = 0,
                     .id = 1,
                     .bytes = kExtent,
                     .last_use = 1,
                     .restore_seconds = 0.001});
    out.push_back({.kind = ReclaimKind::kIdleWeights,
                   .owner = 1,
                   .id = 2,
                   .bytes = 4 * kExtent,
                   .last_use = 1,
                   .restore_seconds = 1});
  };
  // As Server::Reclamation::Take: the plan's bytes leave the count, and it
  // gives back what that took off the asking charge (the rest of the
  // occupancy did not move).
  const auto take = [&](const ReclaimCandidate& c) -> std::uint64_t {
    EXPECT_EQ(c.kind, ReclaimKind::kPlan);
    if (c.kind != ReclaimKind::kPlan) return 0;
    const std::uint64_t before = node_.host_reclaimable();
    old_plan = false;
    node_.UnchargeHost(kExtent);
    return before - std::min(before, node_.host_reclaimable());
  };
  node_.SetReclaimer([&](std::uint64_t needed, en::PagedNode::ReclaimFor what,
                         std::span<const llmp::catalog::ExtentId>) -> std::uint64_t {
    EXPECT_EQ(what, en::PagedNode::ReclaimFor::kPlan);
    EXPECT_TRUE(node_.host_asking());
    asked = needed;
    reclaimable = node_.host_reclaimable();
    return llmp::memory::RunReclaim(needed, false, gather, take, {}, {},
                                    [&] { return node_.host_reclaimable(); })
        .freed;
  });
  // 1 MiB past the floor with the new plan: one extent charged, none free.
  EXPECT_TRUE(node_.ChargeHost(kExtent, true));
  EXPECT_EQ(asked, kExtent);
  EXPECT_EQ(reclaimable, kExtent);
  EXPECT_FALSE(old_plan);                   // the order took it
  EXPECT_EQ(node_.host_overcharges(), 0U);  // displaced, not forced
  EXPECT_EQ(node_.host_counted(), kExtent);
  EXPECT_EQ(node_.host_charged(), 0U);
  EXPECT_FALSE(node_.host_asking());
  EXPECT_EQ(node_.host_reclaimable(), 0U);
  node_.SetReclaimer({});
  node_.UnchargeHost(kExtent);
  ASSERT_TRUE(node_.SetTokenCharge(0));
}

// The runtime sets the checkpoints' staging apart at start
// (PagedNode::ReserveStaging): with the budget past full and nothing left
// to reclaim, a capture and a restore still run on it, one at a time, and
// it stays reserved between them.
TEST_F(CheckpointCapacityStateTest, ReservedStagingServesCheckpointsWithNothingToReclaim) {
  ASSERT_TRUE(node_.ReserveStaging(en::CheckpointStagingBytes()));
  node_.SetHostFloor(0);
  ASSERT_TRUE(node_.ChargeHost(2 * kExtent, true));  // required: past the budget
  const std::uint64_t full = Occupancy();
  EXPECT_GT(full, fixed_ + (2 * kExtent));
  std::vector<llmp::catalog::ExtentId> staging;
  EXPECT_FALSE(node_.Pinned(256, 0, staging));  // nothing else fits
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  auto checkpoint =
      en::CheckpointFile::Capture(node_, directory, range,
                                  [](void* host, std::span<const en::LiveState::Range>,
                                     en::LiveState::CopyRetirement*) -> en::Status {
                                    std::memset(host, 0x5a, 16);
                                    return {};
                                  });
  ASSERT_TRUE(checkpoint);
  EXPECT_EQ(Occupancy(), full);
  std::size_t copied = 0;
  auto restored = checkpoint->Restore(
      node_, [] { return en::Status{}; },
      [&](void* host, std::span<const en::LiveState::Range> page,
          en::LiveState::CopyRetirement*) -> en::Status {
        EXPECT_EQ(static_cast<const std::byte*>(host)[0], std::byte{0x5a});
        copied += page.front().bytes;
        return {};
      });
  ASSERT_TRUE(restored);
  EXPECT_EQ(copied, 16U);
  EXPECT_EQ(Occupancy(), full);
  node_.UnchargeHost(2 * kExtent);
}

// A copy whose end is unproven takes the reserved staging out of use,
// quarantined on the copy's stream (as LiveState::Copy hands it over); the
// stream's fence frees it and reserves it again, so a later checkpoint is
// still served with nothing to reclaim.
TEST_F(CheckpointCapacityStateTest, AFenceReservesStagingAgainAfterAnUnprovenCopy) {
  ASSERT_TRUE(node_.ReserveStaging(en::CheckpointStagingBytes()));
  const std::uint64_t reserved = Occupancy();
  void* taken = node_.TakeStaging(en::CheckpointStagingBytes());
  ASSERT_NE(taken, nullptr);
  node_.KeepPinned(taken, 0U);
  node_.ReturnStaging(taken, false);
  EXPECT_EQ(node_.TakeStaging(en::CheckpointStagingBytes()), nullptr);
  EXPECT_EQ(node_.kept_pinned(), 1);
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const auto directory = std::filesystem::path(std::getenv("LLMP_TEST_SCRATCH"));
  ASSERT_TRUE(node_.FenceStream(0U));
  EXPECT_EQ(node_.kept_pinned(), 0);
  EXPECT_EQ(Occupancy(), reserved);  // the reservation, made again
  node_.SetHostFloor(0);
  ASSERT_TRUE(node_.ChargeHost(2 * kExtent, true));  // required: past the budget
  std::vector<llmp::catalog::ExtentId> staging;
  EXPECT_FALSE(node_.Pinned(256, 0, staging));  // nothing else fits
  auto checkpoint =
      en::CheckpointFile::Capture(node_, directory, range,
                                  [](void* host, std::span<const en::LiveState::Range>,
                                     en::LiveState::CopyRetirement*) -> en::Status {
                                    std::memset(host, 0x5a, 16);
                                    return {};
                                  });
  ASSERT_TRUE(checkpoint) << checkpoint.error().detail;
  node_.UnchargeHost(2 * kExtent);
}

// A verify's snapshot on the job's stream (engine core: the paging kernels'
// range copies, live_state.h): the saves taken before the verify wrote,
// Accept(1) owes the later row's and the scratch rows' restore and the
// commit of one kept row, Rollback queues them as a job of its own (restore
// first, then the commit), and a failed verify (Settle) is undone whole.
TEST_F(LiveStateTest, AVerifysSnapshotRestoresTheRejectedRowsThenCommitsTheKept) {
  const std::array<en::LiveState::Range, 1> used = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, used));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(Pattern(0x10));

  en::RunnerMemory memory(node_, 0, 0);
  constexpr std::uint64_t kSnapshot = 4096;
  auto snapshot = memory.Pinned(kSnapshot);
  ASSERT_TRUE(snapshot) << snapshot.error();
  auto marker = memory.Pinned(256);
  ASSERT_TRUE(marker) << marker.error();
  auto* const kept = static_cast<std::uint8_t*>(*marker);
  *kept = 0;
  model_.live.SnapshotAt(reinterpret_cast<std::uint64_t>(*snapshot), kSnapshot);
  ASSERT_TRUE(model_.live.AllocateSnapshot(memory, 4));
  std::uint32_t commits = 0;
  model_.live.SetCommit([&](pr::NativeStream native, std::uint32_t keep) -> en::LiveState::Queued {
    ++commits;
    // Queued after the restore, on the same stream: it runs after it.
    if (!pr::FillAsync(native, kept, static_cast<std::uint8_t>(keep), 1).ok()) {
      return std::unexpected(en::LiveState::QueueFailure{.unknown = true, .detail = "fill"});
    }
    return {};
  });

  const std::uint64_t base = model_.live.base(0);
  const auto verify = [&](std::uint8_t value) {
    model_.live.BeginSaves();
    ASSERT_TRUE(model_.live.Save(base, 256, 0));
    ASSERT_TRUE(model_.live.Save(base + 256, 256, 1));
    ASSERT_TRUE(model_.live.Save(base + 512, 256, -1));
    auto ran = node_.Job(
        model_.fence_closure(),
        [&](pr::NativeStream native) {
          if (!model_.live.QueueSaves(native)) return llmp::scheduler::JobResult::kUnknown;
          // The verify writes all three ranges after its saves.
          return pr::FillAsync(native, en::support::Pointer(base), value, 768).ok()
                     ? llmp::scheduler::JobResult::kQueued
                     : llmp::scheduler::JobResult::kUnknown;
        },
        "test verify", 0);
    ASSERT_TRUE(ran) << llmp::test_support::Failed(ran).value_or("");
    model_.live.Verified(2);
  };

  verify(0x20);
  EXPECT_FALSE(model_.live.AwaitingAccept());
  ASSERT_TRUE(model_.live.Accept(1));
  EXPECT_TRUE(model_.live.owed());
  ASSERT_TRUE(model_.live.Rollback(node_, model_.fence_closure(), 0, "test rollback"));
  EXPECT_FALSE(model_.live.owed());
  EXPECT_EQ(commits, 1U);
  EXPECT_EQ(*kept, 1U);
  auto state = Read();
  ASSERT_GE(state.size(), 1024U);
  EXPECT_TRUE(std::all_of(state.begin(), state.begin() + 256,
                          [](std::byte b) { return b == std::byte{0x20}; }));
  EXPECT_TRUE(std::all_of(state.begin() + 256, state.begin() + 1024,
                          [](std::byte b) { return b == std::byte{0x10}; }));

  // A verify that failed after its saves were queued is undone whole, and
  // nothing is committed.
  verify(0x30);
  EXPECT_TRUE(model_.live.Settle(true, true, false));
  EXPECT_FALSE(model_.live.quarantined());
  ASSERT_TRUE(model_.live.Rollback(node_, model_.fence_closure(), 0, "test undo"));
  EXPECT_EQ(commits, 1U);
  state = Read();
  EXPECT_TRUE(std::all_of(state.begin(), state.begin() + 256,
                          [](std::byte b) { return b == std::byte{0x20}; }));
  EXPECT_TRUE(std::all_of(state.begin() + 256, state.begin() + 1024,
                          [](std::byte b) { return b == std::byte{0x10}; }));

  // A save the snapshot cannot hold is refused before anything is queued.
  model_.live.BeginSaves();
  EXPECT_FALSE(model_.live.Save(base, kSnapshot + 16, 0));
}

// SpillTrack's ranges stay disjoint: the same range recorded after every
// step (a drafter's control, after each accepted verify, in a conversation
// never spilled) is one entry, not one a step; overlapping and touching
// ranges of a region join, another region's stay apart, empty ones are
// none.
TEST(SpillTrack, WrittenRangesStayBoundedAndDisjoint) {
  using Range = en::LiveState::Range;
  en::SpillTrack track;
  const std::array<Range, 1> control = {{{.region = 1, .offset = 4096, .bytes = 64}}};
  for (int step = 0; step < 100000; ++step) {
    track.Wrote(control);
  }
  ASSERT_EQ(track.written.size(), 1U);
  EXPECT_EQ(track.written[0].offset, 4096U);
  EXPECT_EQ(track.written[0].bytes, 64U);
  const std::array<Range, 5> more = {{{.region = 0, .offset = 100, .bytes = 50},
                                      {.region = 0, .offset = 150, .bytes = 10},   // touches
                                      {.region = 0, .offset = 120, .bytes = 100},  // overlaps
                                      {.region = 1, .offset = 0, .bytes = 0},      // empty
                                      {.region = 0, .offset = 1000, .bytes = 8}}};
  track.Wrote(more);
  ASSERT_EQ(track.written.size(), 3U);
  EXPECT_EQ(track.written[0].region, 0U);
  EXPECT_EQ(track.written[0].offset, 100U);
  EXPECT_EQ(track.written[0].bytes, 120U);
  EXPECT_EQ(track.written[1].offset, 1000U);
  EXPECT_EQ(track.written[2].region, 1U);
  EXPECT_EQ(track.written[2].offset, 4096U);
  // Covering both of region 0's: one.
  const std::array<Range, 1> cover = {{{.region = 0, .offset = 0, .bytes = 2048}}};
  track.Wrote(cover);
  ASSERT_EQ(track.written.size(), 2U);
  EXPECT_EQ(track.written[0].bytes, 2048U);
  track.Saved();
  EXPECT_TRUE(track.written.empty());
}

// An incremental spill (SpillTrack) of a state whose last verify owes its
// restore and commit: the owed work runs later as a job of its own
// (Rollback, as the runners' ReadState and DiscardVerify and serving's
// SettleFor run it), which records no write. The spill that wrote the
// verified bytes must not mark the file current, or the next spill
// releases the rolled-back extent as unchanged and a restore brings the
// rejected rows back. The runners' Spill and StateWrittenBack, here.
TEST_F(LiveStateTest, AnOwedRollbackAfterASpillIsWrittenByTheNextSpill) {
  const std::array<en::LiveState::Range, 1> used = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, used));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(Pattern(0x10));

  en::SpillTrack track;
  // The runners' incremental spill: what the track records as written
  // since the file held the state is written back, the rest released
  // unchanged; then the file holds the state (unless owed).
  const auto spill = [&]() {
    std::vector<llmp::catalog::ExtentId> written;
    std::vector<llmp::catalog::ExtentId> unchanged;
    if (track.on_disk) {
      model_.live.SplitExtents(track.written, written, unchanged);
    } else {
      written = model_.live.extents();
    }
    ASSERT_TRUE(written.empty() || node_.Evict(written));
    ASSERT_TRUE(unchanged.empty() || node_.Evict(unchanged, {.unchanged = true}));
    track.FileHolds(model_.live);
    ASSERT_TRUE(model_.Refresh());
  };
  spill();
  EXPECT_TRUE(track.on_disk);
  ASSERT_EQ(Contents(0), std::byte{0x10});

  en::RunnerMemory memory(node_, 0, 0);
  constexpr std::uint64_t kSnapshot = 4096;
  auto snapshot = memory.Pinned(kSnapshot);
  ASSERT_TRUE(snapshot) << snapshot.error();
  model_.live.SnapshotAt(reinterpret_cast<std::uint64_t>(*snapshot), kSnapshot);
  ASSERT_TRUE(model_.live.AllocateSnapshot(memory, 4));
  model_.live.SetCommit(
      [](pr::NativeStream, std::uint32_t) -> en::LiveState::Queued { return {}; });

  // A verify of two rows (and a scratch row) writes 0x20 over its saves.
  const std::uint64_t base = model_.live.base(0);
  model_.live.BeginSaves();
  ASSERT_TRUE(model_.live.Save(base, 256, 0));
  ASSERT_TRUE(model_.live.Save(base + 256, 256, 1));
  ASSERT_TRUE(model_.live.Save(base + 512, 256, -1));
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream native) {
        if (!model_.live.QueueSaves(native)) return llmp::scheduler::JobResult::kUnknown;
        return pr::FillAsync(native, en::support::Pointer(base), 0x20, 768).ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "test verify", 0));
  model_.live.Verified(2);
  const std::array<en::LiveState::Range, 1> verified = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 768}};
  track.Wrote(verified);
  {
    // A swap's write-back while the verify awaits its Accept.
    en::SpillTrack written_back = track;
    written_back.FileHolds(model_.live);
    EXPECT_FALSE(written_back.on_disk);
  }

  // Accept(1): the second row and the scratch row owe their restore. A
  // spill now writes the verified bytes; the file does not hold the state
  // as it will be once the owed restore ran.
  ASSERT_TRUE(model_.live.Accept(1));
  ASSERT_TRUE(model_.live.owed());
  spill();
  EXPECT_FALSE(track.on_disk);
  ASSERT_TRUE(model_.live.Rollback(node_, model_.fence_closure(), 0, "test owed restore"));
  ASSERT_FALSE(model_.live.owed());

  // Nothing recorded the rollback's write: the next spill must still write
  // the extent, and the restore reads the rolled-back rows.
  spill();
  EXPECT_TRUE(track.on_disk);
  const auto state = Read();
  ASSERT_GE(state.size(), 1024U);
  EXPECT_TRUE(std::all_of(state.begin(), state.begin() + 256,
                          [](std::byte b) { return b == std::byte{0x20}; }));
  EXPECT_TRUE(std::all_of(state.begin() + 256, state.begin() + 1024,
                          [](std::byte b) { return b == std::byte{0x10}; }));
}

// A commit refused after the owed restore was queued: the job has queued
// work, so the failure is never "nothing queued" (a job reporting
// kNotStarted would let the restore run unfenced); the restore is no longer
// owed, the commit still is, and Rollback's own refused commit quarantines.
TEST_F(LiveStateTest, ACommitRefusedAfterTheRestoreQueuedFailsAsQueuedWork) {
  const std::array<en::LiveState::Range, 1> used = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = kExtent}};
  ASSERT_TRUE(model_.live.Use(node_, used));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(Pattern(0x10));

  en::RunnerMemory memory(node_, 0, 0);
  constexpr std::uint64_t kSnapshot = 4096;
  auto snapshot = memory.Pinned(kSnapshot);
  ASSERT_TRUE(snapshot) << snapshot.error();
  model_.live.SnapshotAt(reinterpret_cast<std::uint64_t>(*snapshot), kSnapshot);
  ASSERT_TRUE(model_.live.AllocateSnapshot(memory, 4));
  std::uint32_t refusals = 0;
  model_.live.SetCommit([&](pr::NativeStream, std::uint32_t) -> en::LiveState::Queued {
    ++refusals;
    return std::unexpected(en::LiveState::QueueFailure{.unknown = false, .detail = "refused"});
  });

  const std::uint64_t base = model_.live.base(0);
  model_.live.BeginSaves();
  ASSERT_TRUE(model_.live.Save(base, 256, 0));
  ASSERT_TRUE(model_.live.Save(base + 256, 256, 1));
  ASSERT_TRUE(node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream native) {
        if (!model_.live.QueueSaves(native)) return llmp::scheduler::JobResult::kUnknown;
        return pr::FillAsync(native, en::support::Pointer(base), 0x20, 512).ok()
                   ? llmp::scheduler::JobResult::kQueued
                   : llmp::scheduler::JobResult::kUnknown;
      },
      "test verify", 0));
  model_.live.Verified(2);
  ASSERT_TRUE(model_.live.Accept(1));

  std::optional<en::LiveState::QueueFailure> failure;
  auto ran = node_.Job(
      model_.fence_closure(),
      [&](pr::NativeStream native) {
        if (auto r = model_.live.QueueOwed(native); !r) {
          failure = r.error();
          return r.error().unknown ? llmp::scheduler::JobResult::kFailed
                                   : llmp::scheduler::JobResult::kNotStarted;
        }
        return llmp::scheduler::JobResult::kQueued;
      },
      "test owed", 0);
  EXPECT_FALSE(ran);
  ASSERT_TRUE(failure.has_value());
  EXPECT_TRUE(failure->unknown) << failure->detail;
  EXPECT_EQ(refusals, 1U);
  // The restore ran under the job's fence; only the commit is owed.
  EXPECT_TRUE(model_.live.owed());
  auto state = Read();
  ASSERT_GE(state.size(), 512U);
  EXPECT_TRUE(std::all_of(state.begin(), state.begin() + 256,
                          [](std::byte b) { return b == std::byte{0x20}; }));
  EXPECT_TRUE(std::all_of(state.begin() + 256, state.begin() + 512,
                          [](std::byte b) { return b == std::byte{0x10}; }));

  EXPECT_FALSE(model_.live.Rollback(node_, model_.fence_closure(), 0, "test refused commit"));
  EXPECT_EQ(refusals, 2U);
  EXPECT_TRUE(model_.live.quarantined());
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "clear quarantined state"));
}

TEST(PagedNodeQuarantineTest, AnUntaggedAllocationStaysQuarantinedUntilTeardown) {
  en::PagedNode node(en::NodeSettings{});
  ASSERT_TRUE(node.Open());
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  ASSERT_TRUE(node.Start(Bytes(fixed + 2 * kExtent)));
  node.Run();
  std::vector<llmp::catalog::ExtentId> staging;
  auto host = node.Pinned(kExtent, 0, staging);
  ASSERT_TRUE(host);
  node.KeepPinned(*host);
  EXPECT_FALSE(node.FreePinned(*host));  // out of use: no caller may free it
  EXPECT_EQ(node.kept_pinned(), 1);
  EXPECT_TRUE(node.unproven());
  ASSERT_TRUE(node.FenceStream(0U));
  EXPECT_EQ(node.kept_pinned(), 1);  // nobody knew its stream: only teardown frees it
  ASSERT_TRUE(node.TearDown({}));
  EXPECT_EQ(node.kept_pinned(), 0);
}

TEST(PagedNodeQuarantineTest, AStreamTaggedAllocationIsFreedByItsStreamsFence) {
  en::PagedNode node(en::NodeSettings{});
  ASSERT_TRUE(node.Open());
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  ASSERT_TRUE(node.Start(Bytes(fixed + 3 * kExtent)));
  node.Run();
  std::vector<llmp::catalog::ExtentId> staging;
  auto tagged = node.Pinned(kExtent, 0, staging);
  auto untagged = node.Pinned(kExtent, 0, staging);
  ASSERT_TRUE(tagged && untagged);
  node.KeepPinned(*tagged, 0U);
  node.KeepPinned(*untagged);
  EXPECT_TRUE(node.HasUnprovenWork(0U));
  EXPECT_TRUE(node.Quarantining(0U));
  EXPECT_EQ(node.kept_pinned(), 2);
  ASSERT_TRUE(node.FenceStream(0U));
  EXPECT_FALSE(node.HasUnprovenWork(0U));
  EXPECT_EQ(node.kept_pinned(), 1);
  // The fenced allocation's room is the budget's again: a new one fits.
  auto again = node.Pinned(kExtent, 0, staging);
  ASSERT_TRUE(again);
  ASSERT_TRUE(node.FreePinned(*again));
  ASSERT_TRUE(node.TearDown({}));
  EXPECT_EQ(node.kept_pinned(), 0);
}

#if defined(LLMP_TEST_FAKE_DEVICE)
// The LiveState owner kind's recovery: a copy whose end is unproven hands
// its buffer to the node's quarantine on its stream; the recovery's fence
// frees it, and the state serves the next copy.
TEST_F(LiveStateTest, AnUnprovenCopyIsQuarantinedUntilRecoveryThenTheStateServesAgain) {
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  ASSERT_TRUE(model_.live.Use(node_, range));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.BeginRequest(0, model_.fence_closure(), "copy request"));
  std::vector<llmp::catalog::ExtentId> staging;
  auto host = node_.Pinned(kExtent, 0, staging);
  ASSERT_TRUE(host);
  static_cast<llmp::providers::fake::FakeDeviceExecution&>(node_.execution())
      .FailNextQuery(llmp::providers::ProviderError::kUnknown);
  auto retirement = en::LiveState::CopyRetirement::kProven;
  EXPECT_FALSE(model_.live.Copy(node_, model_.fence_closure(), 0, *host, range, true, &retirement));
  EXPECT_EQ(retirement, en::LiveState::CopyRetirement::kUnproven);
  EXPECT_EQ(node_.kept_pinned(), 1);
  EXPECT_TRUE(node_.HasUnprovenWork(0U));
  EXPECT_FALSE(node_.FreePinned(*host));
  ASSERT_TRUE(node_.RecoverAfterFence(model_));
  EXPECT_EQ(node_.kept_pinned(), 0);
  EXPECT_FALSE(node_.HasUnprovenWork(0U));
  auto fresh = node_.Pinned(kExtent, 0, staging);
  ASSERT_TRUE(fresh);
  ASSERT_TRUE(model_.live.Copy(node_, model_.fence_closure(), 0, *fresh, range, true));
  ASSERT_TRUE(node_.FreePinned(*fresh));
}
#endif

// A copy refused before submission leaves its buffer the caller's.
TEST_F(LiveStateTest, ACopyRefusedBeforeSubmissionKeepsItsBufferTheCallers) {
  const std::array<en::LiveState::Range, 1> range = {
      en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  ASSERT_TRUE(model_.live.Use(node_, range));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.BeginRequest(0, model_.fence_closure(), "copy request"));
  std::vector<llmp::catalog::ExtentId> staging;
  auto host = node_.Pinned(kExtent, 0, staging);
  ASSERT_TRUE(host);
  // A step whose closure is not within the request's is refused before
  // anything is submitted.
  llmp::catalog::Closure foreign = model_.fence_closure();
  ASSERT_FALSE(foreign.extents.empty());
  foreign.extents.front().second += 1;  // another contents generation
  auto retirement = en::LiveState::CopyRetirement::kUnproven;
  EXPECT_FALSE(model_.live.Copy(node_, foreign, 0, *host, range, true, &retirement));
  EXPECT_EQ(retirement, en::LiveState::CopyRetirement::kProven);
  EXPECT_EQ(node_.kept_pinned(), 0);
  EXPECT_TRUE(node_.FreePinned(*host));
  ASSERT_TRUE(node_.EndRequest(0));
}

// After Run the device-memory provider is the backing lane's alone, and the
// lane refills its handle reserve in the background from the moment it
// starts: a state region reserved from another thread then (as the unknown-
// owner test of gemma_engine_serving_gpu_test.cc does) has its reservation
// made on that lane and its extents cataloged on the scheduler's thread,
// never beside a refill ("two threads changed a VMM provider at once").
TEST(LiveStateAfterRunTest, AGrowingRegionAddedAfterRunReservesOnTheBackingLane) {
  constexpr std::size_t kReserve = 32;
  constexpr int kRegions = 8;
  en::PagedNode node(en::NodeSettings{.compute_streams = 1,
                                      .slots = 2,
                                      .copy_lane = true,
                                      .handle_reserve = kReserve,
                                      .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  ASSERT_TRUE(node.Start(Bytes(fixed + ((kReserve + 16) * kExtent))));
  node.Run();
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  std::vector<std::unique_ptr<BareState>> late;
  for (int i = 0; i < kRegions; ++i) {
    auto& state = *late.emplace_back(std::make_unique<BareState>(node));
    auto added = state.live.AddGrowing(node, "a late cache", 2 * kExtent, 0);
    ASSERT_TRUE(added) << llmp::test_support::Failed(added).value_or("");
    ASSERT_EQ(state.live.reserved_extents().size(), 2U);
    auto registered = node.Call(
        [&]() -> en::Status {
          for (const auto id : state.live.reserved_extents()) {
            const auto view = node.catalog().Describe(id);
            if (!view || view->state != llmp::catalog::ExtentState::kNonresident ||
                view->descriptor.memory_class != llmp::catalog::MemoryClass::kLiveState)
              return std::unexpected("a late state extent is not cataloged nonresident state");
          }
          return state.live.RegisterSpill(node, std::filesystem::path(scratch));
        },
        "registering a late state's spill");
    ASSERT_TRUE(registered) << llmp::test_support::Failed(registered).value_or("");
  }
  // The last one pages in at its place and is usable.
  auto& used = *late.back();
  const std::array ranges = {en::LiveState::Range{.region = 0, .offset = 0, .bytes = 16}};
  ASSERT_TRUE(used.live.Use(node, ranges));
  ASSERT_TRUE(used.Refresh());
  EXPECT_EQ(used.live.extents().size(), 1U);
  std::vector<en::PagedModel*> models;
  for (const auto& state : late) models.push_back(state.get());
  auto closed = node.TearDown(models);
  EXPECT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
}

}  // namespace

class TokenCapacityStateTest : public LiveStateTest {
  std::uint64_t BudgetExtents() const override { return 2; }
};

TEST_F(TokenCapacityStateTest, NativeHistoryReclaimReleasesRoundedCatalogOccupancy) {
  namespace rt = llmp::runtime;
  rt::RequestMemory memory(0, 8 * kExtent, true);
  rt::MemoryCharge idle_charge;
  std::vector<std::int32_t> idle;
  unsigned reclaims = 0;
  memory.SetDriver(std::this_thread::get_id(), [&](std::uint64_t incoming) {
    std::uint64_t shortfall = 0;
    if (node_.SetTokenCharge(memory.used() + incoming, &shortfall)) {
      return true;
    }
    ++reclaims;
    rt::ReleaseTokenStorage(idle, idle_charge);
    memory.Settle();
    return node_.SetTokenCharge(memory.used() + incoming, &shortfall);
  });
  ASSERT_TRUE(
      rt::ReserveTokenStorage(idle, idle_charge, memory, 3 * kExtent / (2 * sizeof(std::int32_t))));
  EXPECT_EQ(memory.used(), 3 * kExtent / 2);
  EXPECT_EQ(node_.token_charged(), 2 * kExtent);
  EXPECT_EQ(Occupancy(), fixed_ + 2 * kExtent);
  rt::MemoryCharge active_charge;
  std::vector<std::int32_t> active;
  ASSERT_TRUE(
      rt::ReserveTokenStorage(active, active_charge, memory, kExtent / sizeof(std::int32_t)));
  EXPECT_EQ(reclaims, 1U);
  EXPECT_TRUE(idle.empty());
  EXPECT_EQ(memory.used(), kExtent);
  EXPECT_EQ(memory.grant(), kExtent);
  EXPECT_EQ(node_.token_charged(), kExtent);
  EXPECT_EQ(Occupancy(), fixed_ + kExtent);
  rt::ReleaseTokenStorage(active, active_charge);
  memory.Settle();
  EXPECT_EQ(node_.token_charged(), 0U);
  EXPECT_EQ(Occupancy(), fixed_);
}

class TokenBoundaryStateTest : public LiveStateTest {
  std::uint64_t BudgetExtents() const override { return 1; }
};

TEST_F(TokenBoundaryStateTest, TinyIdleHistoryAvoidsAnUnfundedProspectiveExtent) {
  namespace rt = llmp::runtime;
  rt::RequestMemory memory(0, 4 * kExtent, true);
  rt::MemoryCharge idle_charge;
  std::vector<std::int32_t> idle;
  rt::MemoryCharge protected_charge;
  std::vector<std::int32_t> protected_tokens;
  unsigned reclaims = 0;
  memory.SetDriver(std::this_thread::get_id(), [&](std::uint64_t incoming) {
    std::uint64_t shortfall = 0;
    if (node_.SetTokenCharge(memory.used() + incoming, &shortfall)) {
      return true;
    }
    const std::array<std::uint64_t, 1> capacities{idle_charge.bytes()};
    const auto groups =
        rt::GroupTokenReclaim(capacities, memory.used() + incoming, kExtent, shortfall);
    if (groups.empty()) {
      return false;
    }
    ++reclaims;
    rt::ReleaseTokenStorage(idle, idle_charge);
    memory.Settle();
    return node_.SetTokenCharge(memory.used() + incoming, &shortfall);
  });
  ASSERT_TRUE(rt::ReserveTokenStorage(idle, idle_charge, memory, 8));
  ASSERT_TRUE(rt::ReserveTokenStorage(protected_tokens, protected_charge, memory,
                                      (kExtent - 32) / sizeof(std::int32_t)));
  EXPECT_EQ(memory.used(), kExtent);
  EXPECT_EQ(node_.token_charged(), kExtent);
  rt::MemoryCharge incoming_charge;
  std::vector<std::int32_t> incoming;
  ASSERT_TRUE(rt::ReserveTokenStorage(incoming, incoming_charge, memory, 8));
  EXPECT_EQ(reclaims, 1U);
  EXPECT_TRUE(idle.empty());
  EXPECT_EQ(memory.used(), kExtent);
  EXPECT_EQ(node_.token_charged(), kExtent);
  EXPECT_EQ(Occupancy(), fixed_ + kExtent);
  rt::ReleaseTokenStorage(incoming, incoming_charge);
  rt::ReleaseTokenStorage(protected_tokens, protected_charge);
  memory.Settle();
  EXPECT_EQ(Occupancy(), fixed_);
}

TEST(PagedNodePreStartAccountingTest, PreStartTryChargeHostEnforcesConfiguredBudget) {
  en::PagedNode node({.compute_streams = 1, .slots = 2, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  const std::uint64_t fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  ASSERT_TRUE(node.SetBudget(Bytes(fixed + (2 * kExtent))).has_value());

  EXPECT_TRUE(node.TryChargeHost(kExtent));
  EXPECT_EQ(node.host_counted(), kExtent);
  // Requesting 2 more extents exceeds the 2-extent pre-start headroom.
  EXPECT_FALSE(node.TryChargeHost(2 * kExtent));
  EXPECT_EQ(node.host_counted(), kExtent);
  // After releasing the first extent, 2 extents fit exactly.
  node.UnchargeHost(kExtent);
  EXPECT_EQ(node.host_counted(), 0U);
  EXPECT_TRUE(node.TryChargeHost(2 * kExtent));
  EXPECT_EQ(node.host_counted(), 2 * kExtent);
  EXPECT_FALSE(node.TryChargeHost(1));
  node.UnchargeHost(2 * kExtent);
  ASSERT_TRUE(node.TearDown({}).has_value());
}

// ------------------------------------------------- shared state blocks (D-146)
//
// Branches of one model on one node, each its own growing region laid out
// alike (docs/state-block-sharing.md, R3d): the model's state (`model_`)
// is the fork's source, `child_` adopts, `peer_` is an independent second
// history with the same tokens.
class ForkStateTest : public LiveStateTest {
 protected:
  ForkStateTest() = default;
  explicit ForkStateTest(const en::NodeSettings& settings) : LiveStateTest(settings) {}
  using R = en::LiveState::Range;
  using ExtentId = llmp::catalog::ExtentId;
  BareState child_{node_};
  BareState peer_{node_};
  std::vector<llmp::catalog::ClaimId> claims_;  // published: dropped before teardown
  std::uint64_t BudgetExtents() const override { return 24; }
  std::vector<BareState*> Branches() override { return {&child_, &peer_}; }
  void TearDown() override {
    if (running_) {
      EXPECT_TRUE(node_.Call(
          [&]() -> en::Status {
            for (const auto claim : claims_)
              if (node_.catalog().HasClaim(claim)) (void)node_.catalog().DropClaim(claim);
            return {};
          },
          "test claims"));
    }
    LiveStateTest::TearDown();
  }

  static R Ext(std::uint64_t first, std::uint64_t count) {
    return {.region = 0, .offset = first * kExtent, .bytes = count * kExtent};
  }
  // Fills `ranges` of a state with `value` (a job over its fence), as a
  // model's step would compute them, bypassing the guard.
  en::Status Fill(BareState& s, const std::vector<R>& ranges, std::uint8_t value) {
    if (auto refreshed = s.Refresh(); !refreshed) return refreshed;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    for (const R& r : ranges) spans.emplace_back(s.live.base(r.region) + r.offset, r.bytes);
    return node_.Job(
        s.fence_closure(),
        [spans, value](pr::NativeStream native) {
          for (const auto& [base, bytes] : spans)
            if (!pr::FillAsync(native, en::support::Pointer(base), value, bytes).ok())
              return llmp::scheduler::JobResult::kUnknown;
          return llmp::scheduler::JobResult::kQueued;
        },
        "test fill", 0);
  }
  // A state's region as it holds it (unused extents zero).
  std::vector<std::byte> ReadOf(BareState& s) {
    std::vector<std::byte> out(static_cast<std::size_t>(s.live.bytes(0)), std::byte{0});
    EXPECT_TRUE(s.Refresh());
    const auto ranges = s.live.used_ranges();
    std::uint64_t total = 0;
    for (const auto& range : ranges) total += range.bytes;
    if (total == 0) return out;
    std::vector<ExtentId> staging;
    auto host = node_.Pinned(total, 0, staging);
    EXPECT_TRUE(host);
    if (!host) return out;
    auto copied = s.live.Copy(node_, s.fence_closure(), 0, *host, ranges, true);
    EXPECT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
    std::uint64_t at = 0;
    for (const auto& range : ranges) {
      std::memcpy(out.data() + range.offset, static_cast<const std::byte*>(*host) + at,
                  static_cast<std::size_t>(range.bytes));
      at += range.bytes;
    }
    EXPECT_TRUE(node_.FreePinned(*host));
    return out;
  }
  ExtentId Own(const BareState& s, std::size_t i) { return s.live.reserved_extents().at(i); }
  // The catalog's books and every branch's agree (the invariant passes).
  void ExpectAudited() {
    std::vector<const en::LiveState*> states = {&model_.live, &child_.live, &peer_.live};
    auto audited = node_.Call(
        [&]() -> en::Status {
          if (auto books = node_.catalog().CheckInvariants(); !books) return books;
          for (const auto* state : states) {
            if (auto residency = state->CheckResidency(node_.catalog(), node_.scheduler(),
                                                       en::LiveState::Residency::kActive);
                !residency)
              return residency;
          }
          return en::LiveState::CheckAliases(node_.catalog(), states);
        },
        "test audit");
    EXPECT_TRUE(audited) << llmp::test_support::Failed(audited).value_or("");
  }
  // The source holding four extents, each its own value (1 to 4).
  void History(BareState& s) {
    const std::array used = {Ext(0, 4)};
    ASSERT_TRUE(s.live.Use(node_, used));
    for (std::uint8_t e = 0; e < 4; ++e) ASSERT_TRUE(Fill(s, {Ext(e, 1)}, e + 1));
  }
  llmp::catalog::ClaimId Publish(BareState& s, std::uint64_t first, std::uint64_t count) {
    const std::array blocks = {Ext(first, count)};
    auto claim = s.live.Publish(node_, blocks);
    EXPECT_TRUE(claim) << llmp::test_support::Failed(claim).value_or("");
    if (claim) claims_.push_back(*claim);
    return claim.value_or(llmp::catalog::ClaimId{});
  }
  en::Status Fork(BareState& to, BareState& from, llmp::catalog::ClaimId entry = {}) {
    const std::array shared = {Ext(0, 2)};
    const std::array used = {Ext(2, 2)};
    const std::array copies = {R{.region = 0, .offset = 2 * kExtent, .bytes = 4096},
                               R{.region = 0, .offset = 3 * kExtent, .bytes = 100}};
    return to.live.Adopt(node_, {.from = &from.live,
                                 .shared = shared,
                                 .used = used,
                                 .copies = copies,
                                 .entry = entry,
                                 .stream = 0});
  }
};

// A fork maps the shared blocks (one backing, counted once, a place each),
// grows its private extents zeroed and copies only the named ranges; the
// fork's lease ends with it, and writes through either place show at both.
TEST_F(ForkStateTest, AForkMapsSharedBlocksZeroesPrivateExtentsAndCopiesTheRest) {
  History(model_);
  const auto before = Occupancy();
  auto forked = Fork(child_, model_);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  EXPECT_EQ(Occupancy(), before + (2 * kExtent)) << "the shared blocks are counted once";
  const auto blocks = child_.live.extents();
  ASSERT_EQ(blocks.size(), 4U);
  EXPECT_EQ(blocks[0], Own(model_, 0));
  EXPECT_EQ(blocks[1], Own(model_, 1));
  for (std::size_t i = 0; i < 2; ++i) {
    const auto view = Describe(Own(model_, i));
    EXPECT_EQ(view.places, 1U);
    EXPECT_EQ(view.leases, 0U) << "the fork's lease ended with it";
    EXPECT_EQ(Describe(Own(child_, i)).state, llmp::catalog::ExtentState::kNonresident);
  }
  const auto bytes = ReadOf(child_);
  const auto at = [&](std::uint64_t offset) { return std::to_integer<int>(bytes[offset]); };
  EXPECT_EQ(at(0), 1);
  EXPECT_EQ(at((2 * kExtent) - 1), 2);
  EXPECT_EQ(at(2 * kExtent), 3);
  EXPECT_EQ(at((2 * kExtent) + 4095), 3);
  EXPECT_EQ(at((2 * kExtent) + 4096), 0) << "a private extent is zeroed past its copies";
  EXPECT_EQ(at(3 * kExtent + 99), 4);
  EXPECT_EQ(at(3 * kExtent + 100), 0);
  ExpectAudited();
  // One backing: the source's write (no guard: the test's) shows at the alias.
  ASSERT_TRUE(Fill(model_, {Ext(1, 1)}, 9));
  EXPECT_EQ(ReadOf(child_)[kExtent], std::byte{9});
  // The branch's clear unmaps its places; the blocks stay the source's.
  ASSERT_TRUE(child_.live.DiscardGrowingState(node_));
  EXPECT_EQ(Describe(Own(model_, 0)).places, 0U);
  EXPECT_EQ(ReadOf(model_)[0], std::byte{1});
  ExpectAudited();
}

// The copy-on-write guard: the owner never writes a block another branch
// maps in place; the mapping branch copies it into private backing first.
TEST_F(ForkStateTest, TheGuardRefusesTheOwnersInPlaceWriteAndCopiesTheForksOnWrite) {
  History(model_);
  ASSERT_TRUE(Fork(child_, model_));
  const std::array write = {R{.region = 0, .offset = 16, .bytes = 64}};
  EXPECT_FALSE(model_.live.Guard(node_, write, 0)) << "the owner's block is mapped elsewhere";
  std::vector<ExtentId> staging;
  auto host = node_.Pinned(kExtent, 0, staging);
  ASSERT_TRUE(host);
  ASSERT_TRUE(model_.Refresh());
  EXPECT_FALSE(model_.live.Copy(node_, model_.fence_closure(), 0, *host, write, false))
      << "a restore into a shared block is refused too";
  ASSERT_TRUE(node_.FreePinned(*host));
  auto copied = child_.live.Guard(node_, write, 0);
  ASSERT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
  EXPECT_TRUE(*copied);
  EXPECT_EQ(Describe(Own(model_, 0)).places, 0U);
  EXPECT_EQ(Describe(Own(child_, 0)).state, llmp::catalog::ExtentState::kResident);
  EXPECT_EQ(child_.live.extents()[0], Own(child_, 0));
  EXPECT_EQ(ReadOf(child_)[kExtent - 1], std::byte{1}) << "the copy holds the block's bytes";
  ExpectAudited();
  // Its own now: the fork writes it, the source is unchanged; extent 1 is
  // still mapped, so the owner may write extent 0 only.
  ASSERT_TRUE(Fill(child_, {Ext(0, 1)}, 7));
  EXPECT_EQ(ReadOf(model_)[0], std::byte{1});
  auto alone = model_.live.Guard(node_, write, 0);
  ASSERT_TRUE(alone) << llmp::test_support::Failed(alone).value_or("");
  EXPECT_FALSE(*alone);
  const std::array second = {R{.region = 0, .offset = kExtent, .bytes = 64}};
  EXPECT_FALSE(model_.live.Guard(node_, second, 0));
}

// Clear and trim leave claimed blocks to their claims (the catalog refuses
// both kHeld): the offsets are detached until the claims end, growth over
// them is refused meanwhile, and the region takes them back after.
TEST_F(ForkStateTest, ClearAndTrimLeaveClaimedBlocksToTheirClaimsUntilTheyEnd) {
  History(model_);
  const auto claim = Publish(model_, 0, 1);
  const auto trailing = Publish(model_, 3, 1);
  const std::array keep = {Ext(0, 3)};
  ASSERT_TRUE(model_.live.Retain(node_, keep)) << "a trim leaves the claimed tail";
  EXPECT_EQ(model_.live.detached_extents(), std::vector<ExtentId>{Own(model_, 3)});
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "test clear"));
  EXPECT_EQ(model_.live.detached_extents().size(), 2U);
  EXPECT_TRUE(model_.live.extents().empty());
  const auto view = Describe(Own(model_, 0));
  EXPECT_EQ(view.state, llmp::catalog::ExtentState::kResident);
  EXPECT_EQ(view.claims, 1U);
  const std::array grow = {Ext(0, 1)};
  EXPECT_FALSE(model_.live.Use(node_, grow)) << "never over bytes a claim still holds";
  ExpectAudited();
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().DropClaim(claim) || !node_.catalog().DropClaim(trailing))
          return std::unexpected("test drop");
        return {};
      },
      "test drop claims"));
  auto regrown = model_.live.Use(node_, grow);
  ASSERT_TRUE(regrown) << llmp::test_support::Failed(regrown).value_or("");
  EXPECT_TRUE(model_.live.detached_extents().empty()) << "both taken back";
  EXPECT_EQ(ReadOf(model_)[0], std::byte{0}) << "grown fresh: the old contents are gone";
  ExpectAudited();
}

// Pre-R5 recovery: DropClaimsOn frees nothing while a branch maps the block;
// the branch's unmap (its trim) is what lets it go.
TEST_F(ForkStateTest, ADroppedBlockIsFreedOnceTheBranchMappingItUnmaps) {
  History(model_);
  const auto claim = Publish(model_, 0, 2);
  ASSERT_TRUE(Fork(child_, model_, claim));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "test clear"));
  ASSERT_EQ(model_.live.detached_extents().size(), 2U);
  std::vector<llmp::catalog::ClaimId> dropped;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        auto gone = node_.catalog().DropClaimsOn(Own(model_, 0));
        if (!gone) return std::unexpected("test recovery");
        dropped = *gone;
        return {};
      },
      "test recovery"));
  EXPECT_EQ(dropped, std::vector{claim});
  EXPECT_FALSE(llmp::catalog::Catalog::Evictable(Describe(Own(model_, 0))))
      << "still mapped at the branch's place";
  ASSERT_TRUE(model_.live.CollectDetached(node_));
  EXPECT_EQ(model_.live.detached_extents().size(), 2U) << "nothing freed yet";
  EXPECT_TRUE(child_.live.Maps(Own(model_, 0)));
  const std::array rest = {Ext(2, 2)};
  ASSERT_TRUE(child_.live.Retain(node_, rest)) << "the branch's entry missed: it drops the blocks";
  EXPECT_FALSE(child_.live.aliased());
  const auto before = Occupancy();
  ASSERT_TRUE(model_.live.CollectDetached(node_));
  EXPECT_TRUE(model_.live.detached_extents().empty());
  EXPECT_EQ(Occupancy(), before - (2 * kExtent));
  EXPECT_TRUE(Released({Own(model_, 0), Own(model_, 1)}));
  ExpectAudited();
}

// Two independently computed histories with the same tokens have other
// blocks (other lineages): an entry's fork adopts only its own chain.
TEST_F(ForkStateTest, TwoHistoriesWithMatchingTokensAreNeverMixed) {
  History(model_);
  History(peer_);
  ASSERT_EQ(ReadOf(model_), ReadOf(peer_)) << "the same tokens, the same bytes";
  const auto mine = Publish(model_, 0, 2);
  const auto theirs = Publish(peer_, 0, 2);
  EXPECT_NE(Describe(Own(model_, 0)).lineage, Describe(Own(peer_, 0)).lineage);
  EXPECT_FALSE(Fork(child_, peer_, mine)) << "the peer's blocks are not the entry's";
  EXPECT_TRUE(child_.live.extents().empty());
  EXPECT_EQ(Describe(Own(model_, 0)).places + Describe(Own(peer_, 0)).places, 0U);
  ExpectAudited();
  ASSERT_TRUE(Fork(child_, peer_, theirs));
  EXPECT_EQ(child_.live.extents()[0], Own(peer_, 0));
  const auto child = ReadOf(child_);
  const auto peer = ReadOf(peer_);
  constexpr auto kShared = static_cast<std::ptrdiff_t>(2 * kExtent);
  EXPECT_TRUE(std::equal(child.begin(), child.begin() + kShared, peer.begin()))
      << "the shared blocks are the peer's";
  ExpectAudited();
}

// Copies named per source (R5b3) read only what the adopted entry claims:
// a live branch of the same layout but another history is refused even
// where its extents are in use; the entry's own source, named, forks; a
// fork naming no sources keeps reading its source's live rows.
TEST_F(ForkStateTest, NamedCopySourcesReadOnlyTheEntrysClaim) {
  History(model_);
  History(peer_);
  const auto mine = Publish(model_, 0, 4);
  const std::array shared = {Ext(0, 2)};
  const std::array used = {Ext(2, 2)};
  const std::array copies = {R{.region = 0, .offset = 2 * kExtent, .bytes = 4096},
                             R{.region = 0, .offset = 3 * kExtent, .bytes = 100}};
  const auto adopt = [&](std::span<en::LiveState* const> sources, llmp::catalog::ClaimId entry) {
    return child_.live.Adopt(node_, {.from = &model_.live,
                                     .shared = shared,
                                     .used = used,
                                     .copies = copies,
                                     .entry = entry,
                                     .sources = sources,
                                     .stream = 0});
  };
  const std::array theirs = {&peer_.live, &peer_.live};
  auto refused = adopt(theirs, mine);
  ASSERT_FALSE(refused) << "another history's live rows are not the entry's";
  EXPECT_TRUE(child_.live.extents().empty());
  EXPECT_FALSE(adopt(theirs, {})) << "named sources only with an entry";
  EXPECT_TRUE(child_.live.extents().empty());
  ExpectAudited();
  const std::array own = {&model_.live, &model_.live};
  ASSERT_TRUE(adopt(own, mine));
  EXPECT_EQ(std::to_integer<int>(ReadOf(child_)[2 * kExtent]), 3);
  ASSERT_TRUE(child_.live.DiscardGrowingState(node_));
  // Implicit: the source's live rows, its caller's to vouch for.
  ASSERT_TRUE(Fork(child_, model_));
  EXPECT_EQ(std::to_integer<int>(ReadOf(child_)[3 * kExtent]), 4);
  ExpectAudited();
}

#if defined(LLMP_TEST_FAKE_DEVICE)
// A failed adoption unwinds in reverse and leaves the branch empty (a
// miss): a refused map maps nothing; a failed copy unmaps the places, once
// its work is proven ended, before removing them.
TEST_F(ForkStateTest, AFailedOrCancelledAdoptionUnwindsItsPlacesAndLease) {
  History(model_);
  auto& memory = static_cast<llmp::providers::fake::FakeDeviceMemory&>(node_.memory());
  memory.FailNext(llmp::providers::fake::Operation::kMap, llmp::providers::ProviderError::kFailed);
  EXPECT_FALSE(Fork(child_, model_));
  const auto empty = [&] {
    EXPECT_TRUE(child_.live.extents().empty());
    EXPECT_FALSE(child_.live.quarantined());
    for (std::size_t i = 0; i < 2; ++i) {
      const auto view = Describe(Own(model_, i));
      EXPECT_EQ(view.places, 0U);
      EXPECT_EQ(view.leases, 0U);
    }
    ExpectAudited();
  };
  empty();
  // A refused copy (nothing queued) still ends in the job's fence, which
  // the scheduler sees retire: the copies are proven ended, so the fork
  // unwinds as a miss (places unmapped, then removed) and never
  // quarantines; only a job whose end is never seen would.
  llmp::providers::fake::FailNextCopy(llmp::providers::CopyKind::kDeviceToDevice, 4096);
  auto copy_failed = Fork(child_, model_);
  ASSERT_FALSE(copy_failed);
  EXPECT_NE(copy_failed.error().find("copying a fork's private state"), std::string::npos)
      << copy_failed.error();
  empty();
  ASSERT_TRUE(Fork(child_, model_)) << "a later fork succeeds";
}

// An unknown map outcome (the provider may have mapped the blocks): the
// call returned, so the operation concludes and Adopt hears of it; the
// provider keeps the reservation and the blocks' backing undetermined, and
// the branch is quarantined for good with its places kept and the blocks
// charged (never unmapped again: no fence proves a VMM call's effect). The
// node serves on; its teardown leaves that backing as it is.
TEST_F(ForkStateTest, AnUnknownMapOutcomeKeepsThePlacesChargedForGood) {
  History(model_);
  const auto before = Occupancy();
  auto& memory = static_cast<llmp::providers::fake::FakeDeviceMemory&>(node_.memory());
  memory.FailNext(llmp::providers::fake::Operation::kMap, llmp::providers::ProviderError::kUnknown,
                  /*applied=*/true);
  auto forked = Fork(child_, model_);
  ASSERT_FALSE(forked);
  EXPECT_NE(forked.error().find("outcome unknown"), std::string::npos) << forked.error();
  leaks_ = true;
  const auto kept = [&] {
    EXPECT_TRUE(child_.live.quarantined());
    for (std::size_t i = 0; i < 2; ++i) {
      EXPECT_TRUE(child_.live.Maps(Own(model_, i)))
          << "its places are kept: the map may have landed";
      const auto view = Describe(Own(model_, i));
      EXPECT_EQ(view.places, 1U);
      EXPECT_EQ(view.leases, 0U) << "the fork's lease ended; the place holds the block";
      EXPECT_FALSE(llmp::catalog::Catalog::Evictable(view));
    }
    EXPECT_EQ(Occupancy(), before) << "the blocks stay charged, once";
    ExpectAudited();
  };
  kept();
  EXPECT_GE(memory.UndeterminedBytes().value(), kExtent);
  EXPECT_FALSE(child_.live.DiscardGrowingState(node_)) << "a clear never unmaps an unknown place";
  kept();
  ASSERT_TRUE(node_.RecoverAfterFence(child_));
  EXPECT_FALSE(child_.live.DiscardGrowingState(node_)) << "nor after a fence";
  kept();
  // The owner's own clear leaves the blocks to the place (detached).
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(model_.live.Clear(node_, model_.fence_closure(), 0, "test clear"));
  EXPECT_EQ(model_.live.detached_extents().size(), 2U);
  ASSERT_TRUE(model_.live.CollectDetached(node_));
  EXPECT_EQ(model_.live.detached_extents().size(), 2U) << "never collected";
}
#endif

// A restore into an own block is refused while another holder keeps it,
// and allowed once its holders ended (the hint does not outlive them).
TEST_F(ForkStateTest, ARestoreIntoABlockIsAllowedOnceItsHoldersEnded) {
  History(model_);
  const auto claim = Publish(model_, 0, 1);
  const std::array write = {R{.region = 0, .offset = 0, .bytes = 64}};
  std::vector<ExtentId> staging;
  auto host = node_.Pinned(kExtent, 0, staging);
  ASSERT_TRUE(host);
  std::memset(*host, 0x5a, 64);
  ASSERT_TRUE(model_.Refresh());
  EXPECT_FALSE(model_.live.Copy(node_, model_.fence_closure(), 0, *host, write, false))
      << "the entry's claim holds it";
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().DropClaim(claim)) return std::unexpected("test drop");
        return {};
      },
      "test entry expiry"));
  auto restored = model_.live.Copy(node_, model_.fence_closure(), 0, *host, write, false);
  EXPECT_TRUE(restored) << llmp::test_support::Failed(restored).value_or("");
  ASSERT_TRUE(node_.FreePinned(*host));
  EXPECT_EQ(ReadOf(model_)[63], std::byte{0x5a});
}

// A spill keeps resident only the own blocks a claim or place holds: the
// spilling slot's own held request leases all of its state then, and a
// lease is no other holder.
//
// One the spill would write (changed since its file held it) is not in the
// file: its saved generation, which the catalog still calls current (a
// write in place bumps none), is forgotten and its range handed back as
// still written. One unchanged since keeps its saved contents.
TEST_F(ForkStateTest, ASpillUnderItsOwnRequestLeavesOnlyClaimedOrMappedBlocks) {
  History(model_);
  // Written back once and loaded again: the file holds extents 0 and 1.
  ASSERT_TRUE(node_.Evict({Own(model_, 0), Own(model_, 1)}));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.BeginRequest(0, model_.fence_closure(), "the cohort's held request"));
  for (std::size_t i = 0; i < 2; ++i) {
    const auto view = Describe(Own(model_, i));
    ASSERT_NE(view.saved_generation, 0U);
    ASSERT_EQ(view.saved_generation, view.content_generation);
  }
  ASSERT_TRUE(node_.EndRequest(0));
  (void)Publish(model_, 0, 2);
  ASSERT_TRUE(node_.BeginRequest(0, model_.fence_closure(), "the cohort's held request"));
  std::vector<ExtentId> written = {Own(model_, 0), Own(model_, 2), Own(model_, 3)};
  std::vector<ExtentId> unchanged = {Own(model_, 1)};
  std::vector<R> left;
  auto kept = model_.live.LeaveShared(node_, written, unchanged, left);
  ASSERT_TRUE(kept) << llmp::test_support::Failed(kept).value_or("");
  EXPECT_EQ(written, (std::vector<ExtentId>{Own(model_, 2), Own(model_, 3)}));
  EXPECT_TRUE(unchanged.empty());
  ASSERT_EQ(left.size(), 1U);
  EXPECT_EQ(left[0].offset, 0U);
  EXPECT_EQ(left[0].bytes, kExtent);
  EXPECT_EQ(Describe(Own(model_, 0)).saved_generation, 0U) << "no eviction may skip writing it";
  EXPECT_NE(Describe(Own(model_, 1)).saved_generation, 0U) << "its file holds it as it is";
  ASSERT_TRUE(node_.EndRequest(0));
}

// A shared range is checked by subtraction, as every range is: an offset
// near the top of the address space never wraps past the region's end.
TEST_F(ForkStateTest, ASharedRangeThatWouldWrapAroundIsRefused) {
  History(model_);
  const std::array shared = {R{.region = 0,
                               .offset = std::numeric_limits<std::uint64_t>::max() - kExtent + 1,
                               .bytes = kExtent}};
  EXPECT_FALSE(child_.live.Adopt(node_, {.from = &model_.live, .shared = shared}));
  EXPECT_TRUE(child_.live.extents().empty());
  EXPECT_FALSE(child_.live.quarantined());
  EXPECT_EQ(Describe(Own(model_, 0)).places, 0U);
  ExpectAudited();
}

// The guard counts the writer's lease only where its request's closure
// holds the extent: a registration alone, or another holder's lease while
// the writer's request leases other extents, refuses a write in place;
// the writer's own lease alone does not.
TEST_F(ForkStateTest, TheGuardRefusesARegistrationOrAnotherHoldersLease) {
  namespace ct = llmp::catalog;
  History(model_);
  const auto claim = Publish(model_, 0, 1);
  ct::RegistrationId registration;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        auto added = node_.catalog().AddRegistration(Own(model_, 0));
        if (!node_.catalog().DropClaim(claim) || !added) return std::unexpected("test holders");
        registration = *added;
        return {};
      },
      "test registration"));
  const std::array write = {R{.region = 0, .offset = 16, .bytes = 64}};
  EXPECT_FALSE(model_.live.Guard(node_, write, 0)) << "a registration holds it";
  ct::LeaseId lease;
  ct::Closure other;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        const std::array mine = {Own(model_, 0)};
        const std::array theirs = {Own(model_, 1)};
        auto closure = node_.catalog().ClosureOfExtents(mine);
        auto rest = node_.catalog().ClosureOfExtents(theirs);
        if (!node_.catalog().RetireRegistration(registration) || !closure || !rest)
          return std::unexpected("test lease");
        auto held = node_.catalog().AcquireLease(*closure);
        if (!held) return std::unexpected("test lease");
        lease = *held;
        other = std::move(*rest);
        return {};
      },
      "test lease"));
  ASSERT_TRUE(node_.BeginRequest(0, other, "a request over other extents"));
  EXPECT_FALSE(model_.live.Guard(node_, write, 0)) << "the lease is not the request's";
  ASSERT_TRUE(node_.EndRequest(0));
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().ReleaseLease(lease)) return std::unexpected("test release");
        return {};
      },
      "test release"));
  ASSERT_TRUE(model_.Refresh());
  ASSERT_TRUE(node_.BeginRequest(0, model_.fence_closure(), "the writer's request"));
  auto alone = model_.live.Guard(node_, write, 0);
  ASSERT_TRUE(alone) << llmp::test_support::Failed(alone).value_or("");
  EXPECT_FALSE(*alone);
  ASSERT_TRUE(node_.EndRequest(0));
  ExpectAudited();
}

// Every holder of an own extent comes through Publish or Adopt, which mark
// it: the invariant pass names one that did not, which the guard would let
// its owner write in place.
TEST_F(ForkStateTest, TheInvariantPassNamesAnUnmarkedHolder) {
  History(model_);
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        const std::array ids = {Own(model_, 2)};
        auto closure = node_.catalog().ClosureOfExtents(ids);
        if (!closure) return std::unexpected("test closure");
        auto claim = node_.catalog().AddClaim(*closure);
        if (!claim) return std::unexpected("test claim");
        claims_.push_back(*claim);
        return {};
      },
      "test unmarked claim"));
  std::vector<const en::LiveState*> states = {&model_.live, &child_.live, &peer_.live};
  std::string found;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        auto audited = en::LiveState::CheckAliases(node_.catalog(), states);
        if (!audited) found = audited.error();
        return {};
      },
      "test audit"));
  EXPECT_NE(found.find("not marked shared"), std::string::npos) << found;
}

// A claim nobody dropped (a retention entry's owner that never released
// it) keeps its blocks resident: teardown leaves them and reports so,
// never waiting for an eviction the claim refuses.
TEST_F(ForkStateTest, TeardownReportsALeftoverClaimInsteadOfWaitingForIt) {
  History(model_);
  (void)Publish(model_, 0, 2);
  claims_.clear();  // left to the teardown
  leaks_ = true;    // the fixture's TearDown expects the report
  leak_report_ = "claims still hold were left";
}

#if defined(LLMP_TEST_FAKE_DEVICE)
// A partly failed unmap (one run refused, the other unmapped and its place
// removed): the unmapped extent leaves the state with its alias, the
// refused one stays mapped and used, so extents() and the audits agree;
// a later clear unmaps the rest.
TEST_F(ForkStateTest, APartlyFailedUnmapLeavesTheBooksConsistent) {
  History(model_);
  const std::array shared = {Ext(0, 1), Ext(2, 1)};
  ASSERT_TRUE(child_.live.Adopt(node_, {.from = &model_.live, .shared = shared}));
  auto& memory = static_cast<llmp::providers::fake::FakeDeviceMemory&>(node_.memory());
  memory.FailNext(llmp::providers::fake::Operation::kUnmap,
                  llmp::providers::ProviderError::kFailed);
  EXPECT_FALSE(child_.live.Retain(node_, std::span<const R>{})) << "the first run is refused";
  EXPECT_TRUE(child_.live.quarantined());
  EXPECT_EQ(child_.live.extents(), std::vector<ExtentId>{Own(model_, 0)});
  EXPECT_TRUE(child_.live.Maps(Own(model_, 0)));
  EXPECT_FALSE(child_.live.Maps(Own(model_, 2)));
  EXPECT_EQ(Describe(Own(model_, 2)).places, 0U);
  EXPECT_TRUE(child_.live.CheckInvariants());
  ExpectAudited();
  auto cleared = child_.live.DiscardGrowingState(node_);
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  EXPECT_TRUE(child_.live.extents().empty());
  EXPECT_EQ(Describe(Own(model_, 0)).places, 0U);
  ExpectAudited();
}
#endif

// A real cancellation after the blocks were mapped: the fork's private
// extents read the spill file's holes, the reads hang (held, as a stuck
// drive's), and the node's patience cancels the load's request. The fork
// unwinds as a miss: its places unmapped and removed, its lease ended; the
// cancelled loads retire, and nothing stays charged; the next fork
// succeeds.
class HungForkTest : public ForkStateTest {
 protected:
  static en::NodeSettings Hung() {
    auto settings = Settings();
    settings.zero_state = false;  // fresh extents are read from the file's holes
    settings.quiet = std::chrono::milliseconds(500);
    settings.hold_reads = &hold_;
    settings.hold_cancellable = true;
    return settings;
  }
  HungForkTest() : ForkStateTest(Hung()) {}
  void TearDown() override {
    hold_.store(false);
    ForkStateTest::TearDown();
  }
  static inline std::atomic<bool> hold_{false};
};

TEST_F(HungForkTest, AnAdoptionCancelledAfterMappingUnwinds) {
  History(model_);
  const auto before = Occupancy();
  hold_.store(true);
  auto forked = Fork(child_, model_);
  hold_.store(false);
  ASSERT_FALSE(forked);
  EXPECT_TRUE(node_.TakeHangCancelled()) << forked.error();
  EXPECT_TRUE(child_.live.extents().empty());
  EXPECT_FALSE(child_.live.quarantined());
  for (std::size_t i = 0; i < 2; ++i) {
    const auto view = Describe(Own(model_, i));
    EXPECT_EQ(view.places, 0U);
    EXPECT_EQ(view.leases, 0U);
    EXPECT_EQ(Describe(Own(child_, i)).state, llmp::catalog::ExtentState::kNonresident);
  }
  // The cancelled loads of its private extents are the scheduler's: they
  // retire on their own (the held reads complete as cancelled), never used
  // by the branch, and their charge goes with them.
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  const auto settled = [&] {
    return Describe(Own(child_, 2)).state == llmp::catalog::ExtentState::kNonresident &&
           Describe(Own(child_, 3)).state == llmp::catalog::ExtentState::kNonresident;
  };
  while (!settled() && std::chrono::steady_clock::now() < until) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_TRUE(settled()) << "the cancelled loads retired";
  EXPECT_EQ(Occupancy(), before);
  ExpectAudited();
  auto again = Fork(child_, model_);
  ASSERT_TRUE(again) << llmp::test_support::Failed(again).value_or("") << " (a later fork)";
}

class LowCapacityForkTest : public ForkStateTest {
 protected:
  std::uint64_t BudgetExtents() const override { return 5; }
};

// Refused for room after its blocks were mapped: unmapped, places removed,
// the lease ended, nothing charged.
TEST_F(LowCapacityForkTest, AnAdoptionRefusedForRoomUnwindsAfterMapping) {
  History(model_);
  const auto before = Occupancy();
  const std::array shared = {Ext(0, 2)};
  const std::array used = {Ext(2, 6)};
  EXPECT_FALSE(child_.live.Adopt(node_, {.from = &model_.live, .shared = shared, .used = used}));
  EXPECT_TRUE(child_.live.extents().empty());
  EXPECT_EQ(Describe(Own(model_, 0)).places, 0U);
  EXPECT_EQ(Describe(Own(model_, 0)).leases, 0U);
  EXPECT_EQ(Occupancy(), before);
  ExpectAudited();
}

// A hybrid state (per-position KV and fixed recurrent state) forked by its
// contract and restored from a spill: exact, every byte, sharing lost
// (the branch's own backing) and the shared source left resident.
TEST_F(ForkStateTest, ARestoredHybridSnapshotIsExactAndSharesNothing) {
  namespace md = llmp::model;
  const md::StateTensorContract kv{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 512};
  const md::StateTensorContract conv{.name = "conv",
                                     .kind = md::StateKind::kConvolution,
                                     .cell_bytes = 4096,
                                     .cells = md::CellRule::kFixed,
                                     .fixed_cells = 3};
  const md::StateTensorContract recurrent{.name = "recurrent",
                                          .kind = md::StateKind::kRecurrent,
                                          .cell_bytes = 64 << 10,
                                          .cells = md::CellRule::kFixed,
                                          .fixed_cells = 1};
  const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
      {0, md::StateContract{.tensors = {kv}}},
      {1, md::StateContract{.tensors = {conv, recurrent}}}};
  const auto layout = md::ExtentLayout(layers, 16384, 128, kExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  ASSERT_LE(layout->bytes, 8 * kExtent);
  constexpr std::uint32_t n = 9000;
  const auto shareable = md::ShareableExtents(*layout, n);
  ASSERT_TRUE(shareable.has_value()) << shareable.error();
  ASSERT_EQ(*shareable, (std::vector<std::uint64_t>{0, 1})) << "KV cells below 8,192";
  const auto used = md::UsedThrough(*layout, n);
  ASSERT_TRUE(used.has_value()) << used.error();
  std::vector<R> source;
  std::vector<std::uint64_t> footprint;
  for (const auto& r : *used) {
    source.push_back({.region = 0, .offset = r.offset, .bytes = r.bytes});
    for (std::uint64_t e = r.offset / kExtent; e <= (r.offset + r.bytes - 1) / kExtent; ++e)
      if (footprint.empty() || footprint.back() < e) footprint.push_back(e);
  }
  ASSERT_TRUE(model_.live.Use(node_, source));
  // The history: committed KV cells below n and the fixed state, each its
  // own value; nothing past n (the restore boundary's zeros).
  ASSERT_TRUE(Fill(model_, {{.region = 0, .offset = 0, .bytes = std::uint64_t{n} * 512}}, 0x11));
  ASSERT_TRUE(Fill(
      model_, {{.region = 0, .offset = layout->items[1].offset, .bytes = layout->items[1].bytes}},
      0x22));
  ASSERT_TRUE(Fill(
      model_, {{.region = 0, .offset = layout->items[2].offset, .bytes = layout->items[2].bytes}},
      0x33));
  const auto copies = md::ForkCopies(*layout, n, footprint, *shareable);
  ASSERT_TRUE(copies.has_value()) << copies.error();
  std::vector<R> copy;
  for (const auto& r : *copies) copy.push_back({.region = 0, .offset = r.offset, .bytes = r.bytes});
  std::vector<R> private_used;
  for (const std::uint64_t e : footprint)
    if (e > 1) private_used.push_back(Ext(e, 1));
  const std::array shared = {Ext(0, 2)};
  auto forked = child_.live.Adopt(
      node_, {.from = &model_.live, .shared = shared, .used = private_used, .copies = copy});
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  const auto expected = ReadOf(model_);
  EXPECT_EQ(ReadOf(child_), expected);
  // Spilled (pre-R5): its mapped blocks made private and written back with
  // the rest; the source's blocks stay with the source.
  en::SpillTrack track;
  ASSERT_TRUE(child_.live.Unshare(node_, 0, &track));
  EXPECT_FALSE(child_.live.aliased());
  EXPECT_EQ(track.written.size(), 1U) << "the two copied extents, recorded as written";
  auto evicting = child_.live.extents();
  std::vector<ExtentId> none;
  std::vector<R> left;
  ASSERT_TRUE(child_.live.LeaveShared(node_, evicting, none, left));
  EXPECT_EQ(evicting.size(), footprint.size());
  EXPECT_TRUE(left.empty());
  ASSERT_TRUE(node_.Evict(evicting));
  EXPECT_TRUE(Released(evicting));
  EXPECT_EQ(ReadOf(child_), expected) << "restored exactly";
  EXPECT_EQ(Describe(Own(model_, 0)).places, 0U);
  // The source's own spill leaves a block another holder keeps resident.
  const auto claim = Publish(model_, 0, 2);
  (void)claim;
  auto source_evicting = model_.live.extents();
  ASSERT_TRUE(model_.live.LeaveShared(node_, source_evicting, none, left));
  EXPECT_EQ(source_evicting.size(), footprint.size() - 2);
  EXPECT_EQ(left.size(), 2U);
  ExpectAudited();
}
