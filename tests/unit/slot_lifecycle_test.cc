// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The shared slot lifecycle (engine/slot_lifecycle.h) on the fake device
// backend: three request slots, each a target and two drafters' state (a
// per-position cache with fixed state, a drafter's cache, a drafter's
// ring). Incremental spill and restore, a checkpoint's three-step restore
// and its refusals, a clean capacity refusal, adoption of kept files with
// the layout and footprint checks, a clear with its peers held, the
// selection guards (pending restore, borrow, verify awaiting its Accept),
// quarantine, and recovery in place; and the challenges: a growth or a
// checkpoint restore refused in a later stage, an adopted restore refused
// partway, a verify's owed commit run after a spill, a checkpoint restore
// (and its copies in) refused until such a commit settled, a borrow or a
// copy out refused until a verify settled, recovery discarding a slot
// whose Accept or checkpoint restore the failure interrupted, a stage's
// saves kept to its own bytes, no step mid-restore, no write record or
// positions for a spilled slot, an owed commit into another stage, and the
// serving sequences around an Accept the guards must leave open.

#include "engine/slot_lifecycle.h"

#include <fcntl.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "engine/coverage.h"
#include "engine/paged_node.h"
#include "engine/runner_memory.h"
#include "engine/support.h"
#include "expected_error.h"
#include "model/state_contract.h"
#include "platform/kept_files.h"
#include "providers/device_runtime.h"

namespace llmp::engine {
// Corrupts a state's books, to prove the invariant pass names each violation.
struct LiveStateTestAccess {
  static auto& Used(LiveState& live, std::size_t region) { return live.regions_.at(region).used; }
  static auto& Kept(LiveState& live, std::size_t region) { return live.regions_.at(region).kept; }
  static auto& Extents(LiveState& live, std::size_t region) {
    return live.regions_.at(region).mapped.extents;
  }
  static auto& Sources(LiveState& live, std::size_t region) {
    return live.regions_.at(region).sources;
  }
};
struct SlotLifecycleTestAccess {
  static bool& Spilled(SlotLifecycle& slots, std::uint32_t slot) {
    return slots.slots_.at(slot).spilled;
  }
};
}  // namespace llmp::engine

namespace {

namespace en = llmp::engine;
namespace md = llmp::model;
namespace pr = llmp::providers;
using llmp::base::Bytes;
using Range = en::LiveState::Range;
constexpr std::uint64_t kExtent = en::kPagedExtent;
constexpr std::uint32_t kContext = 1024;

// The target: a cache of 8 KiB a position (256 positions an extent, four
// extents), then 4 KiB of fixed state in a fifth extent. A drafter's cache
// of 4 KiB a position (two extents), and a drafter's 64 KiB ring.
std::vector<en::StageState> Stages() {
  using C = md::StateTensorContract;
  const auto layout = [](std::vector<C> tensors) {
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0, {.tensors = std::move(tensors)}}};
    return md::Layout(layers, kContext, 64).value();
  };
  return {
      {.name = "target",
       .layout = layout({{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 8192},
                         {.name = "state",
                          .kind = md::StateKind::kRecurrent,
                          .encoding = md::Encoding::kF32,
                          .cell_bytes = 4096,
                          .cells = md::CellRule::kFixed,
                          .fixed_cells = 1,
                          .rollback = md::Rollback::kSnapshot}})},
      {.name = "mtp",
       .layout = layout({{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096}})},
      {.name = "ring",
       .layout = layout({{.name = "ring",
                          .kind = md::StateKind::kDrafterRing,
                          .encoding = md::Encoding::kF32,
                          .cell_bytes = 65536,
                          .cells = md::CellRule::kFixed,
                          .fixed_cells = 1,
                          .rollback = md::Rollback::kSnapshot}})},
  };
}

class Runner final : public en::PagedModel {
 public:
  Runner(en::PagedNode& node, en::SlotLifecycleOptions options)
      : slots(node, std::move(options), 0, 0), node_(node) {}
  en::SlotLifecycle slots;
  std::uint32_t stream() const override { return 0; }
  const llmp::catalog::Closure& fence_closure() const override { return slots.fence(); }
  std::vector<llmp::catalog::ExtentId> managed_extents() const override {
    auto all = slots.state();
    for (const auto& more : {slots.kept_state(), slots.detached_state()}) {
      all.insert(all.end(), more.begin(), more.end());
    }
    return all;
  }
  // As ModelRunner's: forks' mapped blocks go once the fence proved them unread.
  en::Status RetireAfterFence(const en::FenceProof& /*proof*/) override {
    return slots.DropMappedAfterFence();
  }
  en::Status Release() override {
    std::vector<std::string> problems;
    slots.Release(node_.memory(), problems);
    if (!problems.empty()) return std::unexpected(problems.front());
    return {};
  }

 private:
  en::PagedNode& node_;
};

class SlotLifecycleTest : public ::testing::Test {
 protected:
  en::PagedNode node_{
      en::NodeSettings{.compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent}};
  std::unique_ptr<Runner> runner_;
  std::uint64_t fixed_ = 0;
  std::filesystem::path kept_;
  int kept_dir_ = -1;
  std::vector<std::string> invalidated_;
  int dropped_ = 0;
  // The runtime's before_unshare (it drops the slot's entries' claims).
  std::function<void(std::uint32_t)> on_unshare_;
  // The slots whose state moved to another region (region_moved), and
  // whether the runner refuses such moves (region_moving).
  std::vector<std::uint32_t> moved_;
  bool refuse_move_ = false;
  // When not negative: that many region_moving calls pass, the next ones
  // are refused.
  int refuse_moving_after_ = -1;
  // Run before each move (region_moving), as the runner's settling would
  // be.
  std::function<void(std::uint32_t)> on_moving_;
  // Run once a moved slot's plans are rebound (region_moved).
  std::function<void(std::uint32_t)> on_moved_;
  // The runtime's release_claims (it ends the entries claiming them).
  std::function<void(std::span<const llmp::catalog::ExtentId>)> on_release_claims_;
  // Where slots other than 2 spill (spill_place), when set.
  std::filesystem::path spill_override_;
  void* host_ = nullptr;
  bool running_ = false;

  virtual std::uint64_t BudgetExtents() const { return 48; }
  virtual std::vector<en::StageState> MakeStages() const { return Stages(); }
  virtual std::optional<llmp::base::Sha256Digest> ExecutionIdentity() const { return std::nullopt; }
  std::string unbound_layout_;
  en::SlotLifecycle& slots() { return runner_->slots; }

  void SetUp() override {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    std::filesystem::create_directories(scratch);
    ASSERT_TRUE(node_.Open());
    fixed_ = node_.catalog().OccupancyOf(node_.domain()).Total().value();
    en::SlotLifecycleOptions options{.model = "Test",
                                     .slots = 3,
                                     .stages = MakeStages(),
                                     .spec = {},
                                     .read_align = 256,
                                     .spill_place = {},
                                     .spill_directory = scratch,
                                     .invalidate = {},
                                     .drop_plans = {}};
    options.spec[0] = 0x42;
    options.invalidate = [this](std::uint32_t slot) {
      invalidated_.push_back(std::format("{}", slot));
    };
    options.drop_plans = [this] { ++dropped_; };
    options.before_unshare = [this](std::uint32_t slot) {
      if (on_unshare_) on_unshare_(slot);
    };
    options.release_claims = [this](std::span<const llmp::catalog::ExtentId> blocks) {
      if (on_release_claims_) on_release_claims_(blocks);
    };
    options.region_moving = [this](std::uint32_t slot) -> en::Status {
      if (refuse_move_ || refuse_moving_after_ == 0) {
        return std::unexpected("the test refuses to move the slot's plans");
      }
      if (refuse_moving_after_ > 0) --refuse_moving_after_;
      if (on_moving_) on_moving_(slot);
      return {};
    };
    options.region_moved = [this](std::uint32_t slot) {
      moved_.push_back(slot);
      if (on_moved_) on_moved_(slot);
    };
    // Slot 2's state lives in named files kept from "the process before"
    // (D-105): marked bytes at known places.
    kept_ = std::filesystem::path(scratch) / std::format("slot-lifecycle-{}", ::getpid());
    auto dir = llmp::platform::OpenPrivateDirectory(-1, kept_.c_str());
    ASSERT_TRUE(dir.has_value());
    kept_dir_ = *dir;
    const auto stages = MakeStages();
    for (std::uint32_t s = 0; s < stages.size(); ++s) {
      auto file =
          llmp::platform::OpenPrivateFile(kept_dir_, std::format("stage-{}", s).c_str(),
                                          {.write = true, .create = true, .truncate = true});
      ASSERT_TRUE(file.has_value());
      const std::uint64_t size = (stages[s].layout.bytes + kExtent - 1) / kExtent * kExtent;
      const char mark = static_cast<char>(0x50 + s);
      ASSERT_EQ(::ftruncate(file->fd, static_cast<off_t>(size)), 0);
      ASSERT_EQ(::pwrite(file->fd, &mark, 1, 7), 1);
      (void)::close(file->fd);
    }
    options.spill_place = [this, scratch](std::uint32_t slot, std::uint32_t stage) {
      if (slot != 2) {
        return en::LiveState::SpillPlace{
            .directory = spill_override_.empty() ? std::filesystem::path(scratch) : spill_override_,
            .dir = -1,
            .name = {},
            .keep = false};
      }
      return en::LiveState::SpillPlace{
          .directory = {}, .dir = kept_dir_, .name = std::format("stage-{}", stage), .keep = true};
    };
    runner_ = std::make_unique<Runner>(node_, std::move(options));
    auto set = slots().Setup();
    ASSERT_TRUE(set) << llmp::test_support::Failed(set).value_or("");
    unbound_layout_ = slots().kept_layout_id();
    const auto* storage = slots().kept_layout_id().data();
    ASSERT_TRUE(slots().SealExecutionIdentity(ExecutionIdentity()));
    EXPECT_EQ(slots().kept_layout_id().data(), storage);
    const auto sealed = slots().kept_layout_id();
    EXPECT_FALSE(slots().SealExecutionIdentity(ExecutionIdentity()));
    EXPECT_EQ(slots().kept_layout_id(), sealed);
    auto started = node_.Start(Bytes(fixed_ + (BudgetExtents() * kExtent)));
    ASSERT_TRUE(started) << llmp::test_support::Failed(started).value_or("");
    auto registered = slots().Register();
    ASSERT_TRUE(registered) << llmp::test_support::Failed(registered).value_or("");
    (void)::close(kept_dir_);
    kept_dir_ = -1;
    ASSERT_TRUE(node_.scheduler().PinPlaces(slots().reserved_extents()));
    node_.Run();
    running_ = true;
    auto bound = slots().Bind({}, {});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound).value_or("");
    std::vector<llmp::catalog::ExtentId> staging;
    auto host = node_.Pinned(8 * kExtent, 0, staging);
    ASSERT_TRUE(host.has_value()) << host.error();
    host_ = *host;
  }
  void TearDown() override {
    if (runner_ != nullptr) {
      if (node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
      std::array<en::PagedModel*, 1> models = {runner_.get()};
      auto closed = node_.TearDown(models);
      EXPECT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
    }
    if (kept_dir_ >= 0) (void)::close(kept_dir_);
    std::filesystem::remove_all(kept_);
  }

  void Select(std::vector<std::uint32_t> which) {
    auto selected = slots().SelectSlots(which);
    ASSERT_TRUE(selected) << llmp::test_support::Failed(selected).value_or("");
  }
  // Every used range of a slot's stages, the slot's interface's form.
  std::vector<Range> Used(std::uint32_t slot) {
    std::vector<Range> out;
    for (std::size_t s = 0; s < slots().stages(); ++s) {
      for (Range r : slots().live(slot, s).used_ranges()) {
        r.region = s;
        out.push_back(r);
      }
    }
    return out;
  }
  // `ranges` of a slot's state filled with `value` (one job).
  void Fill(std::uint32_t slot, std::span<const Range> ranges, std::uint8_t value) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> at;
    for (const Range& r : ranges) {
      at.emplace_back(slots().live(slot, r.region).base(0) + r.offset, r.bytes);
    }
    auto filled = node_.Job(
        slots().slot_fence(slot),
        [at, value](pr::NativeStream native) {
          for (const auto& [base, bytes] : at) {
            if (!pr::FillAsync(native, en::support::Pointer(base), value, bytes).ok()) {
              return llmp::scheduler::JobResult::kUnknown;
            }
          }
          return llmp::scheduler::JobResult::kQueued;
        },
        "test fill", 0);
    ASSERT_TRUE(filled) << llmp::test_support::Failed(filled).value_or("");
  }
  // Whether every byte of `ranges` is `value` (a copy to the host).
  bool All(std::uint32_t slot, std::span<const Range> ranges, std::uint8_t value) {
    std::uint64_t bytes = 0;
    for (const Range& r : ranges) bytes += r.bytes;
    EXPECT_LE(bytes, 8 * kExtent);
    auto copied = slots().CopyState(slot, host_, ranges, true);
    EXPECT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
    const auto* p = static_cast<const std::uint8_t*>(host_);
    return std::all_of(p, p + bytes, [value](std::uint8_t b) { return b == value; });
  }
  // Pinned memory leaving `room` extents of the budget free (null if it
  // already leaves no more).
  void* Leave(std::uint64_t room) {
    const std::uint64_t budget = fixed_ + (BudgetExtents() * kExtent);
    const std::uint64_t used = Occupancy();
    EXPECT_GE(budget, used + (room * kExtent));
    if (budget <= used + (room * kExtent)) return nullptr;
    std::vector<llmp::catalog::ExtentId> staging;
    auto pad = node_.Pinned(budget - used - (room * kExtent), 0, staging);
    EXPECT_TRUE(pad.has_value()) << pad.error();
    return pad.value_or(nullptr);
  }
  // A verify from `past` (recorded) in the target's stage whose Accept of
  // one row owes the fixed state's commit, which fills it with `value`.
  void OweCommit(std::uint32_t slot, std::uint32_t past, std::uint8_t value) {
    const std::uint64_t at = slots().live(slot, 0).base(0) + (4 * kExtent);
    slots().live(slot, 0).SetCommit(
        [at, value](pr::NativeStream native, std::uint32_t) -> en::LiveState::Queued {
          if (!pr::FillAsync(native, en::support::Pointer(at), value, 4096).ok()) {
            return std::unexpected(en::LiveState::QueueFailure{.unknown = true, .detail = "fill"});
          }
          return {};
        });
    ASSERT_TRUE(slots().RecordWrite(slot, past));
    slots().live(slot, 0).Verified(2);
    ASSERT_TRUE(slots().live(slot, 0).Accept(1));
    ASSERT_TRUE(slots().owed(slot));
  }
  // A job that runs what the slot's stage owes (as a step's QueueOwed
  // does, before its own work), the step recorded as writing from `from`.
  void StepRunsOwed(std::uint32_t slot, std::size_t stage, std::uint32_t from) {
    ASSERT_TRUE(slots().CheckActive(slot));
    ASSERT_TRUE(slots().RecordWrite(slot, from));
    en::LiveState& live = slots().live(slot, stage);
    auto ran = node_.Job(
        slots().slot_fence(slot),
        [&live](pr::NativeStream native) {
          return live.QueueOwed(native) ? llmp::scheduler::JobResult::kQueued
                                        : llmp::scheduler::JobResult::kUnknown;
        },
        "test step", 0);
    ASSERT_TRUE(ran) << llmp::test_support::Failed(ran).value_or("");
    ASSERT_FALSE(slots().owed(slot));
  }
  std::uint64_t Occupancy() {
    std::uint64_t bytes = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          bytes = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "test occupancy"));
    return bytes;
  }
};

TEST_F(SlotLifecycleTest, NullExecutionIdentityPreservesLegacyLayoutAndCannotBeRebound) {
  EXPECT_EQ(slots().kept_layout_id(), unbound_layout_);
  const auto recipe = llmp::base::Sha256().Update("another execution").Finish();
  EXPECT_FALSE(slots().SealExecutionIdentity(recipe));
  EXPECT_EQ(slots().kept_layout_id(), unbound_layout_);
}

TEST_F(SlotLifecycleTest, CursorPublicationChecksEveryOwnerBeforeChangingAnyCursor) {
  const std::array<std::pair<std::uint32_t, std::uint32_t>, 2> invalid{std::pair{0U, 1U},
                                                                       std::pair{1U, kContext + 1}};
  EXPECT_FALSE(slots().SetPositions(invalid));
  EXPECT_EQ(slots().positions(0), 0U);
  EXPECT_EQ(slots().positions(1), 0U);
  const std::array<std::pair<std::uint32_t, std::uint32_t>, 2> duplicated{std::pair{0U, 1U},
                                                                          std::pair{0U, 2U}};
  EXPECT_FALSE(slots().SetPositions(duplicated));
  EXPECT_EQ(slots().positions(0), 0U);
  const std::array<std::pair<std::uint32_t, std::uint32_t>, 2> valid{std::pair{0U, 1U},
                                                                     std::pair{1U, 2U}};
  ASSERT_TRUE(slots().SetPositions(valid));
  EXPECT_EQ(slots().positions(0), 1U);
  EXPECT_EQ(slots().positions(1), 2U);
}

class QualifiedSlotLifecycleTest : public SlotLifecycleTest {
 protected:
  std::optional<llmp::base::Sha256Digest> ExecutionIdentity() const override {
    return llmp::base::Sha256().Update("qualified execution").Finish();
  }
};

TEST_F(QualifiedSlotLifecycleTest, UnboundLayoutRefusesBeforeRestoreOrAdoptionChangesState) {
  const auto sealed = slots().kept_layout_id();
  EXPECT_NE(sealed, unbound_layout_);
  EXPECT_EQ(sealed.size(), unbound_layout_.size());
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 1));
  ASSERT_TRUE(slots().SetPositions(0, 1));
  const auto footprint = Used(0);
  ASSERT_TRUE(slots().ValidateFootprint(1, footprint));
  const auto occupied = Occupancy();
  const auto invalidations = invalidated_.size();
  auto restore = slots().PrepareRestore(0, 1, footprint, unbound_layout_);
  ASSERT_FALSE(restore);
  EXPECT_NE(restore.error().find("source layout differs"), std::string::npos);
  auto adopt = slots().Adopt(2, 1, footprint, unbound_layout_);
  ASSERT_FALSE(adopt);
  EXPECT_NE(adopt.error().find("layout differs"), std::string::npos);
  EXPECT_EQ(slots().positions(0), 1U);
  EXPECT_EQ(slots().positions(2), 0U);
  EXPECT_TRUE(std::ranges::equal(Used(0), footprint, [](const Range& a, const Range& b) {
    return a.region == b.region && a.offset == b.offset && a.bytes == b.bytes;
  }));
  EXPECT_FALSE(slots().adopted(2));
  EXPECT_EQ(invalidated_.size(), invalidations);
  EXPECT_EQ(Occupancy(), occupied);
  EXPECT_FALSE(slots().SealExecutionIdentity(std::nullopt));
  EXPECT_EQ(slots().kept_layout_id(), sealed);
}

// The debug-build invariant pass (docs/architecture.md "Step-boundary
// invariant pass"). Its driver half (SetPositions runs it in sanitizer
// builds) holds through growth, spill and restore and names a used extent
// that is also kept; its catalog half (after RefreshClosures and Spill, on
// the scheduler's thread) holds at each of those boundaries and names each
// disagreement between the slots' books and the catalog.
TEST_F(SlotLifecycleTest, TheInvariantPassHoldsThroughGrowthSpillAndRestoreAndNamesCorruption) {
  using Access = en::LiveStateTestAccess;
  const auto residency = [&](std::optional<std::uint32_t> just_spilled = std::nullopt) {
    std::string out;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          const auto audit =
              slots().CheckResidency(node_.catalog(), node_.scheduler(), just_spilled);
          if (!audit) out = audit.error();
          return {};
        },
        "the test's residency audit"));
    return out;
  };
  const auto violation = [&] {
    const auto audit = slots().CheckInvariants();
    return audit ? std::string() : audit.error();
  };
  Select({0});
  EXPECT_EQ(violation(), "");
  EXPECT_EQ(residency(), "");
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  EXPECT_EQ(violation(), "");
  EXPECT_EQ(residency(), "");
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(violation(), "");
  EXPECT_EQ(residency(0), "");  // written back whole: nonresident and preserved
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_EQ(violation(), "");
  EXPECT_EQ(residency(), "");

  // The driver half: an extent both in use and kept.
  auto& used = Access::Used(slots().live(0, 0), 0);
  auto& kept = Access::Kept(slots().live(0, 0), 0);
  ASSERT_NE(used.at(0), 0);
  kept.at(0) = 1;
  EXPECT_THAT(violation(), ::testing::HasSubstr("extent 0"));
  EXPECT_THAT(violation(), ::testing::HasSubstr("is both used and kept"));
  kept.at(0) = 0;

  // The catalog half. A used extent whose page source would not write it
  // back.
  auto& sources = Access::Sources(slots().live(0, 0), 0);
  const auto id0 = Access::Extents(slots().live(0, 0), 0).at(0);
  const auto set_write_back = [&](bool on) {
    ASSERT_TRUE(node_.Call(
        [&]() -> en::Status {
          sources.at(0).write_back = on;
          if (!node_.scheduler().SetSource(id0, sources.at(0))) return std::unexpected("source");
          return {};
        },
        "the test's source change"));
  };
  set_write_back(false);
  EXPECT_THAT(residency(), ::testing::HasSubstr("is not a write-back place"));
  set_write_back(true);
  EXPECT_EQ(residency(), "");
  // A slot that says it is spilled while its state is leased and resident.
  llmp::catalog::LeaseId lease;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        const std::array ids{id0};
        auto closure = node_.catalog().ClosureOfExtents(ids);
        if (!closure) return std::unexpected("closure");
        auto acquired = node_.catalog().AcquireLease(*closure);
        if (!acquired) return std::unexpected("lease");
        lease = *acquired;
        return {};
      },
      "the test's lease"));
  en::SlotLifecycleTestAccess::Spilled(slots(), 0) = true;
  EXPECT_THAT(residency(), ::testing::HasSubstr("belongs to a spilled slot but has"));
  en::SlotLifecycleTestAccess::Spilled(slots(), 0) = false;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().ReleaseLease(lease)) return std::unexpected("release");
        return {};
      },
      "the test's lease released"));
  // A state extent that is not live state, then one no longer cataloged:
  // an unused extent's identity replaced by a runtime extent's.
  auto& extents = Access::Extents(slots().live(0, 0), 0);
  const auto unused = static_cast<std::size_t>(std::ranges::find(used, 0) - used.begin());
  ASSERT_LT(unused, used.size());  // 300 positions leave some of the cache untouched
  const auto last = extents.at(unused);
  llmp::catalog::ExtentId runtime;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        auto added =
            node_.catalog().AddExtent({.domain = node_.domain(),
                                       .memory_class = llmp::catalog::MemoryClass::kRuntime,
                                       .recovery = llmp::catalog::Recovery::kPinned,
                                       .size = Bytes(kExtent),
                                       .content = {}});
        if (!added) return std::unexpected("add");
        runtime = *added;
        return {};
      },
      "the test's runtime extent"));
  extents.at(unused) = runtime;
  EXPECT_THAT(residency(), ::testing::HasSubstr("not live state to preserve"));
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().RemoveExtent(runtime)) return std::unexpected("remove");
        return {};
      },
      "the test's runtime extent removed"));
  EXPECT_THAT(residency(), ::testing::HasSubstr("is not in the catalog"));
  extents.at(unused) = last;
  // The same extent owned by two stages of one slot, then by two slots.
  auto& other = Access::Extents(slots().live(0, 1), 0);
  const auto saved = other.at(0);
  other.at(0) = extents.at(0);
  EXPECT_THAT(residency(),
              ::testing::HasSubstr("is owned by slot 0 stage 0 and by slot 0 stage 1"));
  other.at(0) = saved;
  auto& peer = Access::Extents(slots().live(1, 0), 0);
  const auto peer_saved = peer.at(0);
  peer.at(0) = extents.at(0);
  EXPECT_THAT(residency(),
              ::testing::HasSubstr("is owned by slot 0 stage 0 and by slot 1 stage 0"));
  peer.at(0) = peer_saved;
  EXPECT_EQ(violation(), "");
  EXPECT_EQ(residency(), "");

  // Last, since it loses state: spilled, then one extent's saved contents
  // forgotten while the slot still counts it as used.
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(residency(0), "");
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().ForgetPreserved(id0)) return std::unexpected("forget");
        return {};
      },
      "the test's lost contents"));
  EXPECT_THAT(residency(), ::testing::HasSubstr("is used but nonresident with no preserved"));
  // Lost contents are what the quarantine is for: quarantined, the state is
  // no longer claimed (and Clear's own boundaries, which run the pass in
  // sanitizer builds, accept it); cleared, the slot no longer counts it, and
  // every boundary agrees again.
  slots().live(0, 0).Quarantine();
  EXPECT_EQ(residency(), "");
  ASSERT_TRUE(slots().Clear(0));
  EXPECT_EQ(violation(), "");
  EXPECT_EQ(residency(), "");
}

TEST_F(SlotLifecycleTest, AllStagesGrowSpillIncrementallyAndRestoreExactly) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  // Target: cache extents 0 and 1, fixed state's extent 4; each drafter one.
  EXPECT_EQ(slots().live(0, 0).extents().size(), 3U);
  EXPECT_EQ(slots().live(0, 1).extents().size(), 1U);
  EXPECT_EQ(slots().live(0, 2).extents().size(), 1U);
  ASSERT_TRUE(slots().SetPositions(0, 300));
  const auto used = Used(0);
  Fill(0, used, 0xA1);
  // Never written back: a spill writes everything.
  EXPECT_EQ(slots().spill_write_bytes(0), 5 * kExtent);
  const auto before = Occupancy();
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_TRUE(slots().spilled(0));
  EXPECT_EQ(before - Occupancy(), 5 * kExtent);
  EXPECT_EQ(slots().spilled_bytes(0), 5 * kExtent);
  EXPECT_TRUE(slots().kept_whole(0));
  EXPECT_FALSE(slots().CheckActive(0));  // spilled: restore first
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_FALSE(slots().spilled(0));
  EXPECT_TRUE(slots().kept_whole(0));
  EXPECT_TRUE(All(0, used, 0xA1));
  // Unchanged since: nothing to write. A write from position 300 changes
  // the cache's second extent, the fixed state and both drafters', not
  // the cache's first.
  EXPECT_EQ(slots().spill_write_bytes(0), 0U);
  ASSERT_TRUE(slots().RecordWrite(0, 300));
  EXPECT_EQ(slots().spill_write_bytes(0), 4 * kExtent);
  EXPECT_FALSE(slots().kept_whole(0));  // its files are behind it now
  const std::array<Range, 1> late = {Range{.region = 0, .offset = 300 * 8192, .bytes = 8192}};
  Fill(0, late, 0xB2);
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_TRUE(All(0, late, 0xB2));
  const std::array<Range, 1> early = {Range{.region = 0, .offset = 0, .bytes = 300 * 8192}};
  EXPECT_TRUE(All(0, early, 0xA1));
  const std::array<Range, 2> drafters = {Range{.region = 1, .offset = 0, .bytes = kExtent},
                                         Range{.region = 2, .offset = 0, .bytes = 65536}};
  EXPECT_TRUE(All(0, drafters, 0xA1));
  EXPECT_TRUE(slots().CheckPlaces());
}

// A restored slot's spill files stay for its next incremental spill and
// occupy disk, which the spill budget counts; released, they hold nothing,
// the state stays as it was, and the next spill writes it whole.
TEST_F(SlotLifecycleTest, ARestoredSlotsRetainedFilesCountAndCanBeReleased) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  const auto used = Used(0);
  Fill(0, used, 0xC3);
  EXPECT_EQ(slots().retained_spill_bytes(0), 0U);  // nothing written back yet
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(slots().retained_spill_bytes(0), 0U);  // spilled: spilled_bytes counts it
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_GE(slots().retained_spill_bytes(0), kExtent);
  EXPECT_EQ(slots().spill_write_bytes(0), 0U);
  ASSERT_TRUE(slots().ReleaseSpillFiles(0));
  EXPECT_EQ(slots().retained_spill_bytes(0), 0U);
  EXPECT_TRUE(All(0, used, 0xC3));
  EXPECT_FALSE(slots().kept_whole(0));
  EXPECT_EQ(slots().spill_write_bytes(0), 5 * kExtent);
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_TRUE(All(0, used, 0xC3));
  EXPECT_TRUE(slots().CheckPlaces());
}

// D-146: a block a claim keeps stays resident through a spill, unwritten
// (left to its holder). Its file is behind it until a spill writes it back:
// never kept whole meanwhile, and once the claim ended the next spill
// writes it (never released as unchanged), so a restore reads its new
// bytes.
TEST_F(SlotLifecycleTest, ASpillLeavesAClaimedBlockBehindItsFileUntilWrittenBack) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  ASSERT_TRUE(slots().kept_whole(0));
  // Written in place, then published (an entry's claim on the extent).
  ASSERT_TRUE(slots().RecordWrite(0, 0));
  const std::array<Range, 1> first = {Range{.region = 0, .offset = 0, .bytes = 8192}};
  Fill(0, first, 0xB2);
  const std::array<Range, 1> block = {Range{.region = 0, .offset = 0, .bytes = kExtent}};
  auto claim = slots().live(0, 0).Publish(node_, block);
  ASSERT_TRUE(claim) << claim.error();
  const auto extent = slots().live(0, 0).reserved_extents().at(0);
  ASSERT_TRUE(slots().Spill(0));
  llmp::catalog::ExtentView view;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        view = node_.catalog().Describe(extent).value();
        return {};
      },
      "test view"));
  EXPECT_EQ(view.state, llmp::catalog::ExtentState::kResident) << "left to its claim";
  EXPECT_EQ(view.saved_generation, 0U);
  EXPECT_FALSE(slots().kept_whole(0)) << "its file lacks the block's new bytes";
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_FALSE(slots().kept_whole(0));
  EXPECT_EQ(slots().spill_write_bytes(0), kExtent) << "the block alone is behind";
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().DropClaim(*claim)) return std::unexpected("test drop");
        return {};
      },
      "test entry expiry"));
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_TRUE(slots().kept_whole(0));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_TRUE(All(0, first, 0xB2));
  const std::array<Range, 1> rest = {
      Range{.region = 0, .offset = 8192, .bytes = (300 * 8192) - 8192}};
  EXPECT_TRUE(All(0, rest, 0xA1));
}

TEST_F(SlotLifecycleTest, ACheckpointRestoresInThreeStepsAndRefusesOutOfOrder) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  const auto footprint = Used(0);
  auto pages = slots().CheckpointRanges(0, 300);
  ASSERT_TRUE(pages) << pages.error();
  // The target's cache extent 0 holds positions 0..255 only: immutable.
  ASSERT_EQ(pages->size(), 4U);
  EXPECT_EQ((*pages)[0].offset, kExtent);
  std::uint64_t page_bytes = 0;
  for (const auto& p : *pages) page_bytes += p.bytes;
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, true));
  std::vector<std::uint8_t> saved(static_cast<const std::uint8_t*>(host_),
                                  static_cast<const std::uint8_t*>(host_) + page_bytes);
  // The conversation goes on: written from 300, grown to 900.
  ASSERT_TRUE(slots().RecordWrite(0, 300));
  Fill(0, *pages, 0xB2);
  ASSERT_TRUE(slots().ReserveStateThrough(0, 900));
  ASSERT_TRUE(slots().SetPositions(0, 900));
  EXPECT_GT(Used(0).size(), footprint.size());
  // Refusals before anything changes: another layout, a footprint short of
  // its positions, completion with nothing pending, a copy in outside one.
  EXPECT_FALSE(slots().PrepareRestore(0, 300, footprint, "gemma2-2b-f16-kv-device-v1:4096"));
  const std::vector<Range> short_print(footprint.begin() + 1, footprint.end());
  EXPECT_FALSE(slots().PrepareRestore(0, 300, short_print, slots().kept_layout_id()));
  EXPECT_FALSE(slots().CompleteRestore(0, 300));
  EXPECT_FALSE(slots().CopyState(0, host_, *pages, false));
  EXPECT_FALSE(slots().restoring(0));
  invalidated_.clear();
  auto prepared = slots().PrepareRestore(0, 300, footprint, slots().kept_layout_id());
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  EXPECT_TRUE(slots().restoring(0));
  EXPECT_EQ(invalidated_.size(), 1U);
  // Exactly the footprint again: the newer tail dropped.
  const auto now = Used(0);
  ASSERT_EQ(now.size(), footprint.size());
  for (std::size_t i = 0; i < now.size(); ++i) {
    EXPECT_EQ(now[i].region, footprint[i].region);
    EXPECT_EQ(now[i].offset, footprint[i].offset);
  }
  // While restoring: no growth, spill, second restore, copy out, or
  // selection dropping it.
  EXPECT_FALSE(slots().ReserveStateThrough(0, 400));
  EXPECT_FALSE(slots().Spill(0));
  EXPECT_FALSE(slots().PrepareRestore(0, 300, footprint, slots().kept_layout_id()));
  EXPECT_FALSE(slots().CopyState(0, host_, *pages, true));
  EXPECT_FALSE(slots().SelectSlots(std::vector<std::uint32_t>{1}));
  EXPECT_FALSE(slots().Restore(0));
  // Pages copied in order: completion refused until the last one lands.
  std::memcpy(host_, saved.data(), saved.size());
  auto* source = static_cast<std::byte*>(host_);
  for (std::size_t i = 0; i < pages->size(); ++i) {
    if (i + 1 == pages->size()) EXPECT_FALSE(slots().CompleteRestore(0, 300));
    ASSERT_TRUE(slots().CopyState(0, source, std::span(*pages).subspan(i, 1), false));
    source += (*pages)[i].bytes;
  }
  EXPECT_FALSE(slots().CompleteRestore(0, 299));
  ASSERT_TRUE(slots().CompleteRestore(0, 300));
  EXPECT_EQ(slots().positions(0), 300U);
  EXPECT_FALSE(slots().restoring(0));
  EXPECT_TRUE(All(0, Used(0), 0xA1));
}

TEST_F(SlotLifecycleTest, KeptFilesAreAdoptedOnlyWhenTheLayoutAndFootprintMatch) {
  // Positions 300: the target's extents 0, 1 and 4 (4 KiB), each drafter's 0.
  const auto stages = Stages();
  const std::vector<Range> footprint = {
      {.region = 0, .offset = 0, .bytes = kExtent},
      {.region = 0, .offset = kExtent, .bytes = kExtent},
      {.region = 0, .offset = 4 * kExtent, .bytes = stages[0].layout.bytes - (4 * kExtent)},
      {.region = 1, .offset = 0, .bytes = kExtent},
      {.region = 2, .offset = 0, .bytes = stages[2].layout.bytes}};
  const auto id = slots().kept_layout_id();
  EXPECT_TRUE(id.starts_with("llmp-state-v2:"));
  EXPECT_FALSE(slots().Adopt(2, 300, footprint, "qwen38-state/1;context=1024"));
  EXPECT_FALSE(slots().Adopt(2, 0, footprint, id));
  EXPECT_FALSE(slots().Adopt(2, 600, footprint, id));  // short of 600 positions
  auto unordered = footprint;
  std::swap(unordered[0], unordered[1]);
  EXPECT_FALSE(slots().Adopt(2, 300, unordered, id));
  auto partial = footprint;
  partial[2].bytes = kExtent;  // past the layout
  EXPECT_FALSE(slots().Adopt(2, 300, partial, id));
  // Not into a slot holding state.
  Select({1});
  ASSERT_TRUE(slots().ReserveStateThrough(1, 10));
  EXPECT_FALSE(slots().Adopt(1, 300, footprint, id));
  // Nor into one whose clear kept zeroed backing, which growth would take
  // back instead of reading the files.
  ASSERT_TRUE(slots().Clear(1));
  EXPECT_EQ(slots().used_bytes(1), 0U);
  EXPECT_FALSE(slots().kept_state().empty());
  EXPECT_FALSE(slots().Adopt(1, 300, footprint, id));
  // Nor into an unusable one.
  slots().live(0, 1).Quarantine();
  EXPECT_FALSE(slots().Adopt(0, 300, footprint, id));
  invalidated_.clear();
  auto adopted = slots().Adopt(2, 300, footprint, id);
  ASSERT_TRUE(adopted) << llmp::test_support::Failed(adopted).value_or("");
  EXPECT_EQ(invalidated_.size(), 1U);
  EXPECT_TRUE(slots().spilled(2));
  EXPECT_TRUE(slots().adopted(2));
  EXPECT_FALSE(slots().kept_whole(2));
  EXPECT_EQ(slots().positions(2), 300U);
  EXPECT_EQ(slots().spilled_bytes(2), 5 * kExtent);
  EXPECT_EQ(slots().used_bytes(2), 0U);
  ASSERT_TRUE(slots().Restore(2));
  EXPECT_FALSE(slots().adopted(2));
  EXPECT_TRUE(slots().kept_whole(2));  // its files hold it as it is
  EXPECT_EQ(Used(2).size(), footprint.size());
  Select({2});
  const std::array<Range, 3> marks = {Range{.region = 0, .offset = 7, .bytes = 1},
                                      Range{.region = 1, .offset = 7, .bytes = 1},
                                      Range{.region = 2, .offset = 7, .bytes = 1}};
  ASSERT_TRUE(slots().CopyState(2, host_, marks, true));
  const auto* p = static_cast<const std::uint8_t*>(host_);
  EXPECT_EQ(p[0], 0x50);
  EXPECT_EQ(p[1], 0x51);
  EXPECT_EQ(p[2], 0x52);
}

TEST_F(SlotLifecycleTest, JoinedClearValidatesAllOwnersBeforeZeroing) {
  Select({0, 1});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "joined clear"));
  constexpr std::array owners{0U, 1U};
  for (const auto index : owners) {
    ASSERT_TRUE(slots().ReserveStateThrough(index, 300));
    ASSERT_TRUE(slots().SetPositions(index, 300));
    Fill(index, Used(index), 0xA1);
  }
  EXPECT_FALSE(slots().ClearMany(std::array{0U, 0U}));
  auto borrow = slots().Borrow(1);
  ASSERT_TRUE(borrow);
  EXPECT_FALSE(slots().ClearMany(owners));
  borrow->Return();
  for (const auto index : owners) EXPECT_TRUE(All(index, Used(index), 0xA1));
  ASSERT_TRUE(slots().ClearMany(owners));
  for (const auto index : owners) {
    EXPECT_EQ(slots().positions(index), 0U);
    EXPECT_EQ(slots().used_bytes(index), 0U);
    ASSERT_TRUE(slots().ReserveStateThrough(index, 300));
    EXPECT_TRUE(All(index, Used(index), 0x00));
  }
  ASSERT_TRUE(node_.EndRequest(0));
}

TEST_F(SlotLifecycleTest, AClearKeepsItsHeldPeersAndResetsTheSlot) {
  Select({0, 1});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().ReserveStateThrough(1, 600));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  Fill(1, Used(1), 0xC3);
  const auto peer = Used(1);
  // Borrowed, or awaiting a verify's Accept: refused.
  auto borrow = slots().Borrow(0);
  ASSERT_TRUE(borrow);
  EXPECT_FALSE(slots().Clear(0));
  borrow->Return();
  slots().live(0, 0).Verified(2);
  EXPECT_FALSE(slots().Clear(0));
  EXPECT_FALSE(slots().ClearIdle(0));  // and held besides
  ASSERT_TRUE(slots().live(0, 0).Accept(1));
  auto cleared = slots().Clear(0);
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  EXPECT_EQ(slots().used_bytes(0), 0U);
  EXPECT_EQ(slots().positions(0), 0U);
  EXPECT_TRUE(slots().usable(0));
  // Its peer still held, every byte as it was.
  EXPECT_TRUE(slots().held(1));
  EXPECT_TRUE(All(1, peer, 0xC3));
  // Regrowth reuses the zeroed backing.
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  EXPECT_TRUE(All(0, Used(0), 0x00));
  ASSERT_TRUE(node_.EndRequest(0));
}

TEST_F(SlotLifecycleTest, SelectionNeverDropsAPendingRestoreABorrowOrAVerify) {
  Select({0, 1});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  ASSERT_TRUE(slots().ReserveStateThrough(1, 300));
  ASSERT_TRUE(slots().SetPositions(1, 300));
  const auto footprint = Used(1);
  const std::vector<std::uint32_t> only_zero = {0};
  // A borrow.
  auto borrow = slots().Borrow(1);
  ASSERT_TRUE(borrow);
  EXPECT_FALSE(slots().SelectSlots(only_zero));
  EXPECT_FALSE(slots().ReserveStateThrough(1, 400));
  EXPECT_FALSE(slots().Spill(1));
  borrow->Return();
  // A verify awaiting its Accept, in a drafter's state.
  slots().live(1, 1).Verified(1);
  EXPECT_FALSE(slots().SelectSlots(only_zero));
  EXPECT_FALSE(slots().Spill(1));
  ASSERT_TRUE(slots().live(1, 1).Accept(1));
  // A pending restore.
  ASSERT_TRUE(slots().PrepareRestore(1, 300, footprint, slots().kept_layout_id()));
  EXPECT_FALSE(slots().SelectSlots(only_zero));
  // Keeping it is fine, and so is dropping it once it completed.
  const std::vector<std::uint32_t> both = {0, 1};
  EXPECT_TRUE(slots().SelectSlots(both));
  auto pages = slots().CheckpointRanges(1, 300);
  EXPECT_FALSE(pages.has_value());  // refused while restoring
  ASSERT_TRUE(node_.EndRequest(0));
  Select({1});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  // Zeros copied in for every page a checkpoint at 300 holds.
  std::vector<Range> all;
  for (std::size_t s = 0; s < slots().stages(); ++s) {
    auto writes = md::CheckpointWrites(slots().layout(s), 300);
    ASSERT_TRUE(writes.has_value());
    for (const Range& r : footprint) {
      if (r.region != s) continue;
      const bool mutable_page = std::ranges::any_of(*writes, [&](const md::StateRange& w) {
        return w.bytes != 0 && w.offset < r.offset + r.bytes && r.offset < w.offset + w.bytes;
      });
      if (mutable_page) all.push_back(r);
    }
  }
  std::memset(host_, 0, 8 * kExtent);
  ASSERT_TRUE(slots().CopyState(1, host_, all, false));
  ASSERT_TRUE(slots().CompleteRestore(1, 300));
  ASSERT_TRUE(node_.EndRequest(0));
  EXPECT_TRUE(slots().SelectSlots(only_zero));
}

TEST_F(SlotLifecycleTest, AQuarantinedSlotRefusesWorkUntilClearedAndItsPeersRunOn) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  slots().live(0, 2).Quarantine();  // a drafter's job failed after writing
  EXPECT_FALSE(slots().usable(0));
  EXPECT_FALSE(slots().CheckActive(0));
  EXPECT_FALSE(slots().ReserveStateThrough(0, 400));
  EXPECT_FALSE(slots().state_refused(0));
  EXPECT_FALSE(slots().Spill(0));
  EXPECT_FALSE(slots().kept_whole(0));
  EXPECT_FALSE(slots().CheckpointRanges(0, 300).has_value());
  ASSERT_TRUE(slots().Clear(0));
  EXPECT_TRUE(slots().usable(0));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 10));
}

TEST_F(SlotLifecycleTest, RecoveryKeepsUntouchedSpilledSlotsAndDiscardsTheRest) {
  Select({1});
  ASSERT_TRUE(slots().ReserveStateThrough(1, 300));
  Fill(1, Used(1), 0xD4);
  const auto spilled = Used(1);
  ASSERT_TRUE(slots().Spill(1));
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  // A failure the cohort cannot prove local.
  slots().Fault();
  EXPECT_TRUE(slots().faulted());
  EXPECT_FALSE(slots().SelectSlots(std::vector<std::uint32_t>{0}));
  EXPECT_FALSE(slots().Restore(1));
  std::vector<std::uint32_t> told;
  dropped_ = 0;
  auto recovered = slots().RecoverInPlace([&](std::uint32_t slot) { told.push_back(slot); });
  ASSERT_TRUE(recovered) << recovered.error();
  EXPECT_EQ(*recovered, 0b001U);
  EXPECT_EQ(told, std::vector<std::uint32_t>{0});
  EXPECT_EQ(dropped_, 1);
  EXPECT_FALSE(slots().faulted());
  EXPECT_EQ(slots().used_bytes(0), 0U);
  EXPECT_EQ(slots().positions(0), 0U);
  EXPECT_TRUE(slots().spilled(1));
  ASSERT_TRUE(slots().Restore(1));
  Select({1});
  EXPECT_TRUE(All(1, spilled, 0xD4));
}

TEST_F(SlotLifecycleTest, AVerifysOwedCommitKeepsTheFilesBehindUntilTheNextWholeSpill) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  ASSERT_EQ(slots().spill_write_bytes(0), 0U);
  // A verify from 300 (recorded) whose Accept owes the fixed state's
  // commit (the model's rebuild of the kept rows).
  const Range fixed{.region = 0, .offset = 4 * kExtent, .bytes = 4096};
  const std::uint64_t at = slots().live(0, 0).base(0) + fixed.offset;
  slots().live(0, 0).SetCommit(
      [at](pr::NativeStream native, std::uint32_t) -> en::LiveState::Queued {
        if (!pr::FillAsync(native, en::support::Pointer(at), 0xEE, 4096).ok()) {
          return std::unexpected(en::LiveState::QueueFailure{.unknown = true, .detail = "fill"});
        }
        return {};
      });
  ASSERT_TRUE(slots().RecordWrite(0, 300));
  slots().live(0, 0).Verified(2);
  // A swap's write-back while it awaits its Accept, or owes its commit,
  // leaves the slot's files behind the state that follows (every stage's
  // extents written by the next spill: a commit may write any stage).
  slots().StateWrittenBack(true);
  EXPECT_EQ(slots().spill_write_bytes(0), 5 * kExtent);
  ASSERT_TRUE(slots().live(0, 0).Accept(1));
  ASSERT_TRUE(slots().owed(0));
  slots().StateWrittenBack(true);
  EXPECT_EQ(slots().spill_write_bytes(0), 5 * kExtent);
  EXPECT_FALSE(slots().kept_whole(0));
  // Spilled and restored with the commit still owed, which then runs as a
  // job of its own that records no write (a settle before a checkpoint):
  // the next spill still writes it, so it comes back.
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  auto settled = slots().live(0, 0).Rollback(node_, slots().slot_fence(0), 0, "test settle");
  ASSERT_TRUE(settled) << llmp::test_support::Failed(settled).value_or("");
  EXPECT_FALSE(slots().owed(0));
  EXPECT_EQ(slots().spill_write_bytes(0), 5 * kExtent);
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_TRUE(All(0, std::array{fixed}, 0xEE));
  EXPECT_TRUE(slots().kept_whole(0));
}

TEST_F(SlotLifecycleTest, ACheckpointRestoreWaitsForAnOwedCommitToSettle) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  const auto footprint = Used(0);
  auto pages = slots().CheckpointRanges(0, 300);
  ASSERT_TRUE(pages) << pages.error();
  std::uint64_t page_bytes = 0;
  for (const auto& p : *pages) page_bytes += p.bytes;
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, true));
  std::vector<std::uint8_t> saved(static_cast<const std::uint8_t*>(host_),
                                  static_cast<const std::uint8_t*>(host_) + page_bytes);
  // A verify from 300 whose Accept owes the fixed state's commit.
  const Range fixed{.region = 0, .offset = 4 * kExtent, .bytes = 4096};
  const std::uint64_t at = slots().live(0, 0).base(0) + fixed.offset;
  slots().live(0, 0).SetCommit(
      [at](pr::NativeStream native, std::uint32_t) -> en::LiveState::Queued {
        if (!pr::FillAsync(native, en::support::Pointer(at), 0xEE, 4096).ok()) {
          return std::unexpected(en::LiveState::QueueFailure{.unknown = true, .detail = "fill"});
        }
        return {};
      });
  ASSERT_TRUE(slots().RecordWrite(0, 300));
  slots().live(0, 0).Verified(2);
  ASSERT_TRUE(slots().live(0, 0).Accept(1));
  ASSERT_TRUE(slots().owed(0));
  // Owed, the commit would run after the restore, over the checkpoint's
  // bytes (or into its dropped tail): refused, nothing changed.
  invalidated_.clear();
  EXPECT_FALSE(slots().PrepareRestore(0, 300, footprint, slots().kept_layout_id()));
  EXPECT_FALSE(slots().restoring(0));
  EXPECT_TRUE(invalidated_.empty());
  // Settled first, the checkpoint comes back exactly and stays.
  ASSERT_TRUE(slots().live(0, 0).Rollback(node_, slots().slot_fence(0), 0, "test settle"));
  EXPECT_TRUE(All(0, std::array{fixed}, 0xEE));
  ASSERT_TRUE(slots().PrepareRestore(0, 300, footprint, slots().kept_layout_id()));
  std::memcpy(host_, saved.data(), saved.size());
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, false));
  ASSERT_TRUE(slots().CompleteRestore(0, 300));
  EXPECT_FALSE(slots().owed(0));
  EXPECT_TRUE(All(0, Used(0), 0xA1));
}

TEST_F(SlotLifecycleTest, AVerifyUnsettledKeepsItsStateFromReadersAndCopies) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  const std::array<Range, 1> fixed = {Range{.region = 0, .offset = 4 * kExtent, .bytes = 4096}};
  // Awaiting its Accept, in the target's or a drafter's stage: the state
  // still holds rows that may be rejected.
  for (const std::size_t stage : {std::size_t{0}, std::size_t{2}}) {
    slots().live(0, stage).Verified(1);
    EXPECT_FALSE(slots().Borrow(0));
    EXPECT_FALSE(slots().borrowed(0));
    EXPECT_FALSE(slots().CopyState(0, host_, fixed, true));
    ASSERT_TRUE(slots().live(0, stage).Accept(1));
  }
  // Owing a commit: the state is not yet what the kept rows leave.
  OweCommit(0, 300, 0xEE);
  EXPECT_FALSE(slots().Borrow(0));
  EXPECT_FALSE(slots().borrowed(0));
  EXPECT_FALSE(slots().CopyState(0, host_, fixed, true));
  // Settled, both proceed and read what the commit left.
  ASSERT_TRUE(slots().live(0, 0).Rollback(node_, slots().slot_fence(0), 0, "test settle"));
  auto borrow = slots().Borrow(0);
  ASSERT_TRUE(borrow);
  EXPECT_TRUE(All(0, fixed, 0xEE));
  borrow->Return();
}

TEST_F(SlotLifecycleTest, ACheckpointRestoreTakesNoPageWhileAVerifyOwes) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  const auto footprint = Used(0);
  auto pages = slots().CheckpointRanges(0, 300);
  ASSERT_TRUE(pages) << pages.error();
  std::uint64_t page_bytes = 0;
  for (const auto& p : *pages) page_bytes += p.bytes;
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, true));
  std::vector<std::uint8_t> saved(static_cast<const std::uint8_t*>(host_),
                                  static_cast<const std::uint8_t*>(host_) + page_bytes);
  ASSERT_TRUE(slots().RecordWrite(0, 300));
  Fill(0, *pages, 0xB2);
  ASSERT_TRUE(slots().PrepareRestore(0, 300, footprint, slots().kept_layout_id()));
  // A verify run while restoring (the runner's to refuse) owes a commit:
  // a page copied in now would be overwritten by its settle, which
  // completion would then accept. Refused until settled.
  OweCommit(0, 300, 0xEE);
  std::memcpy(host_, saved.data(), saved.size());
  EXPECT_FALSE(slots().CopyState(0, host_, *pages, false));
  EXPECT_FALSE(slots().CompleteRestore(0, 300));
  ASSERT_TRUE(slots().live(0, 0).Rollback(node_, slots().slot_fence(0), 0, "test settle"));
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, false));
  ASSERT_TRUE(slots().CompleteRestore(0, 300));
  EXPECT_TRUE(All(0, Used(0), 0xA1));
}

TEST_F(SlotLifecycleTest, RecoveryDiscardsASlotWhoseAcceptTheFailureSkipped) {
  Select({0, 1});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().ReserveStateThrough(1, 300));
  Fill(0, Used(0), 0xC3);
  const auto kept = Used(0);
  // Slot 1's verify ran; the failure came before its Accept.
  slots().live(1, 1).Verified(1);
  ASSERT_TRUE(node_.EndRequest(0));
  std::vector<std::uint32_t> told;
  auto recovered = slots().RecoverInPlace([&](std::uint32_t slot) { told.push_back(slot); });
  ASSERT_TRUE(recovered) << recovered.error();
  EXPECT_EQ(*recovered, 0b010U);
  EXPECT_EQ(told, std::vector<std::uint32_t>{1});
  EXPECT_FALSE(slots().verify_pending(1));
  EXPECT_EQ(slots().used_bytes(1), 0U);
  // Otherwise no selection without it could ever be made again.
  Select({0});
  EXPECT_TRUE(All(0, kept, 0xC3));
}

TEST_F(SlotLifecycleTest, RecoveryDiscardsACheckpointRestoreTheFailureInterrupted) {
  // Into state, or into nothing.
  for (const std::uint32_t positions : {300U, 0U}) {
    Select({1});
    std::vector<Range> footprint;
    if (positions != 0) {
      ASSERT_TRUE(slots().ReserveStateThrough(1, positions));
      footprint = Used(1);
    }
    ASSERT_TRUE(slots().PrepareRestore(1, positions, footprint, slots().kept_layout_id()));
    auto recovered = slots().RecoverInPlace();
    ASSERT_TRUE(recovered) << recovered.error();
    EXPECT_EQ(*recovered, 0b010U);
    EXPECT_FALSE(slots().restoring(1));
    Select({0});
  }
}

TEST_F(SlotLifecycleTest, ALocalFailureDiscardsOnlyItsSlotAndDropsStaleBorrows) {
  Select({0, 1});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().ReserveStateThrough(1, 300));
  Fill(1, Used(1), 0xC3);
  const auto peer = Used(1);
  auto stale = slots().Borrow(1);  // a reader whose Return the failure skipped
  ASSERT_TRUE(stale);
  slots().live(0, 1).Quarantine();  // slot 0's drafter job failed after writing
  ASSERT_TRUE(node_.EndRequest(0));
  std::vector<std::uint32_t> told;
  auto recovered = slots().RecoverInPlace([&](std::uint32_t slot) { told.push_back(slot); });
  ASSERT_TRUE(recovered) << recovered.error();
  EXPECT_EQ(*recovered, 0b001U);
  EXPECT_EQ(told, std::vector<std::uint32_t>{0});
  EXPECT_EQ(slots().used_bytes(0), 0U);
  EXPECT_TRUE(slots().usable(0));
  EXPECT_FALSE(slots().borrowed(1));
  Select({1});
  EXPECT_TRUE(All(1, peer, 0xC3));
  // The stale reader's return, after a new reader's borrow, returns
  // nothing: the new borrow holds.
  auto fresh = slots().Borrow(1);
  ASSERT_TRUE(fresh) << fresh.error();
  stale->Return();
  EXPECT_TRUE(slots().borrowed(1));
  EXPECT_FALSE(slots().Spill(1));
  fresh->Return();
  EXPECT_FALSE(slots().borrowed(1));
  EXPECT_TRUE(slots().Spill(1));
}

// L1: a verify's snapshot saves only its own stage's bytes. The file-current
// mark is per stage (a stage owing a restore is written whole by the next
// spill); a save of another stage's bytes would be restored behind that
// stage's file.
TEST_F(SlotLifecycleTest, AStagesVerifySavesOnlyItsOwnStagesBytes) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  en::RunnerMemory memory(node_, 0, 0);
  constexpr std::uint64_t kSnapshot = 4096;
  auto snapshot = memory.Pinned(kSnapshot);
  ASSERT_TRUE(snapshot) << snapshot.error();
  en::LiveState& ring = slots().live(0, 2);
  ring.SnapshotAt(reinterpret_cast<std::uint64_t>(*snapshot), kSnapshot);
  ASSERT_TRUE(ring.AllocateSnapshot(memory, 8));
  const std::uint64_t own = ring.base(0);
  const std::uint64_t bytes = slots().layout(2).bytes;
  ring.BeginSaves();
  EXPECT_TRUE(ring.Save(own, 256, 0));
  EXPECT_TRUE(ring.Save(own + bytes - 256, 256, -1));
  // The target's bytes, the other drafter's, another slot's, and ranges
  // straddling its own region's ends: refused.
  EXPECT_FALSE(ring.Save(slots().live(0, 0).base(0), 256, 0));
  EXPECT_FALSE(ring.Save(slots().live(0, 1).base(0), 256, 0));
  EXPECT_FALSE(ring.Save(slots().live(1, 2).base(0), 256, 0));
  EXPECT_FALSE(ring.Save(own - 256, 512, 0));
  EXPECT_FALSE(ring.Save(own + bytes - 256, 512, 0));
  EXPECT_FALSE(ring.Save(own + bytes, 256, 0));
  EXPECT_EQ(ring.saved().size(), 2U);
  ring.BeginSaves();
}

// L2: between a checkpoint restore's Prepare and Complete the state is
// part old, part checkpoint: no step's work, positions, borrow or
// checkpoint, only the restore's own copies and completion.
TEST_F(SlotLifecycleTest, NoStepRunsBetweenACheckpointRestoresPrepareAndComplete) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  const auto footprint = Used(0);
  auto pages = slots().CheckpointRanges(0, 300);
  ASSERT_TRUE(pages) << pages.error();
  std::uint64_t page_bytes = 0;
  for (const auto& p : *pages) page_bytes += p.bytes;
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, true));
  std::vector<std::uint8_t> saved(static_cast<const std::uint8_t*>(host_),
                                  static_cast<const std::uint8_t*>(host_) + page_bytes);
  ASSERT_TRUE(slots().RecordWrite(0, 300));
  Fill(0, *pages, 0xB2);
  ASSERT_TRUE(slots().PrepareRestore(0, 300, footprint, slots().kept_layout_id()));
  EXPECT_FALSE(slots().CheckActive(0));
  EXPECT_FALSE(slots().SetPositions(0, 301));
  EXPECT_FALSE(slots().Borrow(0));
  EXPECT_FALSE(slots().CheckpointRanges(0, 300).has_value());
  EXPECT_FALSE(slots().usable(0));
  // Its own copies in and completion run; then steps do again.
  std::memcpy(host_, saved.data(), saved.size());
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, false));
  ASSERT_TRUE(slots().CompleteRestore(0, 300));
  EXPECT_TRUE(slots().CheckActive(0));
  EXPECT_TRUE(slots().SetPositions(0, 300));
  EXPECT_TRUE(All(0, Used(0), 0xA1));
  // A clear (the runtime's answer to a failed or cancelled restore) is not
  // a step: it runs mid-restore and ends it.
  ASSERT_TRUE(slots().PrepareRestore(0, 300, footprint, slots().kept_layout_id()));
  ASSERT_TRUE(slots().Clear(0));
  EXPECT_FALSE(slots().restoring(0));
  EXPECT_TRUE(slots().CheckActive(0));
}

// L2: a spilled slot, or an adopted one not yet read back, is in no
// closure: no job writes it, so a write record or positions for it are
// refused (an adopted slot's Restore would otherwise drop the record
// unseen), and nothing changes.
TEST_F(SlotLifecycleTest, ASpilledOrAdoptedSlotTakesNoWriteRecordOrPositions) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  ASSERT_TRUE(slots().Spill(0));
  const std::array<Range, 1> late = {Range{.region = 0, .offset = 300 * 8192, .bytes = 8192}};
  EXPECT_FALSE(slots().RecordWrite(0, 300));
  EXPECT_FALSE(slots().RecordWrite(0, late));
  EXPECT_FALSE(slots().SetPositions(0, 400));
  EXPECT_EQ(slots().positions(0), 300U);
  EXPECT_TRUE(slots().kept_whole(0));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_EQ(slots().spill_write_bytes(0), 0U);
  // A range naming no stage is refused too.
  const std::array<Range, 1> nowhere = {Range{.region = 3, .offset = 0, .bytes = 256}};
  EXPECT_FALSE(slots().RecordWrite(0, nowhere));
  // Adopted.
  const auto stages = Stages();
  const std::vector<Range> footprint = {
      {.region = 0, .offset = 0, .bytes = kExtent},
      {.region = 0, .offset = kExtent, .bytes = kExtent},
      {.region = 0, .offset = 4 * kExtent, .bytes = stages[0].layout.bytes - (4 * kExtent)},
      {.region = 1, .offset = 0, .bytes = kExtent},
      {.region = 2, .offset = 0, .bytes = stages[2].layout.bytes}};
  ASSERT_TRUE(slots().Adopt(2, 300, footprint, slots().kept_layout_id()));
  EXPECT_FALSE(slots().RecordWrite(2, 0));
  EXPECT_FALSE(slots().SetPositions(2, 0));
  EXPECT_EQ(slots().positions(2), 300U);
  ASSERT_TRUE(slots().Restore(2));
  EXPECT_TRUE(slots().kept_whole(2));
  ASSERT_TRUE(slots().RecordWrite(2, 299));
  EXPECT_FALSE(slots().kept_whole(2));
}

// A stage's owed commit is the model's own code: one that writes another
// stage's state (as a target's commit of a drafter's rows could) must not
// leave that stage's file marked current by a write-back while it is owed.
TEST_F(SlotLifecycleTest, AnOwedCommitIntoAnotherStageKeepsThatStagesFileBehind) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  Fill(0, Used(0), 0xA1);
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  const Range drafter{.region = 1, .offset = 0, .bytes = 4096};
  const std::uint64_t at = slots().live(0, 1).base(0);
  slots().live(0, 0).SetCommit(
      [at](pr::NativeStream native, std::uint32_t) -> en::LiveState::Queued {
        if (!pr::FillAsync(native, en::support::Pointer(at), 0xEE, 4096).ok()) {
          return std::unexpected(en::LiveState::QueueFailure{.unknown = true, .detail = "fill"});
        }
        return {};
      });
  ASSERT_TRUE(slots().RecordWrite(0, 300));
  slots().live(0, 0).Verified(2);
  ASSERT_TRUE(slots().live(0, 0).Accept(1));
  slots().StateWrittenBack(true);  // a swap's, while the commit is owed
  ASSERT_TRUE(slots().live(0, 0).Rollback(node_, slots().slot_fence(0), 0, "test settle"));
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_TRUE(All(0, std::array{drafter}, 0xEE));
}

// The guards leave every legitimate serving sequence open: a swap's
// write-back after an Accept, with the owed work run by the next step; a
// borrow once what an Accept owed has run; a checkpoint restore after a
// settle; and recovery after a hang, a slot owing work kept (resident and
// untouched, or spilled) and settled afterwards.
TEST_F(SlotLifecycleTest, ServingSequencesAroundAnAcceptStayOpen) {
  Select({0, 1});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().ReserveStateThrough(1, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  ASSERT_TRUE(slots().SetPositions(1, 300));
  Fill(0, Used(0), 0xA1);
  Fill(1, Used(1), 0xC3);
  const auto footprint = Used(0);
  auto pages = slots().CheckpointRanges(0, 300);
  ASSERT_TRUE(pages) << pages.error();
  std::uint64_t page_bytes = 0;
  for (const auto& p : *pages) page_bytes += p.bytes;
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, true));
  std::vector<std::uint8_t> saved(static_cast<const std::uint8_t*>(host_),
                                  static_cast<const std::uint8_t*>(host_) + page_bytes);
  const std::array<Range, 1> fixed = {Range{.region = 0, .offset = 4 * kExtent, .bytes = 4096}};
  // A swap's write-back after an Accept; the next step runs what it owes.
  OweCommit(0, 300, 0xEE);
  ASSERT_TRUE(node_.EndRequest(0));
  slots().StateWrittenBack(true);
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  StepRunsOwed(0, 0, 301);
  // Borrowed once settled.
  auto borrow = slots().Borrow(0);
  ASSERT_TRUE(borrow);
  EXPECT_TRUE(All(0, fixed, 0xEE));
  borrow->Return();
  ASSERT_TRUE(node_.EndRequest(0));
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  EXPECT_TRUE(All(0, fixed, 0xEE));
  // A checkpoint restore after a settle.
  OweCommit(0, 300, 0xDD);
  ASSERT_TRUE(slots().live(0, 0).Rollback(node_, slots().slot_fence(0), 0, "test settle"));
  auto prepared = slots().PrepareRestore(0, 300, footprint, slots().kept_layout_id());
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  std::memcpy(host_, saved.data(), saved.size());
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, false));
  ASSERT_TRUE(slots().CompleteRestore(0, 300));
  EXPECT_TRUE(All(0, Used(0), 0xA1));
  // A hang with work owed: slot 1 owes a commit, resident and untouched by
  // the failure (slot 0's drafter job, which quarantined it).
  OweCommit(1, 300, 0xEE);
  slots().live(0, 1).Quarantine();
  ASSERT_TRUE(node_.EndRequest(0));
  auto recovered = slots().RecoverInPlace();
  ASSERT_TRUE(recovered) << recovered.error();
  EXPECT_EQ(*recovered, 0b001U);
  EXPECT_TRUE(slots().owed(1));
  Select({1});
  StepRunsOwed(1, 0, 300);
  EXPECT_TRUE(All(1, fixed, 0xEE));
  // Spilled while owing (allowed: the owed work is runtime memory), then a
  // fault the cohort cannot prove local: kept, restored, settled, exact.
  OweCommit(1, 300, 0xBB);
  ASSERT_TRUE(slots().Spill(1));
  Select({0});
  slots().Fault();
  recovered = slots().RecoverInPlace();
  ASSERT_TRUE(recovered) << recovered.error();
  EXPECT_EQ(*recovered & 0b010U, 0U);
  EXPECT_TRUE(slots().spilled(1));
  EXPECT_TRUE(slots().owed(1));
  ASSERT_TRUE(slots().Restore(1));
  Select({1});
  ASSERT_TRUE(slots().live(1, 0).Rollback(node_, slots().slot_fence(1), 0, "test settle"));
  ASSERT_TRUE(slots().Spill(1));
  ASSERT_TRUE(slots().Restore(1));
  EXPECT_TRUE(All(1, fixed, 0xBB));
  const std::array<Range, 1> early = {Range{.region = 0, .offset = 0, .bytes = 300 * 8192}};
  EXPECT_TRUE(All(1, early, 0xC3));
}

// A Gemma-like target: per layer a K and a V cache, a global one a cell a
// position and a local one a ring (window 4,096, chunk 128: 4,352 cells),
// at a context of 8,192 and 2 KiB a cell, so that every tensor spans
// several extents.
class GemmaFootprintTest : public SlotLifecycleTest {
 protected:
  static constexpr std::uint32_t kGemmaContext = 8192, kRows = 128, kWindow = 4096;
  std::vector<en::StageState> MakeStages() const override {
    using C = md::StateTensorContract;
    const auto kv = [](const char* name, bool local) {
      return C{.name = name,
               .kind = local ? md::StateKind::kRing : md::StateKind::kKv,
               .encoding = md::Encoding::kF16,
               .cell_bytes = 2048,
               .cells = local ? md::CellRule::kRing : md::CellRule::kPerPosition,
               .window = local ? kWindow : 0,
               .rollback = local ? md::Rollback::kNone : md::Rollback::kTruncate};
    };
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0, {.tensors = {kv("k", true), kv("v", true)}}},
        {1, {.tensors = {kv("k", false), kv("v", false)}}}};
    std::vector<en::StageState> out;
    out.push_back(
        {.name = "target", .layout = md::Layout(layers, kGemmaContext, kRows, kExtent).value()});
    return out;
  }
  // The whole extents of the stage's layout that `positions` positions read.
  std::vector<Range> Footprint(std::uint32_t positions) const {
    const auto layout = MakeStages().front().layout;
    std::vector<Range> out;
    for (const auto& r : md::UsedThrough(layout, positions, 256).value()) {
      if (r.bytes == 0) continue;
      for (std::uint64_t e = r.offset / kExtent; e <= (r.offset + r.bytes - 1) / kExtent; ++e) {
        out.push_back({0, e * kExtent, std::min(kExtent, layout.bytes - (e * kExtent))});
      }
    }
    std::ranges::sort(out, {}, &Range::offset);
    out.erase(std::unique(out.begin(), out.end(),
                          [](const Range& a, const Range& b) { return a.offset == b.offset; }),
              out.end());
    return out;
  }
};

// A restored footprint must be an ordered set of whole extents that funds
// what the completed positions read, at the ring's and the context's
// boundaries (Gemma's local layers' ring wraps at 4,352 cells).
TEST_F(GemmaFootprintTest, ARestoredFootprintIsOrderedWholeExtentsAtTheRingAndContextBoundaries) {
  for (const std::uint32_t positions : {1U, 4096U, 4224U, 4353U, 8192U}) {
    SCOPED_TRACE(positions);
    const auto footprint = Footprint(positions);
    ASSERT_FALSE(footprint.empty());
    ASSERT_TRUE(slots().ValidateFootprint(positions, footprint));
    auto bad = footprint;
    bad.pop_back();
    EXPECT_FALSE(slots().ValidateFootprint(positions, bad));  // unfunded
    bad = footprint;
    ++bad[0].offset;
    EXPECT_FALSE(slots().ValidateFootprint(positions, bad));  // not an extent
    bad = footprint;
    --bad[0].bytes;
    EXPECT_FALSE(slots().ValidateFootprint(positions, bad));  // not a whole one
    bad = footprint;
    bad[0].region = 1;
    EXPECT_FALSE(slots().ValidateFootprint(positions, bad));  // no such stage
    bad = footprint;
    bad.push_back(bad.back());
    EXPECT_FALSE(slots().ValidateFootprint(positions, bad));  // repeated
    bad = footprint;
    std::ranges::reverse(bad);
    EXPECT_FALSE(slots().ValidateFootprint(positions, bad));  // out of order
    bad = footprint;
    bad.back().offset = std::numeric_limits<std::uint64_t>::max();
    EXPECT_FALSE(slots().ValidateFootprint(positions, bad));                // past the layout
    EXPECT_FALSE(slots().ValidateFootprint(0, footprint));                  // backing for nothing
    EXPECT_FALSE(slots().ValidateFootprint(kGemmaContext + 1, footprint));  // past the context
  }
  EXPECT_TRUE(slots().ValidateFootprint(0, {}));
}

// A raw/compressed bank begins inside an extent and crosses its boundary.
// A fact proves its virtual layout; only admission proves live backing.
class StateBankFootprintTest : public SlotLifecycleTest {
 protected:
  std::vector<en::StageState> MakeStages() const override {
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0,
         {.tensors = {{.name = "prefix",
                       .cell_bytes = 3 * kExtent / 4,
                       .cells = md::CellRule::kFixed,
                       .fixed_cells = 1},
                      {.name = "raw",
                       .kind = md::StateKind::kRing,
                       .cell_bytes = 1024,
                       .cells = md::CellRule::kRing,
                       .window = 128,
                       .ring_reads_whole = true},
                      {.name = "compressed",
                       .kind = md::StateKind::kCompressed,
                       .cell_bytes = 1024,
                       .cells = md::CellRule::kPerBlock,
                       .block_ratio = 4,
                       .basis = md::BlockBasis::kPositions,
                       .dummy_last = true}}}}};
    return {{.name = "target", .layout = md::Layout(layers, 65536, 512).value()}};
  }
};

TEST_F(StateBankFootprintTest, WholeSpanCoverageRequiresOnlyTheAdmittedExtents) {
  namespace kn = llmp::kernels;
  const auto layout = MakeStages().front().layout;
  ASSERT_EQ(layout.items[1].offset, 3 * kExtent / 4);
  const std::array slices{md::StateSlice{.tensor = 1, .cells = layout.items[1].cells},
                          md::StateSlice{.tensor = 2, .cells = 512}};
  const auto bank = md::ContiguousStateSpan(layout, slices);
  ASSERT_TRUE(bank);
  Select({0});
  const auto base = slots().live(0, 0).base(0);
  const std::array use{kn::TensorUse{.address = base + bank->range.offset,
                                     .bytes = bank->range.bytes,
                                     .role = llmp::ir::Role::kState}};
  en::Coverage before;
  en::CheckCoverage(node_, 0, use, "unbacked bank ", before);
  EXPECT_EQ(before.violations, 0U);  // state coverage checks its virtual reservation
  EXPECT_FALSE(node_.Covered(use[0].address, use[0].bytes, 0, true));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 2048, 2048));
  ASSERT_TRUE(slots().SetPositions(0, 2048));
  // The bank intersects extents 0 and 1; the last dummy is in extent 9.
  // The rest of the virtual cache remains unbacked.
  EXPECT_EQ(slots().live(0, 0).extents().size(), 3U);
  en::Coverage admitted;
  en::CheckCoverage(node_, 0, use, "admitted bank ", admitted);
  EXPECT_EQ(admitted.violations, 0U) << admitted.first_violation;
  EXPECT_EQ(node_.Covered(use[0].address, use[0].bytes, 0, true),
            llmp::catalog::MemoryClass::kLiveState);
  const std::array ranges{
      Range{.region = 0, .offset = bank->range.offset, .bytes = bank->range.bytes}};
  Fill(0, ranges, 0x7E);
  EXPECT_TRUE(All(0, ranges, 0x7E));
  // A wider prefix is physically contiguous but reaches absent extent 2.
  // The resident-coverage audit rejects it despite a valid layout fact.
  // The ordinary state coverage check still recognizes its reservation.
  auto wider = slices;
  wider[1].cells = 2048;
  const auto outside = md::ContiguousStateSpan(layout, wider);
  ASSERT_TRUE(outside);
  const std::array absent{kn::TensorUse{.address = base + outside->range.offset,
                                        .bytes = outside->range.bytes,
                                        .role = llmp::ir::Role::kState}};
  en::Coverage rejected;
  en::CheckCoverage(node_, 0, absent, "unadmitted bank ", rejected);
  EXPECT_EQ(rejected.violations, 0U);
  EXPECT_FALSE(node_.Covered(absent[0].address, absent[0].bytes, 0, true));
  EXPECT_EQ(slots().live(0, 0).extents().size(), 3U);
}

// Native scoring loads complete 64-key tiles within the declared C, even
// when visibility is zero. Admission follows the typed key view, not counts.
class IndexKeyFootprintTest : public SlotLifecycleTest {
 protected:
  std::vector<en::StageState> MakeStages() const override {
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0,
         {.tensors = {{.name = "prefix",
                       .cell_bytes = kExtent - 256,
                       .cells = md::CellRule::kFixed,
                       .fixed_cells = 1},
                      {.name = "index",
                       .kind = md::StateKind::kIndex,
                       .cell_bytes = 256,
                       .cells = md::CellRule::kPerBlock,
                       .block_ratio = 4,
                       .basis = md::BlockBasis::kPositions,
                       .dummy_last = true}}}}};
    return {{.name = "target", .layout = md::Layout(layers, 131072, 512).value()}};
  }
};

TEST_F(IndexKeyFootprintTest, PaddedKeyClosureIsBackedIndependentlyOfVisibleCounts) {
  const auto layout = MakeStages().front().layout;
  const auto& key = layout.items[1];
  ASSERT_EQ(key.offset, kExtent - 256);
  ASSERT_EQ((key.offset + (key.cells - 1) * key.contract.cell_bytes) / kExtent, 4U);
  const auto used = md::UsedThrough(layout, 2048, 2048);
  ASSERT_TRUE(used);
  constexpr std::uint64_t cells = 512;
  EXPECT_TRUE(std::ranges::any_of(*used, [&](const md::StateRange& r) {
    return r.offset <= key.offset && key.offset + cells * 256 <= r.offset + r.bytes;
  }));
  Select({0});
  const auto address = slots().live(0, 0).base(0) + key.offset;
  EXPECT_FALSE(node_.Covered(address, cells * 256, 0, true));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 2048, 2048));
  for (const std::int32_t visible : {0, 1, 511, 512}) {
    SCOPED_TRACE(visible);
    EXPECT_EQ(node_.Covered(address, cells * 256, 0, true), llmp::catalog::MemoryClass::kLiveState);
  }
  // Prefix+keys cross extent0/1, and only the last dummy needs extent4.
  EXPECT_EQ(slots().live(0, 0).extents().size(), 3U);
  EXPECT_FALSE(node_.Covered(slots().live(0, 0).base(0) + 2 * kExtent, 256, 0, true));
  EXPECT_FALSE(node_.Covered(address, 12288 * 256, 0, true));  // absent extent2
  EXPECT_EQ(slots().live(0, 0).extents().size(), 3U);
}

class LowCapacitySlotTest : public SlotLifecycleTest {
 protected:
  std::uint64_t BudgetExtents() const override { return 16; }
};

TEST_F(LowCapacitySlotTest, ARestoreRefusedForCapacityLeavesTheSlotSpilledAndUsable) {
  // Slot 0's state (5 extents) spilled; slot 1's (8) held in a request,
  // beside the host buffer (4): no room to bring slot 0 back.
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  Fill(0, Used(0), 0xE5);
  const auto used = Used(0);
  ASSERT_TRUE(slots().Spill(0));
  Select({1});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  ASSERT_TRUE(slots().ReserveStateThrough(1, 1000));
  auto refused = slots().Restore(0);
  EXPECT_FALSE(refused);
  EXPECT_TRUE(slots().state_refused(0));
  EXPECT_TRUE(slots().spilled(0));
  EXPECT_TRUE(slots().usable(0));
  EXPECT_FALSE(slots().faulted());
  // Room made (the runtime's reclaim order spills the idle peer), it comes
  // back exactly.
  ASSERT_TRUE(node_.EndRequest(0));
  ASSERT_TRUE(slots().Spill(1));
  auto restored = slots().Restore(0);
  ASSERT_TRUE(restored) << llmp::test_support::Failed(restored).value_or("");
  EXPECT_FALSE(slots().state_refused(0));
  Select({0});
  EXPECT_TRUE(All(0, used, 0xE5));
}

TEST_F(LowCapacitySlotTest, AGrowthRefusedInALaterStageKeepsTheEarlierStagesFreshPagesHeld) {
  Select({0});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  const auto before = Used(0);
  Fill(0, before, 0xA1);
  // To 1000 positions the target's cache needs two more extents and the
  // drafter's one: room for the target's alone.
  void* pad = Leave(2);
  ASSERT_NE(pad, nullptr);
  EXPECT_FALSE(slots().ReserveStateThrough(0, 1000));
  EXPECT_TRUE(slots().state_refused(0));
  EXPECT_TRUE(slots().usable(0));
  EXPECT_FALSE(slots().faulted());
  EXPECT_EQ(slots().live(0, 0).extents().size(), 5U);
  EXPECT_EQ(slots().live(0, 1).extents().size(), 1U);
  // The target's fresh pages are leased with the rest of the slot.
  for (const auto id : slots().live(0, 0).extents()) {
    EXPECT_TRUE(std::ranges::any_of(slots().execution().extents,
                                    [id](const auto& e) { return e.first == id; }));
  }
  EXPECT_TRUE(All(0, before, 0xA1));
  // Room made, it grows whole, its contents as they were.
  ASSERT_TRUE(node_.FreePinned(pad));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 1000));
  EXPECT_FALSE(slots().state_refused(0));
  EXPECT_EQ(slots().live(0, 1).extents().size(), 2U);
  EXPECT_TRUE(All(0, before, 0xA1));
  ASSERT_TRUE(node_.EndRequest(0));
}

TEST_F(LowCapacitySlotTest, ACheckpointRestoreRefusedInALaterStageDropsNothing) {
  Select({0});
  ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "test request"));
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  const auto before = Used(0);
  Fill(0, before, 0xA1);
  // A footprint at 200 positions that drops the target's second cache
  // extent and adds the drafter cache's second: the drafter's growth
  // has no room.
  const auto stages = Stages();
  const std::vector<Range> footprint = {
      {.region = 0, .offset = 0, .bytes = kExtent},
      {.region = 0, .offset = 4 * kExtent, .bytes = stages[0].layout.bytes - (4 * kExtent)},
      {.region = 1, .offset = 0, .bytes = kExtent},
      {.region = 1, .offset = kExtent, .bytes = kExtent},
      {.region = 2, .offset = 0, .bytes = stages[2].layout.bytes}};
  void* pad = Leave(0);
  invalidated_.clear();
  EXPECT_FALSE(slots().PrepareRestore(0, 200, footprint, slots().kept_layout_id()));
  EXPECT_TRUE(invalidated_.empty());  // what its runner derived still holds
  EXPECT_TRUE(slots().state_refused(0));
  EXPECT_FALSE(slots().restoring(0));
  EXPECT_TRUE(slots().usable(0));
  // Nothing dropped: the target's second extent is still there, as it was.
  EXPECT_EQ(Used(0).size(), before.size());
  EXPECT_TRUE(All(0, before, 0xA1));
  // Room made, the footprint exactly.
  if (pad != nullptr) ASSERT_TRUE(node_.FreePinned(pad));
  auto prepared = slots().PrepareRestore(0, 200, footprint, slots().kept_layout_id());
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  const auto now = Used(0);
  ASSERT_EQ(now.size(), footprint.size());
  for (std::size_t i = 0; i < now.size(); ++i) {
    EXPECT_EQ(now[i].region, footprint[i].region);
    EXPECT_EQ(now[i].offset, footprint[i].offset);
  }
  std::memset(host_, 0x5A, 8 * kExtent);
  ASSERT_TRUE(slots().CopyState(0, host_, footprint, false));
  ASSERT_TRUE(slots().CompleteRestore(0, 200));
  EXPECT_TRUE(All(0, footprint, 0x5A));
  ASSERT_TRUE(node_.EndRequest(0));
}

TEST_F(LowCapacitySlotTest, AnAdoptedRestoreRefusedPartwayResumesFromTheFiles) {
  // The kept state at 300 positions: the target's three extents, then
  // each drafter's one; room for the target's alone.
  const auto stages = Stages();
  const std::vector<Range> footprint = {
      {.region = 0, .offset = 0, .bytes = kExtent},
      {.region = 0, .offset = kExtent, .bytes = kExtent},
      {.region = 0, .offset = 4 * kExtent, .bytes = stages[0].layout.bytes - (4 * kExtent)},
      {.region = 1, .offset = 0, .bytes = kExtent},
      {.region = 2, .offset = 0, .bytes = stages[2].layout.bytes}};
  ASSERT_TRUE(slots().Adopt(2, 300, footprint, slots().kept_layout_id()));
  void* pad = Leave(3);
  ASSERT_NE(pad, nullptr);
  EXPECT_FALSE(slots().Restore(2));
  EXPECT_TRUE(slots().state_refused(2));
  EXPECT_TRUE(slots().spilled(2));
  EXPECT_TRUE(slots().adopted(2));
  EXPECT_TRUE(slots().usable(2));
  EXPECT_FALSE(slots().kept_whole(2));
  // The target's pages read and held while the drafter grew: not taken
  // as its victims.
  EXPECT_EQ(slots().live(2, 0).extents().size(), 3U);
  EXPECT_TRUE(slots().live(2, 1).extents().empty());
  // Evicted meanwhile (written back to its file), then the rest made room.
  ASSERT_TRUE(node_.Evict(slots().live(2, 0).extents()));
  ASSERT_TRUE(node_.FreePinned(pad));
  auto restored = slots().Restore(2);
  ASSERT_TRUE(restored) << llmp::test_support::Failed(restored).value_or("");
  EXPECT_FALSE(slots().adopted(2));
  EXPECT_FALSE(slots().spilled(2));
  EXPECT_TRUE(slots().kept_whole(2));
  Select({2});
  const std::array<Range, 3> marks = {Range{.region = 0, .offset = 7, .bytes = 1},
                                      Range{.region = 1, .offset = 7, .bytes = 1},
                                      Range{.region = 2, .offset = 7, .bytes = 1}};
  ASSERT_TRUE(slots().CopyState(2, host_, marks, true));
  const auto* p = static_cast<const std::uint8_t*>(host_);
  EXPECT_EQ(p[0], 0x50);
  EXPECT_EQ(p[1], 0x51);
  EXPECT_EQ(p[2], 0x52);
}

// One stage only, the target's, in a small budget.
class OneStageSlotTest : public SlotLifecycleTest {
 protected:
  std::uint64_t BudgetExtents() const override { return 16; }
  std::vector<en::StageState> MakeStages() const override { return {Stages().front()}; }
};

// D-146: a branch that maps all of its state from another slot, whose
// spill's copy on write is refused for room once its blocks were unmapped,
// holds no extent but its positions: its state is lost, so recovery
// discards the slot (positions reset, its consumers told), never keeps it
// as one holding nothing.
TEST_F(OneStageSlotTest, RecoveryDiscardsABranchWhoseCopyOnWriteLostItsState) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, 300));
  ASSERT_TRUE(slots().SetPositions(0, 300));
  const auto used = Used(0);
  Fill(0, used, 0xA1);
  // Slot 1 maps every extent slot 0 uses: the cache's first two and the
  // fixed state's.
  const std::array<Range, 2> shared = {Range{.region = 0, .offset = 0, .bytes = 2 * kExtent},
                                       Range{.region = 0, .offset = 4 * kExtent, .bytes = kExtent}};
  auto adopted = slots().live(1, 0).Adopt(node_, {.from = &slots().live(0, 0), .shared = shared});
  ASSERT_TRUE(adopted) << llmp::test_support::Failed(adopted).value_or("");
  ASSERT_TRUE(slots().SetPositions(1, 300));
  ASSERT_NE(Leave(0), nullptr);  // no room for its private copies
  invalidated_.clear();
  EXPECT_FALSE(slots().Spill(1));
  EXPECT_TRUE(slots().live(1, 0).quarantined());
  EXPECT_TRUE(slots().live(1, 0).extents().empty());
  auto recovered = slots().RecoverInPlace({});
  ASSERT_TRUE(recovered) << recovered.error();
  EXPECT_EQ(*recovered, 0b010U);
  EXPECT_EQ(slots().positions(1), 0U);
  EXPECT_EQ(invalidated_, std::vector<std::string>{"1"});
  EXPECT_FALSE(slots().live(1, 0).quarantined());
  EXPECT_TRUE(slots().usable(1));
  EXPECT_TRUE(All(0, used, 0xA1)) << "the source keeps its blocks";
}

TEST_F(SlotLifecycleTest, RecoverInPlaceRefusesWhileStreamHasUnprovenPinnedWork) {
  Select({0});
  // A copy's buffer whose end is unproven, in the node's quarantine on the
  // slots' stream.
  std::vector<llmp::catalog::ExtentId> staging;
  auto scratch = node_.Pinned(256, 0, staging);
  ASSERT_TRUE(scratch);
  node_.KeepPinned(*scratch, 0U);
  EXPECT_TRUE(node_.HasUnprovenWork(0U));
  EXPECT_FALSE(slots().RecoverInPlace());
  ASSERT_TRUE(node_.FenceStream(0U));
  EXPECT_FALSE(node_.HasUnprovenWork(0U));
  EXPECT_TRUE(slots().RecoverInPlace());
}

// D-146 forks between slots (SlotLifecycle::Fork, R3e1): a hybrid target
// (512-byte KV cells, 4,096 positions an extent, and fixed recurrent state
// packed after them) and a catch-up drafter's KV, laid out by extent.
std::vector<en::StageState> ExtentStages() {
  using C = md::StateTensorContract;
  const auto layout = [](std::vector<C> tensors) {
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0, {.tensors = std::move(tensors)}}};
    return md::ExtentLayout(layers, 16384, 64, kExtent).value();
  };
  return {
      {.name = "target",
       .layout = layout({{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 512},
                         {.name = "state",
                          .kind = md::StateKind::kRecurrent,
                          .encoding = md::Encoding::kF32,
                          .cell_bytes = 4096,
                          .cells = md::CellRule::kFixed,
                          .fixed_cells = 1,
                          .rollback = md::Rollback::kSnapshot}})},
      {.name = "mtp",
       .layout = layout({{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 512}})},
  };
}

class ForkSlotTest : public SlotLifecycleTest {
 protected:
  static constexpr std::uint32_t kN = 9000;  // KV extents 0 and 1 wholly below it
  std::uint64_t BudgetExtents() const override { return 64; }
  std::vector<en::StageState> MakeStages() const override { return ExtentStages(); }
  // The node's teardown runs with forks still mapping their sources'
  // blocks: the runner's retirement unmaps them after the fence
  // (SlotLifecycle::DropMappedAfterFence), so no alias place is left.

  // Slot 0 holds kN positions: each stage's KV cells below kN 0xA1 (0xA3
  // in the drafter's), the target's recurrent state 0xA2, nothing past kN.
  void Source() {
    Select({0});
    ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
    ASSERT_TRUE(slots().SetPositions(0, kN));
    const std::array kv = {Range{.region = 0, .offset = 0, .bytes = std::uint64_t{kN} * 512}};
    const std::array mtp = {Range{.region = 1, .offset = 0, .bytes = std::uint64_t{kN} * 512}};
    const auto& state = slots().layout(0).items[1];
    const std::array fixed = {Range{.region = 0, .offset = state.offset, .bytes = state.bytes}};
    Fill(0, kv, 0xA1);
    Fill(0, fixed, 0xA2);
    Fill(0, mtp, 0xA3);
  }
  // The source again after a round: slot 0 cleared, then filled as Source
  // fills it, under the held request.
  void SourceAgain() {
    Select({0});
    Hold();
    ASSERT_TRUE(slots().Clear(0));
    Source();
    Drop();
  }
  // The slot's used bytes, stage by stage (copied to the host).
  std::vector<std::uint8_t> Read(std::uint32_t slot) {
    const bool opened = !node_.InRequest(0);
    if (opened) Hold();
    std::vector<std::uint8_t> out;
    for (const Range& r : Used(slot)) {
      const std::array one = {r};
      EXPECT_LE(r.bytes, 8 * kExtent);
      auto copied = slots().CopyState(slot, host_, one, true);
      EXPECT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
      if (!copied) break;
      const auto* p = static_cast<const std::uint8_t*>(host_);
      out.insert(out.end(), p, p + r.bytes);
    }
    if (opened && node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
    return out;
  }
  // The cohort's held request (two active slots need one), as a step holds
  // it; Fork ends it for its copies and opens it again.
  void Hold() {
    if (!node_.InRequest(0)) ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "a test step"));
  }
  void Drop() {
    EXPECT_TRUE(node_.InRequest(0)) << "the request open as the fork found it";
    if (node_.InRequest(0)) ASSERT_TRUE(node_.EndRequest(0));
  }
  // Where two byte strings first differ (empty: equal).
  static std::string Differs(const std::vector<std::uint8_t>& got,
                             const std::vector<std::uint8_t>& want) {
    if (got.size() != want.size()) return std::format("{} bytes, not {}", got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (got[i] != want[i]) {
        return std::format("byte {} (extent {} of the read) is {:#x}, not {:#x}", i, i / kExtent,
                           got[i], want[i]);
      }
    }
    return {};
  }
  // The catalog half of the invariant pass (every alias place, every
  // region's own extents, retired ones included): empty when it holds.
  std::string Residency() {
    std::string out;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          const auto audit = slots().CheckResidency(node_.catalog(), node_.scheduler());
          if (!audit) out = audit.error();
          return {};
        },
        "the test's residency audit"));
    return out;
  }
  std::size_t Mapped(std::uint32_t slot, std::size_t stage) {
    std::size_t n = 0;
    for (const auto id : slots().live(slot, stage).extents()) {
      n += slots().live(slot, stage).Maps(id) ? 1 : 0;
    }
    return n;
  }
};

TEST_F(ForkSlotTest, AForkMapsTheSettledBlocksAndCopiesTheRestExactly) {
  Source();
  const auto expected = Read(0);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  auto forked = slots().Fork(1, 0, settled);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(1), kN);
  EXPECT_EQ(Mapped(1, 0), 2U) << "the target's KV extents wholly below kN";
  EXPECT_EQ(Mapped(1, 1), 2U);
  EXPECT_EQ(Used(1).size(), Used(0).size());
  EXPECT_EQ(Read(1), expected) << "byte for byte the source's";
  EXPECT_EQ(Read(0), expected) << "the source unchanged";
  EXPECT_TRUE(slots().usable(1));
}

// M6 R5b2a: a spill is sized block by block from the catalog: it writes
// and frees none of a block another holder keeps (another entry's claim, a
// fork's place), its own entries' claims aside (the spill drops them
// first); a fork's mapped blocks are copied and written but free nothing.
// The spills that follow free what was sized.
TEST_F(ForkSlotTest, ASpillIsSizedByTheBlocksOnlyItHolds) {
  Source();
  const auto blocks_of = [&](std::uint32_t slot) {
    return (slots().live(slot, 0).extents().size() + slots().live(slot, 1).extents().size()) *
           kExtent;
  };
  const auto size = [&](std::uint32_t slot, std::span<const llmp::catalog::ClaimId> own) {
    auto sized = slots().SizeSpill(slot, own);
    EXPECT_TRUE(sized) << llmp::test_support::Failed(sized).value_or("");
    return sized.value_or(en::LiveState::SpillSizes{});
  };
  const auto occupancy = [&]() {
    std::uint64_t total = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          total = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "the test's occupancy"));
    return total;
  };
  const std::uint64_t source_blocks = blocks_of(0);
  ASSERT_GT(source_blocks, 4 * kExtent);
  const auto alone = size(0, {});
  EXPECT_EQ(alone.frees, source_blocks);
  EXPECT_EQ(alone.restores, source_blocks);
  EXPECT_EQ(alone.file, source_blocks);
  EXPECT_EQ(alone.writes, slots().spill_write_bytes(0)) << "nothing on disk yet: all of it";
  EXPECT_EQ(alone.writes, source_blocks);

  // A published entry: its own (the spill drops its claim first) keeps
  // nothing; anyone else's keeps the block, neither written nor freed.
  const std::array block = {Range{.region = 0, .offset = 0, .bytes = kExtent}};
  auto claim = slots().live(0, 0).Publish(node_, block);
  ASSERT_TRUE(claim) << claim.error();
  const std::array own = {*claim};
  const auto with_own = size(0, own);
  EXPECT_EQ(with_own.frees, source_blocks);
  EXPECT_EQ(with_own.writes, alone.writes);
  const auto with_other = size(0, {});
  EXPECT_EQ(with_other.frees, source_blocks - kExtent);
  EXPECT_EQ(with_other.restores, source_blocks - kExtent);
  EXPECT_EQ(with_other.writes, alone.writes - kExtent);
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().DropClaim(*claim)) return std::unexpected("test drop");
        return {};
      },
      "test entry end"));
  EXPECT_EQ(size(0, {}).frees, source_blocks);

  // Forked: the fork's places keep the source's mapped blocks.
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  auto forked = slots().Fork(1, 0, settled);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  const std::uint64_t mapped = (Mapped(1, 0) + Mapped(1, 1)) * kExtent;
  ASSERT_EQ(mapped, 4 * kExtent);
  const auto source = size(0, {});
  EXPECT_EQ(source.frees, source_blocks - mapped) << "the fork's places keep them";
  EXPECT_EQ(source.writes, source_blocks - mapped);
  EXPECT_EQ(source.restores, source_blocks - mapped);
  EXPECT_EQ(source.file, source_blocks) << "its file counts every block, those left too";
  const std::uint64_t fork_blocks = blocks_of(1);
  const auto fork = size(1, {});
  EXPECT_EQ(fork.frees, fork_blocks - mapped) << "its own copies alone";
  EXPECT_EQ(fork.writes, fork_blocks) << "the mapped blocks copied and written too";
  EXPECT_EQ(fork.restores, fork_blocks);
  EXPECT_EQ(fork.file, fork_blocks);

  // The spills free what was sized: the fork's copies its mapped blocks
  // (allocated, then evicted with the rest); once nothing maps the
  // source's blocks, its spill frees them all.
  const std::uint64_t before_fork = occupancy();
  ASSERT_TRUE(slots().Spill(1));
  EXPECT_EQ(before_fork - occupancy(), fork.frees);
  EXPECT_EQ(Mapped(1, 0) + Mapped(1, 1), 0U);
  const auto source_after = size(0, {});
  EXPECT_EQ(source_after.frees, source_blocks) << "nothing maps its blocks any more";
  const std::uint64_t before_source = occupancy();
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(before_source - occupancy(), source_after.frees);
  EXPECT_EQ(slots().spilled_bytes(0), source_after.file) << "what the spill budget counts";
  EXPECT_EQ(size(0, {}).frees, 0U) << "a spilled slot frees nothing more";
  // Restored, its file still holds it: spilled again it writes nothing,
  // and frees and reads back all of it.
  ASSERT_TRUE(slots().Restore(0));
  const auto again = size(0, {});
  EXPECT_EQ(again.writes, 0U) << "unchanged since its file last held it";
  EXPECT_EQ(again.frees, source_blocks);
  EXPECT_EQ(again.restores, source_blocks);
  EXPECT_EQ(again.file, source_blocks);
  EXPECT_EQ(slots().spill_write_bytes(0), 0U);
}

TEST_F(ForkSlotTest, ACatchUpDraftersStageSharesOnlyBelowItsCursor) {
  Source();
  const auto expected = Read(0);
  Select({0, 1, 2});
  Hold();
  // The drafter's catch-up rewrites from 4,000: no extent of it is whole
  // below there, so it maps nothing and copies its cells.
  const std::array<std::uint32_t, 2> settled = {kN, 4000};
  auto forked = slots().Fork(1, 0, settled);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  const std::array<std::uint32_t, 2> past = {kN + 1, kN};
  auto refused = slots().Fork(2, 0, past);
  EXPECT_FALSE(refused) << "a count past the positions";
  EXPECT_NE(llmp::test_support::Failed(refused).value_or("").find("passes"), std::string::npos);
  Drop();
  EXPECT_EQ(Mapped(1, 0), 2U);
  EXPECT_EQ(Mapped(1, 1), 0U);
  EXPECT_EQ(Read(1), expected);
}

TEST_F(ForkSlotTest, TheGuardRefusesARewindIntoSharedBlocksOnEitherSide) {
  Source();
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  // Writes from the positions on meet no shared block.
  EXPECT_TRUE(slots().RecordWrite(0, kN));
  EXPECT_TRUE(slots().RecordWrite(1, kN));
  // A rewind into the blocks: refused in place for the owner (slot 1 maps
  // them), cleanly: both states as they were, the owner usable and not
  // lost (no move inside a request: R3e3 found no product path that
  // writes below the share bound, so the refusal is the answer); the
  // sharer's guard copies them on write (no request is open).
  const auto owner_before = Read(0);
  const auto sharer_before = Read(1);
  EXPECT_FALSE(slots().RecordWrite(0, 100));
  EXPECT_FALSE(slots().RecordWrite(0, 100)) << "refused again, nothing changed";
  EXPECT_TRUE(slots().usable(0));
  EXPECT_FALSE(slots().state_refused(0)) << "not a capacity refusal";
  EXPECT_EQ(slots().positions(0), kN);
  EXPECT_EQ(Mapped(1, 0), 2U) << "the sharer still maps the blocks";
  EXPECT_EQ(Read(0), owner_before);
  EXPECT_EQ(Read(1), sharer_before);
  EXPECT_TRUE(slots().RecordWrite(0, kN)) << "an append still runs";
  auto sharer = slots().RecordWrite(1, 100);
  EXPECT_TRUE(sharer) << llmp::test_support::Failed(sharer).value_or("");
  EXPECT_EQ(Mapped(1, 0), 0U) << "copied on write";
  EXPECT_TRUE(slots().RecordWrite(0, 100)) << "the owner's blocks are its alone again";
}

// A source's drafter whose cursor lags its positions catches up from the
// cursor after a fork: a step of the drafter's stage writes that stage
// alone, so the target's blocks below the positions (mapped by the fork)
// are no rewind and nothing refuses it; a target step from there is one.
TEST_F(ForkSlotTest, ALaggingDraftersCatchUpOnTheSourceIsNoRewindOfTheTarget) {
  Source();
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, 4000};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  EXPECT_EQ(Mapped(1, 0), 2U);
  auto drafter = slots().RecordWrite(0, 4000, /*stage=*/1);
  EXPECT_TRUE(drafter) << llmp::test_support::Failed(drafter).value_or("");
  EXPECT_FALSE(slots().RecordWrite(0, 4000, /*stage=*/0)) << "the target's rewind";
  EXPECT_FALSE(slots().RecordWrite(0, 4000)) << "every stage from there";
  EXPECT_EQ(Mapped(1, 0), 2U) << "the sharer still maps the blocks";
  Drop();
}

// The guard's cost on the hot path: a step from at or above the count a
// stage shared at (an append) is one compare, no scan of the state; a
// write below it is still examined and copied on write.
TEST_F(ForkSlotTest, AnAppendAboveTheShareBoundSkipsTheGuardsScan) {
  Source();
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, 4000};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  const auto scans = [&](std::uint32_t slot) {
    return slots().live(slot, 0).guard_scans() + slots().live(slot, 1).guard_scans();
  };
  for (std::uint32_t slot : {0U, 1U}) {
    EXPECT_TRUE(slots().live(slot, 0).may_share());
    EXPECT_EQ(slots().live(slot, 0).share_bound(), kN);
    // The drafter's stage shared nothing below its cursor: no guard there.
    EXPECT_FALSE(slots().live(slot, 1).may_share());
    EXPECT_EQ(slots().live(slot, 1).share_bound(), 0U);
  }
  const auto before0 = scans(0);
  const auto before1 = scans(1);
  for (std::uint32_t p : {kN, kN + 1, kN + 700}) {
    EXPECT_TRUE(slots().RecordWrite(0, p, /*stage=*/0));
    EXPECT_TRUE(slots().RecordWrite(1, p));
  }
  EXPECT_TRUE(slots().RecordWrite(0, 4000, /*stage=*/1)) << "the drafter's own count";
  EXPECT_EQ(scans(0), before0) << "appends never scan";
  EXPECT_EQ(scans(1), before1);
  // Below the bound: examined, and the sharer copies on write.
  auto rewind = slots().RecordWrite(1, 100);
  EXPECT_TRUE(rewind) << llmp::test_support::Failed(rewind).value_or("");
  EXPECT_GT(scans(1), before1);
  EXPECT_EQ(Mapped(1, 0), 0U) << "copied on write";
}

// R3e2: a source cleared while a fork maps its blocks moves to another
// region (its plans rebound); the blocks stay where the fork maps them,
// never copied, until the fork lets go, and the region they kept is then
// released, since no slot shares any more (a free region is kept only for
// a slot whose state shares). Every such clear moves (the copy is only a
// refused move's fallback), its plans rebound once for all its stages.
TEST_F(ForkSlotTest, AClearedSourceMovesOffTheBlocksItsSharerMaps) {
  Source();
  const auto expected = Read(0);
  for (int round = 0; round < 3; ++round) {
    Select({0, 1});
    Hold();
    const std::array<std::uint32_t, 2> settled = {kN, kN};
    {
      auto forked = slots().Fork(1, 0, settled);
      ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
    }
    EXPECT_EQ(Read(1), expected);
    const std::uint64_t base = slots().live(0, 0).base(0);
    const auto before = slots().release_stats();
    moved_.clear();
    auto cleared = slots().Clear(0);
    ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
    EXPECT_TRUE(node_.InRequest(0)) << "the held request kept";
    const auto& after = slots().release_stats();
    EXPECT_EQ(after.moved, before.moved + 1) << "round " << round << " moves";
    EXPECT_EQ(after.copied, before.copied) << "round " << round << ": nothing copied";
    EXPECT_EQ(moved_, (std::vector<std::uint32_t>{0})) << "its plans rebound once";
    EXPECT_NE(slots().live(0, 0).base(0), base) << "another region";
    EXPECT_EQ(Mapped(1, 0), 2U) << "the sharer still maps the blocks, uncopied";
    EXPECT_EQ(Mapped(1, 1), 2U);
    EXPECT_EQ(slots().retired_regions(0), 1U);
    EXPECT_EQ(slots().region_holders(0), 1U) << "round " << round << ": one, never grown";
    EXPECT_TRUE(slots().live(0, 0).detached_extents().empty());
    EXPECT_EQ(Residency(), "");
    // The source grows and writes its next conversation in its new region.
    auto grown = slots().ReserveStateThrough(0, kN);
    ASSERT_TRUE(grown) << llmp::test_support::Failed(grown).value_or("");
    ASSERT_TRUE(slots().SetPositions(0, kN));
    Fill(0, Used(0), 0x5C);
    EXPECT_EQ(Read(1), expected) << "the sharer keeps the history";
    // Then the sharer lets go and the source's old blocks are collected.
    auto released = slots().Clear(1);
    ASSERT_TRUE(released) << llmp::test_support::Failed(released).value_or("");
    EXPECT_EQ(slots().region_holders(0), 0U) << "no slot shares: the free region released";
    EXPECT_EQ(slots().region_holders(1), 0U);
    Drop();
    EXPECT_EQ(Residency(), "");
    SourceAgain();  // the next round's source: the old conversation again
  }
}

// A swap makes a fork's state its own (Unshare, before its write-backs):
// the retired region whose blocks only that fork mapped is collected then,
// not left resident until a later clear.
TEST_F(ForkSlotTest, UnsharingTheLastSharerCollectsTheRetiredRegion) {
  Source();
  const auto expected = Read(0);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  auto cleared = slots().Clear(0);
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  ASSERT_EQ(slots().release_stats().moved, 1U) << "the first clear moves";
  ASSERT_EQ(slots().retired_regions(0), 1U);
  ASSERT_EQ(Mapped(1, 0), 2U);
  Drop();
  auto unshared = slots().Unshare(1);
  ASSERT_TRUE(unshared) << llmp::test_support::Failed(unshared).value_or("");
  EXPECT_EQ(Mapped(1, 0), 0U);
  EXPECT_EQ(Mapped(1, 1), 0U);
  EXPECT_EQ(slots().retired_regions(0), 0U) << "its blocks evicted with their last sharer";
  EXPECT_EQ(slots().retired_regions(1), 0U);
  EXPECT_TRUE(slots().detached_state().empty());
  EXPECT_EQ(Read(1), expected) << "the fork's own copy";
  EXPECT_EQ(Residency(), "");
}

// A fork that published an entry claims the blocks it maps: its source's
// clear moves the source off them (R3e2), so the fork keeps its mapping
// and its entry (no before_unshare), and the source grows again at once.
TEST_F(ForkSlotTest, AClearedSourceLeavesAPublishedForkItsEntry) {
  Source();
  const auto expected = Read(0);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  const std::array blocks = {Range{.region = 0, .offset = 0, .bytes = 2 * kExtent}};
  auto claim = slots().live(1, 0).Publish(node_, blocks, kN);
  ASSERT_TRUE(claim) << claim.error();
  std::vector<std::uint32_t> unshared;
  on_unshare_ = [&](std::uint32_t slot) { unshared.push_back(slot); };
  Hold();
  auto cleared = slots().Clear(0);
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  EXPECT_TRUE(unshared.empty()) << "nothing unshared";
  EXPECT_EQ(Mapped(1, 0), 2U);
  EXPECT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().ClaimClosure(*claim)) return std::unexpected("the entry is gone");
        return {};
      },
      "the fork's entry"));
  EXPECT_TRUE(slots().live(0, 0).detached_extents().empty()) << "moved off";
  auto grown = slots().ReserveStateThrough(0, kN);
  EXPECT_TRUE(grown) << llmp::test_support::Failed(grown).value_or("");
  EXPECT_EQ(Read(1), expected);
  EXPECT_EQ(Residency(), "");
  // The entry ends; the fork lets go; the retired region frees.
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().DropClaim(*claim)) return std::unexpected("test drop");
        return {};
      },
      "the fork's entry dropped"));
  auto released = slots().Clear(1);
  ASSERT_TRUE(released) << llmp::test_support::Failed(released).value_or("");
  Drop();
  EXPECT_EQ(Residency(), "");
}

// A move the runner refuses moves nothing: the cleared source's sharers
// copy its blocks instead (R3e1), so its next growth is never refused
// while they live, and the fork keeps its bytes.
TEST_F(ForkSlotTest, ARefusedMoveFallsBackToCopying) {
  Source();
  const auto expected = Read(0);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  const std::uint64_t base = slots().live(0, 0).base(0);
  refuse_move_ = true;
  moved_.clear();
  {
    auto cleared = slots().Clear(0);
    ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  }
  refuse_move_ = false;
  EXPECT_TRUE(moved_.empty());
  EXPECT_EQ(slots().live(0, 0).base(0), base) << "nothing moved";
  EXPECT_FALSE(slots().live(0, 0).has_detached()) << "the fork copied them";
  EXPECT_EQ(Mapped(1, 0), 0U);
  EXPECT_EQ(Read(1), expected);
  auto grown = slots().ReserveStateThrough(0, kN);
  EXPECT_TRUE(grown) << llmp::test_support::Failed(grown).value_or("");

  // Fork back from the surviving owner. Copying its blocks must not
  // reacquire the second retiring owner's leases before its discard.
  ASSERT_TRUE(slots().Fork(0, 1, settled));
  refuse_move_ = true;
  const auto copied = slots().release_stats().copied;
  auto cleared = slots().ClearMany(std::array{1U, 0U});
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  EXPECT_GT(slots().release_stats().copied, copied);
  EXPECT_EQ(slots().positions(0), 0U);
  EXPECT_EQ(slots().positions(1), 0U);
  Drop();
  EXPECT_EQ(Residency(), "");
}

// A whole snapshot restored straight into a fork: its mapped blocks are
// unmapped (no copy, the restore overwrites them), never written in
// place, and the source keeps its bytes.
TEST_F(ForkSlotTest, AFullSnapshotRestoresIntoAFork) {
  Source();
  const auto expected = Read(0);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  // Held through the restore, as a step's cohort holds it: the unmapping
  // ends and reopens it.
  const auto footprint = Used(1);
  std::vector<std::uint8_t> snapshot(expected.size());
  for (std::size_t i = 0; i < snapshot.size(); ++i) {
    snapshot[i] = static_cast<std::uint8_t>(0x30 + (i / kExtent));
  }
  auto prepared = slots().PrepareRestore(1, kN, footprint, slots().kept_layout_id(),
                                         /*full_footprint=*/true);
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  EXPECT_FALSE(slots().live(1, 0).aliased());
  EXPECT_FALSE(slots().live(1, 1).aliased());
  std::size_t at = 0;
  for (const Range& r : footprint) {
    std::memcpy(host_, snapshot.data() + at, r.bytes);
    const std::array one = {r};
    auto copied = slots().CopyState(1, host_, one, false);
    ASSERT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
    at += r.bytes;
  }
  auto completed = slots().CompleteRestore(1, kN);
  ASSERT_TRUE(completed) << llmp::test_support::Failed(completed).value_or("");
  Drop();
  EXPECT_TRUE(slots().usable(1));
  EXPECT_EQ(Read(1), snapshot);
  EXPECT_EQ(Read(0), expected) << "the source unchanged";
}

// R3e2: a source rewound by a checkpoint restore below the count its fork
// shares at moves to another region, a fork of itself there (what is
// shareable at the restore's count mapped from the old region, the rest
// copied), then takes the checkpoint's pages; the fork's blocks stay where
// it maps them, uncopied and unchanged.
TEST_F(ForkSlotTest, ARestoreBelowTheForkPointMovesTheSourceOff) {
  constexpr std::uint32_t kP = 5000;  // KV extent 0 wholly below it, extent 1 not
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kP));
  ASSERT_TRUE(slots().SetPositions(0, kP));
  Fill(0, Used(0), 0xA1);
  const auto footprint = Used(0);
  auto pages = slots().CheckpointRanges(0, kP);
  ASSERT_TRUE(pages) << pages.error();
  std::uint64_t page_bytes = 0;
  for (const auto& p : *pages) page_bytes += p.bytes;
  ASSERT_LE(page_bytes, 8 * kExtent);
  ASSERT_TRUE(slots().CopyState(0, host_, *pages, true));
  const std::vector<std::uint8_t> saved(static_cast<const std::uint8_t*>(host_),
                                        static_cast<const std::uint8_t*>(host_) + page_bytes);
  // The conversation goes on to kN, every byte rewritten.
  ASSERT_TRUE(slots().RecordWrite(0, kP));
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  Fill(0, Used(0), 0xB2);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  const auto expected = Read(1);  // cells from kN on are the fork's zeros
  const std::uint64_t base = slots().live(0, 0).base(0);
  moved_.clear();
  auto prepared = slots().PrepareRestore(0, kP, footprint, slots().kept_layout_id());
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  EXPECT_EQ(moved_, (std::vector<std::uint32_t>{0})) << "its plans rebound once";
  EXPECT_NE(slots().live(0, 0).base(0), base);
  EXPECT_EQ(Mapped(0, 0), 1U) << "KV extent 0, shareable at the restore's count, mapped";
  EXPECT_EQ(Mapped(0, 1), 0U) << "a drafter's stage is copied whole";
  EXPECT_EQ(Mapped(1, 0), 2U) << "the fork's blocks stay";
  std::size_t at = 0;
  for (const Range& r : *pages) {
    std::memcpy(host_, saved.data() + at, r.bytes);
    const std::array one = {r};
    auto copied = slots().CopyState(0, host_, one, false);
    ASSERT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
    at += r.bytes;
  }
  auto completed = slots().CompleteRestore(0, kP);
  ASSERT_TRUE(completed) << llmp::test_support::Failed(completed).value_or("");
  Drop();
  EXPECT_TRUE(slots().usable(0));
  EXPECT_EQ(slots().positions(0), kP);
  // The checkpoint's pages hold what it saved; every other byte of the
  // footprint is the state's before the restore.
  std::vector<std::uint8_t> want;
  for (const Range& r : Used(0)) {
    for (std::uint64_t b = r.offset; b < r.offset + r.bytes; ++b) {
      std::uint8_t v = 0xB2;
      std::uint64_t off = 0;
      for (const Range& p : *pages) {
        if (p.region == r.region && b >= p.offset && b < p.offset + p.bytes) {
          v = saved[off + (b - p.offset)];
          break;
        }
        off += p.bytes;
      }
      want.push_back(v);
    }
  }
  EXPECT_EQ(Differs(Read(0), want), "") << "the restored state";
  EXPECT_EQ(Differs(Read(1), expected), "") << "the fork unchanged";
  EXPECT_EQ(Residency(), "");
}

// A source whose spill files are named (D-105: slot 2's) moves with its
// names: after the move each stage's file under its name is the new
// region's (a fresh file), while the old region keeps its old file open,
// unnamed, for the blocks the fork still maps.
TEST_F(ForkSlotTest, AMovedSourceTakesItsNamedSpillFilesAlong) {
  auto dir = llmp::platform::OpenPrivateDirectory(-1, kept_.c_str());
  ASSERT_TRUE(dir.has_value());
  kept_dir_ = *dir;
  Select({2});
  ASSERT_TRUE(slots().Clear(2));
  ASSERT_TRUE(slots().ReserveStateThrough(2, kN));
  ASSERT_TRUE(slots().SetPositions(2, kN));
  Fill(2, Used(2), 0xA1);
  Select({1, 2});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 2, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  const auto fork = Read(1);
  const auto before = slots().live(2, 0).spill_identity();
  ASSERT_TRUE(before.has_value()) << "slot 2 spills to its named file";
  moved_.clear();
  {
    auto cleared = slots().Clear(2);
    ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  }
  ASSERT_EQ(slots().release_stats().moved, 1U) << "the first clear moves";
  ASSERT_NE(std::ranges::find(moved_, 2U), moved_.end());
  const auto now = slots().live(2, 0).spill_identity();
  ASSERT_TRUE(now.has_value()) << "still named";
  EXPECT_NE(now->inode, before->inode) << "a fresh file";
  struct stat st{};
  ASSERT_EQ(::fstatat(kept_dir_, "stage-0", &st, 0), 0);
  EXPECT_EQ(now->inode, static_cast<std::uint64_t>(st.st_ino)) << "under the slot's name";
  ASSERT_TRUE(slots().ReserveStateThrough(2, kN));
  ASSERT_TRUE(slots().SetPositions(2, kN));
  Fill(2, Used(2), 0x5C);
  EXPECT_EQ(Differs(Read(1), fork), "") << "the fork keeps the history";
  EXPECT_EQ(Residency(), "");
  ASSERT_TRUE(slots().Clear(1));
  Drop();
  EXPECT_EQ(slots().region_holders(0), 0U);
  EXPECT_EQ(Residency(), "");
}

// A restore whose move the runner refuses moves nothing: it is refused
// with the source's state as it was (usable, same region, same bytes),
// not lost, and the fork keeps its blocks.
TEST_F(ForkSlotTest, ARestoreWhoseMoveIsRefusedKeepsTheSourcesState) {
  constexpr std::uint32_t kP = 5000;
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kP));
  ASSERT_TRUE(slots().SetPositions(0, kP));
  Fill(0, Used(0), 0xA1);
  const auto footprint = Used(0);
  ASSERT_TRUE(slots().RecordWrite(0, kP));
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  Fill(0, Used(0), 0xB2);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  const auto source = Read(0);
  const auto fork = Read(1);
  const std::uint64_t base = slots().live(0, 0).base(0);
  refuse_move_ = true;
  auto prepared = slots().PrepareRestore(0, kP, footprint, slots().kept_layout_id());
  refuse_move_ = false;
  EXPECT_FALSE(prepared) << "the move was refused";
  EXPECT_TRUE(slots().usable(0)) << "refused before anything moved: not lost";
  EXPECT_EQ(slots().live(0, 0).base(0), base);
  EXPECT_EQ(Differs(Read(0), source), "");
  EXPECT_EQ(Differs(Read(1), fork), "");
  EXPECT_EQ(Residency(), "");
  if (node_.InRequest(0)) ASSERT_TRUE(node_.EndRequest(0));
}

// R3e2b: a restore's move is final only once its growth is granted. Until
// then the old region stays whole, and a failure moves the slot back: its
// state as it was (same region, same bytes, usable), the new region free
// again, the fork's blocks untouched. The source (slot 0; slot 2, whose
// state lives in named files, for NamedRestoreMoveTest) at kN, forked by
// slot 1, both stages shared; Restore() rewinds it to kP below the fork
// point, Restore(true) replaces it whole at kN.
class RestoreMoveTest : public ForkSlotTest {
 protected:
  static constexpr std::uint32_t kP = 5000;  // KV extent 0 wholly below it, extent 1 not
  std::uint32_t src_ = 0;
  // Whether the source spills and restores before it is forked, so its
  // files hold it (kept whole, nothing for a spill to write).
  bool spill_first_ = false;
  bool kept_whole_ = false;
  std::uint64_t spill_write_ = 0;
  std::vector<Range> footprint_, pages_;
  std::vector<std::uint8_t> saved_, source_, fork_;
  std::array<std::uint64_t, 2> base_{};
  void SetUp() override {
    ForkSlotTest::SetUp();
    if (HasFatalFailure()) return;
    Select({src_});
    if (src_ == 2) {
      auto dir = llmp::platform::OpenPrivateDirectory(-1, kept_.c_str());
      ASSERT_TRUE(dir.has_value());
      kept_dir_ = *dir;
      ASSERT_TRUE(slots().Clear(src_));
    }
    ASSERT_TRUE(slots().ReserveStateThrough(src_, kP));
    ASSERT_TRUE(slots().SetPositions(src_, kP));
    Fill(src_, Used(src_), 0xA1);
    footprint_ = Used(src_);
    // The checkpoint at kP: its pages' bytes, for a restore to write back.
    auto pages = slots().CheckpointRanges(src_, kP);
    ASSERT_TRUE(pages) << pages.error();
    pages_ = *pages;
    std::uint64_t page_bytes = 0;
    for (const auto& p : pages_) page_bytes += p.bytes;
    ASSERT_LE(page_bytes, 8 * kExtent);
    ASSERT_TRUE(slots().CopyState(src_, host_, pages_, true));
    saved_.assign(static_cast<const std::uint8_t*>(host_),
                  static_cast<const std::uint8_t*>(host_) + page_bytes);
    ASSERT_TRUE(slots().RecordWrite(src_, kP));
    ASSERT_TRUE(slots().ReserveStateThrough(src_, kN));
    ASSERT_TRUE(slots().SetPositions(src_, kN));
    Fill(src_, Used(src_), 0xB2);
    if (spill_first_) {
      ASSERT_TRUE(slots().Spill(src_));
      ASSERT_TRUE(slots().Restore(src_));
      ASSERT_TRUE(slots().kept_whole(src_));
      ASSERT_EQ(slots().spill_write_bytes(src_), 0U);
    }
    Select({1, src_});
    Hold();
    const std::array<std::uint32_t, 2> settled = {kN, kN};
    auto forked = slots().Fork(1, src_, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
    source_ = Read(src_);
    fork_ = Read(1);
    base_ = {slots().live(src_, 0).base(0), slots().live(src_, 1).base(0)};
    kept_whole_ = slots().kept_whole(src_);
    spill_write_ = slots().spill_write_bytes(src_);
    moved_.clear();
    invalidated_.clear();
  }
  en::Status Restore(bool whole = false) {
    return slots().PrepareRestore(src_, whole ? kN : kP, whole ? Used(src_) : footprint_,
                                  slots().kept_layout_id(), whole);
  }
  // The source as it was before the restore, its fork's blocks untouched,
  // no region holder keeping a state no slot uses.
  void ExpectAsItWas() {
    EXPECT_TRUE(slots().usable(src_)) << "not lost";
    EXPECT_FALSE(slots().restoring(src_));
    EXPECT_EQ(slots().live(src_, 0).base(0), base_[0]) << "back in its old region";
    EXPECT_EQ(slots().live(src_, 1).base(0), base_[1]);
    EXPECT_EQ(Differs(Read(src_), source_), "") << "the source's bytes";
    EXPECT_EQ(Differs(Read(1), fork_), "") << "the fork's bytes";
    EXPECT_EQ(Mapped(1, 0), 2U) << "the fork's blocks stay mapped";
    EXPECT_EQ(slots().retired_regions(0), 0U) << "the new region free again";
    EXPECT_EQ(slots().retired_regions(1), 0U);
    EXPECT_TRUE(invalidated_.empty()) << "what its runner derived still holds";
    EXPECT_EQ(slots().kept_whole(src_), kept_whole_) << "its files' standing kept";
    EXPECT_EQ(slots().spill_write_bytes(src_), spill_write_) << "a spill writes no more";
    EXPECT_EQ(Residency(), "");
  }
  // The rewind (prepared) completed from the checkpoint's saved pages: they
  // hold what it saved, the fork unchanged.
  void CompleteRewind() {
    std::size_t at = 0;
    for (const Range& r : pages_) {
      std::memcpy(host_, saved_.data() + at, r.bytes);
      const std::array one = {r};
      auto copied = slots().CopyState(src_, host_, one, false);
      ASSERT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
      at += r.bytes;
    }
    auto completed = slots().CompleteRestore(src_, kP);
    ASSERT_TRUE(completed) << llmp::test_support::Failed(completed).value_or("");
    EXPECT_EQ(slots().positions(src_), kP);
    ASSERT_TRUE(slots().CopyState(src_, host_, pages_, true));
    EXPECT_EQ(
        Differs(std::vector<std::uint8_t>(static_cast<const std::uint8_t*>(host_),
                                          static_cast<const std::uint8_t*>(host_) + saved_.size()),
                saved_),
        "")
        << "the checkpoint's pages";
    EXPECT_EQ(Differs(Read(1), fork_), "") << "the fork unchanged";
    EXPECT_EQ(Residency(), "");
  }
  void TearDown() override {
    if (node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
    ForkSlotTest::TearDown();
  }
};

// The self-fork refused once the first stage moved (a request open on the
// stream as the slot moves, which Adopt refuses): moved back, not a
// capacity refusal (the caller recomputes), its plans never rebound.
TEST_F(RestoreMoveTest, ASelfForkRefusedMovesTheSourceBack) {
  on_moving_ = [this](std::uint32_t) {
    if (!node_.InRequest(0)) {
      ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "the test's request"));
    }
  };
  auto prepared = Restore();
  on_moving_ = {};
  ASSERT_FALSE(prepared) << "the self-fork was refused";
  EXPECT_FALSE(slots().state_refused(0)) << "no capacity refusal";
  EXPECT_TRUE(moved_.empty()) << "its plans never left the old addresses";
  ExpectAsItWas();
}

// The second stage's move refused after the first moved: the first moved
// back.
TEST_F(RestoreMoveTest, ALaterStagesRefusedMoveMovesTheFirstBack) {
  refuse_moving_after_ = 1;
  auto prepared = Restore();
  refuse_moving_after_ = -1;
  ASSERT_FALSE(prepared) << "stage 1's move was refused";
  EXPECT_FALSE(slots().state_refused(0));
  EXPECT_TRUE(moved_.empty());
  ExpectAsItWas();
}

// A rewind whose self-fork is refused for room (its copies need extents
// the old state still holds): moved back with its state, a refusal to
// retry. Once room is made the retry moves for good and rewinds.
TEST_F(RestoreMoveTest, ARewindRefusedForRoomMovesBackAndRetries) {
  void* pad = Leave(0);
  auto prepared = Restore();
  if (pad != nullptr) ASSERT_TRUE(node_.FreePinned(pad));
  ASSERT_FALSE(prepared) << "no room for the self-fork's copies";
  EXPECT_TRUE(slots().state_refused(0)) << "a refusal to retry";
  EXPECT_TRUE(moved_.empty()) << "refused before its plans were rebound";
  ExpectAsItWas();
  prepared = Restore();
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  EXPECT_EQ(moved_, (std::vector<std::uint32_t>{0})) << "rebound once";
  EXPECT_NE(slots().live(0, 0).base(0), base_[0]) << "moved";
  EXPECT_EQ(slots().retired_regions(0), 1U) << "the old region keeps the fork's blocks";
  CompleteRewind();
}

// A rewind whose moves and self-forks succeed (its plans rebound to the
// new addresses), then whose growth is refused for room: its footprint
// names one drafter extent the old state never used, and the budget fills
// once the plans moved. The old region, protected while the move is
// pending, is no victim of the growth (no reclaimer set: the node picks
// its own). Moved back with its state, its plans rebound back to the old
// addresses, a refusal to retry; the retry then rewinds.
TEST_F(RestoreMoveTest, AGrowthRefusedAfterThePlansMovedRebindsThemBack) {
  auto footprint = footprint_;
  ASSERT_FALSE(footprint.empty());
  ASSERT_EQ(footprint.back().region, 1U);
  const std::uint64_t unused = footprint.back().offset + (2 * kExtent);
  const std::uint64_t drafter_bytes = slots().layout(1).bytes;
  ASSERT_LT(unused, drafter_bytes);
  for (const Range& r : Used(src_)) {
    ASSERT_FALSE(r.region == 1 && r.offset + r.bytes > unused) << "the old state never used it";
  }
  footprint.push_back(
      {.region = 1, .offset = unused, .bytes = std::min(kExtent, drafter_bytes - unused)});
  void* pad = nullptr;
  on_moved_ = [&](std::uint32_t) {
    if (pad == nullptr) pad = Leave(0);
  };
  auto prepared = slots().PrepareRestore(src_, kP, footprint, slots().kept_layout_id());
  on_moved_ = {};
  if (pad != nullptr) ASSERT_TRUE(node_.FreePinned(pad));
  ASSERT_FALSE(prepared) << "no room for the extent the old state never used";
  EXPECT_TRUE(slots().state_refused(src_)) << "a refusal to retry";
  EXPECT_EQ(moved_, (std::vector<std::uint32_t>{src_, src_})) << "rebound, then rebound back";
  ExpectAsItWas();
  moved_.clear();
  prepared = Restore();
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  EXPECT_EQ(moved_, (std::vector<std::uint32_t>{src_})) << "rebound once";
  EXPECT_NE(slots().live(src_, 0).base(0), base_[0]) << "moved";
  CompleteRewind();
}

// A whole restore (it keeps nothing of the old state, no self-fork) whose
// growth is refused for room only beside the old state: the move is made
// final (the old region's own remainder released) and the growth granted,
// as a restore that never kept the old state would be.
TEST_F(RestoreMoveTest, AWholeRestoreRefusedBesideItsOldStateMovesForGood) {
  const auto footprint = Used(0);
  std::size_t extents = 0;
  for (const Range& r : footprint) extents += (r.bytes + kExtent - 1) / kExtent;
  // Room for the footprint once the old region's own remainder is
  // released, not beside it.
  void* pad = Leave(extents - 2);
  const auto retries = slots().release_stats().committed_to_fit;
  auto prepared = Restore(/*whole=*/true);
  if (pad != nullptr) ASSERT_TRUE(node_.FreePinned(pad));
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  EXPECT_EQ(slots().release_stats().committed_to_fit, retries + 1)
      << "refused beside the old region (never its victim), then granted";
  EXPECT_FALSE(slots().state_refused(0));
  EXPECT_EQ(moved_, (std::vector<std::uint32_t>{0})) << "rebound once, never back";
  EXPECT_NE(slots().live(0, 0).base(0), base_[0]) << "moved";
  EXPECT_EQ(slots().retired_regions(0), 1U) << "the old region keeps the fork's blocks";
  std::vector<std::uint8_t> snapshot(source_.size());
  for (std::size_t i = 0; i < snapshot.size(); ++i) {
    snapshot[i] = static_cast<std::uint8_t>(0x30 + (i / kExtent));
  }
  std::size_t at = 0;
  for (const Range& r : footprint) {
    std::memcpy(host_, snapshot.data() + at, r.bytes);
    const std::array one = {r};
    auto copied = slots().CopyState(0, host_, one, false);
    ASSERT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
    at += r.bytes;
  }
  auto completed = slots().CompleteRestore(0, kN);
  ASSERT_TRUE(completed) << llmp::test_support::Failed(completed).value_or("");
  EXPECT_EQ(Differs(Read(0), snapshot), "");
  EXPECT_EQ(Differs(Read(1), fork_), "") << "the fork unchanged";
  EXPECT_EQ(Residency(), "");
}

// A whole restore refused for room even once its move is final: the state
// is lost (quarantined, its runner's derived state invalidated, never a
// refusal to retry: nothing of it is left to keep), and the old region
// keeps only the fork's blocks, released once the fork lets go.
TEST_F(RestoreMoveTest, AWholeRestoreRefusedForRoomEvenAfterItsMoveLosesTheState) {
  void* pad = Leave(0);
  const auto retries = slots().release_stats().committed_to_fit;
  auto prepared = Restore(/*whole=*/true);
  if (pad != nullptr) ASSERT_TRUE(node_.FreePinned(pad));
  ASSERT_FALSE(prepared);
  EXPECT_EQ(slots().release_stats().committed_to_fit, retries + 1) << "the move made final";
  EXPECT_FALSE(slots().usable(0)) << "lost";
  EXPECT_FALSE(slots().state_refused(0)) << "never one to retry";
  EXPECT_NE(std::ranges::find(invalidated_, "0"), invalidated_.end()) << "its runner forgets it";
  EXPECT_EQ(moved_, (std::vector<std::uint32_t>{0})) << "its plans stay rebound";
  EXPECT_NE(slots().live(0, 0).base(0), base_[0]);
  EXPECT_EQ(slots().retired_regions(0), 1U) << "the fork's blocks, kept for it";
  EXPECT_EQ(Differs(Read(1), fork_), "");
  EXPECT_EQ(Residency(), "");
  Hold();
  ASSERT_TRUE(slots().Clear(0));
  EXPECT_TRUE(slots().usable(0));
  ASSERT_TRUE(slots().Clear(1));
  EXPECT_EQ(slots().retired_regions(0), 0U);
  EXPECT_EQ(slots().retired_regions(1), 0U);
  EXPECT_TRUE(slots().detached_state().empty());
  EXPECT_EQ(Residency(), "");
}

// The source with named spill files (D-105: slot 2's).
class NamedRestoreMoveTest : public RestoreMoveTest {
 protected:
  NamedRestoreMoveTest() {
    src_ = 2;
    spill_first_ = true;
  }
  std::optional<std::uint64_t> NamedInode(std::size_t s) const {
    struct stat st{};
    if (::fstatat(kept_dir_, std::format("stage-{}", s).c_str(), &st, 0) != 0) return {};
    return static_cast<std::uint64_t>(st.st_ino);
  }
  bool Moving(std::size_t s) const {
    struct stat st{};
    return ::fstatat(kept_dir_, std::format("stage-{}.moving", s).c_str(), &st, 0) == 0;
  }
};

// A rewind refused for room once it moved keeps its files under their
// names (the new region's file had only a temporary name until then, now
// gone) and their standing (spilled and restored before the fork: still
// kept whole, nothing for a spill to write); the retry's committed move
// names the new files.
TEST_F(NamedRestoreMoveTest, ARefusedRewindKeepsItsNamedSpillFiles) {
  ASSERT_TRUE(kept_whole_) << "the fork leaves the source's files current";
  std::array<std::optional<llmp::platform::FileIdentity>, 2> before;
  for (std::size_t s = 0; s < 2; ++s) {
    before[s] = slots().live(2, s).spill_identity();
    ASSERT_TRUE(before[s].has_value()) << "stage " << s << " named";
  }
  void* pad = Leave(0);
  auto prepared = Restore();
  if (pad != nullptr) ASSERT_TRUE(node_.FreePinned(pad));
  ASSERT_FALSE(prepared) << "refused for room";
  EXPECT_TRUE(slots().state_refused(2));
  for (std::size_t s = 0; s < 2; ++s) {
    const auto now = slots().live(2, s).spill_identity();
    ASSERT_TRUE(now.has_value());
    EXPECT_EQ(*now, *before[s]) << "stage " << s << ": the slot keeps its file";
    EXPECT_EQ(NamedInode(s), before[s]->inode) << "stage " << s << ": the name's file as it was";
    EXPECT_FALSE(Moving(s)) << "stage " << s << ": no temporary name left";
  }
  ExpectAsItWas();
  // Room made: the retry moves for good, each new file under its name.
  prepared = Restore();
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  for (std::size_t s = 0; s < 2; ++s) {
    const auto now = slots().live(2, s).spill_identity();
    ASSERT_TRUE(now.has_value()) << "still named";
    EXPECT_NE(now->inode, before[s]->inode) << "a fresh file";
    EXPECT_EQ(NamedInode(s), now->inode) << "stage " << s << ": under the slot's name";
    EXPECT_FALSE(Moving(s));
  }
  CompleteRewind();
  ASSERT_TRUE(slots().Clear(1));
  ASSERT_TRUE(slots().Clear(2));
  EXPECT_EQ(Residency(), "");
}

// A named spill file's replacement that fails leaves the name's file as
// it was: still the source's, which spills to it and restores from it; the
// move refused, the fork copies the blocks instead, and no temporary file
// stays behind. It fails past the point where the name could have been
// unlinked: the replacement cannot be sized (RLIMIT_FSIZE, from the move's
// start until the fork's copy, whose backing the fake device sizes too),
// and the move reuses a free region, so no new region's file is sized.
TEST_F(ForkSlotTest, AFailedSpillReplacementKeepsTheNamedFile) {
  auto dir = llmp::platform::OpenPrivateDirectory(-1, kept_.c_str());
  ASSERT_TRUE(dir.has_value());
  kept_dir_ = *dir;
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  const auto source = [&](std::uint8_t value) {
    ASSERT_TRUE(slots().ReserveStateThrough(2, kN));
    ASSERT_TRUE(slots().SetPositions(2, kN));
    Fill(2, Used(2), value);
  };
  Select({2});
  ASSERT_TRUE(slots().Clear(2));
  source(0xA1);
  // A first move (slot 1 forked): its old region, once slot 1 lets go, is
  // the free region slot 2 moves to next (kept while slot 0 shares it).
  Select({1, 2});
  Hold();
  {
    auto forked = slots().Fork(1, 2, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
    auto cleared = slots().Clear(2);
    ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  }
  ASSERT_EQ(slots().release_stats().moved, 1U);
  source(0xB1);
  Drop();
  Select({0, 2});
  Hold();
  {
    auto forked = slots().Fork(0, 2, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  Select({1});
  Hold();
  ASSERT_TRUE(slots().Clear(1));
  Drop();
  ASSERT_EQ(slots().region_holders(0), 1U) << "one free region kept";
  ASSERT_EQ(slots().retired_regions(0), 0U);
  Select({0, 2});
  Hold();
  const auto fork = Read(0);
  const auto before = slots().live(2, 0).spill_identity();
  ASSERT_TRUE(before.has_value());
  const auto stats = slots().release_stats();
  moved_.clear();
  rlimit was{};
  ASSERT_EQ(::getrlimit(RLIMIT_FSIZE, &was), 0);
  rlimit small = was;
  small.rlim_cur = 4096;
  // NOLINTNEXTLINE(cert-err33-c): restored below
  const auto handler = std::signal(SIGXFSZ, SIG_IGN);
  on_moving_ = [&](std::uint32_t) { EXPECT_EQ(::setrlimit(RLIMIT_FSIZE, &small), 0); };
  on_unshare_ = [&](std::uint32_t) { EXPECT_EQ(::setrlimit(RLIMIT_FSIZE, &was), 0); };
  auto cleared = slots().Clear(2);
  on_moving_ = {};
  on_unshare_ = {};
  ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &was), 0);
  (void)std::signal(SIGXFSZ, handler);
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  EXPECT_EQ(slots().release_stats().moved, stats.moved) << "the move refused";
  EXPECT_EQ(slots().release_stats().copied, stats.copied + 1) << "the fork copied instead";
  EXPECT_TRUE(moved_.empty());
  EXPECT_EQ(slots().region_holders(0), 1U) << "the free region still free";
  const auto now = slots().live(2, 0).spill_identity();
  ASSERT_TRUE(now.has_value());
  EXPECT_EQ(*now, *before) << "the source keeps its file";
  struct stat st{};
  ASSERT_EQ(::fstatat(kept_dir_, "stage-0", &st, 0), 0);
  EXPECT_EQ(static_cast<std::uint64_t>(st.st_ino), before->inode) << "the name's file as it was";
  EXPECT_NE(::fstatat(kept_dir_, "stage-0.moving", &st, 0), 0) << "no temporary left";
  EXPECT_EQ(Differs(Read(0), fork), "");
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  EXPECT_EQ(Residency(), "");
  // Kept: the source spills its next conversation to that file, which
  // holds it, and restores from it.
  Select({2});
  source(0x5C);
  const auto bytes = Read(2);
  ASSERT_TRUE(slots().Spill(2));
  auto reopened = llmp::platform::OpenPrivateFile(kept_dir_, "stage-0", {});
  ASSERT_TRUE(reopened.has_value());
  EXPECT_EQ(reopened->identity, *before);
  std::uint8_t first = 0;
  EXPECT_EQ(::pread(reopened->fd, &first, 1, 0), 1);
  (void)::close(reopened->fd);
  EXPECT_EQ(first, 0x5C) << "written back to the named file";
  ASSERT_TRUE(slots().Restore(2));
  EXPECT_EQ(Differs(Read(2), bytes), "");
  EXPECT_EQ(Residency(), "");
}

// A replacement whose rename fails (the name now a directory, which no
// file renames over) leaves the name as it was and no temporary file: that
// stage stays, its sharer copies its blocks, while the stage whose rename
// succeeds moves, its plans rebound once for the slot, its new file under
// its name.
TEST_F(ForkSlotTest, ARefusedRenameMovesOnlyTheOtherStage) {
  auto dir = llmp::platform::OpenPrivateDirectory(-1, kept_.c_str());
  ASSERT_TRUE(dir.has_value());
  kept_dir_ = *dir;
  Select({2});
  ASSERT_TRUE(slots().Clear(2));
  ASSERT_TRUE(slots().ReserveStateThrough(2, kN));
  ASSERT_TRUE(slots().SetPositions(2, kN));
  Fill(2, Used(2), 0xA1);
  Select({0, 2});
  Hold();
  {
    const std::array<std::uint32_t, 2> settled = {kN, kN};
    auto forked = slots().Fork(0, 2, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  ASSERT_EQ(Mapped(0, 0), 2U);
  ASSERT_EQ(Mapped(0, 1), 2U);
  const auto fork = Read(0);
  const std::uint64_t base0 = slots().live(2, 0).base(0);
  const std::uint64_t base1 = slots().live(2, 1).base(0);
  ASSERT_EQ(::unlinkat(kept_dir_, "stage-0", 0), 0);
  ASSERT_EQ(::mkdirat(kept_dir_, "stage-0", 0700), 0);
  const auto stats = slots().release_stats();
  moved_.clear();
  auto cleared = slots().Clear(2);
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  EXPECT_EQ(slots().release_stats().copied, stats.copied + 1) << "stage 0's sharer copied";
  EXPECT_EQ(moved_, (std::vector<std::uint32_t>{2})) << "its plans rebound once";
  EXPECT_EQ(slots().live(2, 0).base(0), base0) << "stage 0 stayed";
  EXPECT_NE(slots().live(2, 1).base(0), base1) << "stage 1 moved";
  EXPECT_EQ(Mapped(0, 0), 0U) << "copied";
  EXPECT_EQ(Mapped(0, 1), 2U) << "still mapped where they were";
  struct stat st{};
  ASSERT_EQ(::fstatat(kept_dir_, "stage-0", &st, AT_SYMLINK_NOFOLLOW), 0);
  EXPECT_TRUE(S_ISDIR(st.st_mode)) << "the name as it was";
  EXPECT_NE(::fstatat(kept_dir_, "stage-0.moving", &st, AT_SYMLINK_NOFOLLOW), 0);
  EXPECT_NE(::fstatat(kept_dir_, "stage-1.moving", &st, AT_SYMLINK_NOFOLLOW), 0);
  const auto named = slots().live(2, 1).spill_identity();
  ASSERT_TRUE(named.has_value());
  ASSERT_EQ(::fstatat(kept_dir_, "stage-1", &st, AT_SYMLINK_NOFOLLOW), 0);
  EXPECT_EQ(static_cast<std::uint64_t>(st.st_ino), named->inode) << "the moved stage's own file";
  EXPECT_EQ(Differs(Read(0), fork), "");
  EXPECT_EQ(Residency(), "");
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  EXPECT_EQ(Residency(), "");
  ASSERT_EQ(::unlinkat(kept_dir_, "stage-0", AT_REMOVEDIR), 0);
}

// A new region that cannot get its spill file (its directory unwritable)
// is released at once, its reservation, catalog extents and host charge
// with it: clears whose moves are refused that way, again and again, fall
// back to copying and leave the books as they were.
TEST_F(ForkSlotTest, RefusedRegionsLeaveNoBooksBehind) {
  if (::geteuid() == 0) GTEST_SKIP() << "root writes into any directory";
  spill_override_ = kept_.parent_path() / std::format("slot-lifecycle-ro-{}", ::getpid());
  std::filesystem::create_directories(spill_override_);
  ASSERT_EQ(::chmod(spill_override_.c_str(), 0555), 0);
  const auto books = [this] {
    std::size_t extents = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          extents = node_.catalog().ExtentsOf(node_.domain()).size();
          return {};
        },
        "the test's books"));
    return std::pair{extents, node_.host_counted()};
  };
  Source();
  const auto expected = Read(0);
  std::optional<std::pair<std::size_t, std::uint64_t>> first;
  for (int round = 0; round < 3; ++round) {
    Select({0, 1});
    Hold();
    const std::array<std::uint32_t, 2> settled = {kN, kN};
    {
      auto forked = slots().Fork(1, 0, settled);
      ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
    }
    const auto before = slots().release_stats();
    {
      auto cleared = slots().Clear(0);
      ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
    }
    const auto& after = slots().release_stats();
    EXPECT_EQ(after.moved, before.moved) << "round " << round;
    EXPECT_EQ(after.copied, before.copied + 1) << "round " << round << ": the fallback";
    EXPECT_EQ(slots().region_holders(0), 0U) << "round " << round << ": nothing kept";
    EXPECT_EQ(Read(1), expected) << "round " << round;
    ASSERT_TRUE(slots().Clear(1));
    Drop();
    EXPECT_EQ(Residency(), "");
    const auto now = books();
    if (!first) {
      first = now;
    } else {
      EXPECT_EQ(now, *first) << "round " << round;
    }
    SourceAgain();
  }
  ASSERT_EQ(::chmod(spill_override_.c_str(), 0700), 0);
  std::filesystem::remove_all(spill_override_);
  spill_override_.clear();
}

TEST_F(ForkSlotTest, ARestoredSourceAndAnUnsharedSlotKeepTheirBytes) {
  Source();
  const auto expected = Read(0);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  ASSERT_TRUE(slots().Unshare(1));  // a swap's first step
  EXPECT_EQ(Mapped(1, 0), 0U);
  EXPECT_FALSE(slots().live(1, 1).aliased());
  EXPECT_EQ(Read(1), expected);
  // No holder keeps the source's blocks now: its marks clear, and its
  // steps skip the guard again.
  for (std::size_t s = 0; s < 2; ++s) {
    EXPECT_TRUE(slots().live(0, s).may_share());
    ASSERT_TRUE(slots().live(0, s).Unhint(node_, 0));
    EXPECT_FALSE(slots().live(0, s).may_share());
  }
  // The whole state writes back and comes back: nothing refuses eviction.
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Spill(1));
  ASSERT_TRUE(slots().Restore(0));
  ASSERT_TRUE(slots().Restore(1));
  EXPECT_EQ(Read(0), expected);
  EXPECT_EQ(Read(1), expected);
}

// M6 R5b2e (an R5b2a residual): a source spilled while a fork maps its
// blocks leaves them resident to the fork's places; the fork's own spill
// (their last holder) unmaps them, and they are written back to the
// source's file and released, never left resident with no holder. Both
// restore exactly.
TEST_F(ForkSlotTest, TheLastForksSpillReleasesTheSpilledSourcesBlocks) {
  Source();
  const auto expected = Read(0);
  const auto blocks_of = [&](std::uint32_t slot) {
    return (slots().live(slot, 0).extents().size() + slots().live(slot, 1).extents().size()) *
           kExtent;
  };
  const auto occupancy = [&]() {
    std::uint64_t total = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          total = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "the test's occupancy"));
    return total;
  };
  const std::uint64_t source_blocks = blocks_of(0);
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  const std::uint64_t mapped = (Mapped(1, 0) + Mapped(1, 1)) * kExtent;
  ASSERT_GT(mapped, 0U);
  const std::uint64_t before_source = occupancy();
  EXPECT_FALSE(slots().maps_spilled_home(1)) << "its source is resident";
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(before_source - occupancy(), source_blocks - mapped) << "the fork's places keep them";
  // R5b2f: so it is not moved onto the entry store (a drop would leave
  // them resident with no holder); its file spill below releases them.
  EXPECT_TRUE(slots().maps_spilled_home(1));
  EXPECT_FALSE(slots().maps_spilled_home(0));
  const std::uint64_t fork_blocks = blocks_of(1);
  // Sized so (the residual's other half): the source's blocks it alone
  // keeps are credited to it, no longer to no one.
  auto sized = slots().SizeSpill(1, {});
  ASSERT_TRUE(sized) << llmp::test_support::Failed(sized).value_or("");
  EXPECT_EQ(sized->frees, fork_blocks) << "its own copies and the source's blocks it alone keeps";
  // Their release writes them back to the source's file (its spill left
  // them unsaved), so the write budget is charged for them too (D-055:
  // every spill write on the budget).
  EXPECT_EQ(sized->writes, fork_blocks + mapped)
      << "its own blocks, and the source's blocks its spill writes back";
  // The fork's own entry claiming a source block it maps (serving's
  // published entry): its claim drops before the spill (SourceChanged), so
  // the block is still the fork's to free and write, as it is sized.
  const std::array first = {Range{.region = 0, .offset = 0, .bytes = kExtent}};
  auto claim = slots().live(1, 0).Publish(node_, first);
  ASSERT_TRUE(claim) << claim.error();
  const std::array own = {*claim};
  auto with_own = slots().SizeSpill(1, own);
  ASSERT_TRUE(with_own) << llmp::test_support::Failed(with_own).value_or("");
  EXPECT_EQ(with_own->frees, sized->frees) << "its own entry's claim keeps nothing";
  EXPECT_EQ(with_own->writes, sized->writes);
  auto with_other = slots().SizeSpill(1, {});
  ASSERT_TRUE(with_other) << llmp::test_support::Failed(with_other).value_or("");
  EXPECT_EQ(with_other->frees, sized->frees - kExtent) << "another's claim keeps it";
  EXPECT_EQ(with_other->writes, sized->writes - kExtent);
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().DropClaim(*claim)) return std::unexpected("test drop");
        return {};
      },
      "the fork's entry ends before its spill"));
  const std::uint64_t before_fork = occupancy();
  const auto stats_before = node_.Stats();
  ASSERT_TRUE(stats_before) << stats_before.error();
  ASSERT_TRUE(slots().Spill(1));
  const auto stats_after = node_.Stats();
  ASSERT_TRUE(stats_after) << stats_after.error();
  EXPECT_EQ(before_fork - occupancy(), fork_blocks)
      << "its own blocks, and the source's it unmapped, all released";
  EXPECT_EQ(stats_after->writeback_bytes - stats_before->writeback_bytes, sized->writes)
      << "written as sized";
  EXPECT_FALSE(slots().maps_spilled_home(1)) << "spilled: it maps nothing";
  ASSERT_TRUE(slots().Restore(0));
  ASSERT_TRUE(slots().Restore(1));
  EXPECT_EQ(Read(0), expected) << "the source's blocks came back from its file";
  EXPECT_EQ(Read(1), expected);
}

// M6 R5b2e (D-055: never write a block twice): a source spilled and
// restored unchanged, then forked and spilled again, leaves the blocks its
// file already holds to the fork's places; the fork's spill releases them
// unchanged, neither writing them nor charging them.
TEST_F(ForkSlotTest, TheLastForksSpillReleasesTheSourcesSavedBlocksUnwritten) {
  Source();
  const auto expected = Read(0);
  const auto blocks_of = [&](std::uint32_t slot) {
    return (slots().live(slot, 0).extents().size() + slots().live(slot, 1).extents().size()) *
           kExtent;
  };
  const auto occupancy = [&]() {
    std::uint64_t total = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          total = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "the test's occupancy"));
    return total;
  };
  const auto written = [&]() {
    const auto stats = node_.Stats();
    EXPECT_TRUE(stats) << stats.error();
    return stats ? stats->writeback_bytes : 0;
  };
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  ASSERT_EQ(slots().spill_write_bytes(0), 0U) << "its file holds all of it";
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  const std::uint64_t mapped = (Mapped(1, 0) + Mapped(1, 1)) * kExtent;
  ASSERT_GT(mapped, 0U);
  std::uint64_t mark = written();
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(written() - mark, 0U) << "the unchanged source writes nothing";
  const std::uint64_t fork_blocks = blocks_of(1);
  auto sized = slots().SizeSpill(1, {});
  ASSERT_TRUE(sized) << llmp::test_support::Failed(sized).value_or("");
  EXPECT_EQ(sized->frees, fork_blocks) << "its own copies and the source's blocks it alone keeps";
  EXPECT_EQ(sized->writes, fork_blocks) << "its own blocks alone: the source's file holds the rest";
  const std::uint64_t before_fork = occupancy();
  mark = written();
  ASSERT_TRUE(slots().Spill(1));
  const std::uint64_t wrote = written() - mark;
  EXPECT_EQ(wrote, fork_blocks) << "its own blocks, the source's not again";
  EXPECT_EQ(wrote, sized->writes) << "written as sized";
  EXPECT_EQ(before_fork - occupancy(), fork_blocks) << "all released";
  ASSERT_TRUE(slots().Restore(0));
  ASSERT_TRUE(slots().Restore(1));
  EXPECT_EQ(Read(0), expected) << "the source's blocks came back from its file";
  EXPECT_EQ(Read(1), expected);
}

// M6 F79: dropping a fork after its source spilled leaves no holder on the
// source's blocks it alone mapped. A non-last drop keeps them resident for
// the remaining holder; the last drop writes back unsaved blocks to the
// source's file and releases them, never leaving them resident holderless.
TEST_F(ForkSlotTest, DroppingTheLastForkReleasesTheSpilledSourcesBlocks) {
  Source();
  const auto expected = Read(0);
  const auto blocks_of = [&](std::uint32_t slot) {
    return (slots().live(slot, 0).extents().size() + slots().live(slot, 1).extents().size()) *
           kExtent;
  };
  const auto occupancy = [&]() {
    std::uint64_t total = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          total = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "the test's occupancy"));
    return total;
  };
  const auto written = [&]() {
    const auto stats = node_.Stats();
    EXPECT_TRUE(stats) << stats.error();
    return stats ? stats->writeback_bytes : 0;
  };
  const std::uint64_t source_blocks = blocks_of(0);
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  Select({0, 1, 2});
  Hold();
  {
    auto forked1 = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked1) << llmp::test_support::Failed(forked1).value_or("");
    auto forked2 = slots().Fork(2, 0, settled);
    ASSERT_TRUE(forked2) << llmp::test_support::Failed(forked2).value_or("");
  }
  Drop();
  const std::uint64_t mapped = (Mapped(1, 0) + Mapped(1, 1)) * kExtent;
  ASSERT_GT(mapped, 0U);
  ASSERT_EQ((Mapped(2, 0) + Mapped(2, 1)) * kExtent, mapped);
  const std::uint64_t before_source = occupancy();
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(before_source - occupancy(), source_blocks - mapped) << "the forks' places keep them";
  ASSERT_TRUE(slots().maps_spilled_home(1));
  ASSERT_TRUE(slots().maps_spilled_home(2));

  // Dropping the first fork releases only its own blocks; the second fork
  // still holds the spilled source's mapped blocks.
  const std::uint64_t fork1_own = blocks_of(1) - mapped;
  std::uint64_t before_drop = occupancy();
  std::uint64_t mark = written();
  auto dropped1 = slots().ClearIdle(1, /*may_write=*/true);
  ASSERT_TRUE(dropped1) << llmp::test_support::Failed(dropped1).value_or("");
  EXPECT_EQ(before_drop - occupancy(), fork1_own) << "the second fork still holds the source's";
  EXPECT_EQ(written() - mark, 0U);
  EXPECT_FALSE(slots().maps_spilled_home(1));
  EXPECT_TRUE(slots().maps_spilled_home(2));

  // Dropping the last fork writes back the source's unsaved blocks to the
  // source's file and releases both its own and the source's blocks.
  const std::uint64_t fork2_blocks = blocks_of(2);
  before_drop = occupancy();
  mark = written();
  auto dropped2 = slots().ClearIdle(2, /*may_write=*/true);
  ASSERT_TRUE(dropped2) << llmp::test_support::Failed(dropped2).value_or("");
  EXPECT_EQ(before_drop - occupancy(), fork2_blocks)
      << "its own blocks, and the source's it unmapped, all released";
  EXPECT_EQ(written() - mark, mapped)
      << "only the source's unsaved blocks written back; the dropped fork's own are discarded";
  EXPECT_FALSE(slots().maps_spilled_home(2));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_EQ(Read(0), expected) << "the source's blocks came back intact from its file";
  // The source's SpillTrack cleared the ranges ReleaseOrphanedHomes wrote,
  // so re-spilling it unchanged writes nothing (D-055).
  mark = written();
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(written() - mark, 0U);
  EXPECT_EQ(slots().spill_write_bytes(0), 0U);
}

// M6 F79 (D-055: never write a block twice): dropping the last fork of a
// spilled source whose file already holds those blocks releases them
// unchanged, neither writing nor charging them, even with may_write false.
TEST_F(ForkSlotTest, DroppingTheLastForkReleasesTheSourcesSavedBlocksUnwritten) {
  Source();
  const auto expected = Read(0);
  const auto blocks_of = [&](std::uint32_t slot) {
    return (slots().live(slot, 0).extents().size() + slots().live(slot, 1).extents().size()) *
           kExtent;
  };
  const auto occupancy = [&]() {
    std::uint64_t total = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          total = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "the test's occupancy"));
    return total;
  };
  const auto written = [&]() {
    const auto stats = node_.Stats();
    EXPECT_TRUE(stats) << stats.error();
    return stats ? stats->writeback_bytes : 0;
  };
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  ASSERT_EQ(slots().spill_write_bytes(0), 0U) << "its file holds all of it";
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  const std::uint64_t mapped = (Mapped(1, 0) + Mapped(1, 1)) * kExtent;
  ASSERT_GT(mapped, 0U);
  std::uint64_t mark = written();
  ASSERT_TRUE(slots().Spill(0));
  EXPECT_EQ(written() - mark, 0U) << "the unchanged source writes nothing";
  const std::uint64_t fork_blocks = blocks_of(1);
  const std::uint64_t before_drop = occupancy();
  mark = written();
  auto dropped = slots().ClearIdle(1);
  ASSERT_TRUE(dropped) << llmp::test_support::Failed(dropped).value_or("");
  EXPECT_EQ(before_drop - occupancy(), fork_blocks)
      << "its own blocks, and the source's saved blocks, all released";
  EXPECT_EQ(written() - mark, 0U) << "the source's file already holds them";
  EXPECT_FALSE(slots().maps_spilled_home(1));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_EQ(Read(0), expected) << "the source's blocks came back from its file";
}

// M6 F79 (D-055 write budget): a default (may_write = false) ClearIdle does
// not write unsaved spilled-source blocks off-budget; only the fork's own
// blocks are released and the source restores intact.
TEST_F(ForkSlotTest, DropWithoutWritePermissionLeavesDirtyOrphanedBlocksUnwritten) {
  Source();
  const auto expected = Read(0);
  const auto blocks_of = [&](std::uint32_t slot) {
    return (slots().live(slot, 0).extents().size() + slots().live(slot, 1).extents().size()) *
           kExtent;
  };
  const auto occupancy = [&]() {
    std::uint64_t total = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          total = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "the test's occupancy"));
    return total;
  };
  const auto written = [&]() {
    const auto stats = node_.Stats();
    EXPECT_TRUE(stats) << stats.error();
    return stats ? stats->writeback_bytes : 0;
  };
  Select({0, 1});
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  const std::uint64_t mapped = (Mapped(1, 0) + Mapped(1, 1)) * kExtent;
  ASSERT_GT(mapped, 0U);
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().maps_spilled_home(1));
  const std::uint64_t fork_own = blocks_of(1) - mapped;
  const std::uint64_t before_drop = occupancy();
  const std::uint64_t mark = written();
  auto dropped = slots().ClearIdle(1);
  ASSERT_TRUE(dropped) << llmp::test_support::Failed(dropped).value_or("");
  EXPECT_EQ(before_drop - occupancy(), fork_own)
      << "only the fork's own blocks released; unsaved source blocks stay resident";
  EXPECT_EQ(written() - mark, 0U) << "no off-budget write-back";
  EXPECT_FALSE(slots().maps_spilled_home(1));
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_EQ(Read(0), expected) << "the source remains intact";
}

// M6 F79: active-slot Clear also releases clean orphaned blocks mapped from
// a spilled source with zero writes, and leaves dirty ones unwritten.
TEST_F(ForkSlotTest, ClearingAnActiveForkReleasesOnlyCleanOrphanedBlocks) {
  Source();
  const auto expected = Read(0);
  const auto blocks_of = [&](std::uint32_t slot) {
    return (slots().live(slot, 0).extents().size() + slots().live(slot, 1).extents().size()) *
           kExtent;
  };
  const auto occupancy = [&]() {
    std::uint64_t total = 0;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          total = node_.catalog().OccupancyOf(node_.domain()).Total().value();
          return {};
        },
        "the test's occupancy"));
    return total;
  };
  const auto written = [&]() {
    const auto stats = node_.Stats();
    EXPECT_TRUE(stats) << stats.error();
    return stats ? stats->writeback_bytes : 0;
  };
  const std::array<std::uint32_t, 2> settled = {kN, kN};

  // Dirty (unsaved) source blocks: Clear releases only the fork's own.
  Select({0, 1});
  Hold();
  {
    auto forked = slots().Fork(1, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  const std::uint64_t mapped = (Mapped(1, 0) + Mapped(1, 1)) * kExtent;
  ASSERT_GT(mapped, 0U);
  ASSERT_TRUE(slots().Spill(0));
  const std::uint64_t fork1_own = blocks_of(1) - mapped;
  Select({1});
  Hold();
  std::uint64_t before_clear = occupancy();
  std::uint64_t mark = written();
  auto cleared1 = slots().Clear(1);
  ASSERT_TRUE(cleared1) << llmp::test_support::Failed(cleared1).value_or("");
  EXPECT_EQ(before_clear - occupancy(), fork1_own) << "unsaved source blocks stay resident";
  EXPECT_EQ(written() - mark, 0U) << "no off-budget write-back on Clear";
  Drop();
  Select({0});
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_EQ(Read(0), expected);

  // Clean (saved) source blocks: Clear releases both own and saved source blocks.
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_TRUE(slots().Restore(0));
  Select({0, 2});
  Hold();
  {
    auto forked = slots().Fork(2, 0, settled);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  }
  Drop();
  mark = written();
  ASSERT_TRUE(slots().Spill(0));
  ASSERT_EQ(written() - mark, 0U);
  const std::uint64_t fork2_blocks = blocks_of(2);
  Select({2});
  Hold();
  before_clear = occupancy();
  mark = written();
  auto cleared2 = slots().Clear(2);
  ASSERT_TRUE(cleared2) << llmp::test_support::Failed(cleared2).value_or("");
  EXPECT_EQ(before_clear - occupancy(), fork2_blocks)
      << "its own blocks and the source's saved blocks released";
  EXPECT_EQ(written() - mark, 0U);
  Drop();
  Select({0});
  ASSERT_TRUE(slots().Restore(0));
  EXPECT_EQ(Read(0), expected);
}

TEST_F(ForkSlotTest, ARefusedForkLeavesTheDestinationEmpty) {
  Source();
  Select({0, 1});
  Hold();
  ASSERT_TRUE(slots().ReserveStateThrough(1, 300));
  ASSERT_TRUE(slots().SetPositions(1, 300));
  ASSERT_TRUE(slots().Spill(0));
  Hold();
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  auto spilled = slots().Fork(1, 0, settled);
  EXPECT_FALSE(spilled) << "a spilled source";
  EXPECT_NE(llmp::test_support::Failed(spilled).value_or("").find("source"), std::string::npos);
  auto restored = slots().Restore(0);
  ASSERT_TRUE(restored) << llmp::test_support::Failed(restored).value_or("");
  // Too little room for the private extents (the target's partial KV
  // extent and recurrent state, and the drafter's three KV extents, none
  // whole below its cursor, against one free and the three the
  // destination's own state gives back): a clean capacity refusal.
  ASSERT_NE(Leave(1), nullptr);
  Hold();
  const std::array<std::uint32_t, 2> behind = {kN, 4000};
  auto refused = slots().Fork(1, 0, behind);
  EXPECT_FALSE(refused);
  EXPECT_TRUE(slots().state_refused(1));
  EXPECT_TRUE(slots().usable(1));
  EXPECT_EQ(slots().positions(1), 0U);
  EXPECT_TRUE(slots().live(1, 0).extents().empty());
  EXPECT_TRUE(slots().live(1, 1).extents().empty());
}

// R5b2b: a retained entry whose claim holds its whole per-position state
// (its whole blocks and its private part, in place) outlives its source
// and is forked from wherever it lives.
class EntryForkTest : public ForkSlotTest {
 protected:
  // One stage of KV alone (512-byte cells: 4,096 positions an extent), so
  // any prefix of an entry is exact.
  std::vector<en::StageState> MakeStages() const override {
    using C = md::StateTensorContract;
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0, {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 512}}}}};
    return {{.name = "target", .layout = md::ExtentLayout(layers, 16384, 64, kExtent).value()}};
  }
  static Range Rows(std::uint32_t from, std::uint32_t to) {
    return {
        .region = 0, .offset = std::uint64_t{from} * 512, .bytes = std::uint64_t{to - from} * 512};
  }
  // Slot 0 holds kN positions (0xA1), its continuation entry published as
  // Llm::PublishBlocks publishes it: every used extent claimed in place
  // (extents 0 and 1 whole below kN, extent 2 its private part).
  llmp::catalog::ClaimId Entry() {
    Select({0});
    EXPECT_TRUE(slots().ReserveStateThrough(0, kN));
    EXPECT_TRUE(slots().SetPositions(0, kN));
    const std::array rows = {Rows(0, kN)};
    Fill(0, rows, 0xA1);
    EXPECT_TRUE(md::ShareableExtents(slots().layout(0), kN).value().size() == 2);
    const std::array blocks = {Range{.region = 0, .offset = 0, .bytes = 3 * kExtent}};
    auto claim = slots().live(0, 0).Publish(node_, blocks, kN);
    EXPECT_TRUE(claim) << claim.error();
    return claim.value_or(llmp::catalog::ClaimId{});
  }
  // The source's next turn appends 500 rows past the entry (0xB2): in
  // place in the entry's private extent, above its count.
  void Append() {
    Select({0});
    Hold();
    ASSERT_TRUE(slots().ReserveStateThrough(0, kN + 500));
    ASSERT_TRUE(slots().SetPositions(0, kN + 500));
    const std::array rows = {Rows(kN, kN + 500)};
    Fill(0, rows, 0xB2);
    Drop();
  }
  // What a fork at `m` holds: the entry's rows below m, zeros through the
  // extent's end.
  static std::vector<std::uint8_t> Expected(std::uint32_t m) {
    const std::uint64_t bytes = (std::uint64_t{m} * 512 + kExtent - 1) / kExtent * kExtent;
    std::vector<std::uint8_t> out(bytes, 0);
    std::fill_n(out.begin(), std::uint64_t{m} * 512, std::uint8_t{0xA1});
    return out;
  }
  bool Live(llmp::catalog::ClaimId claim) {
    bool live = false;
    EXPECT_TRUE(node_.Call(
        [&]() -> en::Status {
          live = node_.catalog().ClaimClosure(claim).has_value();
          return {};
        },
        "the entry's claim"));
    return live;
  }
  void End(llmp::catalog::ClaimId claim) {
    ASSERT_TRUE(node_.Call(
        [&]() -> en::Status {
          if (!node_.catalog().DropClaim(claim)) return std::unexpected("test drop");
          return {};
        },
        "the entry ended"));
  }
};

TEST_F(EntryForkTest, AnEntryOutlivesItsClearedSourceAndForksExactlyAtAnyPrefix) {
  const auto claim = Entry();
  Append();
  Select({0});
  Hold();
  auto cleared = slots().Clear(0);
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  Drop();
  EXPECT_TRUE(Live(claim)) << "the entry outlives its source's state";
  EXPECT_TRUE(slots().live(0, 0).detached_extents().empty()) << "the source moved off";
  EXPECT_EQ(slots().retired_extents().size(), 3U) << "the entry's three extents, retired";
  // The source grows again at once (its new region).
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  // A fork at the entry's count maps its two whole blocks and copies its
  // private rows (never the source's rows past them).
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, claim, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(1), kN);
  EXPECT_EQ(Mapped(1, 0), 2U);
  EXPECT_EQ(Differs(Read(1), Expected(kN)), "");
  EXPECT_EQ(Residency(), "");
  // A shorter prefix: one block mapped, the rest of the footprint copied
  // from the entry's second block (held by the retired region alone).
  Select({1, 2});
  Hold();
  forked = slots().ForkEntry(2, claim, 5000, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(2), 5000U);
  EXPECT_EQ(Mapped(2, 0), 1U);
  EXPECT_EQ(Differs(Read(2), Expected(5000)), "");
  EXPECT_EQ(Residency(), "");
  // The entry ends; the forks let go; the retired region frees.
  End(claim);
  Select({1, 2});
  Hold();
  ASSERT_TRUE(slots().Clear(1));
  ASSERT_TRUE(slots().Clear(2));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Residency(), "");
}

TEST_F(EntryForkTest, AForkFromALiveSourcesEntryCopiesOnlyTheEntrysRows) {
  const auto claim = Entry();
  Append();
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, claim, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(Mapped(1, 0), 2U);
  EXPECT_EQ(Differs(Read(1), Expected(kN)), "") << "no row of the source's next turn";
  std::vector<std::uint8_t> source = Expected(kN + 500);
  std::fill_n(source.begin() + std::uint64_t{kN} * 512, 500 * 512, std::uint8_t{0xB2});
  EXPECT_EQ(Differs(Read(0), source), "") << "the source unchanged";
  EXPECT_EQ(Residency(), "");
  End(claim);
}

TEST_F(EntryForkTest, AGoneEntryIsAMissAndALongerForkIsRefused) {
  const auto claim = Entry();
  // The source's next turn writes rows past the entry's count in the same
  // private extent: a fork one row past the sealed count would read one.
  Append();
  Select({0, 1});
  Hold();
  auto overrun = slots().ForkEntry(1, claim, kN + 1, kN);
  EXPECT_FALSE(overrun) << "a row past the sealed count is a later turn's";
  EXPECT_NE(llmp::test_support::Failed(overrun).value_or("").find("sealed"), std::string::npos);
  Drop();
  EXPECT_EQ(slots().positions(1), 0U);
  Hold();
  auto longer = slots().ForkEntry(1, claim, 13000, 13000);
  EXPECT_FALSE(longer) << "the entry holds no block past its count";
  Drop();
  EXPECT_EQ(slots().positions(1), 0U);
  EXPECT_TRUE(slots().usable(1));
  End(claim);
  Hold();
  auto gone = slots().ForkEntry(1, claim, kN, kN);
  EXPECT_FALSE(gone);
  EXPECT_NE(llmp::test_support::Failed(gone).value_or("").find("gone"), std::string::npos);
  Drop();
  EXPECT_EQ(slots().positions(1), 0U);
  EXPECT_TRUE(slots().usable(1));
  EXPECT_FALSE(slots().state_refused(1));
  EXPECT_TRUE(slots().live(1, 0).extents().empty());
}

// A clear whose move off the entry's blocks is refused: the runtime ends
// the entries claiming them (release_claims), so the source grows again.
TEST_F(EntryForkTest, ARefusedMoveEndsTheClaimsSoTheSourceGrows) {
  const auto claim = Entry();
  std::vector<llmp::catalog::ExtentId> released;
  on_release_claims_ = [&](std::span<const llmp::catalog::ExtentId> blocks) {
    released.assign(blocks.begin(), blocks.end());
    End(claim);
  };
  refuse_move_ = true;
  Select({0});
  Hold();
  auto cleared = slots().Clear(0);
  ASSERT_TRUE(cleared) << llmp::test_support::Failed(cleared).value_or("");
  Drop();
  EXPECT_EQ(released.size(), 3U);
  EXPECT_FALSE(Live(claim));
  EXPECT_FALSE(slots().live(0, 0).has_detached()) << "taken back";
  Select({0});
  auto grown = slots().ReserveStateThrough(0, kN);
  EXPECT_TRUE(grown) << llmp::test_support::Failed(grown).value_or("");
  EXPECT_EQ(Residency(), "");
}

// A rewind of the source below its entry's count (a restore) moves it off
// the entry's state, which a fork still finds whole.
TEST_F(EntryForkTest, ARewoundSourceLeavesItsEntryWhole) {
  const auto claim = Entry();
  Append();
  EXPECT_EQ(slots().live(0, 0).share_bound(), kN);
  Select({0, 1});
  Hold();
  // The source's own restore at 3,000 positions (a checkpoint of 0xC3),
  // below the entry's count.
  // Its footprint at 3,000 positions: KV extent 0, whole.
  const std::array footprint = {Range{.region = 0, .offset = 0, .bytes = kExtent}};
  auto prepared = slots().PrepareRestore(0, 3000, footprint, slots().kept_layout_id());
  ASSERT_TRUE(prepared) << llmp::test_support::Failed(prepared).value_or("");
  // The checkpoint's one page: its footprint's extent, rows below 3,000
  // its own (0xC3), the rest zero.
  const std::array pages = {Range{.region = 0, .offset = 0, .bytes = kExtent}};
  for (const Range& r : pages) {
    std::memset(host_, 0, r.bytes);
    std::memset(host_, 0xC3, 3000 * 512);
    const std::array one = {r};
    auto copied = slots().CopyState(0, host_, one, false);
    ASSERT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
  }
  auto completed = slots().CompleteRestore(0, 3000);
  ASSERT_TRUE(completed) << llmp::test_support::Failed(completed).value_or("");
  auto forked = slots().ForkEntry(1, claim, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(Differs(Read(1), Expected(kN)), "") << "the entry's rows, not the restore's";
  std::vector<std::uint8_t> restored(kExtent, 0);
  std::fill_n(restored.begin(), 3000 * 512, std::uint8_t{0xC3});
  EXPECT_EQ(Differs(Read(0), restored), "") << "the source's restored state";
  EXPECT_EQ(Residency(), "");
  End(claim);  // as the runtime's teardown drops every claim first
}

// M6 R5b3: a snapshot contract (KV beside a recurrent state) publishes
// its entry at an input's end (SlotLifecycle::SnapshotEntry): the whole
// blocks there claimed in place, the rest (the KV tail and the recurrent
// state) copied into a region of its own; a fork at exactly its count
// restores that state whatever its source did next, a shorter one is
// refused.
class SnapshotEntryTest : public EntryForkTest {
 protected:
  std::vector<en::StageState> MakeStages() const override { return {ExtentStages().front()}; }
  Range State() { return Item(1, 0, 1); }
  Range Item(std::size_t item, std::uint64_t from, std::uint64_t to) {
    const auto& it = slots().layout(0).items[item];
    const std::uint64_t cell = it.bytes / it.cells;
    return {.region = 0, .offset = it.offset + (from * cell), .bytes = (to - from) * cell};
  }
};

TEST_F(SnapshotEntryTest, AnEntrySnapshotForksExactlyAtItsCountWhateverItsSourceDidNext) {
  EXPECT_FALSE(en::SlotLifecycle::PerPositionOnly(slots().layout(0)));
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  const std::array kv = {Rows(0, kN)};
  const std::array fixed = {State()};
  Fill(0, kv, 0xA1);
  Fill(0, fixed, 0xA2);
  const auto expected = Read(0);
  Select({0});
  Hold();
  auto claim = slots().SnapshotEntry(0);
  ASSERT_TRUE(claim) << claim.error();
  Drop();
  EXPECT_EQ(Differs(Read(0), expected), "") << "the source unchanged";
  EXPECT_EQ(slots().live(0, 0).share_bound(), kN) << "its sealed blocks guarded";
  EXPECT_EQ(slots().retired_extents().size(), 1U)
      << "the KV tail's cells and the recurrent state, packed into one extent (R5b4)";
  EXPECT_EQ(Residency(), "");
  // The source's next step: rows past the count, its recurrent state
  // rewritten in place.
  Select({0});
  Hold();
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN + 500));
  ASSERT_TRUE(slots().SetPositions(0, kN + 500));
  const std::array next = {Rows(kN, kN + 500)};
  Fill(0, next, 0xB2);
  Fill(0, fixed, 0xB3);
  Drop();
  // A fork at the entry's count: its two whole blocks mapped, the rest the
  // snapshot's (never the source's next step).
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, *claim, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(1), kN);
  EXPECT_EQ(Mapped(1, 0), 2U);
  EXPECT_EQ(Differs(Read(1), expected), "");
  // A shorter prefix is no state of a snapshot contract.
  Select({1, 2});
  Hold();
  auto shorter = slots().ForkEntry(2, *claim, 5000, kN);
  EXPECT_FALSE(shorter);
  EXPECT_NE(llmp::test_support::Failed(shorter).value_or("").find("own count"), std::string::npos);
  Drop();
  EXPECT_EQ(slots().positions(2), 0U);
  EXPECT_TRUE(slots().usable(2));
  EXPECT_EQ(Residency(), "");
  // The source clears (moving off the sealed blocks): the entry still
  // forks whole.
  Select({0});
  Hold();
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  Select({1, 2});
  Hold();
  forked = slots().ForkEntry(2, *claim, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(Differs(Read(2), expected), "");
  EXPECT_EQ(Residency(), "");
  End(*claim);
  Select({1, 2});
  Hold();
  ASSERT_TRUE(slots().Clear(1));
  ASSERT_TRUE(slots().Clear(2));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty()) << "the entry's region collected once it ended";
  EXPECT_EQ(Residency(), "");
}

// M6 R5b4: a snapshot's private part is its used cells, packed (the KV
// tail's 808 rows and the recurrent state in one extent, where whole
// extents took two), into one pack region that several entries share:
// each forks back exactly, and an ended entry's pack extent takes the
// next snapshot's, the region never grown.
TEST_F(SnapshotEntryTest, SnapshotsPackTheirUsedCellsIntoOneSharedRegion) {
  const auto packed = en::SlotLifecycle::PackSnapshot(
      std::array{Range{.region = 0, .offset = 2 * kExtent, .bytes = 808 * 512}, State()});
  ASSERT_EQ(packed.size(), 2U);
  EXPECT_EQ(packed[1].pack, 808U * 512U) << "laid end to end";
  EXPECT_EQ(en::SlotLifecycle::PackedExtents(packed), 1U);
  // Across an extent's end: split there.
  const auto split = en::SlotLifecycle::PackSnapshot(
      std::array{Range{.region = 0, .offset = 100, .bytes = kExtent - 1000},
                 Range{.region = 0, .offset = 3 * kExtent, .bytes = 5000}});
  ASSERT_EQ(split.size(), 3U);
  EXPECT_EQ(split[1].pack, (kExtent - 1000 + 255) / 256 * 256);
  EXPECT_EQ(split[1].pack + split[1].bytes, kExtent);
  EXPECT_EQ(split[2].offset, split[1].offset + split[1].bytes);
  EXPECT_EQ(en::SlotLifecycle::PackedExtents(split), 2U);

  // Two sources, two snapshots.
  const std::array fixed = {State()};
  std::array<std::vector<std::uint8_t>, 2> expected;
  std::array<llmp::catalog::ClaimId, 2> claims;
  for (const std::uint32_t s : {0U, 1U}) {
    const std::uint32_t n = kN + (s * 100);
    Select({s});
    ASSERT_TRUE(slots().ReserveStateThrough(s, n));
    ASSERT_TRUE(slots().SetPositions(s, n));
    const std::array kv = {Rows(0, n)};
    Fill(s, kv, static_cast<std::uint8_t>(0xA1 + s));
    Fill(s, fixed, static_cast<std::uint8_t>(0xA5 + s));
    expected[s] = Read(s);
    Select({s});
    Hold();
    auto claim = slots().SnapshotEntry(s);
    ASSERT_TRUE(claim) << claim.error();
    claims[s] = *claim;
    Drop();
  }
  EXPECT_EQ(slots().retired_extents().size(), 2U) << "one pack extent each";
  EXPECT_EQ(slots().snapshot_pack_extents(), 2U);
  EXPECT_EQ(slots().snapshot_packs(), 1U) << "one pack region, shared";
  EXPECT_EQ(Residency(), "");
  // Both sources run on (their tails and recurrent state rewritten), then
  // clear: each entry forks back exactly.
  for (const std::uint32_t s : {0U, 1U}) {
    Select({s});
    Hold();
    const std::uint32_t at = slots().positions(s);
    ASSERT_TRUE(slots().ReserveStateThrough(s, at + 300));
    ASSERT_TRUE(slots().SetPositions(s, at + 300));
    const std::array next = {Rows(at, at + 300)};
    Fill(s, next, 0xD1);
    Fill(s, fixed, 0xD2);
    ASSERT_TRUE(slots().Clear(s));
    Drop();
  }
  for (const std::uint32_t s : {0U, 1U}) {
    const std::uint32_t n = kN + (s * 100);
    Select({2});
    Hold();
    auto forked = slots().ForkEntry(2, claims[s], n, n);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
    Drop();
    EXPECT_EQ(slots().positions(2), n);
    EXPECT_EQ(Differs(Read(2), expected[s]), "") << "entry " << s;
    EXPECT_EQ(Residency(), "");
  }
  // The first ends: its pack extent is the next snapshot's (slot 2, now
  // the second entry's state run on), in the same region.
  End(claims[0]);
  slots().CollectRetiredState();
  EXPECT_EQ(slots().snapshot_pack_extents(), 1U);
  Select({2});
  Hold();
  const std::uint32_t at = slots().positions(2);
  ASSERT_TRUE(slots().ReserveStateThrough(2, at + 40));
  ASSERT_TRUE(slots().SetPositions(2, at + 40));
  const std::array more = {Rows(at, at + 40)};
  Fill(2, more, 0xE1);
  Fill(2, fixed, 0xE2);
  Drop();
  auto third_expected = Read(2);
  Select({2});
  Hold();
  auto third = slots().SnapshotEntry(2);
  ASSERT_TRUE(third) << third.error();
  ASSERT_TRUE(slots().Clear(2));
  Drop();
  EXPECT_EQ(slots().snapshot_packs(), 1U) << "the freed pack extent reused";
  EXPECT_EQ(slots().snapshot_pack_extents(), 2U);
  // The second entry still forks exactly beside the third.
  for (const auto& [claim, n, want] : {std::tuple{claims[1], kN + 100, &expected[1]},
                                       std::tuple{*third, at + 40, &third_expected}}) {
    Select({0});
    Hold();
    auto forked = slots().ForkEntry(0, claim, n, n);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
    Drop();
    EXPECT_EQ(Differs(Read(0), *want), "");
  }
  End(claims[1]);
  End(*third);
  Select({0});
  Hold();
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty()) << "every entry's pack extent collected";
  EXPECT_EQ(Residency(), "");
}

// R5b4 review: an entry whose packed part spans pack extents (its KV tail
// 4,095 rows, 512 bytes short of an extent, and its recurrent state split
// across the pack extents' boundary), laid into pack extents that are not
// adjacent (an ended entry's hole and the next free one), forks back
// exactly: the layout derived from the count matches at both ends.
TEST_F(SnapshotEntryTest, APackedPartAcrossScatteredPackExtentsForksBackExactly) {
  constexpr std::uint32_t kLong = (3 * 4096) - 1;
  const auto packed = en::SlotLifecycle::PackSnapshot(std::array{Rows(2 * 4096, kLong), State()});
  ASSERT_EQ(packed.size(), 3U) << "the state split at the pack extent's end";
  ASSERT_EQ(en::SlotLifecycle::PackedExtents(packed), 2U);
  const std::array fixed = {State()};
  const auto snapshot = [&](std::uint32_t s, std::uint32_t n, std::uint8_t value) {
    Select({s});
    EXPECT_TRUE(slots().ReserveStateThrough(s, n));
    EXPECT_TRUE(slots().SetPositions(s, n));
    // Each extent's rows their own value: a piece read from the wrong
    // place shows.
    for (std::uint32_t from = 0; from < n; from += 4096) {
      const std::array kv = {Rows(from, std::min(n, from + 4096))};
      Fill(s, kv, static_cast<std::uint8_t>(value + (from / 4096)));
    }
    Fill(s, fixed, static_cast<std::uint8_t>(value + 8));
    auto expected = Read(s);
    Select({s});
    Hold();
    auto claim = slots().SnapshotEntry(s);
    EXPECT_TRUE(claim) << (claim ? "" : claim.error());
    Drop();
    return std::pair{claim.value_or(llmp::catalog::ClaimId{}), expected};
  };
  // A: one pack extent (index 0); B: two (1 and 2).
  const auto [a, a_state] = snapshot(0, kN, 0x10);
  const auto [b, b_state] = snapshot(1, kLong, 0x30);
  ASSERT_TRUE(a.valid() && b.valid());
  EXPECT_EQ(slots().snapshot_pack_extents(), 3U);
  // A ends: C's two pack extents are A's hole and the next free one.
  End(a);
  slots().CollectRetiredState();
  const auto [c, c_state] = snapshot(2, kLong, 0x50);
  ASSERT_TRUE(c.valid());
  EXPECT_EQ(slots().snapshot_packs(), 1U);
  EXPECT_EQ(slots().snapshot_pack_extents(), 4U);
  // The sources run on and clear: only the packs hold the private parts.
  for (const std::uint32_t s : {1U, 2U}) {
    Select({s});
    Hold();
    Fill(s, fixed, 0xEE);
    ASSERT_TRUE(slots().Clear(s));
    Drop();
  }
  Select({0});
  Hold();
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  for (const auto& [claim, want] : {std::pair{b, &b_state}, std::pair{c, &c_state}}) {
    Select({0});
    Hold();
    auto forked = slots().ForkEntry(0, claim, kLong, kLong);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
    Drop();
    EXPECT_EQ(Differs(Read(0), *want), "");
    EXPECT_EQ(Residency(), "");
  }
  End(b);
  End(c);
  Select({0});
  Hold();
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Residency(), "");
}

// R5b4 review: a full pack whose entry ended (its extent not yet
// collected) takes the next snapshot there, not in another region: the
// ended entry's extent is collected before a pack is made.
TEST_F(SnapshotEntryTest, AFullPackTakesAnEndedEntrysExtentBeforeAnotherRegion) {
  const std::size_t whole = slots().layout(0).bytes / kExtent;
  ASSERT_GE(whole, 2U);
  const std::array fixed = {State()};
  std::vector<llmp::catalog::ClaimId> claims;
  std::vector<std::vector<std::uint8_t>> expected;
  std::uint32_t n = 0;
  const auto snapshot = [&](std::uint32_t to, std::uint8_t value) {
    Select({0});
    ASSERT_TRUE(slots().ReserveStateThrough(0, to));
    ASSERT_TRUE(slots().SetPositions(0, to));
    const std::array kv = {Rows(n, to)};
    Fill(0, kv, value);
    Fill(0, fixed, static_cast<std::uint8_t>(value + 1));
    n = to;
    expected.push_back(Read(0));
    Select({0});
    Hold();
    auto claim = slots().SnapshotEntry(0);
    ASSERT_TRUE(claim) << claim.error();
    claims.push_back(*claim);
    Drop();
  };
  // One pack extent each (a tail under 4,096 rows and the state), until
  // the pack's whole extents are all taken.
  for (std::size_t k = 0; k < whole; ++k) {
    snapshot(kN + static_cast<std::uint32_t>(100 * k), static_cast<std::uint8_t>(0x10 + (2 * k)));
  }
  ASSERT_EQ(claims.size(), whole);
  ASSERT_EQ(slots().snapshot_packs(), 1U);
  ASSERT_EQ(slots().snapshot_pack_extents(), whole);
  // The second ends, nothing collects it; the next snapshot takes its
  // extent in the same pack.
  End(claims[1]);
  snapshot(n + 100, 0x70);
  ASSERT_EQ(claims.size(), whole + 1);
  EXPECT_EQ(slots().snapshot_packs(), 1U) << "no other region made while one held an ended entry";
  EXPECT_EQ(slots().snapshot_pack_extents(), whole);
  EXPECT_EQ(Residency(), "");
  // The first and the newest fork back exactly beside each other.
  for (const std::size_t k : {std::size_t{0}, whole}) {
    const std::uint32_t at = kN + static_cast<std::uint32_t>(100 * (k == 0 ? 0 : whole));
    Select({1});
    Hold();
    auto forked = slots().ForkEntry(1, claims[k], at, at);
    ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
    Drop();
    EXPECT_EQ(Differs(Read(1), expected[k]), "") << "entry " << k;
  }
  for (std::size_t k = 0; k <= whole; ++k) {
    if (k != 1) End(claims[k]);
  }
  for (const std::uint32_t s : {0U, 1U}) {
    Select({s});
    Hold();
    ASSERT_TRUE(slots().Clear(s));
    Drop();
  }
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Residency(), "");
}

// R5b4 review: a packed entry's layout is its own count's, so a shorter
// fork (which a per-position layout otherwise allows) would read its pack
// at the shorter count's offsets: another extent's rows. It is refused.
TEST_F(EntryForkTest, APackedSnapshotEntryForksOnlyAtItsOwnCount) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  for (std::uint32_t from = 0; from < kN; from += 4096) {
    const std::array kv = {Rows(from, std::min(kN, from + 4096))};
    Fill(0, kv, static_cast<std::uint8_t>(0xA1 + (from / 4096)));
  }
  const auto whole = Read(0);
  Select({0});
  Hold();
  auto claim = slots().SnapshotEntry(0);
  ASSERT_TRUE(claim) << claim.error();
  Drop();
  ASSERT_EQ(slots().snapshot_pack_extents(), 1U);
  Select({0, 1});
  Hold();
  auto shorter = slots().ForkEntry(1, *claim, 5000, kN);
  EXPECT_FALSE(shorter) << "never the pack read at another count's offsets";
  Drop();
  EXPECT_EQ(slots().positions(1), 0U);
  EXPECT_TRUE(slots().usable(1));
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, *claim, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(Differs(Read(1), whole), "");
  EXPECT_EQ(Residency(), "");
  End(*claim);
}

// A conversation's next turn as a new conversation: a branch forked from
// one snapshot entry runs on and snapshots again; the second entry's
// whole blocks are partly the first source's (mapped by the forked
// branch), partly its own. Both sources then clear and run on; a fork at
// the second entry's count holds exactly its state.
TEST_F(SnapshotEntryTest, ASnapshotOfAForkedSnapshotForksExactlyAfterBothSourcesRanOn) {
  constexpr std::uint32_t kM = 13000;  // KV extents 0-2 wholly below it
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  const std::array kv = {Rows(0, kN)};
  const std::array fixed = {State()};
  Fill(0, kv, 0xA1);
  Fill(0, fixed, 0xA2);
  Select({0});
  Hold();
  auto first = slots().SnapshotEntry(0);
  ASSERT_TRUE(first) << first.error();
  Drop();
  // Slot 1 forks it, runs on to kM (its recurrent state rewritten) and
  // snapshots there.
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, *first, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  Select({1});
  Hold();
  ASSERT_TRUE(slots().ReserveStateThrough(1, kM));
  ASSERT_TRUE(slots().SetPositions(1, kM));
  const std::array more = {Rows(kN, kM)};
  Fill(1, more, 0xC1);
  Fill(1, fixed, 0xC2);
  Drop();
  const auto expected = Read(1);
  Select({1});
  Hold();
  auto second = slots().SnapshotEntry(1);
  ASSERT_TRUE(second) << second.error();
  Drop();
  EXPECT_EQ(Differs(Read(1), expected), "") << "the source unchanged";
  EXPECT_EQ(Residency(), "");
  // Both sources run on, then clear.
  for (const std::uint32_t s : {0U, 1U}) {
    Select({s});
    Hold();
    const std::uint32_t at = slots().positions(s);
    ASSERT_TRUE(slots().ReserveStateThrough(s, at + 700));
    ASSERT_TRUE(slots().SetPositions(s, at + 700));
    const std::array next = {Rows(at, at + 700)};
    Fill(s, next, 0xD1);
    Fill(s, fixed, 0xD2);
    ASSERT_TRUE(slots().Clear(s));
    Drop();
  }
  EXPECT_EQ(Residency(), "");
  // The first entry ends: the second still forks whole.
  End(*first);
  slots().CollectRetiredState();
  Select({1, 2});
  Hold();
  forked = slots().ForkEntry(2, *second, kM, kM);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(2), kM);
  EXPECT_EQ(Mapped(2, 0), 3U);
  EXPECT_EQ(Differs(Read(2), expected), "");
  EXPECT_EQ(Residency(), "");
  End(*second);
  Select({2});
  Hold();
  ASSERT_TRUE(slots().Clear(2));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty()) << "every entry's region collected";
  EXPECT_EQ(Residency(), "");
}

// A conversation edited after its answer: its own branch, run on past the
// snapshot, forks the snapshot back (its live state discarded, the blocks
// the entry claims left to it) and holds exactly the input's end.
TEST_F(SnapshotEntryTest, ItsOwnSourceForksTheSnapshotBack) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  const std::array kv = {Rows(0, kN)};
  const std::array fixed = {State()};
  Fill(0, kv, 0xA1);
  Fill(0, fixed, 0xA2);
  const auto expected = Read(0);
  Select({0});
  Hold();
  auto claim = slots().SnapshotEntry(0);
  ASSERT_TRUE(claim) << claim.error();
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN + 500));
  ASSERT_TRUE(slots().SetPositions(0, kN + 500));
  const std::array next = {Rows(kN, kN + 500)};
  Fill(0, next, 0xB2);
  Fill(0, fixed, 0xB3);
  Drop();
  Select({0});
  Hold();
  auto forked = slots().ForkEntry(0, *claim, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(0), kN);
  EXPECT_EQ(Differs(Read(0), expected), "");
  EXPECT_EQ(Residency(), "");
  End(*claim);
  Select({0});
  Hold();
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Residency(), "");
}

// A snapshot rests on no branch: its source spills (the whole blocks it
// claims left resident to it), restores and runs on, and both the source
// and a fork at the entry's count hold exactly what they should.
TEST_F(SnapshotEntryTest, ASnapshotOutlivesItsSourcesSpillAndRestore) {
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  const std::array kv = {Rows(0, kN)};
  const std::array fixed = {State()};
  Fill(0, kv, 0xA1);
  Fill(0, fixed, 0xA2);
  const auto expected = Read(0);
  Select({0});
  Hold();
  auto claim = slots().SnapshotEntry(0);
  ASSERT_TRUE(claim) << claim.error();
  Drop();
  Select({0});
  Hold();
  ASSERT_TRUE(slots().Spill(0));
  Drop();
  EXPECT_TRUE(slots().spilled(0));
  EXPECT_EQ(Residency(), "");
  Select({0});
  Hold();
  ASSERT_TRUE(slots().Restore(0));
  Drop();
  EXPECT_EQ(Differs(Read(0), expected), "") << "the source restored whole";
  Select({0});
  Hold();
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN + 500));
  ASSERT_TRUE(slots().SetPositions(0, kN + 500));
  const std::array next = {Rows(kN, kN + 500)};
  Fill(0, next, 0xB2);
  Fill(0, fixed, 0xB3);
  Drop();
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, *claim, kN, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(Differs(Read(1), expected), "");
  EXPECT_EQ(Residency(), "");
  End(*claim);
  for (const std::uint32_t s : {0U, 1U}) {
    Select({s});
    Hold();
    ASSERT_TRUE(slots().Clear(s));
    Drop();
  }
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Residency(), "");
}

// A snapshot refused for room publishes nothing and leaves its source as
// it was: no claim, no region holding anything.
TEST_F(SnapshotEntryTest, ASnapshotOfNoSettledStateIsRefusedAndLeavesNothing) {
  Select({0});
  Hold();
  auto none = slots().SnapshotEntry(0);
  EXPECT_FALSE(none) << "no positions";
  Drop();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Residency(), "");
  // One that would pass the retained-state cap is refused before a copy.
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  const std::array kv = {Rows(0, kN)};
  const std::array fixed = {State()};
  Fill(0, kv, 0xA1);
  Fill(0, fixed, 0xA2);
  const auto before = Read(0);
  Select({0});
  Hold();
  auto capped = slots().SnapshotEntry(0, kExtent);
  ASSERT_FALSE(capped);
  EXPECT_NE(capped.error().find("retained-state cap"), std::string::npos) << capped.error();
  Drop();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Differs(Read(0), before), "");
  EXPECT_EQ(slots().live(0, 0).share_bound(), 0U) << "nothing sealed";
  EXPECT_EQ(Residency(), "");
}

// M6 R5b3: a shorter fork of an already-forked entry whose tensors' cells
// differ in size: the second entry's private part at the shorter count
// rests in two regions (one tensor's tail extent the second branch's own
// copy, the other's a block it mapped from the first), each copied from
// where it lies (refused and recomputed before).
class NestedEntryForkTest : public EntryForkTest {
 protected:
  std::vector<en::StageState> MakeStages() const override {
    using C = md::StateTensorContract;
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0,
         {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 512},
                      C{.name = "wide", .kind = md::StateKind::kKv, .cell_bytes = 1024}}}}};
    return {{.name = "target", .layout = md::ExtentLayout(layers, 16384, 64, kExtent).value()}};
  }
  Range Item(std::size_t item, std::uint64_t from, std::uint64_t to) {
    const auto& it = slots().layout(0).items[item];
    const std::uint64_t cell = it.bytes / it.cells;
    return {.region = 0, .offset = it.offset + (from * cell), .bytes = (to - from) * cell};
  }
  // Every used extent of the slot, whole: its entry as PublishBlocks
  // claims a per-position state.
  llmp::catalog::ClaimId Publish(std::uint32_t slot, std::uint32_t count) {
    std::vector<Range> whole;
    for (const Range& r : slots().live(slot, 0).used_ranges()) {
      const std::uint64_t begin = r.offset / kExtent * kExtent;
      const std::uint64_t end = (r.offset + r.bytes + kExtent - 1) / kExtent * kExtent;
      if (!whole.empty() && whole.back().offset + whole.back().bytes >= begin) {
        whole.back().bytes =
            std::max(whole.back().offset + whole.back().bytes, end) - whole.back().offset;
      } else {
        whole.push_back({.region = 0, .offset = begin, .bytes = end - begin});
      }
    }
    auto claim = slots().live(slot, 0).Publish(node_, whole, count);
    EXPECT_TRUE(claim) << claim.error();
    return claim.value_or(llmp::catalog::ClaimId{});
  }
  // Whether a tensor's rows below `m` are `value` and the rest of its
  // extent through `m` zero.
  std::string Holds(std::uint32_t slot, std::size_t item, std::uint32_t m, std::uint8_t value) {
    const Range rows = Item(item, 0, m);
    const std::uint64_t end = (rows.offset + rows.bytes + kExtent - 1) / kExtent * kExtent;
    const Range all{.region = 0, .offset = rows.offset, .bytes = end - rows.offset};
    std::vector<std::uint8_t> want(all.bytes, 0);
    std::fill_n(want.begin(), rows.bytes, value);
    const bool opened = !node_.InRequest(0);
    if (opened) Hold();
    std::vector<std::uint8_t> got;
    for (std::uint64_t at = 0; at < all.bytes; at += kExtent) {
      const std::array one = {Range{
          .region = 0, .offset = all.offset + at, .bytes = std::min(kExtent, all.bytes - at)}};
      auto copied = slots().CopyState(slot, host_, one, true);
      EXPECT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
      const auto* p = static_cast<const std::uint8_t*>(host_);
      got.insert(got.end(), p, p + one[0].bytes);
    }
    if (opened && node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
    return Differs(got, want);
  }
};

TEST_F(NestedEntryForkTest, AShorterForkOfAForkedEntryCopiesEachTensorFromWhereItLies) {
  const auto& layout = slots().layout(0);
  ASSERT_EQ(layout.items.size(), 2U);
  // Extent grain: 4,096 positions of `kv`, 2,048 of `wide`.
  ASSERT_EQ(md::ShareableExtents(layout, 7000).value().size(), 4U);  // kv 0; wide 0-2
  ASSERT_EQ(md::ShareableExtents(layout, 5000).value().size(), 3U);  // kv 0; wide 0-1
  // A: kN positions (kv 0xA1, wide 0xA4), its entry claiming all of it.
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  const std::array a = {Item(0, 0, kN), Item(1, 0, kN)};
  Fill(0, std::span(a).first(1), 0xA1);
  Fill(0, std::span(a).last(1), 0xA4);
  const auto first = Publish(0, kN);
  // B forks it at 7,000 (kv extent 1 and wide extent 3 copied, its own),
  // appends to kN (0xB2) and publishes its own entry.
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, first, 7000, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(Mapped(1, 0), 4U);
  Select({1});
  Hold();
  ASSERT_TRUE(slots().ReserveStateThrough(1, kN));
  ASSERT_TRUE(slots().SetPositions(1, kN));
  const std::array b = {Item(0, 7000, kN), Item(1, 7000, kN)};
  Fill(1, b, 0xB2);
  Drop();
  const auto second = Publish(1, kN);
  // C forks B's entry at 5,000: kv's tail extent (1) is B's own copy,
  // wide's (2) A's block B maps.
  Select({1, 2});
  Hold();
  forked = slots().ForkEntry(2, second, 5000, kN);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(2), 5000U);
  EXPECT_EQ(Mapped(2, 0), 3U);
  EXPECT_EQ(Holds(2, 0, 5000, 0xA1), "");
  EXPECT_EQ(Holds(2, 1, 5000, 0xA4), "");
  EXPECT_EQ(Residency(), "");
  // Both entries end, every branch lets go: nothing is left.
  End(second);
  End(first);
  Select({1, 2});
  Hold();
  ASSERT_TRUE(slots().Clear(2));
  ASSERT_TRUE(slots().Clear(1));
  Drop();
  Select({0});
  Hold();
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Residency(), "");
}

// M6 R5b6: a drafted (two-stage) model's SnapshotEntry claims every stage at
// its own settled count (a catch-up drafter's lagging min(n, cursor)), raises
// each stage's share bound to its own count, packs each stage into its own
// pool's pack region, and ForkEntry forks both stages byte-exact (skipping a
// drafter whose settled count is 0).
class MultiStageSnapshotEntryTest : public ForkSlotTest {
 protected:
  void End(llmp::catalog::ClaimId claim) {
    ASSERT_TRUE(node_.Call(
        [&]() -> en::Status {
          if (!node_.catalog().DropClaim(claim)) return std::unexpected("test drop");
          return {};
        },
        "the entry ended"));
  }
  void FillStage(std::uint32_t slot, std::size_t stage, std::uint8_t kv_fill,
                 std::uint8_t state_fill, std::uint32_t count) {
    if (stage == 0) {
      const std::array kv = {Range{.region = 0, .offset = 0, .bytes = std::uint64_t{count} * 512}};
      const auto& st = slots().layout(0).items[1];
      const std::array fixed = {Range{.region = 0, .offset = st.offset, .bytes = st.bytes}};
      Fill(slot, kv, kv_fill);
      Fill(slot, fixed, state_fill);
    } else {
      const std::array mtp = {Range{.region = 1, .offset = 0, .bytes = std::uint64_t{count} * 512}};
      Fill(slot, mtp, kv_fill);
    }
  }
  std::vector<std::uint8_t> ReadStage(std::uint32_t slot, std::size_t stage) {
    const bool opened = !node_.InRequest(0);
    if (opened) Hold();
    std::vector<std::uint8_t> out;
    for (const Range& r : Used(slot)) {
      if (r.region != stage) continue;
      const std::array one = {r};
      auto copied = slots().CopyState(slot, host_, one, true);
      EXPECT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
      if (!copied) break;
      const auto* p = static_cast<const std::uint8_t*>(host_);
      out.insert(out.end(), p, p + r.bytes);
    }
    if (opened && node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
    return out;
  }
};

class ShortDrafterSnapshotTest : public MultiStageSnapshotEntryTest {
 protected:
  std::vector<en::StageState> MakeStages() const override {
    auto stages = ExtentStages();
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0, {.tensors = {{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 64}}}}};
    stages[1].layout = md::ExtentLayout(layers, 16384, 64, kExtent).value();
    return stages;
  }
};

TEST_F(ShortDrafterSnapshotTest, PacksAndRestoresLessThanOneWholeExtent) {
  ASSERT_LT(slots().layout(1).bytes, kExtent);
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  const std::array kv = {Range{.region = 1, .offset = 0, .bytes = kN * 64}};
  Fill(0, kv, 0xA3);
  const auto expected = ReadStage(0, 1);
  const std::array<std::uint32_t, 2> settled = {kN, kN};
  Hold();
  auto claim = slots().SnapshotEntry(0, settled);
  ASSERT_TRUE(claim) << claim.error();
  Drop();
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, *claim, kN, kN, settled);
  ASSERT_TRUE(forked) << forked.error();
  Drop();
  EXPECT_EQ(ReadStage(1, 1), expected);
  End(*claim);
}

TEST_F(MultiStageSnapshotEntryTest, SnapshotsAndForksEveryStageAtItsOwnSettledCount) {
  constexpr std::uint32_t kCursor =
      5000;  // drafter lags target (kN = 9000): extent 0 whole, 1 tail
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  FillStage(0, 0, 0xA1, 0xA2, kN);
  FillStage(0, 1, 0xA3, 0, kCursor);
  // Capture target's exact snapshot bytes before overwriting (and before marking stale drafter).
  const auto expected_target = ReadStage(0, 0);
  // Mark stale rows past kCursor in the drafter to prove they are not copied.
  const std::array stale = {
      Range{.region = 1, .offset = std::uint64_t{kCursor} * 512, .bytes = (kN - kCursor) * 512}};
  Fill(0, stale, 0xEE);

  const std::array<std::uint32_t, 2> settled = {kN, kCursor};
  Hold();
  auto claim = slots().SnapshotEntry(0, settled);
  ASSERT_TRUE(claim) << claim.error();
  Drop();
  EXPECT_EQ(slots().live(0, 0).share_bound(), kN);
  EXPECT_EQ(slots().live(0, 1).share_bound(), kCursor);
  EXPECT_EQ(slots().snapshot_packs(), 2U) << "one pack region per stage";

  // Target and drafter move on (overwrite past their own share bounds).
  Hold();
  const std::array more_kv = {
      Range{.region = 0, .offset = std::uint64_t{kN} * 512, .bytes = 128 * 512}};
  const auto& st = slots().layout(0).items[1];
  const std::array more_st = {Range{.region = 0, .offset = st.offset, .bytes = st.bytes}};
  const std::array more_mtp = {
      Range{.region = 1, .offset = std::uint64_t{kCursor} * 512, .bytes = 256 * 512}};
  Fill(0, more_kv, 0xB1);
  Fill(0, more_st, 0xB2);
  Fill(0, more_mtp, 0xB3);
  Drop();

  // Slot 1 forks the multi-stage entry with each stage's sealed count.
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, *claim, kN, kN, settled);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(1), kN);
  EXPECT_EQ(Mapped(1, 0), 2U);
  EXPECT_EQ(Mapped(1, 1), 1U) << "drafter shares only extent 0 below cursor " << kCursor;
  // Compare target stage byte-exact against snapshot taken at kN.
  EXPECT_EQ(Differs(ReadStage(1, 0), expected_target), "");
  // Compare drafter stage byte-exact through kCursor (stale rows past kCursor zeroed).
  const auto drafter_got = ReadStage(1, 1);
  ASSERT_GE(drafter_got.size(), std::uint64_t{kCursor} * 512);
  for (std::uint64_t i = 0; i < std::uint64_t{kCursor} * 512; ++i) {
    ASSERT_EQ(drafter_got[i], 0xA3) << "drafter byte " << i;
  }
  for (std::uint64_t i = std::uint64_t{kCursor} * 512; i < drafter_got.size(); ++i) {
    ASSERT_EQ(drafter_got[i], 0x00) << "stale drafter byte " << i << " must be zero";
  }
  EXPECT_EQ(Residency(), "");

  // A drafter with settled count 0 is skipped (stage 1 left empty on fork).
  Select({0});
  const std::array<std::uint32_t, 2> no_drafter = {kN, 0};
  Hold();
  auto claim0 = slots().SnapshotEntry(0, no_drafter);
  ASSERT_TRUE(claim0) << claim0.error();
  Drop();
  Select({0, 1});
  Hold();
  auto forked0 = slots().ForkEntry(1, *claim0, kN, kN, no_drafter);
  ASSERT_TRUE(forked0) << llmp::test_support::Failed(forked0).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(1), kN);
  EXPECT_TRUE(slots().live(1, 1).used_ranges().empty());
  EXPECT_EQ(Residency(), "");

  End(*claim);
  End(*claim0);
  Select({0, 1});
  Hold();
  ASSERT_TRUE(slots().Clear(1));
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty());
  EXPECT_EQ(Residency(), "");
}

// M6 R5b6: a multi-stage per-position entry published in place at each
// stage's own settled count (drafter lagging target) forks cleanly at a
// shorter prefix `positions < sealed` across both stages.
class MultiStagePerPositionForkEntryTest : public SlotLifecycleTest {
 protected:
  static constexpr std::uint32_t kN = 9000;
  std::uint64_t BudgetExtents() const override { return 64; }
  std::vector<en::StageState> MakeStages() const override {
    using C = md::StateTensorContract;
    const auto layout = [](std::vector<C> tensors) {
      const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
          {0, {.tensors = std::move(tensors)}}};
      return md::ExtentLayout(layers, 16384, 64, kExtent).value();
    };
    return {
        {.name = "target",
         .layout = layout({{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 512}})},
        {.name = "mtp",
         .layout = layout({{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 512}})},
    };
  }
  void End(llmp::catalog::ClaimId claim) {
    ASSERT_TRUE(node_.Call(
        [&]() -> en::Status {
          if (!node_.catalog().DropClaim(claim)) return std::unexpected("test drop");
          return {};
        },
        "the entry ended"));
  }
  void Hold() {
    if (!node_.InRequest(0)) ASSERT_TRUE(node_.BeginRequest(0, slots().execution(), "a test step"));
  }
  void Drop() {
    if (node_.InRequest(0)) ASSERT_TRUE(node_.EndRequest(0));
  }
};

TEST_F(MultiStagePerPositionForkEntryTest, ForksAtShorterPrefixAcrossBothStages) {
  constexpr std::uint32_t kCursor = 6000;
  constexpr std::uint32_t kFork = 5000;  // shorter than both target (9000) and drafter (6000)
  Select({0});
  ASSERT_TRUE(slots().ReserveStateThrough(0, kN));
  ASSERT_TRUE(slots().SetPositions(0, kN));
  const std::array t_fill = {Range{.region = 0, .offset = 0, .bytes = std::uint64_t{kN} * 512}};
  const std::array d_fill = {
      Range{.region = 1, .offset = 0, .bytes = std::uint64_t{kCursor} * 512}};
  Fill(0, t_fill, 0xC1);
  Fill(0, d_fill, 0xD2);

  // Claim every used extent in place per stage at {kN, kCursor}.
  auto block_runs = [&](std::size_t stage, std::uint32_t count) {
    std::vector<Range> runs;
    auto used = md::UsedThrough(slots().layout(stage), count);
    EXPECT_TRUE(used.has_value());
    std::vector<std::uint64_t> exts;
    for (const auto& r : *used) {
      for (std::uint64_t e = r.offset / kExtent; e * kExtent < r.offset + r.bytes; ++e)
        exts.push_back(e);
    }
    std::ranges::sort(exts);
    exts.erase(std::ranges::unique(exts).begin(), exts.end());
    for (const std::uint64_t e : exts) {
      if (!runs.empty() && runs.back().offset + runs.back().bytes == e * kExtent) {
        runs.back().bytes += kExtent;
      } else {
        runs.push_back({.region = 0, .offset = e * kExtent, .bytes = kExtent});
      }
    }
    return runs;
  };
  const std::vector<Range> b0 = block_runs(0, kN);
  const std::vector<Range> b1 = block_runs(1, kCursor);
  const std::array<en::LiveState::PublishPart, 2> parts = {
      en::LiveState::PublishPart{.state = &slots().live(0, 0), .blocks = b0, .count = kN},
      en::LiveState::PublishPart{.state = &slots().live(0, 1), .blocks = b1, .count = kCursor}};
  auto claim = en::LiveState::Publish(node_, parts);
  ASSERT_TRUE(claim) << claim.error();

  // Slot 1 forks at kFork < kN: both stages fork byte-exact at kFork.
  const std::array<std::uint32_t, 2> sealed = {kN, kCursor};
  Select({0, 1});
  Hold();
  auto forked = slots().ForkEntry(1, *claim, kFork, kN, sealed);
  ASSERT_TRUE(forked) << llmp::test_support::Failed(forked).value_or("");
  Drop();
  EXPECT_EQ(slots().positions(1), kFork);
  const auto check_stage = [&](std::size_t stage, std::uint8_t fill) {
    Hold();
    // Copy stage bytes via CopyState (two extents span kFork * 512 = 2,560,000 bytes).
    std::vector<std::uint8_t> got;
    for (std::uint64_t off = 0; off < std::uint64_t{kFork} * 512; off += kExtent) {
      const std::uint64_t bytes =
          std::min<std::uint64_t>(kExtent, std::uint64_t{kFork} * 512 - off);
      const std::array chunk = {Range{.region = stage, .offset = off, .bytes = bytes}};
      ASSERT_TRUE(slots().CopyState(1, host_, chunk, true));
      const auto* p = static_cast<const std::uint8_t*>(host_);
      got.insert(got.end(), p, p + bytes);
    }
    Drop();
    ASSERT_EQ(got.size(), std::uint64_t{kFork} * 512);
    EXPECT_TRUE(std::ranges::all_of(got, [&](std::uint8_t b) { return b == fill; }));
  };
  check_stage(0, 0xC1);
  check_stage(1, 0xD2);
  End(*claim);
  Select({0, 1});
  Hold();
  ASSERT_TRUE(slots().Clear(1));
  ASSERT_TRUE(slots().Clear(0));
  Drop();
  slots().CollectRetiredState();
  EXPECT_TRUE(slots().retired_extents().empty());
}

}  // namespace
