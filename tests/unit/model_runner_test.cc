// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The one model runner (engine/model_runner.h), its wave composer
// (engine/wave_composer.h) and its prefill orchestrator (engine/prefill.h)
// on the fake device backend, over a step source whose programs write
// deterministic bytes (tests/support/fake_step_source.h): the order of its
// life and its release (recordings before the launch), the measured
// workspace, staging by input slot, a shape captured on its second run and
// replayed, plan and graph reclaim, the coverage check, the composer's
// joins, groups, alignments and caps, every owner's outputs its own, one
// owner's refusal (inactive, at other positions, out of state capacity)
// never failing its peers, a refused joined plan run owner by owner, and
// prompts chunked, joined, cut state-only and finished with their heads,
// with the lookahead's futures built, captured ahead and their fresh state
// prepared, giving the same state as one unchunked run.

#include "engine/model_runner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "artifact_writer.h"
#include "base/bytes.h"
#include "base/check.h"
#include "base/json.h"
#include "components/step.h"
#include "engine/batch_inventory.h"
#include "engine/component_source.h"
#include "engine/copy_sink.h"
#include "engine/execution_contract.h"
#include "engine/graph_plan.h"
#include "engine/paged_node.h"
#include "engine/ple_rows.h"
#include "engine/prefill.h"
#include "engine/prompt_wave.h"
#include "engine/runner_memory.h"
#include "engine/runner_owner.h"
#include "engine/step_inputs.h"
#include "engine/step_runs.h"
#include "engine/step_transaction.h"
#include "engine/support.h"
#include "engine/wave_composer.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "fake_step_source.h"
#include "ir/builder.h"
#include "kernels/common/recording_launch.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/scratch_stack.h"
#include "memory/reclaim.h"
#include "model/batching.h"
#include "model/state_contract.h"
#include "plan_report.h"
#include "planner/step_shape.h"
#include "providers/collective_schedule.h"
#include "providers/device_runtime.h"
#include "providers/fake/fake_collective.h"
#include "providers/fake/fake_device_execution.h"
#include "providers/fake/fake_device_memory.h"
#include "providers/fake/fake_device_runtime.h"
#include "providers/fake/fake_storage.h"
#include "runtime/component_bindings.h"
#include "scheduler/commands.h"

namespace {

namespace co = llmp::components;
namespace en = llmp::engine;
namespace kn = llmp::kernels;
namespace md = llmp::model;
namespace pl = llmp::planner;
namespace ex = llmp::execution;
namespace sp = llmp::spec;
namespace fm = llmp::format;
namespace kg = llmp::kernels::ggml;
namespace ts = llmp::test_support;
namespace format = llmp::format;
namespace ir = llmp::ir;
using llmp::base::Bytes;
constexpr std::uint64_t kExtent = en::kPagedExtent;
constexpr std::uint32_t kContext = 1024;
constexpr std::uint32_t kSlots = 3;

TEST(PagedNodeWorkspaceTest,
     RequestWorkspaceGrowthAdmitsAtomicallyAndCapacityRefusalKeepsTheOldLease) {
  for (const bool direct : {false, true}) {
    SCOPED_TRACE(direct);
    en::PagedNode node({.compute_streams = 1,
                        .slots = 1,
                        .inline_lanes = true,
                        .slot_bytes = en::kPagedExtent,
                        .direct_steps = direct});
    ASSERT_TRUE(node.Open());
    ASSERT_TRUE(node.MapWorkspace(en::kPagedExtent, en::kPagedExtent, 8 * en::kPagedExtent, true));
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    ASSERT_TRUE(node.Start(llmp::base::Bytes(fixed + 4 * en::kPagedExtent)));
    node.Run();
    auto initial = node.catalog().ClosureOfExtents(node.activations().extents);
    auto wider = node.catalog().ClosureOfExtents(node.workspace_extents());
    ASSERT_TRUE(initial);
    ASSERT_TRUE(wider);
    ASSERT_TRUE(node.BeginRequest(0, *initial, "workspace replacement"));
    unsigned calls = 0;
    const auto job = [&](llmp::providers::NativeStream) {
      ++calls;
      return llmp::scheduler::JobResult::kQueued;
    };
    ASSERT_TRUE(node.Job(*initial, job, "initial protected work", 0));
    const auto leases = node.scheduler().held();
    ASSERT_TRUE(node.TryRefreshRequest(0, *wider));
    EXPECT_EQ(node.scheduler().held(), leases);
    ASSERT_TRUE(node.Job(*wider, job, "enlarged protected work", 0));
    EXPECT_EQ(calls, 2U);
    ASSERT_TRUE(node.GrowWorkspace(4 * en::kPagedExtent, en::kPagedExtent));
    auto cannot_fit = node.catalog().ClosureOfExtents(node.workspace_extents());
    ASSERT_TRUE(cannot_fit);
    bool over_budget = false;
    EXPECT_FALSE(node.TryRefreshRequest(0, *cannot_fit, &over_budget));
    EXPECT_TRUE(over_budget);
    EXPECT_TRUE(node.InRequest(0));
    EXPECT_EQ(node.scheduler().held(), leases);
    const auto refused = node.Job(*cannot_fit, job, "unadmitted workspace", 0);
    EXPECT_FALSE(refused);
    EXPECT_EQ(calls, 2U);
    ASSERT_TRUE(node.Job(*wider, job, "old authority survives refusal", 0));
    EXPECT_EQ(calls, 3U);
    ASSERT_TRUE(node.TryRefreshRequest(0, *initial));
    EXPECT_EQ(node.scheduler().held(), leases);
    ASSERT_TRUE(node.EndRequest(0));
    ASSERT_TRUE(node.TearDown({}));
  }
}

TEST(PagedNodeWorkspaceTest,
     RequestReplacementRefusesForeignAndForgedOccupancyBeforeEitherAcquisitionPolicy) {
  for (const bool reclaim : {false, true}) {
    SCOPED_TRACE(reclaim);
    en::PagedNode node(
        {.compute_streams = 1, .slots = 1, .inline_lanes = true, .slot_bytes = en::kPagedExtent});
    ASSERT_TRUE(node.Open());
    ASSERT_TRUE(node.MapWorkspace(en::kPagedExtent, en::kPagedExtent));
    auto local = node.catalog().ClosureOfExtents(node.activations().extents);
    ASSERT_TRUE(local);
    const auto other_domain = node.catalog().AddDomain("foreign physical budget");
    auto foreign = node.catalog().AddExtent({.domain = other_domain,
                                             .memory_class = llmp::catalog::MemoryClass::kRuntime,
                                             .recovery = llmp::catalog::Recovery::kPinned,
                                             .size = llmp::base::Bytes(en::kPagedExtent),
                                             .content = {}},
                                            true);
    ASSERT_TRUE(foreign);
    auto foreign_closure = node.catalog().ClosureOfExtents(std::array{*foreign});
    ASSERT_TRUE(foreign_closure);
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    ASSERT_TRUE(node.Start(llmp::base::Bytes(fixed + 8 * en::kPagedExtent)));
    node.Run();
    ASSERT_TRUE(node.BeginRequest(0, *local, "local replacement owner"));
    auto paid = node.PrepayHost(1);
    ASSERT_TRUE(paid);
    const auto before_payment = paid->accounted_bytes();
    const auto before_held = node.scheduler().held();
    const auto before_occupancy = node.catalog().OccupancyOf(node.domain()).Total();
    unsigned reclaim_calls = 0, job_calls = 0;
    if (reclaim)
      node.SetReclaimer(
          [&](std::uint64_t, en::PagedNode::ReclaimFor, std::span<const llmp::catalog::ExtentId>) {
            ++reclaim_calls;
            return std::uint64_t{0};
          });
    bool over_budget = true;
    EXPECT_FALSE(node.TryRefreshRequest(0, *foreign_closure, &over_budget));
    EXPECT_FALSE(over_budget);
    auto forged = *local;
    forged.bytes_by_domain.clear();
    EXPECT_FALSE(node.TryRefreshRequest(0, forged, &over_budget));
    EXPECT_FALSE(over_budget);
    EXPECT_EQ(paid->accounted_bytes(), before_payment);
    EXPECT_EQ(node.scheduler().held(), before_held);
    EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total(), before_occupancy);
    EXPECT_EQ(node.catalog().Describe(*foreign)->leases, 0U);
    EXPECT_EQ(reclaim_calls, 0U);
    const auto job = [&](llmp::providers::NativeStream) {
      ++job_calls;
      return llmp::scheduler::JobResult::kQueued;
    };
    EXPECT_FALSE(node.Job(*foreign_closure, job, "foreign work remains inadmissible", 0));
    EXPECT_EQ(job_calls, 0U);
    ASSERT_TRUE(node.Job(*local, job, "original local authority remains usable", 0));
    EXPECT_EQ(job_calls, 1U);
    ASSERT_TRUE(node.EndRequest(0));
    node.SetReclaimer({});
    paid->Reset();
    ASSERT_TRUE(node.Call(
        [&]() -> en::Status {
          if (!node.catalog().ReleasePinned(*foreign))
            return std::unexpected("retiring the foreign test extent");
          return {};
        },
        "retiring foreign domain control"));
    ASSERT_TRUE(node.TearDown({}));
  }
}

// Execution metadata on a started node is judged against its budget alone,
// and what does not fit asks the node's reclaim order first (as a plan's
// charge does), before it is refused (F13: a fresh plan's report inventory
// was refused while the physical availability read low beside a dedicated
// pool, and its growth never asked the reclaim order).
TEST(PagedNodeMetadataTest, GrowthPastTheBudgetAsksTheReclaimOrderBeforeRefusing) {
  en::PagedNode node(
      {.compute_streams = 1, .slots = 1, .inline_lanes = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  ASSERT_TRUE(node.MapWorkspace(kExtent, kExtent));
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  ASSERT_TRUE(node.Start(Bytes(fixed + 8 * kExtent)));
  node.Run();
  // Plans and graphs past a zero floor fill six of the eight extents; the
  // reclaimer gives them back as the reclaim order would.
  node.SetHostFloor(0);
  ASSERT_TRUE(node.ChargeHost(6 * kExtent, false));
  std::vector<std::pair<std::uint64_t, en::PagedNode::ReclaimFor>> asked;
  std::uint64_t reclaimable = 6 * kExtent;
  node.SetReclaimer([&](std::uint64_t needed, en::PagedNode::ReclaimFor what,
                        std::span<const llmp::catalog::ExtentId>) {
    asked.emplace_back(needed, what);
    const std::uint64_t freed = std::min(reclaimable, (needed + kExtent - 1) / kExtent * kExtent);
    node.UnchargeHost(freed);
    reclaimable -= freed;
    return freed;
  });
  // Admission fits beside them (the seventh extent) and asks nothing.
  auto allowance = node.AdmitMetadata(kExtent, std::numeric_limits<std::uint64_t>::max());
  ASSERT_TRUE(allowance) << allowance.error();
  EXPECT_TRUE(asked.empty());
  const auto capacity = (*allowance)->capacity();
  // Growth to two extents of live charge passes the budget: the order is
  // asked for what it lacks (a plan's kind of need), frees it, and the
  // growth is then charged.
  ASSERT_TRUE(
      node.ChargeMetadata(**allowance, 2 * kExtent, std::numeric_limits<std::uint64_t>::max()));
  ASSERT_EQ(asked.size(), 1U);
  EXPECT_EQ(asked[0].second, en::PagedNode::ReclaimFor::kPlan);
  EXPECT_GT(asked[0].first, 0U);
  EXPECT_EQ((*allowance)->used(), 2 * kExtent);
  EXPECT_GE((*allowance)->capacity(), 2 * kExtent);
  EXPECT_LE(node.catalog().OccupancyOf(node.domain()).Total().value(), fixed + 8 * kExtent);
  // What the order cannot cover is refused, the allowance unchanged.
  asked.clear();
  const auto grown = (*allowance)->capacity();
  const auto occupancy = node.catalog().OccupancyOf(node.domain()).Total();
  const auto refused =
      node.ChargeMetadata(**allowance, 64 * kExtent, std::numeric_limits<std::uint64_t>::max());
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("exceeds the budget"), std::string::npos) << refused.error();
  ASSERT_FALSE(asked.empty());
  EXPECT_EQ(asked.back().second, en::PagedNode::ReclaimFor::kPlan);
  EXPECT_EQ((*allowance)->used(), 2 * kExtent);
  EXPECT_EQ((*allowance)->capacity(), grown);
  EXPECT_GT(grown, capacity);
  // A cap below the budget bounds growth as well.
  asked.clear();
  EXPECT_FALSE(node.ChargeMetadata(**allowance, kExtent, fixed));
  EXPECT_EQ((*allowance)->used(), 2 * kExtent);
  EXPECT_LE(node.catalog().OccupancyOf(node.domain()).Total().value(), occupancy.value());
  // Admission past the budget asks the order too, and is refused only when
  // it still does not fit.
  asked.clear();
  EXPECT_FALSE(node.AdmitMetadata(64 * kExtent, std::numeric_limits<std::uint64_t>::max()));
  ASSERT_FALSE(asked.empty());
  EXPECT_EQ(asked.back().second, en::PagedNode::ReclaimFor::kPlan);
  (*allowance)->Release(2 * kExtent);
  node.SetReclaimer({});
  node.UnchargeHost(reclaimable);
  allowance->reset();
  ASSERT_TRUE(node.TearDown({}));
}

// Exercise the exact pre-allocation source gate for stored v1 table resources.
TEST(RowTableSourceTest, StoredV1KeepsExactFormatAndPartChecks) {
  namespace ar = llmp::artifact;
  namespace fm = llmp::format;
  const fm::TensorFormat format{.encoding = fm::Encoding::kF32,
                                .shape = fm::Shape{.ne = {8, 3, 1, 1}, .rank = 2}};
  ar::Resource resource;
  resource.format = format;
  resource.bytes = Bytes(96);
  const std::span resources(&resource, 1);
  en::RunnerConfig::RowTable table{.weight = {}, .format = format, .rows_per_token = 1};
  EXPECT_TRUE(en::CheckRowTableSource(table, 1, resources));
  EXPECT_FALSE(en::CheckRowTableSource(table, 0, resources));
  auto bad = table;
  bad.format.encoding = fm::Encoding::kI32;
  EXPECT_FALSE(en::CheckRowTableSource(bad, 1, resources));
  bad = table;
  bad.part = fm::PartRole::kBlockScales;
  EXPECT_FALSE(en::CheckRowTableSource(bad, 1, resources));
  bad = table;
  bad.resource = 1;
  EXPECT_FALSE(en::CheckRowTableSource(bad, 1, resources));
  table.source_parts = {{fm::PartRole::kData, 0}};
  EXPECT_FALSE(en::CheckRowTableSource(table, 1, resources));
}

// These guards must run before any copy, program call or whole-graph launch.
// A retained routed recording alone must not be mistaken for an ordinary graph.
class RoutedGuardProgram final : public kn::StepProgram, public kn::RoutedProgram {
 public:
  bool expose_route = true;
  mutable unsigned calls = 0;
  std::uint64_t scratch_bytes() const override { return 0; }
  std::uint64_t host_bytes() const override { return 0; }
  std::uint64_t launches() const override { return 0; }
  std::span<const kn::InputSlot> inputs() const override { return {}; }
  std::span<const kn::OutputSlot> outputs() const override { return {}; }
  std::span<const kn::TensorUse> tensors() const override { return {}; }
  kn::RoutedProgram* routed() override { return expose_route ? this : nullptr; }
  const kn::RoutedProgram* routed() const override { return expose_route ? this : nullptr; }
  std::expected<void, kn::StepFailure> Bind(kn::StepLaunch&) override { return {}; }
  std::expected<void, kn::StepFailure> Run(kn::StepLaunch&,
                                           llmp::providers::NativeStream) const override {
    ++calls;
    return {};
  }
  std::span<const kn::RoutedWeight> weights() const override { return {}; }
  std::size_t groups() const override { return 1; }
  const kn::RoutedLayout& layout(std::size_t = 0) const override { return layout_; }
  std::span<const std::size_t> members(std::size_t) const override { return {}; }
  std::uint64_t pinned_bytes() const override { return 0; }
  const llmp::base::Sha256Digest& routing_identity() const override { return identity_; }
  const llmp::base::Sha256Digest& graph_identity() const override { return identity_; }
  std::expected<void, kn::StepFailure> RunSegment(const kn::RoutedAccess&, kn::StepLaunch&,
                                                  llmp::providers::NativeStream) override {
    ++calls;
    return {};
  }
  std::expected<void, kn::StepFailure> Prepare(const kn::RoutedAccess&,
                                               std::span<std::byte>) override {
    ++calls;
    return {};
  }
  std::expected<void, kn::StepFailure> CompleteSegment(const kn::RoutedAccess&) override {
    ++calls;
    return {};
  }
  std::expected<std::unique_ptr<kn::RoutedRecording>, kn::StepFailure> RecordSegment(
      const kn::RoutedAccess&, kn::StepLaunch&, llmp::providers::NativeStream,
      const kn::StepLaunch::Body&) override {
    ++calls;
    return std::unexpected(kn::StepFailure{.detail = "unexpected routed recording"});
  }
  std::expected<void, kn::StepFailure> ReplaySegment(const kn::RoutedAccess&, kn::StepLaunch&,
                                                     llmp::providers::NativeStream,
                                                     const kn::RoutedRecording&) override {
    ++calls;
    return {};
  }

 private:
  kn::RoutedLayout layout_;
  llmp::base::Sha256Digest identity_{};
};
class GuardRoutedRecording final : public kn::RoutedRecording {
 public:
  explicit GuardRoutedRecording(RoutedGuardProgram& program) : program_(program) {}
  const kn::RoutedProgram* owner() const override { return &program_; }
  std::size_t segment() const override { return 0; }
  std::size_t nodes() const override { return 0; }
  double capture_seconds() const override { return 0; }
  double instantiate_seconds() const override { return 0; }
  std::expected<void, kn::StepFailure> Replay(const kn::RoutedAccess&, kn::StepLaunch&,
                                              llmp::providers::NativeStream) const override {
    ++program_.calls;
    return {};
  }

 private:
  RoutedGuardProgram& program_;
};
TEST(StepRuns, OrderedRouteProgressRequiresActualCompletionAndFreshPreparation) {
  kn::RoutedProgress progress;
  EXPECT_FALSE(progress.Start(0, 2));
  EXPECT_FALSE(progress.Start(1, 0));
  ASSERT_TRUE(progress.Start(1, 2));
  // Recording may check readiness repeatedly, but supplies no completion.
  EXPECT_TRUE(progress.Ready(1, 0));
  EXPECT_TRUE(progress.Ready(1, 0));
  EXPECT_FALSE(progress.Complete(1, 0));
  EXPECT_FALSE(progress.Prepared(1, 0));
  EXPECT_FALSE(progress.Ready(1, 1));
  ASSERT_TRUE(progress.Submit(1, 0));
  EXPECT_FALSE(progress.Submit(1, 0));
  EXPECT_FALSE(progress.Complete(1, 1));
  ASSERT_TRUE(progress.Complete(1, 0));
  EXPECT_FALSE(progress.Complete(1, 0));
  EXPECT_FALSE(progress.Prepared(1, 1));
  ASSERT_TRUE(progress.Prepared(1, 0));
  ASSERT_TRUE(progress.Submit(1, 1));
  ASSERT_TRUE(progress.Complete(1, 1));
  EXPECT_FALSE(progress.Ready(1, 2));
  ASSERT_TRUE(progress.Prepared(1, 1));
  ASSERT_TRUE(progress.Submit(1, 2));
  ASSERT_TRUE(progress.Complete(1, 2));
  EXPECT_FALSE(progress.Ready(1, 2));
  EXPECT_FALSE(progress.Start(1, 2));
  ASSERT_TRUE(progress.Start(2, 2));
  EXPECT_FALSE(progress.Ready(1, 0));
  EXPECT_TRUE(progress.Ready(2, 0));
}

TEST(StepRuns, UnknownSecondSegmentCannotAdvanceOrRestartRouteProgress) {
  kn::RoutedProgress progress;
  ASSERT_TRUE(progress.Start(1, 2));
  ASSERT_TRUE(progress.Submit(1, 0));
  ASSERT_TRUE(progress.Complete(1, 0));
  ASSERT_TRUE(progress.Prepared(1, 0));
  ASSERT_TRUE(progress.Submit(1, 1));
  // A failed/unknown job is not a completion certificate. This fake protocol
  // control deliberately withholds Complete; it injects no GPU failure.
  EXPECT_TRUE(progress.awaiting());
  EXPECT_FALSE(progress.Prepared(1, 1));
  EXPECT_FALSE(progress.Ready(1, 2));
  EXPECT_FALSE(progress.Start(2, 2));
  EXPECT_FALSE(progress.Complete(2, 1));
  EXPECT_TRUE(progress.awaiting());
}

TEST(StepRuns, OrdinaryQueueAndCaptureRefuseRoutedProgramsAndRetainedSegmentsBeforeEffects) {
  RoutedGuardProgram program;
  for (bool graphs : {false, true}) {
    en::StepRuns steps(graphs);
    kn::RecordingLaunch launch;
    steps.SetLaunch(&launch);
    for (unsigned mode = 0; mode < 3; ++mode) {
      program.expose_route = mode != 2;
      en::StepPlanRuns runs;
      runs.routed_graphs.resize(2);
      if (mode != 0) runs.routed_graphs[0] = std::make_unique<GuardRoutedRecording>(program);
      const auto* retained = runs.routed_graphs[0].get();
      en::GraphStats stats;
      unsigned between = 0;
      for (bool capture : {false, true}) {
        const auto queued = steps.Queue(runs, {},
                                        [&](auto) {
                                          ++between;
                                          return true;
                                        },
                                        program, {}, capture, stats, {});
        ASSERT_FALSE(queued.result);
        EXPECT_EQ(queued.result.error().error, kn::StepError::kRejected);
        EXPECT_EQ(queued.result.error().detail,
                  "ordinary queue refuses routed programs or recordings");
        EXPECT_FALSE(queued.before);
      }
      const auto ahead = steps.CaptureAhead(runs, {}, program, {}, stats, {});
      ASSERT_FALSE(ahead);
      EXPECT_EQ(ahead.error().error, kn::StepError::kRejected);
      EXPECT_EQ(ahead.error().detail, "ordinary capture refuses routed programs or recordings");
      EXPECT_EQ(runs.routed_graphs[0].get(), retained);
      EXPECT_EQ(runs.graph, nullptr);
      EXPECT_EQ(runs.eager_runs, 0U);
      EXPECT_EQ(program.calls, 0U);
      EXPECT_EQ(between, 0U);
      EXPECT_EQ(launch.captures(), 0U);
      EXPECT_EQ(launch.launches(), 0U);
    }
  }
}

// The pinned-memory API promises no direct-I/O block alignment. Force the fake's
// allowed 256-byte alignment to prove that the shared allocation owns both
// its exact charged backing and the distinct 4 KiB landing view.
static_assert(sizeof(void*) <= 8);
static_assert(sizeof(en::AlignedPinned) <= 32);
static_assert(sizeof(std::expected<void*, std::string>) <= 48);
static_assert(sizeof(std::expected<en::AlignedPinned, std::string>) <= 48);

class RunnerAlignedPinnedTest : public ::testing::Test {
 protected:
  en::PagedNode node_{{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent}};
  bool retired_ = false;
  void SetUp() override { ASSERT_TRUE(node_.Open()); }
  void TearDown() override {
    llmp::providers::fake::ClearPinnedMisalignment();
    llmp::providers::fake::ClearPinnedFreeHook();
    if (!retired_) EXPECT_TRUE(node_.TearDown({}));
  }
};

TEST_F(RunnerAlignedPinnedTest, UnalignedOwnerFundsAndCoversTheCompleteDirectReadView) {
  namespace pf = llmp::providers::fake;
  constexpr std::uint64_t bytes = 8192;
  constexpr std::uint64_t charged = bytes + en::kPleBlock - 1;
  en::RunnerMemory memory(node_, 0, 0);
  const auto before = node_.catalog().OccupancyOf(node_.domain()).Total().value();
  pf::MisalignNextPinned(charged);
  auto held = memory.PinnedAligned(bytes, en::kPleBlock);
  ASSERT_TRUE(held) << held.error();
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(held->allocation) % en::kPleBlock, 256U);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(held->data) % en::kPleBlock, 0U);
  ASSERT_NE(held->allocation, held->data);
  const auto offset = held->data - static_cast<std::byte*>(held->allocation);
  EXPECT_EQ(offset, 3840);
  EXPECT_LE(static_cast<std::uint64_t>(offset) + bytes, held->allocation_bytes);
  EXPECT_EQ(held->bytes, bytes);
  EXPECT_EQ(held->allocation_bytes, charged);
  EXPECT_EQ(memory.pinned_bytes(), charged);
  EXPECT_EQ(node_.catalog().OccupancyOf(node_.domain()).Total().value() - before, charged);
  ASSERT_EQ(memory.extents().size(), 1U);
  auto extent = node_.catalog().Describe(memory.extents().front());
  ASSERT_TRUE(extent);
  EXPECT_EQ(extent->descriptor.size.value(), charged);

  pf::FakeStorage storage(4, en::kPleBlock);
  const int fd = storage.AddFile(std::vector<std::byte>(bytes, std::byte{0x5a}));
  const en::PleTable table{.fd = fd, .rows = 80, .row_bytes = 90, .file_bytes = bytes};
  // Row 45 crosses the 4 KiB boundary, requiring both complete blocks.
  const std::array<std::int32_t, 1> rows{45};
  auto plan = en::PlanPleRows(table, rows, bytes, 1);
  ASSERT_TRUE(plan) << plan.error();
  ASSERT_EQ(plan->landing_bytes, bytes);
  EXPECT_FALSE(en::ReadPleRows(storage, fd, *plan, static_cast<std::byte*>(held->allocation)));
  ASSERT_EQ(storage.in_flight(), 0U);
  ASSERT_TRUE(en::ReadPleRows(storage, fd, *plan, held->data));
  EXPECT_EQ(held->data[0], std::byte{0x5a});
  EXPECT_EQ(held->data[bytes - 1], std::byte{0x5a});
  bool freed = false;
  pf::AfterNextPinnedFree(held->allocation, [&] { freed = true; });
  auto retired = node_.TearDown({});
  retired_ = true;
  EXPECT_TRUE(retired) << llmp::test_support::Failed(retired).value_or("");
  EXPECT_TRUE(freed);
}

TEST_F(RunnerAlignedPinnedTest, StalledInteriorReadRetainsItsRawOwnerPastTeardown) {
  namespace pf = llmp::providers::fake;
  constexpr std::uint64_t bytes = 8192;
  en::RunnerMemory memory(node_, 0, 0);
  pf::MisalignNextPinned(bytes + en::kPleBlock - 1);
  auto held = memory.PinnedAligned(bytes, en::kPleBlock);
  ASSERT_TRUE(held) << held.error();
  ASSERT_NE(held->allocation, held->data);
  std::memset(held->data, 0, bytes);
  auto storage = std::make_unique<pf::FakeStorage>(4, en::kPleBlock);
  auto* ring = storage.get();
  const int fd = ring->AddFile(std::vector<std::byte>(bytes, std::byte{0x6b}));
  ring->ScriptNext(
      {.submission = llmp::providers::Submission::kAccepted, .result = std::nullopt, .hold = true});
  ASSERT_EQ(ring->Submit({.token = 7,
                          .kind = llmp::providers::IoKind::kRead,
                          .fd = fd,
                          .offset = 0,
                          .memory = held->data,
                          .length = bytes,
                          .segments = {}}),
            llmp::providers::Submission::kAccepted);
  bool freed = false;
  pf::AfterNextPinnedFree(held->allocation, [&] { freed = true; });
  const std::array<void*, 1> raw_owner{held->allocation};
  ASSERT_TRUE(node_.RetireRing(std::move(storage), raw_owner));
  EXPECT_EQ(node_.kept_pinned(), 1U);
  auto retired = node_.TearDown({});
  retired_ = true;
  EXPECT_TRUE(retired) << llmp::test_support::Failed(retired).value_or("");
  EXPECT_FALSE(freed);
  ASSERT_TRUE(ring->Release(7));
  std::array<llmp::providers::IoCompletion, 1> done;
  ASSERT_EQ(ring->Harvest(done, false), 1U);
  EXPECT_EQ(done[0].result, bytes);
  EXPECT_EQ(held->data[bytes - 1], std::byte{0x6b});
  EXPECT_EQ(ring->in_flight(), 0U);
  // The production retention rule is process lifetime even after a late
  // completion; the test never manually frees the retained allocation.
  pf::ClearPinnedFreeHook();
}

TEST_F(RunnerAlignedPinnedTest, InvalidGeometryAndUnfundedSlackAllocateNothing) {
  en::RunnerMemory memory(node_, 0, 0);
  const auto before = node_.catalog().OccupancyOf(node_.domain()).Total().value();
  EXPECT_FALSE(memory.PinnedAligned(0, 4096));
  EXPECT_FALSE(memory.PinnedAligned(8192, 0));
  EXPECT_FALSE(memory.PinnedAligned(8192, 3));
  EXPECT_FALSE(memory.PinnedAligned(std::numeric_limits<std::uint64_t>::max(), 4096));
  EXPECT_EQ(memory.pinned_bytes(), 0U);
  EXPECT_TRUE(memory.extents().empty());
  EXPECT_EQ(node_.catalog().OccupancyOf(node_.domain()).Total().value(), before);
  // The payload alone fits; its full alignment allowance does not.
  ASSERT_TRUE(node_.Start(Bytes(before + 8192)));
  node_.Run();
  EXPECT_FALSE(memory.PinnedAligned(8192, 4096));
  EXPECT_EQ(memory.pinned_bytes(), 0U);
  EXPECT_TRUE(memory.extents().empty());
  std::uint64_t after = 0;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        after = node_.catalog().OccupancyOf(node_.domain()).Total().value();
        return {};
      },
      "aligned-pinned refusal occupancy"));
  EXPECT_EQ(after, before);
}

TEST(RunnerHostDomainPinnedTest, DiscreteGpuSeparatesHostPinnedPleBuffersFromVramCap) {
  namespace pf = llmp::providers::fake;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  pf::ConfigureFakeDevice({.capacity = Bytes(std::uint64_t{16} << 30U),
                           .unified = false,
                           .free = Bytes(std::uint64_t{15} << 30U)});
  struct Restore {
    ~Restore() { pf::ConfigureFakeDevice({}); }
  } restore;

  en::PagedNode node({.compute_streams = 1, .slots = 2, .slot_bytes = 2 * kMiB});
  ASSERT_TRUE(node.Open());
  EXPECT_FALSE(node.unified_memory());
  EXPECT_NE(node.host_domain(), node.domain());

  const std::uint64_t before_vram = node.catalog().OccupancyOf(node.domain()).Total().value();
  const std::uint64_t before_host = node.catalog().OccupancyOf(node.host_domain()).Total().value();
  EXPECT_EQ(before_host, 0U);

  // Tight discrete-VRAM startup cap: only 8 MiB above initial node occupancy.
  const std::uint64_t vram_cap = before_vram + 8 * kMiB;
  en::RunnerMemory memory(node, 0, 0);

  // Allocate 16 MiB PLE landing + 1 MiB source table in host-pinned RAM
  // (larger than the 8 MiB discrete-VRAM startup cap headroom).
  auto landing = memory.PinnedAligned(16 * kMiB, en::kPleBlock, /*host_domain=*/true);
  ASSERT_TRUE(landing) << landing.error();
  auto sources = memory.Pinned(1 * kMiB, nullptr, /*host_domain=*/true);
  ASSERT_TRUE(sources) << sources.error();

  // Discrete VRAM domain occupancy must be unchanged; host domain tracks both.
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), before_vram);
  EXPECT_EQ(node.catalog().OccupancyOf(node.host_domain()).Total().value(),
            landing->allocation_bytes + 1 * kMiB);
  EXPECT_TRUE(memory.extents().empty());

  // ExecutionMetadataAllowance growth under the discrete-VRAM startup cap still
  // succeeds because host-pinned PLE buffers did not consume VRAM cap.
  const std::uint64_t init_bytes = 2 * kMiB;
  auto allowance = en::ExecutionMetadataAllowance::AdmitWithin(
      node.catalog(), node.domain(), init_bytes, vram_cap, std::uint64_t{64} << 30U,
      std::uint64_t{1} << 30U);
  ASSERT_TRUE(allowance) << allowance.error();
  auto grown = allowance.value()->ChargeOrGrow(node.catalog(), node.domain(), 2 * kMiB, vram_cap,
                                               std::uint64_t{64} << 30U, std::uint64_t{1} << 30U);
  EXPECT_TRUE(grown) << grown.error();
  allowance->reset();

  ASSERT_TRUE(node.Start(Bytes(vram_cap + 16 * kMiB)));
  node.Run();
  EXPECT_TRUE(memory.Retire());
  std::uint64_t after_host = 1;
  ASSERT_TRUE(node.Call(
      [&]() -> en::Status {
        after_host = node.catalog().OccupancyOf(node.host_domain()).Total().value();
        return {};
      },
      "checking retired host-domain occupancy"));
  EXPECT_EQ(after_host, 0U);
  EXPECT_TRUE(node.TearDown({}));
}

TEST(RunnerHostDomainPinnedTest, UnifiedMemoryChargesHostPinnedPleBuffersToSharedDomain) {
  namespace pf = llmp::providers::fake;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  pf::ConfigureFakeDevice({.capacity = Bytes(std::uint64_t{128} << 30U), .unified = true});
  struct Restore {
    ~Restore() { pf::ConfigureFakeDevice({}); }
  } restore;

  en::PagedNode node({.compute_streams = 1, .slots = 2, .slot_bytes = 2 * kMiB});
  ASSERT_TRUE(node.Open());
  EXPECT_TRUE(node.unified_memory());
  EXPECT_EQ(node.host_domain(), node.domain());

  const std::uint64_t before = node.catalog().OccupancyOf(node.domain()).Total().value();
  const std::uint64_t shared_cap = before + 8 * kMiB;
  en::RunnerMemory memory(node, 0, 0);

  auto landing = memory.PinnedAligned(16 * kMiB, en::kPleBlock, /*host_domain=*/true);
  ASSERT_TRUE(landing) << landing.error();

  // On unified memory (GB10 Spark), host-pinned PLE buffers DO charge against
  // the single shared domain and are part of the runner's closure.
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(),
            before + landing->allocation_bytes);
  EXPECT_EQ(memory.extents().size(), 1U);

  // Admission against the shared 8 MiB headroom cap is rejected because the
  // 16 MiB PLE landing consumed the shared budget.
  auto refused = en::ExecutionMetadataAllowance::AdmitWithin(
      node.catalog(), node.domain(), 2 * kMiB, shared_cap, std::uint64_t{64} << 30U,
      std::uint64_t{1} << 30U);
  EXPECT_FALSE(refused);
  EXPECT_TRUE(node.TearDown({}));
}

// The target: 4 KiB a position (tensor 0: 512 positions an extent, two
// extents) and 4 KiB of fixed state (tensor 1, a third extent).
std::vector<en::StageState> Stages() {
  using C = md::StateTensorContract;
  const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
      {0,
       {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096},
                    C{.name = "state",
                      .kind = md::StateKind::kRecurrent,
                      .encoding = md::Encoding::kF32,
                      .cell_bytes = 4096,
                      .cells = md::CellRule::kFixed,
                      .fixed_cells = 1,
                      .rollback = md::Rollback::kSnapshot}}}}};
  return {{.name = "target", .layout = md::Layout(layers, kContext, 256).value()}};
}

pl::Segment Seg(std::uint8_t slot, std::uint32_t past, std::uint32_t rows, std::uint32_t outputs,
                std::uint32_t align = 256) {
  const auto cells = static_cast<std::uint32_t>(
      std::min<std::uint64_t>((std::uint64_t{past} + rows + align - 1) / align * align, kContext));
  return {.slot = slot,
          .rows = rows,
          .past = past,
          .read_cells = cells,
          .outputs = outputs,
          .group = 0,
          .want_head = outputs != 0,
          .greedy = false};
}

pl::StepShape Shape(pl::Phase phase, std::vector<pl::Segment> segments, std::uint32_t align = 256) {
  return {.stage = 0,
          .phase = phase,
          .segments = std::move(segments),
          .row_invariant = false,
          .read_align = align};
}

std::vector<std::int32_t> Tokens(std::uint32_t n, std::int32_t from) {
  std::vector<std::int32_t> out(n);
  std::iota(out.begin(), out.end(), from);
  return out;
}

std::uint64_t Hash(std::span<const std::int32_t> tokens) {
  std::uint64_t h = 0;
  for (const std::int32_t t : tokens) h = ts::FakeHash(h, t);
  return h;
}

std::vector<ts::FakeRow> Rows(std::span<const std::byte> bytes) {
  std::vector<ts::FakeRow> rows(bytes.size() / sizeof(ts::FakeRow));
  if (!rows.empty()) std::memcpy(rows.data(), bytes.data(), rows.size() * sizeof(ts::FakeRow));
  return rows;
}

// A launch that logs what it destroys, around RecordingLaunch.
class LoggedLaunch final : public kn::StepLaunch {
 public:
  explicit LoggedLaunch(std::vector<std::string>* log) : log_(log) {}
  ~LoggedLaunch() override { log_->push_back("launch"); }
  std::expected<std::unique_ptr<kn::Recorded>, kn::StepFailure> Capture(
      llmp::providers::NativeStream stream, const Body& body) override {
    auto inner = inner_.Capture(stream, body);
    if (!inner) return std::unexpected(inner.error());
    return std::make_unique<Logged>(this, std::move(*inner), log_);
  }
  std::expected<void, kn::StepFailure> Launch(llmp::providers::NativeStream stream,
                                              const kn::Recorded& recorded) override {
    if (recorded.owner() != this) {
      return std::unexpected(kn::StepFailure{.error = kn::StepError::kRejected, .detail = "?"});
    }
    return inner_.Launch(stream, *static_cast<const Logged&>(recorded).inner);
  }

 private:
  struct Logged final : kn::Recorded {
    Logged(const kn::StepLaunch* owner, std::unique_ptr<kn::Recorded> recorded,
           std::vector<std::string>* log)
        : kn::Recorded(owner), inner(std::move(recorded)), log(log) {}
    ~Logged() override { log->push_back("recording"); }
    std::size_t nodes() const override { return 1; }
    double capture_seconds() const override { return inner->capture_seconds(); }
    double instantiate_seconds() const override { return inner->instantiate_seconds(); }
    std::unique_ptr<kn::Recorded> inner;
    std::vector<std::string>* log;
  };
  kn::RecordingLaunch inner_;
  std::vector<std::string>* log_;
};

class ModelRunnerTest : public ::testing::Test {
 protected:
  en::PagedNode node_{
      en::NodeSettings{.compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent}};
  std::unique_ptr<en::ModelRunner> runner_;
  ts::FakeStepSource* source_ = nullptr;
  std::vector<std::string> log_;
  std::uint64_t fixed_ = 0;

  virtual std::vector<en::StageState> StateStages() const { return Stages(); }
  virtual ts::FakeSourceOptions SourceOptions() {
    ts::FakeSourceOptions o;
    for (const en::StageState& s : StateStages()) o.layouts.push_back(s.layout);
    return o;
  }
  virtual std::vector<pl::StepShape> SetupShapes() {
    return {Shape(pl::Phase::kPrefill, {Seg(0, kContext - 512, 512, 512)}),
            Shape(pl::Phase::kDecode, {Seg(0, 0, 4, 4), Seg(1, 0, 4, 4), Seg(2, 0, 4, 4)}, 2048),
            Shape(pl::Phase::kPrefill, {Seg(0, 0, 512, 1), Seg(1, 0, 512, 1)})};
  }
  virtual std::uint64_t BudgetExtents() const { return 64; }
  // Extents of each workspace region past this runner's need (another
  // model's larger need on a shared node).
  virtual std::uint64_t WorkspaceExtra() const { return 0; }
  virtual std::uint64_t WorkspaceCapacity() const { return 0; }
  virtual bool PageableWorkspace() const { return false; }
  // The runner draws on a workspace of its own (MapModelWorkspace), not
  // the shared one.
  virtual bool OwnWorkspace() const { return false; }
  virtual void Configure(en::RunnerConfig& /*config*/) {}
  std::uint64_t launched_pool_ = 0;  // what the runner gave its launch
  std::uint64_t launched_base_ = 0;

  void SetUp() override {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    std::filesystem::create_directories(scratch);
    ASSERT_TRUE(node_.Open());
    fixed_ = node_.catalog().OccupancyOf(node_.domain()).Total().value();
    auto source = std::make_unique<ts::FakeStepSource>(SourceOptions());
    source_ = source.get();
    en::RunnerConfig config;
    config.slots = {.model = "Fake",
                    .slots = kSlots,
                    .stages = StateStages(),
                    .spec = {},
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    config.setup_shapes = SetupShapes();
    config.launch = [this](llmp::providers::AddressRange pool)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      launched_pool_ = pool.size.value();
      launched_base_ = pool.base;
      return std::make_unique<LoggedLaunch>(&log_);
    };
    Configure(config);
    auto runner = en::ModelRunner::Create(node_, std::move(config), std::move(source), 0, 0);
    ASSERT_TRUE(runner.has_value()) << runner.error();
    runner_ = std::move(*runner);
    // Out of order: refused.
    EXPECT_FALSE(runner_->Register());
    EXPECT_FALSE(runner_->Bind());
    auto set = runner_->Setup();
    ASSERT_TRUE(set) << llmp::test_support::Failed(set).value_or("");
    EXPECT_FALSE(runner_->Setup());
    EXPECT_FALSE(runner_->Bind());
    const std::uint64_t activations = runner_->activations_needed() + (WorkspaceExtra() * kExtent);
    const std::uint64_t pool =
        std::max(runner_->pool_needed(), kExtent) + (WorkspaceExtra() * kExtent);
    ASSERT_TRUE(OwnWorkspace() ? node_.MapModelWorkspace(0, activations, pool, WorkspaceCapacity(),
                                                         PageableWorkspace())
                               : node_.MapWorkspace(activations, pool, WorkspaceCapacity(),
                                                    PageableWorkspace()));
    auto started = node_.Start(Bytes(fixed_ + (BudgetExtents() * kExtent)));
    ASSERT_TRUE(started) << llmp::test_support::Failed(started).value_or("");
    auto registered = runner_->Register();
    ASSERT_TRUE(registered) << llmp::test_support::Failed(registered).value_or("");
    node_.Run();
    auto bound = runner_->Bind();
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound).value_or("");
    auto selected = runner_->slots().SelectSlots(std::vector<std::uint32_t>{0, 1, 2});
    ASSERT_TRUE(selected) << llmp::test_support::Failed(selected).value_or("");
    // Several active slots step under one held request (request_cohort.h).
    ASSERT_TRUE(node_.BeginRequest(0, runner_->slots().execution(), "test request"));
  }
  void TearDown() override {
    if (runner_ == nullptr) return;
    if (node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
    std::array<en::PagedModel*, 1> models = {runner_.get()};
    auto closed = node_.TearDown(models);
    EXPECT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
  }

  std::expected<en::StepReport, en::StepRefusal> Run(const pl::StepShape& shape,
                                                     std::vector<std::vector<std::int32_t>> tokens,
                                                     en::StepAhead ahead = {}) {
    tokens_ = std::move(tokens);
    std::vector<en::SegmentWork> work;
    for (const auto& t : tokens_) work.push_back({.tokens = t, .bytes = {}});
    const en::StepRequest request{
        .shape = shape, .work = work, .step_bytes = {}, .advance = true, .ahead = std::move(ahead)};
    return runner_->RunStep(request);
  }
  // A slot's cells [0, n), read back, each checked for its position.
  std::vector<ts::FakeCell> Cells(std::uint32_t slot, std::uint32_t n) {
    const auto& layout = runner_->slots().layout(0);
    const std::uint64_t cell = layout.items[0].contract.cell_bytes;
    std::vector<en::LiveState::Range> ranges = {
        {.region = 0, .offset = layout.items[0].offset, .bytes = std::uint64_t{n} * cell}};
    std::vector<llmp::catalog::ExtentId> staging;
    auto host = node_.Pinned((((n * cell) + kExtent - 1) / kExtent) * kExtent, 0, staging);
    EXPECT_TRUE(host.has_value());
    if (!host) return {};
    auto copied = runner_->slots().CopyState(slot, *host, ranges, true);
    EXPECT_TRUE(copied) << llmp::test_support::Failed(copied).value_or("");
    std::vector<ts::FakeCell> cells(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      std::memcpy(&cells[i], static_cast<const std::byte*>(*host) + (std::uint64_t{i} * cell),
                  sizeof(ts::FakeCell));
    }
    (void)node_.FreePinned(*host);
    return cells;
  }
  void ExpectPrompt(std::uint32_t slot, std::span<const std::int32_t> tokens) {
    const auto cells = Cells(slot, static_cast<std::uint32_t>(tokens.size()));
    for (std::size_t i = 0; i < cells.size(); ++i) {
      EXPECT_EQ(cells[i].magic, ts::kFakeMagic) << "slot " << slot << " position " << i;
      EXPECT_EQ(cells[i].slot, static_cast<std::int32_t>(slot));
      EXPECT_EQ(cells[i].position, static_cast<std::int32_t>(i));
      EXPECT_EQ(cells[i].token, tokens[i]);
    }
  }
  // Pinned memory leaving `room` extents of the budget free.
  void Leave(std::uint64_t room) {
    auto free = node_.FreeBytes();
    ASSERT_TRUE(free.has_value());
    ASSERT_GT(*free / kExtent, room);
    std::vector<llmp::catalog::ExtentId> staging;
    auto taken = node_.Pinned(((*free / kExtent) - room) * kExtent, 0, staging);
    ASSERT_TRUE(taken.has_value()) << taken.error();
  }

  std::vector<std::vector<std::int32_t>> tokens_;
};

class CompilerTransferTest : public ModelRunnerTest {
 protected:
  std::shared_ptr<en::SharedCompilerAllowance> compiler_;
  std::uint64_t compiler_bytes_ = 0;
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    compiler_ = std::make_shared<en::SharedCompilerAllowance>();
    constexpr std::uint64_t bytes = 1U << 20;
    const auto paid = compiler_->Reserve(node_.catalog(), node_.domain(), bytes, fixed_ + 4 * bytes,
                                         2 * bytes, bytes);
    EXPECT_TRUE(paid);
    compiler_bytes_ = bytes - en::ExecutionMetadataAllowance::OverheadBytes();
    options.construction_owner = [this]() -> std::shared_ptr<void> {
      auto use = compiler_->Acquire(compiler_bytes_);
      EXPECT_TRUE(use);
      if (!use) return {};
      return std::make_shared<en::SharedCompilerAllowance::Use>(std::move(*use));
    };
    return options;
  }
};

TEST_F(CompilerTransferTest, MeasurementAndInstalledPlanReturnTheSharedCompilerCharge) {
  // Every setup measurement destroyed its program. A cached executable then
  // returns construction payment only after its required PlanAccount charge.
  EXPECT_TRUE(compiler_->Acquire(compiler_bytes_));
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{7}});
  ASSERT_TRUE(ran) << ran.error().what;
  EXPECT_EQ(runner_->plans().size(), 1U);
  EXPECT_GT(runner_->plans().host_bytes(), 0U);
  EXPECT_TRUE(compiler_->Acquire(compiler_bytes_));
}

TEST_F(CompilerTransferTest, TwoPaidFuturesReleaseCompilerBeforeTheNextBuild) {
  const auto before = source_->built().size();
  en::StepAhead ahead;
  std::array<std::optional<pl::StepShape>, 2> predictions{};
  // Different read classes make both keys distinct from the current256-cell
  // decode and from each other; changing only runtime past is insufficient.
  predictions[0] = Shape(pl::Phase::kDecode, {Seg(1, 256, 1, 1)});
  predictions[1] = Shape(pl::Phase::kDecode, {Seg(2, 512, 1, 1)});
  ahead.build = 2;
  auto paid_prediction =
      runner_->Predict(predictions, ahead.build, ahead.capture_ahead, ahead.prepare);
  ASSERT_TRUE(paid_prediction) << ts::Failed(paid_prediction).value_or("");
  ahead = std::move(*paid_prediction);
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{7}}, ahead);
  ASSERT_TRUE(ran) << ran.error().what;
  EXPECT_EQ(ran->built_ahead, 2U);
  EXPECT_EQ(runner_->lookahead_stats().attempted, 2U);
  EXPECT_EQ(runner_->lookahead_stats().refused, 0U);
  ASSERT_EQ(source_->built().size(), before + 3);
  EXPECT_EQ(source_->built()[before + 1].shape.segments.front().read_cells, 512U);
  EXPECT_EQ(source_->built()[before + 2].shape.segments.front().read_cells, 768U);
  EXPECT_FALSE(source_->built()[before + 1].measuring);
  EXPECT_FALSE(source_->built()[before + 2].measuring);
  EXPECT_EQ(runner_->plans().size(), 3U);
  EXPECT_GE(runner_->plans().host_bytes(), 3 * runner_->single_plan_floor_bytes());
  std::vector<const kn::StepProgram*> programs;
  runner_->plans().ForEach([&](const auto& entry) {
    EXPECT_GT(entry.host_bytes, 0U);
    programs.push_back(entry.planned->program.get());
  });
  ASSERT_EQ(programs.size(), 3U);
  EXPECT_NE(programs[0], programs[1]);
  EXPECT_NE(programs[0], programs[2]);
  EXPECT_NE(programs[1], programs[2]);
  // Both funded futures retain different programs while the one compiler
  // allowance is entirely available again. The second Build also required it.
  EXPECT_TRUE(compiler_->Acquire(compiler_bytes_));
}

class LabelSelectionTest : public ModelRunnerTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.head_rows = 8;
    options.head_supports_label_gather = true;
    return options;
  }
};

TEST_F(LabelSelectionTest, OrdinarySegmentsRejectMismatchedAndOutOfRangeLabels) {
  auto shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 1, 1), Seg(1, 0, 1, 1)});
  for (auto& segment : shape.segments) segment.label_count = 2;
  const std::array<std::int32_t, 1> tokens{1};
  const std::array<std::int32_t, 2> labels{0, 7};
  auto other = labels;
  std::array<en::SegmentWork, 2> work{
      {{.tokens = tokens, .label_ids = labels}, {.tokens = tokens, .label_ids = other}}};
  const auto permit = [&](std::uint32_t slot, std::uint32_t count) {
    return en::WaveComposer::Authorize(
        *runner_, {.slot = slot, .phase = pl::Phase::kPrefill, .label_count = count});
  };
  std::array permits{permit(0, 1), permit(1, 2)};
  const auto refused = [&](std::string_view reason) {
    auto result =
        runner_->RunStep({.shape = shape, .work = work, .ahead = {}, .authorization = permits});
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().what, reason);
  };
  refused("step differs from its exact execution permit");
  permits[0] = permit(0, 2);
  other = {7, 0};
  refused("joined segments require identical label IDs and counts");
  work[1].label_ids = std::span(other).first(1);
  refused("joined segments require identical label IDs and counts");
  work[0].label_ids = work[1].label_ids = other;
  for (const auto invalid : {-1, 8}) {
    other[1] = invalid;
    refused("label_id is out of vocabulary range");
  }
}

TEST_F(ModelRunnerTest, MeasuresTheWidestShapesAtSetup) {
  // The widest shape's inputs and outputs, a quarter's margin, and the
  // working-set plan floor summing setup shapes' host bytes + expected graph bytes.
  EXPECT_GE(runner_->activations_needed(), kExtent);
  EXPECT_EQ(runner_->single_plan_floor_bytes(), 4096U);
  EXPECT_EQ(runner_->plan_floor_bytes(), runner_->working_set_plan_bytes());
  EXPECT_GE(runner_->working_set_plan_bytes(), 3U * 4096U);
  EXPECT_GT(runner_->host_input_bytes(), 0U);
  ASSERT_EQ(source_->built().size(), 3U);
  for (const auto& built : source_->built()) EXPECT_TRUE(built.measuring);
  EXPECT_NE(runner_->report_json().find(
                std::format(R"("plan_floor":{})", runner_->working_set_plan_bytes())),
            std::string::npos);
}

TEST_F(ModelRunnerTest, MeasuresWithRunningActivationFloorAndRefusesToBindMeasurement) {
  ASSERT_EQ(source_->built().size(), 3U);
  EXPECT_EQ(source_->built()[0].measuring_activation_floor, 0U);
  EXPECT_GT(source_->built()[1].measuring_activation_floor, 0U);
  EXPECT_GT(source_->built()[2].measuring_activation_floor, 0U);

  kn::Addresses measuring_addr;
  measuring_addr.measuring_activation_floor = 4096;
  measuring_addr.state = [](const ir::StateRef&) { return 0x1000ULL; };
  measuring_addr.save = [](std::uint16_t, std::uint16_t, std::string_view, std::uint8_t) {
    return 0x2000ULL;
  };
  auto measuring_prog = source_->Build(source_->built()[0].shape, measuring_addr);
  ASSERT_TRUE(measuring_prog);
  auto launch = std::make_unique<LoggedLaunch>(&log_);
  auto bound = (**measuring_prog).Bind(*launch);
  EXPECT_FALSE(bound);
  EXPECT_NE(bound.error().detail.find("measurement"), std::string::npos);
}

// On a node whose workspace another model sized larger, the runner names
// only its own prefix of each region (at least one extent): its closures,
// its steps' activation bound and its launch's pool; and its steps still run.
class WorkspacePrefixTest : public ModelRunnerTest {
 protected:
  std::uint64_t WorkspaceExtra() const override { return 3; }
};

TEST_F(WorkspacePrefixTest, TheRunnerNamesOnlyItsOwnPrefixOfTheSharedWorkspace) {
  const std::uint64_t activations = std::max(runner_->activations_needed(), kExtent);
  const std::uint64_t pool = std::max(runner_->pool_needed(), kExtent);
  EXPECT_EQ(runner_->activation_bytes(), activations);
  EXPECT_EQ(runner_->pool_bytes(), pool);
  EXPECT_EQ(node_.activations().bytes, activations + (3 * kExtent));
  EXPECT_EQ(node_.pool().bytes, pool + (3 * kExtent));
  EXPECT_EQ(launched_pool_, pool);
  const auto named = [&](const en::Mapped& mapped) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < mapped.extents.size(); ++i) {
      const bool in =
          std::ranges::any_of(runner_->slots().everything().extents,
                              [&](const auto& e) { return e.first == mapped.extents[i]; });
      if (in) {
        EXPECT_EQ(i, count) << "a prefix, in order";
        ++count;
      }
    }
    return count;
  };
  EXPECT_EQ(named(node_.activations()), activations / kExtent);
  EXPECT_EQ(named(node_.pool()), pool / kExtent);
  const auto tokens = Tokens(100, 7);
  auto ran = Run(Shape(pl::Phase::kPrefill, {Seg(0, 0, 100, 1)}), {tokens});
  ASSERT_TRUE(ran.has_value()) << ran.error().what;
  ExpectPrompt(0, tokens);
}

// A runner given a workspace of its own (M6, D-144) addresses, leases,
// launches over and grows that one; the shared workspace stays unmapped.
class OwnWorkspaceTest : public ModelRunnerTest {
 protected:
  bool OwnWorkspace() const override { return true; }
  bool PageableWorkspace() const override { return true; }
  std::uint64_t WorkspaceCapacity() const override { return 8 * kExtent; }
};

TEST_F(OwnWorkspaceTest, TheRunnerDrawsOnlyOnItsOwnWorkspace) {
  ASSERT_TRUE(node_.has_model_workspace(0));
  EXPECT_FALSE(node_.activations().reservation.valid());
  EXPECT_FALSE(node_.pool().reservation.valid());
  EXPECT_EQ(launched_base_, node_.pool(0).base);
  EXPECT_EQ(launched_pool_, runner_->pool_bytes());
  const auto named = [&](const en::Mapped& mapped) {
    return std::ranges::count_if(mapped.extents, [&](llmp::catalog::ExtentId extent) {
      return std::ranges::any_of(runner_->slots().execution().extents,
                                 [&](const auto& e) { return e.first == extent; });
    });
  };
  EXPECT_EQ(static_cast<std::uint64_t>(named(node_.activations(0))) * kExtent,
            runner_->activation_bytes());
  EXPECT_EQ(static_cast<std::uint64_t>(named(node_.pool(0))) * kExtent, runner_->pool_bytes());
  const auto tokens = Tokens(16, 7);
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 0, 16, 1)}), {tokens}));
  ExpectPrompt(0, tokens);
  // A wider step grows its own workspace in place.
  const auto base = node_.activations(0).base;
  const auto before = runner_->activation_bytes();
  source_->options().extra_activation_bytes = 2 * kExtent;
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(0, 16, 1, 1)}), {Tokens(1, 29)}));
  EXPECT_GT(runner_->activation_bytes(), before);
  EXPECT_EQ(node_.activations(0).bytes, runner_->activation_bytes());
  EXPECT_EQ(node_.activations(0).base, base);
  EXPECT_FALSE(node_.activations().reservation.valid());
}

// A workspace of its own mapped under a bound runner: its plans, closures
// and launch name the shared one, so no new plan is built over the other.
TEST_F(ModelRunnerTest, NeverPlansOverAWorkspaceMappedAfterBind) {
  const auto tokens = Tokens(16, 7);
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 0, 16, 1)}), {tokens}));
  ASSERT_TRUE(node_.MapModelWorkspace(0, kExtent, kExtent, 8 * kExtent, PageableWorkspace()));
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 16, 1, 1)}), {Tokens(1, 29)});
  ASSERT_FALSE(ran.has_value());
  EXPECT_NE(ran.error().what.find("workspace changed"), std::string::npos) << ran.error().what;
  ASSERT_TRUE(node_.ReleaseModelWorkspace(0));
}

class ExactWorkspaceTest : public ModelRunnerTest, public ::testing::WithParamInterface<bool> {
 protected:
  std::uint64_t WorkspaceCapacity() const override { return 8 * kExtent; }
  bool PageableWorkspace() const override { return true; }
  void SetUp() override {
    ModelRunnerTest::SetUp();
    if (HasFatalFailure() || GetParam()) return;
    ASSERT_TRUE(node_.EndRequest(0));
    ASSERT_TRUE(runner_->slots().SelectSlots(std::array<std::uint32_t, 1>{0}));
  }
};
INSTANTIATE_TEST_SUITE_P(HeldModes, ExactWorkspaceTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Held" : "NoHeld";
                         });

TEST_P(ExactWorkspaceTest, SelectedShapeGrowsPaidPrefixBeforeStateAndPreservesCachedPlaces) {
  const auto prompt = Tokens(16, 7);
  const auto prompt_shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 16, 1)});
  ASSERT_TRUE(Run(prompt_shape, {prompt}));
  const auto base = node_.activations().base;
  const auto before = runner_->activation_bytes();
  const auto pool = runner_->pool_bytes();
  const auto positions = runner_->slots().positions(0);
  const auto queued = source_->queued();
  source_->options().extra_activation_bytes = 2 * kExtent;
  const auto decode = Shape(pl::Phase::kDecode, {Seg(0, positions, 1, 1)});
  auto prepared = runner_->PrepareStep(decode);
  ASSERT_TRUE(prepared) << prepared.error();
  EXPECT_GT(runner_->activation_bytes(), before);
  EXPECT_EQ(node_.activations().base, base);
  EXPECT_EQ(runner_->pool_bytes(), pool);
  EXPECT_EQ(launched_pool_, pool);
  EXPECT_EQ(runner_->slots().positions(0), positions);
  EXPECT_EQ(source_->queued(), queued);
  EXPECT_EQ(node_.InRequest(0), GetParam());
  EXPECT_FALSE(runner_->slots().faulted());
  for (std::size_t i = 0; i < runner_->activation_bytes() / kExtent; ++i) {
    const auto extent = node_.activations().extents.at(i);
    EXPECT_TRUE(std::ranges::any_of(runner_->slots().execution().extents,
                                    [&](const auto& e) { return e.first == extent; }));
  }
  const auto builds = source_->built().size();
  ASSERT_TRUE(runner_->PrepareStep(decode));
  EXPECT_EQ(source_->built().size(), builds);
  ASSERT_TRUE(Run(decode, {Tokens(1, 29)}));
  EXPECT_EQ(runner_->slots().positions(0), positions + 1);
  // The previously installed prompt still names the same activation places.
  ASSERT_TRUE(runner_->slots().Clear(0));
  ASSERT_TRUE(Run(prompt_shape, {prompt}));
  EXPECT_EQ(source_->built().size(), builds);
  ExpectPrompt(0, prompt);
}

TEST_P(ExactWorkspaceTest, CapacityRefusalPreservesOldLeaseStateAndCachedPlan) {
  const auto prompt = Tokens(16, 7);
  const auto shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 16, 1)});
  ASSERT_TRUE(Run(shape, {prompt}));
  const auto old_closure = runner_->slots().execution().extents;
  const auto old_bytes = runner_->activation_bytes();
  const auto queued = source_->queued();
  auto free = node_.FreeBytes();
  ASSERT_TRUE(free);
  ASSERT_GT(*free, kExtent);
  // ChargeHost may consume only the existing prepaid host floor. Use a
  // real pinned allocation so exactly one physical extent remains free.
  const auto occupied = ((*free / kExtent) - 1) * kExtent;
  std::vector<llmp::catalog::ExtentId> pressure_extents;
  auto pressure = node_.Pinned(occupied, 0, pressure_extents);
  ASSERT_TRUE(pressure) << pressure.error();
  source_->options().extra_activation_bytes = 2 * kExtent;
  const auto decode = Shape(pl::Phase::kDecode, {Seg(0, 16, 1, 1)});
  EXPECT_FALSE(runner_->PrepareStep(decode));
  EXPECT_EQ(runner_->activation_bytes(), old_bytes);
  EXPECT_EQ(runner_->slots().execution().extents, old_closure);
  EXPECT_EQ(runner_->slots().positions(0), 16U);
  EXPECT_EQ(source_->queued(), queued);
  EXPECT_EQ(node_.InRequest(0), GetParam());
  EXPECT_FALSE(runner_->slots().faulted());
  ASSERT_TRUE(node_.FreePinned(*pressure));
  source_->options().extra_activation_bytes = 0;
  ASSERT_TRUE(runner_->slots().Clear(0));
  ASSERT_TRUE(Run(shape, {prompt}));
  ExpectPrompt(0, prompt);
}

TEST_P(ExactWorkspaceTest, PoolAndStagingGrowthRefuseBeforeActivationOrStateMutation) {
  const auto before = runner_->activation_bytes();
  const auto closure = runner_->slots().execution().extents;
  const auto queued = source_->queued();
  const auto shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 16, 1)});
  source_->options().pool_bytes = runner_->pool_bytes() + 1;
  EXPECT_FALSE(runner_->PrepareStep(shape));
  source_->options().pool_bytes = 0;
  source_->options().extra_inputs = [](const pl::StepShape&) {
    return std::vector<kn::InputSlot>{{.bytes = 1U << 20, .kind = kn::InputKind::kStepBytes}};
  };
  EXPECT_FALSE(runner_->PrepareStep(shape));
  EXPECT_EQ(runner_->activation_bytes(), before);
  EXPECT_EQ(runner_->slots().execution().extents, closure);
  EXPECT_EQ(runner_->slots().positions(0), 0U);
  EXPECT_EQ(source_->queued(), queued);
  EXPECT_FALSE(runner_->slots().faulted());
}

class LaunchReserveTest : public ModelRunnerTest {
 protected:
  static constexpr std::uint64_t kOrdinary = 3U << 20, kLaneTail = 4U << 20;
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.pool_bytes = kOrdinary;
    return options;
  }
  void Configure(en::RunnerConfig& config) override {
    config.size_lanes =
        [this](std::uint64_t per_lane) -> std::expected<std::uint64_t, std::string> {
      sized_.push_back(per_lane);
      return kLaneTail;
    };
  }
  std::vector<std::uint64_t> sized_;
};
TEST_F(LaunchReserveTest, AddsImmutableLaneTailOnceOutsideTheOrdinaryScratchMargin) {
  constexpr auto expected =
      ((kOrdinary + kOrdinary / 4 + kLaneTail + kExtent - 1) / kExtent) * kExtent;
  EXPECT_EQ(runner_->pool_needed(), expected);
  EXPECT_EQ(launched_pool_, expected);
  EXPECT_GE(launched_pool_ - kLaneTail, kOrdinary);
  EXPECT_EQ(runner_->pool_bytes(), expected);
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{17}}));
  EXPECT_EQ(runner_->pool_needed(), expected);
  // Setup sized the lanes once, from what its steps measured (none here).
  EXPECT_EQ(sized_, std::vector<std::uint64_t>{0});
}

// The lanes are sized from the widest lane scratch the setup measured, with
// the pool's quarter margin (D-102: the real need, no constant); a later
// step needing more is refused before it binds, not run on short lanes.
class LaneSizingTest : public ModelRunnerTest {
 protected:
  static constexpr std::uint64_t kWide = 5000;  // a setup verify's lane need
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.lane_bytes = [this](const pl::StepShape& shape) -> std::uint64_t {
      return shape.rows() > rows_ ? kWide * 4 : shape.rows() > 1 ? kWide : 100;
    };
    return options;
  }
  void Configure(en::RunnerConfig& config) override {
    config.size_lanes =
        [this](std::uint64_t per_lane) -> std::expected<std::uint64_t, std::string> {
      sized_.push_back(per_lane);
      return per_lane * 4;
    };
  }
  std::uint32_t rows_ = UINT32_MAX;
  std::vector<std::uint64_t> sized_;
};
TEST_F(LaneSizingTest, SizesLanesFromTheWidestMeasuredNeed) {
  ASSERT_EQ(sized_.size(), 1U);
  const std::uint64_t each = ((kWide + kWide / 4) + 255) / 256 * 256;
  EXPECT_EQ(sized_.front(), each);
  const auto extent_rounded = [](std::uint64_t v) { return (v + kExtent - 1) / kExtent * kExtent; };
  EXPECT_EQ(launched_pool_, extent_rounded(4 * each));
  EXPECT_NE(runner_->report_json().find(
                std::format(R"("lane_scratch":{},"lane_reserve":{})", each, 4 * each)),
            std::string::npos);
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{17}}));
  // A shape past what setup measured needs more than the lanes hold.
  rows_ = 1;
  const auto wider = runner_->PrepareStep(Shape(pl::Phase::kPrefill, {Seg(0, 1, 3, 1)}));
  ASSERT_FALSE(wider);
  EXPECT_NE(wider.error().find("lane scratch"), std::string::npos) << wider.error();
}

// Regression test for multi-row MoE decode/verify (e.g. Gemma 4 26B-A4B):
// small-batch lane-safe kernels (rows <= 8) scale lane_scratch linearly with
// rows (4752 * rows), while larger verify (rows = 16) and prefill (rows = 32)
// shapes switch to lane-0 GEMM/MMQ kernels with zero lane scratch. Setup must
// probe the non-monotonic small-batch regime so multi-row decode/verify never
// exceeds the immutable launch lane size.
class NonMonotonicLaneSizingTest : public ModelRunnerTest {
 protected:
  static constexpr std::uint64_t kPerRow = 4752;
  std::vector<en::StageState> StateStages() const override {
    const std::array<std::pair<std::uint32_t, md::StateContract>, 1> layers{
        {{0, {.tensors = {{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096}}}}}};
    return {{.name = "target", .layout = md::Layout(layers, kContext, 512).value()}};
  }
  std::vector<pl::StepShape> SetupShapes() override {
    return {
        Shape(pl::Phase::kPrefill, {Seg(0, 0, 32, 1)}),
        Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}),
        Shape(pl::Phase::kVerify, {Seg(0, 0, 16, 16)}),
    };
  }
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.lane_bytes = [](const pl::StepShape& shape) -> std::uint64_t {
      if (shape.phase == pl::Phase::kPrefill) return 0;
      const std::uint64_t r = shape.rows();
      return (r >= 1 && r <= 8) ? (kPerRow * r) : 0;
    };
    return options;
  }
  void Configure(en::RunnerConfig& config) override {
    config.max_verify_rows = 16;
    config.size_lanes =
        [this](std::uint64_t per_lane) -> std::expected<std::uint64_t, std::string> {
      sized_.push_back(per_lane);
      return per_lane * 2;
    };
  }
  std::vector<std::uint64_t> sized_;
};
TEST_F(NonMonotonicLaneSizingTest, CoversSmallBatchLaneScratchPeak) {
  ASSERT_EQ(sized_.size(), 1U);
  const std::uint64_t peak = kPerRow * 8U;
  const std::uint64_t expected_lane = ((peak + (peak / 4)) + 255) / 256 * 256;
  EXPECT_EQ(sized_.front(), expected_lane);
  for (const std::uint32_t rows : {2U, 3U, 4U, 8U}) {
    auto step = runner_->PrepareStep(Shape(pl::Phase::kVerify, {Seg(0, 0, rows, rows)}));
    ASSERT_TRUE(step) << "rows=" << rows << ": " << step.error();
  }
}

// Regression test for MiniCPM5-15B-A2.5B-Q8_0 (plain & DSpark):
// ComponentStepSource never tags concurrent lanes on kPrefill, and MoE+shared
// branch overlap drops off at C=4 / rows>=4 (returning 1152 * rows for 1..3
// rows on kDecode/kVerify, 0 on kPrefill and rows>=4). Without probing on a
// lane-eligible phase, Setup only saw rows=1 (1152 -> lane_scratch_=1536) and
// failed at runtime when C=2 needed 2304 or C=3/verify-3 needed 3456.
class Minicpm5PlainLaneSizingTest : public ModelRunnerTest {
 protected:
  static constexpr std::uint64_t kPerRow = 1152;
  std::vector<en::StageState> StateStages() const override {
    const std::array<std::pair<std::uint32_t, md::StateContract>, 1> layers{
        {{0, {.tensors = {{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096}}}}}};
    return {{.name = "target", .layout = md::Layout(layers, kContext, 512).value()}};
  }
  std::vector<pl::StepShape> SetupShapes() override {
    return {
        Shape(pl::Phase::kPrefill, {Seg(0, 0, 32, 1)}),
        Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}),
        Shape(pl::Phase::kDecode,
              {Seg(0, 0, 1, 1), Seg(1, 0, 1, 1), Seg(2, 0, 1, 1), Seg(3, 0, 1, 1)}),
    };
  }
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.lane_bytes = [](const pl::StepShape& shape) -> std::uint64_t {
      if (shape.phase == pl::Phase::kPrefill) return 0;
      const std::uint64_t r = shape.rows();
      return (r >= 1 && r <= 3) ? (kPerRow * r) : 0;
    };
    return options;
  }
  void Configure(en::RunnerConfig& config) override {
    config.slots.slots = 4;
    config.size_lanes =
        [this](std::uint64_t per_lane) -> std::expected<std::uint64_t, std::string> {
      sized_.push_back(per_lane);
      return per_lane * 2;
    };
  }
  std::vector<std::uint64_t> sized_;
};
TEST_F(Minicpm5PlainLaneSizingTest, CoversC2AndC3DecodeAndVerifyLaneScratch) {
  ASSERT_EQ(sized_.size(), 1U);
  const std::uint64_t peak = kPerRow * 3U;  // 3456
  const std::uint64_t expected_lane = ((peak + (peak / 4)) + 255) / 256 * 256;
  EXPECT_EQ(sized_.front(), expected_lane);
  auto c2 = runner_->PrepareStep(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1), Seg(1, 0, 1, 1)}));
  ASSERT_TRUE(c2) << c2.error();
  auto c3 = runner_->PrepareStep(
      Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1), Seg(1, 0, 1, 1), Seg(2, 0, 1, 1)}));
  ASSERT_TRUE(c3) << c3.error();
  auto v3 = runner_->PrepareStep(Shape(pl::Phase::kVerify, {Seg(0, 0, 3, 3)}));
  ASSERT_TRUE(v3) << v3.error();
}
class ExpansionCoverageTest : public ModelRunnerTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.plan_coverage.decode_expansion_rules = 1;
    return options;
  }
};
TEST_F(ExpansionCoverageTest, RegistrationWarnsForExpansionWithoutPrimitiveFallbacks) {
  auto report = llmp::base::json::Parse(runner_->plan_report());
  ASSERT_TRUE(report);
  EXPECT_EQ(report->root().find("max_available_fast_fallbacks")->int64(), 0);
  EXPECT_EQ(report->root().find("max_decode_expansion_rules")->int64(), 1);
  EXPECT_FALSE(report->root().find("warning")->string().empty());
}

class NumericalCoverageTest : public ModelRunnerTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.plan_coverage.missing_numerical_qualifications = 7;
    return options;
  }
};
TEST_F(NumericalCoverageTest, RegistrationWarnsForMissingQualificationWithoutOtherFallbacks) {
  auto report = llmp::base::json::Parse(runner_->plan_report());
  ASSERT_TRUE(report);
  EXPECT_EQ(report->root().find("max_available_fast_fallbacks")->int64(), 0);
  EXPECT_EQ(report->root().find("max_decode_expansion_rules")->int64(), 0);
  EXPECT_EQ(report->root().find("max_missing_numerical_qualifications")->int64(), 7);
  EXPECT_NE(report->root().find("warning")->string().find("qualification"), std::string_view::npos);
}

class CandidateNumericalCoverageTest : public NumericalCoverageTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto options = NumericalCoverageTest::SourceOptions();
    options.plan_coverage.unqualified_numerical_candidates = 2;
    return options;
  }
};
TEST_F(CandidateNumericalCoverageTest,
       RegistrationIdentifiesActiveCandidatesBeforeMissingEvidence) {
  auto report = llmp::base::json::Parse(runner_->plan_report());
  ASSERT_TRUE(report);
  EXPECT_EQ(report->root().find("max_unqualified_numerical_candidates")->int64(), 2);
  EXPECT_EQ(report->root().find("max_missing_numerical_qualifications")->int64(), 7);
  EXPECT_NE(report->root().find("warning")->string().find("UNQUALIFIED CANDIDATE"),
            std::string_view::npos);
}

class InstalledPlanReportTest : public ModelRunnerTest {
 protected:
  std::vector<std::string> records_;
  void Configure(en::RunnerConfig& config) override {
    config.plan_report_sink = ts::CollectPlanRecords(records_);
  }
};
TEST_F(InstalledPlanReportTest, EmitsOnlyPaidInstallsAndOffersCachedReportsOnDemand) {
  EXPECT_TRUE(records_.empty());  // Setup measurements are not installations.
  for (std::uint32_t past = 0; past < 3; ++past) {
    const auto result = Run(Shape(pl::Phase::kDecode, {Seg(0, past, 1, 1)}), {{902341}});
    ASSERT_TRUE(result) << (result ? "" : result.error().what);
    ASSERT_EQ(records_.size(), past + 2U);  // One install, then each successful use.
    auto completed = llmp::base::json::Parse(records_.back());
    ASSERT_TRUE(completed);
    EXPECT_EQ(completed->root().find("kind")->string(), "completed_plan");
    auto installed = llmp::base::json::Parse(records_.front());
    ASSERT_TRUE(installed);
    EXPECT_EQ(completed->root().find("id")->int64(), installed->root().find("id")->int64());
    EXPECT_EQ(completed->root().find("rows")->int64(), 1);
    EXPECT_EQ(records_.back().find("902341"), std::string::npos);
    EXPECT_EQ(runner_->plans().size(), 1U);
  }
  EXPECT_NE(records_[0].find("installed_plan"), std::string::npos);
  EXPECT_EQ(records_[0].find("902341"), std::string::npos);
  std::vector<std::string> requested;
  runner_->ReportPlans(ts::CollectPlanRecords(requested));
  ASSERT_EQ(requested.size(), 1U);
  EXPECT_EQ(requested[0], records_[0]);  // A query is not another execution.
  runner_->DropPlans();
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(0, 3, 1, 1)}), {{902341}}));
  ASSERT_EQ(records_.size(), 6U);  // A new install and successful use.
  EXPECT_NE(records_[0], records_[4]);
}
TEST_F(InstalledPlanReportTest, FailedUseDoesNotReportSuccessfulCompletion) {
  source_->options().fail_run = kn::StepError::kRejected;
  EXPECT_FALSE(Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{902341}}));
  ASSERT_EQ(records_.size(), 1U);
  EXPECT_NE(records_[0].find("installed_plan"), std::string::npos);
}
TEST_F(ModelRunnerTest, DisabledPlanDebugSinkStillAllowsOnDemandCachedDetails) {
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{902341}}));
  std::vector<std::string> requested;
  runner_->ReportPlans(ts::CollectPlanRecords(requested));
  ASSERT_EQ(requested.size(), 1U);
  EXPECT_EQ(requested[0].find("902341"), std::string::npos);
  EXPECT_EQ(runner_->plans().size(), 1U);
}

TEST_F(ModelRunnerTest, PrefillsWritesItsCellsAndReturnsItsFrontier) {
  const auto tokens = Tokens(100, 7);
  auto ran = Run(Shape(pl::Phase::kPrefill, {Seg(0, 0, 100, 1)}), {tokens});
  ASSERT_TRUE(ran.has_value()) << ran.error().what;
  EXPECT_EQ(runner_->slots().positions(0), 100U);
  const auto rows = Rows(ran->outputs.at(0));
  ASSERT_EQ(rows.size(), 1U);
  EXPECT_EQ(rows[0].slot, 0);
  EXPECT_EQ(rows[0].position, 99);
  EXPECT_EQ(rows[0].token, 106);
  EXPECT_EQ(rows[0].cells, 100);
  EXPECT_EQ(rows[0].hash, Hash(tokens));
  ExpectPrompt(0, tokens);
  // A step at the wrong positions is that slot's refusal, clean.
  auto wrong = Run(Shape(pl::Phase::kDecode, {Seg(0, 50, 1, 1)}), {{1}});
  ASSERT_FALSE(wrong.has_value());
  EXPECT_TRUE(wrong.error().clean);
  EXPECT_EQ(wrong.error().slot, 0U);
  EXPECT_EQ(runner_->slots().positions(0), 100U);
}

// D-146: an own block a clear left to a claim (detached; since R3e2a in a
// retired region the slot moved off) is still the runner's to evict once the
// claim ended with no regrowth to take it back: teardown names it with the
// state (managed_extents), so its backing is released before the regions are.
TEST_F(ModelRunnerTest, TeardownEvictsABlockAClearLeftToAnEndedClaim) {
  const auto tokens = Tokens(16, 7);
  auto ran = Run(Shape(pl::Phase::kPrefill, {Seg(0, 0, 16, 1)}), {tokens});
  ASSERT_TRUE(ran.has_value()) << ran.error().what;
  auto& live = runner_->slots().live(0, 0);
  const std::array blocks = {en::LiveState::Range{.region = 0, .offset = 0, .bytes = kExtent}};
  auto claim = live.Publish(node_, blocks);
  ASSERT_TRUE(claim) << claim.error();
  ASSERT_TRUE(runner_->slots().Clear(0));
  // The slot moved off the claimed block (R3e2a): a retired region keeps it.
  EXPECT_TRUE(live.detached_extents().empty());
  EXPECT_EQ(runner_->slots().retired_regions(0), 1U);
  const auto detached = runner_->slots().detached_state();
  ASSERT_EQ(detached.size(), 1U);
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        if (!node_.catalog().DropClaim(*claim)) return std::unexpected("test drop");
        return {};
      },
      "test entry expiry"));
  EXPECT_EQ(runner_->slots().detached_state(), detached);
  const auto managed = runner_->managed_extents();
  EXPECT_NE(std::ranges::find(managed, detached[0]), managed.end());
  // Still live for the holder it had, its write-back place kept: evictable
  // (written back), as teardown evicts it.
  if (node_.InRequest(0)) ASSERT_TRUE(node_.EndRequest(0));
  auto evicted = node_.Evict(detached);
  EXPECT_TRUE(evicted) << llmp::test_support::Failed(evicted).value_or("");
}

// I2: a hidden step's final-norm rows (kHidden outputs) go to the host and,
// by its segment's HiddenWrites, into the consumer's port inside the step's
// job; a port outside its owner's reserved runtime or live-state memory (the
// shared workspace) or a write past it is refused before any work.
class HiddenPortTest : public ModelRunnerTest {
 protected:
  static constexpr std::uint64_t kPortBytes = std::uint64_t{64} * sizeof(ts::FakeRow);
  std::vector<pl::StepShape> SetupShapes() override {
    auto shapes = ModelRunnerTest::SetupShapes();
    shapes.push_back(HiddenShape());
    return shapes;
  }
  static pl::StepShape HiddenShape() {
    auto seg = Seg(0, 0, 100, 100);
    seg.hidden = true;
    return Shape(pl::Phase::kPrefill, {seg});
  }
  void Configure(en::RunnerConfig& config) override {
    config.kernel_memory.push_back({.name = "hidden port", .bytes = kPortBytes});
    config.prepare = [this](std::span<const std::uint64_t> bases) -> en::Status {
      if (bases.size() != 1) return std::unexpected("the port is not mapped");
      port_ = bases[0];
      return {};
    };
  }
  std::expected<en::StepReport, en::StepRefusal> RunHidden(
      en::HiddenPort port, std::span<const en::HiddenWrite> writes) {
    tokens_ = {Tokens(100, 7)};
    const std::array work{en::SegmentWork{.tokens = tokens_[0], .port = port, .writes = writes}};
    return runner_->RunStep(
        {.shape = HiddenShape(), .work = work, .step_bytes = {}, .advance = true, .ahead = {}});
  }
  std::vector<ts::FakeRow> Port(std::uint32_t rows) {
    std::vector<llmp::catalog::ExtentId> staging;
    auto host = node_.Pinned(kExtent, 0, staging);
    EXPECT_TRUE(host.has_value());
    if (!host) return {};
    const std::uint64_t bytes = std::uint64_t{rows} * sizeof(ts::FakeRow);
    EXPECT_TRUE(node_.Job(
        runner_->slots().execution(),
        [&](llmp::providers::NativeStream native) {
          return llmp::providers::CopyAsync(native, *host, en::support::Pointer(port_), bytes,
                                            llmp::providers::CopyKind::kDeviceToHost)
                         .ok()
                     ? llmp::scheduler::JobResult::kQueued
                     : llmp::scheduler::JobResult::kUnknown;
        },
        "read the hidden port", 0));
    auto out = Rows(std::span(static_cast<const std::byte*>(*host), bytes));
    (void)node_.FreePinned(*host);
    return out;
  }
  std::uint64_t port_ = 0;
};

TEST_F(HiddenPortTest, HiddenRowsReachThePortPackedAndBadPortsAreRefused) {
  ASSERT_NE(port_, 0U);
  // Refused before work: the shared workspace, a write past the port, and
  // a write past the segment's outputs.
  const std::array past_port{en::HiddenWrite{.output = 0, .rows = 65, .port_row = 0}};
  const std::array ok_writes{en::HiddenWrite{.output = 10, .rows = 5, .port_row = 0},
                             en::HiddenWrite{.output = 90, .rows = 10, .port_row = 5}};
  const std::array past_rows{en::HiddenWrite{.output = 95, .rows = 6, .port_row = 0}};
  auto workspace =
      RunHidden({.address = node_.activations().base, .bytes = kPortBytes, .owner = 0}, ok_writes);
  ASSERT_FALSE(workspace.has_value());
  EXPECT_EQ(runner_->slots().positions(0), 0U);
  const en::HiddenPort port{.address = port_, .bytes = kPortBytes, .owner = 0};
  EXPECT_FALSE(RunHidden(port, past_port).has_value());
  EXPECT_FALSE(RunHidden(port, past_rows).has_value());
  EXPECT_EQ(runner_->slots().positions(0), 0U);
  // Published: the host rows are every output row; the port holds the
  // written ones, packed.
  auto ran = RunHidden(port, ok_writes);
  ASSERT_TRUE(ran.has_value()) << ran.error().what;
  const auto host = Rows(ran->outputs.at(0));
  ASSERT_EQ(host.size(), 100U);
  const auto rows = Port(15);
  ASSERT_EQ(rows.size(), 15U);
  for (std::uint32_t k = 0; k < 15; ++k) {
    const std::uint32_t row = k < 5 ? 10 + k : 85 + k;
    EXPECT_EQ(std::memcmp(&rows[k], &host[row], sizeof(ts::FakeRow)), 0) << "port row " << k;
    EXPECT_EQ(rows[k].position, static_cast<std::int32_t>(row));
  }
}

class CollectiveRunnerTest : public ModelRunnerTest {
 protected:
  llmp::providers::fake::FakeFabric fabric;
  std::uint32_t status[2]{};
  llmp::providers::fake::FakeCollectiveProvider left{fabric, 0}, right{fabric, 1};
  std::shared_ptr<std::vector<std::vector<std::byte>>> seen;
  bool fail = false;
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.collective = &left;
    seen = options.seen_inputs;
    options.extra_inputs = [](const auto&) {
      return std::vector<kn::InputSlot>{{.bytes = sizeof(llmp::providers::PhaseControl),
                                         .kind = kn::InputKind::kStepBytes,
                                         .phase_control = true}};
    };
    options.after_execute = [this](auto) {
      if (fail)
        std::atomic_ref(status[0]).store(
            static_cast<unsigned>(llmp::providers::CollectiveError::kDesync),
            std::memory_order_release);
    };
    return options;
  }
};
TEST_F(CollectiveRunnerTest, GreedyPrewarmAndDecode) {
  using namespace llmp::providers;
  ASSERT_TRUE(left.Register(
      {reinterpret_cast<std::byte*>(&status[0]), reinterpret_cast<std::uint64_t>(&status[0]), 4}));
  ASSERT_TRUE(right.Register(
      {reinterpret_cast<std::byte*>(&status[1]), reinterpret_cast<std::uint64_t>(&status[1]), 4}));
  auto a = left.Offer(1), b = right.Offer(1);
  ASSERT_TRUE(a && b && left.Connect(*b) && right.Connect(*a));
  PhaseControl phase{.seq_base = MakeSeqBase(1, 0)};
  auto seg = Seg(0, 0, 1, 1);
  seg.greedy = true;
  const auto shape = Shape(pl::Phase::kDecode, {seg});
  const std::array<en::ModelRunner::PrewarmItem, 1> items{
      {{.shape = shape, .capture = en::ModelRunner::PrewarmItem::Capture::kFull}}};
  auto warm = runner_->PrewarmHotPlans(items);
  ASSERT_TRUE(warm) << warm.error();
  EXPECT_EQ(warm->captured, 1U);
  auto tokens = Tokens(1, 42);
  std::array<en::SegmentWork, 1> work{{{.tokens = tokens, .bytes = {}}}};
  auto report =
      runner_->RunStep({.shape = shape, .work = work, .ahead = {}, .collective_phase = &phase});
  ASSERT_TRUE(report) << report.error().what;
  EXPECT_EQ(report->path, en::RunPath::kReplayed);
}
TEST_F(CollectiveRunnerTest, ReplayReadsFreshPhaseAndStickyDeviceErrorBlocksPublication) {
  using namespace llmp::providers;
  ASSERT_TRUE(left.Register(
      {reinterpret_cast<std::byte*>(&status[0]), reinterpret_cast<std::uint64_t>(&status[0]), 4}));
  ASSERT_TRUE(right.Register(
      {reinterpret_cast<std::byte*>(&status[1]), reinterpret_cast<std::uint64_t>(&status[1]), 4}));
  auto a = left.Offer(1), b = right.Offer(1);
  ASSERT_TRUE(a && b && left.Connect(*b) && right.Connect(*a));
  PhaseControl phase{.seq_base = MakeSeqBase(1, 0)};
  for (unsigned i = 0; i < 4; ++i) {
    auto tokens = Tokens(1, 42);
    std::array<en::SegmentWork, 1> work{{{.tokens = tokens, .bytes = {}}}};
    phase.phase_id = i + 1;
    fail = i == 3;
    auto report = runner_->RunStep({.shape = Shape(pl::Phase::kDecode, {Seg(0, i, 1, 1)}),
                                    .work = work,
                                    .ahead = {},
                                    .collective_phase = &phase});
    ASSERT_EQ(seen->size(), 1U);
    ASSERT_EQ(seen->front().size(), sizeof(phase));
    EXPECT_EQ(std::memcmp(seen->front().data(), &phase, sizeof(phase)), 0);
    if (fail) {
      ASSERT_FALSE(report);
      EXPECT_EQ(report.error().what, "collective failed during step");
      EXPECT_NE(runner_->slots().positions(0), 4U);
    } else {
      ASSERT_TRUE(report) << report.error().what;
      EXPECT_EQ(report->wire_ops, 2U);
      if (i == 2) EXPECT_EQ(report->path, en::RunPath::kReplayed);
      phase.seq_base = *AdvanceSeqBase(phase.seq_base, report->wire_ops);
    }
  }
}
TEST_F(ModelRunnerTest, LocalProgramRefusesCollectivePhase) {
  llmp::providers::PhaseControl phase{.seq_base = llmp::providers::MakeSeqBase(1, 0)};
  auto tokens = Tokens(1, 42);
  std::array<en::SegmentWork, 1> work{{{.tokens = tokens, .bytes = {}}}};
  auto report = runner_->RunStep({.shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}),
                                  .work = work,
                                  .ahead = {},
                                  .collective_phase = &phase});
  ASSERT_FALSE(report);
  EXPECT_EQ(report.error().what, "collective phase on a local program");
  EXPECT_EQ(runner_->slots().positions(0), 0U);
}
TEST_F(ModelRunnerTest, CapturesOnTheSecondRunAndReplays) {
  std::vector<std::int32_t> all;
  std::vector<en::RunPath> paths;
  for (std::uint32_t i = 0; i < 6; ++i) {
    const auto token = static_cast<std::int32_t>(40 + i);
    all.push_back(token);
    auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, i, 1, 1)}), {{token}});
    ASSERT_TRUE(ran.has_value()) << ran.error().what;
    paths.push_back(ran->path);
    const auto rows = Rows(ran->outputs.at(0));
    ASSERT_EQ(rows.size(), 1U);
    // A replay reads what was staged for it.
    EXPECT_EQ(rows[0].position, static_cast<std::int32_t>(i));
    EXPECT_EQ(rows[0].token, token);
    EXPECT_EQ(rows[0].cells, static_cast<std::int32_t>(i + 1));
    EXPECT_EQ(rows[0].hash, Hash(all));
  }
  EXPECT_EQ(paths[0], en::RunPath::kEager);
  EXPECT_EQ(paths[1], en::RunPath::kCaptured);
  for (std::size_t i = 2; i < paths.size(); ++i) EXPECT_EQ(paths[i], en::RunPath::kReplayed);
  EXPECT_EQ(runner_->plans().size(), 1U);  // past is data, not the plan
  EXPECT_EQ(runner_->plans().graphs(), 1U);
  EXPECT_EQ(runner_->graph_stats().replayed, 4U);
  ExpectPrompt(0, all);
}

TEST(DirectPipelinedModelRunnerTest, PipelinedGreedyDecodeHitsAndSkipsOnStopToken) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  std::filesystem::create_directories(scratch);

  en::PagedNode node(en::NodeSettings{.compute_streams = 1,
                                      .slots = 2,
                                      .copy_lane = true,
                                      .slot_bytes = kExtent,
                                      .direct_steps = true});
  ASSERT_TRUE(node.Open());
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  ts::FakeSourceOptions src_opts;
  for (const en::StageState& s : Stages()) src_opts.layouts.push_back(s.layout);
  auto source = std::make_unique<ts::FakeStepSource>(src_opts);
  en::RunnerConfig config;
  config.slots = {.model = "Fake",
                  .slots = kSlots,
                  .stages = Stages(),
                  .spec = {},
                  .read_align = 256,
                  .spill_place = {},
                  .spill_directory = scratch,
                  .invalidate = {},
                  .drop_plans = {}};
  config.setup_shapes = {Shape(pl::Phase::kPrefill, {Seg(0, kContext - 512, 512, 512)}),
                         Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}, 256)};
  config.launch = [](llmp::providers::AddressRange)
      -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
    return std::make_unique<kn::RecordingLaunch>();
  };
  auto created = en::ModelRunner::Create(node, std::move(config), std::move(source), 0, 0);
  ASSERT_TRUE(created.has_value()) << created.error();
  auto runner = std::move(*created);
  ASSERT_TRUE(runner->Setup());
  ASSERT_TRUE(
      node.MapWorkspace(runner->activations_needed(), std::max(runner->pool_needed(), kExtent)));
  ASSERT_TRUE(node.Start(llmp::base::Bytes(fixed + (64 * kExtent))));
  ASSERT_TRUE(runner->Register());
  node.Run();
  ASSERT_TRUE(runner->Bind());
  ASSERT_TRUE(runner->slots().SelectSlots(std::vector<std::uint32_t>{0, 1}));
  ASSERT_TRUE(node.BeginRequest(0, runner->slots().execution(), "pipelined decode test"));

  std::int32_t tok = 10;
  std::vector<std::int32_t> produced;
  std::array<std::int32_t, 1> stops{-1};
  // Step 0 = eager, step 1 = captured (conditional), step 2 = cold replay +
  // prelaunch(3), steps 3..5 = pipelined hits!
  for (std::uint32_t i = 0; i < 6; ++i) {
    pl::Segment seg = Seg(0, i, 1, 1);
    seg.greedy = true;
    const pl::StepShape shape = Shape(pl::Phase::kDecode, {seg});
    const std::array<std::int32_t, 1> in_tok{tok};
    const std::array<en::SegmentWork, 1> seg_work{{{.tokens = in_tok}}};
    en::StepRequest req{};
    req.shape = shape;
    req.work = seg_work;
    req.advance = true;
    req.pipeline.enabled = true;
    req.pipeline.vocab_size = 100000;
    req.pipeline.stop_tokens = stops;
    auto ran = runner->RunStep(req);
    ASSERT_TRUE(ran.has_value()) << ran.error().what;
    ASSERT_EQ(ran->outputs.at(0).size(), sizeof(std::int32_t));
    std::int32_t next_tok = 0;
    std::memcpy(&next_tok, ran->outputs.at(0).data(), sizeof(next_tok));
    produced.push_back(next_tok);
    tok = next_tok;
  }
  EXPECT_GE(runner->pipelined_hits(), 3U);
  EXPECT_TRUE(runner->HasPendingPipeline());
  EXPECT_EQ(runner->slots().positions(0), 6U);

  // Claim step 6 with pipeline disabled, verifying exact position and clean drain.
  {
    pl::Segment seg = Seg(0, 6, 1, 1);
    seg.greedy = true;
    const pl::StepShape shape = Shape(pl::Phase::kDecode, {seg});
    const std::array<std::int32_t, 1> in_tok{tok};
    const std::array<en::SegmentWork, 1> seg_work{{{.tokens = in_tok}}};
    en::StepRequest req{};
    req.shape = shape;
    req.work = seg_work;
    req.advance = true;
    req.pipeline.enabled = false;
    auto ran = runner->RunStep(req);
    ASSERT_TRUE(ran.has_value()) << ran.error().what;
  }
  EXPECT_FALSE(runner->HasPendingPipeline());
  EXPECT_EQ(runner->slots().positions(0), 7U);

  ASSERT_TRUE(node.EndRequest(0));
  en::PagedModel* model_ptr = runner.get();
  ASSERT_TRUE(node.TearDown(std::span(&model_ptr, 1)));
  ASSERT_TRUE(runner->Release());
}

TEST(DirectPipelinedModelRunnerTest, PipelinedGreedyDecodeWithPagedRowTableHitsAndMisses) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  std::filesystem::create_directories(scratch);

  en::PagedNode node(en::NodeSettings{.compute_streams = 1,
                                      .slots = 6,
                                      .copy_lane = true,
                                      .slot_bytes = kExtent,
                                      .direct_steps = true});
  ASSERT_TRUE(node.Open());
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();

  const format::TensorFormat table_format{.encoding = format::Encoding::kF32,
                                          .layout = format::Layout::kDense,
                                          .shape = {.ne = {16, 8192, 1, 1}, .rank = 2}};
  llmp::test::V1Plan plan;
  plan.groups = {{.kind = llmp::artifact::GroupKind::kGlobal,
                  .resources = {{.name = "table", .format = table_format, .rows = true}}}};
  auto weights = std::make_unique<en::PagedWeights>();
  const auto store = std::filesystem::path(scratch) /
                     (std::string("row-table-pipelined-") +
                      ::testing::UnitTest::GetInstance()->current_test_info()->name());
  ASSERT_TRUE(weights->Open(llmp::test::Publish(store, llmp::test::Render(plan))));

  ts::FakeSourceOptions src_opts;
  for (const en::StageState& s : Stages()) src_opts.layouts.push_back(s.layout);
  src_opts.side_rows_are_token_ids = true;
  src_opts.extra_inputs = [](const pl::StepShape& shape) {
    std::uint64_t rows = 0;
    for (const auto& segment : shape.segments) rows += segment.rows;
    return std::vector<kn::InputSlot>{
        {.bytes = rows * sizeof(std::int32_t), .kind = kn::InputKind::kSideRows}};
  };
  src_opts.side_rows = [](std::uint16_t, std::uint16_t, std::span<const std::int32_t> history,
                          std::uint32_t position, std::span<std::int32_t> out) -> en::Status {
    if (position >= history.size() || out.size() != 1) return std::unexpected("side rows");
    out[0] = history[position];
    return {};
  };
  auto source = std::make_unique<ts::FakeStepSource>(src_opts);

  en::RunnerConfig config;
  config.slots = {.model = "Fake",
                  .slots = kSlots,
                  .stages = Stages(),
                  .spec = {},
                  .read_align = 256,
                  .spill_place = {},
                  .spill_directory = scratch,
                  .invalidate = {},
                  .drop_plans = {}};
  config.weights.push_back(
      {.weights = std::move(weights), .places = {en::GroupPlace::kNone}, .slabs = {}});
  config.row_tables.push_back({.weight = ir::WeightRef{.role = 17},
                               .resource = 0,
                               .format = table_format,
                               .part = format::PartRole::kData,
                               .rows_per_token = 1});
  config.row_table_budget = std::uint64_t{64} << 20U;
  config.setup_shapes = {Shape(pl::Phase::kPrefill, {Seg(0, 0, 8, 8)}),
                         Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}, 256)};
  config.launch = [](llmp::providers::AddressRange)
      -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
    return std::make_unique<kn::RecordingLaunch>();
  };

  auto created = en::ModelRunner::Create(node, std::move(config), std::move(source), 0, 0);
  ASSERT_TRUE(created.has_value()) << created.error();
  auto runner = std::move(*created);
  ASSERT_TRUE(runner->Setup());
  ASSERT_TRUE(
      node.MapWorkspace(runner->activations_needed(), std::max(runner->pool_needed(), kExtent)));
  ASSERT_TRUE(node.Start(Bytes(fixed + (64 * kExtent))));
  ASSERT_TRUE(runner->Register());
  node.Run();
  ASSERT_TRUE(runner->Bind());
  ASSERT_TRUE(runner->slots().SelectSlots(std::vector<std::uint32_t>{0, 1}));
  ASSERT_TRUE(node.BeginRequest(0, runner->slots().execution(), "test"));
  ASSERT_TRUE(runner->RowTablesSupportPipeline());

  // Warm 4KiB blocks for tokens {0, 1000, 2000, 3000, 4000} via prefill, leaving
  // token 5000 (block 78) uncached.
  std::vector<std::int32_t> history{0, 1000, 2000, 3000, 4000};
  {
    const std::array<en::SegmentWork, 1> work{{{.tokens = history, .history = history}}};
    std::array<std::optional<pl::StepShape>, 2> predictions{
        Shape(pl::Phase::kPrefill, {Seg(0, 5, 3, 3)}),
        Shape(pl::Phase::kPrefill, {Seg(0, 8, 2, 2)})};
    auto ahead = runner->Predict(predictions, 2, false, false);
    ASSERT_TRUE(ahead) << ahead.error();
    const auto before = node.submission_lookaheads();
    auto pre = runner->RunStep({.shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 5, 5)}),
                                .work = work,
                                .step_bytes = {},
                                .advance = true,
                                .ahead = std::move(*ahead)});
    ASSERT_TRUE(pre.has_value()) << pre.error().what;
    EXPECT_EQ(node.submission_lookaheads(), before + 1);
    EXPECT_EQ(runner->lookahead_stats().built, 2U);
  }

  std::int32_t tok = 0;
  std::array<std::int32_t, 1> stops{-1};
  // i=0 (tok=0->1000): eager, i=1 (tok=1000->2000): capture conditional graph,
  // i=2 (tok=2000->3000): cold replay + prelaunch(3000),
  // i=3 (tok=3000->4000): pipelined hit #1 + prelaunch(4000),
  // i=4 (tok=4000->5000): pipelined hit #2 + prelaunch(5000, uncached -> guard skips!),
  // i=5 (tok=5000->6000): pipelined skip + clean fallback & recovery!
  for (std::uint32_t i = 0; i < 6; ++i) {
    history.push_back(tok);
    pl::Segment seg = Seg(0, 5 + i, 1, 1);
    seg.greedy = true;
    const pl::StepShape shape = Shape(pl::Phase::kDecode, {seg});
    const std::array<std::int32_t, 1> in_tok{tok};
    const std::array<en::SegmentWork, 1> seg_work{{{.tokens = in_tok, .history = history}}};
    en::StepRequest req{};
    req.shape = shape;
    req.work = seg_work;
    req.pipeline.enabled = true;
    req.pipeline.vocab_size = 20000;
    req.pipeline.stop_tokens = stops;
    auto ran = runner->RunStep(req);
    ASSERT_TRUE(ran.has_value()) << "step " << i << ": " << ran.error().what;
    ASSERT_EQ(ran->outputs.at(0).size(), sizeof(std::int32_t));
    std::int32_t next_tok = 0;
    std::memcpy(&next_tok, ran->outputs.at(0).data(), sizeof(next_tok));
    EXPECT_EQ(next_tok, tok + 1000) << "step " << i;
    tok = next_tok;
  }
  EXPECT_EQ(tok, 6000);
  EXPECT_GE(runner->pipelined_hits(), 2U);
  EXPECT_GE(runner->pipelined_skips(), 1U);
  EXPECT_EQ(runner->slots().positions(0), 11U);

  // Claim step 11 with pipeline disabled to drain cleanly after the skip-fallback prelaunch.
  {
    history.push_back(tok);
    pl::Segment seg = Seg(0, 11, 1, 1);
    seg.greedy = true;
    const pl::StepShape shape = Shape(pl::Phase::kDecode, {seg});
    const std::array<std::int32_t, 1> in_tok{tok};
    const std::array<en::SegmentWork, 1> seg_work{{{.tokens = in_tok, .history = history}}};
    en::StepRequest req{};
    req.shape = shape;
    req.work = seg_work;
    auto ran = runner->RunStep(req);
    ASSERT_TRUE(ran.has_value()) << ran.error().what;
    std::int32_t next_tok = 0;
    std::memcpy(&next_tok, ran->outputs.at(0).data(), sizeof(next_tok));
    EXPECT_EQ(next_tok, 7000);
  }
  EXPECT_FALSE(runner->HasPendingPipeline());
  EXPECT_EQ(runner->slots().positions(0), 12U);

  ASSERT_TRUE(node.EndRequest(0));
  en::PagedModel* model_ptr = runner.get();
  ASSERT_TRUE(node.TearDown(std::span(&model_ptr, 1)));
  ASSERT_TRUE(runner->Release());
}

// A window ring that "reads whole" (DeepSeek's sliding window) still reads
// min(its cells, the step's read cells): steps reading 256 and 768 cells of
// a 512-cell ring are different plans, and past the ring's cells one plan.
class WholeRingKeyTest : public ModelRunnerTest {
 protected:
  std::vector<en::StageState> StateStages() const override {
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0,
         {.tensors = {{.name = "window",
                       .kind = md::StateKind::kRing,
                       .cell_bytes = 4096,
                       .cells = md::CellRule::kRing,
                       .window = 128,
                       .ring_reads_whole = true,
                       .rollback = md::Rollback::kSnapshot}}}}};
    return {{.name = "target", .layout = md::Layout(layers, kContext, 256).value()}};
  }
  std::vector<pl::StepShape> SetupShapes() override {
    return {Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}),
            Shape(pl::Phase::kPrefill, {Seg(0, 0, 256, 1)})};
  }
};

TEST_F(WholeRingKeyTest, ReadCellsKeyPlansUpToTheRingsCells) {
  ASSERT_EQ(runner_->slots().layout(0).items.at(0).cells, 512U);
  // Decode at 256 read cells, then two prompt chunks to position 512.
  auto first = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{40}});
  ASSERT_TRUE(first) << first.error().what;
  EXPECT_EQ(Rows(first->outputs.at(0)).at(0).cells, 1);
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 1, 255, 1)}), {Tokens(255, 41)}));
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 256, 256, 1)}), {Tokens(256, 296)}));
  const std::size_t before = runner_->plans().size();
  // At 768 read cells the decode reads the whole ring: not the 256-cell plan.
  auto wide = Run(Shape(pl::Phase::kDecode, {Seg(0, 512, 1, 1)}), {{600}});
  ASSERT_TRUE(wide) << wide.error().what;
  EXPECT_EQ(Rows(wide->outputs.at(0)).at(0).cells, 512);
  EXPECT_EQ(runner_->plans().size(), before + 1);
  // Past the ring's cells (768, then 1,024 read cells) the same plan.
  const auto decode = [&](std::uint32_t past) {
    const std::size_t plans = runner_->plans().size();
    auto later = Run(Shape(pl::Phase::kDecode, {Seg(0, past, 1, 1)}), {{601}});
    ASSERT_TRUE(later) << later.error().what;
    EXPECT_EQ(Rows(later->outputs.at(0)).at(0).cells, 512);
    EXPECT_EQ(runner_->plans().size(), plans) << past;
  };
  decode(513);
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 514, 254, 1)}), {Tokens(254, 700)}));
  decode(768);
}

class FirstCaptureTest : public ModelRunnerTest {
 protected:
  std::vector<en::StageState> StateStages() const override {
    // This control writes append-only cells. The general fake's fixed hash
    // requires a separate commit program for Verify and is not used here.
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0, {.tensors = {{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096}}}}};
    return {{.name = "target", .layout = md::Layout(layers, kContext, 256).value()}};
  }
  void Configure(en::RunnerConfig& config) override {
    config.max_verify_rows = 1;
    config.capture_first_phases = 1U << static_cast<unsigned>(pl::Phase::kVerify);
  }
  std::expected<en::StepReport, en::StepRefusal> Verify(std::uint32_t past) {
    const std::array<std::int32_t, 1> tokens{static_cast<std::int32_t>(40 + past)};
    const std::array<en::SegmentWork, 1> work{{{.tokens = tokens}}};
    return runner_->RunStep({.shape = Shape(pl::Phase::kVerify, {Seg(0, past, 1, 1)}),
                             .work = work,
                             .advance = false,
                             .ahead = {}});
  }
};

TEST_F(FirstCaptureTest, FirstVerifyWarmsOnceThenCapturesAndNextReplays) {
  for (std::uint32_t past = 0; past < 2; ++past) {
    auto ran = Verify(past);
    ASSERT_TRUE(ran) << ran.error().what;
    EXPECT_EQ(ran->path, past == 0 ? en::RunPath::kCaptured : en::RunPath::kReplayed);
    EXPECT_EQ(Rows(ran->outputs.at(0)).at(0).token, static_cast<std::int32_t>(40 + past));
    ASSERT_TRUE(runner_->slots().Accept(0, 1));
  }
  EXPECT_EQ(source_->executed(), 2U);  // recording never executes the state update twice
  EXPECT_EQ(runner_->plans().graphs(), 1U);
  EXPECT_EQ(runner_->lookahead_stats().captured_first, 1U);
  auto ordinary = Run(Shape(pl::Phase::kDecode, {Seg(0, 2, 1, 1)}), {{42}});
  ASSERT_TRUE(ordinary);
  EXPECT_EQ(ordinary->path, en::RunPath::kEager);  // another phase retains D-090
  ExpectPrompt(0, std::array<std::int32_t, 3>{40, 41, 42});
}

// The report's captures by stage and phase ("phases"): (stage << 8 | phase)
// to its "captured". Every recording is attributed to one phase.
std::vector<std::pair<std::uint32_t, std::int64_t>> PhaseCaptures(const en::ModelRunner& runner) {
  std::vector<std::pair<std::uint32_t, std::int64_t>> out;
  auto report = llmp::base::json::Parse(runner.report_json());
  EXPECT_TRUE(report);
  if (!report) return out;
  const auto phases = report->root().find("phases");
  EXPECT_TRUE(phases && phases->is_array());
  if (!phases) return out;
  std::int64_t sum = 0;
  for (std::size_t i = 0; i < phases->size(); ++i) {
    const auto p = phases->at(i);
    const auto key =
        static_cast<std::uint32_t>((*p.find("stage")->int64() << 8) | *p.find("phase")->int64());
    const auto captured = *p.find("captured")->int64();
    EXPECT_GE(*p.find("capture_seconds")->float64(), 0.0);
    sum += captured;
    if (captured != 0) out.emplace_back(key, captured);
  }
  EXPECT_EQ(sum, static_cast<std::int64_t>(runner.graph_stats().recordings));
  return out;
}

TEST_F(FirstCaptureTest, EachCaptureIsAttributedToItsStageAndPhase) {
  for (std::uint32_t past = 0; past < 2; ++past) {
    auto ran = Verify(past);
    ASSERT_TRUE(ran) << ran.error().what;
    ASSERT_TRUE(runner_->slots().Accept(0, 1));
  }
  for (std::uint32_t i = 0; i < 3; ++i) {
    auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 2 + i, 1, 1)}),
                   {{static_cast<std::int32_t>(42 + i)}});
    ASSERT_TRUE(ran) << ran.error().what;
    EXPECT_EQ(ran->path, i == 0   ? en::RunPath::kEager
                         : i == 1 ? en::RunPath::kCaptured
                                  : en::RunPath::kReplayed);
  }
  // One verify capture (beside its first run) and one decode capture (its
  // second run), each attributed once, never on the run counter's timing.
  EXPECT_EQ(runner_->graph_stats().recordings, 2U);
  const auto captures = PhaseCaptures(*runner_);
  const std::vector<std::pair<std::uint32_t, std::int64_t>> want = {
      {static_cast<std::uint32_t>(pl::Phase::kDecode), 1},
      {static_cast<std::uint32_t>(pl::Phase::kVerify), 1}};
  EXPECT_EQ(captures, want);
}

TEST_F(FirstCaptureTest, CleanCaptureRefusalKeepsExactlyOneEagerExecution) {
  source_->options().refuse_record = true;
  for (std::uint32_t past = 0; past < 2; ++past) {
    auto ran = Verify(past);
    ASSERT_TRUE(ran) << ran.error().what;
    EXPECT_EQ(ran->path, en::RunPath::kEager);
    ASSERT_TRUE(runner_->slots().Accept(0, 1));
  }
  EXPECT_EQ(source_->executed(), 2U);
  EXPECT_EQ(runner_->graph_stats().refused, 1U);
  EXPECT_EQ(runner_->plans().graphs(), 0U);
  std::vector<llmp::memory::ReclaimCandidate> candidates;
  runner_->ReclaimCandidates(0, true, candidates);
  ASSERT_EQ(candidates.size(), 1U);
  EXPECT_EQ(candidates[0].kind, llmp::memory::ReclaimKind::kPlan);
  EXPECT_EQ(candidates[0].bytes, 4096U);  // no retained graph charge
}

TEST_F(FirstCaptureTest, UnknownCaptureDoesNotRetryOrCommitTheWarmRun) {
  source_->options().fail_record = kn::StepError::kUnknown;
  auto failed = Verify(0);
  ASSERT_FALSE(failed);
  EXPECT_FALSE(failed.error().clean);
  EXPECT_EQ(source_->queued(), 1U);  // only the warm execution; no fallback or replay
  EXPECT_FALSE(runner_->slots().usable(0));
  EXPECT_EQ(runner_->slots().positions(0), 0U);
}

class FirstCaptureDisabledTest : public FirstCaptureTest {
 protected:
  void Configure(en::RunnerConfig& config) override {
    FirstCaptureTest::Configure(config);
    config.capture_phases = 0;
  }
};

TEST_F(FirstCaptureDisabledTest, FirstUseMaskDoesNotOverrideDisabledPhase) {
  auto ran = Verify(0);
  ASSERT_TRUE(ran);
  EXPECT_EQ(ran->path, en::RunPath::kEager);
  EXPECT_EQ(runner_->plans().graphs(), 0U);
}

class FirstCapturePositionedTest : public FirstCaptureTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto options = FirstCaptureTest::SourceOptions();
    options.positioned = true;
    return options;
  }
};

TEST_F(FirstCapturePositionedTest, PositionedProgramStillRunsWithoutARecording) {
  auto ran = Verify(0);
  ASSERT_TRUE(ran);
  EXPECT_EQ(ran->path, en::RunPath::kEager);
  EXPECT_EQ(runner_->graph_stats().captured, 0U);
}

class FirstCaptureUnpaidTest : public FirstCaptureTest {
 protected:
  void Configure(en::RunnerConfig& config) override {
    FirstCaptureTest::Configure(config);
    node_.SetHostFloor(0);  // enable real catalog host charges, unlike the general fake fixture
  }
  ts::FakeSourceOptions SourceOptions() override {
    auto options = FirstCaptureTest::SourceOptions();
    options.launches = 1U << 20;  // graph exceeds the actual fake node's paid capacity
    return options;
  }
};

TEST_F(FirstCaptureUnpaidTest, RefusedGraphPaymentLeavesOneEagerExecution) {
  auto ran = Verify(0);
  ASSERT_TRUE(ran) << ran.error().what;
  EXPECT_EQ(ran->path, en::RunPath::kEager);
  EXPECT_EQ(source_->executed(), 1U);
  EXPECT_EQ(runner_->plans().graphs(), 0U);
  EXPECT_EQ(runner_->graph_stats().captured, 0U);
}

TEST_F(ModelRunnerTest, RecordingsAreReleasedBeforeTheLaunch) {
  for (std::uint32_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(1, i, 1, 1)}), {{3}}).has_value());
  }
  ASSERT_EQ(runner_->plans().graphs(), 1U);
  std::array<en::PagedModel*, 1> models = {runner_.get()};
  auto closed = node_.TearDown(models);
  ASSERT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
  EXPECT_EQ(log_, (std::vector<std::string>{"recording", "launch"}));
  EXPECT_EQ(runner_->plans().size(), 0U);
  runner_.reset();
}

// The kernels' own memory (RunnerConfig::kernel_memory): mapped at Setup
// before the measurements, pinned and charged as the runner's, handed to
// `prepare` in order; `retire` runs at Release after the recordings and
// the launch, before the memory goes.
class KernelMemoryTest : public ModelRunnerTest {
 protected:
  void Configure(en::RunnerConfig& config) override {
    config.kernel_memory = {{.name = "a kernel's workspace", .bytes = kExtent},
                            {.name = "another's", .bytes = (2 * kExtent) + 1}};
    config.prepare =
        [this](std::span<const std::uint64_t> bases) -> std::expected<void, std::string> {
      bases_.assign(bases.begin(), bases.end());
      measured_before_ = source_->built().size();
      log_.emplace_back("prepare");
      return {};
    };
    config.retire = [this] { log_.emplace_back("retire"); };
  }
  std::vector<std::uint64_t> bases_;
  std::size_t measured_before_ = 1;
};

TEST_F(KernelMemoryTest, IsMappedBeforeTheMeasurementsAndRetiredAfterTheLaunch) {
  ASSERT_EQ(bases_.size(), 2U);
  EXPECT_NE(bases_[0], 0U);
  EXPECT_NE(bases_[1], 0U);
  EXPECT_NE(bases_[0], bases_[1]);
  EXPECT_EQ(measured_before_, 0U);
  // Charged: the node's occupancy holds its four extents beside the rest.
  EXPECT_GE(node_.catalog().OccupancyOf(node_.domain()).Total().value(), fixed_ + (4 * kExtent));
  for (std::uint32_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(1, i, 1, 1)}), {{3}}).has_value());
  }
  ASSERT_EQ(runner_->plans().graphs(), 1U);
  if (node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
  std::array<en::PagedModel*, 1> models = {runner_.get()};
  auto closed = node_.TearDown(models);
  ASSERT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
  EXPECT_EQ(log_, (std::vector<std::string>{"prepare", "recording", "launch", "retire"}));
  runner_.reset();
}

// A `prepare` that fails fails the Setup; what it made is still retired.
TEST(KernelMemory, AFailedPrepareIsStillRetired) {
  en::PagedNode node{
      en::NodeSettings{.compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent}};
  ASSERT_TRUE(node.Open());
  std::vector<std::string> log;
  ts::FakeSourceOptions o;
  for (const en::StageState& s : Stages()) o.layouts.push_back(s.layout);
  en::RunnerConfig config;
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  config.slots = {.model = "Fake",
                  .slots = kSlots,
                  .stages = Stages(),
                  .spec = {},
                  .read_align = 256,
                  .spill_place = {},
                  .spill_directory = scratch,
                  .invalidate = {},
                  .drop_plans = {}};
  config.setup_shapes = {Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)})};
  config.kernel_memory = {{.name = "a kernel's workspace", .bytes = kExtent}};
  config.prepare = [&log](std::span<const std::uint64_t>) -> std::expected<void, std::string> {
    log.emplace_back("prepare");
    return std::unexpected("no handle");
  };
  config.retire = [&log] { log.emplace_back("retire"); };
  config.launch = [](llmp::providers::AddressRange)
      -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
    return std::make_unique<kn::RecordingLaunch>();
  };
  auto runner = en::ModelRunner::Create(node, std::move(config),
                                        std::make_unique<ts::FakeStepSource>(std::move(o)), 0, 0);
  ASSERT_TRUE(runner.has_value()) << runner.error();
  auto set = (*runner)->Setup();
  ASSERT_FALSE(set);
  EXPECT_NE(llmp::test_support::Failed(set).value_or("").find("no handle"), std::string::npos);
  std::array<en::PagedModel*, 1> models = {runner->get()};
  auto closed = node.TearDown(models);
  EXPECT_TRUE(closed) << llmp::test_support::Failed(closed).value_or("");
  EXPECT_EQ(log, (std::vector<std::string>{"prepare", "retire"}));
}

TEST_F(ModelRunnerTest, ReclaimsGraphsAndPlansOutsideAStep) {
  for (std::uint32_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(0, i, 1, 1)}), {{3}}).has_value());
  }
  std::vector<llmp::memory::ReclaimCandidate> candidates;
  runner_->ReclaimCandidates(0, true, candidates);
  ASSERT_EQ(candidates.size(), 2U);  // the plan (with its graph) and its graph
  const auto graph = std::ranges::find(candidates, llmp::memory::ReclaimKind::kGraph,
                                       &llmp::memory::ReclaimCandidate::kind);
  ASSERT_NE(graph, candidates.end());
  EXPECT_GT(runner_->Reclaim(llmp::memory::ReclaimKind::kGraph, graph->id), 0U);
  EXPECT_EQ(runner_->plans().graphs(), 0U);
  // Its next run captures again (it ran launch by launch before).
  auto again = Run(Shape(pl::Phase::kDecode, {Seg(0, 2, 1, 1)}), {{3}});
  ASSERT_TRUE(again.has_value());
  EXPECT_EQ(again->path, en::RunPath::kCaptured);
  candidates.clear();
  runner_->ReclaimCandidates(0, true, candidates);
  const auto plan = std::ranges::find(candidates, llmp::memory::ReclaimKind::kPlan,
                                      &llmp::memory::ReclaimCandidate::kind);
  ASSERT_NE(plan, candidates.end());
  EXPECT_GT(runner_->Reclaim(llmp::memory::ReclaimKind::kPlan, plan->id), 0U);
  EXPECT_EQ(runner_->plans().size(), 0U);
  const auto builds = source_->built().size();
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(0, 3, 1, 1)}), {{3}}).has_value());
  EXPECT_EQ(source_->built().size(), builds + 1);  // planned again
  EXPECT_EQ(runner_->plans().reclaimed_plans(), 1U);
  EXPECT_EQ(runner_->plans().reclaimed_graphs(), 1U);
}

TEST_F(ModelRunnerTest, StagesInputsBySlotAtTheirBoundaries) {
  en::StepRuns runs(true);
  std::vector<std::byte> staging(1024);
  runs.SetStaging(staging.data(), staging.size());
  const std::array<kn::InputSlot, 3> inputs = {
      kn::InputSlot{.device_address = 0x1000, .bytes = 10},
      kn::InputSlot{.device_address = 0x2000, .bytes = 300},
      kn::InputSlot{.device_address = 0x3000, .bytes = 4}};
  auto copies = runs.Stage(
      inputs,
      [](std::size_t slot, std::span<std::byte> out) -> std::expected<void, std::string> {
        std::ranges::fill(out, static_cast<std::byte>(slot + 1));
        return {};
      },
      0);
  ASSERT_TRUE(copies.has_value());
  ASSERT_EQ(copies->size(), 3U);
  EXPECT_EQ((*copies)[0], (en::RunCopy{0x1000, 10, 0}));
  EXPECT_EQ((*copies)[1], (en::RunCopy{0x2000, 300, 256}));
  EXPECT_EQ((*copies)[2], (en::RunCopy{0x3000, 4, 768}));
  EXPECT_EQ(staging[256], std::byte{2});
  EXPECT_EQ(staging[768], std::byte{3});
  const std::array<kn::InputSlot, 2> wide = {kn::InputSlot{.bytes = 800},
                                             kn::InputSlot{.bytes = 300}};
  EXPECT_FALSE(runs.Layout(wide, 0).has_value());
}

class CoverageTest : public ModelRunnerTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto o = ModelRunnerTest::SourceOptions();
    o.stray_use = true;
    return o;
  }
};

TEST_F(CoverageTest, RefusesAPlanThatBindsUncatalogedMemory) {
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{3}});
  ASSERT_FALSE(ran.has_value());
  EXPECT_NE(ran.error().what.find("coverage"), std::string::npos);
  EXPECT_TRUE(ran.error().clean);
  EXPECT_EQ(runner_->plans().size(), 0U);
  EXPECT_EQ(source_->queued(), 0U);
}

class StrayOutputTest : public ModelRunnerTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto o = ModelRunnerTest::SourceOptions();
    o.stray_output = true;
    return o;
  }
};

TEST_F(StrayOutputTest, RefusesAPlanWhoseSlotsNameAnotherShapesSegments) {
  // An output naming a segment the shape lacks would be another owner's.
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{3}});
  ASSERT_FALSE(ran.has_value());
  EXPECT_NE(ran.error().what.find("names no segment"), std::string::npos);
  EXPECT_TRUE(ran.error().clean);
  EXPECT_EQ(runner_->plans().size(), 0U);
  EXPECT_EQ(source_->queued(), 0U);
}

TEST_F(ModelRunnerTest, ARefusedBuildOrBindLeavesItsOwnerUsable) {
  const auto shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
  source_->options().refuse_build = [](const pl::StepShape&) { return true; };
  auto built = Run(shape, {{3}});
  ASSERT_FALSE(built.has_value());
  EXPECT_TRUE(built.error().clean);
  EXPECT_FALSE(built.error().slot.has_value());
  source_->options().refuse_build = {};
  source_->options().refuse_bind = true;
  auto bound = Run(shape, {{3}});
  ASSERT_FALSE(bound.has_value());
  EXPECT_TRUE(bound.error().clean);
  EXPECT_NE(bound.error().what.find("binding"), std::string::npos);
  EXPECT_EQ(runner_->plans().size(), 0U);
  EXPECT_EQ(source_->queued(), 0U);
  EXPECT_EQ(runner_->slots().positions(0), 0U);
  EXPECT_TRUE(runner_->slots().usable(0));
  source_->options().refuse_bind = false;
  auto ran = Run(shape, {{3}});
  ASSERT_TRUE(ran.has_value()) << ran.error().what;
  EXPECT_EQ(runner_->slots().positions(0), 1U);
  ExpectPrompt(0, std::vector<std::int32_t>{3});
}

TEST_F(ModelRunnerTest, ABorrowedOwnerIsRefusedCleanlyAndStaysUsable) {
  // Its state may not grow while borrowed: refused before anything ran,
  // clean and its own, not a capacity refusal.
  auto borrow = runner_->slots().Borrow(1);
  ASSERT_TRUE(borrow);
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(1, 0, 1, 1)}), {{3}});
  ASSERT_FALSE(ran.has_value());
  EXPECT_TRUE(ran.error().clean);
  EXPECT_EQ(ran.error().slot, 1U);
  EXPECT_FALSE(ran.error().state_refused);
  EXPECT_TRUE(runner_->slots().usable(1));
  borrow->Return();
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(1, 0, 1, 1)}), {{3}}).has_value());
}

TEST_F(ModelRunnerTest, AJobRefusedOnceItsCohortFaultedIsNotClean) {
  // Slot 2 holds state. A joined step of slots 0 and 1 is admitted; then,
  // while its plan builds, the request ends, slot 2's extent is evicted and
  // the budget filled, so the job's own materialization is refused before
  // anything runs. Nothing was written, but three active slots ran without
  // a held request: CheckFailedJob faults the cohort, so the refusal must
  // not invite a retry.
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(2, 0, 1, 1)}), {{5}}).has_value());
  bool armed = true;
  source_->options().on_build = [&](const pl::StepShape&, bool measuring) {
    if (measuring || !armed) return;
    armed = false;
    ASSERT_TRUE(node_.EndRequest(0));
    const auto extents = runner_->slots().live(2, 0).extents();
    ASSERT_FALSE(extents.empty());
    auto evicted = node_.Evict({extents.front()});
    ASSERT_TRUE(evicted) << llmp::test_support::Failed(evicted).value_or("");
    Leave(0);
  };
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1), Seg(1, 0, 1, 1)}), {{1}, {2}});
  ASSERT_FALSE(ran.has_value());
  EXPECT_FALSE(armed);
  EXPECT_TRUE(runner_->slots().faulted());
  EXPECT_FALSE(ran.error().clean) << ran.error().what;
  EXPECT_FALSE(ran.error().slot.has_value());
  EXPECT_EQ(source_->queued(), 1U);  // slot 2's step alone
  EXPECT_EQ(runner_->slots().positions(0), 0U);
}

TEST_F(ModelRunnerTest, AReclaimDuringAStepSparesWhatTheStepHolds) {
  const auto decode = [](std::uint8_t slot, std::uint32_t past) {
    return Shape(pl::Phase::kDecode, {Seg(slot, past, 1, 1)});
  };
  // Slot 0's decode plan with its recording, slot 2's decode plan, and
  // slot 1's four-row prefill plan.
  ASSERT_TRUE(Run(decode(0, 0), {{1}}).has_value());
  ASSERT_TRUE(Run(decode(0, 1), {{2}}).has_value());
  ASSERT_TRUE(Run(decode(2, 0), {{5}}).has_value());
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(1, 0, 4, 1)}), {{1, 2, 3, 4}}).has_value());
  ASSERT_EQ(runner_->plans().size(), 3U);
  ASSERT_EQ(runner_->plans().graphs(), 1U);
  // Slot 0's third decode replays; its near future (slot 1's decode) is
  // built in its job's meanwhile and its far one (slot 2's) is cached.
  // While the future builds, everything reclaimable is reclaimed: only
  // the prefill plan, which the step does not hold, goes.
  std::uint64_t reclaimed = 0;
  bool reclaiming = false;
  source_->options().on_build = [&](const pl::StepShape&, bool measuring) {
    if (measuring || reclaiming) return;
    reclaiming = true;
    std::vector<llmp::memory::ReclaimCandidate> candidates;
    runner_->ReclaimCandidates(0, true, candidates);
    for (const auto& c : candidates) reclaimed += runner_->Reclaim(c.kind, c.id);
  };
  en::StepAhead ahead;
  std::array<std::optional<pl::StepShape>, 2> predictions{};
  predictions[0] = decode(1, 4);
  predictions[1] = decode(2, 1);
  ahead.build = 2;
  auto paid_prediction =
      runner_->Predict(predictions, ahead.build, ahead.capture_ahead, ahead.prepare);
  ASSERT_TRUE(paid_prediction) << ts::Failed(paid_prediction).value_or("");
  ahead = std::move(*paid_prediction);
  auto ran = Run(decode(0, 2), {{3}}, ahead);
  ASSERT_TRUE(ran.has_value()) << ran.error().what;
  EXPECT_TRUE(reclaiming);
  EXPECT_EQ(ran->path, en::RunPath::kReplayed);
  EXPECT_EQ(ran->built_ahead, 1U);
  EXPECT_EQ(ran->cached_ahead, 1U);
  const auto rows = Rows(ran->outputs.at(0));
  ASSERT_EQ(rows.size(), 1U);
  EXPECT_EQ(rows[0].position, 2);
  EXPECT_EQ(rows[0].cells, 3);
  EXPECT_GT(reclaimed, 0U);
  EXPECT_EQ(runner_->plans().reclaimed_plans(), 1U);
  EXPECT_EQ(runner_->plans().reclaimed_graphs(), 0U);
  EXPECT_EQ(runner_->plans().size(), 3U);    // slot 0's, slot 2's and the built future
  EXPECT_EQ(runner_->plans().graphs(), 1U);  // slot 0's recording kept
  // Both futures run without planning again.
  const auto builds = source_->built().size();
  ASSERT_TRUE(Run(decode(1, 4), {{9}}).has_value());
  ASSERT_TRUE(Run(decode(2, 1), {{9}}).has_value());
  EXPECT_EQ(source_->built().size(), builds);
}

TEST_F(ModelRunnerTest, LookaheadUsesDerivedDimensionsForBuildAndCaptureIdentity) {
  source_->options().shape_parameters = [](const pl::StepShape& shape,
                                           llmp::model::ShapeParameterSink& sink) {
    sink.push_back(shape.segments.front().past / 2);
  };
  const auto shape = [](std::uint32_t past) {
    return Shape(pl::Phase::kDecode, {Seg(0, past, 1, 1)});
  };
  ASSERT_EQ(shape(0), shape(2));
  en::StepAhead ahead;
  std::array<std::optional<pl::StepShape>, 2> predictions{};
  predictions = {shape(2), shape(3)};  // one future dimension, unlike the current one
  ahead.build = 2;
  ahead.capture_ahead = true;
  auto paid_prediction =
      runner_->Predict(predictions, ahead.build, ahead.capture_ahead, ahead.prepare);
  ASSERT_TRUE(paid_prediction) << ts::Failed(paid_prediction).value_or("");
  ahead = std::move(*paid_prediction);
  auto first = Run(shape(0), {{4}}, ahead);
  ASSERT_TRUE(first) << first.error().what;
  EXPECT_EQ(runner_->lookahead_stats().built, 1U);
  EXPECT_EQ(runner_->lookahead_stats().captured_first, 0U);
  EXPECT_EQ(runner_->plans().size(), 2U);
  const auto built = source_->built().size();
  ASSERT_TRUE(Run(shape(1), {{5}}, ahead));
  EXPECT_EQ(source_->built().size(), built);
  auto next = Run(shape(2), {{6}});
  ASSERT_TRUE(next) << next.error().what;
  EXPECT_EQ(source_->built().size(), built);
  EXPECT_EQ(runner_->plans().size(), 2U);
  EXPECT_EQ(Rows(next->outputs.at(0))[0].position, 2);
}

class SideHistoryTest : public ModelRunnerTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto o = ModelRunnerTest::SourceOptions();
    o.extra_inputs = [](const pl::StepShape& shape) {
      std::uint64_t rows = 0;
      for (const auto& segment : shape.segments) rows += segment.rows;
      return std::vector<kn::InputSlot>{
          {.bytes = rows * 8, .kind = kn::InputKind::kSideRows, .component = 17}};
    };
    o.side_rows = [](std::uint16_t stage, std::uint16_t component,
                     std::span<const std::int32_t> history, std::uint32_t position,
                     std::span<std::int32_t> out) -> en::Status {
      if (stage != 0 || component != 17 || out.size() != 2 || position >= history.size())
        return std::unexpected("wrong lookup coordinates");
      out[0] = history[position];
      out[1] = position == 0 ? 0 : history[position - 1];
      return {};
    };
    return o;
  }
};

TEST_F(SideHistoryTest, LookupsUseEachOwnersHistoryAndNeverReplacePartialExplicitRows) {
  const auto shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 2, 1), Seg(1, 0, 2, 1)});
  const std::array<std::int32_t, 3> a{31, 32, 33}, b{81, 82, 83};
  const std::array work{en::SegmentWork{.tokens = std::span(a).first(2), .history = a},
                        en::SegmentWork{.tokens = std::span(b).first(2), .history = b}};
  const auto run = [&](std::span<const std::int32_t> explicit_rows) {
    return runner_->RunStep(
        {.shape = shape, .work = work, .side_rows = explicit_rows, .ahead = {}});
  };
  const std::array<std::int32_t, 1> incomplete{99};
  const auto executed = source_->executed();
  const auto initialized = runner_->slots().used_bytes(0);
  auto refused = run(incomplete);
  ASSERT_FALSE(refused);
  EXPECT_TRUE(refused.error().clean);
  EXPECT_EQ(source_->executed(), executed);
  EXPECT_EQ(runner_->slots().used_bytes(0), initialized);
  const std::array<std::int32_t, 8> invalid{1, 2, 3, 4, 5, 6, 7, -1};
  EXPECT_FALSE(run(invalid));
  EXPECT_EQ(runner_->slots().used_bytes(0), initialized);
  const auto fresh = Shape(pl::Phase::kPrefill, {Seg(2, 0, 2, 1)});
  const auto fresh_used = runner_->slots().used_bytes(2);
  for (const auto history : {std::span<const std::int32_t>{}, std::span<const std::int32_t>(b)}) {
    en::SegmentWork bad_history{.tokens = std::span(a).first(2), .history = history};
    auto bad = runner_->RunStep({.shape = fresh, .work = std::span(&bad_history, 1), .ahead = {}});
    ASSERT_FALSE(bad);
    EXPECT_TRUE(bad.error().clean);
    EXPECT_EQ(runner_->slots().used_bytes(2), fresh_used);
    EXPECT_EQ(source_->executed(), executed);
  }
  ASSERT_TRUE(run({}));
  auto bytes = source_->options().seen_inputs->at(0);
  std::vector<std::int32_t> ids(bytes.size() / 4);
  std::memcpy(ids.data(), bytes.data(), bytes.size());
  EXPECT_EQ(ids, (std::vector<std::int32_t>{31, 0, 32, 31, 81, 0, 82, 81}));
  const auto next = Shape(pl::Phase::kDecode, {Seg(0, 2, 1, 1)});
  en::SegmentWork mismatch{.tokens = std::span(a).last(1), .history = b};
  const auto after = source_->executed();
  auto bad = runner_->RunStep({.shape = next, .work = std::span(&mismatch, 1), .ahead = {}});
  ASSERT_FALSE(bad);
  EXPECT_TRUE(bad.error().clean);
  EXPECT_EQ(source_->executed(), after);
  EXPECT_EQ(runner_->slots().positions(0), 2U);
}

TEST_F(SideHistoryTest, ASourcesOwnCheckDecidesTheCallersSideRows) {
  // A component whose negative ids are absent terms (embedding.sum): the
  // source's check admits them, and refuses others before any state.
  std::uint32_t checks = 0;
  source_->options().check_side_rows = [&](std::uint16_t stage, std::uint16_t component,
                                           std::span<const std::int32_t> ids) -> en::Status {
    ++checks;
    if (stage != 0 || component != 17) return std::unexpected("wrong check coordinates");
    for (const std::int32_t id : ids)
      if (id < -1 || id >= 50) return std::unexpected("an id past its table");
    return {};
  };
  const auto shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 2, 1)});
  const std::array<std::int32_t, 2> a{31, 32};
  const std::array work{en::SegmentWork{.tokens = a, .history = a}};
  const auto run = [&](std::span<const std::int32_t> explicit_rows) {
    return runner_->RunStep(
        {.shape = shape, .work = work, .side_rows = explicit_rows, .ahead = {}});
  };
  const auto initialized = runner_->slots().used_bytes(0);
  const std::array<std::int32_t, 4> past{1, 2, 50, -1};
  auto refused = run(past);
  ASSERT_FALSE(refused);
  EXPECT_TRUE(refused.error().clean);
  EXPECT_NE(refused.error().what.find("an id past its table"), std::string::npos);
  EXPECT_EQ(runner_->slots().used_bytes(0), initialized);
  const std::array<std::int32_t, 4> absent{-1, 7, 49, -1};
  ASSERT_TRUE(run(absent));
  EXPECT_EQ(checks, 2U);
  auto bytes = source_->options().seen_inputs->at(0);
  std::vector<std::int32_t> ids(bytes.size() / 4);
  std::memcpy(ids.data(), bytes.data(), bytes.size());
  EXPECT_EQ(ids, (std::vector<std::int32_t>{-1, 7, 49, -1}));
  // Without its own check a source keeps the default: no negative id.
  source_->options().check_side_rows = nullptr;
  auto negative = run(absent);
  ASSERT_FALSE(negative);
  EXPECT_TRUE(negative.error().clean);
  EXPECT_NE(negative.error().what.find("a side row is negative"), std::string::npos);
}

TEST_F(SideHistoryTest, DuplicateComponentSlotsRefuseBeforeLookupOrStateAdmission) {
  const auto joined = source_->options().extra_inputs;
  source_->options().extra_inputs = [](const pl::StepShape& shape) {
    std::vector<kn::InputSlot> inputs;
    for (std::size_t i = 0; i < shape.segments.size(); ++i)
      inputs.push_back({.bytes = std::uint64_t{shape.segments[i].rows} * 8,
                        .segment = static_cast<std::uint8_t>(i),
                        .kind = kn::InputKind::kSideRows,
                        .component = 17});
    return inputs;
  };
  const auto lookup = source_->options().side_rows;
  std::uint32_t lookups = 0;
  source_->options().side_rows = [&](auto stage, auto component, auto history, auto pos, auto ids) {
    ++lookups;
    return lookup(stage, component, history, pos, ids);
  };
  runner_->DropPlans();
  const auto shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 1, 1), Seg(1, 0, 1, 1)});
  const std::array<std::int32_t, 1> a{5}, b{9};
  const std::array work{en::SegmentWork{.tokens = a, .history = a},
                        en::SegmentWork{.tokens = b, .history = b}};
  const auto before0 = runner_->slots().used_bytes(0), before1 = runner_->slots().used_bytes(1);
  const auto ran = runner_->RunStep({.shape = shape, .work = work, .ahead = {}});
  ASSERT_FALSE(ran);
  EXPECT_TRUE(ran.error().clean);
  EXPECT_EQ(ran.error().what, "side-table components require one joined row input");
  EXPECT_EQ(lookups, 0U);
  EXPECT_EQ(source_->queued(), 0U);
  EXPECT_EQ(runner_->slots().used_bytes(0), before0);
  EXPECT_EQ(runner_->slots().used_bytes(1), before1);
  // The same component and owners succeed with one joined row slot.
  source_->options().extra_inputs = joined;
  runner_->DropPlans();
  EXPECT_TRUE(runner_->RunStep({.shape = shape, .work = work, .ahead = {}}));
  EXPECT_EQ(lookups, 2U);
}

class CompressorInputsTest : public ModelRunnerTest {
 protected:
  std::vector<pl::StepShape> SetupShapes() override {
    return {Shape(pl::Phase::kPrefill, {Seg(0, 0, 2, 1)})};
  }
  ts::FakeSourceOptions SourceOptions() override {
    auto o = ModelRunnerTest::SourceOptions();
    o.extra_inputs = [](const pl::StepShape&) {
      return std::vector<kn::InputSlot>{{.bytes = 8,
                                         .kind = kn::InputKind::kHostComputed,
                                         .host = &co::CompressorPhasesInput(),
                                         .ratio = 4},
                                        {.bytes = 8,
                                         .segment = 0,
                                         .kind = kn::InputKind::kHostComputed,
                                         .cells = {.capacity = 4, .ring = true, .recent = true},
                                         .host = &co::CompressorKeptRowsInput()},
                                        {.bytes = 16,
                                         .segment = 0,
                                         .kind = kn::InputKind::kHostComputed,
                                         .cells = {.capacity = 4, .ring = true, .recent = true},
                                         .host = &co::CompressorKeptCellsInput()},
                                        {.bytes = 16,
                                         .segment = 0,
                                         .kind = kn::InputKind::kHostComputed,
                                         .cells = {.capacity = 4, .ring = true, .recent = true},
                                         .host = &co::CompressorPoolReadsInput(),
                                         .ratio = 4,
                                         .ring = 4},
                                        {.bytes = 8,
                                         .segment = 0,
                                         .kind = kn::InputKind::kHostComputed,
                                         .cells = {.capacity = 16, .block = 4, .positions = true},
                                         .host = &co::CompressorBlockCellsInput(),
                                         .ratio = 4},
                                        {.bytes = 4,
                                         .segment = 0,
                                         .kind = kn::InputKind::kHostComputed,
                                         .host = &co::CompressorBlockStartsInput(),
                                         .ratio = 4},
                                        {.bytes = 16, .kind = kn::InputKind::kHadamard, .read = 2},
                                        {.bytes = 4 * 32 * 2,
                                         .segment = 0,
                                         .kind = kn::InputKind::kMask,
                                         .cells = {.capacity = 4, .ring = true, .recent = true},
                                         .read = 4,
                                         .window = 3,
                                         .mask_rows = 32,
                                         .ahead = true},
                                        {.bytes = 16 * 32 * 2,
                                         .segment = 0,
                                         .kind = kn::InputKind::kMask,
                                         .cells = {.capacity = 16, .block = 4, .positions = true},
                                         .read = 16,
                                         .mask_rows = 32},
                                        {.bytes = 8,
                                         .segment = 0,
                                         .kind = kn::InputKind::kVisibleCells,
                                         .cells = {.capacity = 16, .block = 4, .positions = true},
                                         .read = 16,
                                         .visible_capacity = 3}};
    };
    return o;
  }
};

TEST_F(CompressorInputsTest, TypedCompressorInputsAndAheadMasksRefreshOnReusedPlans) {
  const auto values = [&]<typename T>(std::size_t at) {
    const auto& bytes = source_->options().seen_inputs->at(at);
    std::vector<T> out(bytes.size() / sizeof(T));
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
  };
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 0, 2, 1)}), {{3, 4}}));
  EXPECT_EQ(values.template operator()<std::int32_t>(0), (std::vector<std::int32_t>{0, 1}));
  EXPECT_EQ(values.template operator()<std::int32_t>(1), (std::vector<std::int32_t>{0, 1}));
  EXPECT_EQ(values.template operator()<std::int64_t>(2), (std::vector<std::int64_t>{0, 1}));
  EXPECT_EQ(values.template operator()<std::int32_t>(3), (std::vector<std::int32_t>{4, 4, 4, 4}));
  EXPECT_EQ(values.template operator()<std::int64_t>(4), (std::vector<std::int64_t>{15}));
  EXPECT_EQ(values.template operator()<std::int32_t>(5), (std::vector<std::int32_t>{0}));
  const float h = 1.0F / std::sqrt(2.0F);
  EXPECT_EQ(values.template operator()<float>(6), (std::vector<float>{h, h, h, -h}));
  auto mask = values.template operator()<std::uint16_t>(7);
  EXPECT_EQ(mask[0], 0U);
  EXPECT_EQ(mask[1], 0U);  // row 0 sees future row 1
  EXPECT_EQ(mask[2], 0xFC00U);
  EXPECT_EQ(mask[8], 0xFC00U);  // padded query rows stay hidden
  auto compressed = values.template operator()<std::uint16_t>(8);
  EXPECT_TRUE(std::ranges::all_of(compressed, [](auto x) { return x == 0xFC00U; }));
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 2, 2, 1)}), {{5, 6}}));
  EXPECT_EQ(values.template operator()<std::int32_t>(0), (std::vector<std::int32_t>{2, 3}));
  EXPECT_EQ(values.template operator()<std::int64_t>(2), (std::vector<std::int64_t>{2, 3}));
  EXPECT_EQ(values.template operator()<std::int32_t>(3), (std::vector<std::int32_t>{0, 1, 4, 5}));
  EXPECT_EQ(values.template operator()<std::int64_t>(4), (std::vector<std::int64_t>{0}));
  mask = values.template operator()<std::uint16_t>(7);
  EXPECT_EQ(mask[3], 0U);       // row 2 sees future row 3
  EXPECT_EQ(mask[4], 0xFC00U);  // row 3 cannot see position 0 outside its window
  compressed = values.template operator()<std::uint16_t>(8);
  EXPECT_EQ(compressed[0], 0xFC00U);  // row 2 cannot see the block completed by row 3
  EXPECT_EQ(compressed[16], 0U);
  EXPECT_EQ(compressed[17], 0xFC00U);  // no padded/unfinished compressed cell is visible
  EXPECT_EQ(compressed[31], 0xFC00U);  // the last dummy cell is never visible
  EXPECT_EQ(compressed[32], 0xFC00U);  // no padded query row is visible
  EXPECT_EQ(values.template operator()<std::int32_t>(9), (std::vector<std::int32_t>{0, 1}));
  for (std::uint32_t past = 4; past <= 14; past += 2) {
    const auto ran = Run(Shape(pl::Phase::kPrefill, {Seg(0, past, 2, 1)}), {{7, 8}});
    ASSERT_TRUE(ran) << (ran ? "" : ran.error().what);
  }
  EXPECT_EQ(values.template operator()<std::int32_t>(9), (std::vector<std::int32_t>{3, 3}));
  EXPECT_EQ(runner_->plans().size(), 1U);
}

class VisibleCellsRunnerTest : public ModelRunnerTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.extra_inputs = [](const pl::StepShape&) {
      return std::vector<kn::InputSlot>{{.bytes = 4,
                                         .segment = 0,
                                         .kind = kn::InputKind::kVisibleCells,
                                         .cells = {.capacity = 256, .block = 4, .positions = true},
                                         .read = 2,
                                         .visible_capacity = 3}};
    };
    return options;
  }
};

TEST_F(VisibleCellsRunnerTest, CountsRefreshBeforeTheSameCapturedGraphReplays) {
  for (std::uint32_t past = 0; past < 13; ++past) {
    auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, past, 1, 1)}), {{7}});
    ASSERT_TRUE(ran) << (ran ? "" : ran.error().what);
    if (past >= 2) EXPECT_EQ(ran->path, en::RunPath::kReplayed);
    const auto& bytes = source_->options().seen_inputs->at(0);
    ASSERT_EQ(bytes.size(), sizeof(std::int32_t));
    std::int32_t count = -1;
    std::memcpy(&count, bytes.data(), bytes.size());
    EXPECT_EQ(count, static_cast<std::int32_t>(std::min((past + 1) / 4, 2U)));
  }
  EXPECT_EQ(runner_->plans().size(), 1U);
  EXPECT_EQ(runner_->plans().graphs(), 1U);
}

class PositionedTest : public ModelRunnerTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto o = ModelRunnerTest::SourceOptions();
    o.positioned = true;
    return o;
  }
};

TEST_F(PositionedTest, AProgramThatTakesItsPositionsIsNeverRecorded) {
  // The program writes at the positions Position gave it: every run must
  // be launch by launch, positioned for that step, never a stale replay.
  std::vector<std::int32_t> all;
  for (std::uint32_t i = 0; i < 5; ++i) {
    const auto token = static_cast<std::int32_t>(60 + i);
    all.push_back(token);
    en::StepAhead ahead;
    std::array<std::optional<pl::StepShape>, 2> predictions{};
    predictions[0] = Shape(pl::Phase::kDecode, {Seg(0, i + 1, 1, 1)});
    ahead.capture_ahead = true;
    auto paid_prediction =
        runner_->Predict(predictions, ahead.build, ahead.capture_ahead, ahead.prepare);
    ASSERT_TRUE(paid_prediction) << ts::Failed(paid_prediction).value_or("");
    ahead = std::move(*paid_prediction);
    auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, i, 1, 1)}), {{token}}, ahead);
    ASSERT_TRUE(ran.has_value()) << ran.error().what;
    EXPECT_EQ(ran->path, en::RunPath::kEager);
    const auto rows = Rows(ran->outputs.at(0));
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].position, static_cast<std::int32_t>(i));
    EXPECT_EQ(rows[0].cells, static_cast<std::int32_t>(i + 1));
  }
  EXPECT_EQ(source_->positioned(), 5U);
  EXPECT_EQ(runner_->plans().size(), 1U);
  EXPECT_EQ(runner_->plans().graphs(), 0U);
  EXPECT_EQ(runner_->graph_stats().captured, 0U);
  EXPECT_EQ(runner_->graph_stats().refused, 0U);
  ExpectPrompt(0, all);
}

// ------------------------------------------------------------ composition

md::Batching Caps() {
  return {.max_segments = 4,
          .max_segment_rows = 512,
          .max_step_rows = 16,
          .group_rows = 0,
          .group_segments = 0,
          .invariant_group_segments = 0,
          .joined_read_align = 2048,
          .common_read = false,
          .join_prefill = false,
          .equal_prefill = false,
          .mixed_heads = false};
}

en::PendingWork Decode(std::uint32_t slot, std::uint32_t past, std::uint32_t rows = 1) {
  return {.slot = slot, .past = past, .rows = rows, .outputs = rows};
}

en::PendingWork Prefill(std::uint32_t slot, std::uint32_t past, std::uint32_t rows,
                        bool head = true) {
  return {.slot = slot,
          .phase = pl::Phase::kPrefill,
          .past = past,
          .rows = rows,
          .outputs = head ? 1U : 0U,
          .want_head = head};
}

TEST(WaveComposerTest, JoinsByTheCapabilityAlone) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer.has_value());
  // Five decoding owners, at most four a step: two steps, a joined one at
  // the joined alignment and a lone one at the owner's.
  const std::vector<en::PendingWork> pending = {Decode(3, 10), Decode(0, 300), Decode(1, 5),
                                                Decode(2, 7), Decode(4, 9)};
  const auto c = composer->Compose(pending);
  ASSERT_TRUE(c.refused.empty());
  ASSERT_EQ(c.steps.size(), 2U);
  const auto& joined = c.steps[0].shape;
  ASSERT_EQ(joined.segments.size(), 4U);
  EXPECT_EQ(joined.read_align, 2048U);
  EXPECT_EQ(joined.segments[0].slot, 0U);              // slots ascending
  EXPECT_EQ(joined.segments[0].read_cells, kContext);  // 2,048 clamped to the context
  EXPECT_EQ(c.steps[0].work, (std::vector<std::size_t>{1, 2, 3, 0}));
  EXPECT_EQ(c.steps[1].shape.read_align, 256U);
  EXPECT_EQ(c.steps[1].shape.segments[0].read_cells, 256U);
  // A step's rows cap: 8 + 8 fit 16, the third goes alone.
  const auto rows = composer->Compose(
      std::vector<en::PendingWork>{Decode(0, 0, 8), Decode(1, 0, 8), Decode(2, 0, 8)});
  ASSERT_EQ(rows.steps.size(), 2U);
  EXPECT_EQ(rows.steps[0].shape.rows(), 16U);
}

TEST(WaveComposerTest, GroupsReadsAndPromptJoins) {
  auto caps = Caps();
  caps.max_segments = 8;
  caps.max_step_rows = 0;
  caps.group_rows = 4;
  caps.group_segments = 3;
  caps.invariant_group_segments = 2;
  caps.common_read = true;
  caps.joined_read_align = 0;
  auto composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer.has_value());
  const auto c = composer->Compose(std::vector<en::PendingWork>{
      Decode(0, 0, 2), Decode(1, 300, 1), Decode(2, 0, 1), Decode(3, 0, 1), Decode(4, 0, 4)});
  ASSERT_EQ(c.steps.size(), 1U);
  const auto& s = c.steps[0].shape.segments;
  // Rows 2+1+1 fit four and three owners fill the group; 1+4 rows pass
  // four, so the last opens a third.
  EXPECT_EQ(s[0].group, 0U);
  EXPECT_EQ(s[1].group, 0U);
  EXPECT_EQ(s[2].group, 0U);
  EXPECT_EQ(s[3].group, 1U);
  EXPECT_EQ(s[4].group, 2U);
  for (const auto& seg : s) EXPECT_EQ(seg.read_cells, 512U);  // the common read
  // A row-invariant step takes the invariant group cap.
  std::vector<en::PendingWork> verify = {Decode(0, 0), Decode(1, 0), Decode(2, 0)};
  for (auto& v : verify) {
    v.phase = pl::Phase::kVerify;
    v.row_invariant = true;
  }
  const auto inv = composer->Compose(verify);
  ASSERT_EQ(inv.steps.size(), 1U);
  EXPECT_EQ(inv.steps[0].shape.segments[2].group, 1U);
  // Prompts join only when the capability says so, with equal rows and
  // reads when it asks, and never across head intents.
  EXPECT_EQ(composer->Compose(std::vector{Prefill(0, 0, 64), Prefill(1, 0, 64)}).steps.size(), 2U);
  caps.join_prefill = true;
  caps.equal_prefill = true;
  composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer.has_value());
  EXPECT_EQ(composer->Compose(std::vector{Prefill(0, 0, 64), Prefill(1, 0, 64)}).steps.size(), 1U);
  EXPECT_EQ(composer->Compose(std::vector{Prefill(0, 0, 64), Prefill(1, 0, 32)}).steps.size(), 2U);
  EXPECT_EQ(composer->Compose(std::vector{Prefill(0, 0, 64), Prefill(1, 256, 64)}).steps.size(),
            2U);
  EXPECT_EQ(
      composer->Compose(std::vector{Prefill(0, 0, 64), Prefill(1, 0, 64, false)}).steps.size(), 2U);
}

// A joined prompt step holds at most max_prompt_step_rows rows (slice J1b):
// prompts join while they fit, the next starts a step of its own, a lone
// chunk wider than the bound still runs, and decode rows are not bounded by it.
TEST(WaveComposerTest, JoinedPromptStepsStayWithinTheirRowBound) {
  auto caps = Caps();
  caps.max_segments = 8;
  caps.max_step_rows = 0;
  caps.join_prefill = true;
  caps.max_segment_rows = 512;
  caps.max_prompt_step_rows = 256;
  auto composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer.has_value());
  const std::vector four{Prefill(0, 0, 128), Prefill(1, 0, 64), Prefill(2, 0, 64),
                         Prefill(3, 0, 128)};
  const auto c = composer->Compose(four);
  ASSERT_EQ(c.steps.size(), 2U);
  EXPECT_EQ(c.steps[0].shape.rows(), 256U);
  EXPECT_EQ(c.steps[0].work, (std::vector<std::size_t>{0, 1, 2}));
  EXPECT_EQ(c.steps[1].shape.rows(), 128U);
  const auto wide = composer->Compose(std::vector{Prefill(0, 0, 512), Prefill(1, 0, 16)});
  ASSERT_EQ(wide.steps.size(), 2U);
  EXPECT_EQ(wide.steps[0].shape.rows(), 512U);
  EXPECT_FALSE(composer->CanJoinPrefill(0, 200, true, 0, 100, true));
  EXPECT_TRUE(composer->CanJoinPrefill(0, 200, true, 0, 56, true));
  std::vector<en::PendingWork> decode;
  for (std::uint32_t slot = 0; slot < 8; ++slot) decode.push_back(Decode(slot, 0, 64));
  EXPECT_EQ(composer->Compose(decode).steps.size(), 1U);
  caps.max_prompt_step_rows = 0;
  composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer.has_value());
  EXPECT_EQ(composer->Compose(four).steps.size(), 1U);
}

TEST(WaveComposerTest, AnOwnerSteppingAloneLeavesItsPeersJoined) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer.has_value());
  auto alone = Decode(1, 0);
  alone.alone = true;
  const auto c = composer->Compose(std::vector<en::PendingWork>{Decode(0, 0), alone, Decode(2, 0)});
  ASSERT_EQ(c.steps.size(), 2U);
  EXPECT_EQ(c.steps[0].work, (std::vector<std::size_t>{0, 2}));
  EXPECT_EQ(c.steps[0].shape.read_align, 2048U);
  EXPECT_EQ(c.steps[1].work, (std::vector<std::size_t>{1}));
  EXPECT_EQ(c.steps[1].shape.read_align, 256U);
}

TEST(WaveComposerTest, RefusesMalformedWorkAlone) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer.has_value());
  auto bad = Decode(2, kContext);
  const auto c = composer->Compose(std::vector<en::PendingWork>{Decode(0, 0), bad, Decode(0, 1),
                                                                Prefill(1, 0, 600), Decode(3, 0)});
  ASSERT_EQ(c.refused.size(), 3U);
  EXPECT_EQ(c.refused[0].first, 1U);  // outside the context
  EXPECT_EQ(c.refused[1].first, 2U);  // the slot's second work
  EXPECT_EQ(c.refused[2].first, 3U);  // past an owner's rows
  ASSERT_EQ(c.steps.size(), 1U);
  EXPECT_EQ(c.steps[0].work, (std::vector<std::size_t>{0, 4}));
  EXPECT_FALSE(en::WaveComposer::Make(Caps(), kContext, 100).has_value());
  auto too_many = Caps();
  too_many.max_segments = 17;
  EXPECT_FALSE(en::WaveComposer::Make(too_many, kContext, 256).has_value());
}

// Read buckets (ex::ReadCellsFor): an owner's lone read and every composed
// read follow the one rule; a row-invariant step reads each owner's own
// class at its stage's alignment, never its peers' or the joined one.
TEST(WaveComposerTest, ReadBucketsFollowTheOneReadRule) {
  auto composer = en::WaveComposer::Make(
      Caps(),
      std::vector<en::StageReads>{{.context = kContext, .read_align = 256, .read_buckets = 1}});
  ASSERT_TRUE(composer.has_value());
  EXPECT_EQ(composer->read_buckets(), 1U);
  for (std::uint32_t past = 0; past < kContext; ++past)
    ASSERT_EQ(composer->LoneRead(past, 1), ex::ReadCellsFor(past + 1, 256, 1, kContext)) << past;
  // Through 512 cells the aligned classes; past them one class of 1,024.
  EXPECT_EQ(composer->LoneRead(300, 1), 512U);
  EXPECT_EQ(composer->LoneRead(520, 1), 1024U);
  const auto lone = composer->Compose(std::vector<en::PendingWork>{Decode(0, 520)});
  ASSERT_EQ(lone.steps.size(), 1U);
  EXPECT_EQ(lone.steps[0].shape.read_align, 256U);
  EXPECT_EQ(lone.steps[0].shape.segments[0].read_cells, 1024U);
  std::vector<en::PendingWork> verify = {Decode(0, 520, 2), Decode(1, 10, 2)};
  for (auto& v : verify) {
    v.phase = pl::Phase::kVerify;
    v.row_invariant = true;
  }
  const auto inv = composer->Compose(verify);
  ASSERT_EQ(inv.steps.size(), 1U);
  EXPECT_EQ(inv.steps[0].shape.read_align, 256U);
  ASSERT_EQ(inv.steps[0].shape.segments.size(), 2U);
  EXPECT_EQ(inv.steps[0].shape.segments[0].read_cells, composer->LoneRead(520, 2));
  EXPECT_EQ(inv.steps[0].shape.segments[1].read_cells, 256U);
  // Without buckets the same owner reads its aligned 768.
  auto aligned = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(aligned.has_value());
  EXPECT_EQ(aligned->LoneRead(520, 1), 768U);
}

// A runner whose slots read in buckets: a step past 512 positions reads
// its class of 1,024 cells, the state backed through all of them, and
// finds only its real cells valid; every decode in the class is one plan;
// a row-invariant step must read its owner's class; and a composer reading
// otherwise than the state is refused.
class ReadBucketsTest : public ModelRunnerTest {
 protected:
  // 16 KiB a position: 128 positions an extent, so that backing through
  // 768 and through 1,024 cells differ.
  std::vector<en::StageState> StateStages() const override {
    const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
        {0,
         {.tensors = {md::StateTensorContract{
              .name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 16384}}}}};
    return {{.name = "target", .layout = md::Layout(layers, kContext, 256).value()}};
  }
  std::vector<pl::StepShape> SetupShapes() override {
    return {Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}),
            Shape(pl::Phase::kPrefill, {Seg(0, 0, 256, 1)})};
  }
  void Configure(en::RunnerConfig& config) override { config.slots.read_buckets = 1; }
  std::uint64_t Backed(std::uint32_t cells) {
    auto used = md::UsedThrough(runner_->slots().layout(0), cells, 256);
    EXPECT_TRUE(used.has_value());
    if (!used) return 0;
    std::vector<en::LiveState::Range> ranges;
    for (const auto& r : *used)
      ranges.push_back({.region = 0, .offset = r.offset, .bytes = r.bytes});
    auto bytes = runner_->slots().live(0, 0).UsedBytesOf(ranges);
    EXPECT_TRUE(bytes.has_value());
    return bytes.value_or(0);
  }
};

TEST_F(ReadBucketsTest, AClassPastItsEndIsBackedHoldsOnlyItsCellsAndIsOnePlan) {
  ASSERT_EQ(runner_->slots().read_buckets(), 1U);
  auto composer = en::WaveComposer::For(Caps(), runner_->slots());
  ASSERT_TRUE(composer.has_value());
  ASSERT_EQ(composer->read_buckets(), 1U);
  // A prompt of 520 positions in chunks of at most 256 rows: its last
  // (512 to 520) reads the class of 1,024 cells.
  std::vector<std::int32_t> all;
  for (std::uint32_t at = 0; at < 520; at += 256) {
    const std::uint32_t rows = std::min(256U, 520U - at);
    const auto tokens = Tokens(rows, static_cast<std::int32_t>(100 + at));
    all.insert(all.end(), tokens.begin(), tokens.end());
    const auto c = composer->Compose(std::vector<en::PendingWork>{Prefill(0, at, rows)});
    ASSERT_EQ(c.steps.size(), 1U);
    auto ran = Run(c.steps[0].shape, {tokens});
    ASSERT_TRUE(ran) << ran.error().what;
  }
  EXPECT_EQ(runner_->slots().live(0, 0).used_bytes(), Backed(1024));
  EXPECT_GT(Backed(1024), Backed(768));
  const std::size_t plans = runner_->plans().size();
  for (std::uint32_t past = 520; past < 530; ++past) {
    const auto c = composer->Compose(std::vector<en::PendingWork>{Decode(0, past)});
    ASSERT_EQ(c.steps.size(), 1U);
    ASSERT_EQ(c.steps[0].shape.segments.at(0).read_cells, 1024U);
    const auto token = static_cast<std::int32_t>(900 + past);
    all.push_back(token);
    auto ran = Run(c.steps[0].shape, {{token}});
    ASSERT_TRUE(ran) << ran.error().what;
    // It reads 1,024 cells; only its positions' are valid.
    EXPECT_EQ(Rows(ran->outputs.at(0)).at(0).cells, static_cast<std::int32_t>(past + 1));
  }
  EXPECT_EQ(runner_->plans().size(), plans + 1);
  ExpectPrompt(0, all);
  // A row-invariant step reads its owner's class, not the aligned 768.
  const auto verify = [](std::uint32_t read) {
    return pl::StepShape{
        .stage = 0,
        .phase = pl::Phase::kVerify,
        .segments = {{.slot = 0, .rows = 2, .past = 530, .read_cells = read, .outputs = 2}},
        .row_invariant = true,
        .read_align = 256};
  };
  EXPECT_TRUE(runner_->PrepareStep(verify(1024)));
  EXPECT_FALSE(runner_->PrepareStep(verify(768)));
  // A composer without the state's buckets reads otherwise: refused.
  auto aligned = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(aligned.has_value());
  const std::vector<en::PendingWork> pending = {Decode(0, 530)};
  const std::vector<std::int32_t> token = {1};
  const std::vector<en::SegmentWork> work = {{.tokens = token, .bytes = {}}};
  const auto report = en::RunWave(*runner_, *aligned, pending, work);
  ASSERT_EQ(report.outcomes.size(), 1U);
  EXPECT_TRUE(report.outcomes[0].refusal.has_value());
  EXPECT_EQ(runner_->slots().positions(0), 530U);
}

// ---------------------------------------------------------------- waves

class WaveTest : public ModelRunnerTest {
 protected:
  en::WaveReport Wave(const std::vector<en::PendingWork>& pending,
                      const std::vector<std::vector<std::int32_t>>& tokens,
                      md::Batching caps = Caps()) {
    auto composer = en::WaveComposer::Make(caps, kContext, 256);
    EXPECT_TRUE(composer.has_value());
    std::vector<en::SegmentWork> work;
    for (const auto& t : tokens) work.push_back({.tokens = t, .bytes = {}});
    return en::RunWave(*runner_, *composer, pending, work);
  }
};

TEST_F(WaveTest, EveryOwnerGetsItsOwnOutputs) {
  const auto report =
      Wave({Decode(0, 0, 2), Decode(1, 0, 3), Decode(2, 0, 1)}, {{10, 11}, {20, 21, 22}, {30}});
  EXPECT_EQ(report.steps, 1U);
  for (std::uint32_t slot = 0; slot < 3; ++slot) {
    const auto& outcome = report.outcomes[slot];
    ASSERT_FALSE(outcome.refusal.has_value()) << outcome.refusal->what;
    const auto rows = Rows(outcome.outputs);
    ASSERT_EQ(rows.size(), slot == 0 ? 2U : slot == 1 ? 3U : 1U);
    for (std::size_t r = 0; r < rows.size(); ++r) {
      EXPECT_EQ(rows[r].slot, static_cast<std::int32_t>(slot));
      EXPECT_EQ(rows[r].position, static_cast<std::int32_t>(r));
      EXPECT_EQ(rows[r].token, static_cast<std::int32_t>((10 * (slot + 1)) + r));
      EXPECT_EQ(rows[r].cells, static_cast<std::int32_t>(rows.size()));
    }
  }
  // The joined step read at the joined alignment; its state is backed there.
  ASSERT_FALSE(source_->built().empty());
  EXPECT_EQ(source_->built().back().shape.read_align, 2048U);
  ExpectPrompt(1, std::vector<std::int32_t>{20, 21, 22});
}

TEST_F(WaveTest, EachOwnerFindsItsOwnOutputsAndPlaceInTheStep) {
  // Greedy owners: each segment's own output is its chosen token (its last
  // token + 1000). Pending out of slot order, each outcome says where it
  // sat in the step.
  std::vector<en::PendingWork> pending = {Decode(2, 0, 1), Decode(0, 0, 2), Decode(1, 0, 3)};
  for (auto& p : pending) p.greedy = true;
  const auto report = Wave(pending, {{30}, {10, 11}, {20, 21, 22}});
  EXPECT_EQ(report.steps, 1U);
  const std::array<std::uint32_t, 3> segment = {2, 0, 1};
  const std::array<std::uint32_t, 3> before = {5, 0, 2};  // rows (and outputs) of earlier owners
  const std::array<std::int32_t, 3> last = {30, 11, 22};
  for (std::size_t i = 0; i < pending.size(); ++i) {
    const auto& outcome = report.outcomes[i];
    ASSERT_FALSE(outcome.refusal.has_value()) << outcome.refusal->what;
    EXPECT_EQ(outcome.segment, segment[i]);
    EXPECT_EQ(outcome.first_row, before[i]);
    EXPECT_EQ(outcome.first_output, before[i]);
    EXPECT_TRUE(outcome.joined.empty());
    ASSERT_EQ(outcome.outputs.size(), sizeof(std::int32_t));
    std::int32_t chosen = 0;
    std::memcpy(&chosen, outcome.outputs.data(), sizeof(chosen));
    EXPECT_EQ(chosen, last[i] + 1000);
  }
}

// Greedy logits heads that keep their rows (StepProgram::retained): a wave's
// readback reads each requested row of its own owner, in a joined step of
// owners out of slot order, right after the step.
class HeadRowWaveTest : public WaveTest {
 protected:
  static constexpr std::uint32_t kLogits = 64;
  bool retained_ = true;
  ts::FakeSourceOptions SourceOptions() override {
    auto o = WaveTest::SourceOptions();
    o.logits = kLogits;
    o.retained = retained_;
    return o;
  }
  std::vector<pl::StepShape> SetupShapes() override {
    auto shapes = WaveTest::SetupShapes();
    auto greedy = Shape(pl::Phase::kDecode, {Seg(0, 0, 4, 4), Seg(1, 0, 4, 4), Seg(2, 0, 4, 4)});
    for (auto& segment : greedy.segments) segment.greedy = true;
    shapes.push_back(std::move(greedy));
    return shapes;
  }
  struct Read {
    std::size_t pending = 0;
    std::uint32_t row = 0;
    std::expected<std::vector<float>, std::string> logits;
  };
  // Each greedy owner's row `want[pending]` read back.
  en::WaveReport ReadWave(const std::vector<en::PendingWork>& pending,
                          const std::vector<std::vector<std::int32_t>>& tokens,
                          std::vector<std::optional<std::uint32_t>> want,
                          std::vector<Read>& reads) {
    auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
    EXPECT_TRUE(composer.has_value());
    std::vector<en::SegmentWork> work;
    for (const auto& t : tokens) work.push_back({.tokens = t, .bytes = {}});
    const en::WaveReadback readback{
        .want = [&, want](std::size_t j, std::span<const std::int32_t> rows,
                          std::span<const std::byte> outputs) -> std::optional<std::uint32_t> {
          // Its own work's tokens and device choices.
          EXPECT_EQ(rows.size(), tokens[j].size());
          EXPECT_EQ(outputs.size(), rows.size() * sizeof(std::int32_t));
          return want[j];
        },
        .take =
            [&](std::size_t j, std::uint32_t row,
                std::expected<std::span<const std::byte>, std::string> logits) {
              Read read{.pending = j, .row = row, .logits = std::vector<float>{}};
              if (!logits) {
                read.logits = std::unexpected(logits.error());
              } else {
                read.logits->resize(logits->size() / sizeof(float));
                std::memcpy(read.logits->data(), logits->data(), logits->size());
              }
              reads.push_back(std::move(read));
            }};
    return en::RunWave(*runner_, *composer, pending, work, true, {}, {}, {}, readback);
  }
};

TEST_F(HeadRowWaveTest, EachOwnersRequestedRowIsItsOwn) {
  ASSERT_TRUE(runner_->retains_head_rows());
  std::vector<en::PendingWork> pending = {Decode(2, 0, 1), Decode(0, 0, 2), Decode(1, 0, 3)};
  for (auto& p : pending) p.greedy = true;
  const std::vector<std::vector<std::int32_t>> tokens = {{30}, {10, 11}, {20, 21, 22}};
  const std::vector<std::optional<std::uint32_t>> want = {0, 1, 2};
  std::vector<Read> reads;
  const auto report = ReadWave(pending, tokens, want, reads);
  EXPECT_EQ(report.steps, 1U);
  ASSERT_EQ(reads.size(), pending.size());
  std::vector<std::int32_t> chosen_rows;
  for (const Read& read : reads) {
    ASSERT_LT(read.pending, pending.size());
    EXPECT_EQ(read.row, want[read.pending]);
    ASSERT_TRUE(read.logits) << read.logits.error();
    ASSERT_EQ(read.logits->size(), kLogits);
    // The row the device chose that owner's token at that row from.
    const auto& outcome = report.outcomes[read.pending];
    ASSERT_FALSE(outcome.refusal.has_value()) << outcome.refusal->what;
    ASSERT_EQ(outcome.outputs.size(), tokens[read.pending].size() * sizeof(std::int32_t));
    std::int32_t chosen = 0;
    std::memcpy(&chosen, outcome.outputs.data() + (std::size_t{read.row} * sizeof(chosen)),
                sizeof(chosen));
    const auto best = std::ranges::max_element(*read.logits) - read.logits->begin();
    EXPECT_EQ(best, chosen) << "pending " << read.pending;
    EXPECT_EQ((*read.logits)[static_cast<std::size_t>(best)], 1.0F);
    EXPECT_EQ(std::ranges::count(*read.logits, 0.0F), kLogits - 1);
    chosen_rows.push_back(chosen);
  }
  // Distinct choices: a row read from another owner's would show.
  std::ranges::sort(chosen_rows);
  EXPECT_EQ(std::ranges::adjacent_find(chosen_rows), chosen_rows.end());
  // An unwanted row reads nothing.
  reads.clear();
  std::vector<en::PendingWork> next = {Decode(0, 2, 1)};
  next[0].greedy = true;
  const auto none = ReadWave(next, {{12}}, {std::nullopt}, reads);
  ASSERT_FALSE(none.outcomes[0].refusal.has_value()) << none.outcomes[0].refusal->what;
  EXPECT_TRUE(reads.empty());
}

class UnretainedHeadRowWaveTest : public HeadRowWaveTest {
 protected:
  UnretainedHeadRowWaveTest() { retained_ = false; }
};

TEST_F(UnretainedHeadRowWaveTest, ARowNoStepKeptIsAnErrorAndTheOutputsStand) {
  EXPECT_FALSE(runner_->retains_head_rows());
  std::vector<en::PendingWork> pending = {Decode(0, 0, 2)};
  pending[0].greedy = true;
  std::vector<Read> reads;
  const auto report = ReadWave(pending, {{10, 11}}, {1}, reads);
  ASSERT_FALSE(report.outcomes[0].refusal.has_value()) << report.outcomes[0].refusal->what;
  EXPECT_EQ(report.outcomes[0].outputs.size(), 2 * sizeof(std::int32_t));
  ASSERT_EQ(reads.size(), 1U);
  EXPECT_EQ(reads[0].row, 1U);
  EXPECT_FALSE(reads[0].logits);
  EXPECT_EQ(runner_->slots().positions(0), 2U);
}

TEST_F(WaveTest, AComposerAtAnotherAlignmentThanTheStateIsRefused) {
  // Its lone reads would not be what the runner backs first for a joined
  // step's owners: nothing runs.
  auto composer = en::WaveComposer::Make(Caps(), kContext, 512);
  ASSERT_TRUE(composer.has_value());
  const std::vector<std::int32_t> one = {1}, two = {2};
  const std::vector<en::SegmentWork> work = {{.tokens = one, .bytes = {}},
                                             {.tokens = two, .bytes = {}}};
  const auto report =
      en::RunWave(*runner_, *composer, std::vector{Decode(0, 0), Decode(1, 0)}, work);
  EXPECT_EQ(report.steps, 0U);
  for (const auto& outcome : report.outcomes) {
    ASSERT_TRUE(outcome.refusal.has_value());
    EXPECT_NE(outcome.refusal->what.find("alignment"), std::string::npos);
  }
  EXPECT_EQ(source_->queued(), 0U);
  EXPECT_EQ(runner_->slots().used_bytes(0), 0U);
}

TEST_F(WaveTest, OneOwnersRefusalNeverFailsItsPeers) {
  // Slot 1 is at other positions, slot 2 quarantined: each refused alone.
  runner_->slots().live(2, 0).Quarantine();
  const auto report = Wave({Decode(0, 0), Decode(1, 5), Decode(2, 0)}, {{1}, {2}, {3}});
  ASSERT_FALSE(report.outcomes[0].refusal.has_value());
  ASSERT_TRUE(report.outcomes[1].refusal.has_value());
  EXPECT_EQ(report.outcomes[1].refusal->slot, 1U);
  ASSERT_TRUE(report.outcomes[2].refusal.has_value());
  EXPECT_EQ(report.outcomes[2].refusal->slot, 2U);
  EXPECT_EQ(Rows(report.outcomes[0].outputs).at(0).token, 1);
  EXPECT_EQ(runner_->slots().positions(0), 1U);
  EXPECT_EQ(runner_->slots().positions(1), 0U);
  EXPECT_GE(report.recomposed, 1U);
  EXPECT_TRUE(runner_->slots().usable(1));
}

TEST_F(WaveTest, ARefusedJoinedPlanRunsItsOwnersAlone) {
  source_->options().refuse_build = [](const pl::StepShape& shape) {
    return shape.segments.size() > 1;
  };
  const auto report = Wave({Decode(0, 0), Decode(1, 0), Decode(2, 0)}, {{1}, {2}, {3}});
  EXPECT_EQ(report.steps, 3U);
  for (std::uint32_t slot = 0; slot < 3; ++slot) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value());
    EXPECT_EQ(Rows(report.outcomes[slot].outputs).at(0).token, static_cast<std::int32_t>(slot + 1));
  }
}

TEST_F(WaveTest, MixedCausalOriginRequiresWavePermitAndRecordsOwnerPhaseAndRows) {
  auto mixed_shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 4, 1), Seg(1, 0, 1, 1)});
  mixed_shape.segments[1].origin_phase = pl::Phase::kDecode;
  auto unpermitted = Run(mixed_shape, {{10, 11, 12, 13}, {20}});
  ASSERT_FALSE(unpermitted.has_value());
  EXPECT_TRUE(unpermitted.error().clean);
  const std::array<en::StepAuthorization, 2> mismatched{
      en::WaveComposer::Authorize(*runner_, Prefill(0, 0, 4, true)),
      en::WaveComposer::Authorize(*runner_, Prefill(1, 0, 1, true)),
  };
  const std::vector<std::int32_t> t0{10, 11, 12, 13}, t1{20};
  const std::array<en::SegmentWork, 2> work{
      en::SegmentWork{.tokens = t0},
      en::SegmentWork{.tokens = t1},
  };
  auto forged = runner_->RunStep({.shape = mixed_shape,
                                  .work = work,
                                  .advance = true,
                                  .ahead = {},
                                  .authorization = mismatched});
  ASSERT_FALSE(forged.has_value());
  EXPECT_TRUE(forged.error().clean);
  auto caps = Caps();
  caps.join_prefill = true;
  caps.mixed_heads = true;
  caps.mixed_causal = true;
  const auto report =
      Wave({Prefill(0, 0, 4, false), Decode(1, 0, 1)}, {{10, 11, 12, 13}, {20}}, caps);
  EXPECT_EQ(report.steps, 1U);
  ASSERT_FALSE(report.outcomes[0].refusal.has_value()) << report.outcomes[0].refusal->what;
  ASSERT_FALSE(report.outcomes[1].refusal.has_value()) << report.outcomes[1].refusal->what;
  EXPECT_EQ(report.outcomes[0].phase, pl::Phase::kPrefill);
  EXPECT_EQ(report.outcomes[0].rows, 4U);
  EXPECT_EQ(report.outcomes[1].phase, pl::Phase::kDecode);
  EXPECT_EQ(report.outcomes[1].rows, 1U);
}

TEST_F(WaveTest, ACommonReadIsBackedForEveryOwner) {
  // Slot 0 holds 600 positions, slot 1 none. With a common read both read
  // 768 cells: slot 1's cells past 512 lie in its cache's second extent,
  // which must be backed before the step reads it.
  auto caps = Caps();
  caps.common_read = true;
  caps.joined_read_align = 0;
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 0, 512, 0)}), {Tokens(512, 1)}).has_value());
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 512, 88, 0)}), {Tokens(88, 513)}).has_value());
  const auto report = Wave({Decode(0, 600), Decode(1, 0)}, {{7}, {8}}, caps);
  EXPECT_EQ(report.steps, 1U);
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value()) << report.outcomes[slot].refusal->what;
  }
  EXPECT_EQ(source_->built().back().shape.segments[1].read_cells, 768U);
  EXPECT_EQ(Rows(report.outcomes[0].outputs).at(0).cells, 601);
  EXPECT_EQ(Rows(report.outcomes[1].outputs).at(0).cells, 1);
}

TEST_F(WaveTest, ARejectedJoinedProgramLeavesEveryOwnersNumericStateUntouched) {
  // Input staging is not a numeric state write. A rejected program queued
  // none of its own work, so the wave may safely try its owners alone.
  source_->options().fail_run = kn::StepError::kRejected;
  const auto report = Wave({Decode(0, 0), Decode(1, 0)}, {{1}, {2}});
  EXPECT_EQ(report.steps, 0U);
  EXPECT_EQ(report.recomposed, 1U);
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_TRUE(report.outcomes[slot].refusal.has_value());
    EXPECT_TRUE(report.outcomes[slot].refusal->clean);
    EXPECT_NE(report.outcomes[slot].refusal->what.find("the fake refuses to run"),
              std::string::npos);
    EXPECT_EQ(runner_->slots().positions(slot), 0U);
    EXPECT_TRUE(runner_->slots().usable(slot));
  }
  EXPECT_EQ(source_->queued(), 0U);
  EXPECT_TRUE(runner_->slots().usable(2));
  // The rejected jobs retired; permission payment releases and a peer may run.
  source_->options().fail_run.reset();
  const auto retry = Wave({Decode(0, 0), Decode(1, 0)}, {{1}, {2}});
  EXPECT_EQ(retry.steps, 1U);
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(retry.outcomes[slot].refusal);
    EXPECT_EQ(runner_->slots().positions(slot), 1U);
    EXPECT_EQ(Rows(retry.outcomes[slot].outputs).at(0).token, static_cast<std::int32_t>(slot + 1));
  }
  auto peer = Wave({Decode(2, 0)}, {{3}});
  ASSERT_FALSE(peer.outcomes[0].refusal) << peer.outcomes[0].refusal->what;
  EXPECT_EQ(runner_->slots().positions(2), 1U);
}

TEST_F(WaveTest, AJoinedStepOfUnknownEffectFailsItsOwnersTogether) {
  source_->options().fail_run = kn::StepError::kUnknown;
  const auto report = Wave({Decode(0, 0), Decode(1, 0)}, {{1}, {2}});
  EXPECT_EQ(report.steps, 0U);
  EXPECT_EQ(report.recomposed, 0U);
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_TRUE(report.outcomes[slot].refusal.has_value());
    EXPECT_FALSE(report.outcomes[slot].refusal->clean);
    EXPECT_EQ(runner_->slots().positions(slot), 0U);
    EXPECT_FALSE(runner_->slots().usable(slot));
  }
  EXPECT_EQ(source_->queued(), 1U);  // the joined run, never an owner's alone
  // Unknown effects quarantine their owners even when the fence was seen.
  // Fence retirement still releases the completed transaction's metadata.
  source_->options().fail_run.reset();
  auto peer = Wave({Decode(2, 0)}, {{3}});
  ASSERT_FALSE(peer.outcomes[0].refusal) << peer.outcomes[0].refusal->what;
  EXPECT_EQ(runner_->slots().positions(2), 1U);
}

class CapacityTest : public WaveTest {
 protected:
  std::uint64_t BudgetExtents() const override { return 24; }
};

TEST_F(CapacityTest, RefusedOptionalFutureBackingStillPublishesTheRequiredRow) {
  // The actual row needs its first cache extent and fixed state. The future
  // reaches a second cache extent, for which this request has no capacity.
  Leave(2);
  const std::array<std::optional<pl::StepShape>, 1> shapes{
      Shape(pl::Phase::kPrefill, {Seg(0, 512, 1, 1)})};
  auto ahead = runner_->Predict(shapes, 0, false, true);
  ASSERT_TRUE(ahead) << ts::Failed(ahead).value_or("");
  const auto before = source_->executed();
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{17}}, std::move(*ahead));
  ASSERT_TRUE(ran) << ran.error().what;
  EXPECT_EQ(source_->executed(), before + 1);
  EXPECT_EQ(runner_->slots().positions(0), 1U);
  EXPECT_TRUE(runner_->slots().usable(0));
  const auto& live = runner_->slots().live(0, 0);
  EXPECT_FALSE(live.preparing());
  EXPECT_GT(live.preparation_stats().attempted, 0U);
  EXPECT_GT(live.preparation_stats().refused + live.preparation_stats().failed, 0U);
  const auto rows = Rows(ran->outputs.at(0));
  ASSERT_EQ(rows.size(), 1U);
  EXPECT_EQ(rows.front().position, 0);
  EXPECT_EQ(rows.front().token, 17);
}

TEST_F(CapacityTest, AnOwnerOutOfStateCapacityIsRefusedAlone) {
  // Alone each owner needs two extents (its first cache extent and its
  // fixed state's): room for two owners' own, so the third's growth is
  // refused cleanly (alone it needs the same) and its peers run without it.
  Leave(5);
  const auto report = Wave({Decode(0, 0), Decode(1, 0), Decode(2, 0)}, {{1}, {2}, {3}});
  ASSERT_FALSE(report.outcomes[0].refusal.has_value()) << report.outcomes[0].refusal->what;
  ASSERT_FALSE(report.outcomes[1].refusal.has_value()) << report.outcomes[1].refusal->what;
  ASSERT_TRUE(report.outcomes[2].refusal.has_value());
  EXPECT_TRUE(report.outcomes[2].refusal->state_refused);
  EXPECT_EQ(report.outcomes[2].refusal->slot, 2U);
  EXPECT_TRUE(runner_->slots().state_refused(2));
  EXPECT_TRUE(runner_->slots().usable(2));
  EXPECT_EQ(Rows(report.outcomes[1].outputs).at(0).token, 2);
}

TEST_F(CapacityTest, AnOwnerOutOfCapacityAtTheJoinedAlignmentStepsAloneAtItsOwn) {
  // Room for eight extents: every owner's own two first (its first cache
  // extent and its fixed state), then slots 0 and 1 widen to 2,048 (a third
  // each), and slot 2's third does not fit; alone at 256 it needs only its
  // own two, and runs after its peers' joined step.
  Leave(8);
  const auto report = Wave({Decode(0, 0), Decode(1, 0), Decode(2, 0)}, {{1}, {2}, {3}});
  for (std::uint32_t slot = 0; slot < 3; ++slot) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value()) << report.outcomes[slot].refusal->what;
    EXPECT_EQ(Rows(report.outcomes[slot].outputs).at(0).token, static_cast<std::int32_t>(slot + 1));
  }
  EXPECT_EQ(report.steps, 2U);
  EXPECT_EQ(source_->built().back().shape.read_align, 256U);
  EXPECT_EQ(source_->built().back().shape.segments.at(0).slot, 2U);
}

TEST_F(CapacityTest, AnOwnerOutOfCapacityForACommonReadStepsAloneAtItsOwn) {
  // Slot 0 holds 600 positions. Joined with it under a common read, slot 1
  // reads 768 cells (two cache extents and its fixed state's), where two
  // extents are left; alone it reads 256 (two extents) and runs. Refused
  // instead, it would be refused in every wave while slot 0 stays long.
  auto caps = Caps();
  caps.common_read = true;
  caps.joined_read_align = 0;
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 0, 512, 0)}), {Tokens(512, 1)}).has_value());
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(0, 512, 88, 0)}), {Tokens(88, 513)}).has_value());
  Leave(2);
  const auto report = Wave({Decode(0, 600), Decode(1, 0)}, {{7}, {8}}, caps);
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value()) << report.outcomes[slot].refusal->what;
  }
  EXPECT_EQ(report.steps, 2U);
  EXPECT_EQ(Rows(report.outcomes[0].outputs).at(0).cells, 601);
  EXPECT_EQ(Rows(report.outcomes[1].outputs).at(0).cells, 1);
  EXPECT_EQ(source_->built().back().shape.segments.at(0).read_cells, 256U);
  EXPECT_EQ(runner_->slots().positions(1), 1U);
}

TEST_F(CapacityTest, EveryOwnersOwnCellsComeBeforeAPeersCommonRead) {
  // Slot 1 holds 512 positions: its next row reads 768 cells, its second
  // cache extent. Slot 0 holds none: alone it needs its first cache extent
  // and its fixed state; through slot 1's common read, its second too.
  // Three extents are left: both owners' own cells fit, slot 0's widening
  // does not. Widened first, slot 0 would take slot 1's extent and keep it,
  // and slot 1 would be refused in every wave while slot 0 lives.
  auto caps = Caps();
  caps.common_read = true;
  caps.joined_read_align = 0;
  ASSERT_TRUE(Run(Shape(pl::Phase::kPrefill, {Seg(1, 0, 512, 0)}), {Tokens(512, 1)}).has_value());
  Leave(3);
  for (std::uint32_t wave = 0; wave < 2; ++wave) {
    const auto report =
        Wave({Decode(0, runner_->slots().positions(0)), Decode(1, runner_->slots().positions(1))},
             {{7}, {8}}, caps);
    for (std::uint32_t slot = 0; slot < 2; ++slot) {
      EXPECT_FALSE(report.outcomes[slot].refusal.has_value())
          << "wave " << wave << " slot " << slot << ": " << report.outcomes[slot].refusal->what;
    }
    if (report.outcomes[1].refusal) continue;
    EXPECT_EQ(Rows(report.outcomes[1].outputs).at(0).cells, static_cast<std::int32_t>(513 + wave));
  }
  EXPECT_EQ(runner_->slots().positions(0), 2U);
  EXPECT_EQ(runner_->slots().positions(1), 514U);
}

TEST_F(CapacityTest, EveryOwnersOwnCellsComeBeforeAPeersJoinedAlignment) {
  // Two fresh owners: alone each needs two extents (its first cache extent
  // and its fixed state), at the joined 2,048 alignment three. Four are
  // left. Slot 0 backed through 2,048 first would leave slot 1 one extent,
  // too few even alone, in every wave while slot 0 lives.
  Leave(4);
  for (std::uint32_t wave = 0; wave < 2; ++wave) {
    const auto report =
        Wave({Decode(0, runner_->slots().positions(0)), Decode(1, runner_->slots().positions(1))},
             {{1}, {2}});
    for (std::uint32_t slot = 0; slot < 2; ++slot) {
      EXPECT_FALSE(report.outcomes[slot].refusal.has_value())
          << "wave " << wave << " slot " << slot << ": " << report.outcomes[slot].refusal->what;
    }
  }
  EXPECT_EQ(runner_->slots().positions(0), 2U);
  EXPECT_EQ(runner_->slots().positions(1), 2U);
}

TEST_F(CapacityTest, ARefusalAfterACapacityRefusalIsNotOneUnlessItIs) {
  // Slot 1 is refused for capacity, then borrowed: its next refusal is the
  // borrow's (clean, its own), not a stale capacity refusal a caller would
  // wait on memory for.
  Leave(1);
  auto refused = Run(Shape(pl::Phase::kDecode, {Seg(1, 0, 1, 1)}), {{3}});
  ASSERT_FALSE(refused.has_value());
  ASSERT_TRUE(refused.error().state_refused);
  auto borrow = runner_->slots().Borrow(1);
  ASSERT_TRUE(borrow);
  auto borrowed = Run(Shape(pl::Phase::kDecode, {Seg(1, 0, 1, 1)}), {{3}});
  borrow->Return();
  ASSERT_FALSE(borrowed.has_value());
  EXPECT_TRUE(borrowed.error().clean);
  EXPECT_EQ(borrowed.error().slot, 1U);
  EXPECT_FALSE(borrowed.error().state_refused);
  EXPECT_TRUE(runner_->slots().usable(1));
}

TEST_F(CapacityTest, AnOwnerShortForItsOwnRowsIsNotRetriedAlone) {
  // Alone each owner needs two extents; five are left. Slots 0 and 1 take
  // their own, slot 2's are refused: alone it needs the same two, so it is
  // refused at once rather than asking for them again alone. Slot 0 widens
  // to 2,048 (a third extent); slot 1's widening is refused and steps alone.
  std::uint32_t asked = 0;
  node_.SetReclaimer(
      [&](std::uint64_t, en::PagedNode::ReclaimFor what, std::span<const llmp::catalog::ExtentId>) {
        asked += what == en::PagedNode::ReclaimFor::kMaterialize ? 1 : 0;
        return std::uint64_t{0};
      });
  Leave(5);
  const auto report = Wave({Decode(0, 0), Decode(1, 0), Decode(2, 0)}, {{1}, {2}, {3}});
  node_.SetReclaimer({});
  ASSERT_FALSE(report.outcomes[0].refusal.has_value()) << report.outcomes[0].refusal->what;
  ASSERT_FALSE(report.outcomes[1].refusal.has_value()) << report.outcomes[1].refusal->what;
  ASSERT_TRUE(report.outcomes[2].refusal.has_value());
  EXPECT_TRUE(report.outcomes[2].refusal->state_refused);
  EXPECT_EQ(asked, 2U);  // slot 2's own rows, slot 1's widening
}

// The target's state with a compressed tensor beside it: a cell per four
// positions, 64 KiB each, unpadded, so a state of n positions uses
// ceil(n / 4) blocks (32 an extent) whatever the read alignment.
std::vector<en::StageState> BlockStages() {
  using C = md::StateTensorContract;
  const std::vector<std::pair<std::uint32_t, md::StateContract>> layers = {
      {0,
       {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096},
                    C{.name = "state",
                      .kind = md::StateKind::kRecurrent,
                      .encoding = md::Encoding::kF32,
                      .cell_bytes = 4096,
                      .cells = md::CellRule::kFixed,
                      .fixed_cells = 1,
                      .rollback = md::Rollback::kSnapshot},
                    C{.name = "blocks",
                      .kind = md::StateKind::kCompressed,
                      .cell_bytes = 65536,
                      .cells = md::CellRule::kPerBlock,
                      .block_ratio = 4,
                      .cell_pad = 1,
                      .basis = md::BlockBasis::kPositions,
                      .rollback = md::Rollback::kSnapshot}}}}};
  return {{.name = "target", .layout = md::Layout(layers, kContext, 256).value()}};
}

class BlockCapacityTest : public CapacityTest {
 protected:
  std::vector<en::StageState> StateStages() const override { return BlockStages(); }
};

TEST_F(BlockCapacityTest, AnOwnersOwnBackingIsWhatItReadsAlone) {
  // A fresh owner's one row reads 256 cells alone: its first cache extent,
  // and 64 blocks (three extents, the first beside the fixed state). Ten
  // extents are left: slots 0 and 1 take their own four, slot 2's are
  // refused. Slot 0's widening to 1,024 cells is refused, and alone it needs
  // nothing more, so both lower slots run. Backed first only through their
  // one position (one block), every owner would pass, each would need two
  // extents more alone, and slot 2 would take what a lower slot then lacks.
  Leave(10);
  const auto report = Wave({Decode(0, 0), Decode(1, 0), Decode(2, 0)}, {{1}, {2}, {3}});
  for (std::uint32_t slot = 0; slot < 2; ++slot) {
    ASSERT_FALSE(report.outcomes[slot].refusal.has_value())
        << "slot " << slot << ": " << report.outcomes[slot].refusal->what;
    EXPECT_EQ(runner_->slots().used_bytes(slot), 4 * kExtent);
    EXPECT_EQ(runner_->slots().positions(slot), 1U);
  }
  ASSERT_TRUE(report.outcomes[2].refusal.has_value());
  EXPECT_TRUE(report.outcomes[2].refusal->state_refused);
  EXPECT_EQ(runner_->slots().positions(2), 0U);
}

// --------------------------------------------------------------- prefill

class PrefillTest : public WaveTest {
 protected:
  // Runs `prompts` (slot, tokens) to their ends, a unit at a time; the
  // last unit's outputs by slot.
  std::vector<std::vector<ts::FakeRow>> Prefill(
      const std::vector<std::pair<std::uint32_t, std::vector<std::int32_t>>>& prompts,
      md::Batching caps, en::PrefillOptions options, std::uint32_t* units = nullptr) {
    auto composer = en::WaveComposer::Make(caps, kContext, 256);
    EXPECT_TRUE(composer.has_value());
    en::PrefillOrchestrator prefill(*runner_, *composer, options);
    std::vector<std::uint32_t> done(prompts.size(), 0);
    std::vector<std::vector<ts::FakeRow>> last(kSlots);
    for (std::uint32_t unit = 0; unit < 64; ++unit) {
      std::vector<en::PromptWork> work;
      std::vector<std::size_t> of;
      for (std::size_t i = 0; i < prompts.size(); ++i) {
        if (done[i] == prompts[i].second.size()) continue;
        work.push_back({.slot = prompts[i].first,
                        .stage = 0,
                        .tokens = std::span(prompts[i].second).subspan(done[i]),
                        .past = done[i],
                        .want_head = true,
                        .all_outputs = false,
                        .boundary = 0});
        of.push_back(i);
      }
      if (work.empty()) {
        if (units != nullptr) *units = unit;
        return last;
      }
      const auto report = prefill.Step(work);
      if (report.refusal) {
        ADD_FAILURE() << report.refusal->what;
        return last;
      }
      for (std::size_t j = 0; j < work.size(); ++j) {
        const auto& outcome = report.outcomes()[j];
        EXPECT_FALSE(outcome.refusal.has_value()) << outcome.refusal->what;
        if (outcome.refusal) return last;
        done[of[j]] += outcome.rows;
        // Nonfinal chunks are cut state-only: no head.
        EXPECT_EQ(outcome.outputs.empty(), !outcome.last);
        if (outcome.last) last[work[j].slot] = Rows(outcome.outputs);
      }
    }
    ADD_FAILURE() << "the prompts did not finish";
    return last;
  }
};

TEST_F(PrefillTest, ChunkedJoinedPromptsMatchOneUnchunkedRun) {
  const auto a = Tokens(700, 1000);
  const auto b = Tokens(600, 2000);
  auto caps = Caps();
  caps.join_prefill = true;
  caps.max_step_rows = 0;
  caps.joined_read_align = 0;
  std::uint32_t units = 0;
  const auto chunked = Prefill({{0, a}, {1, b}}, caps,
                               {.chunk_rows = 256,
                                .lookahead = 2,
                                .capture_ahead = true,
                                .prepare_ahead = true,
                                .state_only = true},
                               &units);
  EXPECT_EQ(units, 3U);
  // The same prompt in two chunks on slot 2 ends at the same state.
  const auto whole = Prefill({{2, a}}, caps,
                             {.chunk_rows = 512,
                              .lookahead = 0,
                              .capture_ahead = false,
                              .prepare_ahead = false,
                              .state_only = true});
  ASSERT_EQ(chunked[0].size(), 1U);
  ASSERT_EQ(chunked[1].size(), 1U);
  ASSERT_EQ(whole[2].size(), 1U);
  EXPECT_EQ(chunked[0][0].hash, whole[2][0].hash);
  EXPECT_EQ(chunked[0][0].hash, Hash(a));
  EXPECT_EQ(chunked[1][0].hash, Hash(b));
  EXPECT_EQ(chunked[0][0].cells, 700);
  EXPECT_EQ(chunked[1][0].cells, 600);
  EXPECT_EQ(chunked[0][0].position, 699);
  EXPECT_EQ(runner_->slots().positions(0), 700U);
  EXPECT_EQ(runner_->slots().positions(1), 600U);
  ExpectPrompt(0, a);
  ExpectPrompt(1, b);
  // The lookahead: the first unit built the second's and the third's plans
  // (both futures) while it ran; the second prepared the third's fresh
  // extent (positions past 512). The third is the prompts' remainder (188
  // and 88 rows), a shape that runs once, so nothing recorded it ahead
  // (F15a: recording a remainder or tail ahead only delayed it).
  const auto& stats = runner_->lookahead_stats();
  EXPECT_EQ(stats.built, 2U);
  EXPECT_EQ(stats.cached, 2U);
  EXPECT_EQ(stats.captured_ahead, 0U);
  EXPECT_GE(stats.prepared, 1U);
}

TEST_F(PrefillTest, AFullNextChunkIsRecordedBesideTheCurrentRunAndReplays) {
  const auto a = Tokens(768, 1000);
  const auto b = Tokens(768, 2000);
  auto caps = Caps();
  caps.join_prefill = true;
  caps.max_step_rows = 0;
  caps.joined_read_align = 0;
  std::uint32_t units = 0;
  const auto chunked = Prefill({{0, a}, {1, b}}, caps,
                               {.chunk_rows = 256,
                                .lookahead = 2,
                                .capture_ahead = true,
                                .prepare_ahead = true,
                                .state_only = true},
                               &units);
  EXPECT_EQ(units, 3U);
  ASSERT_EQ(chunked[0].size(), 1U);
  EXPECT_EQ(chunked[0][0].hash, Hash(a));
  EXPECT_EQ(chunked[1][0].hash, Hash(b));
  // The second unit recorded the third's full chunk beside its own run, so
  // the third replayed on its first run.
  const auto& stats = runner_->lookahead_stats();
  EXPECT_GE(stats.captured_ahead, 1U);
  EXPECT_GE(runner_->graph_stats().replayed, 1U);
  // The look-ahead's recording counts for the prefill phase it captured.
  const auto captures = PhaseCaptures(*runner_);
  ASSERT_EQ(captures.size(), 1U);
  EXPECT_EQ(captures[0].first, static_cast<std::uint32_t>(pl::Phase::kPrefill));
  EXPECT_GE(captures[0].second, static_cast<std::int64_t>(stats.captured_ahead));
}

TEST_F(PrefillTest, AShapeTheNextChunkRepeatsIsCapturedOnItsFirstRun) {
  // Chunks of 64 rows read 256 cells through position 256: the first
  // chunk's shape repeats, so it is captured as it runs and the next two
  // replay; the last returns its head, a shape of its own, built while the
  // second ran and captured ahead beside the third, so it replays too.
  const auto a = Tokens(256, 5);
  const auto last = Prefill({{0, a}}, Caps(),
                            {.chunk_rows = 64,
                             .lookahead = 2,
                             .capture_ahead = true,
                             .prepare_ahead = false,
                             .state_only = true});
  ASSERT_EQ(last[0].size(), 1U);
  EXPECT_EQ(last[0][0].hash, Hash(a));
  ExpectPrompt(0, a);
  EXPECT_EQ(runner_->lookahead_stats().captured_first, 1U);
  EXPECT_EQ(runner_->lookahead_stats().captured_ahead, 1U);
  EXPECT_EQ(runner_->graph_stats().replayed, 3U);
}

class PrefillCaptureCapTest : public PrefillTest {
 protected:
  void Configure(en::RunnerConfig& config) override {
    PrefillTest::Configure(config);
    config.max_prefill_capture_rows = 32;
  }
};

TEST_F(PrefillCaptureCapTest, LargePrefillChunksSkipAllGraphCaptureWhileSmallAndDecodeCapture) {
  // 64-row chunks exceed max_prefill_capture_rows (32): neither repeat capture,
  // capture-ahead nor automatic capture records a prefill graph.
  const auto a = Tokens(256, 5);
  const auto last = Prefill({{0, a}}, Caps(),
                            {.chunk_rows = 64,
                             .lookahead = 2,
                             .capture_ahead = true,
                             .prepare_ahead = false,
                             .state_only = true});
  ASSERT_EQ(last[0].size(), 1U);
  EXPECT_EQ(last[0][0].hash, Hash(a));
  ExpectPrompt(0, a);
  EXPECT_EQ(runner_->plans().graphs(), 0U);
  EXPECT_EQ(runner_->lookahead_stats().captured_first, 0U);
  EXPECT_EQ(runner_->lookahead_stats().captured_ahead, 0U);
  EXPECT_EQ(runner_->graph_stats().replayed, 0U);

  // Decode steps remain unaffected by max_prefill_capture_rows and still capture/replay.
  for (std::uint32_t step = 0; step < 3; ++step) {
    auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 256 + step, 1, 1)}),
                   {{static_cast<std::int32_t>(500 + step)}});
    ASSERT_TRUE(ran) << ran.error().what;
    EXPECT_EQ(ran->path, step == 0   ? en::RunPath::kEager
                         : step == 1 ? en::RunPath::kCaptured
                                     : en::RunPath::kReplayed);
  }

  // Prefill chunks at or below max_prefill_capture_rows (32) still capture and replay.
  const auto b = Tokens(128, 900);
  const auto small = Prefill({{1, b}}, Caps(),
                             {.chunk_rows = 32,
                              .lookahead = 2,
                              .capture_ahead = true,
                              .prepare_ahead = false,
                              .state_only = true});
  ASSERT_EQ(small[1].size(), 1U);
  EXPECT_EQ(small[1][0].hash, Hash(b));
  ExpectPrompt(1, b);
  EXPECT_GE(runner_->lookahead_stats().captured_first, 1U);
  EXPECT_GE(runner_->graph_stats().replayed, 3U);
}

TEST_F(PrefillTest, RefusedRecordingsGiveTheirChargesBack) {
  // Every capture is refused (beside a run, on a first run, ahead): the
  // prompt runs launch by launch to the same state, and once no step holds
  // them no plan keeps a graph's charge.
  source_->options().refuse_record = true;
  const auto a = Tokens(256, 5);
  const auto last = Prefill({{0, a}}, Caps(),
                            {.chunk_rows = 64,
                             .lookahead = 2,
                             .capture_ahead = true,
                             .prepare_ahead = false,
                             .state_only = true});
  ASSERT_EQ(last[0].size(), 1U);
  EXPECT_EQ(last[0][0].hash, Hash(a));
  ExpectPrompt(0, a);
  EXPECT_EQ(runner_->plans().graphs(), 0U);
  EXPECT_EQ(runner_->graph_stats().replayed, 0U);
  EXPECT_GE(runner_->graph_stats().refused, 2U);
  std::vector<llmp::memory::ReclaimCandidate> candidates;
  runner_->ReclaimCandidates(0, true, candidates);
  ASSERT_FALSE(candidates.empty());
  for (const auto& c : candidates) {
    EXPECT_EQ(c.kind, llmp::memory::ReclaimKind::kPlan);
    EXPECT_EQ(c.bytes, 4096U);  // its host bytes alone
  }
}

class PositionedPrefillTest : public PrefillTest {
 protected:
  ts::FakeSourceOptions SourceOptions() override {
    auto o = PrefillTest::SourceOptions();
    o.positioned = true;
    return o;
  }
};

TEST_F(PositionedPrefillTest, ProgramsThatTakeTheirPositionsAreNeverRecordedAhead) {
  // The prefill lookahead's every path: the chunk shape that repeats (a
  // capture on its first run), the last chunk's own shape built ahead and
  // installed after the job (a capture ahead beside the third chunk), and
  // its fresh state prepared. Positioned programs take none of the
  // recordings, and each run is positioned, including the built future's.
  const auto a = Tokens(256, 5);
  const auto last = Prefill({{0, a}}, Caps(),
                            {.chunk_rows = 64,
                             .lookahead = 2,
                             .capture_ahead = true,
                             .prepare_ahead = true,
                             .state_only = true});
  ASSERT_EQ(last[0].size(), 1U);
  EXPECT_EQ(last[0][0].hash, Hash(a));
  EXPECT_EQ(last[0][0].position, 255);
  ExpectPrompt(0, a);
  EXPECT_GE(runner_->lookahead_stats().built, 1U);
  EXPECT_EQ(runner_->lookahead_stats().captured_ahead, 0U);
  EXPECT_EQ(runner_->lookahead_stats().captured_first, 0U);
  EXPECT_EQ(runner_->plans().graphs(), 0U);
  EXPECT_EQ(runner_->graph_stats().captured, 0U);
  EXPECT_EQ(runner_->graph_stats().replayed, 0U);
  EXPECT_EQ(runner_->graph_stats().refused, 0U);
  EXPECT_EQ(source_->positioned(), 4U);
}

// A joined prompt step reports each prompt's place in it beside the step's
// joined outputs (its segment, and the rows and outputs before it), as a
// generation wave's outcomes do: none of them is dropped.
TEST_F(PrefillTest, AJoinedStepReportsEachPromptsShareOfItsOutputs) {
  auto caps = Caps();
  caps.join_prefill = true;
  caps.max_step_rows = 0;
  caps.joined_read_align = 0;
  auto composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer.has_value());
  en::PrefillOrchestrator prefill(*runner_, *composer,
                                  {.chunk_rows = 128,
                                   .lookahead = 0,
                                   .capture_ahead = false,
                                   .prepare_ahead = false,
                                   .state_only = true});
  const auto a = Tokens(30, 1);
  const auto b = Tokens(20, 2);
  const std::vector<en::PromptWork> prompts{
      {.slot = 0, .stage = 0, .tokens = a, .past = 0, .want_head = true, .all_outputs = false},
      {.slot = 1, .stage = 0, .tokens = b, .past = 0, .want_head = true, .all_outputs = false}};
  const auto report = prefill.Step(prompts);
  ASSERT_EQ(report.steps, 1U);  // one joined step
  ASSERT_EQ(report.outcomes().size(), 2U);
  for (const auto& outcome : report.outcomes()) {
    ASSERT_FALSE(outcome.refusal.has_value()) << outcome.refusal->what;
    EXPECT_TRUE(outcome.last);
    EXPECT_FALSE(outcome.outputs.empty());
  }
  // The step's joined outputs, whatever they hold (this fake's program
  // returns each owner's own), are the same step's for both.
  EXPECT_EQ(report.outcomes()[0].joined, report.outcomes()[1].joined);
  EXPECT_EQ(report.outcomes()[0].segment, 0U);
  EXPECT_EQ(report.outcomes()[0].first_row, 0U);
  EXPECT_EQ(report.outcomes()[0].first_output, 0U);
  EXPECT_EQ(report.outcomes()[1].segment, 1U);
  EXPECT_EQ(report.outcomes()[1].first_row, 30U);
  EXPECT_EQ(report.outcomes()[1].first_output, 1U);
}

TEST_F(PrefillTest, AllRowsOutputsAndCheckpointBoundaries) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer.has_value());
  en::PrefillOrchestrator prefill(*runner_, *composer,
                                  {.chunk_rows = 128,
                                   .lookahead = 0,
                                   .capture_ahead = false,
                                   .prepare_ahead = false,
                                   .state_only = true});
  const auto a = Tokens(100, 1);
  const en::PromptWork cut{.slot = 0,
                           .stage = 0,
                           .tokens = a,
                           .past = 0,
                           .want_head = true,
                           .all_outputs = true,
                           .boundary = 40};
  EXPECT_EQ(prefill.ChunkRows(cut, 0), 40U);
  EXPECT_EQ(prefill.ChunkRows(cut, 40), 60U);
  auto first = prefill.Step(std::vector{cut});
  ASSERT_FALSE(first.outcomes()[0].refusal.has_value());
  EXPECT_EQ(first.outcomes()[0].rows, 40U);
  EXPECT_TRUE(first.outcomes()[0].outputs.empty());  // a state-only cut at the boundary
  en::PromptWork rest = cut;
  rest.tokens = std::span(a).subspan(40);
  rest.past = 40;
  rest.boundary = 0;
  auto second = prefill.Step(std::vector{rest});
  ASSERT_FALSE(second.outcomes()[0].refusal.has_value());
  EXPECT_TRUE(second.outcomes()[0].last);
  const auto rows = Rows(second.outcomes()[0].outputs);
  ASSERT_EQ(rows.size(), 60U);  // every row's outputs (scoring)
  EXPECT_EQ(rows.front().position, 40);
  EXPECT_EQ(rows.back().hash, Hash(a));
}

// Generated component commits keep each owner's verified rows alive until
// that owner next runs, even if a peer runs and cache pressure intervenes.
class ComponentCommitTest : public ModelRunnerTest {
 protected:
  std::vector<en::StageState> StateStages() const override {
    auto stages = Stages();
    stages.front().layout.items[1].contract.rollback = md::Rollback::kCommit;
    return stages;
  }
  ts::FakeSourceOptions SourceOptions() override {
    auto options = ModelRunnerTest::SourceOptions();
    options.commits = true;
    return options;
  }
  void Configure(en::RunnerConfig& config) override { config.max_verify_rows = 3; }
  std::expected<en::StepReport, en::StepRefusal> Verify() {
    const std::array<std::int32_t, 3> a{11, 12, 13}, b{21, 22, 23};
    const std::array<en::SegmentWork, 2> work{{{.tokens = a}, {.tokens = b}}};
    return runner_->RunStep({.shape = Shape(pl::Phase::kVerify, {Seg(0, 0, 3, 3), Seg(1, 0, 3, 3)}),
                             .work = work,
                             .advance = false,
                             .ahead = {}});
  }
};

class ComponentCommitFirstCaptureTest : public ComponentCommitTest {
 protected:
  void Configure(en::RunnerConfig& config) override {
    ComponentCommitTest::Configure(config);
    config.capture_first_phases = 1U << static_cast<unsigned>(pl::Phase::kCommit);
  }
};

TEST_F(ComponentCommitFirstCaptureTest, FirstCommitCapturesOnFirstExecution) {
  auto v1 = Verify();
  ASSERT_TRUE(v1) << v1.error().what;
  ASSERT_TRUE(runner_->slots().Accept(0, 1));
  ASSERT_TRUE(runner_->slots().Accept(1, 1));
  EXPECT_EQ(runner_->plans().graphs(), 0U);
  auto d1 = Run(Shape(pl::Phase::kDecode, {Seg(0, 1, 1, 1)}), {{14}});
  ASSERT_TRUE(d1) << d1.error().what;
  // First execution of slot 0's kCommit captures its graph immediately.
  EXPECT_EQ(runner_->plans().graphs(), 1U);
  auto d2 = Run(Shape(pl::Phase::kDecode, {Seg(1, 1, 1, 1)}), {{24}});
  ASSERT_TRUE(d2) << d2.error().what;
  EXPECT_EQ(runner_->plans().graphs(), 2U);
}

TEST_F(ComponentCommitTest, PrewarmHotPlansLowersAndCapturesBeforeFirstRun) {
  const pl::StepShape verify_shape = Shape(pl::Phase::kVerify, {Seg(0, 0, 3, 3), Seg(1, 0, 3, 3)});
  const pl::StepShape commit_shape{
      .stage = 0,
      .phase = pl::Phase::kCommit,
      .segments = {{.slot = 0, .rows = 3, .past = 0, .read_cells = kContext, .want_head = false}},
      .row_invariant = false};
  const pl::StepShape decode_shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
  const std::array<en::ModelRunner::PrewarmItem, 3> items{{
      {.shape = verify_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kFull},
      {.shape = commit_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kFull},
      {.shape = decode_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kBody},
  }};
  const auto report = runner_->PrewarmHotPlans(items);
  ASSERT_TRUE(report) << report.error();
  EXPECT_EQ(report->planned, 3U);
  EXPECT_EQ(report->captured, 3U);
  EXPECT_EQ(report->skipped, 0U);
  EXPECT_EQ(runner_->plans().graphs(), 3U);
  EXPECT_EQ(runner_->share_stats().refused, 0U);
  EXPECT_TRUE(runner_->coverage().first_violation.empty());

  // Idempotent on repeat.
  const auto again = runner_->PrewarmHotPlans(items);
  ASSERT_TRUE(again) << again.error();
  EXPECT_EQ(again->planned, 0U);
  EXPECT_EQ(again->captured, 0U);

  // First Verify() immediately replays the pre-captured graph.
  auto v1 = Verify();
  ASSERT_TRUE(v1) << v1.error().what;
  EXPECT_EQ(v1->path, en::RunPath::kReplayed);
  EXPECT_EQ(runner_->graph_stats().replayed, 1U);
  EXPECT_EQ(runner_->graph_stats().captured, 0U);
}

// A stop asked before each item (M6 P5's deferred prewarm) and between an
// item's lowering and its capture (P5b's finer stop): true ends the prewarm
// there, what it built kept (a lowered plan without its graph too); the next
// call resumes, finding those.
TEST_F(ComponentCommitTest, PrewarmHotPlansStopsBetweenItemsAndResumes) {
  const pl::StepShape verify_shape = Shape(pl::Phase::kVerify, {Seg(0, 0, 3, 3), Seg(1, 0, 3, 3)});
  const pl::StepShape decode_shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
  const std::array<en::ModelRunner::PrewarmItem, 2> items{{
      {.shape = verify_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kFull},
      {.shape = decode_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kBody},
  }};
  const auto none = runner_->PrewarmHotPlans(items, [] { return true; });
  ASSERT_TRUE(none) << none.error();
  EXPECT_TRUE(none->stopped);
  EXPECT_EQ(none->planned, 0U);
  EXPECT_EQ(runner_->plans().graphs(), 0U);

  // Work arriving during the first lowering: its capture waits.
  int asked = 0;
  const auto lowered = runner_->PrewarmHotPlans(items, [&] { return ++asked > 1; });
  ASSERT_TRUE(lowered) << lowered.error();
  EXPECT_TRUE(lowered->stopped);
  EXPECT_EQ(asked, 2);
  EXPECT_EQ(lowered->planned, 1U);
  EXPECT_EQ(lowered->captured, 0U);
  EXPECT_EQ(runner_->plans().graphs(), 0U);

  // Resumed, its plan found built (no second ask before its capture), the
  // capture made; work arriving before the next item stops there.
  asked = 0;
  const auto first = runner_->PrewarmHotPlans(items, [&] { return ++asked > 1; });
  ASSERT_TRUE(first) << first.error();
  EXPECT_TRUE(first->stopped);
  EXPECT_EQ(asked, 2);
  EXPECT_EQ(first->planned, 0U);
  EXPECT_EQ(first->captured, 1U);
  EXPECT_EQ(runner_->plans().graphs(), 1U);

  const auto rest = runner_->PrewarmHotPlans(items, [] { return false; });
  ASSERT_TRUE(rest) << rest.error();
  EXPECT_FALSE(rest->stopped);
  EXPECT_EQ(rest->planned, 1U);  // the decode plan; the verify one found as built
  EXPECT_EQ(rest->captured, 1U);
  EXPECT_EQ(runner_->plans().graphs(), 2U);
}

TEST_F(ComponentCommitTest, PrewarmHotPlansRespectsHostFloorHeadroom) {
  node_.SetHostFloor(0);
  const pl::StepShape verify_shape = Shape(pl::Phase::kVerify, {Seg(0, 0, 3, 3), Seg(1, 0, 3, 3)});
  const std::array<en::ModelRunner::PrewarmItem, 1> items{{
      {.shape = verify_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kFull},
  }};
  const auto report = runner_->PrewarmHotPlans(items);
  ASSERT_TRUE(report) << report.error();
  EXPECT_EQ(report->captured, 0U);
  EXPECT_GE(report->skipped, 1U);
}

class LargeBudgetComponentCommitTest : public ComponentCommitTest {
 protected:
  std::uint64_t BudgetExtents() const override { return 512; }  // 1 GiB > 512 MiB reserve
};

TEST_F(LargeBudgetComponentCommitTest, PrewarmHotPlansUsesFreeBudgetHeadroomBeyondHostFloor) {
  node_.SetHostFloor(0);
  const pl::StepShape verify_shape = Shape(pl::Phase::kVerify, {Seg(0, 0, 3, 3), Seg(1, 0, 3, 3)});
  const pl::StepShape decode_shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
  const std::array<en::ModelRunner::PrewarmItem, 2> items{{
      {.shape = verify_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kFull},
      {.shape = decode_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kBody},
  }};
  const auto report = runner_->PrewarmHotPlans(items);
  ASSERT_TRUE(report) << report.error();
  EXPECT_EQ(report->planned, 2U);
  EXPECT_EQ(report->captured, 2U);
  EXPECT_EQ(report->skipped, 0U);
  EXPECT_EQ(runner_->plans().reclaimed_plans(), 0U);
  EXPECT_EQ(runner_->plans().reclaimed_graphs(), 0U);
}

TEST_F(ComponentCommitTest, PrewarmHotPlansPropagatesHardCaptureErrorAndFaultsRunner) {
  source_->options().fail_record = kn::StepError::kUnknown;
  const pl::StepShape decode_shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
  const std::array<en::ModelRunner::PrewarmItem, 1> items{{
      {.shape = decode_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kFull},
  }};
  const auto report = runner_->PrewarmHotPlans(items);
  EXPECT_FALSE(report.has_value());
  EXPECT_TRUE(runner_->slots().faulted());
}

TEST(ComponentCommitDeathTest, PrewarmHotPlansPropagatesStreamSubmissionErrorAndFaultsRunner) {
  // Destroying the compute stream leaves TearDown unable to fence it (so
  // backing stays intentionally pinned until process exit); construct the
  // fixture inside the child so fork() runs single-threaded with no live
  // PagedNode worker threads.
  EXPECT_EXIT(
      ([] {
        struct Probe final : ComponentCommitTest {
          void TestBody() override {}
          void Run() {
            SetUp();
            if (HasFatalFailure()) return;
            ASSERT_TRUE(node_.execution().DestroyStream(node_.stream(0)).has_value());
            const pl::StepShape decode_shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
            const std::array<en::ModelRunner::PrewarmItem, 1> items{{
                {.shape = decode_shape, .capture = en::ModelRunner::PrewarmItem::Capture::kFull},
            }};
            const auto report = runner_->PrewarmHotPlans(items);
            ASSERT_FALSE(report.has_value());
            EXPECT_NE(report.error().find("stream submission"), std::string::npos)
                << report.error();
            EXPECT_TRUE(runner_->slots().faulted());
          }
        };
        auto* probe = new Probe;
        probe->Run();
        std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
      }()),
      ::testing::ExitedWithCode(0), "");
}

// A runner with one paged row table (a PLE-style gathered weight) over a
// published v1 artifact.
class RowTableRunnerTest : public ModelRunnerTest {
 protected:
  format::TensorFormat table_format_{.encoding = format::Encoding::kF32,
                                     .layout = format::Layout::kDense,
                                     .shape = {.ne = {16, 64, 1, 1}, .rank = 2}};
  const ir::WeightRef table_ref_{.role = 17};

  std::vector<pl::StepShape> SetupShapes() override {
    return {Shape(pl::Phase::kDecode, {Seg(0, 0, 4, 4)})};
  }
  void Configure(en::RunnerConfig& config) override {
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    llmp::test::V1Plan plan;
    plan.groups = {{.kind = llmp::artifact::GroupKind::kGlobal,
                    .resources = {{.name = "table", .format = table_format_, .rows = true}}}};
    auto weights = std::make_unique<en::PagedWeights>();
    // One store a test: tests run in parallel, and each publishes its own.
    const auto store = std::filesystem::path(scratch) /
                       (std::string("row-table-") +
                        ::testing::UnitTest::GetInstance()->current_test_info()->test_suite_name() +
                        "-" + ::testing::UnitTest::GetInstance()->current_test_info()->name());
    ASSERT_TRUE(weights->Open(llmp::test::Publish(store, llmp::test::Render(plan))));
    config.weights.push_back(
        {.weights = std::move(weights), .places = {en::GroupPlace::kNone}, .slabs = {}});
    config.row_tables.push_back({.weight = table_ref_,
                                 .resource = 0,
                                 .format = table_format_,
                                 .part = format::PartRole::kData,
                                 .rows_per_token = 1});
  }
};

// A row table's own ring for its tests: reads complete at once, or, while
// `hold` is set, are kept in flight (a stalled drive), and complete when it
// clears. It notes whether a read was submitted while completions of reads
// that stalled had not been harvested yet (their tokens would be taken for
// the new plan's).
class StallingRowStorage final : public llmp::providers::Storage {
 public:
  struct Shared {
    bool hold = false;
    std::uint64_t submitted = 0, stale_harvested = 0;
    bool mixed = false;
  };
  explicit StallingRowStorage(std::shared_ptr<Shared> shared) : shared_(std::move(shared)) {}
  std::size_t depth() const override { return 64; }
  std::size_t in_flight() const override { return held_.size() + done_.size(); }
  llmp::providers::Submission Submit(const llmp::providers::IoRequest& request) override {
    ++shared_->submitted;
    const bool stale_pending =
        !held_.empty() || std::ranges::any_of(done_, [](const Done& d) { return d.stale; });
    if (stale_pending) shared_->mixed = true;
    std::memset(request.memory, 0x2A, request.length);
    const Done read{.completion = {.token = request.token, .result = std::int64_t{request.length}},
                    .stale = shared_->hold};
    (shared_->hold ? held_ : done_).push_back(read);
    return llmp::providers::Submission::kAccepted;
  }
  llmp::providers::Submission Cancel(std::uint64_t /*token*/) override {
    return llmp::providers::Submission::kNotStarted;
  }
  std::size_t Harvest(std::span<llmp::providers::IoCompletion> out, bool /*wait*/) override {
    if (!shared_->hold) {
      done_.insert(done_.end(), held_.begin(), held_.end());
      held_.clear();
    }
    const std::size_t n = std::min(out.size(), done_.size());
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = done_[i].completion;
      if (done_[i].stale) ++shared_->stale_harvested;
    }
    done_.erase(done_.begin(), done_.begin() + static_cast<std::ptrdiff_t>(n));
    return n;
  }
  void Wake() override {}

 private:
  struct Done {
    llmp::providers::IoCompletion completion;
    bool stale = false;  // submitted while held: an earlier plan's
  };
  std::shared_ptr<Shared> shared_;
  std::vector<Done> held_, done_;
};

// A row table whose reads stall (A7): the step that gave up on them is
// refused, the table stays refused while they are still in flight, and once
// their completions land, they are harvested and discarded, so the next step
// (or a recovery's fence) serves again.
class RowTableStallTest : public RowTableRunnerTest {
 protected:
  std::shared_ptr<StallingRowStorage::Shared> storage_ =
      std::make_shared<StallingRowStorage::Shared>();
  std::vector<std::int32_t> history_ = Tokens(16, 3);
  ts::FakeSourceOptions SourceOptions() override {
    auto options = RowTableRunnerTest::SourceOptions();
    options.extra_inputs = [](const pl::StepShape& shape) {
      std::uint64_t rows = 0;
      for (const auto& segment : shape.segments) rows += segment.rows;
      return std::vector<kn::InputSlot>{
          {.bytes = rows * sizeof(std::int32_t), .kind = kn::InputKind::kSideRows}};
    };
    options.side_rows = [](std::uint16_t, std::uint16_t, std::span<const std::int32_t> history,
                           std::uint32_t position, std::span<std::int32_t> out) -> en::Status {
      if (position >= history.size() || out.size() != 1) return std::unexpected("side rows");
      out[0] = history[position] % 64;
      return {};
    };
    return options;
  }
  void Configure(en::RunnerConfig& config) override {
    RowTableRunnerTest::Configure(config);
    config.row_storage =
        [shared = storage_](
            std::size_t) -> std::expected<std::unique_ptr<llmp::providers::Storage>, std::string> {
      return std::make_unique<StallingRowStorage>(shared);
    };
    config.row_read_stall = std::chrono::milliseconds(50);
  }
  std::expected<en::StepReport, en::StepRefusal> Step(std::uint32_t past) {
    const std::array work{en::SegmentWork{
        .tokens = std::span(history_).subspan(past, 4), .bytes = {}, .history = history_}};
    return runner_->RunStep({.shape = Shape(pl::Phase::kDecode, {Seg(0, past, 4, 4)}),
                             .work = work,
                             .step_bytes = {},
                             .advance = true,
                             .ahead = {}});
  }
};

TEST_F(RowTableStallTest, StalledReadsAreHarvestedThenTheTableServesAgain) {
  storage_->hold = true;
  auto stalled = Step(0);
  ASSERT_FALSE(stalled);
  EXPECT_FALSE(stalled.error().clean);
  EXPECT_TRUE(runner_->unproven());
  EXPECT_EQ(runner_->slots().positions(0), 0U);
  // Still in flight: the table refuses, its ring and landing untouched.
  const auto submitted = storage_->submitted;
  auto refused = Step(0);
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().what.find("unproven completion"), std::string::npos)
      << refused.error().what;
  EXPECT_EQ(storage_->submitted, submitted);
  // The reads land: harvested and discarded before the ring is used again.
  storage_->hold = false;
  auto served = Step(0);
  ASSERT_TRUE(served) << served.error().what;
  EXPECT_GT(storage_->stale_harvested, 0U);
  EXPECT_FALSE(storage_->mixed);
  EXPECT_FALSE(runner_->unproven());
  EXPECT_EQ(runner_->slots().positions(0), 4U);
}

TEST_F(RowTableStallTest, ARecoverysFenceHarvestsLandedReadsAndTheNextStepServes) {
  storage_->hold = true;
  ASSERT_FALSE(Step(0));
  storage_->hold = false;
  // D-102's rung 2: the fence's acknowledgement settles the landed reads.
  ASSERT_TRUE(node_.RecoverAfterFence(*runner_));
  EXPECT_FALSE(runner_->unproven());
  EXPECT_GT(storage_->stale_harvested, 0U);
  auto recovered = runner_->slots().RecoverInPlace({});
  ASSERT_TRUE(recovered) << recovered.error();
  ASSERT_TRUE(runner_->slots().SelectSlots(std::vector<std::uint32_t>{0, 1, 2}));
  ASSERT_TRUE(node_.BeginRequest(0, runner_->slots().execution(), "test request"));
  auto served = Step(0);
  ASSERT_TRUE(served) << served.error().what;
  EXPECT_FALSE(storage_->mixed);
}

TEST_F(RowTableStallTest, OverlappedPlePrefetchMatchesSyncAndHandlesCancellation) {
  const std::vector<std::int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8};
  const auto run_chunk = [&](std::uint8_t slot, std::uint32_t past) {
    const std::array work{en::SegmentWork{
        .tokens = std::span(tokens).subspan(past, 4), .bytes = {}, .history = tokens}};
    return runner_->RunStep({.shape = Shape(pl::Phase::kDecode, {Seg(slot, past, 4, 4)}),
                             .work = work,
                             .step_bytes = {},
                             .advance = true,
                             .ahead = {}});
  };
  const auto expect_same_payload = [](const en::StepReport& got, const en::StepReport& want) {
    const auto got_rows = Rows(got.outputs[0]);
    const auto want_rows = Rows(want.outputs[0]);
    ASSERT_EQ(got_rows.size(), want_rows.size());
    for (std::size_t i = 0; i < got_rows.size(); ++i) {
      EXPECT_EQ(got_rows[i].token, want_rows[i].token);
      EXPECT_EQ(got_rows[i].cells, want_rows[i].cells);
      EXPECT_EQ(got_rows[i].hash, want_rows[i].hash);
    }
  };

  // Synchronous baseline on slot 0 (chunks 0 and 1, no prefetch).
  auto sync0 = run_chunk(0, 0);
  ASSERT_TRUE(sync0) << sync0.error().what;
  auto sync1 = run_chunk(0, 4);
  ASSERT_TRUE(sync1) << sync1.error().what;

  // Overlapped path on slot 1: start Chunk 0 prefetch early, schedule Chunk 1
  // prefetch to run inside Chunk 0's `meanwhile` overlap window.
  en::StepTransaction::StartUpcomingPlePrefetch(*runner_, 0, tokens, 0, 4);
  const auto submitted_after_start = storage_->submitted;
  EXPECT_GT(submitted_after_start, 0U);

  en::StepTransaction::ScheduleUpcomingPlePrefetch(*runner_, 0, tokens, 4, 4);
  auto ov0 = run_chunk(1, 0);
  en::StepTransaction::ClearUpcomingPlePrefetch(*runner_);
  ASSERT_TRUE(ov0) << ov0.error().what;
  expect_same_payload(*ov0, *sync0);

  const auto submitted_before_chunk1 = storage_->submitted;
  auto ov1 = run_chunk(1, 4);
  ASSERT_TRUE(ov1) << ov1.error().what;
  expect_same_payload(*ov1, *sync1);
  // Chunk 1 should have been served from the prefetched landing with no new reads.
  EXPECT_EQ(storage_->submitted, submitted_before_chunk1);

  // Cancellation safety: scheduling and clearing before a step leaves no
  // dangling reference and the next step succeeds cleanly on slot 2.
  {
    std::vector<std::int32_t> ephemeral{9, 10, 11, 12, 13, 14, 15, 16};
    en::StepTransaction::ScheduleUpcomingPlePrefetch(*runner_, 0, ephemeral, 4, 4);
    en::StepTransaction::ClearUpcomingPlePrefetch(*runner_);
  }
  auto after_cancel = run_chunk(2, 0);
  ASSERT_TRUE(after_cancel) << after_cancel.error().what;
  expect_same_payload(*after_cancel, *sync0);
}

// A row table's read-ahead outlives the step that planned its reads when
// they stall (the plan is the step's, the read-ahead the table's): it keeps
// its own copy of the reads, so whatever then takes the plan's place (here
// a longer plan in the same object) adds no submissions to the stalled
// ring. Without that copy, the harvest that ends the stall would submit the
// new plan's tail into the old landing.
TEST(RowTableReadAheadTest, StalledReadsNeverReferToTheirStepsPlan) {
  auto shared = std::make_shared<StallingRowStorage::Shared>();
  StallingRowStorage storage(shared);
  std::vector<std::byte> landing(8 * en::kPleBlock);
  const auto read = [](std::uint64_t i) {
    return en::PleRead{
        .file_offset = i * en::kPleBlock, .length = en::kPleBlock, .landing = i * en::kPleBlock};
  };
  auto plan = std::make_unique<en::PleRowPlan>();
  for (std::uint64_t i = 0; i < 2; ++i) plan->reads.push_back(read(i));
  en::PleRowReadAhead ahead;
  ahead.Reserve(8);
  shared->hold = true;
  ahead.Begin(storage, 3, *plan, landing.data());
  ASSERT_EQ(shared->submitted, 2U);
  ASSERT_FALSE(ahead.Wait(std::chrono::milliseconds(1)));  // stalled
  ahead.Cancel();
  EXPECT_TRUE(ahead.active());
  // The step ends and its plan's storage is reused for a longer plan.
  for (std::uint64_t i = 2; i < 8; ++i) plan->reads.push_back(read(i));
  shared->hold = false;
  EXPECT_TRUE(ahead.Pump());
  EXPECT_FALSE(ahead.active());
  EXPECT_EQ(shared->submitted, 2U);
  EXPECT_EQ(storage.in_flight(), 0U);
  EXPECT_TRUE(ahead.Wait(std::chrono::milliseconds(1)));  // both reads were whole
  plan.reset();
  ahead.Cancel();  // nothing of the plan is read after it is gone
  EXPECT_FALSE(ahead.active());
}

class DiscreteRowTableHostBudgetTest : public RowTableRunnerTest {
 protected:
  void SetUp() override {
    llmp::providers::fake::ConfigureFakeDevice({.capacity = Bytes(std::uint64_t{16} << 30U),
                                                .unified = false,
                                                .free = Bytes(std::uint64_t{15} << 30U)});
    RowTableRunnerTest::SetUp();
  }
  void TearDown() override {
    RowTableRunnerTest::TearDown();
    llmp::providers::fake::ConfigureFakeDevice({});
  }
  void Configure(en::RunnerConfig& config) override {
    RowTableRunnerTest::Configure(config);
    config.row_table_budget = std::uint64_t{64} << 30U;
    config.row_table_host_budget = std::uint64_t{0};
  }
};

TEST_F(DiscreteRowTableHostBudgetTest, ZeroHostBudgetAllocatesNoBlockCacheInsteadOfFallingBack) {
  ASSERT_FALSE(node_.unified_memory());
  ASSERT_NE(node_.host_domain(), node_.domain());
  // RowTableRunnerTest has 1 row table of 64 rows x 64 B (4 KiB), 4 lookups.
  constexpr std::uint64_t kRowBytes = 64;
  constexpr std::uint64_t kTableBytes = 64 * kRowBytes;
  constexpr std::uint64_t kLanding = en::PlePrefillLandingBytes(4, kRowBytes, kTableBytes);
  constexpr std::uint64_t kPrefetch = std::min(en::PleLandingBound(4, kRowBytes), kLanding);
  constexpr std::uint64_t kTotalLandings = kLanding + 2 * kPrefetch;
  constexpr std::uint64_t kExpectedLandingAlloc = kTotalLandings + en::kPleBlock - 1;
  constexpr std::uint64_t kExpectedSourcesAlloc = 256;  // 4 * 8 + 4 = 36 -> 256 B min
  // Verify that falling back to row_table_budget (64 GiB) WOULD allocate a nonzero block cache.
  ASSERT_GT(en::PleProportionalBlockCacheBytes(
                kTableBytes, kTableBytes,
                en::PleBlockCachePoolBytes(std::uint64_t{64} << 30U, kTotalLandings)),
            0U);
  std::uint64_t host_occ = 0;
  ASSERT_TRUE(node_.Call(
      [&]() -> en::Status {
        host_occ = node_.catalog().OccupancyOf(node_.host_domain()).Total().value();
        return {};
      },
      "reading discrete host-domain occupancy"));
  // row_table_host_budget = 0 must yield 0 block cache, never falling back to row_table_budget.
  EXPECT_EQ(host_occ, kExpectedLandingAlloc + kExpectedSourcesAlloc);
}

TEST_F(ComponentCommitTest, JoinedSavesSurviveAPeerStepAndLatePreparationFailure) {
  auto verified = Verify();
  ASSERT_TRUE(verified) << verified.error().what;
  ASSERT_TRUE(runner_->slots().Accept(0, 1));
  ASSERT_TRUE(runner_->slots().Accept(1, 2));
  // An unrelated owner's work may reuse all transient activations.
  ASSERT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(2, 0, 1, 1)}), {{99}}));
  const auto next = Shape(pl::Phase::kDecode, {Seg(0, 1, 1, 1), Seg(1, 2, 1, 1)});
  source_->options().refuse_build = [](const pl::StepShape& shape) {
    return shape.phase == pl::Phase::kCommit && shape.segments.front().slot == 1;
  };
  const auto before = source_->executed();
  en::StepAhead ahead;
  std::array<std::optional<pl::StepShape>, 2> predictions{};
  ahead.prepare = true;
  predictions[0] = Shape(pl::Phase::kPrefill, {Seg(0, 510, 4, 1)});
  auto paid_prediction =
      runner_->Predict(predictions, ahead.build, ahead.capture_ahead, ahead.prepare);
  ASSERT_TRUE(paid_prediction) << ts::Failed(paid_prediction).value_or("");
  ahead = std::move(*paid_prediction);
  auto refused = Run(next, {{14}, {24}}, ahead);
  ASSERT_FALSE(refused);
  EXPECT_TRUE(refused.error().clean);
  EXPECT_EQ(source_->executed(), before);
  EXPECT_FALSE(runner_->slots().live(0, 0).preparing());
  EXPECT_GT(runner_->slots().live(0, 0).preparation_stats().attempted, 0U);
  EXPECT_TRUE(runner_->slots().live(0, 0).owed());
  EXPECT_TRUE(runner_->slots().live(1, 0).owed());
  EXPECT_EQ(runner_->slots().positions(0), 1U);
  EXPECT_EQ(runner_->slots().positions(1), 2U);
  source_->options().refuse_build = {};
  // Reclaim every eligible plan while the later commit is built. The
  // prepared earlier commit and current step must remain pinned.
  source_->options().on_build = [&](const pl::StepShape&, bool measuring) {
    if (measuring) return;
    std::vector<llmp::memory::ReclaimCandidate> candidates;
    runner_->ReclaimCandidates(0, true, candidates);
    for (const auto& c : candidates) (void)runner_->Reclaim(c.kind, c.id);
  };
  auto retried = Run(next, {{14}, {24}});
  ASSERT_TRUE(retried) << retried.error().what;
  ASSERT_EQ(retried->outputs.size(), 2U);
  EXPECT_EQ(Rows(retried->outputs[0]).front().hash, Hash(std::array<std::int32_t, 2>{11, 14}));
  EXPECT_EQ(Rows(retried->outputs[1]).front().hash, Hash(std::array<std::int32_t, 3>{21, 22, 24}));
  EXPECT_FALSE(runner_->slots().live(0, 0).owed());
  EXPECT_FALSE(runner_->slots().live(1, 0).owed());
}

TEST_F(ComponentCommitTest, SettlingAnOwnerPreparesItsCommitUnderPlanPressure) {
  ASSERT_TRUE(Verify());
  ASSERT_TRUE(runner_->slots().Accept(0, 2));
  ASSERT_TRUE(runner_->slots().DiscardVerify(1));
  source_->options().on_build = [&](const pl::StepShape&, bool measuring) {
    if (measuring) return;
    std::vector<llmp::memory::ReclaimCandidate> candidates;
    runner_->ReclaimCandidates(0, true, candidates);
    for (const auto& c : candidates) (void)runner_->Reclaim(c.kind, c.id);
  };
  ASSERT_TRUE(runner_->slots().Settle(0));
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 2, 1, 1)}), {{14}});
  ASSERT_TRUE(ran) << ran.error().what;
  EXPECT_EQ(Rows(ran->outputs[0]).front().hash, Hash(std::array<std::int32_t, 3>{11, 12, 14}));
}

TEST_F(ComponentCommitTest, CommitInputsStayDistinctThroughCaptureAndReplay) {
  std::array<std::uint64_t, 2> hashes{};
  for (std::uint32_t round = 0; round < 4; ++round) {
    const std::array<std::int32_t, 3> a{101 + static_cast<std::int32_t>(round), 202, 303};
    const std::array<std::int32_t, 3> b{404 + static_cast<std::int32_t>(round), 505, 606};
    const std::array<en::SegmentWork, 2> work{{{.tokens = a}, {.tokens = b}}};
    const auto past0 = runner_->slots().positions(0), past1 = runner_->slots().positions(1);
    auto verified = runner_->RunStep(
        {.shape = Shape(pl::Phase::kVerify, {Seg(0, past0, 3, 3), Seg(1, past1, 3, 3)}),
         .work = work,
         .advance = false,
         .ahead = {}});
    ASSERT_TRUE(verified) << verified.error().what;
    ASSERT_TRUE(runner_->slots().Accept(0, 1));
    ASSERT_TRUE(runner_->slots().Accept(1, 2));
    hashes[0] = ts::FakeHash(hashes[0], a[0]);
    hashes[1] = ts::FakeHash(ts::FakeHash(hashes[1], b[0]), b[1]);
    const auto ran =
        Run(Shape(pl::Phase::kDecode, {Seg(0, past0 + 1, 1, 1), Seg(1, past1 + 2, 1, 1)}),
            {{707}, {808}});
    ASSERT_TRUE(ran) << ran.error().what;
    hashes[0] = ts::FakeHash(hashes[0], 707);
    hashes[1] = ts::FakeHash(hashes[1], 808);
    EXPECT_EQ(Rows(ran->outputs[0]).front().hash, hashes[0]);
    EXPECT_EQ(Rows(ran->outputs[1]).front().hash, hashes[1]);
  }
  // Two current-step shapes plus two distinct owner commits, all captured.
  EXPECT_GE(runner_->plans().graphs(), 4U);
}

TEST_F(ComponentCommitTest, AnInternalCommitCannotBeCapturedAhead) {
  en::StepAhead ahead;
  std::array<std::optional<pl::StepShape>, 2> predictions{};
  predictions[0] = Shape(pl::Phase::kCommit, {Seg(0, 0, 1, 0)});
  ahead.build = 1;
  ahead.capture_ahead = true;
  auto paid_prediction =
      runner_->Predict(predictions, ahead.build, ahead.capture_ahead, ahead.prepare);
  ASSERT_TRUE(paid_prediction) << ts::Failed(paid_prediction).value_or("");
  ahead = std::move(*paid_prediction);
  const auto before = source_->queued();
  auto refused = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{17}}, ahead);
  ASSERT_FALSE(refused);
  EXPECT_TRUE(refused.error().clean);
  EXPECT_EQ(source_->queued(), before);
  EXPECT_EQ(runner_->slots().positions(0), 0U);
}

TEST_F(ComponentCommitTest, AnInternalCommitCannotRunWithoutTheOwedFlow) {
  const auto before = source_->queued();
  const auto refused = Run(Shape(pl::Phase::kCommit, {Seg(0, 0, 1, 0)}), {{17}});
  ASSERT_FALSE(refused);
  EXPECT_TRUE(refused.error().clean);
  EXPECT_EQ(source_->queued(), before);
  EXPECT_EQ(runner_->slots().positions(0), 0U);
  EXPECT_FALSE(runner_->slots().live(0, 0).owed());
}

TEST_F(ModelRunnerTest, PhysicalAlignmentFactsMatchMeasurementAndExecutionBindings) {
  const auto base_alignment = node_.memory().ReservationAlignment().value();
  ASSERT_NE(base_alignment, 0U);
  const auto check = [&] {
    for (const auto& built : source_->built()) {
      EXPECT_EQ(built.activation_alignment, base_alignment);
      EXPECT_TRUE(built.bound_alignments_hold);
      EXPECT_TRUE(built.invalid_alignment_refs_unknown);
      const auto& layout = runner_->slots().layout(built.shape.stage);
      ASSERT_EQ(built.state_alignments.size(), built.shape.segments.size() * layout.items.size());
      std::size_t at = 0;
      for (const auto& owner : built.shape.segments) {
        (void)owner;
        for (const auto& item : layout.items)
          EXPECT_EQ(built.state_alignments[at++], std::gcd(base_alignment, item.offset));
      }
    }
  };
  check();
  auto ran = Run(Shape(pl::Phase::kPrefill, {Seg(1, 0, 3, 1)}), {Tokens(3, 42)});
  ASSERT_TRUE(ran) << ran.error().what;
  ASSERT_FALSE(source_->built().back().measuring);
  check();
}

TEST_F(ModelRunnerTest, PaidPredictionOwnsCopiesAndRefundsOnlyAfterTheLastRelease) {
  auto warm = runner_->PayHostMetadata(1);
  ASSERT_TRUE(warm);
  warm->Reset();
  const auto before = node_.host_counted();
  std::array<std::optional<pl::StepShape>, 1> shapes{Shape(pl::Phase::kDecode, {Seg(0, 9, 1, 1)})};
  auto paid = runner_->Predict(shapes, 1, true, true);
  ASSERT_TRUE(paid) << ts::Failed(paid).value_or("");
  auto owner = std::move(*paid);
  const auto bytes = owner.paid_bytes();
  EXPECT_GT(bytes, sizeof(pl::StepShape));
  EXPECT_EQ(node_.host_counted(), before + bytes);
  auto retained = owner;
  shapes[0]->segments[0].past = 99;
  EXPECT_EQ(retained.shapes()[0]->segments[0].past, 9U);
  auto* self = &retained;
  retained = std::move(*self);
  ASSERT_EQ(retained.shapes().size(), 1U);
  owner = {};
  EXPECT_EQ(node_.host_counted(), before + bytes);
  std::thread release([owned = std::move(retained)]() mutable { owned = {}; });
  release.join();
  EXPECT_EQ(node_.host_counted(), before);
}

TEST_F(ModelRunnerTest, DynamicLookaheadBuildsTwelveDistinctPaidCandidates) {
  source_->options().shape_parameters = [](const pl::StepShape& shape,
                                           md::ShapeParameterSink& sink) {
    sink.push_back(shape.segments.front().past);
  };
  std::vector<std::optional<pl::StepShape>> shapes;
  for (std::uint32_t i = 1; i <= 12; ++i)
    shapes.emplace_back(Shape(pl::Phase::kDecode, {Seg(0, i, 1, 1)}));
  auto ahead = runner_->Predict(shapes, 12);
  ASSERT_TRUE(ahead) << ts::Failed(ahead).value_or("");
  const auto before = runner_->lookahead_stats();
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{17}}, *ahead);
  ASSERT_TRUE(ran) << ran.error().what;
  EXPECT_EQ(ran->built_ahead, 12U);
  EXPECT_EQ(ran->cached_ahead, 12U);
  EXPECT_EQ(runner_->lookahead_stats().attempted - before.attempted, 12U);
  EXPECT_EQ(runner_->slots().positions(0), 1U);
}

TEST_F(ModelRunnerTest, AChangedShapeEmitterRefusesBeforeBuildOrPublication) {
  std::size_t emits = 0;
  source_->options().shape_parameters = [&](const pl::StepShape&, md::ShapeParameterSink& sink) {
    sink.push_back(1);
    if (++emits % 2 == 0) sink.push_back(2);
  };
  const auto built = source_->built().size();
  const auto plans = runner_->plans().size();
  const auto tensors = runner_->coverage().tensors;
  auto ran = Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{17}});
  ASSERT_FALSE(ran);
  EXPECT_TRUE(ran.error().clean);
  EXPECT_NE(ran.error().what.find("emitter changed"), std::string::npos);
  EXPECT_EQ(source_->built().size(), built);
  EXPECT_EQ(runner_->plans().size(), plans);
  EXPECT_EQ(runner_->coverage().tensors, tensors);
  EXPECT_EQ(runner_->slots().positions(0), 0U);
}

TEST_F(PrefillTest, PredictionPreservesDepthAlternativesBeyondEightWithoutSpecializationGuesses) {
  auto caps = Caps();
  caps.max_step_rows = 512;
  auto composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {});
  const std::array<en::PrefillUnit, 1> units{{{.current = ::Prefill(0, 60, 4),
                                               .work = {},
                                               .next = {},
                                               .prompt_end = 64,
                                               .remaining = 64,
                                               .generation_expected = true}}};
  en::PrefillContinuation continuation{
      .speculate = true, .row_invariant = true, .verify_rows = 12, .min_verify_rows = 1};
  auto ahead = prefill.Predict(units, {}, continuation, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(ahead) << ts::Failed(ahead).value_or("");
  ASSERT_EQ(ahead->shapes().size(), 12U);
  for (std::size_t i = 0; i < ahead->shapes().size(); ++i) {
    const auto& shape = *ahead->shapes()[i];
    EXPECT_EQ(shape.phase, pl::Phase::kVerify);
    EXPECT_EQ(shape.segments[0].rows, 12U - i);
    EXPECT_EQ(shape.segments[0].past, 64U);  // Unknown provider supplies no invented boundary.
  }
}

TEST_F(PrefillTest, PredictionRestrictsNonRowInvariantVerifyWidthsToCanonicalAndDrafter) {
  auto caps = Caps();
  caps.max_step_rows = 512;
  auto composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {});
  const std::array<en::PrefillUnit, 1> units{{{.current = ::Prefill(0, 60, 4),
                                               .work = {},
                                               .next = {},
                                               .prompt_end = 64,
                                               .remaining = 64,
                                               .generation_expected = true}}};
  const auto collect_rows = [&](std::uint32_t drafter_verify_rows) {
    en::PrefillContinuation continuation{.speculate = true,
                                         .row_invariant = false,
                                         .verify_rows = 16,
                                         .min_verify_rows = 1,
                                         .drafter_verify_rows = drafter_verify_rows};
    auto ahead = prefill.Predict(units, {}, continuation, std::array<std::size_t, 1>{0});
    EXPECT_TRUE(ahead) << ts::Failed(ahead).value_or("");
    std::vector<std::uint32_t> rows;
    if (ahead) {
      for (const auto& shape : ahead->shapes()) {
        EXPECT_EQ(shape->phase, pl::Phase::kVerify);
        rows.push_back(shape->segments[0].rows);
      }
    }
    return rows;
  };

  // Drafterless: canonical powers of two only ({16, 8, 4, 2, 1}).
  EXPECT_EQ(collect_rows(0U), (std::vector<std::uint32_t>{16U, 8U, 4U, 2U, 1U}));
  // MTP (max_depth = 3 -> drafter_verify_rows = 4): canonical + {4, 3}.
  EXPECT_EQ(collect_rows(4U), (std::vector<std::uint32_t>{16U, 8U, 4U, 3U, 2U, 1U}));
  // Block drafter (max_depth = 7 -> drafter_verify_rows = 8): canonical + {8, 7}.
  EXPECT_EQ(collect_rows(8U), (std::vector<std::uint32_t>{16U, 8U, 7U, 4U, 2U, 1U}));
  // Non-power-of-two drafter width (6): canonical + {6, 5}.
  EXPECT_EQ(collect_rows(6U), (std::vector<std::uint32_t>{16U, 8U, 6U, 5U, 4U, 2U, 1U}));
}

TEST_F(PrefillTest, KnownPeerBudgetsProduceTheActualExitOrderAndUnknownPeersStay) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {});
  const std::array<en::PrefillUnit, 1> units{{{.current = ::Prefill(0, 60, 4),
                                               .work = {},
                                               .next = {},
                                               .prompt_end = 64,
                                               .remaining = 20,
                                               .generation_expected = true}}};
  const std::array<en::PrefillPeer, 2> peers{
      {{.next = Decode(1, 300), .ready = true, .remaining = 3},
       {.next = Decode(2, 200), .ready = true, .remaining = {}}}};
  auto ahead = prefill.Predict(units, peers, {}, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(ahead) << ts::Failed(ahead).value_or("");
  ASSERT_EQ(ahead->shapes().size(), 3U);
  const auto& initial = ahead->shapes()[0]->segments;
  ASSERT_EQ(initial.size(), 3U);
  const auto& first_exit = ahead->shapes()[1]->segments;
  ASSERT_EQ(first_exit.size(), 2U);
  EXPECT_EQ(first_exit[0].slot, 0U);
  EXPECT_EQ(first_exit[0].past, 67U);
  EXPECT_EQ(first_exit[1].slot, 2U);
  EXPECT_EQ(first_exit[1].past, 203U);
  const auto& final = ahead->shapes()[2]->segments;
  ASSERT_EQ(final.size(), 1U);
  EXPECT_EQ(final[0].slot, 2U);
  EXPECT_EQ(final[0].past, 220U);  // Actual 20-row budget, never 128-generated.
}

TEST_F(PrefillTest, SpeculativeMultiSlotContinuationPredictsJoinedVerifyAndExitSurvivors) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {});
  const std::array<en::PrefillUnit, 1> units{{{.current = ::Prefill(0, 60, 4),
                                               .work = {},
                                               .next = {},
                                               .prompt_end = 64,
                                               .remaining = 20,
                                               .verify_greedy = true,
                                               .generation_expected = true}}};
  const std::array<en::PrefillPeer, 2> peers{
      {{.next = Decode(1, 300), .ready = true, .verify_greedy = true, .remaining = 8},
       {.next = Decode(2, 200), .ready = true, .verify_greedy = true, .remaining = 16}}};
  const en::PrefillContinuation continuation{
      .speculate = true, .verify_rows = 4, .min_verify_rows = 4, .plain = [](std::uint32_t, bool) {
        return false;
      }};
  auto ahead = prefill.Predict(units, peers, continuation, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(ahead) << ts::Failed(ahead).value_or("");
  ASSERT_EQ(ahead->shapes().size(), 4U);
  EXPECT_EQ(ahead->shapes()[0]->phase, pl::Phase::kVerify);
  ASSERT_EQ(ahead->shapes()[0]->segments.size(), 3U);
  EXPECT_EQ(ahead->shapes()[0]->segments[0].rows, 4U);
  EXPECT_EQ(ahead->shapes()[1]->phase, pl::Phase::kVerify);
  ASSERT_EQ(ahead->shapes()[1]->segments.size(), 2U);
  EXPECT_EQ(ahead->shapes()[1]->segments[0].slot, 0U);
  EXPECT_EQ(ahead->shapes()[1]->segments[0].past, 72U);
  EXPECT_EQ(ahead->shapes()[1]->segments[1].slot, 2U);
  EXPECT_EQ(ahead->shapes()[1]->segments[1].past, 208U);
  EXPECT_EQ(ahead->shapes()[2]->phase, pl::Phase::kVerify);
  ASSERT_EQ(ahead->shapes()[2]->segments.size(), 1U);
  EXPECT_EQ(ahead->shapes()[2]->segments[0].slot, 0U);
  EXPECT_EQ(ahead->shapes()[2]->segments[0].past, 80U);
  EXPECT_EQ(ahead->shapes()[3]->phase, pl::Phase::kDecode);
  ASSERT_EQ(ahead->shapes()[3]->segments.size(), 1U);
  EXPECT_EQ(ahead->shapes()[3]->segments[0].slot, 0U);
}

// F15a: a speculative cohort's last prompt unit builds ahead only the whole
// ready cohort's continuation (each verify width), never every later exit's;
// those plan on use, outside the measured prefill.
TEST_F(PrefillTest, ASpeculativeCohortBuildsAheadOnlyItsOwnContinuation) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {.lookahead = 1});
  const std::array<en::PrefillUnit, 1> units{{{.current = ::Prefill(0, 60, 4),
                                               .work = {},
                                               .next = {},
                                               .prompt_end = 64,
                                               .remaining = 20,
                                               .verify_greedy = true,
                                               .generation_expected = true}}};
  const std::array<en::PrefillPeer, 2> peers{
      {{.next = Decode(1, 300), .ready = true, .verify_greedy = true, .remaining = 8},
       {.next = Decode(2, 200), .ready = true, .verify_greedy = true, .remaining = 16}}};
  const auto plain = [](std::uint32_t, bool) { return false; };
  // A fixed verify width (a block drafter's): the joined cohort is predicted.
  const en::PrefillContinuation fixed{
      .speculate = true, .verify_rows = 4, .min_verify_rows = 4, .plain = plain};
  auto ahead = prefill.Predict(units, peers, fixed, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(ahead) << ts::Failed(ahead).value_or("");
  // Every exit is still predicted (a later unit's lookahead uses them) ...
  ASSERT_GT(ahead->shapes().size(), 2U);
  ASSERT_EQ(ahead->shapes()[0]->segments.size(), 3U);
  // ... but only the three-owner cohort's continuation is built now.
  EXPECT_EQ(ahead->build, 1U);
  // Adaptive per-owner widths: no uniform-width joined shape would match a
  // wave, so only the prompt's owner is predicted.
  const en::PrefillContinuation adaptive{
      .speculate = true, .verify_rows = 4, .min_verify_rows = 1, .plain = plain};
  auto own = prefill.Predict(units, peers, adaptive, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(own) << ts::Failed(own).value_or("");
  ASSERT_FALSE(own->shapes().empty());
  for (const auto& shape : own->shapes()) {
    ASSERT_EQ(shape->segments.size(), 1U);
    EXPECT_EQ(shape->segments[0].slot, 0U);
  }
}

// F15a: a prompt unit records the next unit's graph ahead only when that unit
// is a full chunk (a shape that recurs), never a remainder or a few-row tail.
TEST_F(PrefillTest, OnlyAFullNextChunkIsRecordedAhead) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {.chunk_rows = 16});
  for (const std::uint32_t next : {16U, 5U}) {
    const std::array<en::PrefillUnit, 1> units{
        {{.current = ::Prefill(0, 0, 16, false), .work = {}, .next = {.rows = next}}}};
    auto ahead = prefill.Predict(units, {}, {}, std::array<std::size_t, 1>{0});
    ASSERT_TRUE(ahead) << ts::Failed(ahead).value_or("");
    ASSERT_FALSE(ahead->shapes().empty());
    EXPECT_EQ(ahead->shapes()[0]->segments[0].rows, next);
    EXPECT_EQ(ahead->capture_ahead, next == 16U) << next << " rows";
  }
}

TEST_F(PrefillTest, CanonicalSourceBoundaryReplacesFamilySpecificOffsets) {
  source_->options().specialization = [](const en::SpecializationRequest& request)
      -> std::expected<en::SpecializationChange, en::SpecializationError> {
    const auto boundary = (request.after / 7U + 1U) * 7U;
    en::SpecializationChange change{.coverage = en::SpecializationChange::Coverage::kComplete};
    if (boundary <= request.through)
      change.next = en::SpecializationBoundary{.position = boundary, .fact = 7};
    return change;
  };
  source_->options().shape_parameters = [](const pl::StepShape& shape,
                                           md::ShapeParameterSink& sink) {
    for (const auto& owner : shape.segments) sink.push_back(owner.past / 7U);
  };
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {.specialization_lookahead = 2});
  const std::array<en::PrefillUnit, 1> units{{{.current = ::Prefill(0, 60, 4),
                                               .work = {},
                                               .next = {},
                                               .prompt_end = 64,
                                               .remaining = 9,
                                               .generation_expected = true}}};
  auto ahead = prefill.Predict(units, {}, {}, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(ahead) << ts::Failed(ahead).value_or("");
  ASSERT_EQ(ahead->shapes().size(), 2U);  // Next 70 boundary fits; 77 exceeds real budget.
  EXPECT_EQ(ahead->shapes()[0]->segments[0].past, 64U);
  EXPECT_EQ(ahead->shapes()[1]->segments[0].past, 70U);
}

TEST_F(PrefillTest, RefusedOptionalCapacityStillExecutesAndPublishesThePrompt) {
  // The general fake fixture disables host charges with an unlimited floor.
  // Exercise the actual finite physical budget before requesting this workspace.
  node_.SetHostFloor(node_.host_counted());
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {.specialization_lookahead = UINT32_MAX});
  const std::array<std::int32_t, 4> tokens{4, 5, 6, 7};
  const std::array<en::PrefillUnit, 1> units{
      {{.current = ::Prefill(0, 0, 4),
        .work = {.tokens = tokens, .bytes = {}, .feature = {}, .history = tokens},
        .next = {},
        .remaining = 20,
        .generation_expected = true}}};
  const auto report = prefill.StepPrepared(units);
  ASSERT_EQ(report.outcomes().size(), 1U);
  ASSERT_FALSE(report.outcomes()[0].refusal) << report.outcomes()[0].refusal->what;
  EXPECT_EQ(report.prediction_refused, 1U);
  EXPECT_EQ(report.steps, 1U);
  EXPECT_EQ(runner_->slots().positions(0), 4U);
  ExpectPrompt(0, tokens);
  node_.SetHostFloor(UINT64_MAX);
}

TEST(WaveComposerTest, MixedCausalCompositionRetainsRolesAndNormalDecodeKeys) {
  auto caps = Caps();
  caps.join_prefill = true;
  caps.equal_prefill = true;
  caps.mixed_greedy = true;
  const std::array pending{::Prefill(0, 90, 7), Decode(1, 40)};
  auto separate = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(separate);
  EXPECT_EQ(separate->Compose(pending).steps.size(), 2U);
  caps.mixed_causal = true;
  auto mixed = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(mixed);
  const auto joined = mixed->Compose(pending);
  ASSERT_TRUE(joined.refused.empty());
  ASSERT_EQ(joined.steps.size(), 1U);
  const auto& shape = joined.steps.front().shape;
  EXPECT_EQ(shape.phase, pl::Phase::kPrefill);
  ASSERT_EQ(shape.segments.size(), 2U);
  EXPECT_FALSE(shape.segments[0].origin_phase);
  EXPECT_EQ(shape.segments[1].origin_phase, pl::Phase::kDecode);
  pl::PlanKey first{.shape = shape};
  auto forged = first;
  forged.shape.segments[1].origin_phase.reset();
  EXPECT_NE(first, forged);
  EXPECT_NE(llmp::execution::HashOf(first), llmp::execution::HashOf(forged));
  const std::array decodes{Decode(0, 20), Decode(1, 40)};
  const auto ordinary = separate->Compose(decodes);
  const auto candidate = mixed->Compose(decodes);
  ASSERT_EQ(candidate.steps.size(), 1U);
  EXPECT_EQ(candidate.steps[0].shape, ordinary.steps[0].shape);
  std::array<pl::StepShape, 2> into;
  for (auto& planned : into) planned.segments.reserve(pending.size());
  std::array<std::size_t, 2> order;
  const auto predicted = mixed->ComposePrediction(pending, into, order);
  ASSERT_TRUE(predicted);
  ASSERT_EQ(*predicted, 1U);
  EXPECT_EQ(into[0], shape);
}

TEST(WaveComposerTest, MixedCausalCompositionAdmitsVerifyAndDemotesPureVerify) {
  auto caps = Caps();
  caps.join_prefill = true;
  caps.equal_prefill = true;
  caps.mixed_greedy = true;
  caps.mixed_causal = true;
  auto composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer);

  // 1. Join Prefill + Verify
  en::PendingWork verify{.slot = 1,
                         .stage = 0,
                         .phase = pl::Phase::kVerify,
                         .past = 40,
                         .rows = 4,
                         .outputs = 4,
                         .want_head = true};
  const std::array pending_pv{::Prefill(0, 90, 7), verify};
  const auto joined_pv = composer->Compose(pending_pv);
  ASSERT_TRUE(joined_pv.refused.empty());
  ASSERT_EQ(joined_pv.steps.size(), 1U);
  const auto& shape_pv = joined_pv.steps.front().shape;
  EXPECT_EQ(shape_pv.phase, pl::Phase::kPrefill);
  ASSERT_EQ(shape_pv.segments.size(), 2U);
  EXPECT_FALSE(shape_pv.segments[0].origin_phase);
  EXPECT_EQ(shape_pv.segments[1].origin_phase, pl::Phase::kVerify);

  // 2. Join Prefill + Decode + Verify
  const std::array pending_pdv{::Prefill(0, 90, 7), Decode(1, 40),
                               en::PendingWork{.slot = 2,
                                               .stage = 0,
                                               .phase = pl::Phase::kVerify,
                                               .past = 60,
                                               .rows = 4,
                                               .outputs = 4,
                                               .want_head = true}};
  const auto joined_pdv = composer->Compose(pending_pdv);
  ASSERT_TRUE(joined_pdv.refused.empty());
  ASSERT_EQ(joined_pdv.steps.size(), 1U);
  const auto& shape_pdv = joined_pdv.steps.front().shape;
  EXPECT_EQ(shape_pdv.phase, pl::Phase::kPrefill);
  ASSERT_EQ(shape_pdv.segments.size(), 3U);
  EXPECT_FALSE(shape_pdv.segments[0].origin_phase);
  EXPECT_EQ(shape_pdv.segments[1].origin_phase, pl::Phase::kDecode);
  EXPECT_EQ(shape_pdv.segments[2].origin_phase, pl::Phase::kVerify);

  // 3. Pure Verify wave is demoted back to kVerify
  const std::array pure_verify{en::PendingWork{.slot = 0,
                                               .stage = 0,
                                               .phase = pl::Phase::kVerify,
                                               .past = 20,
                                               .rows = 3,
                                               .outputs = 3,
                                               .want_head = true},
                               en::PendingWork{.slot = 1,
                                               .stage = 0,
                                               .phase = pl::Phase::kVerify,
                                               .past = 40,
                                               .rows = 3,
                                               .outputs = 3,
                                               .want_head = true}};
  const auto joined_pure_v = composer->Compose(pure_verify);
  ASSERT_TRUE(joined_pure_v.refused.empty());
  ASSERT_EQ(joined_pure_v.steps.size(), 1U);
  EXPECT_EQ(joined_pure_v.steps.front().shape.phase, pl::Phase::kVerify);
  EXPECT_FALSE(joined_pure_v.steps.front().shape.segments[0].origin_phase);
  EXPECT_FALSE(joined_pure_v.steps.front().shape.segments[1].origin_phase);
}

TEST(WaveComposerTest, PaidPredictionCompositionMatchesAuthoritativeSplits) {
  auto caps = Caps();
  caps.join_prefill = caps.equal_prefill = true;
  auto composer = en::WaveComposer::Make(caps, kContext, 256);
  ASSERT_TRUE(composer);
  const std::array<en::PendingWork, 3> pending{::Prefill(2, 64, 4), ::Prefill(0, 64, 4),
                                               ::Prefill(1, 64, 2)};
  const auto real = composer->Compose(pending);
  ASSERT_TRUE(real.refused.empty());
  std::array<pl::StepShape, 3> into;
  for (auto& shape : into) shape.segments.reserve(pending.size());
  std::array<std::size_t, 3> order;
  const auto predicted = composer->ComposePrediction(pending, into, order);
  ASSERT_TRUE(predicted);
  ASSERT_EQ(*predicted, real.steps.size());
  for (std::size_t i = 0; i < *predicted; ++i) {
    EXPECT_EQ(into[i], real.steps[i].shape);
    for (std::size_t j = 0; j < into[i].segments.size(); ++j)
      EXPECT_EQ(into[i].segments[j].past, real.steps[i].shape.segments[j].past);
  }
  std::array<pl::StepShape, 3> unfunded;
  EXPECT_FALSE(composer->ComposePrediction(pending, unfunded, order));
}

TEST(ShapeParameterSinkTest, CountAndExactFillShareTheEmitterWithoutGrowingStorage) {
  const auto emit = [](md::ShapeParameterSink& sink) {
    for (const auto word : {3ULL, 7ULL, 11ULL}) sink.push_back(word);
  };
  md::ShapeParameterSink count;
  emit(count);
  ASSERT_EQ(count.Finish(), 3U);
  std::array<std::uint64_t, 5> words{99, 99, 99, 99, 99};
  md::ShapeParameterSink exact(std::span(words).subspan(1, 3));
  emit(exact);
  EXPECT_EQ(exact.Finish(), 3U);
  EXPECT_EQ(words, (std::array<std::uint64_t, 5>{99, 3, 7, 11, 99}));
  md::ShapeParameterSink short_span(std::span(words).subspan(1, 2));
  emit(short_span);
  EXPECT_FALSE(short_span.Finish());
  EXPECT_EQ(words.front(), 99U);
  EXPECT_EQ(words.back(), 99U);
  md::ShapeParameterSink long_span(std::span(words).first(4));
  emit(long_span);
  EXPECT_FALSE(long_span.Finish());
}

TEST(ShapeParameterSinkTest, ObservationSharesEmittedWordsAndUnannotatedFactsStayUnknown) {
  const auto emit = [](md::ShapeParameterSink& sink) {
    sink.push_back(md::ShapeParameterFact{.value = 3, .next = 17});
    sink.push_back(md::ShapeParameterFact{.value = 7});
    sink.push_back(md::ShapeParameterFact{.value = 11, .next = 29});
  };
  std::array<std::uint64_t, 3> words{};
  md::ShapeParameterSink filling(words);
  emit(filling);
  EXPECT_EQ(filling.Finish(), 3U);
  EXPECT_EQ(words, (std::array<std::uint64_t, 3>{3, 7, 11}));
  auto observed = md::ShapeParameterSink::Observe(12, 30);
  emit(observed);
  auto next = observed.Next();
  ASSERT_TRUE(next);
  EXPECT_TRUE(next->complete);
  EXPECT_EQ(next->next, 17U);
  EXPECT_EQ(next->word, 0U);
  observed.push_back(99);  // An older/future provider has not supplied interval coverage.
  ASSERT_TRUE(observed.Next());
  EXPECT_FALSE(observed.Next()->complete);
  auto past = md::ShapeParameterSink::Observe(17, 30);
  past.push_back(md::ShapeParameterFact{.value = 3, .next = 17});
  EXPECT_FALSE(past.Next());
  auto end = md::ShapeParameterSink::Observe(UINT32_MAX - 1, UINT32_MAX);
  end.push_back(md::ShapeParameterFact{.value = 1, .next = UINT64_MAX});
  ASSERT_TRUE(end.Next());
  EXPECT_TRUE(end.Next()->complete);
  EXPECT_FALSE(end.Next()->next);
  end.push_back(md::ShapeParameterFact{.value = 2, .next = UINT32_MAX});
  EXPECT_EQ(end.Next()->next, UINT32_MAX);
  EXPECT_FALSE(md::ShapeParameterSink::Observe(UINT32_MAX, UINT32_MAX).Next());
}

TEST(StepAheadTest, AnImmutablePredictionCanOutliveTheNodeAndReleaseOnAnotherThread) {
  en::StepAhead retained;
  {
    auto node = std::make_unique<en::PagedNode>(
        en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = kExtent});
    ASSERT_TRUE(node->Open());
    const auto fixed = node->catalog().OccupancyOf(node->domain()).Total().value();
    ASSERT_TRUE(node->Start(Bytes(fixed + 16 * kExtent)));
    node->Run();
    const std::array<std::optional<pl::StepShape>, 1> shapes{
        Shape(pl::Phase::kDecode, {Seg(0, 19, 1, 1)})};
    auto owner = en::StepAhead::Create(*node, shapes, 1);
    ASSERT_TRUE(owner) << ts::Failed(owner).value_or("");
    retained = std::move(*owner);
    ASSERT_TRUE(node->TearDown({}));
  }
  ASSERT_EQ(retained.shapes().size(), 1U);
  EXPECT_EQ(retained.shapes()[0]->segments[0].past, 19U);
  std::thread release([owner = std::move(retained)]() mutable { owner = {}; });
  release.join();
}

TEST(SpecializationQueryTest, MalformedCoverageAndBoundsAreRefused) {
  const auto shape = Shape(pl::Phase::kDecode, {Seg(0, 9, 1, 1)});
  const en::SpecializationRequest request{
      .shape = shape, .owner = 0, .after = 9, .through = 31, .context = 32};
  EXPECT_TRUE(en::ValidSpecializationRequest(request));
  EXPECT_FALSE(en::ValidSpecializationChange(
      request, {.coverage = static_cast<en::SpecializationChange::Coverage>(255)}));
  EXPECT_FALSE(en::ValidSpecializationChange(
      request, {.coverage = en::SpecializationChange::Coverage::kUnknown,
                .next = en::SpecializationBoundary{.position = 10}}));
  EXPECT_FALSE(en::ValidSpecializationChange(
      request, {.coverage = en::SpecializationChange::Coverage::kComplete,
                .next = en::SpecializationBoundary{.position = 9}}));
  EXPECT_FALSE(en::ValidSpecializationChange(
      request, {.coverage = en::SpecializationChange::Coverage::kComplete,
                .next = en::SpecializationBoundary{.position = 32}}));
  EXPECT_FALSE(en::ValidSpecializationRequest(
      {.shape = shape, .owner = 0, .after = 8, .through = 31, .context = 32}));
  EXPECT_FALSE(en::ValidSpecializationRequest(
      {.shape = shape, .owner = 0, .after = 9, .through = 32, .context = 32}));
}

TEST_F(PrefillTest, ACheckpointOrUnknownHintDoesNotPretendThePromptHasFinished) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {});
  std::array<en::PrefillUnit, 1> units{{{.current = ::Prefill(0, 60, 4),
                                         .work = {},
                                         .next = {},
                                         .prompt_end = 100,
                                         .remaining = 20,
                                         .generation_expected = true}}};
  auto at_checkpoint = prefill.Predict(units, {}, {}, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(at_checkpoint);
  EXPECT_TRUE(at_checkpoint->shapes().empty());
  units[0].prompt_end.reset();
  auto unknown = prefill.Predict(units, {}, {}, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(unknown);
  EXPECT_TRUE(unknown->shapes().empty());
  units[0].prompt_end = 64;
  units[0].remaining = 0;
  auto one_emitted_token = prefill.Predict(units, {}, {}, std::array<std::size_t, 1>{0});
  ASSERT_TRUE(one_emitted_token);
  EXPECT_TRUE(one_emitted_token->shapes().empty());
}

TEST_F(PrefillTest, RequiredDispatchMetadataRefusalPrecedesPlanningStateAndQueueing) {
  auto warm = runner_->PayHostMetadata(1);
  ASSERT_TRUE(warm);
  warm->Reset();
  ASSERT_TRUE(node_.ChargeHost(0, false));  // Apply the deferred release before setting its floor.
  node_.SetHostFloor(node_.host_counted());
  const auto total = fixed_ + BudgetExtents() * kExtent;
  const auto occupied = node_.catalog().OccupancyOf(node_.domain()).Total().value();
  ASSERT_GT(total, occupied);
  // Existing catalog entries may occupy a partial extent. Fill all complete
  // free extents; even one more byte then needs an extent that cannot fit.
  const auto filler = (total - occupied) / kExtent * kExtent;
  ASSERT_TRUE(node_.ChargeHost(filler, false));
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer, {});
  const std::array<std::int32_t, 1> tokens{3};
  const std::array<en::PrefillUnit, 1> units{
      {{.current = ::Prefill(0, 0, 1),
        .work = {.tokens = tokens, .bytes = {}, .feature = {}, .history = tokens},
        .next = {}}}};
  const auto builds = source_->built().size();
  const auto queued = source_->queued();
  const auto report = prefill.StepPrepared(units);
  EXPECT_TRUE(report.refusal);
  EXPECT_TRUE(report.outcomes().empty());
  EXPECT_EQ(source_->built().size(), builds);
  EXPECT_EQ(source_->queued(), queued);
  EXPECT_EQ(runner_->slots().positions(0), 0U);
  node_.UnchargeHost(filler);
  node_.SetHostFloor(UINT64_MAX);
}

TEST_F(PrefillTest, OutcomeCapacityRemainsPaidAcrossMovesAndReleasesBeforeRetainedOutput) {
  auto composer = en::WaveComposer::Make(Caps(), kContext, 256);
  ASSERT_TRUE(composer);
  en::PrefillOrchestrator prefill(*runner_, *composer,
                                  {.lookahead = 0, .capture_ahead = false, .prepare_ahead = false});
  const std::array<std::int32_t, 1> tokens{3};
  const std::array<en::PrefillUnit, 1> units{
      {{.current = ::Prefill(0, 0, 1),
        .work = {.tokens = tokens, .bytes = {}, .feature = {}, .history = tokens},
        .next = {}}}};
  auto report = prefill.StepPrepared(units);
  ASSERT_FALSE(report.refusal);
  ASSERT_EQ(report.outcomes().size(), 1U);
  ASSERT_FALSE(report.outcomes()[0].refusal);
  auto retained = report.outcomes()[0].outputs;
  const auto counted = node_.host_counted();
  auto moved = std::move(report);
  EXPECT_TRUE(report.outcomes().empty());
  auto* self = &moved;
  moved = std::move(*self);
  ASSERT_EQ(moved.outcomes().size(), 1U);
  EXPECT_EQ(node_.host_counted(), counted);
  moved = {};
  EXPECT_EQ(node_.host_counted(), counted - sizeof(en::PrefillOutcome) - 64);
  EXPECT_FALSE(retained.empty());
  const auto rows = Rows(retained);
  ASSERT_EQ(rows.size(), 1U);
  EXPECT_EQ(rows[0].position, 0);
}

TEST_F(ModelRunnerTest, MalformedProviderCoverageIsRejectedByTheOwnedSourceBoundary) {
  source_->options().specialization = [](const en::SpecializationRequest&)
      -> std::expected<en::SpecializationChange, en::SpecializationError> {
    return en::SpecializationChange{.coverage =
                                        static_cast<en::SpecializationChange::Coverage>(255)};
  };
  const auto shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
  const auto queried = runner_->NextSpecializationChange(
      {.shape = shape, .owner = 0, .after = 0, .through = 3, .context = kContext});
  EXPECT_EQ(ts::Failed(queried), en::SpecializationError::kProvider);
}

TEST_F(ModelRunnerTest, InvalidRootAdoptionPreservesTheOriginalUniqueRunnerAndItsAuthority) {
  en::PagedNode foreign{en::NodeSettings{}};
  const auto* original = runner_.get();
  auto refused = en::RunnerOwner::Adopt(foreign, runner_);
  EXPECT_FALSE(refused);
  EXPECT_EQ(runner_.get(), original);
  EXPECT_TRUE(Run(Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), {{7}}));
}

class RunnerDependenciesTest : public ModelRunnerTest {
 protected:
  struct Dependency {
    explicit Dependency(bool& alive) : live(alive) { live = true; }
    ~Dependency() { live = false; }
    bool& live;
  };
  struct Borrower {
    const bool& live;
    bool& observed;
    ~Borrower() { observed = live; }
  };
  bool dependency_live_ = false, borrower_observed_live_ = false;
  std::shared_ptr<Dependency> dependency_;
  void Configure(en::RunnerConfig& config) override {
    dependency_ = std::make_shared<Dependency>(dependency_live_);
    // Deliberately no strong owner in this callback: parts.keep may be the
    // sole owner of a config/source borrower's environment.
    auto borrower = std::make_shared<Borrower>(dependency_live_, borrower_observed_live_);
    config.retire = [borrower] {};
  }
  void TearDown() override {
    if (node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
    const std::array<en::PagedModel*, 1> models{runner_.get()};
    if (runner_)
      EXPECT_TRUE(node_.TearDown(models));
    else
      EXPECT_TRUE(node_.TearDown({}));
    runner_.reset();
    dependency_.reset();
  }
};

TEST_F(RunnerDependenciesTest, NodeRootRetainsExplicitPartsUntilEveryRunnerBorrowerIsDestroyed) {
  const std::weak_ptr<Dependency> weak = dependency_;
  auto adopted = en::RunnerOwner::Adopt(node_, runner_, dependency_);
  ASSERT_TRUE(adopted) << ts::Failed(adopted).value_or("");
  auto owner = std::move(*adopted);
  dependency_.reset();
  owner.reset();  // Adapter gone; the node's registered root still owns parts.
  EXPECT_FALSE(weak.expired());
  EXPECT_TRUE(dependency_live_);
  EXPECT_FALSE(borrower_observed_live_);
  ASSERT_TRUE(node_.EndRequest(0));
  ASSERT_TRUE(node_.TearDown({}));
  EXPECT_TRUE(weak.expired());
  EXPECT_FALSE(dependency_live_);
  EXPECT_TRUE(borrower_observed_live_);
}

// Real retained runner ownership, with a producer-minted private test backend.
// No completion proof is injected: the node's ordinary job/fence path is used.
class PrivateResourcesTest : public ModelRunnerTest {
 protected:
  en::RunnerOwner owned_;
  void SetUp() override {
    ModelRunnerTest::SetUp();
    if (HasFatalFailure()) return;
    auto owner = en::RunnerOwner::Adopt(node_, runner_);
    ASSERT_TRUE(owner) << ts::Failed(owner).value_or("");
    owned_ = std::move(*owner);
  }
  void TearDown() override {
    if (!owned_) return;
    if (node_.InRequest(0)) EXPECT_TRUE(node_.EndRequest(0));
    const std::array<en::PagedModel*, 1> models{owned_.get()};
    EXPECT_TRUE(node_.TearDown(models));
    owned_.reset();
  }
};

TEST(CopySinkTest, CountAndPaidFillPreserveWrapAndPortBoundariesWithoutAllocation) {
  const auto emit = [](en::CopySink& sink) {
    return sink.Push({100, 200, 16}) && sink.Push({116, 216, 16}, true) &&
           sink.Push({132, 1000, 16}, true) && sink.Push({148, 1016, 16}, true) &&
           sink.Push({164, 1032, 16});  // a new port never merges with the old
  };
  en::CopySink count;
  ASSERT_TRUE(emit(count));
  ASSERT_EQ(count.size(), 3U);
  std::array<en::RunCopy, 3> storage{};
  en::CopySink fill{std::span(storage)};
  ASSERT_TRUE(emit(fill));
  EXPECT_EQ(fill.size(), count.size());
  EXPECT_EQ(storage[0], (en::RunCopy{100, 200, 32}));
  EXPECT_EQ(storage[1], (en::RunCopy{132, 1000, 32}));
  EXPECT_EQ(storage[2], (en::RunCopy{164, 1032, 16}));
  const auto before = storage;
  EXPECT_FALSE(fill.Push({999, 999, 1}));
  EXPECT_EQ(storage, before);
  EXPECT_EQ(fill.size(), 3U);
  en::Copies ordinary;
  en::CopySink vector(ordinary);
  ASSERT_TRUE(emit(vector));
  EXPECT_TRUE(std::ranges::equal(ordinary, storage));
}

TEST(CopySinkTest, AddressWrapCannotMasqueradeAsAContiguousCopy) {
  std::array<en::RunCopy, 2> storage{};
  en::CopySink into{std::span(storage)};
  ASSERT_TRUE(into.Push({UINT64_MAX - 7, UINT64_MAX - 7, 16}));
  ASSERT_TRUE(into.Push({8, 8, 16}, true));
  EXPECT_EQ(into.size(), 2U);
  EXPECT_EQ(storage[0][2], 16U);
  EXPECT_EQ(storage[1][2], 16U);
}

TEST_F(ModelRunnerTest, PrivateBatchPreviewCannotBorrowAnUnretainedRunnerLifetime) {
  auto composer = en::WaveComposer::For(Caps(), runner_->slots());
  ASSERT_TRUE(composer);
  const std::array target{Decode(0, 0)};
  const auto built = source_->built().size();
  auto preview = en::PromptBatchInventory::Preview(*runner_, *composer, target);
  ASSERT_FALSE(preview);
  EXPECT_EQ(preview.error().error, kn::ResourceError::kOwnership);
  EXPECT_EQ(source_->built().size(), built);
  EXPECT_EQ(source_->queued(), 0U);
}

TEST_F(PrivateResourcesTest, CompleteBatchPreviewOwnsCanonicalJoinedAndSingletonShapesWithoutWork) {
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  const std::array target{Decode(0, 0, 2), Decode(1, 0, 2)};
  const auto built = source_->built().size();
  const auto queued = source_->queued();
  ASSERT_TRUE(node_.ChargeHost(0, false));
  const auto before = node_.host_counted();
  {
    auto preview = en::PromptBatchInventory::Preview(*owned_, *composer, target);
    ASSERT_TRUE(preview) << ts::Failed(preview).value_or(kn::ResourceFailure{}).what;
    ASSERT_EQ(preview->shapes().size(), 3U);
    const auto composed = composer->Compose(target);
    ASSERT_EQ(composed.steps.size(), 1U);
    EXPECT_EQ(preview->shapes()[0], composed.steps[0].shape);
    EXPECT_EQ(preview->shapes()[0].segments.size(), 2U);
    for (std::size_t i = 1; i < preview->shapes().size(); ++i) {
      ASSERT_EQ(preview->shapes()[i].segments.size(), 1U);
      EXPECT_EQ(preview->shapes()[i].segments[0].slot, i - 1);
      EXPECT_EQ(preview->shapes()[i].segments[0].past, 0U);
      EXPECT_EQ(preview->shapes()[i].segments[0].rows, 2U);
      EXPECT_EQ(preview->shapes()[i].read_align, owned_->slots().read_align());
    }
    EXPECT_TRUE(preview->Revalidate());
    EXPECT_GT(preview->paid_bytes(), 0U);
    auto* self = &*preview;
    *preview = std::move(*self);
    EXPECT_EQ(preview->shapes().size(), 3U);
    EXPECT_TRUE(preview->Revalidate());
    EXPECT_EQ(source_->built().size(), built);
    EXPECT_EQ(source_->queued(), queued);
    EXPECT_EQ(owned_->slots().positions(0), 0U);
    EXPECT_EQ(owned_->slots().positions(1), 0U);
    EXPECT_EQ(owned_->plans().size(), 0U);
  }
  ASSERT_TRUE(node_.ChargeHost(0, false));
  EXPECT_EQ(node_.host_counted(), before);
}

TEST_F(PrivateResourcesTest, BatchPreviewRevalidatesActualTargetPositionsBeforeCompoundMint) {
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  const std::array target{Decode(0, 0)};
  auto preview = en::PromptBatchInventory::Preview(*owned_, *composer, target);
  ASSERT_TRUE(preview);
  ASSERT_TRUE(preview->Revalidate());
  const std::array<std::int32_t, 1> tokens{7};
  const std::array work{en::SegmentWork{.tokens = tokens, .bytes = {}}};
  auto ran = owned_->RunStep({.shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}),
                              .work = work,
                              .step_bytes = {},
                              .advance = true,
                              .ahead = {}});
  ASSERT_TRUE(ran) << ts::Failed(ran).value_or(en::StepRefusal{}).what;
  EXPECT_EQ(owned_->slots().positions(0), 1U);
  EXPECT_FALSE(preview->Revalidate());
  // Immutable preview still describes its original coordinate; no new rights.
  EXPECT_EQ(preview->shapes().front().segments.front().past, 0U);
}

class PaidPrivateBacking final : public kn::ResourceDependency {
 public:
  PaidPrivateBacking(en::HostPayment paid, std::vector<std::string>& events)
      : paid_(std::move(paid)), events_(events) {}
  static std::expected<kn::ResourceKeep, std::string> Make(en::PagedNode& node,
                                                           std::vector<std::string>& events) {
    auto paid = node.PrepayHost(sizeof(PaidPrivateBacking) + 64);
    if (!paid) return std::unexpected(paid.error());
    auto* backing = new PaidPrivateBacking(std::move(*paid), events);
    return backing->Adopt();
  }

 private:
  void Destroy() override {
    auto paid = std::move(paid_);
    auto& events = events_;
    delete this;
    events.push_back("backing destroyed");
    paid.Reset();
  }
  en::HostPayment paid_;
  std::vector<std::string>& events_;
};

class PrivateResourceProgram final : public kn::StepProgram {
 public:
  PrivateResourceProgram(kn::StepLaunch& launch, std::vector<std::string>& events)
      : launch_(launch), events_(events) {}
  ~PrivateResourceProgram() override { events_.push_back("program destroyed"); }
  std::uint64_t scratch_bytes() const override { return 0; }
  std::uint64_t host_bytes() const override { return sizeof(*this); }
  std::uint64_t launches() const override { return 0; }
  std::span<const kn::InputSlot> inputs() const override { return {}; }
  std::span<const kn::OutputSlot> outputs() const override { return {}; }
  std::span<const kn::TensorUse> tensors() const override { return {}; }
  std::expected<void, kn::StepFailure> Bind(kn::StepLaunch& launch) override {
    if (&launch != &launch_) return std::unexpected(kn::StepFailure{.detail = "private affinity"});
    return {};
  }
  std::expected<void, kn::StepFailure> Run(kn::StepLaunch& launch,
                                           llmp::providers::NativeStream) const override {
    if (&launch != &launch_) return std::unexpected(kn::StepFailure{.detail = "private affinity"});
    return {};
  }

 private:
  kn::StepLaunch& launch_;
  std::vector<std::string>& events_;
};

class PrivateResourceBackend final : public kn::BackendOwner {
 public:
  PrivateResourceBackend(en::PagedNode& node, kn::StepLaunch* actual,
                         std::vector<std::string>& events,
                         const llmp::execution::Registry* registry = nullptr,
                         std::shared_ptr<const kn::ConstructionFunder> construction = {})
      : node_(node), actual_(actual), events_(events) {
    table_.registry = registry;
    table_.construction_funder = std::move(construction);
    table_.lower =
        [](const kn::LowerInput&) -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> {
      return std::unexpected("ordinary test lowering was not requested");
    };
  }
  const kn::StepBackend& backend() const override { return table_; }
  std::expected<llmp::execution::BackendDeclaration, std::string> Ready() const override {
    return llmp::execution::BackendDeclaration{};
  }
  bool Charge(std::uint64_t n) const override {
    EXPECT_EQ(paid_.bytes(), 0U);
    if (refuse_payment) return false;
    auto paid = node_.PrepayHost(n);
    if (!paid) return false;
    paid_ = std::move(*paid);
    charged += n;
    return true;
  }
  void Release(std::uint64_t n) const override {
    EXPECT_EQ(n, paid_.bytes());
    refunded += n;
    events_.push_back("view refunded");
    paid_.Reset();
  }
  bool refuse_payment = false, refuse_factory = false;
  std::uint64_t extra_bytes = 0;  // paid with the view's own bytes
  mutable std::uint64_t charged = 0, refunded = 0;
  mutable std::size_t factories = 0;

 private:
  class View final : public kn::ResourceInstance {
   public:
    View(kn::ResourceOrigin origin, std::vector<std::string>& events)
        : ResourceInstance(std::move(origin)), events_(events) {}
    ~View() override { events_.push_back("view destroyed"); }
    kn::StepLaunch& launch() const override { return launch_; }
    std::expected<std::unique_ptr<kn::StepProgram>, std::string> Lower(
        const kn::LowerInput&) const override {
      return std::make_unique<PrivateResourceProgram>(launch_, events_);
    }

   private:
    mutable kn::RecordingLaunch launch_;
    std::vector<std::string>& events_;
  };
  std::expected<std::uint64_t, kn::ResourceFailure> ResourceBytes(
      kn::ResourceWorkspace) const override {
    return sizeof(View) + 64 + extra_bytes;
  }
  std::expected<kn::ResourceInstance*, kn::ResourceFailure> MakeResources(
      kn::ResourceOrigin origin, kn::ResourceWorkspace) const override {
    ++factories;
    if (refuse_factory || origin.parent_launch() != actual_)
      return std::unexpected(kn::ResourceFailure{kn::ResourceError::kOwnership,
                                                 "the producer refused its actual parent"});
    return new View(std::move(origin), events_);
  }
  en::PagedNode& node_;
  kn::StepLaunch* actual_;
  std::vector<std::string>& events_;
  kn::StepBackend table_{};
  mutable en::HostPayment paid_;
};

class PrivateBatchTest : public PrivateResourcesTest {
 protected:
  std::shared_ptr<PrivateResourceBackend> producer_;
  std::vector<std::string> plan_records_;
  void Configure(en::RunnerConfig& config) override {
    PrivateResourcesTest::Configure(config);
    config.plan_report_sink = ts::CollectPlanRecords(plan_records_);
  }
  std::vector<pl::StepShape> SetupShapes() override {
    return {Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)})};
  }
  void SetUp() override {
    PrivateResourcesTest::SetUp();
    if (HasFatalFailure()) return;
    auto parent = owned_->KeepResources();
    ASSERT_TRUE(parent);
    producer_ = std::make_shared<PrivateResourceBackend>(node_, parent->launch(), log_);
    source_->options().private_backend = producer_;
  }
};

TEST_F(PrivateBatchTest, WholeScoreBatchOutgrowsDecodeStagingAndRetainsAllRowsAfterClose) {
  const std::array<std::int32_t, 1> initial{4};
  const std::array initial_work{en::SegmentWork{.tokens = initial, .bytes = {}}};
  auto warm = owned_->RunStep(
      {.shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), .work = initial_work, .ahead = {}});
  ASSERT_TRUE(warm) << ts::Failed(warm).value_or(en::StepRefusal{}).what;
  const auto cached = owned_->plans().size();
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  std::array<std::int32_t, 18> history{};
  history[0] = 4;
  for (std::size_t i = 1; i < history.size(); ++i) history[i] = static_cast<std::int32_t>(i + 10);
  auto item = Decode(0, 1, 17);
  item.phase = pl::Phase::kScore;
  const std::array pending{item};
  const std::array work{
      en::SegmentWork{.tokens = std::span(history).subspan(1), .bytes = {}, .history = history}};
  const std::array<std::span<const std::int32_t>, 1> histories{history};
  auto batch = en::PromptBatch::Prepare(*owned_, *composer, pending, work, histories);
  ASSERT_TRUE(batch) << ts::Failed(batch).value_or(kn::ResourceFailure{}).what;
  EXPECT_GT(batch->paid_bytes(), 0U);
  EXPECT_EQ(source_->queued(), 1U);
  EXPECT_EQ(owned_->slots().positions(0), 1U);
  EXPECT_EQ(owned_->plans().size(), cached);
  const auto builds = source_->built().size();
  source_->options().refuse_build = [](const auto&) { return true; };
  const auto before_records = plan_records_.size();
  auto report = en::RunWave(*owned_, *composer, pending, work, true, {}, {}, *batch);
  ASSERT_EQ(report.outcomes.size(), 1U);
  ASSERT_FALSE(report.outcomes[0].refusal)
      << report.outcomes[0].refusal.value_or(en::StepRefusal{}).what;
  EXPECT_EQ(source_->built().size(), builds);  // all plans existed before progress
  ASSERT_EQ(plan_records_.size(), before_records + 1);
  auto completed = llmp::base::json::Parse(plan_records_.back());
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->root().find("kind")->string(), "completed_plan");
  EXPECT_EQ(completed->root().find("id")->int64(), 0);
  EXPECT_TRUE(completed->root().find("transient")->boolean());
  EXPECT_EQ(completed->root().find("sequence")->int64(), 2);
  EXPECT_EQ(completed->root().find("rows")->int64(), 17);
  EXPECT_EQ(owned_->slots().positions(0), 18U);
  auto retained = report.outcomes[0].outputs;
  ASSERT_TRUE(batch->Close());
  EXPECT_FALSE(batch->ready());
  auto late = en::RunWave(*owned_, *composer, pending, work, true, {}, {}, *batch);
  ASSERT_TRUE(late.outcomes[0].refusal);
  EXPECT_EQ(plan_records_.size(), before_records + 1);
  EXPECT_EQ(source_->queued(), 2U);
  const auto rows = Rows(retained);
  ASSERT_EQ(rows.size(), 17U);
  for (std::size_t i = 0; i != rows.size(); ++i) {
    EXPECT_EQ(rows[i].position, static_cast<std::int32_t>(i + 1));
    EXPECT_EQ(rows[i].token, history[i + 1]);
  }
  source_->options().refuse_build = {};
  const std::array<std::int32_t, 1> next{23};
  const std::array next_work{en::SegmentWork{.tokens = next, .bytes = {}}};
  auto ordinary = owned_->RunStep(
      {.shape = Shape(pl::Phase::kDecode, {Seg(0, 18, 1, 1)}), .work = next_work, .ahead = {}});
  ASSERT_TRUE(ordinary) << ts::Failed(ordinary).value_or(en::StepRefusal{}).what;
  EXPECT_EQ(owned_->plans().size(), cached);  // original addresses/cache remain usable
  EXPECT_EQ(source_->built().size(), builds);
  EXPECT_EQ(producer_->charged, producer_->refunded);
}

TEST_F(PrivateBatchTest, ProducerCapacityRefusalPrecedesEveryNumericChildAndKeepsOldClosureUsable) {
  producer_->refuse_payment = true;
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  std::array<std::int32_t, 17> tokens{};
  std::iota(tokens.begin(), tokens.end(), 3);
  auto request = Decode(0, 0, 17);
  request.phase = pl::Phase::kScore;
  const std::array pending{request};
  const std::array work{en::SegmentWork{.tokens = tokens, .bytes = {}, .history = tokens}};
  const std::array<std::span<const std::int32_t>, 1> histories{tokens};
  auto refused = en::RunPromptWave(*owned_, *composer, pending, work, histories);
  ASSERT_EQ(refused.outcomes.size(), 1U);
  ASSERT_TRUE(refused.outcomes[0].refusal);
  EXPECT_TRUE(refused.outcomes[0].refusal->clean);
  EXPECT_EQ(source_->queued(), 0U);
  EXPECT_EQ(owned_->slots().positions(0), 0U);
  EXPECT_TRUE(owned_->slots().usable(0));
  const std::array<std::int32_t, 1> next{3};
  const std::array ordinary_work{en::SegmentWork{.tokens = next, .bytes = {}}};
  auto ordinary = owned_->RunStep(
      {.shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), .work = ordinary_work, .ahead = {}});
  ASSERT_TRUE(ordinary) << ts::Failed(ordinary).value_or(en::StepRefusal{}).what;
  EXPECT_EQ(owned_->slots().positions(0), 1U);
}

TEST_F(PrivateBatchTest, ProductionPromptCallerUsesTheActualPrivateProducerAndClosesBeforeReturn) {
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  std::array<std::int32_t, 17> tokens{};
  std::iota(tokens.begin(), tokens.end(), 3);
  auto request = Decode(0, 0, 17);
  request.phase = pl::Phase::kScore;
  const std::array pending{request};
  const std::array work{en::SegmentWork{.tokens = tokens, .bytes = {}, .history = tokens}};
  const std::array<std::span<const std::int32_t>, 1> histories{tokens};
  auto report = en::RunPromptWave(*owned_, *composer, pending, work, histories);
  ASSERT_EQ(report.outcomes.size(), 1U);
  ASSERT_FALSE(report.outcomes[0].refusal)
      << report.outcomes[0].refusal.value_or(en::StepRefusal{}).what;
  EXPECT_EQ(owned_->slots().positions(0), 17U);
  EXPECT_EQ(source_->queued(), 1U);
  EXPECT_EQ(producer_->factories, 1U);
  EXPECT_EQ(producer_->charged, producer_->refunded);
  EXPECT_GT(report.paid_bytes(), 0U);
  const auto rows = Rows(report.outcomes[0].outputs);
  ASSERT_EQ(rows.size(), 17U);
  EXPECT_EQ(rows.back().position, 16);
  EXPECT_EQ(rows.back().token, 19);
}

TEST_F(PrivateBatchTest, FailedSharedGrowthReleasesConstructionBeforePrivateRetry) {
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  // Model a compiler allowance that can cover exactly one uninstalled plan.
  auto ticket = std::make_shared<std::weak_ptr<void>>();
  source_->options().construction_owner = [ticket]() -> std::shared_ptr<void> {
    EXPECT_TRUE(ticket->expired());
    auto use = std::make_shared<int>(1);
    *ticket = use;
    return use;
  };
  const auto before = owned_->activation_bytes();
  const auto free = node_.FreeBytes();
  ASSERT_TRUE(free);
  ASSERT_GT(*free, kExtent);
  std::vector<llmp::catalog::ExtentId> pressure_extents;
  auto pressure = node_.Pinned(((*free / kExtent) - 1) * kExtent, 0, pressure_extents);
  ASSERT_TRUE(pressure) << pressure.error();
  source_->options().extra_activation_bytes = 2 * kExtent;
  const std::array pending{Decode(0, 0)};
  const std::array<std::int32_t, 1> tokens{4};
  const std::array work{en::SegmentWork{.tokens = tokens, .bytes = {}, .history = tokens}};
  const std::array<std::span<const std::int32_t>, 1> histories{tokens};
  auto refused = en::RunPromptWave(*owned_, *composer, pending, work, histories);
  EXPECT_TRUE(refused.outcomes[0].refusal);
  EXPECT_EQ(owned_->activation_bytes(), before);
  EXPECT_EQ(source_->queued(), 0U);
  EXPECT_TRUE(ticket->expired());
  EXPECT_FALSE(owned_->slots().faulted());
  ASSERT_TRUE(node_.FreePinned(*pressure));
  auto retry = en::RunPromptWave(*owned_, *composer, pending, work, histories);
  ASSERT_FALSE(retry.outcomes[0].refusal) << retry.outcomes[0].refusal->what;
  EXPECT_GT(owned_->activation_bytes(), before);
}

TEST_F(PrivateBatchTest, OrdinaryFitKeepsItsCachedGraphAndPredictionAtOriginalAddresses) {
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  const std::array<std::int32_t, 3> history{5, 6, 7};
  std::size_t predictions = 0, builds = 0;
  for (std::uint32_t past = 0; past != 3; ++past) {
    const std::array pending{Decode(0, past)};
    const auto tokens = std::span(history).subspan(past, 1);
    const std::array work{en::SegmentWork{
        .tokens = tokens, .bytes = {}, .history = std::span(history).first(past + 1)}};
    const std::array<std::span<const std::int32_t>, 1> histories{work[0].history};
    auto report = en::RunPromptWave(*owned_, *composer, pending, work, histories,
                                    [&](const en::ComposedStep&, std::span<const std::size_t>) {
                                      ++predictions;
                                      return en::StepAhead{};
                                    });
    ASSERT_FALSE(report.outcomes[0].refusal)
        << report.outcomes[0].refusal.value_or(en::StepRefusal{}).what;
    EXPECT_EQ(report.outcomes[0].path, past == 0   ? en::RunPath::kEager
                                       : past == 1 ? en::RunPath::kCaptured
                                                   : en::RunPath::kReplayed);
    EXPECT_EQ(producer_->factories, 0U);
    if (past == 0) builds = source_->built().size();
    EXPECT_EQ(source_->built().size(), builds);
    const auto rows = Rows(report.outcomes[0].outputs);
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].position, static_cast<std::int32_t>(past));
    EXPECT_EQ(rows[0].token, history[past]);
  }
  EXPECT_EQ(predictions, 3U);
  EXPECT_EQ(owned_->plans().size(), 1U);
}

// F63: while an owned batch holds the runner, the runner's other plans stay
// reclaim candidates for what the batch pays (its hold, PlanHold), and none
// it launches is taken (offered only `held`, for the floor: F67).
TEST_F(PrivateBatchTest, AnOwnedBatchsRunnerOffersOnlyPlansTheBatchDoesNotHold) {
  const std::array<std::int32_t, 2> warm{5, 6};
  const std::array decode_work{en::SegmentWork{.tokens = std::span(warm).first(1), .bytes = {}}};
  ASSERT_TRUE(owned_->RunStep(
      {.shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), .work = decode_work, .ahead = {}}));
  const std::array prefill_work{en::SegmentWork{.tokens = warm, .bytes = {}}};
  ASSERT_TRUE(owned_->RunStep(
      {.shape = Shape(pl::Phase::kPrefill, {Seg(1, 0, 2, 1)}), .work = prefill_work, .ahead = {}}));
  ASSERT_GE(owned_->plans().size(), 2U);
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  const std::array<std::int32_t, 2> history{5, 7};
  const std::array pending{Decode(0, 1)};
  const std::array work{
      en::SegmentWork{.tokens = std::span(history).subspan(1), .bytes = {}, .history = history}};
  const std::array<std::span<const std::int32_t>, 1> histories{history};
  auto batch = en::PromptBatch::Prepare(*owned_, *composer, pending, work, histories);
  ASSERT_TRUE(batch) << ts::Failed(batch).value_or(kn::ResourceFailure{}).what;
  const auto builds = source_->built().size();
  std::vector<llmp::memory::ReclaimCandidate> candidates;
  owned_->ReclaimCandidates(0, true, candidates);
  // The prefill's plan, which the batch does not hold; the decode plan it
  // holds comes `held`.
  EXPECT_TRUE(std::ranges::any_of(candidates, [](const auto& c) { return !c.held; }));
  EXPECT_TRUE(std::ranges::any_of(candidates, &llmp::memory::ReclaimCandidate::held));
  std::uint64_t freed = 0;
  for (const auto& c : candidates) freed += owned_->Reclaim(c.kind, c.id);
  EXPECT_GT(freed, 0U);
  EXPECT_EQ(owned_->plans().size(), 1U);  // the batch's decode plan stays
  auto report = en::RunWave(*owned_, *composer, pending, work, true, {}, {}, *batch);
  ASSERT_EQ(report.outcomes.size(), 1U);
  ASSERT_FALSE(report.outcomes[0].refusal)
      << report.outcomes[0].refusal.value_or(en::StepRefusal{}).what;
  EXPECT_EQ(source_->built().size(), builds);  // nothing it launches was rebuilt
  ASSERT_TRUE(batch->Close());
  const auto rows = Rows(report.outcomes[0].outputs);
  ASSERT_EQ(rows.size(), 1U);
  EXPECT_EQ(rows[0].token, 7);
  // Closed, it holds nothing: the decode plan is a candidate again.
  candidates.clear();
  owned_->ReclaimCandidates(0, true, candidates);
  EXPECT_FALSE(candidates.empty());
  EXPECT_TRUE(std::ranges::none_of(candidates, &llmp::memory::ReclaimCandidate::held));
}

// F67: a close refused once the batch's work has ended (here its private
// backing's retire) still ends the batch's plan hold: closing, the batch
// never runs again, so the node no longer spares every plan any runner has
// used since it began. A later close finishes the rest.
TEST_F(PrivateBatchTest, ARefusedCloseStillEndsTheBatchsPlanHold) {
  const std::array<std::int32_t, 1> initial{4};
  const std::array initial_work{en::SegmentWork{.tokens = initial, .bytes = {}}};
  ASSERT_TRUE(owned_->RunStep(
      {.shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), .work = initial_work, .ahead = {}}));
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  std::array<std::int32_t, 18> history{};
  history[0] = 4;
  for (std::size_t i = 1; i < history.size(); ++i) history[i] = static_cast<std::int32_t>(i + 10);
  auto item = Decode(0, 1, 17);
  item.phase = pl::Phase::kScore;
  const std::array pending{item};
  const std::array work{
      en::SegmentWork{.tokens = std::span(history).subspan(1), .bytes = {}, .history = history}};
  const std::array<std::span<const std::int32_t>, 1> histories{history};
  ASSERT_EQ(en::PlanStepStart(), en::kNoStep);
  auto batch = en::PromptBatch::Prepare(*owned_, *composer, pending, work, histories);
  ASSERT_TRUE(batch) << ts::Failed(batch).value_or(kn::ResourceFailure{}).what;
  EXPECT_NE(en::PlanStepStart(), en::kNoStep);  // its hold
  auto report = en::RunWave(*owned_, *composer, pending, work, true, {}, {}, *batch);
  ASSERT_EQ(report.outcomes.size(), 1U);
  ASSERT_FALSE(report.outcomes[0].refusal)
      << report.outcomes[0].refusal.value_or(en::StepRefusal{}).what;
  auto& memory = static_cast<llmp::providers::fake::FakeDeviceMemory&>(node_.memory());
  memory.FailNext(llmp::providers::fake::Operation::kFree, llmp::providers::ProviderError::kFailed);
  EXPECT_FALSE(batch->Close());
  EXPECT_EQ(en::PlanStepStart(), en::kNoStep);  // no hold left behind
  // Every plan the runner keeps is a candidate again, none held.
  std::vector<llmp::memory::ReclaimCandidate> candidates;
  owned_->ReclaimCandidates(0, true, candidates);
  EXPECT_FALSE(candidates.empty());
  EXPECT_TRUE(std::ranges::none_of(candidates, &llmp::memory::ReclaimCandidate::held));
  ASSERT_TRUE(batch->Close());  // the rest, once the retire succeeds
  EXPECT_EQ(en::PlanStepStart(), en::kNoStep);
}

// F63: a batch's own host payment (here its private view's, made once it
// owns the runner) is what the request needs: what does not fit asks the
// reclaim order as a plan's charge does, and the runner offers the plans the
// batch does not hold. Its state is backed before; only the payment grows.
TEST_F(PrivateBatchTest, AnOwnedBatchsPaymentTakesBackPlansItDoesNotHold) {
  node_.SetHostFloor(0);  // every plan byte charged inside the budget
  const std::array<std::int32_t, 1> first{4};
  const std::array decode_work{en::SegmentWork{.tokens = first, .bytes = {}}};
  ASSERT_TRUE(owned_->RunStep(
      {.shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}), .work = decode_work, .ahead = {}}));
  // A plan the batch never uses, holding 8 extents.
  const std::array<std::int32_t, 2> other{5, 6};
  const std::array prefill_work{en::SegmentWork{.tokens = other, .bytes = {}}};
  source_->options().host_bytes = 8 * kExtent;
  ASSERT_TRUE(owned_->RunStep(
      {.shape = Shape(pl::Phase::kPrefill, {Seg(1, 0, 2, 1)}), .work = prefill_work, .ahead = {}}));
  source_->options().host_bytes = ts::FakeSourceOptions{}.host_bytes;
  const auto plans = owned_->plans().size();
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  std::array<std::int32_t, 18> history{};
  history[0] = 4;
  for (std::size_t i = 1; i < history.size(); ++i) history[i] = static_cast<std::int32_t>(i + 10);
  auto item = Decode(0, 1, 17);
  item.phase = pl::Phase::kScore;
  const std::array pending{item};
  const std::array work{
      en::SegmentWork{.tokens = std::span(history).subspan(1), .bytes = {}, .history = history}};
  const std::array<std::span<const std::int32_t>, 1> histories{history};
  // What the batch takes of the budget, measured once (its state stays).
  const auto before = node_.FreeBytes();
  ASSERT_TRUE(before);
  std::uint64_t takes = 0;
  {
    auto trial = en::PromptBatch::Prepare(*owned_, *composer, pending, work, histories);
    ASSERT_TRUE(trial) << ts::Failed(trial).value_or(kn::ResourceFailure{}).what;
    const auto open = node_.FreeBytes();
    ASSERT_TRUE(open);
    takes = *before - *open;
    ASSERT_TRUE(trial->Close());
  }
  // Leave it that and one extent free, with no slack in the host charge's
  // extents; then its view pays 4 extents more.
  const auto free = node_.FreeBytes();
  ASSERT_TRUE(free);
  ASSERT_GE(*free, takes + kExtent);
  const std::uint64_t slack = node_.host_charged() - node_.host_counted();
  auto pad = node_.PrepayHost(slack + ((*free - takes - kExtent) / kExtent * kExtent));
  ASSERT_TRUE(pad) << pad.error();
  producer_->extra_bytes = 4 * kExtent;
  std::uint64_t plan_asks = 0, other_asks = 0, freed = 0;
  node_.SetReclaimer([&](std::uint64_t needed, en::PagedNode::ReclaimFor what,
                         std::span<const llmp::catalog::ExtentId>) -> std::uint64_t {
    if (what != en::PagedNode::ReclaimFor::kPlan) {
      ++other_asks;  // a graph's class takes only what costs less than a graph: none here
      return 0;
    }
    ++plan_asks;
    const auto run = llmp::memory::RunReclaim(
        needed, false,
        [&](std::vector<llmp::memory::ReclaimCandidate>& candidates, double&) {
          owned_->ReclaimCandidates(0, true, candidates);
        },
        [&](const llmp::memory::ReclaimCandidate& c) -> std::uint64_t {
          const auto was = node_.FreeBytes();
          (void)owned_->Reclaim(c.kind, c.id);
          const auto now = node_.FreeBytes();
          return was && now && *now > *was ? *now - *was : 0;
        });
    freed += run.freed;
    return run.freed;
  });
  auto batch = en::PromptBatch::Prepare(*owned_, *composer, pending, work, histories);
  node_.SetReclaimer({});
  ASSERT_TRUE(batch) << ts::Failed(batch).value_or(kn::ResourceFailure{}).what;
  EXPECT_EQ(other_asks, 0U);
  EXPECT_GT(plan_asks, 0U);
  EXPECT_GE(freed, 4 * kExtent);
  EXPECT_LT(owned_->plans().size(), plans);  // the unused plan gave the room
  auto report = en::RunWave(*owned_, *composer, pending, work, true, {}, {}, *batch);
  ASSERT_EQ(report.outcomes.size(), 1U);
  ASSERT_FALSE(report.outcomes[0].refusal)
      << report.outcomes[0].refusal.value_or(en::StepRefusal{}).what;
  ASSERT_TRUE(batch->Close());
  EXPECT_EQ(Rows(report.outcomes[0].outputs).size(), 17U);
  EXPECT_EQ(owned_->slots().positions(0), 18U);
  pad->Reset();
}

class PrivateBatchUnprovenProbe final : public PrivateBatchTest {
 public:
  void TestBody() override {}
  void Exercise() {
    SetUp();
    if (HasFatalFailure()) return;
    auto composer = en::WaveComposer::For(Caps(), owned_->slots());
    ASSERT_TRUE(composer);
    std::array<std::int32_t, 17> tokens{};
    std::iota(tokens.begin(), tokens.end(), 7);
    auto item = Decode(0, 0, 17);
    item.phase = pl::Phase::kScore;
    const std::array pending{item};
    const std::array work{en::SegmentWork{.tokens = tokens, .bytes = {}, .history = tokens}};
    const std::array<std::span<const std::int32_t>, 1> histories{tokens};
    auto batch = en::PromptBatch::Prepare(*owned_, *composer, pending, work, histories);
    ASSERT_TRUE(batch) << ts::Failed(batch).value_or(kn::ResourceFailure{}).what;
    auto* actual = owned_.get();
    auto& execution = static_cast<llmp::providers::fake::FakeDeviceExecution&>(node_.execution());
    // Arm only after all private admission/initialization. The very next
    // submitted numeric job loses its actual fence proof.
    execution.FailNextQuery(llmp::providers::ProviderError::kUnknown);
    auto report = en::RunWave(*actual, *composer, pending, work, true, {}, {}, *batch);
    ASSERT_EQ(report.outcomes.size(), 1U);
    ASSERT_TRUE(report.outcomes[0].refusal);
    EXPECT_FALSE(report.outcomes[0].refusal->clean);
    EXPECT_EQ(source_->queued(), 1U);
    EXPECT_FALSE(batch->Close());
    EXPECT_FALSE(actual->Release());
    const auto queued = source_->queued();
    auto second = actual->RunStep(
        {.shape = Shape(pl::Phase::kDecode, {Seg(1, 0, 1, 1)}), .work = work, .ahead = {}});
    EXPECT_FALSE(second);
    EXPECT_EQ(source_->queued(), queued);
    owned_.reset();
    *batch = {};
    const auto occupied = node_.catalog().OccupancyOf(node_.domain()).Total();
    EXPECT_FALSE(node_.TearDown({}));
    EXPECT_EQ(node_.catalog().OccupancyOf(node_.domain()).Total(), occupied);
    EXPECT_EQ(producer_->refunded, 0U);
    EXPECT_TRUE(log_.empty());
    // Keep the actual unproven work, batch and parent environment alive.
  }
};

TEST(PrivateBatchDeathTest, UnknownJobRetainsPrivateBackingAndParentAfterAllCallerCapsDrop) {
  EXPECT_EXIT(([] {
                auto* probe = new PrivateBatchUnprovenProbe;
                probe->Exercise();
                const auto* result =
                    ::testing::UnitTest::GetInstance()->current_test_info()->result();
                for (int i = 0; i != result->total_part_count(); ++i) {
                  const auto& part = result->GetTestPartResult(i);
                  if (part.failed())
                    std::fprintf(stderr, "%s:%d: %s\n", part.file_name(), part.line_number(),
                                 part.message());
                }
                std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
              }()),
              ::testing::ExitedWithCode(0), "");
}

// The prompt batch owner kind's recovery: a batch step whose end is
// unproven keeps the batch, its backing and the runner's flight; the
// recovery's fence proves it ended, the batch closes, and the runner serves
// the next step.
TEST_F(PrivateBatchTest, AnUnprovenBatchStepRecoversAfterItsFenceAndTheRunnerServes) {
  auto composer = en::WaveComposer::For(Caps(), owned_->slots());
  ASSERT_TRUE(composer);
  std::array<std::int32_t, 17> tokens{};
  std::iota(tokens.begin(), tokens.end(), 7);
  auto item = Decode(0, 0, 17);
  item.phase = pl::Phase::kScore;
  const std::array pending{item};
  const std::array work{en::SegmentWork{.tokens = tokens, .bytes = {}, .history = tokens}};
  const std::array<std::span<const std::int32_t>, 1> histories{tokens};
  auto batch = en::PromptBatch::Prepare(*owned_, *composer, pending, work, histories);
  ASSERT_TRUE(batch) << ts::Failed(batch).value_or(kn::ResourceFailure{}).what;
  auto& execution = static_cast<llmp::providers::fake::FakeDeviceExecution&>(node_.execution());
  execution.FailNextQuery(llmp::providers::ProviderError::kUnknown);
  auto report = en::RunWave(*owned_, *composer, pending, work, true, {}, {}, *batch);
  ASSERT_EQ(report.outcomes.size(), 1U);
  ASSERT_TRUE(report.outcomes[0].refusal);
  EXPECT_FALSE(report.outcomes[0].refusal->clean);
  EXPECT_FALSE(batch->Close());  // its step's end is unproven
  // Its work may still read the plans its hold spares: the hold stays until
  // the fence retires the batch (F67).
  EXPECT_NE(en::PlanStepStart(), en::kNoStep);
  ASSERT_TRUE(node_.RecoverAfterFence(*owned_));
  EXPECT_EQ(en::PlanStepStart(), en::kNoStep);
  EXPECT_FALSE(batch->ready());
  EXPECT_FALSE(owned_->unproven());
  *batch = {};
  auto recovered = owned_->slots().RecoverInPlace({});
  ASSERT_TRUE(recovered) << recovered.error();
  ASSERT_TRUE(owned_->slots().SelectSlots(std::vector<std::uint32_t>{0, 1, 2}));
  ASSERT_TRUE(node_.BeginRequest(0, owned_->slots().execution(), "test request"));
  const std::array<std::int32_t, 1> next{4};
  const std::array next_work{en::SegmentWork{.tokens = next, .bytes = {}}};
  auto served = owned_->RunStep(
      {.shape = Shape(pl::Phase::kDecode, {Seg(1, 0, 1, 1)}), .work = next_work, .ahead = {}});
  ASSERT_TRUE(served) << ts::Failed(served).value_or(en::StepRefusal{}).what;
}

TEST_F(PrivateResourcesTest, ReleaseRefusesBeforeDestroyingAnyParentResource) {
  auto parent = owned_->KeepResources();
  ASSERT_TRUE(parent) << ts::Failed(parent).value_or(kn::ResourceFailure{}).what;
  const auto before = node_.FreeBytes();
  const auto log = log_;
  EXPECT_FALSE(owned_->Release());
  EXPECT_EQ(log_, log);
  EXPECT_EQ(node_.FreeBytes(), before);
  EXPECT_TRUE(parent->ready());
  parent = kn::ParentResources{};
  EXPECT_TRUE(node_.EndRequest(0));
  const std::array<en::PagedModel*, 1> models{owned_.get()};
  EXPECT_TRUE(node_.TearDown(models));
}

TEST_F(PrivateResourcesTest, TeardownRefusalPreservesBackingAndCanRetryAfterTheViewIsDropped) {
  auto parent = owned_->KeepResources();
  ASSERT_TRUE(parent);
  const auto backing = node_.catalog().OccupancyOf(node_.domain()).Total();
  const auto log = log_;
  const auto lifetime = node_.staging_lifetime().lock();
  const std::array<en::PagedModel*, 1> models{owned_.get()};
  const auto refused = node_.TearDown(models);
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("private resource views"), std::string::npos);
  EXPECT_EQ(node_.catalog().OccupancyOf(node_.domain()).Total(), backing);
  EXPECT_EQ(log_, log);
  ASSERT_TRUE(lifetime);
  EXPECT_TRUE(lifetime->live());
  EXPECT_FALSE(parent->ready());  // Draining denies use, but never fabricates release.
  EXPECT_FALSE(owned_->KeepResources());
  const auto built = source_->built().size();
  const auto queued = source_->queued();
  const std::array<std::int32_t, 1> ids{7};
  const std::array work{en::SegmentWork{.tokens = ids, .bytes = {}}};
  auto after_drain = owned_->RunStep({.shape = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}),
                                      .work = work,
                                      .step_bytes = {},
                                      .advance = true,
                                      .ahead = {}});
  EXPECT_FALSE(after_drain);
  EXPECT_EQ(source_->built().size(), built);
  EXPECT_EQ(source_->queued(), queued);
  parent = kn::ParentResources{};
  EXPECT_TRUE(node_.TearDown(models));
  EXPECT_FALSE(lifetime->live());
  EXPECT_EQ(std::count(log_.begin(), log_.end(), "launch"), 1);
  EXPECT_TRUE(node_.TearDown(models));  // Same span/root was released exactly once.
}

TEST_F(PrivateResourcesTest, AdapterThenLastViewDropLeaveCleanupWithTheOwningNode) {
  auto parent = owned_->KeepResources();
  ASSERT_TRUE(parent);
  auto* runner = owned_.get();
  owned_.reset();
  EXPECT_TRUE(log_.empty());
  EXPECT_TRUE(parent->ready());
  EXPECT_FALSE(runner->Release());
  parent = kn::ParentResources{};
  // Last-drop on a view is not a completed driver-release boundary. The node
  // still owns the root and discovers it even without the dead adapter's span.
  EXPECT_TRUE(log_.empty());
  EXPECT_TRUE(node_.TearDown({}));
  EXPECT_EQ(std::count(log_.begin(), log_.end(), "launch"), 1);
}

TEST_F(PrivateResourcesTest, PaidReportDecoratorPreservesActualPrivateLoweringAuthority) {
  auto parent = owned_->KeepResources();
  ASSERT_TRUE(parent);
  auto registry = llmp::execution::Registry::Create({});
  ASSERT_TRUE(registry);
  en::HostPayment report_payment;
  auto funder = std::make_shared<kn::ConstructionFunder>(
      kn::ConstructionFunder{.charge =
                                 [&](std::uint64_t bytes) {
                                   EXPECT_EQ(report_payment.bytes(), 0U);
                                   auto paid = node_.PrepayHost(bytes);
                                   if (!paid) return false;
                                   report_payment = std::move(*paid);
                                   return true;
                                 },
                             .release =
                                 [&](std::uint64_t bytes) {
                                   EXPECT_EQ(bytes, report_payment.bytes());
                                   report_payment.Reset();
                                 }});
  auto producer =
      std::make_shared<PrivateResourceBackend>(node_, parent->launch(), log_, &*registry, funder);
  auto backing = PaidPrivateBacking::Make(node_, log_);
  ASSERT_TRUE(backing);
  auto view =
      producer->Resources(producer, {0x100000, 512}, std::move(*parent), std::move(*backing));
  ASSERT_TRUE(view);
  llmp::ir::Builder builder;
  auto graph = std::move(builder).Finish();
  ASSERT_TRUE(graph);
  const llmp::components::GraphBuildIO io{*graph, {}, {}, {}};
  auto program =
      en::BuildComponentProgram(io, producer->backend(), {}, {}, {}, std::nullopt, {}, {}, &*view);
  ASSERT_TRUE(program) << ts::Failed(program).value_or("");
  EXPECT_TRUE((*program)->UsesResources(*view));
  EXPECT_TRUE((*program)->Bind(*view->launch()));
  EXPECT_GT(report_payment.bytes(), 0U);
  auto* launch = view->launch();
  *view = {};
  EXPECT_TRUE((*program)->Bind(*launch));
  EXPECT_FALSE(owned_->Release());
  EXPECT_TRUE(log_.empty());
  program->reset();
  EXPECT_EQ(report_payment.bytes(), 0U);
  EXPECT_EQ(std::count(log_.begin(), log_.end(), "view destroyed"), 1);
  EXPECT_EQ(std::count(log_.begin(), log_.end(), "program destroyed"), 1);
}

TEST_F(PrivateResourcesTest, PrivateProgramsRetainTheirBindingBackingAndReceiptUntilDestruction) {
  auto parent = owned_->KeepResources();
  ASSERT_TRUE(parent);
  auto producer = std::make_shared<PrivateResourceBackend>(node_, parent->launch(), log_);
  auto backing = PaidPrivateBacking::Make(node_, log_);
  ASSERT_TRUE(backing);
  auto view =
      producer->Resources(producer, {0x100000, 512}, std::move(*parent), std::move(*backing));
  ASSERT_TRUE(view) << ts::Failed(view).value_or(kn::ResourceFailure{}).what;
  EXPECT_EQ(view->host_bytes(), producer->charged);
  auto* private_launch = view->launch();
  llmp::ir::Builder builder;
  auto graph = std::move(builder).Finish();
  ASSERT_TRUE(graph);
  auto registry = llmp::execution::Registry::Create({});
  ASSERT_TRUE(registry);
  auto plan = pl::Plan(graph->Clone(), *registry, {}, {});
  ASSERT_TRUE(plan);
  const kn::Addresses addresses{};
  const kn::LowerInput input{*plan, llmp::components::GraphBuildIO{*graph, {}, {}, {}}, addresses};
  auto program = view->Lower(input);
  ASSERT_TRUE(program);
  auto ordinary = owned_->KeepResources();
  ASSERT_TRUE(ordinary);
  auto foreign = std::make_shared<PrivateResourceBackend>(node_, ordinary->launch(), log_);
  const auto wrong_source = en::BuildComponentProgram(input.io, foreign->backend(), {}, addresses,
                                                      {}, std::nullopt, {}, {}, &*view);
  ASSERT_FALSE(wrong_source);
  EXPECT_NE(wrong_source.error().find("canonical planning backend"), std::string::npos);
  EXPECT_FALSE((*program)->Bind(*ordinary->launch()));
  EXPECT_TRUE((*program)->Bind(*private_launch));
  ordinary = kn::ParentResources{};
  auto self = std::move(*view);
  auto* alias = &self;
  self = std::move(*alias);
  EXPECT_TRUE(self.Ready());
  self = {};
  EXPECT_TRUE(log_.empty());
  EXPECT_FALSE(owned_->Release());
  EXPECT_GT(producer->charged, 0U);
  EXPECT_EQ(producer->refunded, 0U);
  program->reset();
  const std::vector<std::string> expected{"program destroyed", "view destroyed", "view refunded",
                                          "backing destroyed"};
  EXPECT_EQ(log_, expected);
  EXPECT_EQ(producer->refunded, producer->charged);
}

TEST_F(PrivateResourcesTest, FailedPaymentAndFactoryReturnTheirOwnersWithoutPublishingAView) {
  for (bool payment : {false, true}) {
    auto parent = owned_->KeepResources();
    ASSERT_TRUE(parent);
    auto producer = std::make_shared<PrivateResourceBackend>(node_, parent->launch(), log_);
    producer->refuse_payment = !payment;
    producer->refuse_factory = payment;
    auto backing = PaidPrivateBacking::Make(node_, log_);
    ASSERT_TRUE(backing);
    auto refused =
        producer->Resources(producer, {0x100000, 512}, std::move(*parent), std::move(*backing));
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().error,
              payment ? kn::ResourceError::kOwnership : kn::ResourceError::kCapacity);
    EXPECT_EQ(producer->factories, payment ? 1U : 0U);
    EXPECT_EQ(producer->charged, producer->refunded);
    EXPECT_EQ(log_.back(), "backing destroyed");
    EXPECT_TRUE(owned_->KeepResources());
    log_.clear();
  }
}

TEST_F(PrivateResourcesTest, ConsumerThreadLastReleaseReturnsTheOriginalPaymentOnce) {
  auto parent = owned_->KeepResources();
  ASSERT_TRUE(parent);
  auto producer = std::make_shared<PrivateResourceBackend>(node_, parent->launch(), log_);
  auto backing = PaidPrivateBacking::Make(node_, log_);
  ASSERT_TRUE(backing);
  auto view =
      producer->Resources(producer, {0x100000, 512}, std::move(*parent), std::move(*backing));
  ASSERT_TRUE(view);
  owned_.reset();  // Node owns cleanup even when the consumer drops the last view.
  std::thread consumer([owned = std::move(*view)]() mutable { owned = {}; });
  consumer.join();
  EXPECT_EQ(producer->charged, producer->refunded);
  const std::vector<std::string> expected{"view destroyed", "view refunded", "backing destroyed"};
  EXPECT_EQ(log_, expected);
  EXPECT_TRUE(node_.TearDown({}));
  EXPECT_EQ(std::count(log_.begin(), log_.end(), "launch"), 1);
}

class PrivateUnprovenProbe final : public PrivateResourcesTest {
 public:
  void TestBody() override {}
  void Exercise() {
    SetUp();
    if (HasFatalFailure()) return;
    auto parent = owned_->KeepResources();
    ASSERT_TRUE(parent);
    auto* actual = owned_.get();
    auto producer = std::make_shared<PrivateResourceBackend>(node_, parent->launch(), log_);
    auto backing = PaidPrivateBacking::Make(node_, log_);
    ASSERT_TRUE(backing);
    auto view =
        producer->Resources(producer, {0x100000, 512}, std::move(*parent), std::move(*backing));
    ASSERT_TRUE(view);
    view_ = std::move(*view);
    producer_ = producer;
    owned_.reset();  // The node and real private view retain the complete runner.
    bool invoked = false;
    auto& execution = static_cast<llmp::providers::fake::FakeDeviceExecution&>(node_.execution());
    execution.FailNextQuery(llmp::providers::ProviderError::kUnknown);
    en::JobReport report;
    const auto ran = node_.Job(
        {},
        [&](llmp::providers::NativeStream stream) {
          invoked = true;
          const auto filled = llmp::providers::FillAsync(stream, target_.data(), 3, target_.size());
          return filled.ok() ? llmp::scheduler::JobResult::kQueued
                             : llmp::scheduler::JobResult::kUnknown;
        },
        "private resource lost-fence control", 0, {}, &report);
    ASSERT_TRUE(invoked);
    ASSERT_FALSE(ran);
    ASSERT_EQ(report.retirement, en::JobReport::Retirement::kUnproven);
    EXPECT_FALSE(actual->Release());
    const auto occupied = node_.catalog().OccupancyOf(node_.domain()).Total();
    const std::array<en::PagedModel*, 1> models{actual};
    EXPECT_FALSE(node_.TearDown(models));
    EXPECT_EQ(node_.catalog().OccupancyOf(node_.domain()).Total(), occupied);
    EXPECT_TRUE(log_.empty());  // No program/context/backing/control destruction or refund.
    EXPECT_EQ(producer->refunded, 0U);
    EXPECT_GT(producer->charged, 0U);
    EXPECT_TRUE(view_.Ready());  // A failed fence did not invoke the authenticated drain hook.
    // Deliberately do not destroy the node, landing, view or payer. No status or
    // destructor establishes retirement for the actual submitted operation.
  }

 private:
  std::shared_ptr<PrivateResourceBackend> producer_;
  kn::ExecutionResources view_;
  std::array<std::byte, 256> target_{};
};

TEST(ModelRunnerWorkingSetTest, BlockDrafterUsesBoundedC4DraftFloorInsteadOfArMixedFloor) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  std::filesystem::create_directories(scratch);

  const auto measure_floor = [&](bool with_c4_ar_draft, bool with_block_draft) -> std::uint64_t {
    en::PagedNode node(en::NodeSettings{
        .compute_streams = 1, .slots = 4, .copy_lane = true, .slot_bytes = kExtent});
    EXPECT_TRUE(node.Open());
    const std::array<std::pair<std::uint32_t, md::StateContract>, 1> layers{
        {{0, {.tensors = {{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096}}}}}};
    const std::vector<en::StageState> stages{
        {.name = "target", .layout = md::Layout(layers, kContext, 256).value()},
        {.name = "drafter", .layout = md::Layout(layers, kContext, 256).value()},
    };
    ts::FakeSourceOptions src_opts;
    for (const en::StageState& s : stages) src_opts.layouts.push_back(s.layout);
    auto source = std::make_unique<ts::FakeStepSource>(std::move(src_opts));

    en::RunnerConfig config;
    config.slots = {.model = "FakeBlockDrafter",
                    .slots = 4,
                    .stages = stages,
                    .spec = {},
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    config.max_verify_rows = 8;
    config.setup_shapes = {Shape(pl::Phase::kPrefill, {Seg(0, 0, 32, 1)})};
    if (with_c4_ar_draft) {
      config.setup_shapes.push_back(pl::StepShape{
          .stage = 1,
          .phase = pl::Phase::kDraft,
          .segments = {Seg(0, 0, 2, 1), Seg(1, 0, 2, 1), Seg(2, 0, 2, 1), Seg(3, 0, 2, 1)},
          .row_invariant = false,
          .read_align = 256});
    }
    if (with_block_draft) {
      config.setup_shapes.push_back(pl::StepShape{
          .stage = 1,
          .phase = pl::Phase::kDraft,
          .segments = {Seg(0, 0, 8, 7), Seg(1, 0, 8, 7), Seg(2, 0, 8, 7), Seg(3, 0, 8, 7)},
          .row_invariant = false,
          .read_align = 256});
    }
    config.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return std::make_unique<kn::RecordingLaunch>();
    };

    auto created = en::ModelRunner::Create(node, std::move(config), std::move(source), 0, 0);
    EXPECT_TRUE(created.has_value()) << (created ? "" : created.error());
    if (!created) return 0;
    auto runner = std::move(*created);
    const auto setup = runner->Setup();
    EXPECT_TRUE(setup.has_value()) << ts::Failed(setup).value_or("");
    const std::uint64_t floor = runner->working_set_plan_bytes();
    EXPECT_TRUE(runner->Release().has_value());
    const bool closed = node.TearDown({}).has_value();
    EXPECT_TRUE(closed);
    return floor;
  };

  const std::uint64_t base_only =
      measure_floor(/*with_c4_ar_draft=*/false, /*with_block_draft=*/false);
  const std::uint64_t ar_with_c4 =
      measure_floor(/*with_c4_ar_draft=*/true, /*with_block_draft=*/false);
  const std::uint64_t block_only =
      measure_floor(/*with_c4_ar_draft=*/false, /*with_block_draft=*/true);
  const std::uint64_t block_with_c4 =
      measure_floor(/*with_c4_ar_draft=*/true, /*with_block_draft=*/true);

  ASSERT_GT(ar_with_c4, base_only);
  ASSERT_EQ((ar_with_c4 - base_only) % 201U, 0U);
  const std::uint64_t c4_plan_bytes = (ar_with_c4 - base_only) / 201U;
  ASSERT_GT(c4_plan_bytes, 0U);
  // AR drafters reserve c4_draft_mixed_floor = 200 (+1 setup shape); block drafters
  // (block_draft_plan_bytes != 0) reserve the bounded c4_draft_mixed_floor = 16 (+1).
  EXPECT_EQ(block_with_c4 - block_only, 17U * c4_plan_bytes);
  EXPECT_LT(block_with_c4, ar_with_c4);
  // kBlockDraftFloor = 6 (+1 setup shape) for block drafters.
  ASSERT_GT(block_only, base_only);
  EXPECT_EQ((block_only - base_only) % 7U, 0U);
}

TEST(ModelRunnerWorkingSetTest, BlockDrafterUsesBoundedC4VerifyFloorInsteadOfArMixedFloor) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  std::filesystem::create_directories(scratch);

  const auto measure_floor = [&](bool with_c4_verify, bool with_block_draft) -> std::uint64_t {
    en::PagedNode node(en::NodeSettings{
        .compute_streams = 1, .slots = 4, .copy_lane = true, .slot_bytes = kExtent});
    EXPECT_TRUE(node.Open());
    const std::array<std::pair<std::uint32_t, md::StateContract>, 1> layers{
        {{0, {.tensors = {{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096}}}}}};
    const std::vector<en::StageState> stages{
        {.name = "target", .layout = md::Layout(layers, kContext, 256).value()},
        {.name = "drafter", .layout = md::Layout(layers, kContext, 256).value()},
    };
    ts::FakeSourceOptions src_opts;
    for (const en::StageState& s : stages) src_opts.layouts.push_back(s.layout);
    auto source = std::make_unique<ts::FakeStepSource>(std::move(src_opts));

    en::RunnerConfig config;
    config.slots = {.model = "FakeBlockDrafterVerify",
                    .slots = 4,
                    .stages = stages,
                    .spec = {},
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    config.max_verify_rows = 16;
    config.setup_shapes = {Shape(pl::Phase::kPrefill, {Seg(0, 0, 32, 1)})};
    if (with_c4_verify) {
      config.setup_shapes.push_back(pl::StepShape{
          .stage = 0,
          .phase = pl::Phase::kVerify,
          .segments = {Seg(0, 0, 8, 8), Seg(1, 0, 8, 8), Seg(2, 0, 8, 8), Seg(3, 0, 8, 8)},
          .row_invariant = false,
          .read_align = 256});
    }
    if (with_block_draft) {
      config.setup_shapes.push_back(pl::StepShape{
          .stage = 1,
          .phase = pl::Phase::kDraft,
          .segments = {Seg(0, 0, 8, 7), Seg(1, 0, 8, 7), Seg(2, 0, 8, 7), Seg(3, 0, 8, 7)},
          .row_invariant = false,
          .read_align = 256});
    }
    config.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return std::make_unique<kn::RecordingLaunch>();
    };

    auto created = en::ModelRunner::Create(node, std::move(config), std::move(source), 0, 0);
    EXPECT_TRUE(created.has_value()) << (created ? "" : created.error());
    if (!created) return 0;
    auto runner = std::move(*created);
    const auto setup = runner->Setup();
    EXPECT_TRUE(setup.has_value()) << ts::Failed(setup).value_or("");
    const std::uint64_t floor = runner->working_set_plan_bytes();
    EXPECT_TRUE(runner->Release().has_value());
    const bool closed = node.TearDown({}).has_value();
    EXPECT_TRUE(closed);
    return floor;
  };

  const std::uint64_t base_only =
      measure_floor(/*with_c4_verify=*/false, /*with_block_draft=*/false);
  const std::uint64_t ar_with_c4 =
      measure_floor(/*with_c4_verify=*/true, /*with_block_draft=*/false);
  const std::uint64_t block_only =
      measure_floor(/*with_c4_verify=*/false, /*with_block_draft=*/true);
  const std::uint64_t block_with_c4 =
      measure_floor(/*with_c4_verify=*/true, /*with_block_draft=*/true);

  ASSERT_GT(ar_with_c4, base_only);
  // AR drafters with max_verify_rows > 8 reserve c4_verify_mixed_floor = 26 (+1 setup shape).
  ASSERT_EQ((ar_with_c4 - base_only) % 27U, 0U);
  const std::uint64_t c4_verify_bytes = (ar_with_c4 - base_only) / 27U;
  ASSERT_GT(c4_verify_bytes, 0U);
  // Block drafters reserve c4_verify_mixed_floor = 6 (+1 setup shape).
  EXPECT_EQ(block_with_c4 - block_only, 7U * c4_verify_bytes);
  EXPECT_LT(block_with_c4, ar_with_c4);
}

TEST(PrivateResourcesDeathTest, FailedFenceKeepsTheCompleteEnvironmentAndCannotGrantDrain) {
  EXPECT_EXIT(([] {
                auto* probe = new PrivateUnprovenProbe;
                probe->Exercise();
                const auto* result =
                    ::testing::UnitTest::GetInstance()->current_test_info()->result();
                for (int i = 0; i < result->total_part_count(); ++i) {
                  const auto& part = result->GetTestPartResult(i);
                  if (part.failed())
                    std::fprintf(stderr, "%s:%d: %s\n", part.file_name(), part.line_number(),
                                 part.message());
                }
                std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
              }()),
              ::testing::ExitedWithCode(0), "");
}

TEST_F(PrivateResourcesTest, ExplicitReleaseCannotClaimTheNodesDrainProof) {
  const auto refused = owned_->Release();
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("node-authenticated drain"), std::string::npos);
  EXPECT_TRUE(log_.empty());
  EXPECT_TRUE(owned_->KeepResources());
}

TEST(PrivateResourcesDeathTest, NodeDestructionCannotContinueWithLiveAdoptedResources) {
  EXPECT_DEATH(([] {
                 // This probe uses the real fixture's adopted owner; deliberately deleting
                 // its node before canonical teardown must fail-stop before provider/member
                 // destruction can invalidate the retained launch environment.
                 struct Probe final : PrivateResourcesTest {
                   void TestBody() override {}
                   void Run() {
                     SetUp();
                     if (HasFatalFailure()) std::_Exit(2);
                   }
                   void DestroyNode() { node_.~PagedNode(); }
                 };
                 auto* probe = new Probe;
                 probe->Run();
                 probe->DestroyNode();
               }()),
               "unretired adopted runner resources");
}

TEST(ScratchStackTest, NestedEmptyAndInteriorFreePreserveTheRealTop) {
  using Stack = kn::ggml::ScratchStack;
  std::array<Stack::Block, 3> blocks{};
  Stack stack(blocks);
  ASSERT_EQ(Stack::Capacity(513), 3U);
  EXPECT_EQ(stack.Allocate(0, 0), 0U);
  EXPECT_TRUE(stack.empty());
  EXPECT_EQ(stack.Allocate(1, 513), 0U);
  EXPECT_EQ(stack.Allocate(0, 513), 0U);
  EXPECT_EQ(stack.Allocate(1, 513), 256U);
  EXPECT_EQ(stack.Allocate(1, 513), 512U);
  EXPECT_FALSE(stack.Allocate(1, 1024));  // Exact paid descriptor capacity, no allocation.
  EXPECT_TRUE(stack.Free(256, 1));
  EXPECT_TRUE(stack.Free(0, 0));
  EXPECT_FALSE(stack.Free(0, 2));
  EXPECT_FALSE(stack.Free(256, 1));
  EXPECT_TRUE(stack.Free(512, 1));
  EXPECT_EQ(stack.Allocate(257, 513), 256U);
  EXPECT_TRUE(stack.Free(256, 257));
  EXPECT_TRUE(stack.Free(0, 1));
  EXPECT_TRUE(stack.empty());
  EXPECT_EQ(stack.peak(), 513U);
  stack.ResetPeak();
  EXPECT_EQ(stack.peak(), 0U);
}

TEST(ComputedMaskTest, FloatAndHalfShareVisibilityAndRejectWrongExtents) {
  const pl::StepShape shape{.segments = {{.rows = 3, .past = 9, .read_cells = 16, .outputs = 3}}};
  {
    const pl::StepShape causal{.segments = {{.rows = 2, .past = 1, .read_cells = 4, .outputs = 2}}};
    const kn::InputSlot slot{.segment = 0,
                             .kind = kn::InputKind::kMaskF32,
                             .cells = {.capacity = 4},
                             .read = 4,
                             .mask_rows = 3};
    std::array<float, 12> actual{};
    ASSERT_TRUE(
        en::step_inputs::WriteComputed(slot, causal, std::as_writable_bytes(std::span(actual))));
    const float hidden = -std::numeric_limits<float>::infinity();
    EXPECT_EQ(actual, (std::array<float, 12>{0, 0, hidden, hidden, 0, 0, 0, hidden, hidden, hidden,
                                             hidden, hidden}));
  }
  for (const bool ring : {false, true}) {
    for (const bool frozen : {false, true}) {
      for (const bool ahead : {false, true}) {
        for (const std::uint32_t block : {0U, 4U}) {
          kn::InputSlot slot{
              .segment = 0,
              .kind = kn::InputKind::kMask,
              .cells = {.capacity = 16, .ring = ring, .frozen = frozen, .block = block},
              .read = 4,
              .window = 5,
              .mask_rows = 5,
              .ahead = ahead};
          std::array<std::uint16_t, 20> half{};
          std::array<float, 20> full{};
          ASSERT_TRUE(
              en::step_inputs::WriteComputed(slot, shape, std::as_writable_bytes(std::span(half))));
          slot.kind = kn::InputKind::kMaskF32;
          ASSERT_TRUE(
              en::step_inputs::WriteComputed(slot, shape, std::as_writable_bytes(std::span(full))));
          for (std::size_t i = 0; i < full.size(); ++i) {
            EXPECT_TRUE(half[i] == 0 || half[i] == 0xFC00);
            if (half[i] == 0)
              EXPECT_EQ(full[i], 0.0F);
            else
              EXPECT_EQ(full[i], -std::numeric_limits<float>::infinity());
            if (i >= 12) EXPECT_EQ(full[i], -std::numeric_limits<float>::infinity());
          }
          EXPECT_FALSE(
              en::step_inputs::WriteComputed(slot, shape, std::as_writable_bytes(std::span(half))));
          slot.kind = kn::InputKind::kMask;
          EXPECT_FALSE(
              en::step_inputs::WriteComputed(slot, shape, std::as_writable_bytes(std::span(full))));
          slot.mask_rows = 2;
          EXPECT_FALSE(
              en::step_inputs::WriteComputed(slot, shape, std::as_writable_bytes(std::span(half))));
        }
      }
    }
  }
}

TEST(ComputedMaskTest, SingleRowDecodeFastPathMatchesCellPositions) {
  constexpr std::uint16_t kHiddenHalf = 0xFC00;
  const float kHiddenFloat = -std::numeric_limits<float>::infinity();
  for (const bool ring : {false, true}) {
    for (const std::uint64_t cap : {8ULL, 16ULL}) {
      for (const std::uint32_t read : {4U, 8U, 16U}) {
        if (ring && read > cap) continue;
        for (const std::uint32_t window : {0U, 1U, 3U, 8U, 12U, 16U}) {
          for (const std::uint32_t past : {0U, 1U, 3U, 7U, 8U, 9U, 15U, 16U, 23U, 31U}) {
            const pl::StepShape shape{
                .segments = {{.rows = 1, .past = past, .read_cells = read, .outputs = 1}}};
            for (const std::uint32_t mask_rows : {1U, 2U}) {
              const kn::InputSlot half_slot{.segment = 0,
                                            .kind = kn::InputKind::kMask,
                                            .cells = {.capacity = cap, .ring = ring},
                                            .read = read,
                                            .window = window,
                                            .mask_rows = mask_rows};
              std::vector<std::uint16_t> half(std::size_t{read} * mask_rows, 1U);
              ASSERT_TRUE(en::step_inputs::WriteComputed(half_slot, shape,
                                                         std::as_writable_bytes(std::span(half))));
              kn::InputSlot float_slot = half_slot;
              float_slot.kind = kn::InputKind::kMaskF32;
              std::vector<float> full(std::size_t{read} * mask_rows, 1.0F);
              ASSERT_TRUE(en::step_inputs::WriteComputed(float_slot, shape,
                                                         std::as_writable_bytes(std::span(full))));
              const std::uint64_t end = std::uint64_t{past} + 1;
              for (std::uint32_t r = 0; r < mask_rows; ++r) {
                for (std::uint64_t c = 0; c < read; ++c) {
                  bool expected_seen = false;
                  if (r == 0 && c < end) {
                    const std::int64_t pos =
                        ring ? static_cast<std::int64_t>(c + (((end - 1 - c) / cap) * cap))
                             : static_cast<std::int64_t>(c);
                    const bool in_win = window == 0 || (std::int64_t{past} - pos < window);
                    expected_seen = pos >= 0 && pos <= std::int64_t{past} && in_win;
                  }
                  const std::size_t idx = (r * read) + c;
                  EXPECT_EQ(half[idx], expected_seen ? 0U : kHiddenHalf)
                      << "ring=" << ring << " cap=" << cap << " read=" << read
                      << " window=" << window << " past=" << past << " r=" << r << " c=" << c;
                  if (expected_seen) {
                    EXPECT_EQ(full[idx], 0.0F);
                  } else {
                    EXPECT_EQ(full[idx], kHiddenFloat);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

namespace {

// Minimal rebindable wrapper over a FakeStepSource program for testing
// ModelRunner's lazy RebindPlansOf / FinishRebind / CaptureAhead paths.
class RebindableStepProgram final : public kn::StepProgram {
 public:
  RebindableStepProgram(std::unique_ptr<kn::StepProgram> inner, std::shared_ptr<bool> fail_rebind,
                        std::shared_ptr<int> rebind_calls)
      : inner_(std::move(inner)),
        fail_rebind_(std::move(fail_rebind)),
        rebind_calls_(std::move(rebind_calls)) {}
  void ConstructionPaid() override { inner_->ConstructionPaid(); }
  std::uint64_t scratch_bytes() const override { return inner_->scratch_bytes(); }
  std::uint64_t pool_bytes() const override { return inner_->pool_bytes(); }
  std::uint64_t private_pool_bytes() const override { return inner_->private_pool_bytes(); }
  std::uint64_t lane_scratch_bytes() const override { return inner_->lane_scratch_bytes(); }
  std::uint64_t host_bytes() const override { return inner_->host_bytes(); }
  std::uint64_t launches() const override { return inner_->launches(); }
  void ReportPlan(const kn::PlanReportSink& sink) const override { inner_->ReportPlan(sink); }
  void StreamPlanReport(const kn::PlanReportSink& sink) const override {
    inner_->StreamPlanReport(sink);
  }
  kn::PlanCoverage plan_coverage() const override { return inner_->plan_coverage(); }
  std::span<const kn::InputSlot> inputs() const override { return inner_->inputs(); }
  std::span<const kn::OutputSlot> outputs() const override { return inner_->outputs(); }
  std::span<const kn::OutputSlot> retained() const override { return inner_->retained(); }
  std::span<const kn::TensorUse> tensors() const override { return inner_->tensors(); }
  const llmp::execution::BoundPlan* bound() const override { return inner_->bound(); }
  bool capturable() const override { return inner_->capturable(); }
  bool rebindable() const override { return true; }
  std::expected<std::vector<std::uint64_t>, kn::StepFailure> RebindTable(
      const kn::Addresses& /*addresses*/) const override {
    return std::vector<std::uint64_t>{1U};
  }
  std::expected<void, kn::StepFailure> Rebind(std::span<const std::uint64_t> table) override {
    ++*rebind_calls_;
    if (table.size() != 1U)
      return std::unexpected(kn::StepFailure{.detail = "wrong rebind table size"});
    if (*fail_rebind_) return std::unexpected(kn::StepFailure{.detail = "injected rebind failure"});
    return {};
  }
  std::expected<void, kn::StepFailure> Bind(kn::StepLaunch& launch) override {
    return inner_->Bind(launch);
  }
  std::expected<void, kn::StepFailure> Position(std::span<const std::uint32_t> past) override {
    return inner_->Position(past);
  }
  std::expected<void, kn::StepFailure> Run(kn::StepLaunch& launch,
                                           llmp::providers::NativeStream stream) const override {
    return inner_->Run(launch, stream);
  }
  bool warm() const override { return inner_->warm(); }
  std::expected<void, kn::StepFailure> RunWarm(
      kn::StepLaunch& launch, llmp::providers::NativeStream stream) const override {
    return inner_->RunWarm(launch, stream);
  }
  std::expected<std::unique_ptr<kn::Recorded>, kn::StepFailure> Record(
      kn::StepLaunch& launch, llmp::providers::NativeStream stream,
      const kn::StepLaunch::Body& body) const override {
    return inner_->Record(launch, stream, body);
  }

 private:
  std::unique_ptr<kn::StepProgram> inner_;
  std::shared_ptr<bool> fail_rebind_;
  std::shared_ptr<int> rebind_calls_;
};

class RebindableStepSource final : public en::StepSource {
 public:
  explicit RebindableStepSource(std::unique_ptr<ts::FakeStepSource> inner)
      : inner_(std::move(inner)) {}
  std::expected<std::optional<llmp::base::Sha256Digest>, std::string> ExecutionIdentity()
      const override {
    return inner_->ExecutionIdentity();
  }
  en::Status CheckExecutionUse(en::NumericalUse use) const override {
    return inner_->CheckExecutionUse(use);
  }
  pl::PlanKey KeyBase() const override { return inner_->KeyBase(); }
  std::expected<std::vector<en::CommitBuffer>, std::string> CommitBuffers(
      std::uint16_t stage, std::uint32_t rows) const override {
    return inner_->CommitBuffers(stage, rows);
  }
  std::expected<std::unique_ptr<kn::StepProgram>, std::string> Build(
      const pl::StepShape& shape, const kn::Addresses& addresses) override {
    ++builds_;
    auto built = inner_->Build(shape, addresses);
    if (!built) return built;
    return std::unique_ptr<kn::StepProgram>(
        std::make_unique<RebindableStepProgram>(std::move(*built), fail_rebind_, rebind_calls_));
  }
  int builds() const { return builds_; }
  int rebind_calls() const { return *rebind_calls_; }
  void set_fail_rebind(bool fail) { *fail_rebind_ = fail; }

 private:
  std::unique_ptr<ts::FakeStepSource> inner_;
  int builds_ = 0;
  std::shared_ptr<bool> fail_rebind_ = std::make_shared<bool>(false);
  std::shared_ptr<int> rebind_calls_ = std::make_shared<int>(0);
};

class CountingRoutedRecording final : public kn::RoutedRecording {
 public:
  CountingRoutedRecording(const kn::RoutedProgram* owner, int* live, std::function<void()> on_die)
      : owner_(owner), live_(live), on_die_(std::move(on_die)) {
    ++*live_;
  }
  ~CountingRoutedRecording() override {
    --*live_;
    if (on_die_) on_die_();
  }
  const kn::RoutedProgram* owner() const override { return owner_; }
  std::size_t segment() const override { return 0; }
  std::size_t nodes() const override { return 0; }
  double capture_seconds() const override { return 0; }
  double instantiate_seconds() const override { return 0; }
  std::expected<void, kn::StepFailure> Replay(const kn::RoutedAccess&, kn::StepLaunch&,
                                              llmp::providers::NativeStream) const override {
    return {};
  }

 private:
  const kn::RoutedProgram* owner_;
  int* live_;
  std::function<void()> on_die_;
};

class SlicedFakeProgram final : public kn::StepProgram {
 public:
  SlicedFakeProgram(std::vector<kn::StepSlice> slices, std::vector<std::pair<int, int>>* log)
      : slices_(std::move(slices)), log_(log) {}
  std::uint64_t scratch_bytes() const override { return 0; }
  std::uint64_t host_bytes() const override { return 0; }
  std::uint64_t launches() const override { return slices_.size(); }
  std::size_t step_count() const override { return slices_.empty() ? 0 : slices_.back().end_step; }
  std::span<const kn::InputSlot> inputs() const override { return {}; }
  std::span<const kn::OutputSlot> outputs() const override { return {}; }
  std::span<const kn::TensorUse> tensors() const override { return {}; }
  std::expected<void, kn::StepFailure> Bind(kn::StepLaunch&) override { return {}; }
  std::expected<void, kn::StepFailure> Run(kn::StepLaunch&,
                                           llmp::providers::NativeStream) const override {
    return {};
  }
  std::vector<kn::StepSlice> Slices(const kn::GroupLookup& lookup) const override {
    if (lookup) {
      std::vector<std::size_t> groups;
      if (!lookup(0x1000, 64, groups)) return {};
    }
    return slices_;
  }
  std::expected<void, kn::StepFailure> RunSlice(kn::StepLaunch&, llmp::providers::NativeStream,
                                                std::size_t first_step,
                                                std::size_t end_step) const override {
    if (log_ != nullptr) {
      log_->emplace_back(static_cast<int>(first_step), static_cast<int>(end_step));
    }
    return {};
  }

 private:
  std::vector<kn::StepSlice> slices_;
  std::vector<std::pair<int, int>>* log_;
};

}  // namespace

TEST(ModelRunnerLazyRebindTest,
     RebindPlansOfDefersEnsureSkipsCaptureAheadAndHandlesFailureAndReadOnlyReclaim) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  std::filesystem::create_directories(scratch);
  en::PagedNode node(
      en::NodeSettings{.compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  const std::uint64_t fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  const auto stages = Stages();
  ts::FakeSourceOptions src_opts;
  src_opts.layouts.push_back(stages[0].layout);
  src_opts.host_bytes = 4096;
  src_opts.launches = 8;
  auto wrapper_src =
      std::make_unique<RebindableStepSource>(std::make_unique<ts::FakeStepSource>(src_opts));
  RebindableStepSource* src = wrapper_src.get();
  const pl::StepShape s0 = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
  const pl::StepShape s1 = Shape(pl::Phase::kDecode, {Seg(1, 0, 1, 1)});
  std::vector<std::string> log;
  en::RunnerConfig cfg;
  cfg.slots = {.model = "FakeRebind",
               .slots = kSlots,
               .stages = stages,
               .spec = {},
               .read_align = 256,
               .spill_place = {},
               .spill_directory = scratch,
               .invalidate = {},
               .drop_plans = {}};
  cfg.setup_shapes = {Shape(pl::Phase::kPrefill, {Seg(0, kContext - 512, 512, 512)}),
                      Shape(pl::Phase::kDecode, {Seg(0, 0, 4, 4), Seg(1, 0, 4, 4)}, 2048)};
  cfg.launch = [&log](llmp::providers::AddressRange)
      -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
    return std::make_unique<LoggedLaunch>(&log);
  };
  cfg.graphs = true;
  cfg.share_plans = true;
  auto created = en::ModelRunner::Create(node, std::move(cfg), std::move(wrapper_src), 0, 0);
  ASSERT_TRUE(created) << created.error();
  auto runner = std::move(*created);
  ASSERT_TRUE(runner->Setup());
  ASSERT_TRUE(
      node.MapWorkspace(runner->activations_needed(), std::max(runner->pool_needed(), kExtent)));
  ASSERT_TRUE(node.Start(Bytes(fixed + (64 * kExtent))));
  ASSERT_TRUE(runner->Register());
  node.Run();
  ASSERT_TRUE(runner->Bind());
  ASSERT_TRUE(runner->slots().SelectSlots(std::vector<std::uint32_t>{0, 1}));
  ASSERT_TRUE(node.BeginRequest(0, runner->slots().execution(), "lazy rebind test"));

  const auto run_step = [&](const pl::StepShape& shape, std::uint32_t past,
                            en::StepAhead ahead = {}) {
    pl::StepShape sh = shape;
    sh.segments[0].past = past;
    sh.segments[0].read_cells = 256;
    std::vector<std::int32_t> tok{3};
    std::vector<en::SegmentWork> work{{.tokens = tok, .bytes = {}}};
    return runner->RunStep({.shape = sh, .work = work, .advance = true, .ahead = std::move(ahead)});
  };

  // Run twice on slot 0 to lower + capture its graph, once on slot 1 (shared).
  ASSERT_TRUE(run_step(s0, 0));
  ASSERT_TRUE(run_step(s0, 1));
  ASSERT_TRUE(run_step(s1, 0));
  ASSERT_EQ(runner->plans().size(), 2U);
  ASSERT_EQ(runner->plans().graphs(), 1U);
  // Capture non-plan host charges (request/runner lifetime metadata) so we can
  // assert exact zero leakage from plans, graphs, and deferred rebinds below.
  const std::uint64_t non_plan_host =
      node.host_counted() - (runner->plans().host_bytes() + runner->plans().graph_bytes());
  const int rebinds_before = src->rebind_calls();
  const int builds_before = src->builds();
  const std::uint64_t gbytes = 8U * en::kGraphNodeHostBytes;

  // Move slot 0: must defer Ensure/BindPrepared and keep the retired graph
  // charged as a read-only kGraph reclaim candidate with restore_seconds == 0.
  runner->RebindPlansOf(0);
  ASSERT_EQ(src->rebind_calls(), rebinds_before);
  ASSERT_TRUE(runner->has_retired_graphs());
  ASSERT_EQ(runner->plans().graphs(), 0U);
  std::vector<llmp::memory::ReclaimCandidate> cands1, cands2;
  runner->ReclaimCandidates(0, true, cands1);
  runner->ReclaimCandidates(0, true, cands2);
  EXPECT_TRUE(runner->has_retired_graphs());
  const auto retired_of = [](const std::vector<llmp::memory::ReclaimCandidate>& cands) {
    return std::ranges::find_if(cands, [](const llmp::memory::ReclaimCandidate& c) {
      return c.kind == llmp::memory::ReclaimKind::kGraph && c.restore_seconds == 0.0;
    });
  };
  ASSERT_NE(retired_of(cands1), cands1.end());
  ASSERT_NE(retired_of(cands2), cands2.end());
  EXPECT_EQ(retired_of(cands1)->bytes, gbytes);

  // Lookahead from slot 1 predicting slot 0 skips CaptureAhead on needs_rebind_.
  pl::StepShape next = s0;
  next.segments[0].past = 2;
  next.segments[0].read_cells = 256;
  const std::array<std::optional<pl::StepShape>, 1> predicted{next};
  auto ahead = en::StepAhead::Create(node, predicted, /*builds=*/1, /*capture=*/true);
  ASSERT_TRUE(ahead) << ahead.error();
  ASSERT_TRUE(run_step(s1, 1, std::move(*ahead)));
  // Slot 1 captured its own second-run graph, but slot 0 stayed deferred & uncaptured.
  runner->plans().ForEach([&](const en::ModelRunner::Plans::Entry& e) {
    if (e.key.shape.segments[0].slot == 0) {
      EXPECT_FALSE(e.runs[0].has_graph());
      ASSERT_NE(e.planned->shared_wrapper, nullptr);
      EXPECT_TRUE(e.planned->shared_wrapper->needs_rebind());
    }
  });

  // Running slot 0 completes the lazy rebind (no rebuild needed).
  ASSERT_TRUE(run_step(s0, 2));
  EXPECT_EQ(src->builds(), builds_before);
  EXPECT_GT(src->rebind_calls(), rebinds_before);

  // Inject a rebind failure: FinishRebind fails, EraseEntry uncharges it,
  // and Planned() re-lowers cleanly without leaking account bytes.
  runner->RebindPlansOf(0);
  src->set_fail_rebind(true);
  ASSERT_TRUE(run_step(s0, 3));
  EXPECT_EQ(src->builds(), builds_before + 1);
  runner->DropPlans();
  EXPECT_EQ(runner->plans().size(), 0U);
  EXPECT_EQ(runner->plans().host_bytes(), 0U);
  EXPECT_EQ(runner->plans().graph_bytes(), 0U);
  EXPECT_FALSE(runner->has_retired_graphs());
  EXPECT_EQ(node.host_counted(), non_plan_host);
  EXPECT_TRUE(node.EndRequest(0));
  std::array<en::PagedModel*, 1> models = {runner.get()};
  ASSERT_TRUE(node.TearDown(models));
  runner.reset();
}

TEST(ModelRunnerRetiredGraphTest,
     MultiSegmentPartialDrainKeepsChargeUntilLastSegmentAndSatisfiesReclaim) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  ASSERT_NE(scratch, nullptr);
  std::filesystem::create_directories(scratch);
  std::atomic<bool> hold_steps{false};
  en::PagedNode node(en::NodeSettings{.compute_streams = 1,
                                      .slots = 2,
                                      .copy_lane = true,
                                      .slot_bytes = kExtent,
                                      .hold_steps = &hold_steps});
  ASSERT_TRUE(node.Open());
  const std::uint64_t fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  const auto stages = Stages();
  ts::FakeSourceOptions src_opts;
  src_opts.layouts.push_back(stages[0].layout);
  src_opts.host_bytes = 4096;
  src_opts.launches = 6;
  const pl::StepShape s0 = Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)});
  const pl::StepShape s1 = Shape(pl::Phase::kDecode, {Seg(1, 0, 1, 1)});
  std::vector<std::string> log;
  en::RunnerConfig cfg;
  cfg.slots = {.model = "FakeMultiSeg",
               .slots = kSlots,
               .stages = stages,
               .spec = {},
               .read_align = 256,
               .spill_place = {},
               .spill_directory = scratch,
               .invalidate = {},
               .drop_plans = {}};
  cfg.setup_shapes = {Shape(pl::Phase::kPrefill, {Seg(0, kContext - 512, 512, 512)}),
                      Shape(pl::Phase::kDecode, {Seg(0, 0, 4, 4)}, 2048)};
  cfg.launch = [&log](llmp::providers::AddressRange)
      -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
    return std::make_unique<LoggedLaunch>(&log);
  };
  cfg.graphs = true;
  auto created = en::ModelRunner::Create(node, std::move(cfg),
                                         std::make_unique<ts::FakeStepSource>(src_opts), 0, 0);
  ASSERT_TRUE(created) << created.error();
  auto runner = std::move(*created);
  ASSERT_TRUE(runner->Setup());
  ASSERT_TRUE(
      node.MapWorkspace(runner->activations_needed(), std::max(runner->pool_needed(), kExtent)));
  ASSERT_TRUE(node.Start(Bytes(fixed + (64 * kExtent))));
  ASSERT_TRUE(runner->Register());
  node.Run();
  ASSERT_TRUE(runner->Bind());
  ASSERT_TRUE(runner->slots().SelectSlots(std::vector<std::uint32_t>{0, 1}));
  ASSERT_TRUE(node.BeginRequest(0, runner->slots().execution(), "multiseg retired test"));

  std::vector<std::int32_t> tok{3};
  std::vector<en::SegmentWork> work{{.tokens = tok, .bytes = {}}};
  ASSERT_TRUE(runner->RunStep({.shape = s0, .work = work, .advance = true, .ahead = {}}));
  // Keep a live plan on slot 1 to confirm reclaim spares it.
  ASSERT_TRUE(runner->RunStep({.shape = s1, .work = work, .advance = true, .ahead = {}}));
  ASSERT_EQ(runner->plans().size(), 2U);

  // Replace slot 0 variant 0's graph with a 2-segment RoutedRecording; when the
  // last-pushed (first-popped) segment dies, release hold_steps so
  // DrainRetiredGraphs(true) stops with the first segment still alive.
  int live = 0;
  auto& plans = const_cast<en::ModelRunner::Plans&>(runner->plans());
  en::ModelRunner::Plans::Entry* entry = nullptr;
  plans.ForEach([&](const en::ModelRunner::Plans::Entry& e) {
    if (e.key.shape.segments[0].slot == 0) {
      entry = const_cast<en::ModelRunner::Plans::Entry*>(&e);
    }
  });
  ASSERT_NE(entry, nullptr);
  ASSERT_TRUE(plans.ChargeGraph(*entry, 0));
  entry->runs[0].routed_graphs.clear();
  entry->runs[0].routed_graphs.push_back(
      std::make_unique<CountingRoutedRecording>(nullptr, &live, nullptr));
  entry->runs[0].routed_graphs.push_back(
      std::make_unique<CountingRoutedRecording>(nullptr, &live, [&] { hold_steps.store(false); }));
  ASSERT_EQ(live, 2);
  const std::uint64_t gbytes = 6U * en::kGraphNodeHostBytes;

  // Move slot 0: variant 0's 2 segments move into retired_graphs_ under one
  // reclaim id, with full charge attached to the first-pushed (last-popped) one.
  runner->RebindPlansOf(0);
  EXPECT_EQ(live, 2);
  EXPECT_TRUE(runner->has_retired_graphs());

  // Inside a pending DirectStep meanwhile: popping segment 2 drops hold_steps,
  // stopping partial drain with segment 1 still alive and fully charged.
  hold_steps.store(true);
  ASSERT_TRUE(node.Job(
      runner->slots().execution(),
      [](llmp::providers::NativeStream) { return llmp::scheduler::JobResult::kQueued; },
      "partial drain probe", 0, [&] { runner->DrainRetiredGraphs(/*only_while_pending=*/true); }));
  EXPECT_EQ(live, 1);

  std::vector<llmp::memory::ReclaimCandidate> cands;
  runner->ReclaimCandidates(0, true, cands);
  const auto retired = std::ranges::find_if(cands, [](const llmp::memory::ReclaimCandidate& c) {
    return c.kind == llmp::memory::ReclaimKind::kGraph && c.restore_seconds == 0.0;
  });
  ASSERT_NE(retired, cands.end());
  EXPECT_EQ(retired->bytes, gbytes);

  // Reclaim shortfall of gbytes is satisfied solely by the retired graph
  // without evicting the live plan.
  const auto run = llmp::memory::RunReclaim(
      gbytes, /*partial=*/false,
      [&](std::vector<llmp::memory::ReclaimCandidate>& out, double&) {
        runner->ReclaimCandidates(0, true, out);
      },
      [&](const llmp::memory::ReclaimCandidate& c) { return runner->Reclaim(c.kind, c.id); });
  EXPECT_FALSE(run.short_of_need);
  EXPECT_EQ(run.freed, gbytes);
  EXPECT_EQ(live, 0);
  EXPECT_FALSE(runner->has_retired_graphs());
  EXPECT_EQ(runner->plans().size(), 1U);  // live plan spared!
  EXPECT_TRUE(node.EndRequest(0));
  std::array<en::PagedModel*, 1> models = {runner.get()};
  ASSERT_TRUE(node.TearDown(models));
}

TEST(StepProgramSliceTest, DefaultsAreEmptyAndRefuseSlicedExecution) {
  class PlainProgram final : public kn::StepProgram {
   public:
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 0; }
    std::span<const kn::InputSlot> inputs() const override { return {}; }
    std::span<const kn::OutputSlot> outputs() const override { return {}; }
    std::span<const kn::TensorUse> tensors() const override { return {}; }
    std::expected<void, kn::StepFailure> Bind(kn::StepLaunch&) override { return {}; }
    std::expected<void, kn::StepFailure> Run(kn::StepLaunch&,
                                             llmp::providers::NativeStream) const override {
      return {};
    }
  };
  PlainProgram plain;
  EXPECT_EQ(plain.step_count(), 0U);
  EXPECT_TRUE(plain.Slices({}).empty());
  kn::StepLaunch* launch = nullptr;
  (void)launch;
}

TEST(StepProgramSliceTest, LayerSwapContextSlicesReportGroupsAndWaitValidation) {
  std::vector<std::pair<int, int>> ran;
  std::vector<kn::StepSlice> slices{
      {.first_step = 0, .end_step = 2, .groups = {0}, .weights = {}},
      {.first_step = 2, .end_step = 5, .groups = {1}, .weights = {}},
      {.first_step = 5, .end_step = 7, .groups = {2}, .weights = {}},
  };
  SlicedFakeProgram prog(slices, &ran);
  EXPECT_EQ(prog.step_count(), 7U);
  const auto got = prog.Slices({});
  ASSERT_EQ(got.size(), 3U);
  EXPECT_EQ(got[0].first_step, 0U);
  EXPECT_EQ(got[1].end_step, 5U);
  EXPECT_EQ(got[2].groups.front(), 2U);
  EXPECT_TRUE(
      prog.Slices([](std::uint64_t, std::uint64_t, std::vector<std::size_t>&) { return false; })
          .empty());
}

namespace {

class TargetReadFakeStepSource final : public en::StepSource {
 public:
  explicit TargetReadFakeStepSource(ts::FakeSourceOptions options,
                                    std::optional<std::size_t> target_read_group)
      : inner_(std::move(options)), target_read_group_(target_read_group) {}

  pl::PlanKey KeyBase() const override { return inner_.KeyBase(); }
  std::optional<std::vector<llmp::catalog::ExtentId>> TargetReadDrafterExtents(
      std::span<const en::PagedWeights* const> weights) const override {
    if (!target_read_group_) return std::nullopt;
    if (weights.size() <= 1 || weights[1] == nullptr) return std::vector<llmp::catalog::ExtentId>{};
    const auto& art = weights[1]->artifact();
    if (*target_read_group_ >= art.groups().size()) return std::nullopt;
    std::uint32_t res_index = 0;
    bool found = false;
    for (std::uint32_t i = 0; i < art.resources().size(); ++i) {
      if (art.resources()[i].group == *target_read_group_) {
        res_index = i;
        found = true;
        break;
      }
    }
    if (!found) return std::nullopt;
    const std::uint64_t addr = weights[1]->resource_address(res_index);
    const std::uint64_t bytes = art.resources()[res_index].bytes.value();
    std::vector<llmp::catalog::ExtentId> out(64);
    auto count = weights[1]->ExtentsTouching(addr, bytes, out);
    if (!count) return std::nullopt;
    out.resize(*count);
    return out;
  }
  std::expected<std::unique_ptr<kn::StepProgram>, std::string> Build(
      const pl::StepShape& shape, const kn::Addresses& addresses) override {
    return inner_.Build(shape, addresses);
  }

 private:
  ts::FakeStepSource inner_;
  std::optional<std::size_t> target_read_group_;
};

bool ClosureContains(const llmp::catalog::Closure& closure, llmp::catalog::ExtentId id) {
  return std::ranges::any_of(closure.extents,
                             [id](const auto& entry) { return entry.first == id; });
}

struct DeferredDrafterFixture {
  explicit DeferredDrafterFixture(std::string_view test_name,
                                  std::optional<std::size_t> target_read_group,
                                  bool use_default_source)
      : node(en::NodeSettings{.compute_streams = 1,
                              .slots = 2,
                              .copy_lane = true,
                              .slot_bytes = kExtent,
                              .direct_steps = true}) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    EXPECT_NE(scratch, nullptr);
    if (scratch == nullptr) return;
    scratch_dir = std::filesystem::path(scratch) / std::string(test_name);
    std::error_code ec;
    std::filesystem::remove_all(scratch_dir, ec);
    std::filesystem::create_directories(scratch_dir);
    EXPECT_TRUE(node.Open());
    fixed = node.catalog().OccupancyOf(node.domain()).Total().value();

    const format::TensorFormat dense_fmt{.encoding = format::Encoding::kF32,
                                         .layout = format::Layout::kDense,
                                         .shape = {.ne = {16, 16, 1, 1}, .rank = 2}};
    llmp::test::V1Plan target_plan;
    target_plan.groups = {{.kind = llmp::artifact::GroupKind::kGlobal,
                           .resources = {{.name = "target_w", .format = dense_fmt}}}};
    auto target_w = std::make_unique<en::PagedWeights>();
    EXPECT_TRUE(target_w->Open(
        llmp::test::Publish(scratch_dir / "target", llmp::test::Render(target_plan))));
    const en::PagedWeights* tw_ptr = target_w.get();

    llmp::test::V1Plan drafter_plan;
    drafter_plan.groups = {{.kind = llmp::artifact::GroupKind::kGlobal,
                            .resources = {{.name = "fc_weight", .format = dense_fmt}}},
                           {.kind = llmp::artifact::GroupKind::kGlobal,
                            .resources = {{.name = "drafter_layer0", .format = dense_fmt}}}};
    auto drafter_w = std::make_unique<en::PagedWeights>();
    EXPECT_TRUE(drafter_w->Open(
        llmp::test::Publish(scratch_dir / "drafter", llmp::test::Render(drafter_plan))));
    const en::PagedWeights* dw_ptr = drafter_w.get();

    const std::array<std::pair<std::uint32_t, md::StateContract>, 1> layers{
        {{0, {.tensors = {{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = 4096}}}}}};
    const std::vector<en::StageState> stages{
        {.name = "target", .layout = md::Layout(layers, kContext, 256).value()},
        {.name = "drafter", .layout = md::Layout(layers, kContext, 256).value()},
    };
    ts::FakeSourceOptions src_opts;
    for (const en::StageState& s : stages) src_opts.layouts.push_back(s.layout);
    std::unique_ptr<en::StepSource> source;
    if (use_default_source) {
      source = std::make_unique<ts::FakeStepSource>(std::move(src_opts));
    } else {
      source = std::make_unique<TargetReadFakeStepSource>(std::move(src_opts), target_read_group);
    }

    en::RunnerConfig config;
    config.slots = {.model = "FakeDeferredDrafter",
                    .slots = 2,
                    .stages = stages,
                    .spec = {},
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch_dir,
                    .invalidate = {},
                    .drop_plans = {}};
    config.weights.push_back(
        {.weights = std::move(target_w), .places = {en::GroupPlace::kDevice}, .slabs = {}});
    config.weights.push_back({.weights = std::move(drafter_w),
                              .places = {en::GroupPlace::kDevice, en::GroupPlace::kDevice},
                              .slabs = {}});
    config.max_verify_rows = 4;
    config.setup_shapes = {Shape(pl::Phase::kPrefill, {Seg(0, 0, 4, 1)}),
                           Shape(pl::Phase::kDecode, {Seg(0, 0, 1, 1)}),
                           pl::StepShape{.stage = 1,
                                         .phase = pl::Phase::kDraft,
                                         .segments = {Seg(0, 0, 1, 1)},
                                         .read_align = 256}};
    config.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return std::make_unique<kn::RecordingLaunch>();
    };

    auto created = en::ModelRunner::Create(node, std::move(config), std::move(source), 0, 0);
    EXPECT_TRUE(created.has_value()) << (created ? "" : created.error());
    if (!created) return;
    runner = std::move(*created);
    EXPECT_TRUE(runner->Setup());
    EXPECT_TRUE(
        node.MapWorkspace(runner->activations_needed(), std::max(runner->pool_needed(), kExtent)));
    EXPECT_TRUE(node.Start(Bytes(fixed + (64 * kExtent))));
    EXPECT_TRUE(runner->Register());
    node.Run();
    EXPECT_TRUE(runner->Bind());

    target_extents = tw_ptr->extents();
    const auto& dw = *dw_ptr;
    std::vector<llmp::catalog::ExtentId> tmp(64);
    auto g0_count =
        dw.ExtentsTouching(dw.resource_address(0), dw.artifact().resources()[0].bytes.value(), tmp);
    EXPECT_TRUE(g0_count.has_value() && *g0_count >= 1U);
    if (g0_count)
      fc_extents.assign(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(*g0_count));
    auto g1_count =
        dw.ExtentsTouching(dw.resource_address(1), dw.artifact().resources()[1].bytes.value(), tmp);
    EXPECT_TRUE(g1_count.has_value() && *g1_count >= 1U);
    if (g1_count)
      layer0_extents.assign(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(*g1_count));
  }

  ~DeferredDrafterFixture() {
    if (runner != nullptr) {
      if (node.InRequest(0)) EXPECT_TRUE(node.EndRequest(0));
      std::array<en::PagedModel*, 1> models = {runner.get()};
      const auto closed = node.TearDown(models);
      EXPECT_TRUE(closed) << ts::Failed(closed).value_or("");
    }
    if (!scratch_dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(scratch_dir, ec);
    }
  }

  std::filesystem::path scratch_dir;
  en::PagedNode node;
  std::uint64_t fixed = 0;
  std::unique_ptr<en::ModelRunner> runner;
  std::vector<llmp::catalog::ExtentId> target_extents;
  std::vector<llmp::catalog::ExtentId> fc_extents;
  std::vector<llmp::catalog::ExtentId> layer0_extents;
};

}  // namespace

TEST(DeferredDrafterTest, DefaultTargetReadDrafterExtentsFailsSafeAndDisablesDeferral) {
  DeferredDrafterFixture f("deferred-drafter-nullopt", std::nullopt, /*use_default_source=*/true);
  ASSERT_NE(f.runner, nullptr);
  ASSERT_FALSE(f.fc_extents.empty());
  ASSERT_FALSE(f.layer0_extents.empty());

  // Default StepSource::TargetReadDrafterExtents returns nullopt, so deferral
  // treats every drafter extent as target-read and leaves drafter_weight_extents empty.
  EXPECT_TRUE(f.runner->slots().drafter_weight_extents().empty());
  ASSERT_TRUE(f.runner->slots().SetDrafterDeferred(true));
  for (const auto ext : f.fc_extents) {
    EXPECT_TRUE(ClosureContains(f.runner->slots().activation_everything(), ext));
    EXPECT_TRUE(ClosureContains(f.runner->slots().execution(), ext));
  }
  for (const auto ext : f.layer0_extents) {
    EXPECT_TRUE(ClosureContains(f.runner->slots().activation_everything(), ext));
    EXPECT_TRUE(ClosureContains(f.runner->slots().execution(), ext));
  }
}

TEST(DeferredDrafterTest, SetDrafterDeferredSeparatesDrafterOnlyAndRefusesDraftAdmission) {
  DeferredDrafterFixture f("deferred-drafter-separate", /*target_read_group=*/0,
                           /*use_default_source=*/false);
  ASSERT_NE(f.runner, nullptr);
  ASSERT_FALSE(f.fc_extents.empty());
  ASSERT_FALSE(f.layer0_extents.empty());
  // Ensure the two groups occupy distinct extents so separation is observable.
  ASSERT_FALSE(std::ranges::any_of(f.layer0_extents, [&](auto ext) {
    return std::ranges::find(f.fc_extents, ext) != f.fc_extents.end();
  }));

  const auto deferred_ids = f.runner->slots().drafter_weight_extents();
  for (const auto ext : f.fc_extents) {
    EXPECT_EQ(std::ranges::find(deferred_ids, ext), deferred_ids.end());
  }
  for (const auto ext : f.layer0_extents) {
    EXPECT_NE(std::ranges::find(deferred_ids, ext), deferred_ids.end());
  }

  ASSERT_TRUE(f.runner->slots().SetDrafterDeferred(true));
  EXPECT_TRUE(f.runner->slots().drafter_deferred());
  for (const auto ext : f.target_extents) {
    EXPECT_TRUE(ClosureContains(f.runner->slots().activation_everything(), ext));
    EXPECT_TRUE(ClosureContains(f.runner->slots().execution(), ext));
  }
  for (const auto ext : f.fc_extents) {
    EXPECT_TRUE(ClosureContains(f.runner->slots().activation_everything(), ext));
    EXPECT_TRUE(ClosureContains(f.runner->slots().execution(), ext));
  }
  for (const auto ext : f.layer0_extents) {
    EXPECT_FALSE(ClosureContains(f.runner->slots().activation_everything(), ext));
    EXPECT_FALSE(ClosureContains(f.runner->slots().execution(), ext));
    EXPECT_TRUE(ClosureContains(f.runner->slots().everything(), ext));
  }

  // Admit refuses stage >= 1 while drafter_deferred() is true.
  ASSERT_TRUE(f.runner->slots().SelectSlots(std::vector<std::uint32_t>{0}));
  ASSERT_TRUE(f.node.BeginRequest(0, f.runner->slots().execution(), "deferred-drafter-test"));
  const std::array<std::int32_t, 2> tokens{1, 2};
  const std::array<en::SegmentWork, 1> prefill_work{{{.tokens = tokens, .history = tokens}}};
  auto pre = f.runner->RunStep({.shape = Shape(pl::Phase::kPrefill, {Seg(0, 0, 2, 1)}),
                                .work = prefill_work,
                                .step_bytes = {},
                                .advance = true,
                                .ahead = {}});
  ASSERT_TRUE(pre.has_value()) << pre.error().what;

  const std::array<std::int32_t, 1> draft_tok{3};
  const std::array<en::SegmentWork, 1> draft_work{{{.tokens = draft_tok, .history = tokens}}};
  const pl::StepShape draft_shape{
      .stage = 1, .phase = pl::Phase::kDraft, .segments = {Seg(0, 1, 1, 1)}, .read_align = 256};
  auto refused = f.runner->RunStep(
      {.shape = draft_shape, .work = draft_work, .step_bytes = {}, .advance = false, .ahead = {}});
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().what.find("drafter weights are deferred"), std::string::npos)
      << refused.error().what;

  // Clearing deferral restores the full closure and allows stage >= 1 steps.
  ASSERT_TRUE(f.runner->slots().SetDrafterDeferred(false));
  EXPECT_FALSE(f.runner->slots().drafter_deferred());
  for (const auto ext : f.layer0_extents) {
    EXPECT_TRUE(ClosureContains(f.runner->slots().activation_everything(), ext));
    EXPECT_TRUE(ClosureContains(f.runner->slots().execution(), ext));
  }
  auto allowed = f.runner->RunStep(
      {.shape = draft_shape, .work = draft_work, .step_bytes = {}, .advance = false, .ahead = {}});
  ASSERT_TRUE(allowed.has_value()) << allowed.error().what;
}

}  // namespace
