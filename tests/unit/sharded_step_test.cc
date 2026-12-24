// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "support/sharded_step.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstring>

#include "engine/paged_node.h"
#include "engine/step_runs.h"
#include "kernels/common/fake_device_backend.h"
#include "kernels/common/recording_launch.h"
#include "providers/fake/fake_collective.h"
#include "providers/fake/fake_device_execution.h"
namespace llmp {
namespace {
using namespace providers;
using namespace providers::fake;
using Op = ir::Op;
struct Rank {
  std::vector<std::vector<float>> tensors;
  PhaseControl phase;
  std::unique_ptr<kernels::DeviceBackend> backend;
  std::unique_ptr<kernels::ShardedProgram> program;
  kernels::RecordingLaunch launch;
  engine::StepRuns runs{false};
  engine::StepPlanRuns plan;
  engine::GraphStats stats;
  std::array<std::byte, 256> staging{};
  void Local(const ir::Graph& g, std::size_t begin, std::size_t end) {
    for (const auto& n : g.nodes().subspan(begin, end - begin)) {
      if (n.key.op == Op::kInput || n.key.op == Op::kWeight) continue;
      auto& out = tensors.at(n.out[0].v);
      const auto& a = tensors.at(n.src[0].v);
      if (n.key.op == Op::kUnary) {
        std::ranges::transform(a, out.begin(), [](float x) { return std::max(0.F, x); });
      } else if (n.key.op == Op::kArgmax) {
        auto width = g.tensor(n.src[0]).ne(0);
        for (std::size_t i = 0; i < out.size(); ++i) {
          const auto* row = a.data() + i * width;
          out[i] = std::bit_cast<float>(
              static_cast<std::int32_t>(std::max_element(row, row + width) - row));
        }
      } else {
        const auto& b = tensors.at(n.src[1].v);
        if (n.key.op == Op::kMul) {
          for (std::size_t i = 0; i < out.size(); ++i) out[i] = a[i] * b[i];
        } else {
          ASSERT_EQ(n.key.op, Op::kMatMul);
          auto k = g.tensor(n.src[0]).ne(0), m = g.tensor(n.src[0]).ne(1);
          for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = 0;
            for (std::size_t j = 0; j < k; ++j) out[i] += a[i % m * k + j] * b[i / m * k + j];
          }
        }
      }
    }
  }
};
void Execute(unsigned rows, bool fault, bool pipeline = false) {
  auto data = test_support::ShardCase::Make(rows, 123, pipeline);
  ASSERT_TRUE(data) << data.error();
  ASSERT_EQ(data->parts.devices.size(), 2U);
  ASSERT_TRUE(kernels::RegisterKernelSet(kernels::FakeKernelSet()));
  FakeDeviceExecution exec;
  CollectiveLimits limits{.max_chunk_bytes = 16};
  FakeFabric fabric(limits);
  engine::PagedNode node(
      {.compute_streams = 1, .slots = 1, .inline_lanes = true, .slot_bytes = engine::kPagedExtent});
  ASSERT_TRUE(node.Open());
  auto provider = std::make_shared<FakeCollectiveProvider>(fabric, 0);
  auto& a = *provider;
  FakeCollectiveProvider b(fabric, 1);
  auto pool = node.CommunicationPool(provider, limits);
  ASSERT_TRUE(pool) << pool.error();
  auto occupancy = node.catalog().OccupancyOf(node.domain());
  EXPECT_GE(
      occupancy.by_class[static_cast<std::size_t>(catalog::MemoryClass::kCommunication)].value(),
      4U);
  ASSERT_TRUE(node.Start(occupancy.Total()));
  node.Run();
  std::vector<catalog::ExtentId> extents;
  EXPECT_FALSE(node.Pinned(engine::kPagedExtent, 0, extents));
  ASSERT_EQ(node.CommunicationPool(provider, limits)->host, pool->host);
  std::uint32_t word = 0;

  ASSERT_TRUE(b.Register(
      {reinterpret_cast<std::byte*>(&word), reinterpret_cast<std::uint64_t>(&word), sizeof(word)}));
  auto left = a.Offer(1), right = b.Offer(1);
  ASSERT_TRUE(left && right && a.Connect(*right) && b.Connect(*left));
  if (fault) fabric.Inject({FaultKind::kFailRail, 1, pipeline ? rows * 4 + 1 : 1});
  Rank ranks[2];
  PhaseControl control{.seq_base = MakeSeqBase(1, 0), .phase_id = 7};
  for (unsigned i = 0; i < 2; ++i) {
    auto& rank = ranks[i];
    auto& device = data->parts.devices[i];
    auto& g = device.graph;
    rank.tensors.resize(g.tensor_count());
    for (std::uint32_t t = 0; t < g.tensor_count(); ++t)
      rank.tensors[t].resize(ir::Elements(g.tensor({t}).shape()));
    for (auto& leaf : device.leaves) rank.tensors[leaf.local.v] = data->Leaf(device, leaf);
    auto stream = *exec.CreateStream();
    auto native = *exec.Submission(stream);
    rank.backend = std::move(*kernels::CreateDeviceBackend(0, exec, stream));
    std::vector<kernels::TensorUse> uses;
    for (auto& tensor : rank.tensors)
      uses.push_back({.address = reinterpret_cast<std::uint64_t>(tensor.data()),
                      .bytes = tensor.size() * sizeof(float)});
    auto program = rank.backend->LowerShard(
        g, data->parts.groups,
        {.provider = i ? b : a,
         .limits = limits,
         .main = native,
         .phase = reinterpret_cast<std::uint64_t>(&rank.phase),
         .address =
             [&rank](ir::TensorId id) {
               return reinterpret_cast<std::uint64_t>(rank.tensors.at(id.v).data());
             },
         .local =
             [&rank, &g](NativeStream s, std::size_t start, std::size_t end) {
               return FakeDeviceExecution::Launch(
                          s, [&rank, &g, start, end] { rank.Local(g, start, end); })
                   .has_value();
             },
         .tensors = std::move(uses)});
    ASSERT_TRUE(program) << program.error();
    rank.program = std::move(*program);
    // Four floats per chunk. PP sends sixteen activations per row and
    // returns eight logits and one I32 choice in separate transfers.
    ASSERT_EQ(rank.program->wire_ops(), pipeline ? rows * 6 + (rows + 3) / 4 : rows * 2);
    ASSERT_FALSE(rank.program->Run(rank.launch, {}));
    rank.runs.SetLaunch(&rank.launch);
    rank.runs.SetStaging(rank.staging.data(), rank.staging.size());
    auto copies = rank.runs.Stage(
        rank.program->inputs(),
        [&](std::size_t, std::span<std::byte> out) -> engine::Status {
          std::memcpy(out.data(), &control, sizeof(control));
          return {};
        },
        0);
    ASSERT_TRUE(copies);
    auto queued =
        rank.runs.Queue(rank.plan, *copies, {}, *rank.program, {}, false, rank.stats, native);
    ASSERT_TRUE(queued.result) << queued.result.error().detail;
  }
  EXPECT_EQ(ranks[0].program->digest(), ranks[1].program->digest());
  exec.Drain();
  for (auto& rank : ranks) {
    EXPECT_EQ(rank.phase.phase_id, 7U);
    EXPECT_EQ(rank.program->collective()->Health().error,
              fault ? CollectiveError::kLinkDown : CollectiveError::kNone);
  }
  if (!fault) {
    const auto& outputs = data->parts.outputs;
    ASSERT_EQ(outputs.size(), 2U);
    if (pipeline) {
      EXPECT_EQ(outputs[0].device, 0U);
      EXPECT_EQ(outputs[1].device, 0U);
    }
    EXPECT_EQ(ranks[outputs[0].device].tensors.at(outputs[0].local.v), data->logits);
    auto& ids = ranks[outputs[1].device].tensors.at(outputs[1].local.v);
    for (unsigned i = 0; i < rows; ++i)
      EXPECT_EQ(std::bit_cast<std::int32_t>(ids[i]), data->tokens[i]);
  }

  EXPECT_TRUE(
      node.Call([&]() { return node.catalog().CheckInvariants(); }, "communication invariants"));
  EXPECT_TRUE(node.TearDown({}));
  EXPECT_FALSE(a.Health().connected);
  b.Disconnect();
}
TEST(ShardedStep, PoolRegistrationFailureRollsBackAndReconnectReusesAllocation) {
  CollectiveLimits limits{};
  FakeFabric fabric(limits);
  std::uint32_t word = 0;
  auto provider = std::make_shared<FakeCollectiveProvider>(fabric, 0);
  ASSERT_TRUE(provider->Register(
      {reinterpret_cast<std::byte*>(&word), reinterpret_cast<std::uint64_t>(&word), sizeof(word)}));
  ASSERT_TRUE(provider->Offer(1));
  engine::PagedNode node(
      {.compute_streams = 1, .slots = 1, .inline_lanes = true, .slot_bytes = engine::kPagedExtent});
  ASSERT_TRUE(node.Open());
  const auto before = node.catalog().OccupancyOf(node.domain()).Total();
  EXPECT_FALSE(node.CommunicationPool(provider, limits));
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total(), before);
  ASSERT_TRUE(node.catalog().CheckInvariants());
  provider->Disconnect();
  auto pool = node.CommunicationPool(provider, limits);
  ASSERT_TRUE(pool) << pool.error();
  ASSERT_TRUE(provider->Offer(2));
  provider->Disconnect();
  auto again = node.CommunicationPool(provider, limits);
  ASSERT_TRUE(again) << again.error();
  EXPECT_EQ(pool->host, again->host);
  EXPECT_TRUE(provider->Offer(3));
  EXPECT_TRUE(node.TearDown({}));
}
TEST(ShardedStep, LocalFailureAfterReductionAbortsBothRanks) {
  CollectiveLimits limits{};
  FakeFabric fabric(limits);
  FakeDeviceExecution execution;
  std::uint32_t status[2]{};
  FakeCollectiveProvider a(fabric, 0), b(fabric, 1);
  PhaseControl phase{.seq_base = MakeSeqBase(1, 0)};
  ir::Builder builder;
  auto input = builder.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({2})));
  auto reduced = builder.AllReduce(input, {});
  builder.Output(builder.Unary(reduced, ir::UnaryFn::kRelu));
  auto graph = std::move(builder).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  auto native = *execution.Submission(*execution.CreateStream());
  std::array<float, 4> buffers{};
  const auto base = reinterpret_cast<std::uint64_t>(buffers.data());
  kernels::ShardBinding binding{
      .provider = a,
      .limits = limits,
      .main = native,
      .phase = reinterpret_cast<std::uint64_t>(&phase),
      .address = [&](ir::TensorId id) { return id == input ? base : base + 2 * sizeof(float); },
      .local = [](NativeStream, std::size_t start, std::size_t) { return start == 0; }};
  std::array<planner::CollectiveGroup, 1> groups{{{.devices = {0, 1}}}};
  EXPECT_FALSE(kernels::ShardedProgram::Lower(*graph, groups, binding));
  binding.tensors = {{base, sizeof(buffers) - 1}};
  EXPECT_FALSE(kernels::ShardedProgram::Lower(*graph, groups, binding));
  binding.tensors = {{base, sizeof(buffers)}};
  groups.front().devices = {1, 0};
  EXPECT_FALSE(kernels::ShardedProgram::Lower(*graph, groups, binding));
  groups.front().devices = {0, 1};
  auto program = kernels::ShardedProgram::Lower(*graph, groups, binding);
  ASSERT_TRUE(program) << program.error();
  kernels::RecordingLaunch launch;
  auto rejected = (*program)->Run(launch, native);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().error, kernels::StepError::kRejected);
  ASSERT_TRUE(a.Register(
      {reinterpret_cast<std::byte*>(&status[0]), reinterpret_cast<std::uint64_t>(&status[0]), 4}));
  ASSERT_TRUE(b.Register(
      {reinterpret_cast<std::byte*>(&status[1]), reinterpret_cast<std::uint64_t>(&status[1]), 4}));
  auto left = a.Offer(1), right = b.Offer(1);
  ASSERT_TRUE(left && right && a.Connect(*right) && b.Connect(*left));
  EXPECT_FALSE((*program)->Run(launch, native));
  EXPECT_EQ(a.Health().error, CollectiveError::kLocalAbort);
  EXPECT_EQ(b.Health().error, CollectiveError::kPeerAbort);
  execution.Drain();
}
TEST(ShardedStep, GatherRowsThenTransfer) {
  CollectiveLimits limits{.max_chunk_bytes = 8};
  FakeFabric fabric(limits);
  FakeDeviceExecution execution;
  std::uint32_t status[2]{};
  FakeCollectiveProvider a(fabric, 0), b(fabric, 1);
  ASSERT_TRUE(a.Register(
      {reinterpret_cast<std::byte*>(&status[0]), reinterpret_cast<std::uint64_t>(&status[0]), 4}));
  ASSERT_TRUE(b.Register(
      {reinterpret_cast<std::byte*>(&status[1]), reinterpret_cast<std::uint64_t>(&status[1]), 4}));
  auto left = a.Offer(3), right = b.Offer(3);
  ASSERT_TRUE(left && right && a.Connect(*right) && b.Connect(*left));
  PhaseControl phase{.seq_base = MakeSeqBase(3, 10)};
  // The sender may read from immutable storage. A root write-back would fault.
  static constexpr std::array<std::array<float, 4>, 2> in{{{1, 2, 3, 4}, {5, 6, 7, 8}}};
  std::array<std::array<float, 8>, 2> gathered{};
  std::array<float, 4> received{};
  kernels::RecordingLaunch launch;
  std::unique_ptr<kernels::ShardedProgram> programs[2];
  for (unsigned rank = 0; rank < 2; ++rank) {
    ir::Builder builder;
    auto type = ir::Dense(format::Encoding::kF32, ir::ShapeOf({2, 2}));
    auto input = builder.Input(type);
    auto output = builder.AllGather(input, ir::ShapeOf({4, 2}), {.dim = 0});
    builder.Output(output);
    if (rank == 0)
      builder.Send(input, {.peer = 1});
    else
      builder.Output(builder.Recv(type, {.peer = 0}));
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto native = *execution.Submission(*execution.CreateStream());
    const std::array<planner::CollectiveGroup, 1> groups{{{.devices = {0, 1}}}};
    auto program = kernels::ShardedProgram::Lower(
        *graph, groups,
        {.provider = rank ? b : a,
         .limits = limits,
         .main = native,
         .phase = reinterpret_cast<std::uint64_t>(&phase),
         .address =
             [&](ir::TensorId id) {
               return reinterpret_cast<std::uint64_t>(id == input    ? in[rank].data()
                                                      : id == output ? gathered[rank].data()
                                                                     : received.data());
             },
         .local = [](NativeStream, std::size_t, std::size_t) { return true; },
         .tensors = {{reinterpret_cast<std::uint64_t>(in[rank].data()), sizeof(in[rank])},
                     {reinterpret_cast<std::uint64_t>(gathered[rank].data()),
                      sizeof(gathered[rank])},
                     {reinterpret_cast<std::uint64_t>(received.data()), sizeof(received)}}});
    ASSERT_TRUE(program) << program.error();
    programs[rank] = std::move(*program);
    ASSERT_EQ(programs[rank]->calls().size(), 3U);
    EXPECT_EQ(programs[rank]->wire_ops(), 4U);
    for (unsigned i = 0; i < 3; ++i) EXPECT_EQ(programs[rank]->calls()[i].ordinal, i);
    ASSERT_TRUE(programs[rank]->Run(launch, native));
  }
  EXPECT_EQ(programs[0]->digest(), programs[1]->digest());
  execution.Drain();
  EXPECT_EQ(a.Health().error, CollectiveError::kNone);
  EXPECT_EQ(b.Health().error, CollectiveError::kNone);
  EXPECT_EQ(received, in[0]);
  for (const auto& result : gathered)
    EXPECT_EQ(result, (std::array<float, 8>{1, 2, 5, 6, 3, 4, 7, 8}));
}
TEST(ShardedStep, PrefillAndDecode) {
  Execute(5, false);
  Execute(1, false);
}
TEST(ShardedStep, PipelineReturnsLogitsAndGreedyOnFakeFabric) {
  for (unsigned rows : {1U, 2U, 4U}) Execute(rows, false, true);
}
TEST(ShardedStep, PipelineReturnFailure) { Execute(4, true, true); }
TEST(ShardedStep, StickyFailure) { Execute(5, true); }
}  // namespace
}  // namespace llmp
