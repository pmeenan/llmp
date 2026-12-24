// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstring>

#include "ggml.h"
#include "ir/builder.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/collective.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/reference/exec.h"
#include "planner/local_step.h"
#include "providers/collective_schedule.h"
#include "providers/fake/fake_collective.h"
#include "providers/fake/fake_device_execution.h"
#include "support/ggml_sharded.h"

namespace llmp {
namespace {
TEST(GgmlShardedStep, FakeExchange) {
  namespace kg = kernels::ggml;
  using namespace providers;
  using namespace providers::fake;
  auto registry = execution::Registry::Create(kg::PlanningImplementations());
  ASSERT_TRUE(registry);
  FakeDeviceExecution exec;
  FakeFabric fabric({.max_chunk_bytes = 64});
  FakeCollectiveProvider a(fabric, 0), b(fabric, 1);
  std::uint32_t words[2]{};
  std::array<CollectiveProvider*, 2> providers{&a, &b};
  for (unsigned i = 0; i < 2; ++i)
    ASSERT_TRUE(providers[i]->Register(
        {reinterpret_cast<std::byte*>(&words[i]), reinterpret_cast<std::uint64_t>(&words[i]), 4}));
  auto left = a.Offer(1), right = b.Offer(1);
  ASSERT_TRUE(left && right && a.Connect(*right) && b.Connect(*left));
  alignas(256) std::byte workspace[2][16384]{};
  std::vector<kg::LoweredStep> lowered;
  std::array groups{planner::CollectiveGroup{1, {0, 1}}};
  for (unsigned rank = 0; rank < 2; ++rank) {
    ir::Builder builder;
    builder.SetOwner(0);
    auto matrix = ir::Dense(format::Encoding::kF32, ir::ShapeOf({16, 3}));
    auto x = builder.Input(matrix);
    auto sum = builder.AllReduce(x, {.group = 1});
    auto gathered = builder.AllGather(x, ir::ShapeOf({32, 3}), {.group = 1, .dim = 0});
    builder.Output(sum);
    builder.Output(gathered);
    if (rank)
      builder.Output(builder.Recv(matrix, {.group = 1, .peer = 0}));
    else {
      builder.SetJoined();
      builder.Send(x, {.group = 1, .peer = 1});
    }
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto plan =
        planner::Plan(graph->Clone(), *registry, {.device_class = "sm_121", .arch = 121}, {});
    ASSERT_TRUE(plan) << plan.error().detail;
    kernels::Addresses addresses{};
    addresses.activations = reinterpret_cast<std::uint64_t>(workspace[rank]);
    addresses.activation_bytes = sizeof(workspace[rank]);
    kernels::LowerInput input(*plan, {*graph, graph->inputs(), graph->outputs(), {}}, addresses);
    input.collective = providers[rank];
    input.groups = groups;
    auto step = kg::LowerStep(input, *registry, {});
    ASSERT_TRUE(step) << step.error().detail;
    lowered.push_back(std::move(*step));
    auto& program = lowered.back();
    auto stream = *exec.Submission(*exec.CreateStream());
    auto* data = reinterpret_cast<float*>(program.inputs.front().device_address);
    for (unsigned i = 0; i < 48; ++i) data[i] = static_cast<float>(rank * 100 + i);
    auto* phase = reinterpret_cast<PhaseControl*>(program.inputs.back().device_address);
    std::construct_at(phase, PhaseControl{.seq_base = MakeSeqBase(1, 0)});
    bool queued_any = false;
    auto refused =
        kg::QueueCollective(stream, program.plan.steps.at(1).nodes.front(), nullptr, &queued_any);
    ASSERT_FALSE(refused);
    EXPECT_FALSE(queued_any);
    for (const auto& call : program.plan.steps) {
      auto queued = kg::QueueCollective(
          stream, call.nodes.front(),
          [](NativeStream s, std::uint64_t dst, std::uint64_t pitch, std::uint64_t src,
             std::uint64_t width, std::uint64_t rows) {
            return FakeDeviceExecution::Launch(
                       s,
                       [=] {
                         for (std::uint64_t i = 0; i < rows; ++i)
                           std::memcpy(reinterpret_cast<void*>(dst + i * pitch),
                                       reinterpret_cast<const void*>(src + i * width), width);
                       })
                .has_value();
          },
          &queued_any);
      EXPECT_TRUE(queued_any);
      ASSERT_TRUE(queued) << queued.error().detail;
    }
  }
  exec.Drain();
  for (unsigned rank = 0; rank < 2; ++rank) {
    ASSERT_EQ(providers[rank]->Health().error, CollectiveError::kNone);
    const auto output = [&](unsigned n) {
      return reinterpret_cast<float*>(lowered[rank].outputs.at(n).device_address);
    };
    for (unsigned i = 0; i < 48; ++i) {
      EXPECT_EQ(output(0)[i], 100 + 2 * i);
      const auto j = i / 16 * 32 + i % 16;
      EXPECT_EQ(output(1)[j], i);
      EXPECT_EQ(output(1)[j + 16], 100 + i);
      if (rank) EXPECT_EQ(output(2)[i], i);
    }
  }
  a.Disconnect();
  b.Disconnect();
}

TEST(GgmlShardedStep, Schedule) {
  namespace kg = kernels::ggml;
  auto registry = execution::Registry::Create(kg::PlanningImplementations());
  ASSERT_TRUE(registry);
  providers::fake::FakeFabric fabric({.max_chunk_bytes = 64});
  base::Sha256Digest digest{};
  for (unsigned rank = 0; rank < 2; ++rank) {
    providers::fake::FakeCollectiveProvider provider(fabric, rank);
    ir::Builder b;
    b.SetComponent(1);
    b.SetOwner(0);
    const auto matrix = ir::Dense(format::Encoding::kF32, ir::ShapeOf({16, 3}));
    const auto x = b.Input(matrix);
    const auto sum = b.AllReduce(b.Add(x, x), {.group = 1});
    const auto gathered = b.AllGather(sum, ir::ShapeOf({32, 3}), {.group = 1, .dim = 0});
    b.Output(b.Add(gathered, gathered));
    if (!rank) {
      b.SetJoined();
      b.Send(sum, {.group = 1, .peer = 1});
    } else
      b.Output(b.Recv(matrix, {.group = 1, .peer = 0}));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    const planner::DeviceFacts facts{.device_class = "sm_121", .arch = 121};
    planner::PlanOptions options;
    options.on_stream = kg::IsCollective;
    for (std::uint32_t i = 0; i < graph->nodes().size(); ++i)
      options.lanes.emplace_back(ir::NodeId{i}, planner::LaneTag{1, 1});
    auto plan = planner::Plan(graph->Clone(), *registry, facts, {}, options);
    ASSERT_TRUE(plan) << plan.error().detail;
    kernels::Addresses addresses{};
    kernels::LowerInput input(*plan, {*graph, graph->inputs(), graph->outputs(), {}}, addresses);
    std::array groups{planner::CollectiveGroup{1, {0, 1}}};
    input.groups = groups;
    input.collective = &provider;
    kg::DeviceChoices choices;
    choices.mul_mat = [](const ggml_tensor*) { return kg::MulMatPath::kCublas; };
    choices.quant = [](const ggml_tensor*) { return kg::QuantMulMatPath::kVector; };
    auto lowered = kg::LowerStep(input, *registry, choices);
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->wires, 9U);
    EXPECT_NE(lowered->schedule_digest, base::Sha256Digest{});
    if (rank == 0)
      digest = lowered->schedule_digest;
    else
      EXPECT_EQ(digest, lowered->schedule_digest);
    ASSERT_FALSE(lowered->plan.regions.empty());
    for (const auto& step : lowered->plan.steps)
      EXPECT_EQ(step.lane, kg::IsCollective(step.implementation) ? 0U : 1U);
    // The fallback lane assignment must also keep every exchange on the main stream.
    kg::LaneTags tags;
    for (const auto& step : lowered->plan.steps)
      tags.emplace_back(
          step.nodes.front(),
          kg::LaneTag{kg::IsCollective(step.implementation) ? std::uint8_t{2} : std::uint8_t{1},
                      1});
    kg::AssignLanes(lowered->plan, tags);
    EXPECT_TRUE(
        std::ranges::any_of(lowered->plan.steps, [](const auto& step) { return step.lane == 1; }));
    ASSERT_TRUE(lowered->inputs.back().phase_control);
    unsigned index = 0;
    for (const auto& step : lowered->plan.steps) {
      if (!step.implementation.starts_with("llmp.all_") && step.implementation != "llmp.send" &&
          step.implementation != "llmp.recv")
        continue;
      EXPECT_EQ(step.lane, 0U);
      const auto* node = step.nodes.front();
      EXPECT_TRUE(kg::CheckCollective(node));
      const auto d = kg::GetCollective(node);
      EXPECT_EQ(d.ordinal, index * 3);
      EXPECT_EQ(d.phase, lowered->inputs.back().device_address);
      EXPECT_EQ(d.scratch != 0, index == 1);
      ++index;
    }
    EXPECT_EQ(index, 3U);
    groups[0].devices = {1, 0};
    EXPECT_FALSE(kg::LowerStep(input, *registry, {}));
    input.collective = nullptr;
    EXPECT_FALSE(kg::LowerStep(input, *registry, {}));
  }
}
}  // namespace
}  // namespace llmp

namespace llmp {
TEST(GgmlShardedStep, MixedOutputsKeepLogits) {
  namespace fixture = test_support::sharded;
  auto model = fixture::Transformer();
  auto layout = components::StageLayout(model.spec, 0, fixture::kContext, fixture::kMaxRows);
  ASSERT_TRUE(layout) << layout.error();
  planner::StepShape shape{
      .segments = {
          {.slot = 0, .rows = 1, .read_cells = fixture::kRead, .outputs = 1, .greedy = true},
          {.slot = 1, .rows = 1, .read_cells = fixture::kRead, .outputs = 1}}};
  auto step = components::BuildStep(
      model.spec, 0, shape, {.tensors = model.tensors, .state = &*layout}, {.greedy_only = true});
  ASSERT_TRUE(step) << step.error();
  EXPECT_TRUE(step->greedy.valid());
  EXPECT_TRUE(step->logits.valid());
}

TEST(GgmlShardedStep, Transformer) {
  namespace kg = kernels::ggml;
  auto registry = execution::Registry::Create(kg::PlanningImplementations());
  ASSERT_TRUE(registry);
  providers::fake::FakeFabric fabric;
  for (bool greedy : {false, true}) {
    auto model = test_support::sharded::Make(greedy);
    ASSERT_TRUE(model) << model.error();
    for (unsigned rank = 0; rank < 2; ++rank) {
      providers::fake::FakeCollectiveProvider provider(fabric, rank);
      auto local =
          planner::LocalStep(model->whole, model->parts.devices.at(rank), model->parts.outputs);
      ASSERT_TRUE(local) << local.error();
      auto& step = *local;
      const planner::DeviceFacts facts{.device_class = "sm_121", .arch = 121};
      auto plan = planner::Plan(step.graph.Clone(), *registry, facts, {},
                                {.capturable = true,
                                 .staged = test_support::sharded::Staged(step),
                                 .written = &kg::WrittenBytes,
                                 .shape = &model->shape});
      ASSERT_TRUE(plan) << plan.error().detail;
      kernels::Addresses addresses{};
      kernels::LowerInput input(*plan, step, model->shape, addresses,
                                test_support::sharded::kContext);
      input.groups = model->parts.groups;
      input.collective = &provider;
      kg::DeviceChoices choices;
      choices.mul_mat = [](const ggml_tensor*) { return kg::MulMatPath::kCublas; };
      choices.quant = [](const ggml_tensor*) { return kg::QuantMulMatPath::kVector; };
      auto lowered = kg::LowerStep(input, *registry, choices);
      ASSERT_TRUE(lowered) << lowered.error().detail;
      EXPECT_EQ(lowered->wires, 5U);
      for (const auto& constant : model->parts.devices[rank].constants) {
        const auto slot =
            std::ranges::find(lowered->inputs, constant.local, &kernels::InputSlot::tensor);
        ASSERT_NE(slot, lowered->inputs.end());
        EXPECT_TRUE(slot->partition_constant);
        EXPECT_EQ(slot->invariant, std::ranges::contains(plan->invariant, constant.local));
      }
      unsigned gathers = 0;
      for (const auto& recipe : lowered->plan.steps) {
        if (recipe.implementation == "ggml.concat")
          EXPECT_TRUE(kg::CheckConcat(recipe.nodes.front()));
        if (recipe.operation.op != ir::Op::kAllGather) continue;
        ++gathers;
        auto* marker = recipe.nodes.front();
        ASSERT_TRUE(kg::CheckCollective(marker));
        EXPECT_EQ(marker->src[0]->ne[0], greedy ? 2 : 24);
        EXPECT_EQ(marker->src[0]->type, greedy ? GGML_TYPE_I32 : GGML_TYPE_F32);
      }
      EXPECT_EQ(gathers, 1U);
    }
  }
}
}  // namespace llmp

namespace llmp {
TEST(GgmlShardedStep, PartitionNumerics) {
  namespace ref = kernels::reference;
  namespace fixture = test_support::sharded;
  for (bool greedy : {false, true}) {
    auto model = fixture::Make(greedy);
    ASSERT_TRUE(model) << model.error();
    auto whole = ref::Executor::Create(model->whole.graph);
    ASSERT_TRUE(whole);
    const std::array<std::int32_t, 2> tokens{3, 9};
    const auto bind = [&](ref::Executor& executor, const components::StepGraph& step,
                          const planner::DeviceGraph* part) {
      for (const auto& w : step.weights) {
        planner::Slice slice;
        if (part) {
          auto leaf = std::ranges::find(part->leaves, w.tensor, &planner::LeafBinding::local);
          ASSERT_NE(leaf, part->leaves.end());
          slice = leaf->slice;
        }
        auto values = fixture::Weights(step.graph.tensor(w.tensor), w.ref, slice);
        auto bound = executor.BindValues(w.tensor, values);
        ASSERT_TRUE(bound) << bound.error().detail;
      }
      for (const auto& st : step.state) {
        std::vector<float> zero(ir::Elements(step.graph.tensor(st.tensor).shape()));
        ASSERT_TRUE(executor.BindValues(st.tensor, zero));
      }
      for (const auto& entry : step.inputs) {
        auto values = components::InputValues(entry, model->shape, tokens);
        ASSERT_TRUE(values) << values.error();
        ASSERT_TRUE(executor.BindInts(entry.tensor, *values));
      }
      if (part)
        for (const auto& c : part->constants) {
          std::vector<std::int64_t> values(c.ints.begin(), c.ints.end());
          ASSERT_TRUE(executor.BindInts(c.local, values));
        }
    };
    bind(*whole, model->whole, nullptr);
    auto run = whole->Run();
    ASSERT_TRUE(run) << run.error().detail;
    auto left = model->Local(0), right = model->Local(1);
    auto a = ref::Executor::Create(left.graph), b = ref::Executor::Create(right.graph);
    ASSERT_TRUE(a && b);
    bind(*a, left, &model->parts.devices[0]);
    bind(*b, right, &model->parts.devices[1]);
    std::array ranks{&*a, &*b};
    std::vector<ref::DeviceGroup> groups;
    for (const auto& group : model->parts.groups) groups.push_back({group.group, group.devices});
    auto joined = ref::RunDevices(ranks, groups);
    ASSERT_TRUE(joined) << joined.error().detail;
    ASSERT_EQ(model->parts.outputs.size(), 1U);
    const auto& output = model->parts.outputs.front();
    auto& result = *ranks.at(output.device);
    if (greedy) {
      auto got = result.Ints(output.local), expected = whole->Ints(output.source);
      ASSERT_TRUE(got && expected);
      EXPECT_EQ(*got, *expected);
    } else {
      auto got = result.Values(output.local), expected = whole->Values(output.source);
      ASSERT_TRUE(got && expected);
      ASSERT_EQ(got->size(), expected->size());
      for (std::size_t i = 0; i < got->size(); ++i) EXPECT_NEAR((*got)[i], (*expected)[i], 0.002F);
    }
  }
}
}  // namespace llmp
