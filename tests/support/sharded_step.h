// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_TESTS_SUPPORT_SHARDED_STEP_H_
#define LLMP_TESTS_SUPPORT_SHARDED_STEP_H_
#include "components/defs.h"
#include "ir/builder.h"
#include "kernels/reference/exec.h"
#include "planner/partition.h"

namespace llmp::test_support {
// Two projections of an ungated transformer FFN. Small integers make every
// product and both reduction orders exactly representable in F32.
struct ShardCase {
  planner::Partitioned parts;
  std::vector<std::vector<float>> leaves;
  std::vector<float> logits;
  std::vector<std::int64_t> tokens;
  static std::expected<ShardCase, std::string> Make(unsigned rows, unsigned seed,
                                                    bool pipeline = false) {
    ir::Builder b;
    b.SetComponent(1);
    auto matrix = [](unsigned k, unsigned n) {
      return ir::Dense(format::Encoding::kF32, ir::ShapeOf({k, n}));
    };
    auto x = b.Input(matrix(8, rows));
    auto up = b.Weight(matrix(8, 16), {.component = 1, .role = 2});
    auto h = b.Unary(b.MatMul(up, x), ir::UnaryFn::kRelu);
    const auto second = static_cast<std::uint16_t>(pipeline ? 2 : 1);
    b.SetComponent(second);
    auto down = b.Weight(matrix(16, 8), {.component = second, .role = 3});
    auto y = b.MatMul(down, b.Mul(h, h));
    auto ids = b.Argmax(y);
    b.Output(y);
    b.Output(ids);
    auto graph = std::move(b).Finish();
    if (!graph) return std::unexpected(graph.error().detail);
    planner::Assignment assignment{
        .topology = {.devices = {{0, 1 << 20}, {1, 1 << 20}}, .links = {{0, 1, 1e9, 1e-6}}},
        .stages = {{0, 1}},
        .stage_of_layer = {0}};
    assignment.per_layer.push_back(
        {planner::ComponentPlacement{.component = 1,
                                     .def = &components::defs::FfnGlu(),
                                     .split = components::SplitKind::kColumns,
                                     .option = 0,
                                     .devices = {0, 1}}});
    if (pipeline) {
      assignment.stages = {{0}, {1}};
      assignment.stage_of_layer = {0, 1};
      assignment.per_layer = {
          {{.component = 1, .def = &components::defs::FfnGlu(), .devices = {0}}},
          {{.component = 2, .def = &components::defs::FfnGlu(), .devices = {1}}}};
    }
    auto partition =
        planner::Partition(*graph, assignment, {}, pipeline ? std::optional{0U} : std::nullopt);
    if (!partition) return std::unexpected(partition.error());
    ShardCase result{std::move(*partition), {}, {}, {}};
    auto whole = kernels::reference::Executor::Create(*graph);
    if (!whole) return std::unexpected(whole.error().detail);
    result.leaves.resize(graph->tensor_count());
    for (auto id : {x, up, down}) {
      auto& values = result.leaves[id.v];
      values.resize(ir::Elements(graph->tensor(id).shape()));
      for (auto& v : values) {
        seed = seed * 1664525U + 1013904223U;
        v = static_cast<float>(seed >> 30) - 1;
      }
      if (!whole->BindValues(id, values)) return std::unexpected("binding reference");
    }
    if (auto run = whole->Run(); !run) return std::unexpected(run.error().detail);
    result.logits = *whole->Values(y);
    result.tokens = *whole->Ints(ids);
    return result;
  }
  std::vector<float> Leaf(const planner::DeviceGraph& device,
                          const planner::LeafBinding& leaf) const {
    const auto& src = leaves.at(leaf.source.v);
    const auto& t = device.graph.tensor(leaf.local);
    const auto stride = leaf.slice.dim == 0 ? t.ne(0) : t.ne(0) * t.ne(1);
    std::vector<float> out(ir::Elements(t.shape()));
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = src.at((i / stride * leaf.slice.parts + leaf.slice.part) * stride + i % stride);
    return out;
  }
};
}  // namespace llmp::test_support
#endif
