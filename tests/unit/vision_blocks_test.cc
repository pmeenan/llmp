// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The vision towers' blocks (slice P3a; components/vision_blocks.cc) and the
// shared blocks' additions they use (norm.rms's bias, projection.spatial's
// transposed weight): each one alone as a spatial graph on the reference
// executor, against its own FP64 reference (RunSpatialReference), over two
// owners of different geometry. Internal consistency only: the tower's
// numbers are checked against llama.cpp mtmd in vision_encoder_gpu_test.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "components/component.h"
#include "components/spatial.h"
#include "expected_error.h"
#include "ir/builder.h"
#include "kernels/reference/exec.h"
#include "spec/spec.h"

namespace llmp::components {
namespace {
namespace ref = kernels::reference;
using test_support::Failed;

struct Budget {
  std::uint64_t used = 0;
  SpatialPayment Payment() {
    return {[this](std::uint64_t n) {
              used += n;
              return true;
            },
            [this](std::uint64_t n) { used -= n; }};
  }
};

struct Case {
  std::string name;
  spec::ComponentRef component;
  std::vector<BoundTensor> tensors;
  std::vector<std::vector<float>> values;  // by tensor
  std::vector<SpatialShape> owners;
};

float Value(std::size_t i, std::size_t salt) {
  return static_cast<float>(static_cast<int>((i * 7 + salt * 13) % 23) - 11) / 8.0F;
}

void RunCase(const Case& c) {
  SCOPED_TRACE(c.name);
  spec::Stage stage{.name = "vision", .role = spec::StageRole::kEncoder, .artifact = 0};
  stage.stream.width = 3;
  stage.layers.push_back({.components = {c.component}});
  spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
  spec::Canonicalize(model);
  const std::array<std::span<const BoundTensor>, 1> tables{c.tensors};
  std::vector<SpatialOwner> owners;
  for (std::size_t o = 0; o < c.owners.size(); ++o)
    owners.push_back({static_cast<std::uint8_t>(o), c.owners[o]});
  Budget budget;
  auto graph = BuildSpatialStep(model, tables, owners, budget.Payment());
  ASSERT_TRUE(graph) << Failed(graph).value_or("");
  auto executor = ref::Executor::Create(graph->graph());
  ASSERT_TRUE(executor) << Failed(executor, &ref::ExecFailure::detail).value_or("");
  for (const auto& weight : graph->weights())
    for (std::size_t t = 0; t < c.tensors.size(); ++t)
      if (weight.parts[0].first == c.tensors[t].name)
        ASSERT_TRUE(executor->BindValues(weight.tensor, c.values[t]));
  std::vector<std::vector<float>> inputs(owners.size());
  for (std::size_t o = 0; o < owners.size(); ++o) {
    inputs[o].resize(static_cast<std::size_t>(*SpatialElements(owners[o].shape)));
    for (std::size_t j = 0; j < inputs[o].size(); ++j) inputs[o][j] = Value(j, o + 1);
    ASSERT_TRUE(executor->BindValues(graph->graph().inputs()[o], inputs[o]));
  }
  ASSERT_TRUE(executor->Run());
  auto instances = InstancesOf(model, 0);
  ASSERT_TRUE(instances);
  std::vector<std::span<const float>> weights;
  for (const auto& v : c.values) weights.emplace_back(v);
  for (std::size_t o = 0; o < owners.size(); ++o) {
    const std::vector<double> original(inputs[o].begin(), inputs[o].end());
    SpatialRefIO oracle{instances->layers[0][0], owners[o].shape, original, {}, {}, {}};
    oracle.weights = weights;
    ASSERT_TRUE(RunSpatialReference(oracle)) << RunSpatialReference(oracle).error();
    auto actual = executor->Values(graph->graph().outputs()[o]);
    ASSERT_TRUE(actual);
    ASSERT_EQ(actual->size(), oracle.output.size());
    for (std::size_t j = 0; j < actual->size(); ++j)
      EXPECT_NEAR((*actual)[j], oracle.output[j], 1e-5 * (1 + std::abs(oracle.output[j])))
          << "owner " << o << " value " << j;
  }
}

std::vector<float> Values(std::size_t n, std::size_t salt) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = Value(i, salt);
  return v;
}

TEST(VisionBlocks, ImageInputNormalizesEachChannelOfItsRows) {
  RunCase({.name = "image.input",
           .component = {.kind = "image.input",
                         .params = {{"filter", std::string("bilinear")},
                                    {"height", std::int64_t{3}},
                                    {"mean_b", 0.25},
                                    {"mean_g", -0.5},
                                    {"mean_r", 0.5},
                                    {"pad", std::string("ceil")},
                                    {"std_b", 2.0},
                                    {"std_g", 0.25},
                                    {"std_r", 0.5},
                                    {"width", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{1, 12, 3, 1}, {1, 12, 3, 1}}});
}

TEST(VisionBlocks, AveragePoolTilesItsKernel) {
  RunCase({.name = "pool.average",
           .component = {.kind = "pool.average", .params = {{"kernel", std::int64_t{2}}}},
           .tensors = {},
           .values = {},
           .owners = {{4, 6, 3, 1}, {2, 2, 5, 1}}});
}

TEST(VisionBlocks, PositionTableAddsRowByRow) {
  RunCase({.name = "embedding.position",
           .component = {.kind = "embedding.position",
                         .params = {{"channels", std::int64_t{3}}, {"positions", std::int64_t{6}}},
                         .weights = {{.role = "table", .tensor = "table"}}},
           .tensors = {{"table", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 6}))}},
           .values = {Values(18, 5)},
           .owners = {{3, 2, 3, 1}, {2, 3, 3, 1}}});
}

TEST(VisionBlocks, LayerNormWithBias) {
  RunCase({.name = "norm.layer planes",
           .component = {.kind = "norm.layer",
                         .params = {{"eps", 1e-6}, {"planes", true}, {"width", std::int64_t{4}}},
                         .weights = {{.role = "bias", .tensor = "b"},
                                     {.role = "weight", .tensor = "w"}}},
           .tensors = {{"b", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                       {"w", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))}},
           .values = {Values(4, 2), Values(4, 3)},
           .owners = {{3, 2, 4, 1}, {1, 5, 4, 1}}});
}

TEST(VisionBlocks, TransposedProjectionReadsOutInnermost) {
  RunCase({.name = "projection.spatial transposed",
           .component = {.kind = "projection.spatial",
                         .params = {{"in_channels", std::int64_t{3}},
                                    {"out_channels", std::int64_t{5}},
                                    {"transposed", true}},
                         .weights = {{.role = "weight", .tensor = "w"}}},
           .tensors = {{"w", ir::Dense(format::Encoding::kF32, ir::ShapeOf({5, 3}))}},
           .values = {Values(15, 4)},
           .owners = {{2, 2, 3, 1}, {3, 1, 3, 1}}});
}

}  // namespace
}  // namespace llmp::components
