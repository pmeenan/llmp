// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The vision towers' blocks (slice P3a; components/vision_blocks.cc) and the
// shared blocks' additions they use (norm.rms's bias, projection.spatial's
// transposed weight): each one alone as a spatial graph on the reference
// executor, against its own FP64 reference (RunSpatialReference), over two
// owners of different geometry. Internal consistency only: the towers'
// numbers are checked against llama.cpp mtmd (and Gemma 4's against HF
// transformers too) in vision_encoder_gpu_test.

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

// Slice P3a-3 (Gemma 4's gemma4v towers).

TEST(VisionBlocks, DynamicImageInputTakesItsOwnPlanes) {
  // Each image its own planes [w, h, 3], sides multiples of the alignment.
  RunCase({.name = "image.input dynamic",
           .component = {.kind = "image.input",
                         .params = {{"align", std::int64_t{2}},
                                    {"filter", std::string("bicubic")},
                                    {"height", std::int64_t{2}},
                                    {"max_pixels", std::int64_t{24}},
                                    {"mean_b", 0.0},
                                    {"mean_g", 0.0},
                                    {"mean_r", 0.0},
                                    {"pad", std::string("ceil")},
                                    {"std_b", 1.0},
                                    {"std_g", 1.0},
                                    {"std_r", 1.0},
                                    {"width", std::int64_t{2}}}},
           .tensors = {},
           .values = {},
           .owners = {{4, 2, 3, 1}, {2, 6, 3, 1}}});
}

TEST(VisionBlocks, DynamicImageInputRefusesAnUnalignedOrOversizedImage) {
  spec::Stage stage{.name = "vision", .role = spec::StageRole::kEncoder, .artifact = 0};
  stage.stream.width = 3;
  stage.layers.push_back({.components = {{.kind = "image.input",
                                          .params = {{"align", std::int64_t{2}},
                                                     {"filter", std::string("bicubic")},
                                                     {"height", std::int64_t{2}},
                                                     {"max_pixels", std::int64_t{8}},
                                                     {"mean_b", 0.0},
                                                     {"mean_g", 0.0},
                                                     {"mean_r", 0.0},
                                                     {"pad", std::string("ceil")},
                                                     {"std_b", 1.0},
                                                     {"std_g", 1.0},
                                                     {"std_r", 1.0},
                                                     {"width", std::int64_t{2}}}}}});
  spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
  spec::Canonicalize(model);
  EXPECT_TRUE(InferSpatialStage(model, {2, 4, 3, 1}));
  EXPECT_FALSE(InferSpatialStage(model, {3, 2, 3, 1}));  // not aligned
  EXPECT_FALSE(InferSpatialStage(model, {4, 4, 3, 1}));  // past max_pixels
  EXPECT_FALSE(InferSpatialStage(model, {1, 4, 3, 1}));  // rows, not planes
}

TEST(VisionBlocks, TwoAxisPositionTableAddsColumnAndRow) {
  RunCase({.name = "embedding.position axes 2",
           .component = {.kind = "embedding.position",
                         .params = {{"axes", std::int64_t{2}},
                                    {"channels", std::int64_t{3}},
                                    {"positions", std::int64_t{5}}},
                         .weights = {{.role = "table", .tensor = "table"}}},
           .tensors = {{"table", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 5, 2}))}},
           .values = {Values(30, 5)},
           .owners = {{3, 2, 3, 1}, {5, 4, 3, 1}}});
}

TEST(VisionBlocks, AxialRotationTurnsEachHeadsHalvesByColumnAndRow) {
  // Two heads of 8: each head's first 4 by x, last 4 by y (NEOX pairs).
  RunCase({.name = "rope.spatial",
           .component = {.kind = "rope.spatial",
                         .params = {{"base", 100.0}, {"heads", std::int64_t{2}}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 2, 16, 1}, {5, 3, 16, 1}}});
}

// Slice P3b-1b (Qwen3-VL's tower, qwen3vl_merger), each against its own
// independent scalar reference (RunSpatialReference).

TEST(VisionBlocks, VisionRotationTurnsQuartersOfPairsByRowAndColumn) {
  // Two heads of 8 (GGML's VISION: pairs (i, i + 4), the first 2 by the
  // patch's row, the next 2 by its column), alone and over a fused Q, K, V
  // (Q's and K's heads rotated, V's passed).
  RunCase({.name = "rope.spatial vision",
           .component = {.kind = "rope.spatial",
                         .params = {{"base", 10000.0},
                                    {"heads", std::int64_t{2}},
                                    {"layout", std::string("vision")}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 2, 16, 1}, {5, 3, 16, 1}}});
  RunCase({.name = "rope.spatial vision qkv",
           .component = {.kind = "rope.spatial",
                         .params = {{"base", 10000.0},
                                    {"heads", std::int64_t{2}},
                                    {"layout", std::string("vision")},
                                    {"qkv", true}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 2, 48, 1}, {4, 5, 48, 1}}});
}

TEST(VisionBlocks, ResizedPositionTableIsBilinearWithAlignedCorners) {
  // A 4 x 4 table of 3 channels resized to smaller, equal, larger and
  // one-wide planes.
  RunCase({.name = "embedding.position side",
           .component = {.kind = "embedding.position",
                         .params = {{"channels", std::int64_t{3}},
                                    {"positions", std::int64_t{16}},
                                    {"side", std::int64_t{4}}},
                         .weights = {{.role = "table", .tensor = "table"}}},
           .tensors = {{"table", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 16}))}},
           .values = {Values(48, 9)},
           .owners = {{3, 2, 3, 1}, {4, 4, 3, 1}, {7, 5, 3, 1}, {1, 6, 3, 1}}});
}

TEST(VisionBlocks, ResizedPositionTableWithHalfPixelCorners) {
  RunCase({.name = "embedding.position side half-pixel",
           .component = {.kind = "embedding.position",
                         .params = {{"channels", std::int64_t{3}},
                                    {"positions", std::int64_t{16}},
                                    {"side", std::int64_t{4}},
                                    {"corners", std::string("half_pixel")}},
                         .weights = {{.role = "table", .tensor = "table"}}},
           .tensors = {{"table", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 16}))}},
           .values = {Values(48, 9)},
           .owners = {{3, 2, 3, 1}, {4, 4, 3, 1}, {7, 5, 3, 1}, {1, 6, 3, 1}}});
}

TEST(VisionBlocks, SpatialMergeConcatenatesEachBlocksPatches) {
  RunCase({.name = "merge.spatial",
           .component = {.kind = "merge.spatial", .params = {{"kernel", std::int64_t{2}}}},
           .tensors = {},
           .values = {},
           .owners = {{4, 2, 3, 1}, {6, 4, 5, 1}}});
  RunCase({.name = "merge.spatial column",
           .component = {.kind = "merge.spatial",
                         .params = {{"kernel", std::int64_t{2}}, {"order", std::string("column")}}},
           .tensors = {},
           .values = {},
           .owners = {{4, 2, 3, 1}, {6, 4, 5, 1}}});
}

TEST(VisionBlocks, PairedPatchConvolutionSumsItsTwoKernels) {
  RunCase({.name = "conv.spatial paired",
           .component = {.kind = "conv.spatial",
                         .params = {{"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{2}},
                                    {"out_channels", std::int64_t{4}},
                                    {"paired", true},
                                    {"stride", std::int64_t{2}}},
                         .weights = {{.role = "bias", .tensor = "b"},
                                     {.role = "kernel", .tensor = "k0"},
                                     {.role = "kernel2", .tensor = "k1"}}},
           .tensors = {{"b", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                       {"k0", ir::Dense(format::Encoding::kF32, ir::ShapeOf({2, 2, 3, 4}))},
                       {"k1", ir::Dense(format::Encoding::kF32, ir::ShapeOf({2, 2, 3, 4}))}},
           .values = {Values(4, 10), Values(48, 11), Values(48, 12)},
           .owners = {{4, 6, 3, 1}}});
  // Two distinct video frames [4, 6, 3, 2]: frame 0 * k0 + frame 1 * k1 + b -> [2, 3, 4, 1].
  RunCase({.name = "conv.spatial paired video pair",
           .component = {.kind = "conv.spatial",
                         .params = {{"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{2}},
                                    {"out_channels", std::int64_t{4}},
                                    {"paired", true},
                                    {"stride", std::int64_t{2}}},
                         .weights = {{.role = "bias", .tensor = "b"},
                                     {.role = "kernel", .tensor = "k0"},
                                     {.role = "kernel2", .tensor = "k1"}}},
           .tensors = {{"b", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                       {"k0", ir::Dense(format::Encoding::kF32, ir::ShapeOf({2, 2, 3, 4}))},
                       {"k1", ir::Dense(format::Encoding::kF32, ir::ShapeOf({2, 2, 3, 4}))}},
           .values = {Values(4, 10), Values(48, 11), Values(48, 12)},
           .owners = {{4, 6, 3, 2}}});
}

TEST(VisionBlocks, StandardizationShiftsThenScalesEachChannel) {
  RunCase({.name = "standardize.channel",
           .component = {.kind = "standardize.channel",
                         .params = {{"channels", std::int64_t{4}}},
                         .weights = {{.role = "scale", .tensor = "scale"},
                                     {.role = "shift", .tensor = "shift"}}},
           .tensors = {{"scale", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                       {"shift", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))}},
           .values = {Values(4, 6), Values(4, 7)},
           .owners = {{3, 2, 4, 1}, {1, 5, 4, 1}}});
}

TEST(VisionBlocks, PerHeadRmsNormWithItsHeadsWeight) {
  RunCase({.name = "norm.rms heads",
           .component = {.kind = "norm.rms",
                         .params = {{"channels", std::int64_t{8}},
                                    {"eps", 1e-6},
                                    {"heads", std::int64_t{2}}},
                         .weights = {{.role = "weight", .tensor = "w"}}},
           .tensors = {{"w", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))}},
           .values = {Values(4, 8)},
           .owners = {{3, 2, 8, 1}, {1, 5, 8, 1}}});
}

TEST(VisionBlocks, UnscaledPerHeadRmsNorm) {
  RunCase({.name = "norm.rms heads unscaled",
           .component = {.kind = "norm.rms",
                         .params = {{"channels", std::int64_t{8}},
                                    {"eps", 1e-6},
                                    {"heads", std::int64_t{4}},
                                    {"scaled", false}},
                         .weights = {}},
           .tensors = {},
           .values = {},
           .owners = {{3, 2, 8, 1}, {2, 2, 8, 1}}});
}

TEST(VisionBlocks, AttentionAtItsStatedScale) {
  RunCase({.name = "attention.spatial scale 1",
           .component = {.kind = "attention.spatial",
                         .params = {{"heads", std::int64_t{2}}, {"scale", 1.0}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 2, 12, 1}, {2, 2, 12, 1}}});
}

TEST(VisionBlocks, GatedActivationOfTwoValues) {
  // glu.spatial(gate = the input, up = input / 2 + 0.25): GELU-tanh(gate) · up.
  spec::Stage stage{.name = "vision", .role = spec::StageRole::kEncoder, .artifact = 0};
  stage.stream.width = 3;
  stage.layers.push_back(
      {.components = {
           {.kind = "affine.scalar", .params = {{"bias", 0.25}, {"scale", 0.5}}},
           {.kind = "glu.spatial", .params = {{"activation", std::string("gelu_tanh")}}}}});
  stage.links = {{.input = 0}, {.input = 0, .auxiliary = std::uint16_t{1}}};
  spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
  spec::Canonicalize(model);
  const std::array<std::span<const BoundTensor>, 1> tables{std::span<const BoundTensor>{}};
  const std::array owners{SpatialOwner{0, {3, 2, 4, 1}}};
  Budget budget;
  auto graph = BuildSpatialStep(model, tables, owners, budget.Payment());
  ASSERT_TRUE(graph) << Failed(graph).value_or("");
  auto executor = ref::Executor::Create(graph->graph());
  ASSERT_TRUE(executor);
  const auto input = Values(24, 3);
  ASSERT_TRUE(executor->BindValues(graph->graph().inputs()[0], input));
  ASSERT_TRUE(executor->Run());
  auto actual = executor->Values(graph->graph().outputs()[0]);
  ASSERT_TRUE(actual);
  ASSERT_EQ(actual->size(), input.size());
  for (std::size_t j = 0; j < input.size(); ++j) {
    const double g = input[j], up = g * 0.5 + 0.25;
    const double gelu = 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
    EXPECT_NEAR((*actual)[j], gelu * up, 1e-5 * (1 + std::abs(gelu * up))) << j;
  }
}

// Slice P3b-2 (Pixtral and Llama 4 Scout vision towers).

TEST(VisionBlocks, SpatialMergeUnfoldAndRowTransposed) {
  RunCase({.name = "merge.spatial unfold",
           .component = {.kind = "merge.spatial",
                         .params = {{"kernel", std::int64_t{2}}, {"order", std::string("unfold")}}},
           .tensors = {},
           .values = {},
           .owners = {{4, 2, 3, 1}, {6, 4, 5, 1}, {5, 3, 2, 1}}});
  RunCase({.name = "merge.spatial row_transposed",
           .component = {.kind = "merge.spatial",
                         .params = {{"kernel", std::int64_t{2}},
                                    {"order", std::string("row_transposed")}}},
           .tensors = {},
           .values = {},
           .owners = {{4, 4, 3, 1}, {6, 4, 5, 1}}});
}

TEST(VisionBlocks, AxesNormalAndInterleavedRotation) {
  RunCase({.name = "rope.spatial pixtral",
           .component = {.kind = "rope.spatial",
                         .params = {{"base", 10000.0},
                                    {"heads", std::int64_t{2}},
                                    {"interleave_freq", true},
                                    {"layout", std::string("axes_normal_yx")}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 2, 16, 1}, {5, 3, 16, 1}}});
  RunCase({.name = "rope.spatial llama4 cls",
           .component = {.kind = "rope.spatial",
                         .params = {{"base", 10000.0},
                                    {"cls_grid", std::int64_t{2}},
                                    {"heads", std::int64_t{2}},
                                    {"layout", std::string("axes_normal")}}},
           .tensors = {},
           .values = {},
           .owners = {{1, 5, 16, 1}}});
}

TEST(VisionBlocks, SpatialTokenAppendAndRowBreak) {
  RunCase({.name = "token.spatial append",
           .component = {.kind = "token.spatial",
                         .params = {{"channels", std::int64_t{4}}, {"mode", std::string("append")}},
                         .weights = {{.role = "token", .tensor = "tok"}}},
           .tensors = {{"tok", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))}},
           .values = {Values(4, 15)},
           .owners = {{3, 2, 4, 1}, {2, 2, 4, 1}}});
  RunCase(
      {.name = "token.spatial row_break",
       .component = {.kind = "token.spatial",
                     .params = {{"channels", std::int64_t{4}}, {"mode", std::string("row_break")}},
                     .weights = {{.role = "token", .tensor = "tok"}}},
       .tensors = {{"tok", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))}},
       .values = {Values(4, 16)},
       .owners = {{3, 2, 4, 1}, {2, 4, 4, 1}}});
  RunCase(
      {.name = "token.spatial row_end",
       .component = {.kind = "token.spatial",
                     .params = {{"channels", std::int64_t{4}}, {"mode", std::string("row_end")}},
                     .weights = {{.role = "token", .tensor = "tok"}}},
       .tensors = {{"tok", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))}},
       .values = {Values(4, 16)},
       .owners = {{3, 2, 4, 1}, {2, 4, 4, 1}}});
}

TEST(VisionBlocks, FlatKernelPatchConvolutionMatchesReference) {
  RunCase({.name = "conv.spatial flat_kernel",
           .component = {.kind = "conv.spatial",
                         .params = {{"flat_kernel", true},
                                    {"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{2}},
                                    {"out_channels", std::int64_t{4}},
                                    {"stride", std::int64_t{2}}},
                         .weights = {{.role = "kernel", .tensor = "k"}}},
           .tensors = {{"k", ir::Dense(format::Encoding::kF32, ir::ShapeOf({12, 4}))}},
           .values = {Values(48, 19)},
           .owners = {{4, 6, 3, 1}}});
}

// Slice F13-Nemotron-VL (C-RADIO vision tower + ReLU^2 projector).

TEST(VisionBlocks, ResizedPositionTableWithCropSquare) {
  RunCase({.name = "embedding.position side half-pixel crop_square",
           .component = {.kind = "embedding.position",
                         .params = {{"channels", std::int64_t{3}},
                                    {"corners", std::string("half_pixel")},
                                    {"crop_square", true},
                                    {"positions", std::int64_t{16}},
                                    {"side", std::int64_t{4}}},
                         .weights = {{.role = "table", .tensor = "table"}}},
           .tensors = {{"table", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 16}))}},
           .values = {Values(48, 21)},
           .owners = {{3, 2, 3, 1}, {2, 4, 3, 1}, {5, 3, 3, 1}}});
}

TEST(VisionBlocks, SpatialTokenPrependSingleAndMulti) {
  RunCase(
      {.name = "token.spatial prepend 1",
       .component = {.kind = "token.spatial",
                     .params = {{"channels", std::int64_t{4}}, {"mode", std::string("prepend")}},
                     .weights = {{.role = "token", .tensor = "tok"}}},
       .tensors = {{"tok", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))}},
       .values = {Values(4, 22)},
       .owners = {{3, 2, 4, 1}, {2, 2, 4, 1}}});
  RunCase({.name = "token.spatial prepend 3",
           .component = {.kind = "token.spatial",
                         .params = {{"channels", std::int64_t{4}},
                                    {"count", std::int64_t{3}},
                                    {"mode", std::string("prepend")}},
                         .weights = {{.role = "token", .tensor = "tok"}}},
           .tensors = {{"tok", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4, 3}))}},
           .values = {Values(12, 23)},
           .owners = {{3, 2, 4, 1}, {2, 3, 4, 1}}});
}

TEST(VisionBlocks, ActivationElementwiseRelu2) {
  RunCase({.name = "activation.elementwise relu2",
           .component = {.kind = "activation.elementwise",
                         .params = {{"activation", std::string("relu2")}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 2, 4, 1}, {1, 5, 4, 1}}});
}

TEST(VisionBlocks, DynamicTailSliceAndAuxiliaryReshape) {
  // Prepend 2 prefix tokens -> slice tail (start=2, rows=0) -> reshape back
  // dynamically to the original [w, h] via auxiliary link to input (0).
  spec::Stage stage{.name = "vision", .role = spec::StageRole::kEncoder, .artifact = 0};
  stage.stream.width = 4;
  stage.layers.push_back(
      {.components = {{.kind = "token.spatial",
                       .params = {{"channels", std::int64_t{4}},
                                  {"count", std::int64_t{2}},
                                  {"mode", std::string("prepend")}},
                       .weights = {{.role = "token", .tensor = "tok"}}},
                      {.kind = "slice.spatial",
                       .params = {{"axis", std::int64_t{1}},
                                  {"rows", std::int64_t{0}},
                                  {"start", std::int64_t{2}}}},
                      {.kind = "reshape.spatial",
                       .params = {{"height", std::int64_t{0}}, {"width", std::int64_t{0}}}}}});
  stage.links = {{.input = 0}, {.input = 1}, {.input = 2, .auxiliary = std::uint16_t{0}}};
  spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
  spec::Canonicalize(model);
  const std::array<BoundTensor, 1> bound{
      BoundTensor{.name = "tok", .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({4, 2}))}};
  const std::array<std::span<const BoundTensor>, 1> tables{bound};
  const std::array owners{SpatialOwner{0, {3, 2, 4, 1}}, SpatialOwner{1, {2, 4, 4, 1}}};
  Budget budget;
  auto graph = BuildSpatialStep(model, tables, owners, budget.Payment());
  ASSERT_TRUE(graph) << Failed(graph).value_or("");
  ASSERT_EQ(graph->outputs().size(), 2U);
  EXPECT_EQ(graph->outputs()[0].shape, (SpatialShape{3, 2, 4, 1}));
  EXPECT_EQ(graph->outputs()[1].shape, (SpatialShape{2, 4, 4, 1}));
  auto executor = ref::Executor::Create(graph->graph());
  ASSERT_TRUE(executor);
  ASSERT_TRUE(executor->BindValues(graph->weights()[0].tensor, Values(8, 24)));
  const auto in0 = Values(24, 25);
  const auto in1 = Values(32, 26);
  ASSERT_TRUE(executor->BindValues(graph->graph().inputs()[0], in0));
  ASSERT_TRUE(executor->BindValues(graph->graph().inputs()[1], in1));
  ASSERT_TRUE(executor->Run());
  auto out0 = executor->Values(graph->graph().outputs()[0]);
  auto out1 = executor->Values(graph->graph().outputs()[1]);
  ASSERT_TRUE(out0 && out1);
  ASSERT_EQ(out0->size(), in0.size());
  ASSERT_EQ(out1->size(), in1.size());
  for (std::size_t i = 0; i < in0.size(); ++i) EXPECT_NEAR((*out0)[i], in0[i], 1e-6);
  for (std::size_t i = 0; i < in1.size(); ++i) EXPECT_NEAR((*out1)[i], in1[i], 1e-6);
}

// Slice INK-VISION (Inkling 2 vision tower).

TEST(VisionBlocks, FlatKernelChannelLastPatchConvolutionMatchesReference) {
  RunCase({.name = "conv.spatial flat_kernel channel_last",
           .component = {.kind = "conv.spatial",
                         .params = {{"channel_last", true},
                                    {"flat_kernel", true},
                                    {"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{2}},
                                    {"out_channels", std::int64_t{4}},
                                    {"stride", std::int64_t{2}}},
                         .weights = {{.role = "kernel", .tensor = "k"}}},
           .tensors = {{"k", ir::Dense(format::Encoding::kF32, ir::ShapeOf({12, 4}))}},
           .values = {Values(48, 27)},
           .owners = {{4, 6, 3, 1}, {6, 4, 3, 1}}});
}

TEST(VisionBlocks, SpatialTokenPrependWithPositionMatchesReference) {
  RunCase({.name = "token.spatial prepend with_position",
           .component = {.kind = "token.spatial",
                         .params = {{"channels", std::int64_t{4}},
                                    {"mode", std::string("prepend")},
                                    {"with_position", true}},
                         .weights = {{.role = "token", .tensor = "tok"},
                                     {.role = "position", .tensor = "pos"}}},
           .tensors = {{"tok", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                       {"pos", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))}},
           .values = {Values(4, 28), Values(4, 29)},
           .owners = {{3, 2, 4, 1}, {2, 3, 4, 1}}});
  RunCase({.name = "token.spatial prepend count=2 with_position",
           .component = {.kind = "token.spatial",
                         .params = {{"channels", std::int64_t{4}},
                                    {"count", std::int64_t{2}},
                                    {"mode", std::string("prepend")},
                                    {"with_position", true}},
                         .weights = {{.role = "token", .tensor = "tok"},
                                     {.role = "position", .tensor = "pos"}}},
           .tensors = {{"tok", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4, 2}))},
                       {"pos", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4, 2}))}},
           .values = {Values(8, 35), Values(8, 36)},
           .owners = {{3, 2, 4, 1}, {2, 3, 4, 1}}});
}

TEST(VisionBlocks, InkVisionComponentGuardsRefuseInvalidConfigurations) {
  auto stage_of = [](spec::ComponentRef comp, std::vector<spec::GraphLink> links = {}) {
    spec::Stage stage{.name = "vision", .role = spec::StageRole::kEncoder, .artifact = 0};
    stage.stream.width = 3;
    stage.layers.push_back({.components = {std::move(comp)}});
    stage.links = std::move(links);
    spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
    spec::Canonicalize(model);
    return model;
  };
  // conv.spatial: channel_last without flat_kernel refused.
  {
    auto m = stage_of({.kind = "conv.spatial",
                       .params = {{"channel_last", true},
                                  {"in_channels", std::int64_t{3}},
                                  {"kernel", std::int64_t{2}},
                                  {"out_channels", std::int64_t{4}},
                                  {"stride", std::int64_t{2}}},
                       .weights = {{.role = "kernel", .tensor = "k"}}});
    EXPECT_FALSE(InstancesOf(m, 0));
  }
  // conv.spatial: flat_kernel + paired refused (even before paired early return).
  {
    auto m = stage_of({.kind = "conv.spatial",
                       .params = {{"channel_last", true},
                                  {"flat_kernel", true},
                                  {"in_channels", std::int64_t{3}},
                                  {"kernel", std::int64_t{2}},
                                  {"out_channels", std::int64_t{4}},
                                  {"paired", true},
                                  {"stride", std::int64_t{2}}},
                       .weights = {{.role = "kernel", .tensor = "k"},
                                   {.role = "bias", .tensor = "b"},
                                   {.role = "kernel2", .tensor = "k2"}}});
    EXPECT_FALSE(InstancesOf(m, 0));
  }
  // conv.spatial: flat_kernel with non-divisible input dims refused by InferSpatialStage.
  {
    auto m = stage_of({.kind = "conv.spatial",
                       .params = {{"channel_last", true},
                                  {"flat_kernel", true},
                                  {"in_channels", std::int64_t{3}},
                                  {"kernel", std::int64_t{2}},
                                  {"out_channels", std::int64_t{4}},
                                  {"stride", std::int64_t{2}}},
                       .weights = {{.role = "kernel", .tensor = "k"}}});
    EXPECT_TRUE(InferSpatialStage(m, {4, 6, 3, 1}));
    EXPECT_FALSE(InferSpatialStage(m, {5, 6, 3, 1}));
    EXPECT_FALSE(InferSpatialStage(m, {4, 5, 3, 1}));
  }
  // rope.spatial: prefix_tokens with non-axes_normal layout refused.
  {
    spec::Stage stage{.name = "vision", .role = spec::StageRole::kEncoder, .artifact = 0};
    stage.stream.width = 16;
    stage.layers.push_back({.components = {{.kind = "token.spatial",
                                            .params = {{"channels", std::int64_t{16}},
                                                       {"mode", std::string("prepend")}},
                                            .weights = {{.role = "token", .tensor = "tok"}}},
                                           {.kind = "rope.spatial",
                                            .params = {{"base", 10000.0},
                                                       {"heads", std::int64_t{2}},
                                                       {"layout", std::string("vision")},
                                                       {"prefix_tokens", std::int64_t{1}}}}}});
    stage.links = {{.input = 0}, {.input = 1, .auxiliary = std::uint16_t{0}}};
    spec::ModelSpec m{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
    spec::Canonicalize(m);
    EXPECT_FALSE(InferSpatialStage(m, {3, 2, 16, 1}));
  }
  // rope.spatial: prefix_tokens with mismatched auxiliary grid refused.
  {
    spec::Stage stage{.name = "vision", .role = spec::StageRole::kEncoder, .artifact = 0};
    stage.stream.width = 16;
    stage.layers.push_back({.components = {{.kind = "token.spatial",
                                            .params = {{"channels", std::int64_t{16}},
                                                       {"count", std::int64_t{2}},
                                                       {"mode", std::string("prepend")}},
                                            .weights = {{.role = "token", .tensor = "tok"}}},
                                           {.kind = "rope.spatial",
                                            .params = {{"base", 10000.0},
                                                       {"heads", std::int64_t{2}},
                                                       {"layout", std::string("axes_normal")},
                                                       {"prefix_tokens", std::int64_t{1}}}}}});
    stage.links = {{.input = 0}, {.input = 1, .auxiliary = std::uint16_t{0}}};
    spec::ModelSpec m{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
    spec::Canonicalize(m);
    EXPECT_FALSE(InferSpatialStage(m, {3, 2, 16, 1}));
  }
}

TEST(VisionBlocks, AxialNormalRopeWithPrefixTokensAndDynamicGrid) {
  // Prepend 1 CLS token to a dynamic rectangular grid, project QKV (3*C),
  // apply axes_normal RoPE with prefix_tokens=1 and auxiliary=input (0),
  // and compare against RopeReference on two distinct rectangular grids.
  spec::Stage stage{.name = "vision", .role = spec::StageRole::kEncoder, .artifact = 0};
  stage.stream.width = 16;
  stage.layers.push_back(
      {.components = {{.kind = "token.spatial",
                       .params = {{"channels", std::int64_t{16}}, {"mode", std::string("prepend")}},
                       .weights = {{.role = "token", .tensor = "tok"}}},
                      {.kind = "concat.spatial", .params = {{"axis", std::int64_t{2}}}},
                      {.kind = "concat.spatial", .params = {{"axis", std::int64_t{2}}}},
                      {.kind = "rope.spatial",
                       .params = {{"base", 10000.0},
                                  {"heads", std::int64_t{2}},
                                  {"layout", std::string("axes_normal")},
                                  {"prefix_tokens", std::int64_t{1}},
                                  {"qkv", true}}}}});
  stage.links = {{.input = 0},
                 {.input = 1, .auxiliary = std::uint16_t{1}},
                 {.input = 2, .auxiliary = std::uint16_t{1}},
                 {.input = 3, .auxiliary = std::uint16_t{0}}};
  spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
  spec::Canonicalize(model);
  const std::array<BoundTensor, 1> bound{
      BoundTensor{.name = "tok", .format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({16}))}};
  const std::array<std::span<const BoundTensor>, 1> tables{bound};
  const std::array owners{SpatialOwner{0, {3, 2, 16, 1}}, SpatialOwner{1, {2, 4, 16, 1}}};
  Budget budget;
  auto graph = BuildSpatialStep(model, tables, owners, budget.Payment());
  ASSERT_TRUE(graph) << Failed(graph).value_or("");
  auto executor = ref::Executor::Create(graph->graph());
  ASSERT_TRUE(executor);
  const auto tok = Values(16, 30);
  ASSERT_TRUE(executor->BindValues(graph->weights()[0].tensor, tok));
  std::vector<std::vector<float>> inputs(owners.size());
  for (std::size_t o = 0; o < owners.size(); ++o) {
    inputs[o] = Values(static_cast<std::size_t>(*SpatialElements(owners[o].shape)), 31 + o);
    ASSERT_TRUE(executor->BindValues(graph->graph().inputs()[o], inputs[o]));
  }
  ASSERT_TRUE(executor->Run());
  auto instances = InstancesOf(model, 0);
  ASSERT_TRUE(instances);
  for (std::size_t o = 0; o < owners.size(); ++o) {
    const auto& sh = owners[o].shape;
    const std::uint64_t n = 1 + (sh.width * sh.height);
    // Build expected QKV input [1, n, 48, 1] by prepending tok and tripling channels.
    std::vector<double> qkv(static_cast<std::size_t>(n * 48));
    for (std::uint64_t rep = 0; rep < 3; ++rep) {
      for (std::uint64_t c = 0; c < 16; ++c) {
        const std::uint64_t out_c = (rep * 16) + c;
        qkv[out_c * n] = tok[c];
        for (std::uint64_t i = 0; i < sh.width * sh.height; ++i) {
          qkv[(out_c * n) + 1 + i] = inputs[o][i + (c * sh.width * sh.height)];
        }
      }
    }
    const std::vector<double> aux(inputs[o].begin(), inputs[o].end());
    SpatialRefIO oracle{instances->layers[0][3], {1, n, 48, 1}, qkv, {}, {}, {}};
    oracle.auxiliary = aux;
    oracle.auxiliary_shape = sh;
    ASSERT_TRUE(RunSpatialReference(oracle)) << RunSpatialReference(oracle).error();
    auto actual = executor->Values(graph->graph().outputs()[o]);
    ASSERT_TRUE(actual);
    ASSERT_EQ(actual->size(), oracle.output.size());
    for (std::size_t j = 0; j < actual->size(); ++j)
      EXPECT_NEAR((*actual)[j], oracle.output[j], 1e-4 * (1 + std::abs(oracle.output[j])))
          << "owner " << o << " value " << j;
  }
}

TEST(VisionBlocks, TemporalSumChannelLastAndF16ConvMatchesReference) {
  // Non-symmetric shape (ci=3, k=3, taps=2, co=4) so any axis permutation error fails.
  for (const auto enc : {format::Encoding::kF32, format::Encoding::kF16}) {
    RunCase({.name = enc == format::Encoding::kF16 ? "conv.spatial temporal_sum channel_last F16"
                                                   : "conv.spatial temporal_sum channel_last F32",
             .component = {.kind = "conv.spatial",
                           .params = {{"channel_last", true},
                                      {"in_channels", std::int64_t{3}},
                                      {"kernel", std::int64_t{3}},
                                      {"out_channels", std::int64_t{4}},
                                      {"padding", std::int64_t{0}},
                                      {"stride", std::int64_t{3}},
                                      {"temporal_kernel", std::int64_t{2}},
                                      {"temporal_sum", true}},
                           .weights = {{.role = "bias", .tensor = "b"},
                                       {.role = "kernel", .tensor = "k"}}},
             .tensors = {{"b", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                         {"k", ir::Dense(enc, ir::ShapeOf({3, 3, 3, 8}))}},
             .values = {Values(4, 42), Values(3 * 3 * 3 * 8, 41)},
             .owners = {{6, 9, 3, 1}, {9, 6, 3, 1}}});
  }
  RunCase({.name = "conv.spatial temporal_sum F16",
           .component = {.kind = "conv.spatial",
                         .params = {{"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{3}},
                                    {"out_channels", std::int64_t{4}},
                                    {"padding", std::int64_t{0}},
                                    {"stride", std::int64_t{3}},
                                    {"temporal_kernel", std::int64_t{2}},
                                    {"temporal_sum", true}},
                         .weights = {{.role = "bias", .tensor = "b"},
                                     {.role = "kernel", .tensor = "k"}}},
           .tensors = {{"b", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                       {"k", ir::Dense(format::Encoding::kF16, ir::ShapeOf({3, 3, 2, 12}))}},
           .values = {Values(4, 44), Values(3 * 3 * 2 * 12, 43)},
           .owners = {{6, 9, 3, 1}, {9, 6, 3, 1}}});
  RunCase({.name = "conv.spatial temporal_pair F16",
           .component = {.kind = "conv.spatial",
                         .params = {{"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{3}},
                                    {"out_channels", std::int64_t{4}},
                                    {"padding", std::int64_t{0}},
                                    {"stride", std::int64_t{3}},
                                    {"temporal_kernel", std::int64_t{2}},
                                    {"temporal_pair", true},
                                    {"temporal_sum", true}},
                         .weights = {{.role = "bias", .tensor = "b"},
                                     {.role = "kernel", .tensor = "k"}}},
           .tensors = {{"b", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                       {"k", ir::Dense(format::Encoding::kF16, ir::ShapeOf({3, 3, 2, 12}))}},
           .values = {Values(4, 44), Values(3 * 3 * 2 * 12, 43)},
           .owners = {{6, 9, 3, 1}, {9, 6, 3, 2}}});
}

TEST(VisionBlocks, RopeSpatialOneIndexedAxesNormalAndYx) {
  // Non-square 5x3 grid, 2 heads, head_dim 8 (qkv=false -> 16 channels).
  // Checks 1-based (x+1, y+1) coordinates with both axes_normal and axes_normal_yx.
  for (const std::string layout : {"axes_normal", "axes_normal_yx"}) {
    RunCase({.name = "rope.spatial one_indexed " + layout,
             .component = {.kind = "rope.spatial",
                           .params = {{"base", 10000.0},
                                      {"heads", std::int64_t{2}},
                                      {"layout", layout},
                                      {"one_indexed", true}}},
             .tensors = {},
             .values = {},
             .owners = {{5, 3, 16, 1}}});
  }
}

TEST(VisionBlocks, WindowSpatialMatchesReferenceNonSquareAndMultiWindow) {
  // Single full window (4x4, win=4), exact multi-window (8x8, win=4 -> 2x2=4 windows),
  // and non-square boundary quadrants (6x5, win=4 -> interior + right + bottom + corner).
  RunCase({.name = "window.spatial single full",
           .component = {.kind = "window.spatial",
                         .params = {{"heads", std::int64_t{2}}, {"window", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{4, 4, 24, 1}}});
  RunCase({.name = "window.spatial multi exact",
           .component = {.kind = "window.spatial",
                         .params = {{"heads", std::int64_t{2}}, {"window", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{8, 8, 24, 1}}});
  RunCase({.name = "window.spatial non-square quadrants",
           .component = {.kind = "window.spatial",
                         .params = {{"heads", std::int64_t{2}}, {"window", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{6, 5, 24, 1}}});
  RunCase({.name = "window.spatial single-row-of-windows nx=2 ny=1",
           .component = {.kind = "window.spatial",
                         .params = {{"heads", std::int64_t{2}}, {"window", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{8, 4, 24, 1}}});
  RunCase({.name = "window.spatial wide-strip-bottom 8x6",
           .component = {.kind = "window.spatial",
                         .params = {{"heads", std::int64_t{2}}, {"window", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{8, 6, 24, 1}}});
  RunCase({.name = "window.spatial 4-quadrant 10x10 bottom-strip>1",
           .component = {.kind = "window.spatial",
                         .params = {{"heads", std::int64_t{2}}, {"window", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{10, 10, 24, 1}}});
}

TEST(VisionBlocks, PositionTableZeroPaddingMatchesReference) {
  // 4x4 table resized to 8x6 with half_pixel + padding="zeros": border coords
  // at o=0 have at=-0.25, leaving out-of-range weight 0 instead of clamping.
  RunCase({.name = "embedding.position half_pixel zeros",
           .component = {.kind = "embedding.position",
                         .params = {{"channels", std::int64_t{3}},
                                    {"corners", std::string("half_pixel")},
                                    {"padding", std::string("zeros")},
                                    {"positions", std::int64_t{16}},
                                    {"side", std::int64_t{4}}},
                         .weights = {{.role = "table", .tensor = "table"}}},
           .tensors = {{"table", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 16}))}},
           .values = {Values(3 * 16, 71)},
           .owners = {{8, 6, 3, 1}}});
}

TEST(VisionBlocks, PositionTableSwapHwMatchesReference) {
  // Non-square 8x6 grid with swap_hw=true (Muse Glimmer 1.5 trainer quirk):
  // resamples the 4x4 table onto (6, 8) and reshapes flat patches back to 8x6.
  RunCase({.name = "embedding.position half_pixel zeros swap_hw",
           .component = {.kind = "embedding.position",
                         .params = {{"channels", std::int64_t{3}},
                                    {"corners", std::string("half_pixel")},
                                    {"padding", std::string("zeros")},
                                    {"positions", std::int64_t{16}},
                                    {"side", std::int64_t{4}},
                                    {"swap_hw", true}},
                         .weights = {{.role = "table", .tensor = "table"}}},
           .tensors = {{"table", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 16}))}},
           .values = {Values(3 * 16, 73)},
           .owners = {{8, 6, 3, 1}}});
}

TEST(VisionBlocks, RopeSpatialAxesNeoxOneIndexed) {
  // Non-square 5x3 grid, 2 heads, head_dim 8, qkv=true (48 channels):
  // width-first rotate-half (i, i + D/2) pairs, 1-based (x+1, y+1).
  RunCase({.name = "rope.spatial axes_neox one_indexed",
           .component = {.kind = "rope.spatial",
                         .params = {{"base", 10000.0},
                                    {"heads", std::int64_t{2}},
                                    {"layout", std::string("axes_neox")},
                                    {"one_indexed", true},
                                    {"qkv", true}}},
           .tensors = {},
           .values = {},
           .owners = {{5, 3, 48, 1}}});
}

TEST(VisionBlocks, ConvSpatialTemporalFlatOneAndTwoImages) {
  // Bias-free flat temporal patch embedding [k*k*ci*2, co] laid out as
  // [T=2, C=ci, H=k, W=k] per output channel, tested for both images=1 and images=2.
  const std::uint64_t k = 2;
  const std::uint64_t ci = 3;
  const std::uint64_t co = 4;
  RunCase({.name = "conv.spatial temporal_flat 1-and-2 images",
           .component = {.kind = "conv.spatial",
                         .params = {{"flat_kernel", true},
                                    {"in_channels", std::int64_t{ci}},
                                    {"kernel", std::int64_t{k}},
                                    {"out_channels", std::int64_t{co}},
                                    {"padding", std::int64_t{0}},
                                    {"stride", std::int64_t{k}},
                                    {"temporal_kernel", std::int64_t{2}},
                                    {"temporal_sum", true}},
                         .weights = {{.role = "kernel", .tensor = "k"}}},
           .tensors = {{"k", ir::Dense(format::Encoding::kF32, ir::ShapeOf({k * k * ci * 2, co}))}},
           .values = {Values(k * k * ci * 2 * co, 83)},
           .owners = {{4, 6, ci, 1}, {4, 6, ci, 2}}});
}

}  // namespace
}  // namespace llmp::components
