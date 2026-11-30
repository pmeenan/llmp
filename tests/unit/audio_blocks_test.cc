// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The audio encoders' blocks (slice P4; components/audio_blocks.cc) and the
// shared blocks' additions they use (conv.spatial without a bias at any
// stride and padding, norm.layer without a bias, projection.spatial's
// clamps, activation.elementwise's relu): each one alone as a spatial graph
// on the reference executor, against its own FP64 reference
// (RunSpatialReference), over two owners of different geometry. Internal
// consistency only: the tower's numbers are checked against HF transformers
// (and llama.cpp mtmd) in audio_encoder_gpu_test.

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
  spec::Stage stage{.name = "audio", .role = spec::StageRole::kEncoder, .artifact = 0};
  stage.stream.width = 1;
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

TEST(AudioBlocks, AudioInputPassesItsFeatures) {
  RunCase({.name = "audio.input",
           .component = {.kind = "audio.input",
                         .params = {{"bins", std::int64_t{8}},
                                    {"fft", std::int64_t{16}},
                                    {"frame", std::int64_t{10}},
                                    {"hop", std::int64_t{5}},
                                    {"max_frames", std::int64_t{6}},
                                    {"max_hz", 4000.0},
                                    {"mel_floor", 1e-3},
                                    {"min_hz", 0.0},
                                    {"rate", std::int64_t{8000}},
                                    {"window", std::int64_t{40}}}},
           .tensors = {},
           .values = {},
           .owners = {{8, 5, 1, 1}, {8, 3, 1, 1}}});
}

TEST(AudioBlocks, FoldPutsColumnsBeforeChannels) {
  RunCase({.name = "fold.channels",
           .component = {.kind = "fold.channels"},
           .tensors = {},
           .values = {},
           .owners = {{4, 3, 2, 1}, {2, 5, 3, 1}}});
}

TEST(AudioBlocks, HalvesGateTheFirstHalfBySigmoidOfTheSecond) {
  RunCase({.name = "glu.halves",
           .component = {.kind = "glu.halves", .params = {{"activation", std::string("sigmoid")}}},
           .tensors = {},
           .values = {},
           .owners = {{5, 1, 4, 1}, {3, 2, 6, 1}}});
}

TEST(AudioBlocks, DepthwiseConvolutionIsCausal) {
  RunCase({.name = "conv.depthwise",
           .component = {.kind = "conv.depthwise",
                         .params = {{"channels", std::int64_t{3}}, {"kernel", std::int64_t{5}}},
                         .weights = {{.role = "kernel", .tensor = "dw"}}},
           .tensors = {{"dw", ir::Dense(format::Encoding::kF32, ir::ShapeOf({5, 3}))}},
           .values = {Values(15, 3)},
           .owners = {{7, 1, 3, 1}, {2, 1, 3, 1}}});
}

TEST(AudioBlocks, RelativeAttentionSeesItsWindowWithItsDistances) {
  // Two heads of 4 over a window of 3: positions past the window, and a
  // sequence shorter than it.
  RunCase({.name = "attention.relative",
           .component = {.kind = "attention.relative",
                         .params = {{"channels", std::int64_t{8}},
                                    {"heads", std::int64_t{2}},
                                    {"key_scale", 1.3},
                                    {"query_scale", 0.7},
                                    {"softcap", 2.5},
                                    {"timescale", 100.0},
                                    {"window", std::int64_t{3}}},
                         .weights = {{.role = "query_scale", .tensor = "pds"},
                                     {.role = "relative", .tensor = "rel"}}},
           .tensors = {{"pds", ir::Dense(format::Encoding::kF32, ir::ShapeOf({4}))},
                       {"rel", ir::Dense(format::Encoding::kF32, ir::ShapeOf({8, 8}))}},
           .values = {Values(4, 9), Values(64, 4)},
           .owners = {{6, 1, 24, 1}, {2, 1, 24, 1}}});
}

TEST(AudioBlocks, ConvolutionWithoutABiasAtStrideTwoPadded) {
  RunCase({.name = "conv.spatial",
           .component = {.kind = "conv.spatial",
                         .params = {{"in_channels", std::int64_t{2}},
                                    {"kernel", std::int64_t{3}},
                                    {"out_channels", std::int64_t{3}},
                                    {"padding", std::int64_t{1}},
                                    {"stride", std::int64_t{2}}},
                         .weights = {{.role = "kernel", .tensor = "k"}}},
           .tensors = {{"k", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 3, 2, 3}))}},
           .values = {Values(54, 2)},
           .owners = {{5, 7, 2, 1}, {4, 4, 2, 1}}});
}

TEST(AudioBlocks, LayerNormWithoutABias) {
  RunCase({.name = "norm.layer",
           .component = {.kind = "norm.layer",
                         .params = {{"eps", 1e-6}, {"planes", true}, {"width", std::int64_t{3}}},
                         .weights = {{.role = "weight", .tensor = "w"}}},
           .tensors = {{"w", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3}))}},
           .values = {Values(3, 6)},
           .owners = {{2, 3, 3, 1}, {4, 1, 3, 1}}});
}

TEST(AudioBlocks, ClippedProjectionClampsItsInputAndOutput) {
  RunCase({.name = "projection.spatial",
           .component = {.kind = "projection.spatial",
                         .params = {{"in_channels", std::int64_t{3}},
                                    {"input_max", 0.6},
                                    {"input_min", -0.5},
                                    {"out_channels", std::int64_t{2}},
                                    {"output_max", 0.4},
                                    {"output_min", -0.3},
                                    {"silu", true}},
                         .weights = {{.role = "weight", .tensor = "w"}}},
           .tensors = {{"w", ir::Dense(format::Encoding::kF32, ir::ShapeOf({3, 2}))}},
           .values = {Values(6, 7)},
           .owners = {{3, 2, 3, 1}, {1, 4, 3, 1}}});
}

TEST(AudioBlocks, ReluActivation) {
  RunCase({.name = "activation.elementwise",
           .component = {.kind = "activation.elementwise",
                         .params = {{"activation", std::string("relu")}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 2, 2, 1}, {5, 1, 1, 1}}});
}

TEST(AudioBlocks, AudioChunkSplitsAndPadsSpectrogram) {
  // Single chunk (frames <= chunk_len) and multi-chunk with right-padding.
  RunCase({.name = "audio.chunk",
           .component = {.kind = "audio.chunk",
                         .params = {{"chunk_len", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{6, 3, 1, 1}, {6, 10, 1, 1}}});
}

TEST(AudioBlocks, SinusoidEmbeddingWithAndWithoutPeriod) {
  RunCase({.name = "embedding.sinusoid",
           .component = {.kind = "embedding.sinusoid",
                         .params = {{"channels", std::int64_t{8}},
                                    {"period", std::int64_t{5}},
                                    {"timescale", 10000.0}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 1, 8, 1}, {13, 1, 8, 1}}});
}

TEST(AudioBlocks, BlockDiagonalMaskPartitionsSequence) {
  RunCase({.name = "mask.causal",
           .component = {.kind = "mask.causal",
                         .params = {{"block_diagonal", true}, {"window", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 1, 2, 1}, {10, 1, 2, 1}}});
}

}  // namespace
}  // namespace llmp::components
