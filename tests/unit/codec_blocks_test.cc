// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The audio codec decoders' blocks (slice P6a-1; components/codec_blocks.cc)
// and the shared blocks' additions they use (rope.spatial's sequence layout,
// activation.elementwise's gelu_erf): each one alone as a spatial graph on
// the reference executor, against its own FP64 reference
// (RunSpatialReference), over two owners of different geometry. Internal
// consistency only: the decoder's numbers are checked against qwen-tts in
// qwen3_tts_codec_gpu_test.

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
  // I32 codes below `codes` as the input (a codebook lookup's), else F32.
  std::int64_t codes = 0;
};

float Value(std::size_t i, std::size_t salt) {
  return static_cast<float>(static_cast<int>((i * 7 + salt * 13) % 23) - 11) / 8.0F;
}
std::vector<float> Values(std::size_t n, std::size_t salt) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = Value(i, salt);
  return v;
}

void RunCase(const Case& c) {
  SCOPED_TRACE(c.name);
  spec::Stage stage{.name = "codec", .role = spec::StageRole::kEncoder, .artifact = 0};
  stage.stream.width = 1;
  stage.layers.push_back({.components = {c.component}});
  spec::ModelSpec model{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
  spec::Canonicalize(model);
  const std::array<std::span<const BoundTensor>, 1> tables{c.tensors};
  std::vector<SpatialOwner> owners;
  for (std::size_t o = 0; o < c.owners.size(); ++o)
    owners.push_back({static_cast<std::uint8_t>(o), c.owners[o]});
  const auto encoding = c.codes > 0 ? format::Encoding::kI32 : format::Encoding::kF32;
  EXPECT_EQ(SpatialStageInputEncoding(model), encoding);
  Budget budget;
  auto graph =
      BuildSpatialStep(model, tables, owners, budget.Payment(), {.input_encoding = encoding});
  ASSERT_TRUE(graph) << Failed(graph).value_or("");
  auto executor = ref::Executor::Create(graph->graph());
  ASSERT_TRUE(executor) << Failed(executor, &ref::ExecFailure::detail).value_or("");
  for (const auto& weight : graph->weights())
    for (std::size_t t = 0; t < c.tensors.size(); ++t)
      if (weight.parts[0].first == c.tensors[t].name)
        ASSERT_TRUE(executor->BindValues(weight.tensor, c.values[t]));
  std::vector<std::vector<double>> inputs(owners.size());
  for (std::size_t o = 0; o < owners.size(); ++o) {
    const auto n = static_cast<std::size_t>(*SpatialElements(owners[o].shape));
    if (c.codes > 0) {
      std::vector<std::int64_t> ids(n);
      for (std::size_t j = 0; j < n; ++j)
        ids[j] = static_cast<std::int64_t>((j * 5 + o * 3 + 1) % static_cast<std::size_t>(c.codes));
      inputs[o].assign(ids.begin(), ids.end());
      ASSERT_TRUE(executor->BindInts(graph->graph().inputs()[o], ids));
    } else {
      std::vector<float> values(n);
      for (std::size_t j = 0; j < n; ++j) values[j] = Value(j, o + 1);
      inputs[o].assign(values.begin(), values.end());
      ASSERT_TRUE(executor->BindValues(graph->graph().inputs()[o], values));
    }
  }
  ASSERT_TRUE(executor->Run());
  auto instances = InstancesOf(model, 0);
  ASSERT_TRUE(instances);
  // In the canonical bindings' order (sorted by role).
  std::vector<std::span<const float>> weights;
  for (const auto& binding : model.stages[0].layers[0].components[0].weights)
    for (std::size_t t = 0; t < c.tensors.size(); ++t)
      if (c.tensors[t].name == binding.tensor) weights.emplace_back(c.values[t]);
  for (std::size_t o = 0; o < owners.size(); ++o) {
    SpatialRefIO oracle{instances->layers[0][0], owners[o].shape, inputs[o], {}, {}, {}};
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

BoundTensor F32(std::string name, std::initializer_list<std::uint64_t> ne) {
  return {std::move(name), ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne))};
}

TEST(CodecBlocks, CodebookLookupDividesItsRowsByTheirClampedUsage) {
  // Three codebooks of five entries; codebook 1's rows. The usage values
  // include negatives and small ones, which the clamp raises to eps.
  RunCase({.name = "lookup.codebook normalized",
           .component = {.kind = "lookup.codebook",
                         .params = {{"codebooks", std::int64_t{3}},
                                    {"dim", std::int64_t{4}},
                                    {"entries", std::int64_t{5}},
                                    {"eps", 0.25},
                                    {"index", std::int64_t{1}},
                                    {"normalized", true}},
                         .weights = {{.role = "table", .tensor = "e"},
                                     {.role = "usage", .tensor = "u"}}},
           .tensors = {F32("e", {4, 5}), F32("u", {5})},
           .values = {Values(20, 2), Values(5, 4)},
           .owners = {{3, 4, 1, 1}, {3, 2, 1, 1}},
           .codes = 5});
}

TEST(CodecBlocks, CodebookLookupReadsItsOwnCodebook) {
  RunCase({.name = "lookup.codebook",
           .component = {.kind = "lookup.codebook",
                         .params = {{"codebooks", std::int64_t{2}},
                                    {"dim", std::int64_t{3}},
                                    {"entries", std::int64_t{6}},
                                    {"index", std::int64_t{1}}},
                         .weights = {{.role = "table", .tensor = "e"}}},
           .tensors = {F32("e", {3, 6})},
           .values = {Values(18, 5)},
           .owners = {{2, 5, 1, 1}, {2, 1, 1, 1}},
           .codes = 6});
}

TEST(CodecBlocks, CausalConvolutionIsDilatedGroupedAndBiased) {
  RunCase({.name = "conv.causal",
           .component = {.kind = "conv.causal",
                         .params = {{"bias", true},
                                    {"dilation", std::int64_t{2}},
                                    {"groups", std::int64_t{2}},
                                    {"in_channels", std::int64_t{4}},
                                    {"kernel", std::int64_t{3}},
                                    {"out_channels", std::int64_t{6}}},
                         .weights = {{.role = "kernel", .tensor = "k"},
                                     {.role = "bias", .tensor = "b"}}},
           .tensors = {F32("k", {3, 2, 6}), F32("b", {6})},
           .values = {Values(36, 3), Values(6, 8)},
           .owners = {{7, 1, 4, 1}, {2, 1, 4, 1}}});
}

TEST(CodecBlocks, CausalDepthwiseAndPointwiseConvolutions) {
  RunCase({.name = "conv.causal depthwise",
           .component = {.kind = "conv.causal",
                         .params = {{"bias", true},
                                    {"groups", std::int64_t{3}},
                                    {"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{5}},
                                    {"out_channels", std::int64_t{3}}},
                         .weights = {{.role = "kernel", .tensor = "k"},
                                     {.role = "bias", .tensor = "b"}}},
           .tensors = {F32("k", {5, 1, 3}), F32("b", {3})},
           .values = {Values(15, 1), Values(3, 2)},
           .owners = {{6, 1, 3, 1}, {1, 1, 3, 1}}});
  RunCase({.name = "conv.causal pointwise",
           .component = {.kind = "conv.causal",
                         .params = {{"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{1}},
                                    {"out_channels", std::int64_t{2}}},
                         .weights = {{.role = "kernel", .tensor = "k"}}},
           .tensors = {F32("k", {1, 3, 2})},
           .values = {Values(6, 4)},
           .owners = {{4, 1, 3, 1}, {2, 1, 3, 1}}});
}

TEST(CodecBlocks, TransposedConvolutionTrimsItsTail) {
  RunCase({.name = "conv.transpose",
           .component = {.kind = "conv.transpose",
                         .params = {{"bias", true},
                                    {"in_channels", std::int64_t{3}},
                                    {"kernel", std::int64_t{4}},
                                    {"out_channels", std::int64_t{2}},
                                    {"stride", std::int64_t{2}}},
                         .weights = {{.role = "kernel", .tensor = "k"},
                                     {.role = "bias", .tensor = "b"}}},
           .tensors = {F32("k", {4, 2, 3}), F32("b", {2})},
           .values = {Values(24, 6), Values(2, 7)},
           .owners = {{5, 1, 3, 1}, {1, 1, 3, 1}}});
  RunCase({.name = "conv.transpose kernel = stride",
           .component = {.kind = "conv.transpose",
                         .params = {{"in_channels", std::int64_t{2}},
                                    {"kernel", std::int64_t{3}},
                                    {"out_channels", std::int64_t{2}},
                                    {"stride", std::int64_t{3}}},
                         .weights = {{.role = "kernel", .tensor = "k"}}},
           .tensors = {F32("k", {3, 2, 2})},
           .values = {Values(12, 9)},
           .owners = {{4, 1, 2, 1}, {2, 1, 2, 1}}});
}

TEST(CodecBlocks, SnakeBetaOfLogarithmicParameters) {
  RunCase({.name = "snake.beta",
           .component = {.kind = "snake.beta",
                         .params = {{"channels", std::int64_t{3}}},
                         .weights = {{.role = "alpha", .tensor = "a"},
                                     {.role = "beta", .tensor = "b"}}},
           .tensors = {F32("a", {3}), F32("b", {3})},
           .values = {Values(3, 3), Values(3, 5)},
           .owners = {{4, 1, 3, 1}, {2, 1, 3, 1}}});
}

TEST(CodecBlocks, ChannelScale) {
  RunCase({.name = "scale.channel",
           .component = {.kind = "scale.channel",
                         .params = {{"channels", std::int64_t{3}}},
                         .weights = {{.role = "scale", .tensor = "s"}}},
           .tensors = {F32("s", {3})},
           .values = {Values(3, 1)},
           .owners = {{4, 1, 3, 1}, {2, 2, 3, 1}}});
}

TEST(CodecBlocks, CausalMaskSeesItsWindow) {
  RunCase({.name = "mask.causal window",
           .component = {.kind = "mask.causal", .params = {{"window", std::int64_t{3}}}},
           .tensors = {},
           .values = {},
           .owners = {{6, 1, 2, 1}, {2, 1, 2, 1}}});
  RunCase({.name = "mask.causal",
           .component = {.kind = "mask.causal"},
           .tensors = {},
           .values = {},
           .owners = {{5, 1, 1, 1}, {1, 1, 3, 1}}});
}

TEST(CodecBlocks, SequenceRopeRotatesWholeHeadsByTheFrame) {
  RunCase({.name = "rope.spatial sequence",
           .component = {.kind = "rope.spatial",
                         .params = {{"base", 100.0},
                                    {"heads", std::int64_t{2}},
                                    {"layout", std::string("sequence")}}},
           .tensors = {},
           .values = {},
           .owners = {{5, 1, 16, 1}, {2, 1, 16, 1}}});
}

// The predictor's blocked forms (slice P6a-2d): F independent sequences of
// `blocks` steps as [1, F · blocks, C], row f + F j sequence f's step j.
TEST(CodecBlocks, BlockedFormsTreatEveryFrameAsItsOwnSequence) {
  RunCase({.name = "mask.causal blocks",
           .component = {.kind = "mask.causal", .params = {{"blocks", std::int64_t{4}}}},
           .tensors = {},
           .values = {},
           .owners = {{1, 12, 2, 1}, {1, 4, 1, 1}}});
  RunCase({.name = "mask.causal blocks window",
           .component = {.kind = "mask.causal",
                         .params = {{"blocks", std::int64_t{4}}, {"window", std::int64_t{2}}}},
           .tensors = {},
           .values = {},
           .owners = {{1, 8, 2, 1}, {8, 1, 1, 1}}});
  // Attention within each sequence alone (slice P6a-2e: its scores
  // [blocks, blocks] a sequence), here unmasked: two query heads over one
  // KV head, then one each.
  RunCase({.name = "attention.spatial blocks",
           .component = {.kind = "attention.spatial",
                         .params = {{"blocks", std::int64_t{4}},
                                    {"heads", std::int64_t{2}},
                                    {"kv_heads", std::int64_t{1}}}},
           .tensors = {},
           .values = {},
           .owners = {{1, 12, 8, 1}, {8, 1, 8, 1}}});
  RunCase({.name = "rope.spatial sequence blocks",
           .component = {.kind = "rope.spatial",
                         .params = {{"base", 100.0},
                                    {"blocks", std::int64_t{3}},
                                    {"heads", std::int64_t{2}},
                                    {"layout", std::string("sequence")}}},
           .tensors = {},
           .values = {},
           .owners = {{1, 6, 16, 1}, {1, 3, 16, 1}}});
  RunCase({.name = "slice.spatial blocks",
           .component = {.kind = "slice.spatial",
                         .params = {{"blocks", std::int64_t{4}},
                                    {"rows", std::int64_t{2}},
                                    {"start", std::int64_t{1}}}},
           .tensors = {},
           .values = {},
           .owners = {{1, 8, 3, 1}, {1, 12, 3, 1}}});
  RunCase({.name = "lookup.codebook rows",
           .component = {.kind = "lookup.codebook",
                         .params = {{"codebooks", std::int64_t{2}},
                                    {"dim", std::int64_t{3}},
                                    {"entries", std::int64_t{6}},
                                    {"index", std::int64_t{1}},
                                    {"rows", true}},
                         .weights = {{.role = "table", .tensor = "e"}}},
           .tensors = {F32("e", {3, 6})},
           .values = {Values(18, 3)},
           .owners = {{2, 4, 1, 1}, {2, 1, 1, 1}},
           .codes = 6});
}

TEST(CodecBlocks, GeluErfActivation) {
  RunCase({.name = "activation.elementwise gelu_erf",
           .component = {.kind = "activation.elementwise",
                         .params = {{"activation", std::string("gelu_erf")}}},
           .tensors = {},
           .values = {},
           .owners = {{3, 1, 2, 1}, {5, 1, 1, 1}}});
}

}  // namespace
}  // namespace llmp::components
