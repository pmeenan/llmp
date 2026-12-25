// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The component catalog (components/component.h, step.h): the catalog
// and its parameters; ValidateSpec on Gemma 2's and Gemma 3's specs from
// their tensor tables and its refusals; each component's fragment, run by
// the reference executor over several steps (prefill, decode, a ring that
// wraps; several owners), against its own scalar reference; BuildStep on
// the Gemma specs; the stage layout against today's Gemma state layouts;
// and the step's input values against today's host masks.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "component_catalog_cases.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/moe.h"
#include "components/rotation_reference.h"
#include "components/spatial.h"
#include "components/state_encoding.h"
#include "components/step.h"
#include "families/gemma.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/reference/exec.h"
#include "kernels/reference/index_fp4.h"
#include "model/host_mask.h"
#include "model/state_contract.h"
#include "past_dependence.h"
#include "planner/step_shape.h"
#include "spec/mapping.h"
#include "spec/mappings/gemma2.h"
#include "spec/mappings/gemma3.h"
#include "spec/mappings/gemma4.h"
#include "spec/spec.h"
#include "spec_fixtures.h"
#include "state_fork.h"
#include "state_layouts.h"

namespace llmp::components {
namespace {

namespace ref = llmp::kernels::reference;
namespace fam = llmp::test_support::families;
using format::Encoding;
using spec::ComponentRef;
using spec::Param;
using spec::ParamValue;

TEST(IndexScoreTest, PacksE2M1PairsWithEvenTiesAndPerGroupExponent) {
  std::array<double, 32> x{.25, .75, 1.25, 1.75, -2.5, -3.5, 5, 6};
  auto p = ref::IndexFp4Block::Pack(x);
  EXPECT_EQ(p.scale, 127);
  EXPECT_EQ(p.codes[0], 0x20);
  EXPECT_EQ(p.codes[1], 0x42);
  EXPECT_EQ(p.codes[2], 0xec);
  EXPECT_EQ(p.codes[3], 0x76);
  x[7] = 6.01;
  EXPECT_EQ(ref::IndexFp4Block::Pack(x).scale, 128);
  x.fill(0);
  EXPECT_EQ(ref::IndexFp4Block::Pack(x).Value(0), 0);
}

TEST(IndexScoreTest, Fp4RoundsBothOperandsAndPreservesMaskedTails) {
  EXPECT_EQ(StepOptions{}.indexer_precision, ir::QueryRounding::kF16);
  ir::Builder b;
  auto q = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 1, 1})));
  auto k = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({64, 1, 2})));
  // 1.0116 rounds to 1.0078125 in BF16. Without weight rounding the
  // logit would round up to 33.5 instead of 33.25.
  auto w = b.Fill(ir::ShapeOf({1}), 1.0116F);
  auto counts = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
  auto mask = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({2})));
  const ir::RoundedIndexScoreParams fp4{.query = ir::QueryRounding::kFp4};
  const auto normal = b.IndexScore(q, k, w, mask);
  const auto masked = b.IndexScore(q, k, w, mask, fp4);
  const auto rounded = b.RoundedIndexScore(q, k, w, counts, fp4);
  for (auto t : {normal, masked, rounded}) b.Output(t);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  auto exec = ref::Executor::Create(*graph);
  ASSERT_TRUE(exec);
  std::vector<float> query(64, 1.04F), keys(128, 1.04F);
  for (unsigned i = 32; i < 64; ++i) {
    query[i] = .125F;
    keys[i] = .25F;
  }
  ASSERT_TRUE(exec->BindValues(q, query));
  ASSERT_TRUE(exec->BindValues(k, keys));
  ASSERT_TRUE(exec->BindValues(mask, std::array{0.F, -std::numeric_limits<float>::infinity()}));
  ASSERT_TRUE(exec->BindInts(counts, std::array<std::int64_t, 1>{1}));
  ASSERT_TRUE(exec->Run());
  auto baseline = exec->Values(normal);
  ASSERT_TRUE(baseline);
  for (auto t : {masked, rounded}) {
    auto result = exec->Values(t);
    ASSERT_TRUE(result);
    EXPECT_EQ((*result)[0], 33.25);
    EXPECT_NEAR((*result)[0], (*baseline)[0], .1 * (*baseline)[0]);
    EXPECT_EQ((*result)[1], -std::numeric_limits<float>::infinity());
  }
}

TEST(InputValueSinkTest, TypedCapacityAndNarrowingRefuseWithoutWideningOrLosingPadding) {
  InputValueSink count;
  count.push_back(7);
  count.push_back(-3);
  ASSERT_TRUE(count.Finish());
  EXPECT_EQ(count.size(), 2U);
  std::array<std::int32_t, 3> stored{99, 99, 99};
  InputValueSink padded(std::as_writable_bytes(std::span(stored)), sizeof(std::int32_t), true);
  padded.push_back(7);
  padded.push_back(-3);
  ASSERT_TRUE(padded.Finish());
  EXPECT_EQ(stored, (std::array<std::int32_t, 3>{7, -3, 0}));
  InputValueSink exact(std::as_writable_bytes(std::span(stored)), sizeof(std::int32_t));
  exact.push_back(7);
  EXPECT_FALSE(exact.Finish());
  InputValueSink narrow(std::as_writable_bytes(std::span(stored)), sizeof(std::int32_t), true);
  narrow.push_back(std::int64_t{INT32_MAX} + 1);
  EXPECT_FALSE(narrow.Finish());
  EXPECT_EQ(stored, (std::array<std::int32_t, 3>{7, -3, 0}));
}

// Both count-only admission and the actual typed staging sink must reject a
// changed shape before publishing even the valid prefix of an invalid range.
void ExpectCellRefusal(const StepInput& input, const planner::StepShape& shape) {
  InputValueSink count;
  EXPECT_FALSE(EmitInputValues(input, shape, {}, count));
  EXPECT_EQ(count.size(), 0U);
  std::array<std::int64_t, 8> stored;
  stored.fill(99);
  const auto before = stored;
  InputValueSink sink(std::as_writable_bytes(std::span(stored)), sizeof(std::int64_t), true);
  EXPECT_FALSE(EmitInputValues(input, shape, {}, sink));
  EXPECT_EQ(sink.size(), 0U);
  EXPECT_EQ(stored, before);
}

TEST(InputValueSinkTest, StoreCellsRecheckTheCurrentNonringRangeBeforeStaging) {
  const StepInput input{.kind = InputKind::kStoreCells, .segment = 0, .cells = {.capacity = 4}};
  planner::StepShape shape{.segments = {{.rows = 2, .past = 2}}};
  auto values = InputValues(input, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{2, 3}));
  shape.segments[0].past = 3;
  ExpectCellRefusal(input, shape);
  shape.segments[0] = {.rows = 3, .past = 2};
  ExpectCellRefusal(input, shape);
  shape.segments[0] = {.rows = 0, .past = 100};
  values = InputValues(input, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_TRUE(values->empty());
  // Widen the position sum before comparing with the real cell capacity.
  shape.segments[0] = {.rows = 2, .past = UINT32_MAX};
  ExpectCellRefusal(input, shape);
}

TEST(InputValueSinkTest, PerRowCellsBoundOffsetsAndAllJoinedSegments) {
  StepInput input{.kind = InputKind::kStoreCells,
                  .segment = 0,
                  .cells = {.capacity = 5, .per_row = true, .first_row = 3}};
  planner::StepShape shape{.segments = {{.rows = 2, .past = 100}}};
  auto values = InputValues(input, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{3, 4}));
  input.cells.first_row = 4;
  ExpectCellRefusal(input, shape);
  input.segment = ir::kJoinedSegment;
  input.cells.first_row = 2;
  shape.segments.push_back({.rows = 1, .past = 20});
  values = InputValues(input, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{2, 3, 4}));
  shape.segments.back().rows = 2;
  ExpectCellRefusal(input, shape);
  shape.segments = {{.rows = 0}};
  input.cells.first_row = 100;
  values = InputValues(input, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_TRUE(values->empty());
  // Summing joined rows in 32 bits would wrap and admit an undersized save.
  input.cells.capacity = std::uint64_t{UINT32_MAX} + 1;
  input.cells.first_row = 0;
  shape.segments = {{.rows = UINT32_MAX}, {.rows = UINT32_MAX}};
  ExpectCellRefusal(input, shape);
}

TEST(InputValueSinkTest, FixedAndRingStoresRequireCellsButAllowLongWrappedChunks) {
  StepInput fixed{.kind = InputKind::kStoreCells, .cells = {.capacity = 1, .fixed = true}};
  auto values = InputValues(fixed, {}, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{0}));
  fixed.cells.capacity = 0;
  ExpectCellRefusal(fixed, {});
  const planner::StepShape shape{.segments = {{.rows = 8, .past = 2}}};
  StepInput ring{
      .kind = InputKind::kStoreCells, .segment = 0, .cells = {.capacity = 3, .ring = true}};
  values = InputValues(ring, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{2, 0, 1, 2, 0, 1, 2, 0}));
  ring.cells.capacity = 0;
  ExpectCellRefusal(ring, shape);
  StepInput joined{.kind = InputKind::kStoreCells, .cells = {.capacity = 0, .per_row = true}};
  ExpectCellRefusal(joined, shape);
}

TEST(InputValueSinkTest, OutputCellsBoundOnlySelectedRowsAndRejectInvalidCounts) {
  StepInput output{.kind = InputKind::kOutputCells, .segment = 0, .cells = {.capacity = 5}};
  planner::StepShape shape{.segments = {{.rows = 4, .past = 1, .outputs = 2}}};
  auto values = InputValues(output, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{3, 4}));
  output.cells.capacity = 4;
  ExpectCellRefusal(output, shape);
  output.cells = {.capacity = 5, .per_row = true, .first_row = 3};
  values = InputValues(output, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{3, 4}));
  output.cells.first_row = 4;
  ExpectCellRefusal(output, shape);
  output.cells = {.capacity = 2, .ring = true};
  values = InputValues(output, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{1, 0}));
  shape.segments[0].outputs = 5;
  ExpectCellRefusal(output, shape);
  output.cells.capacity = 0;
  shape.segments[0].outputs = 0;
  ExpectCellRefusal(output, shape);
  output.cells = {.capacity = 5};
  shape.segments[0].past = 100;
  values = InputValues(output, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_TRUE(values->empty());
  output.cells = {.capacity = 5, .per_row = true, .first_row = 100};
  values = InputValues(output, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_TRUE(values->empty());
  const StepInput rows{.kind = InputKind::kOutputRows};
  shape.segments.push_back({.rows = 1, .outputs = 2});
  ExpectCellRefusal(rows, shape);
}

TEST(InputValueSinkTest, BlockStoreCountsRemainBoundedByActualCells) {
  StepInput input{.kind = InputKind::kStoreCells,
                  .segment = 0,
                  .cells = {.capacity = 3, .block = 4},
                  .read = 3};
  const planner::StepShape shape{.segments = {{.rows = 12}}};
  auto values = InputValues(input, shape, {});
  ASSERT_TRUE(values) << values.error();
  EXPECT_EQ(*values, (std::vector<std::int64_t>{0, 1, 2}));
  input.read = 4;
  ExpectCellRefusal(input, shape);
}

TEST(InputValueSinkTest, CanonicalCompressorCountAndFillPreserveIndependentOverlapOrder) {
  const std::array<std::int64_t, 16> expected{16, 16, 16, 16, 8,  9,  10, 11,
                                              8,  9,  10, 11, 12, 13, 14, 15};
  const planner::StepShape shape{.segments = {{.rows = 8, .past = 0}}};
  const StepInput pool_in{.kind = InputKind::kHostComputed,
                          .segment = 0,
                          .cells = {.capacity = 8, .ring = true, .recent = true},
                          .host = {.def = &CompressorPoolReadsInput(), .ratio = 4, .overlap = true},
                          .ratio = 4,
                          .overlap = true,
                          .ring = 8};
  const StepInput cell_in{
      .kind = InputKind::kHostComputed,
      .segment = 0,
      .cells = {.capacity = 16, .block = 4, .positions = true},
      .host = {.def = &CompressorBlockCellsInput(), .ratio = 4, .overlap = true},
      .ratio = 4,
      .overlap = true,
      .ring = 16};
  const StepInput start_in{
      .kind = InputKind::kHostComputed,
      .segment = 0,
      .host = {.def = &CompressorBlockStartsInput(), .ratio = 4, .overlap = true},
      .ratio = 4,
      .overlap = true};
  InputValueSink count;
  ASSERT_TRUE(CompressorPoolReadsInput().emit(pool_in, shape, count));
  ASSERT_EQ(count.size(), expected.size());
  std::array<std::int64_t, 16> reads{};
  std::array<std::int64_t, 2> cells{}, starts{};
  InputValueSink read_sink(std::as_writable_bytes(std::span(reads)), sizeof(std::int64_t));
  InputValueSink cell_sink(std::as_writable_bytes(std::span(cells)), sizeof(std::int64_t));
  InputValueSink start_sink(std::as_writable_bytes(std::span(starts)), sizeof(std::int64_t));
  ASSERT_TRUE(CompressorPoolReadsInput().emit(pool_in, shape, read_sink));
  ASSERT_TRUE(CompressorBlockCellsInput().emit(cell_in, shape, cell_sink));
  ASSERT_TRUE(CompressorBlockStartsInput().emit(start_in, shape, start_sink));
  EXPECT_EQ(reads, expected);
  EXPECT_EQ(cells, (std::array<std::int64_t, 2>{0, 1}));
  EXPECT_EQ(starts, (std::array<std::int64_t, 2>{0, 4}));
  std::array<std::int64_t, 15> short_storage{};
  InputValueSink short_sink(std::as_writable_bytes(std::span(short_storage)), sizeof(std::int64_t));
  EXPECT_FALSE(CompressorPoolReadsInput().emit(pool_in, shape, short_sink));
  StepInput small_cache = cell_in;
  small_cache.cells.capacity = 1;
  InputValueSink unused;
  EXPECT_FALSE(CompressorBlockCellsInput().emit(small_cache, shape, unused));
}

constexpr std::uint64_t kExtent = 2ULL << 20U;

ComponentRef C(std::string kind, std::vector<Param> params) {
  std::ranges::sort(params, {}, &Param::name);
  return {.kind = std::move(kind), .version = 1, .params = std::move(params), .weights = {}};
}
Param P(std::string name, ParamValue v) { return {.name = std::move(name), .value = std::move(v)}; }
ParamValue I(std::int64_t v) { return ParamValue(v); }
ParamValue R(double v) { return ParamValue(v); }
ParamValue N(std::string v) { return ParamValue(std::move(v)); }

spec::ModelSpec Gemma4Spec(std::uint32_t size);
spec::ModelSpec Gemma2Spec() {
  auto values = fam::Gemma2Values(fam::Gemma2_2B());
  auto s = spec::Synthesize(spec::mappings::Gemma2Mapping(), test_support::Gemma2Source(), *values);
  EXPECT_TRUE(s.has_value()) << s.error();
  return *s;
}
spec::ModelSpec Gemma3Spec() {
  auto values = fam::Gemma3Values(fam::Gemma3_4BQat());
  auto s = spec::Synthesize(spec::mappings::Gemma3Mapping(), test_support::Gemma3Source(), *values);
  EXPECT_TRUE(s.has_value()) << s.error();
  return *s;
}

// ---------------------------------------------------------------- catalog

TEST(ComponentsTest, CatalogIsSortedUniqueAndHasReferences) {
  std::vector<std::pair<std::string_view, std::uint16_t>> kinds;
  for (const ComponentDef* def : Catalog()) {
    kinds.emplace_back(def->kind, def->version);
    if (def->spatial != nullptr) {
      EXPECT_GT(MaxSpatialNodes(*def), 0) << def->kind;
      // A definition may expose both domains while sharing its arithmetic.
      EXPECT_EQ(def->emit != nullptr, def->reference != nullptr) << def->kind;
    } else {
      EXPECT_NE(def->emit, nullptr) << def->kind;
      EXPECT_NE(def->reference, nullptr) << def->kind;
    }
    EXPECT_NE(def->shapes, nullptr) << def->kind;
    EXPECT_EQ(Find(def->kind, def->version), def);
    EXPECT_EQ(def->state != nullptr, def->max_state_tensors != 0) << def->kind;
  }
  EXPECT_TRUE(std::ranges::is_sorted(kinds));
  EXPECT_EQ(std::ranges::adjacent_find(kinds), kinds.end());
  EXPECT_EQ(Find("attention.dense", 2), nullptr);
  EXPECT_EQ(Find("attention.sparse", 1), nullptr);
  EXPECT_EQ(RoleIndex(*Find("ffn.glu", 1), "down"), 3);
  EXPECT_FALSE(RoleIndex(*Find("ffn.glu", 1), "bias").has_value());
}

TEST(ComponentsTest, NumericalSitesValidateAgainstTheirComponentDomains) {
  for (const auto* def : Catalog()) {
    const auto valid = ValidateNumericalSites(*def);
    EXPECT_TRUE(valid) << (valid ? std::string(def->kind) : valid.error());
  }
  const auto* original = Find("hc.mix", 1);
  ASSERT_NE(original, nullptr);
  ASSERT_FALSE(original->numerical.empty());
  const std::array missing_role{std::string_view{"not_a_role"}};
  const std::array unknown_encoding{static_cast<Encoding>(UINT16_MAX)};
  const std::array unknown_origin{ir::Primitive(static_cast<ir::Op>(UINT16_MAX))};
  const std::array missing_parameter{NumericalCondition{"not_a_parameter", "sigmoid"}};
  const std::array unknown_choice{NumericalCondition{"mix", "not_a_mix"}};
  const std::array wrong_parameter_type{NumericalCondition{"eps", "sigmoid"}};
  for (const auto failure : {0, 1, 2, 3, 4, 5}) {
    auto def = *original;
    std::array sites{original->numerical.front()};
    if (failure == 0) sites[0].roles = missing_role;
    if (failure == 1) sites[0].encodings = unknown_encoding;
    if (failure == 2) sites[0].when = missing_parameter;
    if (failure == 3) sites[0].when = unknown_choice;
    if (failure == 4) sites[0].when = wrong_parameter_type;
    if (failure == 5) sites[0].origins = unknown_origin;
    def.numerical = sites;
    EXPECT_FALSE(ValidateNumericalSites(def));
  }
}

TEST(ComponentsTest, NumericalSitesDistinguishHcSemanticsRolesAndEncodings) {
  const auto* def = Find("hc.mix", 1);
  ASSERT_NE(def, nullptr);
  const auto norm =
      std::ranges::find(def->numerical, ir::NumericalChange::kBf16HyperConnectionIntermediates,
                        &NumericalSite::change);
  ASSERT_NE(norm, def->numerical.end());
  EXPECT_EQ(norm->semantic, "hc.sigmoid_per_stream_norm");
  const auto product = std::ranges::find(def->numerical, ir::NumericalChange::kQ8VectorReduction,
                                         &NumericalSite::change);
  ASSERT_NE(product, def->numerical.end());
  for (const auto mix : {"sigmoid", "sinkhorn"}) {
    ComponentRef ref = C("hc.mix", {P("eps", R(1e-6)), P("mix", N(mix)), P("iterations", I(4))});
    if (std::string_view(mix) == "sigmoid") ref.params.push_back(P("rank", I(2)));
    std::ranges::sort(ref.params, {}, &Param::name);
    auto instance = MakeInstance(ref, {.width = 4, .streams = 2}, Site::kLayer, 0, 0);
    ASSERT_TRUE(instance) << (instance ? "" : instance.error());
    const auto i16 = std::ranges::find(def->numerical, ir::NumericalChange::kBlock32I16ProductInput,
                                       &NumericalSite::change);
    ASSERT_NE(i16, def->numerical.end());
    for (const auto role : {"down", "up", "fn", "inject", "norm"})
      for (const auto encoding : {Encoding::kQ8_0, Encoding::kQ6_K, Encoding::kF32})
        EXPECT_EQ(
            NumericalSiteApplies(*i16, *instance, ir::Primitive(ir::Op::kMatMul), role, encoding),
            std::string_view(mix) == "sigmoid" && encoding == Encoding::kQ8_0 &&
                (std::string_view(role) == "down" || std::string_view(role) == "up"));
    const auto anchor = ir::Primitive(ir::Op::kRmsNorm);
    EXPECT_EQ(NumericalSiteApplies(*norm, *instance, anchor, "norm", Encoding::kF32),
              std::string_view(mix) == "sigmoid");
    EXPECT_FALSE(NumericalSiteApplies(*norm, *instance, anchor, "post_norm", Encoding::kF32));
    EXPECT_FALSE(NumericalSiteApplies(*norm, *instance, anchor, "norm", Encoding::kNvfp4));
    EXPECT_FALSE(NumericalSiteApplies(*norm, *instance, ir::Primitive(ir::Op::kMatMul), "norm",
                                      Encoding::kF32));
    EXPECT_EQ(NumericalSiteApplies(*product, *instance, ir::Primitive(ir::Op::kMatMul), "down",
                                   Encoding::kQ8_0),
              std::string_view(mix) == "sigmoid");
  }
}

TEST(ComponentsTest, NumericalSitesKeepActivationAndWeightContractsSeparate) {
  const auto* def = Find("ffn.glu", 1);
  ASSERT_NE(def, nullptr);
  const auto activation = std::ranges::find(
      def->numerical, ir::NumericalChange::kBf16SwiGluIntermediates, &NumericalSite::change);
  const auto product = std::ranges::find(def->numerical, ir::NumericalChange::kMxfp8ProductInput,
                                         &NumericalSite::change);
  ASSERT_NE(activation, def->numerical.end());
  ASSERT_NE(product, def->numerical.end());
  for (const auto kind : {"silu", "gelu_tanh"}) {
    ComponentRef ref = C("ffn.glu", {P("placement", N("bare")), P("eps", R(1e-6)),
                                     P("activation", N(kind)), P("hidden", I(8))});
    auto instance = MakeInstance(ref, {.width = 4}, Site::kLayer, 0, 0);
    ASSERT_TRUE(instance) << (instance ? "" : instance.error());
    EXPECT_EQ(NumericalSiteApplies(*activation, *instance, ir::Primitive(ir::Op::kGlu), "",
                                   Encoding::kF32),
              std::string_view(kind) == "silu");
    EXPECT_FALSE(NumericalSiteApplies(*activation, *instance, ir::Primitive(ir::Op::kGlu), "gate",
                                      Encoding::kF32));
    EXPECT_TRUE(NumericalSiteApplies(*product, *instance, ir::Primitive(ir::Op::kMatMul), "gate",
                                     Encoding::kNvfp4));
    EXPECT_FALSE(NumericalSiteApplies(*product, *instance, ir::Primitive(ir::Op::kMatMul), "",
                                      Encoding::kNvfp4));
    EXPECT_FALSE(NumericalSiteApplies(*product, *instance, ir::Primitive(ir::Op::kMatMul), "norm",
                                      Encoding::kNvfp4));
    EXPECT_FALSE(NumericalSiteApplies(*product, *instance, ir::Primitive(ir::Op::kMatMul), "gate",
                                      Encoding::kAffine));
  }
}

TEST(ComponentsTest, AttentionNumericalSitesRequireTheirDeclaredStatelessFlag) {
  const auto* def = Find("attention.dense", 1);
  ASSERT_NE(def, nullptr);
  const auto site = std::ranges::find(
      def->numerical, ir::NumericalChange::kBf16AttentionIntermediates, &NumericalSite::change);
  ASSERT_NE(site, def->numerical.end());
  for (const bool stateless : {false, true}) {
    auto ref = C("attention.dense",
                 {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(2)),
                  P("kv_heads", I(1)), P("key_dim", I(4)), P("value_dim", I(4)), P("scale", R(0.5)),
                  P("window", I(0)), P("rotation", N("neox")), P("rope_dims", I(4)),
                  P("rope_base", I(10000)), P("rope_scale", R(1.0)), P("stateless", stateless)});
    auto instance = MakeInstance(ref, {.width = 8}, Site::kLayer, 0, 0);
    ASSERT_TRUE(instance) << (instance ? "" : instance.error());
    EXPECT_EQ(NumericalSiteApplies(*site, *instance, ir::Primitive(ir::Op::kAttention), "",
                                   Encoding::kF32),
              stateless);
  }
}

TEST(ComponentsTest, ParamsAreTypedRangedAndDefaulted) {
  const ComponentDef& def = *Find("attention.dense", 1);
  ComponentRef r = C("attention.dense",
                     {P("placement", N("sandwich")), P("eps", R(1e-6)), P("heads", I(8)),
                      P("kv_heads", I(4)), P("key_dim", I(256)), P("value_dim", I(256)),
                      P("scale", R(0.0625)), P("window", I(0)), P("rotation", N("neox")),
                      P("rope_dims", I(256)), P("rope_base", I(10000)), P("rope_scale", R(1.0))});
  auto p = Params::Of(def.params, r);
  ASSERT_TRUE(p.has_value()) << p.error();
  EXPECT_EQ(p->Int("heads"), 8);
  EXPECT_EQ(p->Real("rope_base"), 10000.0);  // an integer is a real too
  EXPECT_EQ(p->Real("softcap"), 0.0);        // absent: its default
  EXPECT_FALSE(p->Flag("qk_norm"));
  EXPECT_FALSE(p->Given("softcap"));
  EXPECT_TRUE(p->Given("heads"));
  const auto with = [&](Param changed) {
    ComponentRef c = r;
    std::erase_if(c.params, [&](const Param& q) { return q.name == changed.name; });
    c.params.push_back(std::move(changed));
    std::ranges::sort(c.params, {}, &Param::name);
    return Params::Of(def.params, c);
  };
  EXPECT_FALSE(with(P("heads", I(0))));          // out of range
  EXPECT_FALSE(with(P("heads", R(8.0))));        // a real, not an integer
  EXPECT_FALSE(with(P("rotation", N("yarn"))));  // not a choice
  EXPECT_FALSE(with(P("qk_norm", I(1))));        // not a flag
  EXPECT_FALSE(with(P("extra", I(1))));          // unknown
  ComponentRef missing = r;
  std::erase_if(missing.params, [](const Param& q) { return q.name == "eps"; });
  EXPECT_FALSE(Params::Of(def.params, missing));  // required
  // A valid parameter set may still be an invalid instance.
  const StageFacts facts{.width = 64, .context = 64};
  ComponentRef bad = C("attention.dense", r.params);
  std::erase_if(bad.params, [](const Param& q) { return q.name == "kv_heads"; });
  bad.params.push_back(P("kv_heads", I(3)));
  std::ranges::sort(bad.params, {}, &Param::name);
  EXPECT_FALSE(MakeInstance(bad, facts, Site::kLayer, 0, 1));  // 8 heads over 3
}

// Gemma 4's per-layer inputs read a token's table row; an injected encoder
// row (its history a media key, below -1) reads the media token's, as HF's
// Gemma4Model reads pad_token_id's (slice P4b). -1 is no row at all.
TEST(ComponentsTest, PerLayerSideRowsReadTheMediaTokenForInjectedRows) {
  const auto side = [](std::vector<Param> more) {
    std::vector<Param> p{P("eps", R(1e-6)), P("input_scale", R(0.5)),
                         P("layers", I(3)), P("projection_scale", R(0.125)),
                         P("row", I(32)),   P("table_scale", R(4.0))};
    for (Param& m : more) p.push_back(std::move(m));
    std::ranges::sort(p, {}, &Param::name);
    return MakeInstance(C("side.per_layer", std::move(p)), {.width = 64, .context = 4096},
                        Site::kSide, 0, 1);
  };
  const auto pad = side({});
  ASSERT_TRUE(pad.has_value()) << pad.error();
  ASSERT_NE(pad->def->side_rows, nullptr);
  EXPECT_TRUE(pad->def->side_reads_stream && pad->def->side_media_rows);
  const auto marked = side({P("media_token", I(7))});
  ASSERT_TRUE(marked.has_value()) << marked.error();
  const std::vector<std::int32_t> history{5, -2, -9, 11, -1};
  const auto row = [&](const Instance& in,
                       std::uint32_t at) -> std::expected<std::int32_t, std::string> {
    std::int32_t out = -100;
    auto done = in.def->side_rows(in, history, at, std::span(&out, 1));
    if (!done) return std::unexpected(done.error());
    return out;
  };
  EXPECT_EQ(row(*pad, 0), 5);
  EXPECT_EQ(row(*pad, 1), 0);  // absent: Gemma's <pad>
  EXPECT_EQ(row(*pad, 2), 0);
  EXPECT_EQ(row(*marked, 2), 7);
  EXPECT_EQ(row(*marked, 3), 11);
  EXPECT_FALSE(row(*pad, 4).has_value());  // -1: no token
  EXPECT_FALSE(row(*pad, 5).has_value());  // past the history
}

// ------------------------------------------------------------- validation

TEST(ComponentsTest, GemmaSpecsValidateAgainstTheirTensorTables) {
  const auto g2 = test_support::Gemma2Source();
  const auto g3 = test_support::Gemma3Source();
  const auto v2 = ValidateSpec(Gemma2Spec(), g2.tensors);
  EXPECT_TRUE(v2.has_value()) << v2.error();
  const auto v3 = ValidateSpec(Gemma3Spec(), g3.tensors);
  EXPECT_TRUE(v3.has_value()) << v3.error();
  const auto g2_masks = StageIndexedMasks(Gemma2Spec(), 0);
  const auto g3_masks = StageIndexedMasks(Gemma3Spec(), 0);
  ASSERT_TRUE(g2_masks) << g2_masks.error();
  ASSERT_TRUE(g3_masks) << g3_masks.error();
  EXPECT_FALSE(*g2_masks);
  EXPECT_FALSE(*g3_masks);
  // Each against the other's tensors: shapes and roles differ.
  EXPECT_FALSE(ValidateSpec(Gemma2Spec(), g3.tensors));
}

TEST(ComponentsTest, ValidateSpecRefusesWhatTheCatalogCannotRun) {
  const auto tensors = test_support::Gemma2Source().tensors;
  const spec::ModelSpec good = Gemma2Spec();
  const auto refused = [&](const spec::ModelSpec& s, std::span<const BoundTensor> t,
                           std::string_view why) {
    const auto v = ValidateSpec(s, t);
    EXPECT_FALSE(v.has_value()) << why;
    if (!v) SCOPED_TRACE(v.error());
  };
  const auto layer0 = [](spec::ModelSpec& s) -> ComponentRef& {
    return s.stages[0].layers[0].components[0];
  };
  {
    spec::ModelSpec s = good;
    layer0(s).kind = "attention.sparse";
    refused(s, tensors, "unknown kind");
  }
  {
    spec::ModelSpec s = good;
    layer0(s).version = 2;
    refused(s, tensors, "unknown version");
  }
  {
    spec::ModelSpec s = good;
    for (Param& p : layer0(s).params) {
      if (p.name == "heads") p.value = I(5000);
    }
    refused(s, tensors, "out-of-range parameter");
  }
  {
    spec::ModelSpec s = good;
    std::erase_if(layer0(s).weights, [](const spec::WeightBinding& w) { return w.role == "k"; });
    refused(s, tensors, "unbound role");
  }
  {
    spec::ModelSpec s = good;
    layer0(s).weights.push_back({.role = "q_norm", .tensor = "blk.0.attn_norm.weight"});
    std::ranges::sort(layer0(s).weights, {}, &spec::WeightBinding::role);
    refused(s, tensors, "a role its parameters do not use");
  }
  {
    // The attention norm bound to a Q8_0 matrix: wrong encoding and shape.
    spec::ModelSpec s = good;
    for (spec::WeightBinding& w : layer0(s).weights) {
      if (w.role == "norm") w.tensor = "blk.0.attn_q.weight";
    }
    refused(s, tensors, "wrongly encoded role");
  }
  {
    // A Q8_0 tensor bound where another Q8_0 matrix of another shape belongs.
    spec::ModelSpec s = good;
    for (spec::WeightBinding& w : layer0(s).weights) {
      if (w.role == "k") w.tensor = "blk.0.attn_q.weight";
    }
    refused(s, tensors, "shape mismatch");
  }
  {
    spec::ModelSpec s = good;
    for (spec::WeightBinding& w : layer0(s).weights) {
      if (w.role == "k") w.tensor = "blk.0.attn_k.missing";
    }
    refused(s, tensors, "a tensor the artifact does not have");
  }
  {
    spec::ModelSpec s = good;
    s.stages[0].taps.push_back({.name = "deep", .layer = 99, .point = spec::TapPoint::kLayerOut});
    refused(s, tensors, "dangling tap");
  }
  {
    spec::ModelSpec s = good;
    s.stages[0].taps.push_back({.name = "hc", .layer = 1, .point = spec::TapPoint::kStreams});
    refused(s, tensors, "streams tap of a single stream");
  }
  {
    spec::ModelSpec s = good;
    s.stages[0].stream.width = kMaxStreamWidth * 2;
    refused(s, tensors, "width past the catalog's bound");
  }
  {
    // A drafter stage reading state its target does not have; and one
    // reading state none of its components borrows.
    spec::ModelSpec s = good;
    spec::Stage drafter = s.stages[0];
    drafter.name = "assistant";
    drafter.role = spec::StageRole::kDrafter;
    drafter.reads = {{.stage = "target", .kind = spec::ReadKind::kState, .name = "kv"}};
    s.stages.push_back(drafter);
    s.stages[0].name = "target";
    spec::Canonicalize(s);
    refused(s, tensors, "a read of state the stage has not");
    s.stages[1].reads[0].name = "k";
    refused(s, tensors, "a read of state nothing of the stage borrows");
    s.stages[1].reads.clear();
    const auto ok = ValidateSpec(s, tensors);
    EXPECT_TRUE(ok.has_value()) << ok.error();
  }
}

// ---------------------------------------------------------- state layout

// Gemma's state in closed form (the M3 layouts, retired with their
// runners): a K and a V tensor per layer, a global one a cell a position,
// a local one a ring of pad(min(context, window + min(rows,
// kRingSlackRows)), 256) cells (RingW), each on its own extent.
struct GemmaStateRef {
  struct Tensor {
    std::uint32_t layer = 0, cells = 0;
    std::uint64_t offset = 0, bytes = 0;
  };
  std::vector<Tensor> tensors;
  std::uint64_t bytes = 0;
};
std::uint64_t PadUp(std::uint64_t value, std::uint64_t to) { return (value + to - 1) / to * to; }
template <typename Profile>
GemmaStateRef GemmaState(const Profile& p, std::uint32_t context, std::uint32_t rows) {
  GemmaStateRef ref;
  const auto global_cells = static_cast<std::uint32_t>(PadUp(context, 256));
  const auto local_cells = static_cast<std::uint32_t>(
      PadUp(std::min<std::uint64_t>(
                context, p.window + std::min<std::uint64_t>(rows, model::kRingSlackRows)),
            256));
  for (std::uint32_t il = 0; il < p.layers; ++il) {
    for (const bool value : {false, true}) {
      const auto width = (value ? p.value_dim : p.key_dim) * p.kv_heads;
      const auto cells = p.local(il) ? local_cells : global_cells;
      const auto bytes = std::uint64_t{width} * cells * 2;
      ref.tensors.push_back({il, cells, ref.bytes, bytes});
      ref.bytes += PadUp(bytes, kExtent);
    }
  }
  return ref;
}

TEST(ComponentsTest, StageLayoutsAreTheGemmaLayouts) {
  for (const auto& [context, rows] : {std::pair{4096U, 128U}, {8192U, 512U}, {8192U, 16U}}) {
    const auto want = GemmaState(fam::Gemma2_2B(), context, rows);
    const auto got = StageLayoutUniform(Gemma2Spec(), 0, context, rows, kExtent);
    ASSERT_TRUE(got.has_value()) << got.error();
    ASSERT_EQ(got->items.size(), want.tensors.size());
    for (std::size_t i = 0; i < want.tensors.size(); ++i) {
      EXPECT_EQ(got->items[i].layer, want.tensors[i].layer);
      EXPECT_EQ(got->items[i].offset, want.tensors[i].offset);
      EXPECT_EQ(got->items[i].cells, want.tensors[i].cells);
      EXPECT_EQ(got->items[i].bytes, want.tensors[i].bytes);
    }
    EXPECT_EQ(got->bytes, want.bytes);
  }
  for (const auto& [context, rows] : {std::pair{8192U, 512U}, {131072U, 2048U}}) {
    const auto want = GemmaState(fam::Gemma3_4BQat(), context, rows);
    const auto got = StageLayoutUniform(Gemma3Spec(), 0, context, rows, kExtent);
    ASSERT_TRUE(got.has_value()) << got.error();
    ASSERT_EQ(got->items.size(), want.tensors.size());
    for (std::size_t i = 0; i < want.tensors.size(); ++i) {
      EXPECT_EQ(got->items[i].offset, want.tensors[i].offset);
      EXPECT_EQ(got->items[i].cells, want.tensors[i].cells);
    }
    EXPECT_EQ(got->bytes, want.bytes);
  }
  const auto batching = StageBatching(Gemma2Spec(), 0);
  ASSERT_TRUE(batching.has_value());
  EXPECT_EQ(batching->max_segments, kMaxSegments);
  EXPECT_TRUE(batching->join_prefill);
  EXPECT_TRUE(batching->mixed_heads);
  EXPECT_FALSE(batching->equal_prefill);
}

// ----------------------------------------------------- fragments vs references

struct Step {
  planner::StepShape shape;
  std::vector<std::int32_t> tokens{};  // an embedding's
};

planner::Segment Seg(std::uint8_t slot, std::uint32_t rows, std::uint32_t past, std::uint32_t read,
                     std::uint32_t outputs, bool greedy = false) {
  return {.slot = slot,
          .rows = rows,
          .past = past,
          .read_cells = read,
          .outputs = outputs,
          .greedy = greedy};
}

double Gap(std::span<const float> got, std::span<const double> want) {
  EXPECT_EQ(got.size(), want.size());
  double worst = 0.0;
  double scale = 1.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - want[i]);
    if (!std::isfinite(d) || !std::isfinite(want[i])) return std::nan("");
    worst = std::max(worst, d);
    scale = std::max(scale, std::fabs(want[i]));
  }
  return worst / scale;
}

// Runs `in`'s fragment (the reference executor) and its reference over
// `steps`, carrying the state, and compares outputs and state within
// `tolerance` of the largest value (`state_tolerance` for the state, when
// given). Weights are random in `formats`, both
// sides reading the same decoded values.
void Compare(const Instance& in, std::span<const format::TensorFormat> formats,
             std::span<const std::uint64_t> cells, std::span<const Step> steps, double tolerance,
             double state_tolerance = 0.0,
             const std::map<std::uint16_t, std::pair<float, float>>& ranges = {},
             bool random_state = false, const ComponentInputs& component_inputs = {}) {
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  const auto shapes = in.def->shapes(in);
  ASSERT_TRUE(shapes.has_value());
  // Random weights by role, encoded in their formats; both sides read the
  // decoded values.
  RefIO io{.instance = &in};
  io.store_row = &ref::StoreStateRow;
  io.weights.resize(in.def->roles.size());
  io.weight_shapes.resize(in.def->roles.size());
  std::vector<std::vector<std::byte>> encoded(in.def->roles.size());
  for (const RoleShape& r : *shapes) {
    const auto& f = formats[r.role];
    std::vector<float> v(ir::Elements(f.shape));
    const bool norm = f.shape.rank == 1;
    // A role's own value range (`ranges`: a rotation's factors, a scale).
    const auto range = ranges.find(r.role);
    for (float& x : v) {
      x = range != ranges.end() ? range->second.first + (range->second.second * (1.0F + u(rng)))
          : norm                ? 1.0F + (0.25F * u(rng))
                                : 0.3F * u(rng);
    }
    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    encoded[r.role].resize((*parts)[0].bytes);
    // Matrix by matrix (an expert array's experts).
    const std::uint64_t matrices = format::Matrices(f);
    const std::size_t per = v.size() / matrices;
    io.weights[r.role].resize(v.size());
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::EncodeRows(f, m, 0, std::span(v).subspan(m * per, per), encoded[r.role]));
    }
    const ref::PartView part{.role = format::PartRole::kData, .bytes = encoded[r.role]};
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::DecodeRows(f, std::span(&part, 1), m, 0, f.shape.ne[1],
                                  std::span(io.weights[r.role]).subspan(m * per, per)));
    }
    io.weight_shapes[r.role] = f.shape;
  }
  const model::StateContract contract =
      in.def->state != nullptr ? in.def->state(in) : model::StateContract{};
  io.state_cells.assign(cells.begin(), cells.end());
  std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<std::byte>>
      carried;                                                         // (slot, tensor)
  std::map<std::uint8_t, std::vector<std::vector<double>>> ref_state;  // by slot
  for (std::size_t si = 0; si < steps.size(); ++si) {
    SCOPED_TRACE(std::format("step {}", si));
    const Step& step = steps[si];
    auto graph = BuildComponent(in, step.shape, formats, cells, component_inputs);
    ASSERT_TRUE(graph.has_value()) << graph.error();
    auto exec = ref::Executor::Create(graph->step.graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;
    // Weights.
    for (const RoleShape& r : *shapes) {
      const ir::TensorId leaf = graph->weights[r.role];
      if (!leaf.valid()) continue;  // not used in this step
      const ref::PartView part{.role = format::PartRole::kData, .bytes = encoded[r.role]};
      ASSERT_TRUE(exec->Bind(leaf, std::span(&part, 1)));
    }
    // State: zeros (or random values: `random_state`, a borrowed cache's),
    // or what the last step left (by slot).
    io.state.clear();
    io.segments.clear();
    for (const StepState& st : graph->step.state) {
      const std::uint8_t slot = step.shape.segments.at(st.ref.segment).slot;
      const auto at = carried.find({slot, st.ref.tensor});
      auto& start = ref_state[slot];
      if (start.empty()) start.resize(contract.tensors.size());
      if (at == carried.end()) {
        std::vector<float> values(ir::Elements(graph->step.graph.tensor(st.tensor).shape()), 0.0F);
        if (random_state) {
          for (float& x : values) x = u(rng);
        }
        ASSERT_TRUE(exec->BindValues(st.tensor, values));
        // The reference starts from what the graph holds (the values
        // stored in the state's encoding).
        auto held = exec->Values(st.tensor);
        ASSERT_TRUE(held.has_value());
        start[st.ref.tensor].assign(held->begin(), held->end());
      } else {
        const ref::PartView part{.role = format::PartRole::kData, .bytes = at->second};
        ASSERT_TRUE(exec->Bind(st.tensor, std::span(&part, 1)));
      }
    }
    for (const planner::Segment& s : step.shape.segments) {
      io.segments.push_back(
          {.rows = s.rows, .past = s.past, .read_cells = s.read_cells, .outputs = s.outputs});
      auto& st = ref_state[s.slot];
      if (st.empty()) st.resize(contract.tensors.size());
      io.state.push_back(st);
    }
    // Inputs.
    std::vector<double> stream(in.stage.width * step.shape.rows());
    for (double& x : stream) x = 2.0 * u(rng);
    io.features.clear();
    for (const StepInput& input : graph->step.inputs) {
      if (input.kind == InputKind::kStream) {
        std::vector<float> f(stream.begin(), stream.end());
        ASSERT_TRUE(exec->BindValues(input.tensor, f));
        // The reference reads what the graph reads: the F32 values.
        for (std::size_t i = 0; i < stream.size(); ++i) stream[i] = f[i];
        continue;
      }
      if (input.kind == InputKind::kFeatures) {
        std::vector<float> f(ir::Elements(graph->step.graph.tensor(input.tensor).shape()));
        for (float& x : f) x = 2.0F * u(rng);
        ASSERT_TRUE(exec->BindValues(input.tensor, f));
        io.features.assign(f.begin(), f.end());
        continue;
      }
      auto values = InputValues(input, step.shape, step.tokens);
      ASSERT_TRUE(values.has_value()) << values.error();
      ASSERT_TRUE(exec->BindInts(input.tensor, *values));
    }
    auto ran = exec->Run();
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    // The reference.
    io.stream = stream;
    io.tokens = step.tokens;
    io.greedy = graph->step.greedy.valid();
    io.greedy_nan = in.def->kind == "head.linear" && in.params.Flag("native_argmax") &&
                            (step.shape.phase == planner::Phase::kVerify ||
                             step.shape.phase == planner::Phase::kDraft)
                        ? ir::ArgmaxNan::kIgnore
                        : ir::ArgmaxNan::kFirstColumn;
    auto r = in.def->reference(io);
    ASSERT_TRUE(r.has_value()) << r.error();
    if (graph->step.logits.valid()) {
      auto logits = exec->Values(graph->step.logits);
      ASSERT_TRUE(logits.has_value());
      EXPECT_LE(Gap(*logits, io.logits), tolerance);
      if (graph->step.greedy.valid()) {
        auto tokens = exec->Ints(graph->step.greedy);
        ASSERT_TRUE(tokens.has_value());
        ASSERT_EQ(tokens->size(), io.tokens_out.size());
        for (std::size_t i = 0; i < tokens->size(); ++i) EXPECT_EQ((*tokens)[i], io.tokens_out[i]);
      }
      if (graph->step.features.valid()) {
        auto features = exec->Values(graph->step.features);
        ASSERT_TRUE(features.has_value());
        EXPECT_LE(Gap(*features, io.features_out), tolerance);
      }
    } else if (graph->stream_out.valid()) {
      auto out = exec->Values(graph->stream_out);
      ASSERT_TRUE(out.has_value());
      EXPECT_LE(Gap(*out, io.stream), tolerance);
    }
    for (const StepState& st : graph->step.state) {
      const std::uint8_t slot = step.shape.segments.at(st.ref.segment).slot;
      auto values = exec->Values(st.tensor);
      ASSERT_TRUE(values.has_value());
      EXPECT_LE(Gap(*values, io.state[st.ref.segment][st.ref.tensor]),
                state_tolerance > 0.0 ? state_tolerance : tolerance)
          << "state " << st.ref.tensor << " of slot " << int{slot};
      const auto bytes = exec->Bytes(st.tensor);
      carried[{slot, st.ref.tensor}] = std::vector<std::byte>(bytes.begin(), bytes.end());
    }
    for (std::size_t s = 0; s < step.shape.segments.size(); ++s) {
      ref_state[step.shape.segments[s].slot] = io.state[s];
    }
  }
}

format::TensorFormat Matrix(Encoding e, std::uint64_t k, std::uint64_t n) {
  format::TensorFormat f = ir::Dense(e, ir::ShapeOf({k, n}));
  if (format::Info(e).quantized) f.layout = format::Layout::kGgmlBlocks;
  return f;
}
format::TensorFormat Vector(std::uint64_t n) { return ir::Dense(Encoding::kF32, ir::ShapeOf({n})); }

constexpr std::uint64_t kWidth = 64;
// Attention's tolerances. Both sides store K and V in F16, the executor
// from F32-rounded results and the reference from doubles, so a value
// within rounding of an F16 midpoint may land one F16 step apart (2^-11
// of the largest value at most); the outputs that read it move by less.
constexpr double kF16StateTolerance = 1.0 / 1024;
constexpr double kOutputTolerance = 1e-4;
const StageFacts kFacts{.width = kWidth, .context = 4096};

ComponentRef Attention(std::int64_t window, double softcap, bool qk_norm, std::string rotation,
                       std::string placement) {
  return C(
      "attention.dense",
      {P("placement", N(std::move(placement))), P("eps", R(1e-6)), P("heads", I(4)),
       P("kv_heads", I(2)), P("key_dim", I(32)), P("value_dim", I(32)),
       P("scale", R(1.0 / std::sqrt(32.0))), P("softcap", R(softcap)), P("window", I(window)),
       P("rotation", N(std::move(rotation))), P("rope_dims", I(32)), P("rope_base", R(10000.0)),
       P("rope_scale", R(window == 0 ? 0.125 : 1.0)), P("qk_norm", ParamValue(qk_norm))});
}

std::vector<format::TensorFormat> AttentionFormats(Encoding e) {
  return {Vector(kWidth),
          Matrix(e, kWidth, 128),
          Matrix(e, kWidth, 64),
          Matrix(e, kWidth, 64),
          Matrix(e, 128, kWidth),
          Vector(kWidth),
          Vector(32),
          Vector(32),
          Vector(16)};
}

// Two owners: prefills of 5 and 3 rows, a decode each, a longer chunk,
// then one that wraps a small ring.
std::vector<Step> AttentionSteps(std::uint32_t read) {
  return {
      {.shape = {.segments = {Seg(0, 5, 0, read, 5), Seg(3, 3, 0, read, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 5, read, 1), Seg(3, 1, 3, read, 1)}}},
      {.shape = {.segments = {Seg(0, 12, 6, read, 12)}}},
      {.shape = {.segments = {Seg(3, 2, 4, read, 2), Seg(0, 8, 18, read, 8)}}},
  };
}

TEST(ComponentsTest, AttentionFragmentsMatchTheirReference) {
  struct Variant {
    std::int64_t window;
    double softcap;
    bool qk_norm;
    std::string rotation;
    std::string placement;
    Encoding weights;
  };
  for (const Variant& v : {Variant{8, 50.0, false, "neox", "sandwich", Encoding::kQ8_0},
                           Variant{0, 50.0, false, "neox", "sandwich", Encoding::kQ8_0},
                           Variant{8, 0.0, true, "neox", "sandwich", Encoding::kQ4_0},
                           Variant{0, 0.0, true, "normal", "pre", Encoding::kF32}}) {
    SCOPED_TRACE(std::format("window {} softcap {} qk_norm {} {} {}", v.window, v.softcap,
                             v.qk_norm, v.rotation, v.placement));
    const ComponentRef r = Attention(v.window, v.softcap, v.qk_norm, v.rotation, v.placement);
    auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    // A ring of window + 12 rows; a global cache of 32 cells.
    const std::uint64_t cells = v.window != 0 ? 20 : 32;
    const std::array<std::uint64_t, 2> both{cells, cells};
    Compare(*in, AttentionFormats(v.weights), both, AttentionSteps(32), kOutputTolerance,
            kF16StateTolerance);
  }
}

// A read class wider than its end (execution::ReadCellsFor's buckets)
// hides every cell past the end: over a cache whose cells hold random
// values everywhere (history before the end, garbage after it), steps
// reading 1,024 cells of a 301- to 306-position state match the reference,
// which attends to the held positions alone, as does one reading 512.
TEST(ComponentsTest, AWideReadClassHidesTheCellsPastItsEnd) {
  const ComponentRef r = Attention(0, 0.0, true, "neox", "pre");
  auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const std::array<std::uint64_t, 2> both{1024, 1024};
  const std::vector<Step> steps = {
      {.shape = {.phase = planner::Phase::kDecode, .segments = {Seg(0, 1, 300, 1024, 1)}}},
      {.shape = {.phase = planner::Phase::kPrefill, .segments = {Seg(0, 4, 301, 1024, 4)}}},
      {.shape = {.phase = planner::Phase::kDecode, .segments = {Seg(0, 1, 305, 512, 1)}}},
  };
  Compare(*in, AttentionFormats(Encoding::kF32), both, steps, kOutputTolerance, kF16StateTolerance,
          {}, true);
}

// Chunked attention (Llama 4's chunked layers) over a ring of two chunks
// of 512 positions: a segment within one chunk past the first reads its
// chunk's cells only (from cell 0 or 512, through its end at the read
// alignment), even once the ring has wrapped; chunk 0 and rows crossing
// into the next chunk read the step's read cells.
// Over a cache of random values everywhere, two owners at different depths
// match the reference, which attends to the held positions of the chunk
// alone; the step's plan-key fact changes exactly where the read does.
TEST(ComponentsTest, ChunkedAttentionReadsOnlyItsChunk) {
  ComponentRef r = Attention(512, 0.0, true, "normal", "pre");
  r.params.push_back(P("chunked_attention", ParamValue(true)));
  std::ranges::sort(r.params, {}, &Param::name);
  auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto formats = AttentionFormats(Encoding::kF32);
  const std::array<std::uint64_t, 2> both{1024, 1024};
  const std::vector<Step> steps = {
      {.shape = {.phase = planner::Phase::kDecode, .segments = {Seg(0, 1, 300, 512, 1)}}},
      {.shape = {.phase = planner::Phase::kPrefill, .segments = {Seg(0, 4, 700, 1024, 4)}}},
      {.shape = {.phase = planner::Phase::kDecode, .segments = {Seg(0, 1, 1100, 1024, 1)}}},
      {.shape = {.phase = planner::Phase::kPrefill,
                 .segments = {Seg(0, 1, 1700, 1024, 1), Seg(3, 8, 1530, 1024, 8)}}},
      {.shape = {.phase = planner::Phase::kDecode, .segments = {Seg(3, 1, 2047, 1024, 1)}}},
  };
  Compare(*in, formats, both, steps, kOutputTolerance, kF16StateTolerance, {}, true);

  // Each segment's read: its held positions' first cell and count.
  const auto reads = [&](const planner::StepShape& shape) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
    auto built = BuildComponent(*in, shape, formats, both);
    EXPECT_TRUE(built.has_value()) << built.error();
    if (!built) return out;
    for (const StepInput& input : built->step.inputs)
      if (input.kind == InputKind::kCellPositions) out.emplace_back(input.first, input.read);
    return out;
  };
  using Reads = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
  EXPECT_EQ(reads(steps[0].shape), (Reads{{0, 512}}));
  EXPECT_EQ(reads(steps[1].shape), (Reads{{512, 256}}));
  EXPECT_EQ(reads(steps[2].shape), (Reads{{0, 256}}));
  EXPECT_EQ(reads(steps[3].shape), (Reads{{512, 256}, {0, 1024}}));
  EXPECT_EQ(reads(steps[4].shape), (Reads{{512, 512}}));

  ASSERT_NE(in->def->shape_parameters, nullptr);
  const auto fact = [&](std::uint32_t rows, std::uint32_t past) {
    std::array<std::uint64_t, 1> word{};
    model::ShapeParameterSink fill(word);
    in->def->shape_parameters(in->def->shape_geometry(*in), rows, past, 256, fill);
    EXPECT_TRUE(fill.Finish().has_value());
    auto observe = model::ShapeParameterSink::Observe(past, 1U << 20U);
    in->def->shape_parameters(in->def->shape_geometry(*in), rows, past, 256, observe);
    const auto next = observe.Next();
    EXPECT_TRUE(next.has_value());
    return std::pair{word[0], next ? next->next : std::nullopt};
  };
  for (const std::uint32_t rows : {1U, 4U, 300U}) {
    for (std::uint32_t past = 0; past < 2600; ++past) {
      const auto [value, next] = fact(rows, past);
      ASSERT_TRUE(next.has_value()) << rows << " " << past;
      // Constant up to its next, then different.
      ASSERT_GT(*next, past);
      if (*next - 1 > past) ASSERT_EQ(fact(rows, *next - 1).first, value) << rows << " " << past;
      ASSERT_NE(fact(rows, *next).first, value) << rows << " " << past;
    }
  }
}

TEST(ComponentsTest, ProportionalRopeUsesFullHeadPairsAndFloorsTheActiveFraction) {
  // Independent analytic checks: HF's proportional definition uses the full
  // head denominator and halves, including when the active fraction is odd.
  for (const std::uint32_t dims : {16U, 32U, 64U, 256U}) {
    for (const double factor : {0.0, 0.3, 0.5, 0.75, 1.0}) {
      SCOPED_TRACE(std::format("dims {} factor {}", dims, factor));
      const auto active_pairs = static_cast<std::uint32_t>(std::floor(factor * dims / 2.0));
      const ir::RopeParams params{.mode = ir::RopeMode::kNeox,
                                  .dims = dims,
                                  .base = 10000.0F,
                                  .rotated_dims = 2 * active_pairs};
      std::vector<float> input(2 * dims);
      for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>(i % 19) - 9) / 10.0F;
      std::vector<double> want(input.begin(), input.end());
      for (std::uint32_t h = 0; h < 2; ++h) {
        for (std::uint32_t pair = 0; pair < active_pairs; ++pair) {
          const std::size_t first = h * dims + pair;
          const std::size_t second = first + dims / 2;
          const double angle = 7.0 / std::pow(10000.0, 2.0 * pair / dims);
          want[first] = input[first] * std::cos(angle) - input[second] * std::sin(angle);
          want[second] = input[first] * std::sin(angle) + input[second] * std::cos(angle);
        }
      }
      std::vector<double> rotated(input.begin(), input.end());
      defs::RotateHeads(rotated, 2, dims, params, {7, 0, 0, 0});
      ir::Builder builder;
      const auto x = builder.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({dims, 2, 1})));
      const auto positions = builder.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
      const auto output = builder.Rope(x, positions, {}, params);
      builder.Output(output);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph);
      auto exec = ref::Executor::Create(*graph);
      ASSERT_TRUE(exec);
      ASSERT_TRUE(exec->BindValues(x, input));
      const std::array<std::int64_t, 1> pos{7};
      ASSERT_TRUE(exec->BindInts(positions, pos));
      ASSERT_TRUE(exec->Run());
      const auto result = exec->Values(output);
      ASSERT_TRUE(result);
      for (std::size_t i = 0; i < want.size(); ++i) {
        EXPECT_NEAR(rotated[i], want[i], 3e-6) << i;
        EXPECT_NEAR((*result)[i], want[i], 3e-6) << i;
      }
    }
  }
  for (const double factor : {0.0, 0.3, 0.75, 1.0}) {
    auto attention = Attention(0, 0.0, true, "neox", "pre");
    attention.params.push_back(P("rope_partial_factor", R(factor)));
    std::ranges::sort(attention.params, {}, &Param::name);
    const auto instance = MakeInstance(attention, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(instance);
    const std::array<std::uint64_t, 2> cells{32, 32};
    const auto built = BuildComponent(*instance, AttentionSteps(32)[0].shape,
                                      AttentionFormats(Encoding::kF32), cells);
    ASSERT_TRUE(built);
    bool found = false;
    for (const auto& node : built->step.graph.nodes()) {
      if (node.key.op != ir::Op::kRope) continue;
      const auto params = node.Params<ir::RopeParams>();
      EXPECT_EQ(params.rotated_dims,
                factor == 1.0
                    ? UINT32_MAX
                    : 2U * static_cast<std::uint32_t>(std::floor(factor * params.dims / 2)));
      found = true;
    }
    EXPECT_TRUE(found);
  }
}

TEST(ComponentsTest, Llama3SmoothFrequencyScaledRopeMatchesReferenceAndRegimes) {
  auto r = Attention(0, 0.0, true, "neox", "pre");
  for (Param& p : r.params) {
    if (p.name == "rope_base") p.value = R(500000.0);
    if (p.name == "rope_scale") p.value = R(1.0);
  }
  r.params.push_back(P("llama3_rope", ParamValue(true)));
  r.params.push_back(P("rope_factor", R(8.0)));
  r.params.push_back(P("yarn_context", I(8192)));
  r.params.push_back(P("low_freq_factor", R(1.0)));
  r.params.push_back(P("high_freq_factor", R(4.0)));
  std::ranges::sort(r.params, {}, &Param::name);

  auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const std::array<std::uint64_t, 2> cells{32, 32};
  Compare(*in, AttentionFormats(Encoding::kF32), cells, AttentionSteps(32), kOutputTolerance,
          kF16StateTolerance);

  auto built =
      BuildComponent(*in, AttentionSteps(32)[0].shape, AttentionFormats(Encoding::kF32), cells);
  ASSERT_TRUE(built.has_value()) << built.error();
  bool found_rope = false;
  ir::RopeParams rp{};
  for (const ir::Node& n : built->step.graph.nodes()) {
    if (n.key.op == ir::Op::kRope) {
      rp = n.Params<ir::RopeParams>();
      found_rope = true;
      break;
    }
  }
  ASSERT_TRUE(found_rope);
  EXPECT_TRUE(rp.llama3);
  EXPECT_FLOAT_EQ(rp.ext_factor, 0.0F);
  EXPECT_FLOAT_EQ(rp.scale, 0.125F);
  EXPECT_EQ(rp.original_context, 8192U);
  EXPECT_FLOAT_EQ(rp.beta_fast, 4.0F);
  EXPECT_FLOAT_EQ(rp.beta_slow, 1.0F);
  EXPECT_FLOAT_EQ(rp.attn_factor, 1.0F);

  // Verify the three wavelength regimes directly via RotateHeads at position 1:
  // dims = 32, base = 500000, old_ctx = 8192, high_freq_wavelen = 2048, low_freq_wavelen = 8192.
  // - Pair 0: base_theta = 1, wavelen = 2*pi < 2048 -> high-freq regime (unscaled, freq = 1).
  // - Pair 8: base_theta = 500000^(16/32) = sqrt(500000) ~ 707.10678, wavelen ~ 4442.88 in
  //   (2048, 8192) -> mid-freq smooth interpolation regime.
  // - Pair 15: base_theta = 500000^(30/32) ~ 219527.2, wavelen > 8192 -> low-freq regime
  //   (scaled by 1/8).
  std::vector<double> head(32, 0.0);
  head[0] = 1.0;
  head[8] = 1.0;
  head[15] = 1.0;
  defs::RotateHeads(head, 1, 32, rp, {1, 0, 0, 0});
  // Pair 0: angle = 1.0
  EXPECT_NEAR(head[0], std::cos(1.0), 1e-6);
  EXPECT_NEAR(head[16], std::sin(1.0), 1e-6);
  // Pair 8: smoothly interpolated between freq * 0.125 and freq
  const double freq8 = 1.0 / std::sqrt(500000.0);
  const double wavelen8 = (2.0 * std::numbers::pi) / freq8;
  const double smooth8 = ((8192.0 / wavelen8) - 1.0) / (4.0 - 1.0);
  const double scaled8 = ((1.0 - smooth8) * freq8 * 0.125) + (smooth8 * freq8);
  EXPECT_NEAR(head[8], std::cos(scaled8), 1e-6);
  EXPECT_NEAR(head[24], std::sin(scaled8), 1e-6);
  // Pair 15: scaled by 0.125
  const double freq15 = 1.0 / std::pow(500000.0, 30.0 / 32.0);
  EXPECT_NEAR(head[15], std::cos(freq15 * 0.125), 1e-6);
  EXPECT_NEAR(head[31], std::sin(freq15 * 0.125), 1e-6);

  // Equal factors (Llama 4 Scout: low = high = 1, factor 16): HF's
  // _compute_llama3_parameters with an empty smoothing band, a step at
  // wavelen 8192: longer wavelengths divided by the factor, the rest kept.
  ir::RopeParams step = rp;
  step.beta_fast = 1.0F;
  step.beta_slow = 1.0F;
  step.scale = 1.0F / 16.0F;
  std::vector<double> stepped(32, 0.0);
  stepped[8] = 1.0;   // wavelen ~ 4442.88 < 8192: kept (smoothed above)
  stepped[15] = 1.0;  // wavelen > 8192: divided by 16
  const std::int64_t pos = 1000;
  defs::RotateHeads(stepped, 1, 32, step, {pos, 0, 0, 0});
  EXPECT_NEAR(stepped[8], std::cos(static_cast<double>(pos) * freq8), 1e-3);
  EXPECT_NEAR(stepped[24], std::sin(static_cast<double>(pos) * freq8), 1e-3);
  EXPECT_NEAR(stepped[15], std::cos(static_cast<double>(pos) * freq15 / 16.0), 1e-5);
  EXPECT_NEAR(stepped[31], std::sin(static_cast<double>(pos) * freq15 / 16.0), 1e-5);
  for (const double v : stepped) EXPECT_TRUE(std::isfinite(v));

  // Rejects simultaneous llama3_rope and yarn.
  auto both_flags = r;
  both_flags.params.push_back(P("yarn", ParamValue(true)));
  std::ranges::sort(both_flags.params, {}, &Param::name);
  EXPECT_FALSE(MakeInstance(both_flags, kFacts, Site::kLayer, 0, 1).has_value());

  // Rejects Llama 3 scaling together with per-pair rope_freqs factors, which
  // already carry it (llama.cpp's converters): it would apply twice.
  auto with_freqs = r;
  with_freqs.params.push_back(P("rope_freqs", ParamValue(true)));
  std::ranges::sort(with_freqs.params, {}, &Param::name);
  const auto doubled = MakeInstance(with_freqs, kFacts, Site::kLayer, 0, 1);
  ASSERT_FALSE(doubled.has_value());
  EXPECT_NE(doubled.error().find("rope_freqs"), std::string::npos) << doubled.error();

  // Accepts llama3_rope with rope_scale < 1.0 when rope_factor is omitted.
  auto via_rope_scale = Attention(0, 0.0, true, "neox", "pre");
  for (Param& p : via_rope_scale.params) {
    if (p.name == "rope_base") p.value = R(500000.0);
    if (p.name == "rope_scale") p.value = R(0.125);
  }
  via_rope_scale.params.push_back(P("llama3_rope", ParamValue(true)));
  via_rope_scale.params.push_back(P("yarn_context", I(8192)));
  via_rope_scale.params.push_back(P("low_freq_factor", R(1.0)));
  via_rope_scale.params.push_back(P("high_freq_factor", R(4.0)));
  std::ranges::sort(via_rope_scale.params, {}, &Param::name);
  auto in_scale = MakeInstance(via_rope_scale, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in_scale.has_value()) << in_scale.error();
}

TEST(ComponentsTest, ZeroCenteredDenseNormsMatchTheirReferencesWithoutChangingSourceWeights) {
  for (const auto encoding : {Encoding::kF32, Encoding::kBF16}) {
    for (const bool qk : {false, true}) {
      auto component = Attention(16, qk ? 0.0 : 50.0, qk, "neox", "sandwich");
      component.params.push_back(P("norm_zero_centered", ParamValue(true)));
      std::ranges::sort(component.params, {}, &Param::name);
      auto in = MakeInstance(component, kFacts, Site::kLayer, 0, 1);
      ASSERT_TRUE(in) << in.error();
      auto formats = AttentionFormats(Encoding::kF32);
      for (const auto role : {0U, 5U, 6U, 7U}) formats[role].encoding = encoding;
      // The final eight-row chunk wraps; retain every row's 16-position window.
      const std::array<std::uint64_t, 2> cells{24, 24};
      Compare(*in, formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance);
    }
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}}}};
    auto ffn = MakeInstance(C("ffn.glu", {P("placement", N("sandwich")), P("eps", R(1e-6)),
                                          P("activation", N("gelu_tanh")), P("hidden", I(96)),
                                          P("norm_zero_centered", ParamValue(true))}),
                            kFacts, Site::kLayer, 0, 2);
    ASSERT_TRUE(ffn) << ffn.error();
    auto formats = std::vector<format::TensorFormat>{
        Vector(kWidth), Matrix(Encoding::kF32, kWidth, 96), Matrix(Encoding::kF32, kWidth, 96),
        Matrix(Encoding::kF32, 96, kWidth), Vector(kWidth)};
    formats[0].encoding = formats[4].encoding = encoding;
    Compare(*ffn, formats, {}, steps, 1e-5);
    auto norm =
        MakeInstance(C("norm.rms", {P("eps", R(1e-6)), P("norm_zero_centered", ParamValue(true))}),
                     kFacts, Site::kFinalNorm, 0, 3);
    ASSERT_TRUE(norm) << norm.error();
    auto format = Vector(kWidth);
    format.encoding = encoding;
    Compare(*norm, std::span(&format, 1), {}, steps, 1e-5);
  }
}

TEST(ComponentsTest, ZeroCenteredFinalNormAddsOneExactlyOnceAndRefusesFoldContradiction) {
  auto component = C("norm.rms", {P("eps", R(0.0)), P("norm_zero_centered", ParamValue(true))});
  auto instance = MakeInstance(component, {.width = 2, .context = 16}, Site::kFinalNorm, 0, 0);
  ASSERT_TRUE(instance) << instance.error();
  RefIO io{.instance = &*instance};
  io.stream = {3.0, 4.0};
  io.weights = {{0.0F, 0.0F}};
  io.segments = {{.rows = 1}};
  ASSERT_TRUE(instance->def->reference(io));
  EXPECT_DOUBLE_EQ(io.stream[0], 3.0 / std::sqrt(12.5));
  EXPECT_DOUBLE_EQ(io.stream[1], 4.0 / std::sqrt(12.5));
  EXPECT_EQ(io.weights[0], (std::vector<float>{0.0F, 0.0F}));
  const std::array<std::string, 1> folds{"norm.plus_one"};
  auto facts = kFacts;
  facts.folds = folds;
  EXPECT_FALSE(MakeInstance(component, facts, Site::kFinalNorm, 0, 0));
}

// The bias is before rotation (including K's stored values); scaling
// scores and materializing them have the same mathematical reference.
TEST(ComponentsTest, BiasedAttentionAndExplicitScoresMatchTheirReference) {
  for (const bool explicit_scores : {false, true}) {
    auto r = Attention(0, 0.0, false, "neox", "pre");
    r.params.push_back(P("qkv_bias", true));
    r.params.push_back(P("scale_scores", true));
    r.params.push_back(P("explicit_scores", explicit_scores));
    std::ranges::sort(r.params, {}, &Param::name);
    auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    auto formats = AttentionFormats(Encoding::kF16);
    formats.push_back(Vector(128));
    formats.push_back(Vector(64));
    formats.push_back(Vector(64));
    const std::array<std::uint64_t, 2> cells{32, 32};
    Compare(*in, formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance,
            {{9, {-0.25F, 0.25F}}, {10, {-0.5F, 0.5F}}, {11, {-0.75F, 0.75F}}});
  }
}

// RingW: a window ring of fewer cells than a chunk's rows and window
// (model::RingSubRows: 20 - 8 = 12 rows a sub-segment) stores, then
// attends, a sub-segment at a time; a segment with bidirectional spans too
// (each span stays within one: the slack holds the widest, PlanRows starts a
// chunk at one that would cross, and its host mask refuses one that does).
TEST(ComponentsTest, ARingSplitsAChunkPastItsSlackIntoSubSegments) {
  EXPECT_EQ(model::RingSubRows(20, 8), 12U);
  EXPECT_EQ(model::RingSubRows(8, 8), 0U);
  EXPECT_EQ(model::RingSubRows(20, 0), 0U);
  const ComponentRef r = Attention(8, 0.0, false, "neox", "pre");
  auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value());
  const std::array<std::uint64_t, 2> cells{20, 20};
  const auto formats = AttentionFormats(Encoding::kF32);
  const auto build = [&](planner::Segment s) {
    return BuildComponent(*in, {.segments = {s}}, formats, cells);
  };
  EXPECT_TRUE(build(Seg(0, 14, 10, 32, 1)));
  EXPECT_TRUE(build(Seg(0, 40, 10, 64, 1)));
  planner::Segment spans = Seg(0, 14, 10, 32, 1);
  spans.spans = true;
  EXPECT_TRUE(build(spans));
  // A segment within its sub-segment rows keeps one attention.
  spans.rows = 12;
  EXPECT_TRUE(build(spans));
}

// The truth of a window: a row sees the positions of its window whatever
// the ring's cells. The scalar reference over a 20-cell ring (sub-segments
// past 12 rows) gives the outputs it gives over 128 cells, which never
// wrap, for chunks wider than the ring, at depths past it.
TEST(ComponentsTest, RingSubSegmentsSeeTheSameWindowAsAnUnwrappedCache) {
  const ComponentRef r = Attention(8, 0.0, false, "neox", "pre");
  auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value());
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  const std::vector<std::vector<RefSegment>> steps{
      {{.rows = 30, .past = 0, .read_cells = 32, .outputs = 30}},
      {{.rows = 1, .past = 30, .read_cells = 32, .outputs = 1}},
      {{.rows = 27, .past = 31, .read_cells = 64, .outputs = 27}},
      {{.rows = 14, .past = 58, .read_cells = 96, .outputs = 14}},
      {{.rows = 1, .past = 72, .read_cells = 96, .outputs = 1}},
  };
  const auto run = [&](std::uint64_t capacity) {
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    RefIO io{.instance = &*in};
    io.weights.resize(in->def->roles.size());
    for (const RoleShape& s : *shapes) {
      io.weights[s.role].resize(s.ne[0] * s.ne[1]);
      for (float& x : io.weights[s.role])
        x = s.ne[1] == 1 ? 1.0F + (0.25F * u(rng)) : 0.3F * u(rng);
    }
    io.state_cells = {capacity, capacity};
    std::vector<std::vector<double>> state{std::vector<double>(capacity * 64),
                                           std::vector<double>(capacity * 64)};
    std::vector<double> out;
    for (const auto& step : steps) {
      io.segments = step;
      io.state = {state};
      io.stream.resize(kWidth * step[0].rows);
      for (std::size_t i = 0; i < io.stream.size(); ++i)
        io.stream[i] = 0.5 * std::sin(static_cast<double>(i + (step[0].past * kWidth)) * 0.37);
      const auto done = in->def->reference(io);
      EXPECT_TRUE(done) << (done ? "" : done.error());
      state = io.state[0];
      out.insert(out.end(), io.stream.begin(), io.stream.end());
    }
    return out;
  };
  const std::vector<double> ring = run(20);
  const std::vector<double> whole = run(128);
  ASSERT_EQ(ring.size(), whole.size());
  for (std::size_t i = 0; i < ring.size(); ++i) ASSERT_NEAR(ring[i], whole[i], 1e-12) << i;
}

// The graph's sub-segments (sub-segment stores, held positions and masks)
// against the scalar reference, chunks wider than the ring at depths past
// it, two slots in one step.
TEST(ComponentsTest, RingSubSegmentsMatchTheReference) {
  const ComponentRef r = Attention(8, 50.0, false, "neox", "sandwich");
  auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value());
  const std::array<std::uint64_t, 2> cells{20, 20};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 30, 0, 32, 30), Seg(3, 5, 0, 32, 5)}}},
      {.shape = {.segments = {Seg(0, 1, 30, 32, 1), Seg(3, 1, 5, 32, 1)}}},
      {.shape = {.segments = {Seg(3, 27, 6, 64, 27), Seg(0, 14, 31, 64, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 45, 64, 1)}}},
  };
  for (const Encoding e : {Encoding::kF32, Encoding::kQ8_0}) {
    SCOPED_TRACE(static_cast<int>(e));
    Compare(*in, AttentionFormats(e), cells, steps, kOutputTolerance, kF16StateTolerance);
  }
}

TEST(ComponentsTest, AttentionStateOnlyStepsWriteTheSameState) {
  const ComponentRef r = Attention(8, 50.0, false, "neox", "sandwich");
  auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value());
  const std::array<std::uint64_t, 2> cells{20, 20};
  // No outputs: only K and V are stored; the following step reads them.
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 6, 0, 32, 0)}}},
      {.shape = {.segments = {Seg(0, 2, 6, 32, 2)}}},
  };
  Compare(*in, AttentionFormats(Encoding::kQ8_0), cells, steps, kOutputTolerance,
          kF16StateTolerance);
  auto state_only = BuildComponent(*in, steps[0].shape, AttentionFormats(Encoding::kQ8_0), cells);
  ASSERT_TRUE(state_only.has_value());
  EXPECT_FALSE(state_only->stream_out.valid());
  std::size_t attention = 0;
  for (const ir::Node& n : state_only->step.graph.nodes())
    attention += n.key.op == ir::Op::kAttention;
  EXPECT_EQ(attention, 0U);
  EXPECT_FALSE(state_only->weights[1].valid());  // no query product
}

TEST(ComponentsTest, FeedForwardNormEmbeddingAndHeadMatchTheirReferences) {
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}},
       .tokens = {4, 0, 19, 7, 3}},
  };
  for (const auto& [activation, placement, e] :
       {std::tuple{"gelu_tanh", "sandwich", Encoding::kQ8_0},
        std::tuple{"silu", "pre", Encoding::kF16}}) {
    auto in = MakeInstance(C("ffn.glu", {P("placement", N(placement)), P("eps", R(1e-6)),
                                         P("activation", N(activation)), P("hidden", I(96))}),
                           kFacts, Site::kLayer, 0, 2);
    ASSERT_TRUE(in.has_value()) << in.error();
    const std::vector<format::TensorFormat> f{Vector(kWidth), Matrix(e, kWidth, 96),
                                              Matrix(e, kWidth, 96), Matrix(e, 96, kWidth),
                                              Vector(kWidth)};
    Compare(*in, f, {}, rows, 1e-5);
  }
  auto norm = MakeInstance(C("norm.rms", {P("eps", R(1e-6))}), kFacts, Site::kFinalNorm, 0, 3);
  ASSERT_TRUE(norm.has_value());
  const std::vector<format::TensorFormat> nf{Vector(kWidth)};
  Compare(*norm, nf, {}, rows, 1e-5);
  auto emb = MakeInstance(C("embedding.token", {P("scale", R(std::sqrt(64.0)))}), kFacts,
                          Site::kEmbedding, 0, 0);
  ASSERT_TRUE(emb.has_value());
  const std::vector<format::TensorFormat> ef{Matrix(Encoding::kQ8_0, kWidth, 20)};
  Compare(*emb, ef, {}, rows, 1e-5);
  for (const std::optional<double> softcap :
       std::array<std::optional<double>, 2>{30.0, std::nullopt}) {
    StageFacts facts = kFacts;
    facts.softcap = softcap;
    auto head = MakeInstance(C("head.linear", {}), facts, Site::kOutput, 0, 4);
    ASSERT_TRUE(head.has_value());
    // The weight, a projection and (unused) a selected head's ids.
    const std::vector<format::TensorFormat> hf{Matrix(Encoding::kQ8_0, kWidth, 40),
                                               Matrix(Encoding::kQ8_0, kWidth, 32), Vector(1)};
    Compare(*head, hf, {}, rows, 1e-5);
    // Greedy: one output a segment, each row's highest logit.
    const std::vector<Step> greedy{
        {.shape = {.segments = {Seg(0, 3, 0, 256, 1, true), Seg(1, 2, 7, 256, 1, true)}}}};
    Compare(*head, hf, {}, greedy, 1e-5);
  }
}

// The F32 component normalizes channels independently for every pixel/owner.
TEST(ComponentsTest, ChannelNormMatchesScalarAcrossOwnersAndSourceEncodings) {
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3), Seg(1, 2, 7, 256, 2)}}},
      {.shape = {.segments = {Seg(1, 1, 9, 256, 1)}}},
  };
  for (const bool silu : {false, true}) {
    const auto component = C("norm.channel", {P("silu", ParamValue(silu))});
    auto in = MakeInstance(component, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    EXPECT_TRUE(in->def->row_local);
    EXPECT_EQ(in->def->state, nullptr);
    for (const auto encoding : {Encoding::kF32, Encoding::kBF16}) {
      const std::array formats{ir::Dense(encoding, ir::ShapeOf({kWidth}))};
      Compare(*in, formats, {}, rows, 1e-5);
    }
  }
}

TEST(ComponentsTest, AdaptiveNormAndGatedResidualComposeWithTheOriginalCarry) {
  const StageFacts facts{.width = 4, .context = 256};
  const auto norm_ref = C("norm.adaptive", {P("side", N("scale"))});
  const auto residual_ref = C("residual.gated", {P("side", N("gate"))});
  auto norm = MakeInstance(norm_ref, facts, Site::kLayer, 0, 1);
  auto residual = MakeInstance(residual_ref, facts, Site::kLayer, 0, 2);
  ASSERT_TRUE(norm.has_value()) << norm.error();
  ASSERT_TRUE(residual.has_value()) << residual.error();
  const planner::StepShape shape{.segments = {Seg(3, 2, 0, 256, 2), Seg(7, 1, 0, 256, 1)}};
  auto ng = BuildComponent(*norm, shape, {}, {}, {.side = 4});
  auto rg = BuildComponent(*residual, shape, {}, {}, {.carry = 4, .side = 4});
  ASSERT_TRUE(ng.has_value()) << ng.error();
  ASSERT_TRUE(rg.has_value()) << rg.error();
  EXPECT_EQ(ng->carry_out, ng->stream_in);
  EXPECT_TRUE(ng->step.state.empty());
  EXPECT_TRUE(rg->step.state.empty());
  for (const auto* graph : {&ng->step.graph, &rg->step.graph}) {
    EXPECT_EQ(
        std::ranges::count_if(
            graph->nodes(), [](const auto& n) { return n.key == ir::Primitive(ir::Op::kConvert); }),
        0);
  }
  const std::array input{0.F, 0.F, 0.F, 0.F, 2.F, 2.F, 2.F, 2.F, -3.F, 1.F, 2.F, 4.F};
  const std::array scales{0.F, 2.F, -1.F, .5F, -1.F, -1.F, -1.F, -1.F, 0.F, -1.F, 2.F, -.5F};
  const std::array gates{0.F, 1.F, -1.F, 20.F, -20.F, 0.F, .25F, -.25F, 1.F, -1.F, 0.F, 20.F};
  auto ne = ref::Executor::Create(ng->step.graph);
  ASSERT_TRUE(ne.has_value());
  ASSERT_TRUE(ne->BindValues(ng->stream_in, input));
  ASSERT_TRUE(ne->BindValues(ng->side_in, scales));
  ASSERT_TRUE(ne->Run());
  auto normalized = ne->Values(ng->stream_out);
  auto saved = ne->Values(ng->carry_out);
  ASSERT_TRUE(normalized.has_value());
  ASSERT_TRUE(saved.has_value());
  EXPECT_EQ(*saved, (std::vector<float>(input.begin(), input.end())));
  RefIO io{.instance = &*norm};
  io.segments = {{.rows = 2}, {.rows = 1}};
  io.stream.assign(input.begin(), input.end());
  io.side.assign(scales.begin(), scales.end());
  ASSERT_TRUE(norm->def->reference(io));
  EXPECT_LT(Gap(*normalized, io.stream), 1e-6);
  EXPECT_EQ(io.carry, (std::vector<double>(input.begin(), input.end())));
  // A nontrivial intervening branch consumes the normalized stream. The
  // residual must still read the original, not that stream or the branch.
  std::vector<float> branch(normalized->size());
  for (std::size_t i = 0; i < branch.size(); ++i) {
    branch[i] = 2.F * (*normalized)[i] + .5F;
    io.stream[i] = 2.0 * io.stream[i] + .5;
  }
  auto re = ref::Executor::Create(rg->step.graph);
  ASSERT_TRUE(re.has_value());
  ASSERT_TRUE(re->BindValues(rg->stream_in, branch));
  ASSERT_TRUE(re->BindValues(rg->carry_in, *saved));
  ASSERT_TRUE(re->BindValues(rg->side_in, gates));
  ASSERT_TRUE(re->Run());
  auto out = re->Values(rg->stream_out);
  ASSERT_TRUE(out.has_value());
  io.instance = &*residual;
  io.side.assign(gates.begin(), gates.end());
  ASSERT_TRUE(residual->def->reference(io));
  EXPECT_LT(Gap(*out, io.stream), 1e-6);
  EXPECT_EQ((*out)[0], input[0]);
  EXPECT_EQ((*out)[5], input[5]);
  EXPECT_EQ((*out)[10], input[10]);
  EXPECT_NEAR((*out)[3], .5F, 1e-6);
  EXPECT_NEAR((*out)[4], 1.5F, 1e-6);
}

TEST(ComponentsTest, AdaptiveBlocksRefuseMissingAndMismatchedOperands) {
  const StageFacts facts{.width = 4, .context = 256};
  const planner::StepShape shape{.segments = {Seg(0, 2, 0, 256, 2), Seg(1, 1, 0, 256, 1)}};
  for (const std::string kind : {"norm.adaptive", "residual.gated"}) {
    const auto component = C(kind, {P("side", N("condition"))});
    auto in = MakeInstance(component, facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value());
    EXPECT_FALSE(BuildComponent(*in, shape, {}, {}));
    EXPECT_FALSE(BuildComponent(*in, shape, {}, {}, {.carry = 4, .side = 1}));
    EXPECT_FALSE(BuildComponent(*in, shape, {}, {}, {.carry = 4, .side = 8}));
    EXPECT_FALSE(BuildComponent(*in, shape, {}, {}, {.carry = 4, .side = 4, .side_ids = true}));
    if (kind == "residual.gated") {
      EXPECT_FALSE(BuildComponent(*in, shape, {}, {}, {.side = 4}));
      EXPECT_FALSE(BuildComponent(*in, shape, {}, {}, {.carry = 1, .side = 4}));
    }
    EXPECT_FALSE(MakeInstance(C(kind, {}), facts, Site::kLayer, 0, 1));
    EXPECT_FALSE(MakeInstance(C(kind, {P("side", N(""))}), facts, Site::kLayer, 0, 1));
    EXPECT_FALSE(MakeInstance(component, {.width = 4, .streams = 2}, Site::kLayer, 0, 1));
    EXPECT_FALSE(MakeInstance(component, facts, Site::kFinalNorm, 0, 1));
    RefIO io{.instance = &*in};
    io.segments = {{.rows = 3}};
    io.stream.resize(12);
    io.carry.resize(12);
    io.side.resize(4);  // A single conditioning row must not silently broadcast.
    const auto before = io.stream;
    EXPECT_FALSE(in->def->reference(io));
    EXPECT_EQ(io.stream, before);
    io.side.resize(12);
    io.carry.resize(4);
    if (kind == "residual.gated") EXPECT_FALSE(in->def->reference(io));
  }
  EXPECT_FALSE(MakeInstance(C("norm.adaptive", {P("side", N("s")), P("eps", R(0))}), facts,
                            Site::kLayer, 0, 1));
}

TEST(ComponentsTest, AdaptiveBlocksValidateExactOwnerRowsBeforeEmission) {
  const StageFacts facts{.width = 4, .context = 256};
  for (const std::string kind : {"norm.adaptive", "residual.gated"}) {
    const auto component = C(kind, {P("side", N("s"))});
    auto in = MakeInstance(component, facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value());
    // Malformed side row count, malformed carry count, or a foreign owner.
    for (int mode = 0; mode < 3; ++mode) {
      if (kind == "norm.adaptive" && mode == 1) continue;
      ir::Builder b;
      StepContext ctx(b, {{.slot = 3, .rows = 2}, {.slot = 7, .first_row = 2, .rows = 1}}, false);
      const auto stream = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({4, 3})), "stream");
      const auto carry =
          b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({4, mode == 1 ? 1U : 3U})), "carry");
      if (mode == 2) b.SetOwner(0);
      const auto side =
          b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({4, mode == 0 ? 1U : 3U})), "side");
      b.SetJoined();
      Fragment f{.b = b,
                 .instance = *in,
                 .step = ctx,
                 .stream = stream,
                 .weight = {},
                 .state = {},
                 .carry = carry,
                 .side = [&](std::string_view) { return side; }};
      const auto nodes = b.node_count();
      const auto tensors = b.tensor_count();
      EXPECT_FALSE(in->def->emit(f));
      EXPECT_EQ(b.node_count(), nodes);
      EXPECT_EQ(b.tensor_count(), tensors);
    }
  }
}

TEST(ComponentsTest, ChannelNormUsesClampedL2AndF32Output) {
  const StageFacts facts{.width = 2, .context = 256};
  const auto component = C("norm.channel", {});
  auto in = MakeInstance(component, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const planner::StepShape shape{.segments = {Seg(0, 2, 0, 256, 2), Seg(1, 1, 0, 256, 1)}};
  const std::array formats{Vector(2)};
  auto graph = BuildComponent(*in, shape, formats, {});
  ASSERT_TRUE(graph.has_value()) << graph.error();
  EXPECT_TRUE(graph->step.state.empty());
  EXPECT_EQ(graph->step.graph.tensor(graph->stream_out).format.encoding, Encoding::kF32);
  EXPECT_EQ(
      std::ranges::count_if(graph->step.graph.nodes(),
                            [](const auto& n) { return n.key == ir::Primitive(ir::Op::kL2Norm); }),
      1);
  EXPECT_EQ(
      std::ranges::count_if(graph->step.graph.nodes(),
                            [](const auto& n) { return n.key == ir::Primitive(ir::Op::kConvert); }),
      0);
  auto exec = ref::Executor::Create(graph->step.graph);
  ASSERT_TRUE(exec.has_value()) << exec.error().detail;
  const std::array input{0.0F, 0.0F, 3e-14F, 4e-14F, 3.0F, 4.0F};
  const std::array gamma{2.0F, -1.0F};
  ASSERT_TRUE(exec->BindValues(graph->stream_in, input));
  ASSERT_TRUE(exec->BindValues(graph->weights[0], gamma));
  ASSERT_TRUE(exec->Run());
  auto out = exec->Values(graph->stream_out);
  ASSERT_TRUE(out.has_value());
  const double scale = static_cast<float>(std::sqrt(2.0));
  const std::array expected{0.0, 0.0, 0.06 * scale, -0.04 * scale, 1.2 * scale, -0.8 * scale};
  ASSERT_EQ(out->size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR((*out)[i], expected[i], 2e-7) << i;
  RefIO io{.instance = &*in};
  io.segments = {{.rows = 2}, {.rows = 1}};
  io.stream.assign(input.begin(), input.end());
  io.weights.resize(1);
  io.weights[0].assign(gamma.begin(), gamma.end());
  ASSERT_TRUE(in->def->reference(io));
  for (std::size_t i = 0; i < expected.size(); ++i)
    EXPECT_NEAR(io.stream[i], expected[i], 2e-7) << i;
  io.weights[0].pop_back();
  EXPECT_FALSE(in->def->reference(io));
}

TEST(ComponentsTest, ChannelNormRefusesInvalidParametersAndWeightShapes) {
  const StageFacts facts{.width = 2, .context = 256};
  EXPECT_FALSE(MakeInstance(C("norm.channel", {P("eps", R(0.0))}), facts, Site::kLayer, 0, 1));
  EXPECT_FALSE(MakeInstance(C("norm.channel", {P("eps", R(-1.0))}), facts, Site::kLayer, 0, 1));
  EXPECT_FALSE(MakeInstance(C("norm.channel", {P("silu", I(1))}), facts, Site::kLayer, 0, 1));
  const auto component = C("norm.channel", {});
  auto in = MakeInstance(component, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value());
  const planner::StepShape shape{.segments = {Seg(0, 1, 0, 256, 1)}};
  EXPECT_FALSE(BuildComponent(*in, shape, std::array{Vector(3)}, {}));
  const auto f16 = ir::Dense(Encoding::kF16, ir::ShapeOf({2}));
  const auto graph = BuildComponent(*in, shape, std::array{f16}, {});
  ASSERT_TRUE(graph) << graph.error();
  EXPECT_EQ(graph->step.graph.tensor(graph->weights.at(0)).format, f16);
  auto wide = facts;
  wide.width = kMaxStreamWidth + 1;
  EXPECT_FALSE(MakeInstance(C("norm.channel", {}), wide, Site::kLayer, 0, 1));
  wide = facts;
  wide.streams = 2;
  EXPECT_FALSE(MakeInstance(C("norm.channel", {}), wide, Site::kLayer, 0, 1));
}

TEST(ComponentsTest, YocoSuffixPreservesLogitsAndScores) {
  spec::Stage stage{.name = "target", .context = 256};
  stage.stream.width = 8;
  stage.embedding = C("embedding.token", {});
  stage.embedding->weights = {{.role = "table", .tensor = "tokens"}};
  stage.heads.output = C("head.linear", {});
  stage.heads.output->weights = {{.role = "weight", .tensor = "tokens"}};
  std::vector<spec::SourceTensor> tensors{
      {.name = "tokens", .format = Matrix(Encoding::kF32, 8, 16)}};
  // The V4.1 consumer stack with small widths and windows. The input to
  // layer 20 comes directly from the embedding in this fixture.
  stage.layers.resize(20);
  for (std::uint32_t l = 20; l < 40; ++l) {
    auto mqa = C("attention.mqa", {P("placement", N("pre")),
                                   P("eps", R(1e-6)),
                                   P("heads", I(2)),
                                   P("head_dim", I(4)),
                                   P("rope_dims", I(2)),
                                   P("q_rank", I(4)),
                                   P("o_rank", I(4)),
                                   P("o_groups", I(1)),
                                   P("window", I(4)),
                                   P("rope_base", R(10000)),
                                   P("ratio", I(1)),
                                   P("no_ape", true),
                                   P("indexer", true),
                                   P("indexer_hadamard", false),
                                   P("indexer_heads", I(2)),
                                   P("index_dim", I(4)),
                                   P("top_k", I(2)),
                                   P("kv_source_layer", I(20)),
                                   P("index_source_layer", I(l - l % 4)),
                                   P("candidate_source_layer", I(20)),
                                   P("candidate_topk_blocks", I(1)),
                                   P("candidate_block_size", I(4)),
                                   P("cache", N("ring"))});
    auto in = MakeInstance(mqa, {.width = 8, .context = 256, .streams = 1}, Site::kLayer, l, 0);
    ASSERT_TRUE(in) << in.error();
    auto roles = in->def->shapes(*in);
    ASSERT_TRUE(roles) << roles.error();
    for (const auto& r : *roles) {
      const std::string role(in->def->roles[r.role].name);
      const auto name = std::format("l{}.{}", l, role);
      tensors.push_back(
          {.name = name, .format = ir::Dense(Encoding::kF32, {.ne = r.ne, .rank = r.rank})});
      mqa.weights.push_back({.role = role, .tensor = name});
    }
    std::ranges::sort(mqa.weights, {}, &spec::WeightBinding::role);
    stage.layers.push_back({.components = {mqa}});
  }
  std::ranges::sort(tensors, {}, &spec::SourceTensor::name);
  spec::ModelSpec model_spec{.stages = {stage}};
  auto layout = StageLayoutUniform(model_spec, 0, 256, 96, kExtent);
  ASSERT_TRUE(layout) << layout.error();
  planner::StepShape shape{.segments = {Seg(0, 96, 0, 256, 2)}};
  using Cache = std::map<std::size_t, std::vector<float>>;
  Cache full_cache, exact_cache, approx_cache;
  auto run = [&](StepOptions options, std::vector<std::uint64_t> expected,
                 std::vector<float>& result, Cache& cache) {
    auto step = BuildStep(model_spec, 0, shape, {.tensors = tensors, .state = &*layout}, options);
    ASSERT_TRUE(step) << step.error();
    std::vector<std::uint64_t> widths;
    for (const auto& node : step->graph.nodes())
      if (node.key.op == ir::Op::kIndexScore || node.key.op == ir::Op::kRoundedIndexScore)
        widths.push_back(step->graph.tensor(node.src[0]).ne(2));
    EXPECT_EQ(widths, expected);
    auto exec = ref::Executor::Create(step->graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    std::mt19937 rng(1729);
    for (const auto& w : step->weights) {
      std::vector<float> values(ir::Elements(step->graph.tensor(w.tensor).shape()));
      for (float& x : values) x = std::uniform_real_distribution<float>(-0.5F, 0.5F)(rng);
      ASSERT_TRUE(exec->BindValues(w.tensor, values));
    }
    for (const auto& state : step->state) {
      auto& values = cache[state.item];
      values.resize(ir::Elements(step->graph.tensor(state.tensor).shape()));
      ASSERT_TRUE(exec->BindValues(state.tensor, values));
    }
    std::vector<std::int32_t> tokens(shape.segments.front().rows);
    for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>(i % 16);
    for (const auto& input : step->inputs) {
      auto values = InputValues(input, shape, tokens);
      ASSERT_TRUE(values) << values.error();
      ASSERT_TRUE(exec->BindInts(input.tensor, *values));
    }
    auto ran = exec->Run();
    ASSERT_TRUE(ran) << ran.error().detail;
    auto logits = exec->Values(step->logits);
    ASSERT_TRUE(logits);
    result = *logits;
    for (const auto& state : step->state) {
      auto values = exec->Values(state.tensor);
      ASSERT_TRUE(values);
      cache[state.item] = *values;
    }
    // At position 92 only cell 92 in the forced last block is visible.
    // Neither the next indexer nor consumers of its IDs may revive a second cell.
    if (!shape.segments.front().past && options.snapshot_boundary) {
      unsigned attention = 0;
      for (const auto& node : step->graph.nodes()) {
        if (node.key.op != ir::Op::kAttention || ++attention < 5) continue;
        const auto mask = node.src[3];
        const auto stride = step->graph.tensor(mask).ne(0);
        auto values = exec->Values(mask);
        ASSERT_TRUE(values);
        const auto bank = std::span(*values).subspan(93 * stride - 256, 256);
        EXPECT_EQ(bank[92], 0.0F);
        EXPECT_EQ(std::ranges::count(bank, 0.0F), 1);
      }
      EXPECT_EQ(attention, 20U);
    }
  };
  std::vector<float> full, exact, approx;
  run({.snapshot_boundary = true}, {96, 96, 96, 96, 96}, full, full_cache);
  run({}, {80, 65, 49, 33, 17}, exact, exact_cache);
  ASSERT_EQ(exact.size(), 32U);
  EXPECT_EQ(exact, full);
  run({.yoco_keep_rows = 4}, {4, 4, 4, 4, 4}, approx, approx_cache);
  EXPECT_EQ(approx.size(), full.size());
  Cache rounded_cache;
  std::vector<float> rounded;
  StepOptions rounded_options{.snapshot_boundary = true};
  rounded_options.rounded_index_mask = true;
  run(rounded_options, {96, 96, 96, 96, 96}, rounded, rounded_cache);
  shape.segments.front() = Seg(0, 96, 96, 256, 2);
  run({.snapshot_boundary = true}, {96, 96, 96, 96, 96}, full, full_cache);
  run({}, {80, 65, 49, 33, 17}, exact, exact_cache);
  EXPECT_EQ(exact, full);
  shape = {.phase = planner::Phase::kDecode, .segments = {Seg(0, 1, 192, 256, 1)}};
  run({.snapshot_boundary = true}, {1, 1, 1, 1, 1}, full, full_cache);
  run({}, {1, 1, 1, 1, 1}, exact, exact_cache);
  EXPECT_EQ(exact, full);
  shape = {.segments = {Seg(0, 96, 0, 256, 2)}};
  const planner::StepShape scored{.phase = planner::Phase::kScore,
                                  .segments = {Seg(0, 32, 0, 256, 32)}};
  auto scores = BuildStep(model_spec, 0, scored, {.tensors = tensors, .state = &*layout},
                          {.yoco_keep_rows = 4});
  ASSERT_TRUE(scores) << scores.error();
  EXPECT_EQ(scores->graph.tensor(scores->logits).ne(1), 32U);
  // A drafter's per-row tap forces the layer and all predecessors to run
  // at full width, even when the approximate cap was requested.
  model_spec.stages[0].taps.push_back({.name = "hidden", .layer = 39});
  spec::Stage draft{.name = "draft", .role = spec::StageRole::kDrafter, .context = 256};
  draft.stream.width = 8;
  draft.layers.resize(1);
  draft.embedding =
      C("embedding.mtp", {P("eps", R(1e-6)), P("tap", N("hidden")), P("joined", true)});
  draft.reads.push_back({.stage = "target", .name = "hidden"});
  model_spec.stages.push_back(draft);
  auto draft_layout = StageLayoutUniform(model_spec, 1, 256, 96, kExtent);
  ASSERT_TRUE(draft_layout) << draft_layout.error();
  const std::array<const model::StateLayoutDerived*, 2> layouts{&*layout, &*draft_layout};
  auto tapped =
      BuildStep(model_spec, 0, shape, {.tensors = tensors, .state = &*layout, .stages = layouts},
                {.yoco_keep_rows = 4});
  ASSERT_TRUE(tapped) << tapped.error();
  EXPECT_TRUE(std::ranges::any_of(tapped->state, &StepState::tap));
  for (const auto& node : tapped->graph.nodes()) {
    if (node.key.op == ir::Op::kIndexScore) EXPECT_EQ(tapped->graph.tensor(node.src[0]).ne(2), 96U);
  }
}

TEST(ComponentsTest, ChannelNormBuildsInACompleteStatelessSpec) {
  spec::Stage stage{.name = "target", .context = 256};
  stage.stream.width = 2;
  stage.embedding = C("embedding.token", {});
  stage.embedding->weights = {{.role = "table", .tensor = "tokens"}};
  stage.heads.final_norm = C("norm.channel", {});
  stage.heads.final_norm->weights = {{.role = "weight", .tensor = "gamma"}};
  stage.heads.output = C("head.linear", {});
  stage.heads.output->weights = {{.role = "weight", .tensor = "tokens"}};
  spec::ModelSpec model_spec{.stages = {stage}};
  std::vector<spec::SourceTensor> tensors{
      {.name = "gamma", .format = Vector(2)},
      {.name = "tokens", .format = Matrix(Encoding::kF32, 2, 4)},
  };
  const std::array<std::span<const spec::SourceTensor>, 1> tables{tensors};
  ASSERT_TRUE(ValidateSpec(model_spec, tables));
  const auto layout = StageLayoutUniform(model_spec, 0, 256, 3, kExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  EXPECT_TRUE(layout->items.empty());
  const planner::StepShape shape{.segments = {Seg(0, 2, 0, 256, 1), Seg(1, 1, 0, 256, 1)}};
  auto step = BuildStep(model_spec, 0, shape, {.tensors = tensors, .state = &*layout});
  ASSERT_TRUE(step.has_value()) << step.error();
  EXPECT_EQ(step->graph.tensor(step->logits).format.encoding, Encoding::kF32);
  EXPECT_EQ(step->graph.tensor(step->logits).shape().ne[1], 2U);
  EXPECT_TRUE(step->state.empty());
  const auto digest = model_spec.Digest();
  model_spec.stages[0].heads.final_norm->params = {P("silu", ParamValue(true))};
  EXPECT_NE(model_spec.Digest(), digest);
  ASSERT_TRUE(ValidateSpec(model_spec, tables));
  tensors[0].format = Vector(3);
  EXPECT_FALSE(ValidateSpec(model_spec, tables));
}

// RE-050: a head bounded at its tokenizer's vocabulary (StepOptions::
// vocabulary) never chooses a row past it, though a padding row wins the
// whole head, and its logits are still every row's: one owner's argmax
// reads its row's first logits where they lie, several owners' a copy of
// them.
TEST(ComponentsTest, AHeadBoundAtItsVocabularyNeverChoosesAPaddingRow) {
  constexpr std::uint64_t kRows = 8, kVocabulary = 5;
  constexpr std::int64_t kBest = 3, kPadding = 6;
  // Each row's logit for the stream [1, 0] every token embeds to.
  constexpr std::array<float, kRows> kLogits{0.5F, 1.0F, 1.5F, 4.0F, 2.0F, 0.25F, 8.0F, 0.75F};
  spec::Stage stage{.name = "target", .context = 256};
  stage.stream.width = 2;
  stage.embedding = C("embedding.token", {});
  stage.embedding->weights = {{.role = "table", .tensor = "embed"}};
  stage.heads.output = C("head.linear", {});
  stage.heads.output->weights = {{.role = "weight", .tensor = "head"}};
  spec::ModelSpec model_spec{.stages = {stage}};
  const std::vector<spec::SourceTensor> tensors{
      {.name = "embed", .format = Matrix(Encoding::kF32, 2, kRows)},
      {.name = "head", .format = Matrix(Encoding::kF32, 2, kRows)}};
  const std::array<std::span<const spec::SourceTensor>, 1> tables{tensors};
  ASSERT_TRUE(ValidateSpec(model_spec, tables));
  const auto layout = StageLayoutUniform(model_spec, 0, 256, 2, kExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  for (const std::uint64_t owners : {std::uint64_t{1}, std::uint64_t{2}}) {
    planner::StepShape shape{.segments = {Seg(0, 1, 0, 256, 1, true)}};
    if (owners == 2) shape.segments.push_back(Seg(1, 1, 0, 256, 1, true));
    const std::vector<std::int32_t> tokens{2, 7};
    for (const std::uint64_t vocabulary : {std::uint64_t{0}, kVocabulary}) {
      SCOPED_TRACE(std::format("{} owners, vocabulary {}", owners, vocabulary));
      auto step = BuildStep(model_spec, 0, shape, {.tensors = tensors, .state = &*layout},
                            {.vocabulary = vocabulary});
      ASSERT_TRUE(step.has_value()) << step.error();
      ASSERT_TRUE(step->logits.valid() && step->greedy.valid());
      EXPECT_EQ(step->graph.tensor(step->logits).shape().ne[0], kRows);
      // The choices read the head's rows in place, however many: no copy,
      // and a bounded argmax's rows a view at the logits' own row stride.
      const auto copies = std::ranges::count_if(
          step->graph.nodes(), [](const ir::Node& n) { return n.key.op == ir::Op::kCont; });
      EXPECT_EQ(copies, 0);
      const auto argmax = std::ranges::find_if(
          step->graph.nodes(), [](const ir::Node& n) { return n.key.op == ir::Op::kArgmax; });
      ASSERT_NE(argmax, step->graph.nodes().end());
      const ir::TensorDesc& choices = step->graph.tensor(argmax->src[0]);
      EXPECT_EQ(choices.shape().ne[0], vocabulary != 0 ? kVocabulary : kRows);
      EXPECT_EQ(choices.shape().ne[1], owners);
      EXPECT_EQ(choices.nb[1], kRows * sizeof(float));
      auto exec = ref::Executor::Create(step->graph);
      ASSERT_TRUE(exec.has_value()) << exec.error().detail;
      for (const StepWeight& sw : step->weights) {
        std::vector<float> rows(2 * kRows, 0.0F);
        const bool embed = sw.parts.front().first == "embed";
        for (std::uint64_t r = 0; r < kRows; ++r) rows[2 * r] = embed ? 1.0F : kLogits[r];
        ASSERT_TRUE(exec->BindValues(sw.tensor, rows));
      }
      for (const StepInput& in : step->inputs) {
        auto values = InputValues(in, shape, std::span(tokens).first(owners));
        ASSERT_TRUE(values.has_value()) << values.error();
        ASSERT_TRUE(exec->BindInts(in.tensor, *values));
      }
      auto ran = exec->Run();
      ASSERT_TRUE(ran.has_value()) << ran.error().detail;
      auto chosen = exec->Ints(step->greedy);
      ASSERT_TRUE(chosen.has_value());
      EXPECT_EQ(*chosen, (std::vector<std::int64_t>(owners, vocabulary != 0 ? kBest : kPadding)));
      auto logits = exec->Values(step->logits);
      ASSERT_TRUE(logits.has_value());
      ASSERT_EQ(logits->size(), owners * kRows);
      for (std::uint64_t o = 0; o < owners; ++o)
        for (std::uint64_t r = 0; r < kRows; ++r)
          EXPECT_FLOAT_EQ((*logits)[(o * kRows) + r], kLogits[r]) << o << " " << r;
    }
  }
}

// Alias-wide conversion is paid and validated before changing any component.
TEST(ComponentsTest, Q8CacheOverrideIsPaidAtomicAndChangesStateIdentity) {
  for (auto model_spec : {Gemma2Spec(), Gemma3Spec()}) {
    const auto original = model_spec;
    const auto old_digest = model_spec.Digest();
    ASSERT_TRUE(ApplyKvCacheEncoding(model_spec, Encoding::kF16, 0));
    EXPECT_EQ(model_spec.Digest(), old_digest);
    const auto bytes = KvCacheEncodingBytes(model_spec, Encoding::kQ8_0);
    ASSERT_TRUE(bytes) << bytes.error();
    ASSERT_GT(*bytes, 0U);
    EXPECT_FALSE(ApplyKvCacheEncoding(model_spec, Encoding::kQ8_0, *bytes - 1));
    EXPECT_EQ(model_spec.Digest(), old_digest);
    ASSERT_TRUE(ApplyKvCacheEncoding(model_spec, Encoding::kQ8_0, *bytes));
    const auto digest = model_spec.Digest();
    EXPECT_NE(digest, old_digest);
    const auto before = StageLayoutUniform(original, 0, 4096, 128, kExtent);
    const auto after = StageLayoutUniform(model_spec, 0, 4096, 128, kExtent);
    ASSERT_TRUE(before) << before.error();
    ASSERT_TRUE(after) << after.error();
    ASSERT_EQ(before->items.size(), after->items.size());
    for (std::size_t i = 0; i < after->items.size(); ++i) {
      const auto& a = after->items[i];
      const auto& b = before->items[i];
      EXPECT_EQ(a.contract.encoding, Encoding::kQ8_0);
      EXPECT_EQ(a.contract.cell_bytes * 64, b.contract.cell_bytes * 34);
      EXPECT_EQ(a.cells, b.cells);
      EXPECT_EQ(a.bytes, a.cells * a.contract.cell_bytes);
      EXPECT_EQ(a.offset % kExtent, 0U);
    }
    EXPECT_NE(model::KeptLayoutId(old_digest, std::span(&*before, 1)),
              model::KeptLayoutId(digest, std::span(&*after, 1)));
    EXPECT_FALSE(ApplyKvCacheEncoding(model_spec, Encoding::kF16, 0));
    EXPECT_EQ(model_spec.Digest(), digest);
  }
  auto unsupported = Gemma2Spec();
  for (auto& component : unsupported.stages[0].layers.back().components) {
    if (component.kind != "attention.dense") continue;
    for (auto& p : component.params)
      if (p.name == "key_dim" || p.name == "value_dim") p.value = I(512);
  }
  const auto digest = unsupported.Digest();
  const auto bytes = KvCacheEncodingBytes(unsupported, Encoding::kQ8_0);
  ASSERT_TRUE(bytes);
  EXPECT_FALSE(ApplyKvCacheEncoding(unsupported, Encoding::kQ8_0, *bytes));
  EXPECT_EQ(unsupported.Digest(), digest);  // late refusal did not rewrite earlier layers
  unsupported.stages[0].layers.back().components.front().kind = "attention.mqa";
  const auto specialized = unsupported.Digest();
  EXPECT_FALSE(ApplyKvCacheEncoding(unsupported, Encoding::kQ8_0, *bytes));
  EXPECT_EQ(unsupported.Digest(), specialized);
}

TEST(ComponentsTest, Q8CacheReferenceUsesBlockStateAcrossRingAndOwners) {
  for (const std::int64_t dim : {64, 128}) {
    SCOPED_TRACE(dim);
    auto component = Attention(8, 0.0, false, "neox", "pre");
    for (auto& p : component.params) {
      if (p.name == "key_dim" || p.name == "value_dim" || p.name == "rope_dims") p.value = I(dim);
      if (p.name == "rope_scale") p.value = R(1e-30);
    }
    component.params.push_back(P("kv_encoding", N("q8_0")));
    component.params.push_back(P("qkv_bias", true));
    std::ranges::sort(component.params, {}, &Param::name);
    const auto instance = MakeInstance(component, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(instance) << instance.error();
    const auto d = static_cast<std::uint64_t>(dim);
    auto formats = AttentionFormats(Encoding::kF32);
    formats[1] = Matrix(Encoding::kF32, kWidth, 4 * d);
    formats[2] = formats[3] = Matrix(Encoding::kF32, kWidth, 2 * d);
    formats[4] = Matrix(Encoding::kF32, 4 * d, kWidth);
    formats.push_back(Vector(4 * d));
    formats.push_back(Vector(2 * d));
    formats.push_back(Vector(2 * d));
    const std::array<std::uint64_t, 2> cells{20, 20};
    // Exact nonzero bias-driven blocks isolate encode/store/read and ring
    // geometry from projection-rounding differences between the two references.
    Compare(*instance, formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance,
            {{1, {0.0F, 0.0F}},
             {2, {0.0F, 0.0F}},
             {3, {0.0F, 0.0F}},
             {9, {0.125F, 0.0F}},
             {10, {0.25F, 0.0F}},
             {11, {0.5F, 0.0F}}});
  }
}

TEST(ComponentsTest, AttentionQkvBiasEmitsConsecutiveQkvMatMuls) {
  auto component = Attention(0, 0.0, false, "neox", "pre");
  component.params.push_back(P("qkv_bias", true));
  std::ranges::sort(component.params, {}, &Param::name);
  const auto instance = MakeInstance(component, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(instance) << instance.error();
  auto formats = AttentionFormats(Encoding::kF32);
  formats.push_back(Vector(formats[1].shape.ne[1]));
  formats.push_back(Vector(formats[2].shape.ne[1]));
  formats.push_back(Vector(formats[3].shape.ne[1]));
  const std::array<std::uint64_t, 2> cells{32, 32};
  const auto built = BuildComponent(*instance, AttentionSteps(32)[0].shape, formats, cells);
  ASSERT_TRUE(built) << built.error();
  const auto& graph = built->step.graph;
  std::vector<std::uint32_t> qkv_matmuls;
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i) {
    const auto& node = graph.node(ir::NodeId{i});
    if (node.key == ir::Primitive(ir::Op::kMatMul)) {
      qkv_matmuls.push_back(i);
      if (qkv_matmuls.size() == 3) break;
    }
  }
  ASSERT_EQ(qkv_matmuls.size(), 3U);
  // Q, V, K MatMuls must have no intervening bias Add or output readers
  // (only lazy Weight nodes) so sibling product patterns
  // (trellis_sibling_products, affine_sibling_products) can fuse all three.
  const auto q_out = graph.node(ir::NodeId{qkv_matmuls[0]}).out[0];
  const auto v_out = graph.node(ir::NodeId{qkv_matmuls[1]}).out[0];
  for (std::uint32_t i = qkv_matmuls[0] + 1U; i < qkv_matmuls[2]; ++i) {
    if (i == qkv_matmuls[1]) continue;
    const auto& between = graph.node(ir::NodeId{i});
    EXPECT_NE(between.key, ir::Primitive(ir::Op::kAdd));
    for (const auto s : between.sources()) {
      EXPECT_NE(s, q_out);
      EXPECT_NE(s, v_out);
    }
  }
  // All three MatMuls share the same normalized input tensor.
  const auto x = graph.node(ir::NodeId{qkv_matmuls[0]}).src[1];
  EXPECT_EQ(graph.node(ir::NodeId{qkv_matmuls[1]}).src[1], x);
  EXPECT_EQ(graph.node(ir::NodeId{qkv_matmuls[2]}).src[1], x);

  // F16 Q/K/V weights keep each bias Add immediately after its MatMul (no
  // intervening computed op) so float_mul_mat_add still fuses every bias.
  auto f16_formats = AttentionFormats(Encoding::kF16);
  f16_formats.push_back(Vector(f16_formats[1].shape.ne[1]));
  f16_formats.push_back(Vector(f16_formats[2].shape.ne[1]));
  f16_formats.push_back(Vector(f16_formats[3].shape.ne[1]));
  const auto f16_built = BuildComponent(*instance, AttentionSteps(32)[0].shape, f16_formats, cells);
  ASSERT_TRUE(f16_built) << f16_built.error();
  const auto& f16_graph = f16_built->step.graph;
  std::size_t f16_qkv_adjacent = 0;
  for (std::uint32_t i = 0; i < f16_graph.nodes().size() && f16_qkv_adjacent < 3U; ++i) {
    const auto& node = f16_graph.node(ir::NodeId{i});
    if (node.key != ir::Primitive(ir::Op::kMatMul)) continue;
    const auto out = node.out[0];
    bool found_add = false;
    for (std::uint32_t j = i + 1U; j < f16_graph.nodes().size(); ++j) {
      const auto& after = f16_graph.node(ir::NodeId{j});
      if (after.key == ir::Primitive(ir::Op::kAdd) && after.src[0] == out) {
        found_add = true;
        break;
      }
      EXPECT_TRUE(after.key.op == ir::Op::kInput || after.key.op == ir::Op::kWeight ||
                  after.key.op == ir::Op::kState);
    }
    EXPECT_TRUE(found_add);
    ++f16_qkv_adjacent;
  }
  EXPECT_EQ(f16_qkv_adjacent, 3U);
}

TEST(ComponentsTest, Q8CacheViewsPreserveWholeHeadBlocksAndRefuseUnsupportedGeometry) {
  for (const std::int64_t dim : {64, 128, 256}) {
    auto component = Attention(0, 0.0, false, "neox", "pre");
    for (auto& p : component.params)
      if (p.name == "key_dim" || p.name == "value_dim" || p.name == "rope_dims") p.value = I(dim);
    component.params.push_back(P("kv_encoding", N("q8_0")));
    std::ranges::sort(component.params, {}, &Param::name);
    auto instance = MakeInstance(component, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(instance) << instance.error();
    auto formats = AttentionFormats(Encoding::kF16);
    const auto d = static_cast<std::uint64_t>(dim);
    formats[1] = Matrix(Encoding::kF16, kWidth, 4 * d);
    formats[2] = Matrix(Encoding::kF16, kWidth, 2 * d);
    formats[3] = formats[2];
    formats[4] = Matrix(Encoding::kF16, 4 * d, kWidth);
    const std::array<std::uint64_t, 2> cells{256, 256};
    const auto graph = BuildComponent(*instance, AttentionSteps(256)[0].shape, formats, cells);
    ASSERT_TRUE(graph) << graph.error();
    std::size_t stores = 0, attention = 0;
    for (const auto& node : graph->step.graph.nodes()) {
      if (node.key.op == ir::Op::kCacheStore) {
        ++stores;
        EXPECT_EQ(graph->step.graph.tensor(node.src[1]).format.encoding, Encoding::kF32);
      }
      if (node.key.op != ir::Op::kAttention) continue;
      ++attention;
      for (const auto input : {node.src[1], node.src[2]}) {
        const auto& tensor = graph->step.graph.tensor(input);
        EXPECT_EQ(tensor.format.encoding, Encoding::kQ8_0);
        EXPECT_EQ(tensor.nb[0], 34U);
        EXPECT_EQ(tensor.nb[1], 2 * d / 32 * 34);  // complete cell
        EXPECT_EQ(tensor.nb[2], d / 32 * 34);      // one KV head
      }
    }
    EXPECT_EQ(stores, 4U);
    EXPECT_EQ(attention, 2U);
    RefIO reference{.instance = &*instance};
    EXPECT_FALSE(instance->def->reference(reference));  // no codec, before any state mutation
    auto explicit_scores = component;
    explicit_scores.params.push_back(P("explicit_scores", true));
    std::ranges::sort(explicit_scores.params, {}, &Param::name);
    EXPECT_FALSE(MakeInstance(explicit_scores, kFacts, Site::kLayer, 0, 1));
    auto borrowed = component;
    borrowed.kind = "attention.borrowed";
    EXPECT_FALSE(MakeInstance(borrowed, kFacts, Site::kLayer, 0, 1));
    if (dim == 64) {
      auto capped = component;
      for (auto& p : capped.params)
        if (p.name == "softcap") p.value = R(50.0);
      EXPECT_FALSE(MakeInstance(capped, kFacts, Site::kLayer, 0, 1));
    }
    for (auto& p : component.params)
      if (p.name == "value_dim") p.value = I(dim == 64 ? 256 : 512);
    EXPECT_FALSE(MakeInstance(component, kFacts, Site::kLayer, 0, 1));
  }
}

// ---------------------------------------------------------------- the step

TEST(ComponentsTest, HeadReferencesHonorTheCallsGreedyNanPolicy) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::array<std::vector<float>, 3> values{std::vector<float>{nan, 1, 3, 3},
                                                 std::vector<float>{nan, nan, nan, nan},
                                                 std::vector<float>{1, 3, 3, 2}};
  const std::array<std::int64_t, 4> ids{11, 21, 31, 41};
  for (bool selected : {false, true}) {
    for (bool native : {false, true}) {
      auto in = MakeInstance(C("head.linear", {P("native_argmax", ParamValue(native)),
                                               P("selected", ParamValue(selected))}),
                             {.width = 1, .context = 8}, Site::kOutput, 0, 0);
      ASSERT_TRUE(in.has_value());
      std::vector<format::TensorFormat> formats(in->def->roles.size(), Vector(1));
      formats[0] = Matrix(Encoding::kF32, 1, 4);
      formats[2] = ir::Dense(Encoding::kI32, ir::ShapeOf({1, 4}));
      for (planner::Phase phase :
           {planner::Phase::kDecode, planner::Phase::kVerify, planner::Phase::kDraft}) {
        const planner::StepShape shape{.phase = phase, .segments = {Seg(0, 1, 0, 1, 1, true)}};
        const bool ignore = native && phase != planner::Phase::kDecode;
        for (std::size_t fixture = 0; fixture < values.size(); ++fixture) {
          SCOPED_TRACE(std::format("selected {} native {} phase {} fixture {}", selected, native,
                                   static_cast<int>(phase), fixture));
          auto graph = BuildComponent(*in, shape, formats, {});
          ASSERT_TRUE(graph.has_value()) << graph.error();
          auto exec = ref::Executor::Create(graph->step.graph);
          ASSERT_TRUE(exec.has_value());
          ASSERT_TRUE(exec->BindValues(graph->weights[0], values[fixture]));
          if (selected) ASSERT_TRUE(exec->BindInts(graph->weights[2], ids));
          for (const StepInput& input : graph->step.inputs) {
            if (input.kind == InputKind::kStream) {
              const std::array<float, 1> stream{1};
              ASSERT_TRUE(exec->BindValues(input.tensor, stream));
            } else {
              const auto staged = InputValues(input, shape, {});
              ASSERT_TRUE(staged.has_value());
              ASSERT_TRUE(exec->BindInts(input.tensor, *staged));
            }
          }
          ASSERT_TRUE(exec->Run());
          RefIO io{.instance = &*in};
          io.segments = {{.rows = 1, .outputs = 1}};
          io.stream = {1};
          io.weights.resize(in->def->roles.size());
          io.weights[0] = values[fixture];
          if (selected) io.weights[2].assign(ids.begin(), ids.end());
          io.greedy = true;
          io.greedy_nan = ignore ? ir::ArgmaxNan::kIgnore : ir::ArgmaxNan::kFirstColumn;
          ASSERT_TRUE(in->def->reference(io));
          const std::size_t best = fixture == 0 ? (ignore ? 2 : 0) : fixture == 1 ? 0 : 1;
          const std::int64_t expected = selected ? ids[best] : static_cast<std::int64_t>(best);
          ASSERT_EQ(io.tokens_out.size(), 1U);
          EXPECT_EQ(io.tokens_out[0], expected);
          const auto tokens = exec->Ints(graph->step.greedy);
          ASSERT_TRUE(tokens.has_value());
          EXPECT_EQ(*tokens, (std::vector<std::int64_t>{expected}));
        }
      }
    }
  }
}

std::size_t Count(const ir::Graph& g, ir::Op op) {
  return static_cast<std::size_t>(
      std::ranges::count_if(g.nodes(), [op](const ir::Node& n) { return n.key.op == op; }));
}

// A framework input has its own declared owner, but may be requested
// while a component emits either joined or per-owner computation.
TEST(ComponentsTest, LazyFrameworkInputsPreserveCallerContextOnMissAndHit) {
  for (const bool joined : {false, true}) {
    ir::Builder b;
    StepContext ctx(b, {{.slot = 0, .rows = 8}, {.slot = 1, .first_row = 8, .rows = 8}}, false);
    ctx.SetComponent(7);
    b.SetComponent(7);
    if (joined)
      b.SetJoined();
    else
      b.SetOwner(1);
    const auto context = b.context();
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({8, 16})));
    const CellKey ring{.capacity = 8, .ring = true, .recent = true};
    std::array<ir::TensorId, 2> reads{}, phases{}, outputs{};
    for (std::size_t i = 0; i < 2; ++i) {
      // Cold HostInput used to reset this owner's following computation;
      // its cache hit did not. CompressorPhasesInput has a joined input declaration.
      reads[i] =
          ctx.HostInput({.def = &CompressorPoolReadsInput(), .ratio = 4, .overlap = true}, 1, ring);
      EXPECT_EQ(b.context(), context);
      phases[i] = ctx.HostInput({.def = &CompressorPhasesInput(), .ratio = 4});
      EXPECT_EQ(b.context(), context);
      outputs[i] = b.Scale(x, 2.0F);
      b.Output(outputs[i]);
    }
    EXPECT_EQ(reads[0], reads[1]);
    EXPECT_EQ(phases[0], phases[1]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    EXPECT_EQ(graph->tensor(reads[0]).segment, 1);
    EXPECT_EQ(graph->tensor(phases[0]).segment, ir::kJoinedSegment);
    EXPECT_EQ(graph->node(graph->producer(reads[0])).component, kFrameworkComponent);
    for (const auto output : outputs) {
      const auto& node = graph->node(graph->producer(output));
      EXPECT_EQ(node.component, context.component);
      EXPECT_EQ(node.batch, context.batch);
      EXPECT_EQ(graph->tensor(output).segment, context.segment);
    }
  }
}

TEST(ComponentsTest, AheadAndExactMasksAreIndependentForFrozenAndOwnedCells) {
  ir::Builder b;
  StepContext ctx(b, {{.slot = 0, .rows = 3, .past = 7, .read_cells = 16}}, false);
  std::vector<StepContext::MaskKey> declarations;
  for (bool frozen : {false, true}) {
    for (bool ahead : {false, true}) {
      for (bool exact : {false, true}) {
        declarations.push_back({.cells = {.capacity = 32, .frozen = frozen},
                                .window = 4,
                                .ahead = ahead,
                                .exact = exact});
      }
    }
  }
  ASSERT_TRUE(ctx.DeclareMasks(declarations));
  std::vector<ir::TensorId> masks;
  for (const auto& key : declarations) {
    const auto mask = ctx.Mask(0, key.cells, key.window, key.ahead, key.exact);
    ASSERT_TRUE(mask.has_value()) << mask.error();
    EXPECT_EQ(b.tensor(*mask).ne(1), key.exact ? 3U : kMaskRowAlign);
    masks.push_back(*mask);
  }
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  std::ranges::sort(masks);
  EXPECT_EQ(std::ranges::unique(masks).begin(), masks.end());
  for (std::size_t i = 0; i < declarations.size(); ++i) {
    const auto mask =
        ctx.Mask(0, declarations[i].cells, 4, declarations[i].ahead, declarations[i].exact);
    const auto params = g->node(g->producer(*mask)).Params<ir::MaskParams>();
    EXPECT_EQ(params.kind, declarations[i].ahead ? ir::MaskKind::kAhead : ir::MaskKind::kWindow);
    EXPECT_EQ(params.exact_rows, declarations[i].exact);
  }
}

TEST(ComponentsTest, DeclaredCommitRootsBoundEachOwnerBeforeSaveMetadataGrows) {
  spec::ModelSpec model;
  model.stages.emplace_back();
  model.stages.front().layers.emplace_back();
  auto& refs = model.stages.front().layers.front().components;
  refs.push_back({.kind = "attention.gdn"});
  refs.push_back({.kind = "residual.ple"});
  auto bound = CommitSaveBound(model, 4);
  ASSERT_TRUE(bound);
  EXPECT_EQ(*bound, 20U);
  EXPECT_FALSE(CommitSaveBound(model, 0));
  EXPECT_FALSE(CommitSaveBound(model, UINT32_MAX));
  refs.push_back({.kind = "absent.component"});
  EXPECT_FALSE(CommitSaveBound(model, 4));

  ir::Builder b;
  StepContext ctx(b, {{.slot = 0, .rows = 1}}, false);
  const Instance saver{.def = Find("residual.ple", 1), .params = {}, .stage = {}, .index = 2};
  const auto value = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({8, 1})));
  ctx.Save(saver, "one", value);
  EXPECT_FALSE(b.error());
  ctx.Save(saver, "unpaid", value);
  ASSERT_TRUE(b.error());
  EXPECT_EQ(b.error()->error, ir::GraphError::kBounds);
  EXPECT_EQ(ctx.TakeSaves().size(), 1U);
}

TEST(ComponentsTest, SeparateOwnerSavesShareOneComponentDeclaration) {
  ir::Builder b;
  StepContext ctx(b, {{.slot = 0, .rows = 1}, {.slot = 1, .first_row = 1, .rows = 1}}, false);
  const Instance first{.def = Find("residual.ple", 1), .params = {}, .stage = {}, .index = 2};
  const Instance second{.def = Find("residual.ple", 1), .params = {}, .stage = {}, .index = 3};
  const auto value = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({8, 1})));
  ctx.Save(first, "owner0", value, 0);
  ctx.Save(first, "owner1", value, 1);
  ctx.Save(second, "other-component", value, 0);
  ASSERT_FALSE(b.error());
  ctx.Save(first, "third-root", value, 0);
  ASSERT_TRUE(b.error());
  EXPECT_EQ(ctx.TakeSaves().size(), 3U);
}

TEST(ComponentsTest, SaveIndicesStayLiveUntilTheLoweringsStores) {
  ir::Builder b;
  StepContext ctx(b, {{.slot = 0, .rows = 3}, {.slot = 1, .first_row = 3, .rows = 2}}, false);
  const Instance saver{
      .def = Find("residual.ple", 1), .params = {}, .stage = {}, .layer = 1, .index = 2};
  const auto joined = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({8, 5})));
  const auto own = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({8, 3})));
  ctx.Save(saver, "joined", joined);
  ctx.Save(saver, "own", own, 0);
  const auto saves = ctx.TakeSaves();
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  ASSERT_EQ(saves.size(), 2U);
  for (const auto& save : saves) EXPECT_TRUE(std::ranges::contains(g->keep(), save.rows));
}

TEST(ComponentsTest, HeadPrefixesRefuseRowsPastTheirWeightAndMarkovPrefixes) {
  auto head = MakeInstance(C("head.linear", {P("rows", I(41))}), kFacts, Site::kOutput, 0, 4);
  ASSERT_TRUE(head.has_value());
  const std::vector<format::TensorFormat> formats{Matrix(Encoding::kF32, kWidth, 40), Vector(1),
                                                  Vector(1), Vector(1), Vector(1)};
  EXPECT_FALSE(BuildComponent(*head, {.segments = {Seg(0, 3, 0, 256, 1)}}, formats, {}));
  EXPECT_FALSE(MakeInstance(C("head.linear", {P("gather", ParamValue(false)),
                                              P("markov", ParamValue(true)), P("rows", I(20))}),
                            kFacts, Site::kOutput, 0, 4));
}

TEST(ComponentsTest, BuildStepMakesTheGemmaStepsFromTheirSpecs) {
  struct Model {
    spec::ModelSpec spec;
    spec::Source source;
    std::uint32_t layers;
    std::uint32_t resources;
  };
  for (const Model& m : {Model{Gemma2Spec(), test_support::Gemma2Source(), 26, 288},
                         Model{Gemma3Spec(), test_support::Gemma3Source(), 34, 444}}) {
    SCOPED_TRACE(m.source.architecture);
    const auto layout = StageLayoutUniform(m.spec, 0, 8192, 16, kExtent);
    ASSERT_TRUE(layout.has_value());
    const Bindings bindings{.tensors = m.source.tensors, .state = &*layout};
    // Two owners (3 rows after 4351 positions, 1 row after 7).
    const planner::StepShape two{.segments = {Seg(3, 3, 4351, 4608, 1), Seg(1, 1, 7, 256, 1)}};
    auto step = BuildStep(m.spec, 0, two, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
    auto indexed_policy = BuildStep(m.spec, 0, two, bindings, {.rounded_index_mask = true});
    ASSERT_TRUE(indexed_policy) << indexed_policy.error();
    EXPECT_EQ(indexed_policy->graph.Digest(), step->graph.Digest());
    const ir::Graph& g = step->graph;
    EXPECT_EQ(Count(g, ir::Op::kAttention), m.layers * 2);
    EXPECT_EQ(Count(g, ir::Op::kCacheStore), m.layers * 4);
    EXPECT_EQ(Count(g, ir::Op::kMaskBuild), 4U);  // causal and window, per owner
    EXPECT_EQ(Count(g, ir::Op::kGlu), m.layers);
    // One extra logical leaf preserves the tied head's semantic ownership;
    // both leaves still name the same physical artifact part.
    EXPECT_EQ(step->weights.size(), m.resources + 1);
    auto instances = InstancesOf(m.spec, 0);
    ASSERT_TRUE(instances) << instances.error();
    ASSERT_TRUE(instances->embedding);
    ASSERT_TRUE(instances->output);
    std::vector<const StepWeight*> tied;
    std::set<ir::WeightRef> refs;
    for (const auto& weight : step->weights) {
      // Two owners repeatedly access each role, but create only one leaf.
      EXPECT_TRUE(refs.insert(weight.ref).second);
      const auto* binding = std::get_if<ir::WeightRef>(&g.tensor(weight.tensor).binding);
      ASSERT_NE(binding, nullptr);
      EXPECT_EQ(*binding, weight.ref);
      if (weight.parts.front().first == "token_embd.weight") tied.push_back(&weight);
    }
    ASSERT_EQ(tied.size(), 2U);
    EXPECT_NE(tied[0]->tensor, tied[1]->tensor);
    EXPECT_EQ(tied[0]->parts, tied[1]->parts);
    EXPECT_EQ(g.tensor(tied[0]->tensor).format, g.tensor(tied[1]->tensor).format);
    EXPECT_EQ(tied[0]->ref.component, instances->embedding->index);
    EXPECT_EQ(tied[1]->ref.component, instances->output->index);
    EXPECT_EQ(tied[0]->ref.role, RoleIndex(*instances->embedding->def, "table"));
    EXPECT_EQ(tied[1]->ref.role, RoleIndex(*instances->output->def, "weight"));
    EXPECT_EQ(step->state.size(), std::size_t{m.layers} * 2 * 2);
    ASSERT_TRUE(step->logits.valid());
    EXPECT_EQ(g.tensor(step->logits).ne(1), 2U);
    EXPECT_FALSE(step->greedy.valid());
    // State-only: the last layer stores its K and V and nothing reads them.
    const planner::StepShape cut{.segments = {Seg(0, 16, 0, 256, 0)}};
    auto state_only = BuildStep(m.spec, 0, cut, bindings);
    ASSERT_TRUE(state_only.has_value()) << state_only.error();
    EXPECT_EQ(Count(state_only->graph, ir::Op::kAttention), m.layers - 1);
    EXPECT_EQ(Count(state_only->graph, ir::Op::kCacheStore), m.layers * 2);
    EXPECT_EQ(Count(state_only->graph, ir::Op::kGlu), m.layers - 1);
    EXPECT_FALSE(state_only->logits.valid());
    // Greedy owners.
    const planner::StepShape greedy{
        .segments = {Seg(0, 1, 9, 256, 1, true), Seg(1, 1, 3, 256, 1, true)}};
    auto picked = BuildStep(m.spec, 0, greedy, bindings);
    ASSERT_TRUE(picked.has_value()) << picked.error();
    ASSERT_TRUE(picked->greedy.valid());
    EXPECT_EQ(picked->graph.tensor(picked->greedy).ne(0), 2U);
    // Mixed head consumers share the same logits; only the owner asking for
    // device tokens reads Argmax. Lowering must preserve the individual ports.
    auto mixed = BuildStep(
        m.spec, 0, {.segments = {Seg(0, 1, 9, 256, 1, true), Seg(1, 1, 3, 256, 1)}}, bindings);
    ASSERT_TRUE(mixed) << mixed.error();
    ASSERT_TRUE(mixed->logits.valid());
    ASSERT_TRUE(mixed->greedy.valid());
    EXPECT_EQ(mixed->graph.tensor(mixed->logits).ne(1), 2U);
    EXPECT_EQ(mixed->graph.tensor(mixed->greedy).ne(0), 2U);
    // Refusals: reads that miss the rows or a stage mismatch.
    EXPECT_FALSE(BuildStep(m.spec, 0, {.segments = {Seg(0, 4, 300, 256, 1)}}, bindings));
    EXPECT_FALSE(BuildStep(m.spec, 0, {.stage = 1, .segments = {Seg(0, 1, 0, 256, 1)}}, bindings));
    EXPECT_FALSE(BuildStep(m.spec, 0, two, {.tensors = m.source.tensors, .state = nullptr}));
  }
}

// A Gemma family's step inputs for owners at their pasts, against the
// closed forms: positions, the cells a store writes, and each host mask.
struct GemmaOwner {
  std::uint8_t slot;
  std::uint32_t rows, past;
};
void ExpectGemmaCellsAndHostMasks(const spec::ModelSpec& spec, const spec::Source& source,
                                  std::uint32_t window, std::uint32_t context,
                                  std::uint32_t max_rows, std::span<const GemmaOwner> owners) {
  const auto layout = StageLayoutUniform(spec, 0, context, max_rows, kExtent);
  ASSERT_TRUE(layout.has_value());
  const auto global_cells = static_cast<std::uint32_t>(PadUp(context, 256));
  const auto local_cells =
      static_cast<std::uint32_t>(PadUp(std::min<std::uint64_t>(context, window + max_rows), 256));
  const auto read_cells = [](std::uint32_t end, std::uint32_t cells) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(cells, PadUp(end, 256)));
  };
  std::size_t total = 0;
  for (const GemmaOwner& o : owners) total += o.rows;
  std::vector<std::int32_t> tokens(total, 5);
  planner::StepShape shape;
  std::vector<std::int32_t> positions;
  for (const GemmaOwner& o : owners) {
    const std::uint32_t end = o.past + o.rows;
    shape.segments.push_back(
        Seg(o.slot, o.rows, o.past,
            std::max(read_cells(end, global_cells), read_cells(end, local_cells)), 1));
    for (std::uint32_t i = 0; i < o.rows; ++i) {
      positions.push_back(static_cast<std::int32_t>(o.past + i));
    }
  }
  auto step = BuildStep(spec, 0, shape, {.tensors = source.tensors, .state = &*layout});
  ASSERT_TRUE(step.has_value()) << step.error();
  std::size_t checked = 0;
  for (const StepInput& input : step->inputs) {
    auto values = InputValues(input, shape, tokens);
    ASSERT_TRUE(values.has_value()) << values.error();
    if (input.kind == InputKind::kPositions) {
      EXPECT_TRUE(std::ranges::equal(*values, positions));
      ++checked;
    }
    if (input.kind == InputKind::kStoreCells) {
      // A global cache stores a position in its own cell, a ring in the
      // position modulo its cells.
      const GemmaOwner& o = owners[input.segment];
      const bool ring = input.cells.ring;
      ASSERT_EQ(values->size(), o.rows);
      for (std::uint32_t i = 0; i < o.rows; ++i) {
        const std::int64_t pos = o.past + i;
        EXPECT_EQ((*values)[i], ring ? pos % local_cells : pos) << i;
      }
      ++checked;
    }
    if (input.kind == InputKind::kCellPositions) {
      // The host mask, row by row, from the cells' positions and the mask's
      // definition (ir/op.h kMaskBuild), against its closed form: a global
      // cell is visible when it holds a position up to the row's, a ring's
      // when the latest position it holds after the segment is within the
      // window of the row's.
      const GemmaOwner& o = owners[input.segment];
      const bool ring = input.cells.ring;
      const std::uint64_t end = o.past + o.rows;
      const std::uint64_t width =
          read_cells(static_cast<std::uint32_t>(end), ring ? local_cells : global_cells);
      ASSERT_EQ(values->size(), width);
      for (std::uint32_t i = 0; i < o.rows; ++i) {
        const std::int64_t pos = o.past + i;
        for (std::uint64_t c = 0; c < width; ++c) {
          const std::int64_t held = (*values)[c];
          bool seen = held >= 0 && held <= pos;
          if (ring) seen = seen && pos - held < window;
          bool want = c <= static_cast<std::uint64_t>(pos);
          if (ring) {
            const std::uint64_t latest =
                c + (c < end ? ((end - 1 - c) / local_cells) * local_cells : 0);
            want = c < end && static_cast<std::int64_t>(latest) <= pos &&
                   pos - static_cast<std::int64_t>(latest) < window;
          }
          ASSERT_EQ(seen, want) << i << " " << c;
        }
      }
      ++checked;
    }
  }
  EXPECT_EQ(checked, 1U + 2U * owners.size() + 2U * owners.size());
}

TEST(ComponentsTest, InputValuesGiveTheGemmaCellsAndHostMasks) {
  // Two owners, one wrapping its ring (4608 local cells).
  const std::array<GemmaOwner, 2> owners{GemmaOwner{2, 400, 4500}, GemmaOwner{0, 3, 9}};
  ExpectGemmaCellsAndHostMasks(Gemma2Spec(), test_support::Gemma2Source(), fam::Gemma2_2B().window,
                               8192, 512, owners);
}

// Gemma 4's, with its 1,024-cell window: the owner at 1,500 wraps a ring of
// 1,536 cells (pad(1,024 + 512, 256)) with 400 rows.
TEST(ComponentsTest, InputValuesGiveGemma4CellsAndHostMasks) {
  const std::array<GemmaOwner, 2> owners{GemmaOwner{2, 400, 1500}, GemmaOwner{0, 3, 9}};
  for (const std::uint32_t size : {26U, 31U}) {
    SCOPED_TRACE(size);
    ExpectGemmaCellsAndHostMasks(Gemma4Spec(size), test_support::Gemma4Source(size),
                                 (size == 26 ? fam::Gemma4_26BA4B() : fam::Gemma4_31B()).window,
                                 8192, 512, owners);
  }
}

// ------------------------------------------------------------------ Gemma 4

format::TensorFormat Matrix3(Encoding e, std::uint64_t k, std::uint64_t n, std::uint64_t m) {
  format::TensorFormat f = ir::Dense(e, ir::ShapeOf({k, n, m}));
  if (format::Info(e).quantized) f.layout = format::Layout::kGgmlBlocks;
  return f;
}

ComponentRef Gemma4Attention(std::string kind, std::int64_t window, bool tie, bool freqs) {
  std::vector<Param> p{P("placement", N("sandwich")),
                       P("eps", R(1e-6)),
                       P("heads", I(4)),
                       P("kv_heads", I(2)),
                       P("key_dim", I(32)),
                       P("value_dim", I(32)),
                       P("scale", R(1.0)),
                       P("window", I(window)),
                       P("rotation", N("neox")),
                       P("rope_dims", I(32)),
                       P("rope_base", R(window == 0 ? 1e6 : 1e4)),
                       P("rope_scale", R(1.0)),
                       P("qk_norm", ParamValue(true)),
                       P("rope_freqs", ParamValue(freqs))};
  if (kind == "attention.dense") {
    p.push_back(P("kv_tie", ParamValue(tie)));
    p.push_back(P("v_norm", ParamValue(true)));
  } else {
    p.push_back(P("target_layer", I(3)));
  }
  return C(std::move(kind), std::move(p));
}

std::size_t CountIn(const ir::Graph& g, ir::Op op) {
  return static_cast<std::size_t>(
      std::ranges::count_if(g.nodes(), [op](const ir::Node& n) { return n.key.op == op; }));
}

// Gemma 4's attention: V tied to K's product and RMS-normed, queries
// unscaled, a global layer's proportional rotation (each pair's angle
// divided by its factor, 1 to 4 here), a local layer's ring.
TEST(ComponentsTest, Gemma4AttentionVariantsMatchTheirReference) {
  constexpr std::uint16_t kRopeFreqs = 8;
  for (const auto& [window, tie, freqs] :
       {std::tuple{std::int64_t{8}, false, false}, std::tuple{std::int64_t{0}, true, true},
        std::tuple{std::int64_t{0}, false, true}}) {
    SCOPED_TRACE(std::format("window {} tie {} freqs {}", window, tie, freqs));
    auto in = MakeInstance(Gemma4Attention("attention.dense", window, tie, freqs), kFacts,
                           Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const std::uint64_t cells = window != 0 ? 20 : 32;
    const std::array<std::uint64_t, 2> both{cells, cells};
    Compare(*in, AttentionFormats(Encoding::kQ8_0), both, AttentionSteps(32), kOutputTolerance,
            kF16StateTolerance, {{kRopeFreqs, {1.0F, 1.5F}}});
    // A tied layer has no V product, and no query scale node at scale 1.
    auto g =
        BuildComponent(*in, AttentionSteps(32)[0].shape, AttentionFormats(Encoding::kQ8_0), both);
    ASSERT_TRUE(g.has_value()) << g.error();
    EXPECT_EQ(CountIn(g->step.graph, ir::Op::kMatMul), tie ? 3U : 4U);
    EXPECT_EQ(CountIn(g->step.graph, ir::Op::kScale), 0U);
    EXPECT_EQ(g->weights[3].valid(), !tie);  // the V role
  }
  // A tied V of another width than K's is no instance.
  ComponentRef bad = Gemma4Attention("attention.dense", 0, true, false);
  for (Param& p : bad.params) {
    if (p.name == "value_dim") p.value = I(16);
  }
  EXPECT_FALSE(MakeInstance(bad, kFacts, Site::kLayer, 0, 1));
}

// The assistant's attention: queries over its target's cache, read frozen
// (only positions before each row's; nothing stored), a ring and a
// per-position cache, owners at their own positions.
TEST(ComponentsTest, BorrowedAttentionReadsItsTargetsCacheFrozen) {
  constexpr std::uint16_t kRopeFreqs = 8;
  for (const auto& [window, freqs] :
       {std::pair{std::int64_t{8}, false}, std::pair{std::int64_t{0}, true}}) {
    SCOPED_TRACE(std::format("window {}", window));
    auto in = MakeInstance(Gemma4Attention("attention.borrowed", window, false, freqs), kFacts,
                           Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const auto contract = in->def->state(*in);
    ASSERT_EQ(contract.tensors.size(), 2U);
    for (const auto& t : contract.tensors) {
      EXPECT_TRUE(t.borrowed_from_target);
      EXPECT_EQ(t.target_layer, 3U);
    }
    const std::uint64_t cells = window != 0 ? 20 : 64;
    const std::array<std::uint64_t, 2> both{cells, cells};
    // One query an owner, each at its own position; a ring read whole and
    // wrapped (past 30 in 20 cells).
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 1, 5, 32, 1), Seg(2, 1, 17, 32, 1)}}},
        {.shape = {.segments = {Seg(2, 1, 30, 64, 1)}}},
        {.shape = {.segments = {Seg(0, 1, 9, 32, 1)}}},
    };
    Compare(*in, AttentionFormats(Encoding::kQ8_0), both, steps, kOutputTolerance,
            kF16StateTolerance, {{kRopeFreqs, {1.0F, 1.5F}}}, /*random_state=*/true);
    auto g = BuildComponent(*in, steps[0].shape, AttentionFormats(Encoding::kQ8_0), both);
    ASSERT_TRUE(g.has_value()) << g.error();
    EXPECT_EQ(CountIn(g->step.graph, ir::Op::kCacheStore), 0U);
    EXPECT_EQ(CountIn(g->step.graph, ir::Op::kAttention), 2U);
    // Its masks see the positions before each row's: the frozen cells.
    std::size_t frozen = 0;
    for (const StepInput& input : g->step.inputs) {
      if (input.kind != InputKind::kCellPositions) continue;
      EXPECT_TRUE(input.cells.frozen);
      auto held = InputValues(input, steps[0].shape, {});
      ASSERT_TRUE(held.has_value());
      const std::uint32_t past = steps[0].shape.segments[input.segment].past;
      for (std::size_t c = 0; c < held->size(); ++c) {
        EXPECT_EQ((*held)[c] >= 0, c < past) << c;
      }
      ++frozen;
    }
    EXPECT_EQ(frozen, 2U);
  }
}

// A KV-shared layer (Gemma 4 E2B/E4B, kv_layer): queries only over an
// earlier layer's cache of its own stage, which that layer stored the
// step's rows into first, so unlike a borrowed read its masks see each
// row's own position; no K or V weights, nothing stored.
TEST(ComponentsTest, KvSharedAttentionReadsAnEarlierLayersCacheWithItsRows) {
  constexpr std::uint16_t kRopeFreqs = 8;
  for (const auto& [window, freqs] :
       {std::pair{std::int64_t{8}, false}, std::pair{std::int64_t{0}, true}}) {
    SCOPED_TRACE(std::format("window {}", window));
    ComponentRef ref = Gemma4Attention("attention.dense", window, false, freqs);
    std::erase_if(ref.params,
                  [](const Param& p) { return p.name == "kv_tie" || p.name == "v_norm"; });
    ref.params.push_back(P("kv_layer", I(0)));
    std::ranges::sort(ref.params, {}, &Param::name);
    auto in = MakeInstance(ref, kFacts, Site::kLayer, 2, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const auto contract = in->def->state(*in);
    ASSERT_EQ(contract.tensors.size(), 2U);
    for (const auto& t : contract.tensors) {
      EXPECT_TRUE(t.shared_in_stage);
      EXPECT_FALSE(t.borrowed_from_target);
      EXPECT_EQ(t.shared_layer, 0U);
    }
    const auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value());
    for (const RoleShape& r : *shapes) {
      EXPECT_NE(in->def->roles[r.role].name, "k");
      EXPECT_NE(in->def->roles[r.role].name, "v");
      EXPECT_NE(in->def->roles[r.role].name, "k_norm");
    }
    const std::uint64_t cells = window != 0 ? 20 : 64;
    const std::array<std::uint64_t, 2> both{cells, cells};
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 5, 0, 32, 5), Seg(2, 3, 17, 32, 3)}}},
        {.shape = {.segments = {Seg(2, 1, 30, 64, 1)}}},
        {.shape = {.segments = {Seg(0, 1, 9, 32, 1)}}},
    };
    Compare(*in, AttentionFormats(Encoding::kQ8_0), both, steps, kOutputTolerance,
            kF16StateTolerance, {{kRopeFreqs, {1.0F, 1.5F}}}, /*random_state=*/true);
    auto g = BuildComponent(*in, steps[0].shape, AttentionFormats(Encoding::kQ8_0), both);
    ASSERT_TRUE(g.has_value()) << g.error();
    EXPECT_EQ(CountIn(g->step.graph, ir::Op::kCacheStore), 0U);
    EXPECT_EQ(CountIn(g->step.graph, ir::Op::kMatMul), 2U);  // Q and the output
    // Its masks see each row's own position (the owner stored it).
    for (const StepInput& input : g->step.inputs) {
      if (input.kind != InputKind::kCellPositions) continue;
      EXPECT_FALSE(input.cells.frozen);
      auto held = InputValues(input, steps[0].shape, {});
      ASSERT_TRUE(held.has_value());
      const auto& seg = steps[0].shape.segments[input.segment];
      if (window == 0) {
        for (std::size_t c = 0; c < held->size(); ++c)
          EXPECT_EQ((*held)[c] >= 0, c < seg.past + seg.rows) << c;
      }
    }
    // A state-only step (no outputs) emits nothing.
    auto quiet = BuildComponent(*in, {.segments = {Seg(0, 4, 0, 32, 0)}},
                                AttentionFormats(Encoding::kQ8_0), both);
    ASSERT_TRUE(quiet.has_value()) << quiet.error();
    EXPECT_EQ(CountIn(quiet->step.graph, ir::Op::kAttention), 0U);
  }
  // Its owner must be before it.
  ComponentRef later = Gemma4Attention("attention.dense", 8, false, false);
  later.params.push_back(P("kv_layer", I(2)));
  std::ranges::sort(later.params, {}, &Param::name);
  EXPECT_FALSE(MakeInstance(later, kFacts, Site::kLayer, 2, 1));
}

TEST(ComponentsTest, Gemma4BlocksMatchTheirReferences) {
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3), Seg(1, 2, 7, 256, 2)}},
       .tokens = {4, 0, 19, 7, 3}},
  };
  auto scale = MakeInstance(C("scale.learned", {}), kFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(scale.has_value()) << scale.error();
  // A one-value role of rank 1, as an artifact describes it.
  format::TensorFormat one = Vector(1);
  one.shape.rank = 1;
  const std::vector<format::TensorFormat> sf{one};
  Compare(*scale, sf, {}, rows, 1e-6);
  // The assistant's input: its target's table rows (48 wide) beside a
  // feature, projected to the stream; its tap (target_writes) untouched.
  auto projected = MakeInstance(
      C("embedding.projected",
        {P("scale", R(std::sqrt(48.0))), P("feature", I(48)), P("tap", N("features"))}),
      kFacts, Site::kEmbedding, 0, 0);
  ASSERT_TRUE(projected.has_value()) << projected.error();
  const auto tap = projected->def->state(*projected);
  ASSERT_EQ(tap.tensors.size(), 1U);
  EXPECT_TRUE(tap.tensors[0].target_writes);
  EXPECT_EQ(tap.tensors[0].cells, model::CellRule::kPositionRing);
  EXPECT_EQ(tap.tensors[0].fixed_cells, 16U);
  EXPECT_EQ(tap.tensors[0].cell_bytes, 48U * 4);
  const std::vector<format::TensorFormat> pf{Matrix(Encoding::kQ8_0, 64, 20),
                                             Matrix(Encoding::kQ8_0, 96, kWidth)};
  // The table's rows are 64 wide in its format but 48 in its role: refused.
  const std::array<std::uint64_t, 1> tap_cells{16};
  EXPECT_FALSE(BuildComponent(*projected, rows[0].shape, pf, tap_cells));
  const std::vector<format::TensorFormat> pf48{Matrix(Encoding::kF16, 48, 20),
                                               Matrix(Encoding::kQ8_0, 96, kWidth)};
  Compare(*projected, pf48, tap_cells, rows, 1e-5);
  // A drafter's head: every row an output, and its rows projected to 48.
  auto head = MakeInstance(C("head.linear", {P("gather", ParamValue(false)), P("features", I(48))}),
                           kFacts, Site::kOutput, 0, 4);
  ASSERT_TRUE(head.has_value()) << head.error();
  const std::vector<format::TensorFormat> hf{Matrix(Encoding::kQ8_0, kWidth, 40),
                                             Matrix(Encoding::kQ8_0, kWidth, 48), Vector(1)};
  Compare(*head, hf, {}, rows, 1e-5);
  // Not every row an output: refused.
  EXPECT_FALSE(BuildComponent(*head, {.segments = {Seg(0, 3, 0, 256, 1)}}, hf, {}));
}

// ffn.moe's roles, in order (moe.cc's).
std::vector<format::TensorFormat> MoeFormats(Encoding e, bool stacked) {
  constexpr std::uint64_t kHidden = 64;
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 32;
  return {Vector(kWidth), Matrix(e, kWidth, kHidden), Matrix(e, kWidth, kHidden),
          Matrix(e, kHidden, kWidth), Vector(kWidth), Matrix(Encoding::kF32, kWidth, kExperts),
          Vector(kWidth), Vector(kWidth),
          Matrix3(e, kWidth, stacked ? 2 * kExpertHidden : kExpertHidden, kExperts),
          Matrix3(e, kWidth, kExpertHidden, kExperts), Matrix3(e, kWidth, kExpertHidden, kExperts),
          Matrix3(e, kExpertHidden, kWidth, kExperts), Vector(kExperts), Vector(kWidth),
          Vector(kWidth),
          // Qwen3.8's roles, unused here: each product's expert scales,
          // the shared expert's gate, router_bias, latent_in, latent_out.
          Vector(kExperts), Vector(kExperts), Vector(kExperts), Vector(kWidth), Vector(kExperts),
          Matrix(e, kWidth, kWidth), Matrix(e, kWidth, kWidth)};
}

ComponentRef Moe(bool stacked, bool scales, bool normalize) {
  return C("ffn.moe", {P("placement", N("parallel")), P("eps", R(1e-6)),
                       P("activation", N("gelu_tanh")), P("hidden", I(64)), P("experts", I(8)),
                       P("used", I(3)), P("expert_hidden", I(32)), P("router", N("softmax_topk")),
                       P("router_input", N("rms_scaled")), P("normalize", ParamValue(normalize)),
                       P("expert_scales", ParamValue(scales)), P("stacked", ParamValue(stacked))});
}

// The routed experts beside a dense GLU, its route and reduce shapes as
// parameters: stacked or separate gate-up arrays, with or without expert
// scales and renormalized weights.
TEST(ComponentsTest, MoeFragmentMatchesItsReference) {
  constexpr std::uint16_t kExpertScale = 12;
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  for (const auto& [stacked, scales, normalize, e] :
       {std::tuple{true, true, true, Encoding::kQ8_0},
        std::tuple{false, false, false, Encoding::kF32}}) {
    SCOPED_TRACE(std::format("stacked {} scales {} normalize {}", stacked, scales, normalize));
    auto in = MakeInstance(Moe(stacked, scales, normalize), kFacts, Site::kLayer, 0, 2);
    ASSERT_TRUE(in.has_value()) << in.error();
    Compare(*in, MoeFormats(e, stacked), {}, rows, 1e-4, 0.0, {{kExpertScale, {0.5F, 0.5F}}});
    auto g = BuildComponent(*in, rows[0].shape, MoeFormats(e, stacked), {});
    ASSERT_TRUE(g.has_value()) << g.error();
    const ir::Graph& graph = g->step.graph;
    EXPECT_EQ(CountIn(graph, ir::Op::kRoute), 1U);
    EXPECT_EQ(CountIn(graph, ir::Op::kExpertReduce), 1U);
    EXPECT_EQ(CountIn(graph, ir::Op::kMatMulId), stacked ? 2U : 3U);
    EXPECT_EQ(CountIn(graph, ir::Op::kGlu), 2U);
  }
  {
    ComponentRef sigmoid_moe = Moe(true, true, true);
    for (Param& p : sigmoid_moe.params) {
      if (p.name == "router") p.value = N("sigmoid_topk");
    }
    auto in = MakeInstance(sigmoid_moe, kFacts, Site::kLayer, 0, 2);
    ASSERT_TRUE(in.has_value()) << in.error();
    Compare(*in, MoeFormats(Encoding::kF32, true), {}, rows, 1e-4, 0.0,
            {{kExpertScale, {0.5F, 0.5F}}});
    auto g = BuildComponent(*in, rows[0].shape, MoeFormats(Encoding::kF32, true), {});
    ASSERT_TRUE(g.has_value()) << g.error();
    const ir::Graph& graph = g->step.graph;
    EXPECT_EQ(CountIn(graph, ir::Op::kRoute), 1U);
  }
  // More experts used than there are: no instance.
  ComponentRef bad = Moe(true, true, true);
  for (Param& p : bad.params) {
    if (p.name == "used") p.value = I(9);
  }
  EXPECT_FALSE(MakeInstance(bad, kFacts, Site::kLayer, 0, 2));
  // Split whole experts or each expert’s hidden columns.
  const ComponentDef& def = *Find("ffn.moe", 1);
  ASSERT_EQ(def.splits.size(), 2U);
  EXPECT_EQ(def.splits[0].kind, SplitKind::kExperts);
  EXPECT_EQ(def.splits[1].kind, SplitKind::kColumns);
  auto in = MakeInstance(Moe(true, true, true), kFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(in.has_value());
  EXPECT_EQ(def.splits[0].units(*in), 8U);
}

TEST(ComponentsTest, MoeSharedGateWidensOnlyItsSmallNativeParameter) {
  constexpr std::uint16_t kSharedGate = 18;
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  for (const auto encoding : {Encoding::kF32, Encoding::kBF16, Encoding::kF16}) {
    for (const bool parallel : {false, true}) {
      SCOPED_TRACE(std::format("encoding {} parallel {}", static_cast<int>(encoding), parallel));
      auto component = Moe(false, false, true);
      for (auto& param : component.params)
        if (param.name == "placement") param.value = N(parallel ? "parallel" : "none");
      component.params.push_back(P("shared_gate", ParamValue(true)));
      std::ranges::sort(component.params, {}, &Param::name);
      auto instance = MakeInstance(component, kFacts, Site::kLayer, 0, 2);
      ASSERT_TRUE(instance) << instance.error();
      auto formats = MoeFormats(Encoding::kF32, false);
      formats[kSharedGate].encoding = encoding;
      Compare(*instance, formats, {}, steps, 1e-4);
      auto built = BuildComponent(*instance, steps[0].shape, formats, {});
      ASSERT_TRUE(built) << built.error();
      const auto& graph = built->step.graph;
      const auto leaf = built->weights[kSharedGate];
      EXPECT_EQ(graph.tensor(leaf).format.encoding, encoding);
      const auto route = std::ranges::find_if(graph.nodes(), [](const auto& node) {
        return node.key == ir::Primitive(ir::Op::kRoute);
      });
      ASSERT_NE(route, graph.nodes().end());
      const auto route_id = graph.producer(route->out[0]);
      EXPECT_LT(graph.producer(leaf).v, route_id.v);
      std::size_t conversions = 0, consumers = 0;
      for (const auto& node : graph.nodes()) {
        if (node.key == ir::Primitive(ir::Op::kConvert) && node.src[0] == leaf) {
          ++conversions;
          EXPECT_EQ(graph.tensor(node.out[0]).format.encoding, Encoding::kF32);
          EXPECT_LT(graph.producer(node.out[0]).v, route_id.v)
              << "the anchored router must see the already materialized gate parameter";
        }
        if (node.key == ir::Primitive(ir::Op::kMul))
          for (const auto input : node.src)
            if (input == leaf) ++consumers;
      }
      EXPECT_EQ(conversions, encoding == Encoding::kF32 ? 0U : 1U);
      EXPECT_EQ(consumers, encoding == Encoding::kF32 ? 1U : 0U);
    }
  }
}

TEST(ComponentsTest, ParallelClampedMoeMatchesItsReferenceWithDistinctLimits) {
  auto component = Moe(false, false, true);
  for (auto& param : component.params)
    if (param.name == "activation") param.value = N("silu_clamp");
  component.params.push_back(P("limit", R(0.2)));
  component.params.push_back(P("shared_limit", R(0.05)));
  auto in = MakeInstance(component, kFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(in) << in.error();
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  Compare(*in, MoeFormats(Encoding::kF32, false), {}, rows, 1e-4);
  auto graph = BuildComponent(*in, rows[0].shape, MoeFormats(Encoding::kF32, false), {});
  ASSERT_TRUE(graph) << graph.error();
  std::vector<float> limits;
  for (const auto& node : graph->step.graph.nodes())
    if (node.key.op == ir::Op::kGlu) limits.push_back(node.Params<ir::GluParams>().limit);
  ASSERT_EQ(limits.size(), 2U);
  EXPECT_FLOAT_EQ(limits[0], 0.2F);
  EXPECT_FLOAT_EQ(limits[1], 0.05F);
}

ComponentRef MoePre(bool stacked, bool scales, bool normalize) {
  return C("ffn.moe", {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("gelu_tanh")),
                       P("hidden", I(0)), P("experts", I(8)), P("used", I(3)),
                       P("expert_hidden", I(32)), P("router", N("softmax_topk")),
                       P("router_input", N("rms_scaled")), P("normalize", ParamValue(normalize)),
                       P("expert_scales", ParamValue(scales)), P("stacked", ParamValue(stacked))});
}

TEST(ComponentsTest, MoePreFragmentMatchesItsReference) {
  constexpr std::uint16_t kExpertScale = 12;
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  auto in = MakeInstance(MoePre(true, true, true), kFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(in.has_value()) << in.error();
  Compare(*in, MoeFormats(Encoding::kF32, true), {}, rows, 1e-4, 0.0,
          {{kExpertScale, {0.5F, 0.5F}}});
  auto g = BuildComponent(*in, rows[0].shape, MoeFormats(Encoding::kF32, true), {});
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kAdd), 1U);
}

// Each piece alone, through the reference executor against its own
// reference: the router, the routed experts with their reduce, the GLU.
TEST(ComponentsTest, MoePiecesMatchTheirReferences) {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  constexpr std::uint64_t kRows = 5;
  constexpr std::uint64_t kHidden = 24;
  constexpr std::uint32_t kExperts = 6;
  const auto random = [&](std::size_t n, float lo, float span) {
    std::vector<float> v(n);
    for (float& x : v) x = lo + (span * u(rng));
    return v;
  };
  const auto f32 = [](std::initializer_list<std::uint64_t> ne) {
    return ir::Dense(Encoding::kF32, ir::ShapeOf(ne));
  };
  const std::vector<float> x = random(kWidth * kRows, 0.0F, 2.0F);
  const std::vector<double> xd(x.begin(), x.end());
  const std::vector<float> router = random(kWidth * kExperts, 0.0F, 0.5F);
  const std::vector<float> rscale = random(kWidth, 1.0F, 0.25F);
  const std::vector<float> gate_up = random(kWidth * 2 * kHidden * kExperts, 0.0F, 0.3F);
  const std::vector<float> down = random(kHidden * kWidth * kExperts, 0.0F, 0.3F);
  const std::vector<float> escale = random(kExperts, 1.0F, 0.5F);
  const moe::RouterParams rp{.experts = kExperts, .used = 2, .normalize = true, .eps = 1e-6F};
  const moe::ExpertParams ep{
      .width = kWidth, .hidden = kHidden, .stacked = true, .kind = ir::GluKind::kGeGluTanh};
  ir::Builder b;
  const ir::TensorId in = b.Input(f32({kWidth, kRows}), "x");
  const auto weight = [&](const format::TensorFormat& f, std::uint16_t role) {
    return b.Weight(f, {.stage = 0, .component = 1, .role = role, .layer = 0}, "w");
  };
  const ir::TensorId wr = weight(f32({kWidth, kExperts}), 0);
  const ir::TensorId ws = weight(f32({kWidth}), 1);
  const ir::TensorId wgu = weight(f32({kWidth, 2 * kHidden, kExperts}), 2);
  const ir::TensorId wd = weight(f32({kHidden, kWidth, kExperts}), 3);
  const ir::TensorId we = weight(f32({kExperts}), 4);
  const ir::TensorId wg = weight(f32({kWidth, kHidden}), 5);
  const ir::TensorId wu = weight(f32({kWidth, kHidden}), 6);
  const ir::TensorId wdd = weight(f32({kHidden, kWidth}), 7);
  const moe::Routed routed = moe::EmitRouter(b, in, wr, ws, rp);
  const ir::TensorId experts = moe::EmitExperts(b, in, routed, wgu, {}, wd, we, ep);
  const ir::TensorId glu = moe::EmitGlu(b, in, wg, wu, wdd, ir::GluKind::kSwiGlu);
  for (const ir::TensorId t : {routed.ids, routed.weights, experts, glu}) b.Output(t);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  auto exec = ref::Executor::Create(*graph);
  ASSERT_TRUE(exec.has_value()) << exec.error().detail;
  const std::vector<float> g = random(kWidth * kHidden, 0.0F, 0.3F);
  const std::vector<float> up = random(kWidth * kHidden, 0.0F, 0.3F);
  const std::vector<float> dd = random(kHidden * kWidth, 0.0F, 0.3F);
  for (const auto& [t, v] :
       std::vector<std::pair<ir::TensorId, const std::vector<float>*>>{{in, &x},
                                                                       {wr, &router},
                                                                       {ws, &rscale},
                                                                       {wgu, &gate_up},
                                                                       {wd, &down},
                                                                       {we, &escale},
                                                                       {wg, &g},
                                                                       {wu, &up},
                                                                       {wdd, &dd}}) {
    ASSERT_TRUE(exec->BindValues(t, *v));
  }
  ASSERT_TRUE(exec->Run());
  const moe::RoutedRef want = moe::RouterReference(xd, kWidth, router, rscale, rp);
  auto ids = exec->Ints(routed.ids);
  auto weights = exec->Values(routed.weights);
  ASSERT_TRUE(ids.has_value() && weights.has_value());
  ASSERT_EQ(ids->size(), want.ids.size());
  for (std::size_t i = 0; i < ids->size(); ++i)
    EXPECT_EQ((*ids)[i], static_cast<std::int64_t>(want.ids[i])) << i;
  EXPECT_LE(Gap(*weights, want.weights), 1e-6);
  auto got = exec->Values(experts);
  ASSERT_TRUE(got.has_value());
  EXPECT_LE(Gap(*got, moe::ExpertsReference(xd, want, gate_up, {}, down, escale, ep)), 1e-5);
  auto dense = exec->Values(glu);
  ASSERT_TRUE(dense.has_value());
  EXPECT_LE(Gap(*dense, moe::GluReference(xd, g, up, dd, kWidth, kHidden, ir::GluKind::kSwiGlu)),
            1e-5);
}

// fused.moe_experts' decomposition (the reference path of the CUTLASS
// experts) is the component's own graph over the same inputs: the routed
// experts of a stacked gate_up with per-expert scales (gate and up one
// tied vector), with and without input-scaled routing (the weights scale
// each slot's input, the reduce sums unweighted), plus a shared expert's
// product, gated by sigmoid(logit) or added as it is.
TEST(ComponentsTest, MoeExpertsFusionDecomposesAsTheComponentsExperts) {
  std::mt19937 rng(91);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  constexpr std::uint64_t kRows = 4;
  constexpr std::uint64_t kHidden = 16;
  constexpr std::uint32_t kExperts = 4;
  const auto random = [&](std::size_t n, float lo, float span) {
    std::vector<float> v(n);
    for (float& x : v) x = lo + (span * u(rng));
    return v;
  };
  const auto f32 = [](std::initializer_list<std::uint64_t> ne) {
    return ir::Dense(Encoding::kF32, ir::ShapeOf(ne));
  };
  for (const std::uint32_t used : {1U, 2U}) {
    for (const bool scale_input : {false, true}) {
      for (const bool gated : {false, true}) {
        SCOPED_TRACE(std::format("used {} scale_input {} gated {}", used, scale_input, gated));
        ir::Builder b;
        const ir::TensorId in = b.Input(f32({kWidth, kRows}), "x");
        const auto weight = [&](const format::TensorFormat& f, std::uint16_t role) {
          return b.Weight(f, {.stage = 0, .component = 1, .role = role, .layer = 0}, "w");
        };
        const ir::TensorId wr = weight(f32({kWidth, kExperts}), 0);
        const ir::TensorId wgu = weight(f32({kWidth, 2 * kHidden, kExperts}), 1);
        const ir::TensorId wd = weight(f32({kHidden, kWidth, kExperts}), 2);
        const ir::TensorId wgs = weight(f32({kExperts}), 3);  // gate's and up's
        const ir::TensorId wds = weight(f32({kExperts}), 4);
        const ir::TensorId wsh = weight(f32({kWidth, kWidth}), 5);
        const ir::TensorId wsg = weight(f32({kWidth}), 6);
        const moe::Routed routed = moe::EmitRouter(b, in, wr, {},
                                                   {.experts = kExperts,
                                                    .used = used,
                                                    .rms_input = false,
                                                    .kind = ir::RouteKind::kSigmoidTopK});
        const moe::ExpertParams ep{.width = kWidth,
                                   .hidden = kHidden,
                                   .stacked = true,
                                   .kind = ir::GluKind::kSwiGlu,
                                   .scale_expert_input = scale_input};
        const ir::TensorId reduced =
            moe::EmitExperts(b, in, routed, wgu, {}, wd, wds, ep, wgs, wgs);
        const ir::TensorId shared = b.MatMul(wsh, in);
        const ir::TensorId logit = gated ? b.SumRows(b.Mul(in, wsg)) : ir::TensorId{};
        const ir::TensorId hand =
            b.Add(reduced, gated ? b.Mul(shared, b.Unary(logit, ir::UnaryFn::kSigmoid)) : shared);
        const ir::MoeExpertsParams params{
            .glu = {.kind = ir::GluKind::kSwiGlu}, .hidden = kHidden, .scale_input = scale_input};
        const ir::TensorId fused = b.Fused(
            ir::FusedKind::kMoeExperts,
            std::array{wgu, wd, in, routed.ids, routed.weights, shared, logit, wgs, wgs, wds},
            params)[0];
        b.Output(hand);
        b.Output(fused);
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph.has_value()) << graph.error().detail;
        auto exec = ref::Executor::Create(*graph);
        ASSERT_TRUE(exec.has_value()) << exec.error().detail;
        const std::vector<float> x = random(kWidth * kRows, 0.0F, 2.0F);
        const std::vector<float> router = random(kWidth * kExperts, 0.0F, 0.5F);
        const std::vector<float> gate_up = random(kWidth * 2 * kHidden * kExperts, 0.0F, 0.3F);
        const std::vector<float> down = random(kHidden * kWidth * kExperts, 0.0F, 0.3F);
        const std::vector<float> gscale = random(kExperts, 1.0F, 0.5F);
        const std::vector<float> dscale = random(kExperts, 1.0F, 0.5F);
        const std::vector<float> sh = random(kWidth * kWidth, 0.0F, 0.2F);
        const std::vector<float> sg = random(kWidth, 0.0F, 0.2F);
        for (const auto& [t, v] :
             std::vector<std::pair<ir::TensorId, const std::vector<float>*>>{{in, &x},
                                                                             {wr, &router},
                                                                             {wgu, &gate_up},
                                                                             {wd, &down},
                                                                             {wgs, &gscale},
                                                                             {wds, &dscale},
                                                                             {wsh, &sh},
                                                                             {wsg, &sg}}) {
          ASSERT_TRUE(exec->BindValues(t, *v));
        }
        ASSERT_TRUE(exec->Run());
        auto want = exec->Values(hand);
        auto got = exec->Values(fused);
        ASSERT_TRUE(want.has_value() && got.has_value());
        const std::vector<double> want_d(want->begin(), want->end());
        EXPECT_LE(Gap(*got, want_d), 1e-6);
      }
    }
  }
}

spec::ModelSpec Gemma4Spec(std::uint32_t size) {
  const auto& p = size == 26 ? fam::Gemma4_26BA4B() : fam::Gemma4_31B();
  auto values = fam::Gemma4Values(p);
  EXPECT_TRUE(values.has_value());
  auto s =
      spec::Synthesize(spec::mappings::Gemma4Mapping(), test_support::Gemma4Source(size), *values);
  EXPECT_TRUE(s.has_value()) << s.error();
  return *s;
}

spec::ModelSpec Gemma4WithAssistant(std::uint32_t size) {
  const auto& p = size == 26 ? fam::Gemma4_26BA4B() : fam::Gemma4_31B();
  const auto& a = size == 26 ? fam::Gemma4Assistant26() : fam::Gemma4Assistant31();
  auto values = fam::Gemma4AssistantValues(a, p);
  EXPECT_TRUE(values.has_value()) << values.error();
  auto s = spec::ComposeDrafter(Gemma4Spec(size), spec::mappings::Gemma4Mapping(),
                                spec::mappings::Gemma4AssistantMapping(),
                                test_support::Gemma4AssistantSource(size), *values);
  EXPECT_TRUE(s.has_value()) << s.error();
  return *s;
}

TEST(ComponentsTest, Gemma4SpecsValidateAndLayTheGemma4State) {
  for (const std::uint32_t size : {26U, 31U}) {
    SCOPED_TRACE(size);
    const auto& p = size == 26 ? fam::Gemma4_26BA4B() : fam::Gemma4_31B();
    const spec::ModelSpec s = Gemma4Spec(size);
    const auto source = test_support::Gemma4Source(size);
    const auto valid = ValidateSpec(s, source.tensors);
    ASSERT_TRUE(valid.has_value()) << valid.error();
    for (const auto& [context, rows] : {std::pair{4096U, 16U}, {262144U, 512U}}) {
      // Gemma 4's state in closed form (the M3 layout, retired with its
      // runner): a K and a V tensor per layer at the layer's own head width
      // and KV heads, a global one a cell a position, a local one a ring of
      // pad(min(context, window + rows), 256) cells, each on its own extent.
      const auto global_cells = static_cast<std::uint32_t>(PadUp(context, 256));
      const auto local_cells =
          static_cast<std::uint32_t>(PadUp(std::min<std::uint64_t>(context, p.window + rows), 256));
      const auto got = StageLayoutUniform(s, 0, context, rows, kExtent);
      ASSERT_TRUE(got.has_value()) << got.error();
      ASSERT_EQ(got->items.size(), std::size_t{p.layers} * 2);
      std::uint64_t at = 0;
      for (std::uint32_t il = 0; il < p.layers; ++il) {
        for (std::uint32_t kv = 0; kv < 2; ++kv) {
          const auto& item = got->items[std::size_t{il} * 2 + kv];
          const auto cells = p.local(il) ? local_cells : global_cells;
          const auto bytes = std::uint64_t{p.head_dim(il)} * p.kv_heads(il) * cells * 2;
          EXPECT_EQ(item.layer, il);
          EXPECT_EQ(item.offset, at);
          EXPECT_EQ(item.cells, cells);
          EXPECT_EQ(item.bytes, bytes);
          at += PadUp(bytes, kExtent);
        }
      }
      EXPECT_EQ(got->bytes, at);
    }
    // Every layer's attention, feed-forward block and output scale.
    const auto layout = StageLayoutUniform(s, 0, 4096, 16, kExtent);
    ASSERT_TRUE(layout.has_value());
    const Bindings bindings{.tensors = source.tensors, .state = &*layout};
    const planner::StepShape two{.segments = {Seg(3, 3, 1500, 1792, 1), Seg(1, 1, 7, 256, 1)}};
    auto step = BuildStep(s, 0, two, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
    const ir::Graph& g = step->graph;
    EXPECT_EQ(CountIn(g, ir::Op::kAttention), p.layers * 2);
    EXPECT_EQ(CountIn(g, ir::Op::kCacheStore), p.layers * 4);
    EXPECT_EQ(CountIn(g, ir::Op::kRoute), p.experts != 0 ? p.layers : 0U);
    EXPECT_EQ(CountIn(g, ir::Op::kGlu), p.layers * (p.experts != 0 ? 2 : 1));
    // Global layers have separate semantic leaves for the same physical
    // factor table. Joined Q/K rotations cover both owners and reuse the layer binding.
    std::size_t factored = 0;
    for (const ir::Node& n : g.nodes()) {
      if (n.key.op == ir::Op::kRope && n.nsrc > 2 && n.src[2].valid()) ++factored;
    }
    EXPECT_EQ(factored, (p.layers / 6) * 2);
    const auto instances = InstancesOf(s, 0);
    ASSERT_TRUE(instances) << instances.error();
    std::vector<const StepWeight*> tables;
    for (const auto& weight : step->weights) {
      if (!weight.parts.empty() && weight.parts.front().first == "rope_freqs.weight")
        tables.push_back(&weight);
    }
    ASSERT_EQ(tables.size(), p.layers / 6);
    std::set<ir::TensorId> semantic_leaves;
    for (std::uint32_t layer = 0; layer < p.layers; ++layer) {
      if (p.local(layer)) continue;
      std::size_t bindings_in_layer = 0;
      for (const auto& instance : instances->layers[layer]) {
        const auto binding =
            std::ranges::find(instance.ref->weights, "rope_freqs", &spec::WeightBinding::role);
        if (binding == instance.ref->weights.end()) continue;
        ++bindings_in_layer;
        EXPECT_EQ(binding->tensor, "rope_freqs.weight");
        const auto role = RoleIndex(*instance.def, binding->role);
        ASSERT_TRUE(role);
        const ir::WeightRef expected{.stage = 0,
                                     .component = static_cast<std::uint16_t>(instance.index),
                                     .role = *role,
                                     .layer = layer};
        const auto found = std::ranges::find_if(
            tables, [&](const StepWeight* weight) { return weight->ref == expected; });
        ASSERT_NE(found, tables.end());
        const StepWeight& weight = **found;
        EXPECT_TRUE(semantic_leaves.insert(weight.tensor).second);
        EXPECT_EQ(weight.parts, tables.front()->parts);
        ASSERT_EQ(weight.parts.size(), 1U);
        EXPECT_EQ(weight.parts.front().second, format::PartRole::kData);
        EXPECT_EQ(g.tensor(weight.tensor).format, g.tensor(tables.front()->tensor).format);
        const auto* ref = std::get_if<ir::WeightRef>(&g.tensor(weight.tensor).binding);
        ASSERT_NE(ref, nullptr);
        EXPECT_EQ(*ref, expected);
        std::size_t rotations = 0;
        for (const auto& node : g.nodes()) {
          if (node.key.op != ir::Op::kRope || node.nsrc <= 2 || node.src[2] != weight.tensor)
            continue;
          EXPECT_EQ(node.component, instance.index);
          ++rotations;
          EXPECT_EQ(node.batch, ir::Batch::kJoined);
          const auto& output = g.tensor(node.out[0]);
          EXPECT_EQ(output.segment, ir::kJoinedSegment);
          EXPECT_EQ(output.format.shape.ne[2], two.segments[0].rows + two.segments[1].rows);
        }
        EXPECT_EQ(rotations, 2U);
      }
      EXPECT_EQ(bindings_in_layer, 1U);
    }
    EXPECT_EQ(semantic_leaves.size(), tables.size());
  }
}

// The assistant composed with its target: its reads link to its
// contracts, its step reads the target's cache frozen and its table, and
// the target's step writes the tap it reads.
TEST(ComponentsTest, Gemma4AssistantStageReadsItsTarget) {
  const spec::ModelSpec s = Gemma4WithAssistant(26);
  const auto& p = fam::Gemma4_26BA4B();
  const auto target = test_support::Gemma4Source(26);
  const auto assistant = test_support::Gemma4AssistantSource(26);
  const std::array<std::span<const BoundTensor>, 2> artifacts{target.tensors, assistant.tensors};
  const auto valid = ValidateSpec(s, artifacts);
  ASSERT_TRUE(valid.has_value()) << valid.error();
  ASSERT_EQ(s.stages.size(), 2U);
  EXPECT_EQ(s.stages[1].role, spec::StageRole::kDrafter);
  ASSERT_EQ(s.stages[0].taps.size(), 1U);
  EXPECT_EQ(s.stages[0].taps[0].point, spec::TapPoint::kPostFinalNorm);
  const auto target_layout = StageLayoutUniform(s, 0, 4096, 16, kExtent);
  const auto drafter_layout = StageLayoutUniform(s, 1, 4096, 16, kExtent);
  ASSERT_TRUE(target_layout.has_value() && drafter_layout.has_value());
  // Its own bytes are the tap's ring; its K and V are the target's last
  // local (28) and global (29) layers'.
  ASSERT_EQ(drafter_layout->items.size(), 1U);
  EXPECT_TRUE(drafter_layout->items[0].contract.target_writes);
  ASSERT_EQ(drafter_layout->borrowed.size(), 8U);
  for (const auto& b : drafter_layout->borrowed) {
    const auto* item = model::BorrowedItem(*target_layout, b);
    ASSERT_NE(item, nullptr);
    EXPECT_EQ(item->layer, b.layer == 3 ? 29U : 28U);
  }
  const std::array<const model::StateLayoutDerived*, 2> layouts{&*target_layout, &*drafter_layout};
  // The target's steps narrow after its last attention (its MoE block and
  // output scale are row-local); the drafter's head reads every row.
  const auto target_instances = InstancesOf(s, 0);
  const auto drafter_instances = InstancesOf(s, 1);
  ASSERT_TRUE(target_instances.has_value() && drafter_instances.has_value());
  EXPECT_EQ(NarrowPoint(*target_instances), (std::pair<std::size_t, std::size_t>{p.layers - 1, 0}));
  EXPECT_FALSE(NarrowPoint(*drafter_instances).has_value());
  // A draft step: one row an owner after its target's 300 and 1100
  // positions.
  const planner::StepShape draft{.stage = 1,
                                 .segments = {Seg(0, 1, 300, 512, 1), Seg(4, 1, 1100, 1280, 1)}};
  auto step = BuildStep(s, 1, draft,
                        {.tensors = assistant.tensors,
                         .state = &*drafter_layout,
                         .stages = layouts,
                         .artifacts = artifacts});
  ASSERT_TRUE(step.has_value()) << step.error();
  EXPECT_EQ(CountIn(step->graph, ir::Op::kCacheStore), 0U);
  auto indexed_policy = BuildStep(s, 1, draft,
                                  {.tensors = assistant.tensors,
                                   .state = &*drafter_layout,
                                   .stages = layouts,
                                   .artifacts = artifacts},
                                  {.rounded_index_mask = true});
  ASSERT_TRUE(indexed_policy) << indexed_policy.error();
  EXPECT_EQ(indexed_policy->graph.Digest(), step->graph.Digest());
  EXPECT_EQ(CountIn(step->graph, ir::Op::kAttention), 8U);
  ASSERT_TRUE(step->features.valid());
  EXPECT_EQ(step->graph.tensor(step->features).ne(0), p.width);
  EXPECT_TRUE(std::ranges::all_of(step->state, [](const StepState& st) { return st.borrowed; }));
  EXPECT_EQ(step->state.size(), 16U);
  // Its input rows are the target's table: the target's WeightRef.
  const auto table =
      std::ranges::find_if(step->weights, [](const StepWeight& w) { return w.ref.stage == 0; });
  ASSERT_NE(table, step->weights.end());
  EXPECT_EQ(table->parts.front().first, "token_embd.weight");
  EXPECT_EQ(table->ref.component, 0U);
  EXPECT_EQ(std::ranges::count_if(
                step->inputs, [](const StepInput& in) { return in.kind == InputKind::kFeatures; }),
            1);
  // The masks see the target's positions before each draft row's: today's
  // assistant masks (cells below the prefix; a ring's window).
  for (const StepInput& in : step->inputs) {
    if (in.kind != InputKind::kCellPositions) continue;
    auto held = InputValues(in, draft, {});
    ASSERT_TRUE(held.has_value());
    const std::uint32_t prefix = draft.segments[in.segment].past;
    for (std::uint64_t c = 0; c < held->size(); ++c) {
      bool visible = c < prefix;
      if (in.cells.ring && visible) {
        const auto h = c + ((prefix - 1 - c) / in.cells.capacity * in.cells.capacity);
        visible = prefix - h < p.window;
        EXPECT_EQ((*held)[c], static_cast<std::int64_t>(h));
      }
      EXPECT_EQ((*held)[c] >= 0, c < prefix) << c;
    }
  }
  // The target's step writes the tap into the drafter's ring at each output
  // row's position; without the drafter's layout it is refused.
  const planner::StepShape verify{.segments = {Seg(0, 4, 300, 512, 4), Seg(4, 1, 1100, 1280, 1)}};
  auto target_step = BuildStep(
      s, 0, verify, {.tensors = target.tensors, .state = &*target_layout, .stages = layouts});
  ASSERT_TRUE(target_step.has_value()) << target_step.error();
  std::size_t taps = 0;
  for (const StepState& st : target_step->state) {
    if (st.ref.stage != 1) continue;
    EXPECT_TRUE(st.tap);
    ++taps;
  }
  EXPECT_EQ(taps, 2U);
  for (const StepInput& in : target_step->inputs) {
    if (in.kind != InputKind::kOutputCells) continue;
    auto cells = InputValues(in, verify, std::vector<std::int32_t>(5, 1));
    ASSERT_TRUE(cells.has_value());
    const planner::Segment& seg = verify.segments[in.segment];
    ASSERT_EQ(cells->size(), seg.outputs);
    for (std::uint32_t i = 0; i < seg.outputs; ++i) {
      EXPECT_EQ((*cells)[i],
                static_cast<std::int64_t>((seg.past + seg.rows - seg.outputs + i) % 16));
    }
  }
  const std::array<const model::StateLayoutDerived*, 1> target_only{&*target_layout};
  EXPECT_FALSE(BuildStep(
      s, 0, verify, {.tensors = target.tensors, .state = &*target_layout, .stages = target_only}));
  // A state-only target step writes no tap.
  auto cut = BuildStep(s, 0, {.segments = {Seg(0, 16, 0, 256, 0)}},
                       {.tensors = target.tensors, .state = &*target_layout, .stages = layouts});
  ASSERT_TRUE(cut.has_value()) << cut.error();
  EXPECT_TRUE(std::ranges::none_of(cut->state, [](const StepState& st) { return st.tap; }));
  // A prefill chunk without outputs beside another owner's decode: only the
  // owner with an output row writes its tap.
  const planner::StepShape mixed{.segments = {Seg(0, 16, 0, 256, 0), Seg(4, 1, 1100, 1280, 1)}};
  auto joined = BuildStep(s, 0, mixed,
                          {.tensors = target.tensors, .state = &*target_layout, .stages = layouts});
  ASSERT_TRUE(joined.has_value()) << joined.error();
  std::vector<std::uint8_t> tapped;
  for (const StepState& st : joined->state) {
    if (st.tap) tapped.push_back(st.ref.segment);
  }
  EXPECT_EQ(tapped, std::vector<std::uint8_t>{1});
}

// A small target with a tap, and its drafter: the target's last attention
// narrows its step to the output rows (NarrowPoint), so the final norm's
// output the tap stores holds those rows only. Its head is the identity,
// so each output's logits are the final norm's row the tap must hold.
TEST(ComponentsTest, ANarrowedTargetStepTapsItsOutputRows) {
  constexpr std::uint64_t kW = 64;
  const auto w = [](std::string role, std::string tensor, std::string stage = {}) {
    return spec::WeightBinding{.role = std::move(role),
                               .tensor = std::move(tensor),
                               .part = format::PartRole::kData,
                               .experts = false,
                               .stage = std::move(stage)};
  };
  const auto ffn = [&](const std::string& prefix) {
    ComponentRef c = C("ffn.glu", {P("placement", N("pre")), P("eps", R(1e-6)),
                                   P("activation", N("gelu_tanh")), P("hidden", I(96))});
    c.weights = {w("down", prefix + "down"), w("gate", prefix + "gate"), w("norm", prefix + "norm"),
                 w("up", prefix + "up")};
    return c;
  };
  spec::ModelSpec s;
  spec::Stage target{.name = "target", .context = 4096};
  target.embedding = C("embedding.token", {P("scale", R(8.0))});
  target.embedding->weights = {w("table", "token_embd")};
  target.stream.width = kW;
  ComponentRef attention =
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(16)), P("value_dim", I(16)), P("scale", R(0.25)), P("softcap", R(0.0)),
         P("window", I(0)), P("rotation", N("neox")), P("rope_dims", I(16)),
         P("rope_base", R(10000.0)), P("rope_scale", R(1.0)), P("qk_norm", ParamValue(false))});
  attention.weights = {w("k", "attn_k"), w("norm", "attn_norm"), w("output", "attn_output"),
                       w("q", "attn_q"), w("v", "attn_v")};
  target.layers = {{.components = {attention, ffn("ffn_")}}};
  target.taps = {{.name = "features", .layer = 0, .point = spec::TapPoint::kPostFinalNorm}};
  target.heads.final_norm = C("norm.rms", {P("eps", R(1e-6))});
  target.heads.final_norm->weights = {w("weight", "output_norm")};
  target.heads.output = C("head.linear", {});
  target.heads.output->weights = {w("weight", "output")};
  spec::Stage drafter{.name = "assistant", .role = spec::StageRole::kDrafter, .artifact = 1};
  drafter.embedding = C("embedding.projected", {P("scale", R(8.0)), P("feature", I(kW)),
                                                P("tap", N("features")), P("tap_cells", I(16))});
  drafter.embedding->weights = {w("projection", "a.pre"), w("table", "token_embd", "target")};
  drafter.stream.width = kW;
  drafter.layers = {{.components = {ffn("a.ffn_")}}};
  drafter.heads.final_norm = C("norm.rms", {P("eps", R(1e-6))});
  drafter.heads.final_norm->weights = {w("weight", "a.output_norm")};
  drafter.heads.output = C("head.linear", {P("gather", ParamValue(false)), P("features", I(kW))});
  drafter.heads.output->weights = {w("projection", "a.post"), w("weight", "a.output")};
  drafter.reads = {{.stage = "target", .kind = spec::ReadKind::kTap, .name = "features"}};
  s.stages = {target, drafter};
  spec::Canonicalize(s);

  const auto dense = [](std::initializer_list<std::uint64_t> ne) {
    return ir::Dense(Encoding::kF32, ir::ShapeOf(ne));
  };
  const auto t = [&](std::string name, format::TensorFormat f) {
    return BoundTensor{.name = std::move(name), .format = f};
  };
  const std::vector<BoundTensor> mine{
      t("token_embd", dense({kW, 40})), t("attn_norm", dense({kW})),
      t("attn_q", dense({kW, 64})),     t("attn_k", dense({kW, 32})),
      t("attn_v", dense({kW, 32})),     t("attn_output", dense({64, kW})),
      t("ffn_norm", dense({kW})),       t("ffn_gate", dense({kW, 96})),
      t("ffn_up", dense({kW, 96})),     t("ffn_down", dense({96, kW})),
      t("output_norm", dense({kW})),    t("output", dense({kW, kW}))};
  const std::vector<BoundTensor> theirs{
      t("a.pre", dense({2 * kW, kW})),  t("a.ffn_norm", dense({kW})),
      t("a.ffn_gate", dense({kW, 96})), t("a.ffn_up", dense({kW, 96})),
      t("a.ffn_down", dense({96, kW})), t("a.output_norm", dense({kW})),
      t("a.output", dense({kW, 40})),   t("a.post", dense({kW, kW}))};
  const std::array<std::span<const BoundTensor>, 2> artifacts{mine, theirs};
  const auto valid = ValidateSpec(s, artifacts);
  ASSERT_TRUE(valid.has_value()) << valid.error();
  // The target narrows after its attention; the drafter's head reads every
  // row, so its stage does not.
  const auto target_instances = InstancesOf(s, 0);
  const auto drafter_instances = InstancesOf(s, 1);
  ASSERT_TRUE(target_instances.has_value() && drafter_instances.has_value());
  EXPECT_EQ(NarrowPoint(*target_instances), (std::pair<std::size_t, std::size_t>{0, 0}));
  EXPECT_FALSE(NarrowPoint(*drafter_instances).has_value());

  const auto target_layout = StageLayoutUniform(s, 0, 4096, 16, kExtent);
  const auto drafter_layout = StageLayoutUniform(s, 1, 4096, 16, kExtent);
  ASSERT_TRUE(target_layout.has_value()) << target_layout.error();
  ASSERT_TRUE(drafter_layout.has_value()) << drafter_layout.error();
  const std::array<const model::StateLayoutDerived*, 2> layouts{&*target_layout, &*drafter_layout};
  // Three owners: two outputs of four rows, none of three (a prefill
  // chunk), one of two after five positions: outputs at rows 2, 3 and 8.
  const planner::StepShape shape{
      .segments = {Seg(0, 4, 0, 256, 2), Seg(1, 3, 0, 256, 0), Seg(2, 2, 5, 256, 1)}};
  const std::vector<std::int32_t> tokens{4, 0, 19, 7, 3, 11, 30, 2, 9};
  auto step =
      BuildStep(s, 0, shape, {.tensors = mine, .state = &*target_layout, .stages = layouts});
  ASSERT_TRUE(step.has_value()) << step.error();
  auto exec = ref::Executor::Create(step->graph);
  ASSERT_TRUE(exec.has_value()) << exec.error().detail;
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  for (const StepWeight& sw : step->weights) {
    const auto& name = sw.parts.front().first;
    const auto bound = std::ranges::find(mine, name, &BoundTensor::name);
    ASSERT_NE(bound, mine.end()) << name;
    std::vector<float> v(ir::Elements(bound->format.shape));
    if (name == "output") {
      for (std::uint64_t i = 0; i < kW; ++i) v[(i * kW) + i] = 1.0F;  // the identity
    } else {
      const bool norm = bound->format.shape.rank == 1;
      for (float& x : v) x = norm ? 1.0F + (0.25F * u(rng)) : 0.3F * u(rng);
    }
    ASSERT_TRUE(exec->BindValues(sw.tensor, v)) << name;
  }
  for (const StepState& st : step->state) {
    std::vector<float> zeros(ir::Elements(step->graph.tensor(st.tensor).shape()), 0.0F);
    ASSERT_TRUE(exec->BindValues(st.tensor, zeros));
  }
  for (const StepInput& in : step->inputs) {
    auto values = InputValues(in, shape, tokens);
    ASSERT_TRUE(values.has_value()) << values.error();
    ASSERT_TRUE(exec->BindInts(in.tensor, *values));
  }
  auto ran = exec->Run();
  ASSERT_TRUE(ran.has_value()) << ran.error().detail;
  auto logits = exec->Values(step->logits);
  ASSERT_TRUE(logits.has_value());
  ASSERT_EQ(logits->size(), kW * 3);
  // Each owner's tap: its outputs' rows at their positions' cells, the
  // other cells untouched.
  const std::map<std::uint8_t, std::vector<std::pair<std::uint64_t, std::uint64_t>>> want{
      {0, {{2, 0}, {3, 1}}}, {2, {{6, 2}}}};  // segment: (cell, output)
  std::size_t taps = 0;
  for (const StepState& st : step->state) {
    if (!st.tap) continue;
    ++taps;
    const auto cells = want.find(st.ref.segment);
    ASSERT_NE(cells, want.end()) << int{st.ref.segment};
    auto held = exec->Values(st.tensor);
    ASSERT_TRUE(held.has_value());
    ASSERT_EQ(held->size(), kW * 16);
    for (std::uint64_t c = 0; c < 16; ++c) {
      const auto at =
          std::ranges::find(cells->second, c, &std::pair<std::uint64_t, std::uint64_t>::first);
      double scale = 0.0;
      for (std::uint64_t i = 0; i < kW; ++i) {
        const float got = (*held)[(c * kW) + i];
        if (at == cells->second.end()) {
          EXPECT_EQ(got, 0.0F) << "segment " << int{st.ref.segment} << " cell " << c;
          continue;
        }
        const float row = (*logits)[(at->second * kW) + i];
        scale = std::max(scale, std::fabs(double{row}));
        EXPECT_NEAR(got, row, 1e-6 * (1.0 + std::fabs(double{row})))
            << "segment " << int{st.ref.segment} << " cell " << c << " value " << i;
      }
      if (at != cells->second.end()) EXPECT_GT(scale, 0.0);
    }
  }
  EXPECT_EQ(taps, 2U);
}

TEST(ComponentsTest, ReadsAndContractsLinkBothWays) {
  const spec::ModelSpec good = Gemma4WithAssistant(26);
  const auto target = test_support::Gemma4Source(26);
  const auto assistant = test_support::Gemma4AssistantSource(26);
  const std::array<std::span<const BoundTensor>, 2> artifacts{target.tensors, assistant.tensors};
  const auto refused = [&](spec::ModelSpec s, std::string_view why) {
    spec::Canonicalize(s);
    const auto v = ValidateSpec(s, artifacts);
    EXPECT_FALSE(v.has_value()) << why;
  };
  {
    spec::ModelSpec s = good;
    std::erase_if(s.stages[1].reads, [](const spec::Read& r) { return r.name == "v"; });
    refused(s, "a borrowed tensor without its read");
  }
  {
    spec::ModelSpec s = good;
    std::erase_if(s.stages[1].reads,
                  [](const spec::Read& r) { return r.kind == spec::ReadKind::kTap; });
    refused(s, "a tap the target writes without its read");
  }
  {
    spec::ModelSpec s = good;
    s.stages[1].reads.push_back(
        {.stage = "target", .kind = spec::ReadKind::kTap, .name = "features2"});
    s.stages[0].taps.push_back(
        {.name = "features2", .layer = 0, .point = spec::TapPoint::kPostFinalNorm});
    refused(s, "a read nothing uses");
  }
  {
    // A borrowed layer past its target's.
    spec::ModelSpec s = good;
    for (spec::Param& q : s.stages[1].layers[0].components[0].params) {
      if (q.name == "target_layer") q.value = I(31);
    }
    refused(s, "a target layer the target has not");
  }
  {
    // The local layers reading the target's global layer: another cell rule.
    spec::ModelSpec s = good;
    for (spec::Param& q : s.stages[1].layers[0].components[0].params) {
      if (q.name == "target_layer") q.value = I(29);
    }
    refused(s, "a borrowed tensor of another kind than its target's");
  }
  {
    // The target's table bound in the drafter's own artifact: another shape.
    spec::ModelSpec s = good;
    for (spec::WeightBinding& w : s.stages[1].embedding->weights) w.stage.clear();
    refused(s, "the target's table in the drafter's artifact");
  }
  {
    spec::ModelSpec s = good;
    s.stages[1].role = spec::StageRole::kEncoder;
    refused(s, "an encoder that reads");
  }
}

// A store into a borrowed tensor, or into another stage's tensor that is
// not a tap, is refused whichever component made it.
TEST(ComponentsTest, StoresIntoBorrowedOrForeignStateAreRefused) {
  for (const auto& [borrowed, foreign, tap] :
       {std::tuple{true, false, false}, std::tuple{false, true, false},
        std::tuple{false, true, true}, std::tuple{false, false, false}}) {
    ir::Builder b;
    const auto cache_format = ir::Dense(Encoding::kF16, ir::ShapeOf({8, 16}));
    const ir::StateRef ref{.stage = static_cast<std::uint16_t>(foreign ? 1 : 0),
                           .tensor = 0,
                           .layer = 0,
                           .segment = 0};
    const ir::TensorId cache = b.State(cache_format, ref, "cache");
    const ir::TensorId rows = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({8, 2})), "rows");
    const ir::TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({2})), "idx");
    b.Keep(b.CacheStore(cache, rows, idx));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;
    StepGraph step{
        .graph = std::move(*graph),
        .inputs = {},
        .weights = {},
        .state = {{.tensor = cache, .ref = ref, .item = 0, .borrowed = borrowed, .tap = tap}}};
    const bool allowed = !borrowed && (!foreign || tap);
    EXPECT_EQ(CheckStateWrites(step, 0).has_value(), allowed)
        << borrowed << " " << foreign << " " << tap;
  }
}

// GDN's fused recurrence consumes its previous state and conditionally writes
// it in place. Its aliased output is a write, not a pure-overwrite input.
TEST(ComponentsTest, FusedGdnStateAccessAndWriteAuthorization) {
  for (const bool write : {false, true}) {
    for (const auto& [borrowed, foreign, tap] :
         {std::tuple{true, false, false}, std::tuple{false, true, false},
          std::tuple{false, true, true}, std::tuple{false, false, false}}) {
      SCOPED_TRACE(
          std::format("write {} borrowed {} foreign {} tap {}", write, borrowed, foreign, tap));
      ir::Builder b;
      const auto f32 = [](std::initializer_list<std::uint64_t> dims) {
        return ir::Dense(Encoding::kF32, ir::ShapeOf(dims));
      };
      const auto q = b.Input(f32({4, 1, 1}));
      const auto k = b.Input(f32({4, 1, 1}));
      const auto v = b.Input(f32({4, 2, 1}));
      const auto gate = b.Input(f32({1, 2, 1}));
      const auto beta = b.Input(f32({1, 2, 1}));
      const ir::StateRef ref{.stage = static_cast<std::uint16_t>(foreign ? 1 : 0)};
      const auto state = b.State(f32({32, 1}), ref);
      const auto slot = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
      const std::array sources{q, k, v, gate, beta, state, slot};
      const auto made = b.Fused(ir::FusedKind::kGdnStep, std::span(sources).first(write ? 7U : 6U),
                                ir::GdnStepParams{.write = write});
      b.Output(made[0]);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
      StepGraph step{.graph = std::move(*graph),
                     .inputs = {},
                     .weights = {},
                     .state = {{.tensor = state,
                                .ref = ref,
                                .borrowed = borrowed,
                                .tap = tap,
                                .read = true,
                                .written = write}}};
      EXPECT_TRUE(CheckStateAccess(step.graph, step.state));
      EXPECT_EQ(CheckStateWrites(step, 0).has_value(), !write || (!borrowed && (!foreign || tap)));
      step.state[0].read = false;
      EXPECT_FALSE(CheckStateAccess(step.graph, step.state));
      step.state[0].read = true;
      step.state[0].written = !write;
      EXPECT_FALSE(CheckStateAccess(step.graph, step.state));
    }
  }
}

TEST(ComponentsTest, ApplyKvCacheEncodingLeavesNonAttentionComponentsUnchanged) {
  spec::ModelSpec spec = Gemma2Spec();
  const auto glu_before = spec.stages[0].layers[0].components[1].params;
  auto bytes = KvCacheEncodingBytes(spec, format::Encoding::kQ8_0);
  ASSERT_TRUE(bytes.has_value()) << bytes.error();
  auto applied = ApplyKvCacheEncoding(spec, format::Encoding::kQ8_0, *bytes);
  ASSERT_TRUE(applied.has_value()) << applied.error();
  EXPECT_EQ(spec.stages[0].layers[0].components[1].params, glu_before);
  EXPECT_EQ(spec.stages[0].layers[0].components[1].Find("kv_encoding"), nullptr);

  // A spec with only non-attention components cannot compute KV cache encoding bytes.
  spec::ModelSpec no_attn = spec;
  for (auto& stage : no_attn.stages) {
    for (auto& layer : stage.layers) {
      std::erase_if(layer.components,
                    [](const spec::ComponentRef& c) { return c.kind == "attention.dense"; });
    }
  }
  auto no_attn_bytes = KvCacheEncodingBytes(no_attn, format::Encoding::kQ8_0);
  EXPECT_FALSE(no_attn_bytes.has_value());
}

TEST(ComponentsTest, DenseAttentionComposableOptionsMatchTheirReference) {
  constexpr std::uint16_t kRopeFreqs = 8;
  std::vector<format::TensorFormat> formats{
      Vector(kWidth),
      Matrix(Encoding::kF32, kWidth, 256),
      Matrix(Encoding::kF32, kWidth, 64),
      Matrix(Encoding::kF32, kWidth, 64),
      Matrix(Encoding::kF32, 128, kWidth),
      Vector(kWidth),
      Vector(32),
      Vector(32),
      Vector(8),
      Vector(256),
      Vector(64),
      Vector(64),
      Vector(4),
  };
  for (const bool stateless : {false, true}) {
    for (const std::int64_t window : {std::int64_t{0}, std::int64_t{8}}) {
      SCOPED_TRACE(std::format("stateless {} window {}", stateless, window));
      ComponentRef r = C("attention.dense", {P("placement", N("sandwich")),
                                             P("eps", R(1e-6)),
                                             P("heads", I(4)),
                                             P("kv_heads", I(2)),
                                             P("key_dim", I(32)),
                                             P("value_dim", I(32)),
                                             P("scale", R(1.0 / std::sqrt(32.0))),
                                             P("softcap", R(30.0)),
                                             P("window", I(window)),
                                             P("rotation", N("normal")),
                                             P("rope_dims", I(16)),
                                             P("rope_offset", I(16)),
                                             P("rope_base", R(10000.0)),
                                             P("rope_scale", R(0.25)),
                                             P("yarn", ParamValue(true)),
                                             P("rope_factor", R(4.0)),
                                             P("yarn_context", I(64)),
                                             P("beta_fast", R(32.0)),
                                             P("beta_slow", R(1.0)),
                                             P("qk_norm", ParamValue(true)),
                                             P("rope_freqs", ParamValue(true)),
                                             P("sinks", ParamValue(true)),
                                             P("output_gate", ParamValue(true)),
                                             P("stateless", ParamValue(stateless))});
      auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
      ASSERT_TRUE(in.has_value()) << in.error();
      EXPECT_EQ(in->def->state(*in).tensors.empty(), stateless);
      EXPECT_EQ(in->def->masks(*in).empty(), stateless);
      const std::uint64_t cells = window != 0 ? 20 : 32;
      const std::vector<std::uint64_t> state_cells =
          stateless ? std::vector<std::uint64_t>{} : std::vector<std::uint64_t>{cells, cells};
      Compare(*in, formats, state_cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance,
              {{kRopeFreqs, {1.0F, 1.5F}}});
    }
  }
}

static const std::array<std::string, 2> kGdnTestFolds{"norm.plus_one", "ssm.a_neg_exp"};
static const std::array<std::string, 1> kNormTestFolds{"norm.plus_one"};

void RunCatalogToken(test_catalog::CatalogTokenCase proto) {
  std::vector<test_catalog::CatalogTokenCase> cases;
  test_catalog::AppendFormatCases(std::move(proto), &cases);
  for (const auto& c : cases) {
    test_catalog::RunCatalogTokenCpuCase(c);
  }
}

TEST(ComponentsTest, AttentionPlacementPreAndSandwichShapes) {
  // 1. attention.gdn with placement = "pre" and "sandwich"
  for (const std::string_view placement : {"pre", "sandwich"}) {
    ComponentRef gdn = C("attention.gdn", {
                                              P("placement", N(std::string(placement))),
                                              P("conv", I(4)),
                                              P("eps", R(1e-6)),
                                              P("head_dim", I(16)),
                                              P("k_heads", I(4)),
                                              P("v_heads", I(4)),
                                          });
    StageFacts facts{.width = 64, .context = 4096, .streams = 4, .folds = kGdnTestFolds};
    auto in = MakeInstance(gdn, facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value()) << shapes.error();
    bool has_input_norm = false;
    bool has_post_norm = false;
    for (const auto& r : *shapes) {
      if (r.role == 9) has_input_norm = true;  // kInputNorm
      if (r.role == 10) has_post_norm = true;  // kPostNorm
    }
    EXPECT_TRUE(has_input_norm);
    EXPECT_EQ(has_post_norm, placement == "sandwich");

    test_catalog::CatalogTokenCase proto{
        .ref = test_catalog::MakeRef(
            "attention.gdn", 1,
            {P("placement", N(std::string(placement))), P("conv", I(4)), P("eps", R(1e-6)),
             P("head_dim", I(16)), P("k_heads", I(4)), P("v_heads", I(4))}),
        .stage = facts,
        .cells = {1, 1},
        .shape = {.segments = {Seg(0, 3, 0, 256, 3)}},
        .ranges = {{4, {-0.5F, 0.5F}}, {5, {-1.2F, 0.5F}}, {6, {-0.6F, 0.6F}}},
    };
    RunCatalogToken(std::move(proto));
  }

  // 2. attention.qsa with placement = "pre" and "sandwich"
  for (const std::string_view placement : {"pre", "sandwich"}) {
    ComponentRef qsa =
        C("attention.qsa",
          {
              P("placement", N(std::string(placement))),
              P("budget", I(256)),
              P("eps", R(1e-6)),
              P("head_dim", I(64)),
              P("heads", I(4)),
              P("indexer", N("fused")),
              P("indexer_dim", I(64)),
              P("indexer_heads", I(2)),
              P("kv_heads", I(2)),
              P("ratio", I(4)),
              P("rope_base", R(10000.0)),
              P("rope_dims", I(64)),
              P("rope_sections", ParamValue(std::vector<std::int64_t>{11, 11, 10, 0})),
          });
    StageFacts facts{.width = 64, .context = 4096, .streams = 4, .folds = test_catalog::GdnFolds()};
    auto in = MakeInstance(qsa, facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value()) << shapes.error();
    bool has_norm = false;
    bool has_post_norm = false;
    for (const auto& r : *shapes) {
      if (r.role == 11) has_norm = true;       // kNorm
      if (r.role == 12) has_post_norm = true;  // kPostNorm
    }
    EXPECT_TRUE(has_norm);
    EXPECT_EQ(has_post_norm, placement == "sandwich");

    test_catalog::CatalogTokenCase proto{
        .ref = test_catalog::MakeRef(
            "attention.qsa", 1,
            {P("placement", N(std::string(placement))), P("budget", I(256)), P("eps", R(1e-6)),
             P("head_dim", I(64)), P("heads", I(4)), P("indexer", N("fused")),
             P("indexer_dim", I(64)), P("indexer_heads", I(2)), P("kv_heads", I(2)),
             P("ratio", I(4)), P("rope_base", R(10000.0)), P("rope_dims", I(64)),
             P("rope_sections", ParamValue(std::vector<std::int64_t>{11, 11, 10, 0}))}),
        .stage = facts,
        .cells = {256, 256, 256, 64},
        .shape = {.segments = {Seg(0, 4, 0, 256, 4)}},
    };
    RunCatalogToken(std::move(proto));
  }

  // 3. attention.mqa with placement = "pre" and "sandwich"
  for (const std::string_view placement : {"pre", "sandwich"}) {
    ComponentRef mqa = C("attention.mqa", {
                                              P("placement", N(std::string(placement))),
                                              P("cache", N("ring")),
                                              P("eps", R(1e-6)),
                                              P("head_dim", I(256)),
                                              P("heads", I(8)),
                                              P("o_groups", I(4)),
                                              P("o_rank", I(64)),
                                              P("q_rank", I(64)),
                                              P("rope_base", R(10000.0)),
                                              P("rope_dims", I(64)),
                                              P("window", I(6)),
                                          });
    StageFacts facts{.width = 64, .context = 4096, .streams = 1, .folds = kNormTestFolds};
    auto in = MakeInstance(mqa, facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value()) << shapes.error();
    bool has_norm = false;
    bool has_post_norm = false;
    for (const auto& r : *shapes) {
      if (r.role == 18) has_norm = true;       // kNorm
      if (r.role == 19) has_post_norm = true;  // kPostNorm
    }
    EXPECT_TRUE(has_norm);
    EXPECT_EQ(has_post_norm, placement == "sandwich");

    test_catalog::CatalogTokenCase proto{
        .ref = test_catalog::MakeRef(
            "attention.mqa", 1,
            {P("placement", N(std::string(placement))), P("cache", N("ring")), P("eps", R(1e-6)),
             P("head_dim", I(256)), P("heads", I(8)), P("o_groups", I(4)), P("o_rank", I(64)),
             P("q_rank", I(64)), P("rope_base", R(10000.0)), P("rope_dims", I(64)),
             P("window", I(6))}),
        .stage = facts,
        .cells = {256},
        .shape = {.segments = {Seg(0, 3, 0, 256, 3)}},
    };
    RunCatalogToken(std::move(proto));
  }

  // 4. attention.mqa refuses zero q_rank or o_rank
  StageFacts mqa_facts{.width = 64, .context = 4096, .streams = 1};
  ComponentRef mqa_zero_q = C("attention.mqa", {
                                                   P("cache", N("ring")),
                                                   P("eps", R(1e-6)),
                                                   P("head_dim", I(256)),
                                                   P("heads", I(8)),
                                                   P("o_groups", I(4)),
                                                   P("o_rank", I(64)),
                                                   P("q_rank", I(0)),
                                                   P("rope_base", R(10000.0)),
                                                   P("rope_dims", I(64)),
                                                   P("window", I(6)),
                                               });
  EXPECT_FALSE(MakeInstance(mqa_zero_q, mqa_facts, Site::kLayer, 0, 1).has_value());
  ComponentRef mqa_zero_o = C("attention.mqa", {
                                                   P("cache", N("ring")),
                                                   P("eps", R(1e-6)),
                                                   P("head_dim", I(256)),
                                                   P("heads", I(8)),
                                                   P("o_groups", I(4)),
                                                   P("o_rank", I(0)),
                                                   P("q_rank", I(64)),
                                                   P("rope_base", R(10000.0)),
                                                   P("rope_dims", I(64)),
                                                   P("window", I(6)),
                                               });
  EXPECT_FALSE(MakeInstance(mqa_zero_o, mqa_facts, Site::kLayer, 0, 1).has_value());
}

TEST(ComponentsTest, DenseAttentionWithTargetLayerActsAsBorrowed) {
  auto r = Gemma4Attention("attention.borrowed", 0, false, false);
  r.kind = "attention.dense";
  for (auto& p : r.params) {
    if (p.name == "target_layer") p.value = I(0);
  }
  auto in = MakeInstance(r, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto contract = in->def->state(*in);
  ASSERT_EQ(contract.tensors.size(), 2U);
  for (const auto& t : contract.tensors) {
    EXPECT_TRUE(t.borrowed_from_target);
    EXPECT_EQ(t.target_layer, 0U);
  }
  const std::uint64_t cells = 64;
  const std::array<std::uint64_t, 2> both{cells, cells};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 1, 5, 32, 1), Seg(2, 1, 17, 32, 1)}}},
      {.shape = {.segments = {Seg(2, 1, 30, 64, 1)}}},
      {.shape = {.segments = {Seg(0, 1, 9, 32, 1)}}},
  };
  Compare(*in, AttentionFormats(Encoding::kQ8_0), both, steps, kOutputTolerance, kF16StateTolerance,
          {}, /*random_state=*/true);

  // Dense-only contradictory flags are rejected when borrowed
  auto r_stateless = r;
  r_stateless.params.push_back(P("stateless", ParamValue(true)));
  EXPECT_FALSE(MakeInstance(r_stateless, kFacts, Site::kLayer, 0, 1).has_value());
  auto r_tie = r;
  r_tie.params.push_back(P("kv_tie", ParamValue(true)));
  EXPECT_FALSE(MakeInstance(r_tie, kFacts, Site::kLayer, 0, 1).has_value());
  auto r_vnorm = r;
  r_vnorm.params.push_back(P("v_norm", ParamValue(true)));
  EXPECT_FALSE(MakeInstance(r_vnorm, kFacts, Site::kLayer, 0, 1).has_value());
  auto r_rope = r;
  r_rope.params.push_back(P("rope_axis0", I(16)));
  EXPECT_FALSE(MakeInstance(r_rope, kFacts, Site::kLayer, 0, 1).has_value());
}

TEST(ComponentsTest, GdnOneToOneHeadsDoesNotTileValueHeads) {
  ComponentRef gdn = C("attention.gdn", {
                                            P("conv", I(4)),
                                            P("eps", R(1e-6)),
                                            P("head_dim", I(16)),
                                            P("k_heads", I(4)),
                                            P("v_heads", I(4)),
                                        });
  const std::array<std::string, 1> folds_single{"ssm.a_neg_exp"};
  const std::array<std::string, 2> folds_tiled{"ssm.a_neg_exp", "gdn.value_heads_tiled"};
  StageFacts facts{.width = 64, .context = 4096, .streams = 1, .folds = folds_single};
  auto in = MakeInstance(gdn, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();

  // hk != hv without gdn.value_heads_tiled: the source's key-grouped order,
  // which it runs too (q and k repeated in place), as with the fold:
  ComponentRef gdn_mqa = C("attention.gdn", {
                                                P("conv", I(4)),
                                                P("eps", R(1e-6)),
                                                P("head_dim", I(16)),
                                                P("k_heads", I(2)),
                                                P("v_heads", I(4)),
                                            });
  auto in_mqa_grouped = MakeInstance(gdn_mqa, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in_mqa_grouped.has_value()) << in_mqa_grouped.error();
  EXPECT_TRUE(in_mqa_grouped->def->shapes(*in_mqa_grouped).has_value());

  facts.folds = folds_tiled;
  auto in_mqa_ok = MakeInstance(gdn_mqa, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in_mqa_ok.has_value()) << in_mqa_ok.error();
}

TEST(ComponentsTest, MoeAndMqaAdmitF16NormsAndNormZeroCentered) {
  // Test F16 / BF16 in kNormEncodings
  EXPECT_TRUE(std::ranges::contains(defs::kNormEncodings, Encoding::kF16));
  EXPECT_TRUE(std::ranges::contains(defs::kNormEncodings, Encoding::kBF16));
  EXPECT_TRUE(std::ranges::contains(defs::kNormEncodings, Encoding::kF32));

  // ffn.moe with norm_zero_centered
  ComponentRef moe = C("ffn.moe", {
                                      P("placement", N("pre")),
                                      P("eps", R(1e-6)),
                                      P("activation", N("silu")),
                                      P("experts", I(4)),
                                      P("used", I(2)),
                                      P("expert_hidden", I(64)),
                                      P("router", N("softmax_topk")),
                                      P("router_input", N("rms_scaled")),
                                      P("norm_zero_centered", ParamValue(true)),
                                  });
  StageFacts facts{.width = 64, .context = 4096, .streams = 1};
  auto in_moe = MakeInstance(moe, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in_moe.has_value()) << in_moe.error();
  auto shapes_moe = in_moe->def->shapes(*in_moe);
  ASSERT_TRUE(shapes_moe.has_value()) << shapes_moe.error();

  // attention.mqa with norm_zero_centered
  ComponentRef mqa = C("attention.mqa", {
                                            P("cache", N("ring")),
                                            P("eps", R(1e-6)),
                                            P("head_dim", I(256)),
                                            P("heads", I(8)),
                                            P("o_groups", I(4)),
                                            P("o_rank", I(64)),
                                            P("q_rank", I(64)),
                                            P("rope_base", R(10000.0)),
                                            P("rope_dims", I(64)),
                                            P("window", I(6)),
                                            P("norm_zero_centered", ParamValue(true)),
                                        });
  auto in_mqa = MakeInstance(mqa, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in_mqa.has_value()) << in_mqa.error();
  auto shapes_mqa = in_mqa->def->shapes(*in_mqa);
  ASSERT_TRUE(shapes_mqa.has_value()) << shapes_mqa.error();
}

TEST(ComponentsTest, ConvSpatialGeneralStridePaddingKernel) {
  ComponentRef conv = C("conv.spatial", {
                                            P("in_channels", I(2)),
                                            P("out_channels", I(3)),
                                            P("kernel", I(5)),
                                            P("stride", I(2)),
                                            P("padding", I(2)),
                                        });
  StageFacts facts{.width = 64, .context = 256, .streams = 1};
  auto in = MakeInstance(conv, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();
  // Kernel shape: [out_channels, in_channels, kernel, kernel] = [3, 2, 5, 5]
  EXPECT_EQ((*shapes)[0].ne, (std::array<std::uint64_t, 4>{5, 5, 2, 3}));

  test_catalog::CatalogSpatialCase sc{
      .label = "f32",
      .ref = test_catalog::MakeRef(
          "conv.spatial", 1,
          {P("in_channels", I(2)), P("kernel", I(5)), P("out_channels", I(3)), P("padding", I(2)),
           P("stride", I(2))},
          {{.role = "kernel", .tensor = "kernel"}, {.role = "bias", .tensor = "bias"}}),
      .owner = SpatialOwner{0, {8, 8, 2, 1}},
      .inputs = {},
      .links = {},
      .tensors = {BoundTensor{"kernel", ir::Dense(Encoding::kF32, ir::ShapeOf({5, 5, 2, 3}))},
                  BoundTensor{"bias", ir::Dense(Encoding::kF32, ir::ShapeOf({3}))}},
  };
  test_catalog::RunCatalogSpatialCpuCase(sc);
}

TEST(ComponentsTest, EveryCatalogComponentHasAReferenceAndIsTested) {
  const auto token_recipes = test_catalog::CatalogTokenRecipes();
  const auto spatial_recipes = test_catalog::CatalogSpatialRecipes();
  for (const ComponentDef* def : Catalog()) {
    SCOPED_TRACE(std::format("{} v{}", def->kind, def->version));
    const bool has_ref = def->reference != nullptr ||
                         (def->spatial != nullptr && def->spatial->reference != nullptr);
    ASSERT_TRUE(has_ref) << def->kind << " v" << def->version
                         << " is missing a scalar CPU reference function";

    bool covered = false;
    for (const auto& r : token_recipes) {
      if (r.kind != def->kind || r.version != def->version) continue;
      covered = true;
      ASSERT_FALSE(r.cases.empty());
      for (const auto& tc : r.cases) {
        SCOPED_TRACE(tc.label);
        test_catalog::RunCatalogTokenCpuCase(tc);
      }
    }
    for (const auto& r : spatial_recipes) {
      if (r.kind != def->kind || r.version != def->version) continue;
      covered = true;
      ASSERT_FALSE(r.cases.empty());
      for (const auto& sc : r.cases) {
        SCOPED_TRACE(sc.label);
        test_catalog::RunCatalogSpatialCpuCase(sc);
      }
    }
    ASSERT_TRUE(covered) << def->kind << " v" << def->version
                         << " is not covered by CatalogTokenRecipes() or CatalogSpatialRecipes()";
  }
}

// DFlash2's component options (conv.dynamic around attention.dense and
// ffn.glu, attention.dense's injected cache, head.linear's candidate
// selector): every catalog case that uses one, its IR on the CPU executor
// against the component's scalar reference (the test above runs each kind's
// first recipe only).
TEST(ComponentsTest, Dflash2OptionsMatchTheirReferencesOnTheCpuExecutor) {
  std::size_t ran = 0;
  for (const auto& recipe : test_catalog::CatalogTokenRecipes()) {
    for (const auto& tc : recipe.cases) {
      if (tc.ref.Find("conv_taps") == nullptr && tc.ref.Find("selector_top_k") == nullptr &&
          tc.ref.Find("cells") == nullptr)
        continue;
      if (tc.ref.kind != "attention.dense" && tc.ref.kind != "ffn.glu" &&
          tc.ref.kind != "head.linear")
        continue;
      SCOPED_TRACE(std::format("{} ({})", tc.ref.kind, tc.label));
      test_catalog::RunCatalogTokenCpuCase(tc);
      ++ran;
    }
  }
  EXPECT_GE(ran, 3U);
}

// A plan key holds each segment's past only through the components'
// shape_parameters words (past_dependence.h): every catalog component,
// emitted at the pasts each token case's read cells allow, emits the same
// graph and step inputs wherever its words are the same.
TEST(ComponentsTest, EmissionDependsOnPastOnlyThroughShapeParameters) {
  std::size_t compared = 0;
  for (const auto& recipe : test_catalog::CatalogTokenRecipes()) {
    for (const auto& tc : recipe.cases) {
      SCOPED_TRACE(std::format("{} v{} ({})", tc.ref.kind, recipe.version, tc.label));
      auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
      ASSERT_TRUE(in.has_value()) << in.error();
      std::set<std::uint32_t> pasts = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 100};
      for (const planner::Segment& s : tc.shape.segments) {
        pasts.insert(s.past);
        if (s.read_cells >= s.rows) pasts.insert(s.read_cells - s.rows);
      }
      const auto r = test_past::EmitAtPasts(*in, tc.shape, tc.formats, tc.cells, tc.inputs, pasts);
      EXPECT_GT(r.built, 0U) << "no past built";
      compared += r.compared;
    }
  }
  EXPECT_GT(compared, 0U);
}

// The import transforms the catalog declares (ImportTransform) are
// consistent: a head-ordering role's fold is its component's, whose
// geometry names parameters it has; a gate's stack role is its own
// component's; a squeeze names an axis of its rank.
TEST(ComponentCatalogTest, ImportTransformsAreConsistentWithTheirComponents) {
  std::size_t ordered = 0, experts = 0, squeezed = 0, tables = 0;
  for (const ComponentDef* def : Catalog()) {
    const auto has_param = [&](std::string_view name) {
      return std::ranges::any_of(def->params, [&](const ParamSpec& p) { return p.name == name; });
    };
    if (!def->head_ordering.fold.empty()) {
      EXPECT_TRUE(has_param(def->head_ordering.keys)) << def->kind;
      EXPECT_TRUE(has_param(def->head_ordering.values)) << def->kind;
      EXPECT_TRUE(has_param(def->head_ordering.width)) << def->kind;
    }
    for (const WeightRole& role : def->roles) {
      const ImportTransform& t = role.import_transform;
      EXPECT_EQ(ImportTransformOf(def->kind, def->version, role.name), &t);
      if (t.head_axis != HeadAxis::kNone) {
        ++ordered;
        EXPECT_FALSE(def->head_ordering.fold.empty()) << def->kind << " " << role.name;
        EXPECT_EQ(role.ordering_fold, def->head_ordering.fold) << def->kind << " " << role.name;
      }
      if (!role.ordering_fold.empty() && role.ordering_fold == def->head_ordering.fold) {
        EXPECT_NE(t.head_axis, HeadAxis::kNone) << def->kind << " " << role.name;
      }
      if (t.expert != ExpertProjection::kNone) ++experts;
      if (!t.stacked.empty()) {
        EXPECT_EQ(t.expert, ExpertProjection::kGate) << def->kind << " " << role.name;
        EXPECT_TRUE(RoleIndex(*def, t.stacked).has_value()) << def->kind << " " << t.stacked;
      }
      if (t.squeeze_rank != 0) {
        ++squeezed;
        EXPECT_NE(t.squeeze_axes, 0U) << def->kind << " " << role.name;
        EXPECT_EQ(t.squeeze_axes >> t.squeeze_rank, 0U) << def->kind << " " << role.name;
      }
      tables += t.row_table;
    }
  }
  EXPECT_EQ(ordered, 8U);  // GDN's tiled roles
  EXPECT_EQ(experts, 4U);  // a MoE's gate, up, down and source-stacked gate_up
  // conv.short's weight, conv.gated_short's conv, conv.depthwise's kernel,
  // embedding.position's table, spatial.token's token, attention's k_conv and
  // v_conv (attention.dense's roles, which attention.borrowed shares),
  // mamba2's ssm_a and ssm_d, and attention.kda's q_conv, k_conv, v_conv, a
  // and conv among them
  EXPECT_EQ(squeezed, 20U);
  EXPECT_GE(tables, 5U);
  EXPECT_EQ(ImportTransformOf("ffn.moe", 1, "no-such-role"), nullptr);
  EXPECT_EQ(ImportTransformOf("no.such", 1, "table"), nullptr);
}

TEST(ComponentsTest, CenteredLayerNormMatchesReferenceAcrossComponents) {
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}},
       .tokens = {4, 0, 19, 7, 3}},
  };
  // 1. norm.rms with norm = "layer"
  auto norm = MakeInstance(C("norm.rms", {P("norm", N("layer")), P("eps", R(1e-5))}), kFacts,
                           Site::kFinalNorm, 0, 3);
  ASSERT_TRUE(norm.has_value()) << norm.error();
  const std::vector<format::TensorFormat> nf{Vector(kWidth)};
  Compare(*norm, nf, {}, rows, 1e-5);

  // 2. ffn.glu with norm = "layer"
  auto ffn =
      MakeInstance(C("ffn.glu", {P("norm", N("layer")), P("placement", N("pre")), P("eps", R(1e-5)),
                                 P("activation", N("silu")), P("hidden", I(96))}),
                   kFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(ffn.has_value()) << ffn.error();
  const std::vector<format::TensorFormat> ffn_formats{
      Vector(kWidth), Matrix(Encoding::kF32, kWidth, 96), Matrix(Encoding::kF32, kWidth, 96),
      Matrix(Encoding::kF32, 96, kWidth)};
  Compare(*ffn, ffn_formats, {}, rows, 1e-5);

  // 3. attention.dense with norm = "layer"
  auto attn = MakeInstance(
      C("attention.dense",
        {P("norm", N("layer")), P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(4)),
         P("kv_heads", I(2)), P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)),
         P("window", I(0)), P("rotation", N("normal")), P("rope_dims", I(32)),
         P("rope_base", R(10000.0)), P("rope_scale", R(1.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(attn.has_value()) << attn.error();
  const std::vector<format::TensorFormat> attn_formats{
      Vector(kWidth), Matrix(Encoding::kF32, kWidth, 128), Matrix(Encoding::kF32, kWidth, 64),
      Matrix(Encoding::kF32, kWidth, 64), Matrix(Encoding::kF32, 128, kWidth)};
  const std::array<std::uint64_t, 2> cells{64, 64};
  Compare(*attn, attn_formats, cells, AttentionSteps(32), 1e-5, 1e-5);
}

TEST(ComponentsTest, ParallelAttentionAndFfnMatchReference) {
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}},
       .tokens = {4, 0, 19, 7, 3}},
  };
  // attention.dense with parallel = true
  auto attn = MakeInstance(
      C("attention.dense",
        {P("parallel", ParamValue(true)), P("placement", N("pre")), P("eps", R(1e-5)),
         P("heads", I(4)), P("kv_heads", I(2)), P("key_dim", I(32)), P("value_dim", I(32)),
         P("scale", R(0.125)), P("window", I(0)), P("rotation", N("normal")), P("rope_dims", I(32)),
         P("rope_base", R(10000.0)), P("rope_scale", R(1.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(attn.has_value()) << attn.error();
  const std::vector<format::TensorFormat> attn_formats{
      Vector(kWidth), Matrix(Encoding::kF32, kWidth, 128), Matrix(Encoding::kF32, kWidth, 64),
      Matrix(Encoding::kF32, kWidth, 64), Matrix(Encoding::kF32, 128, kWidth)};
  const std::array<std::uint64_t, 2> cells{64, 64};
  Compare(*attn, attn_formats, cells, AttentionSteps(32), 1e-5, 1e-5);

  // ffn.glu with gated = false
  auto ffn_ungated = MakeInstance(
      C("ffn.glu", {P("gated", ParamValue(false)), P("placement", N("pre")), P("eps", R(1e-5)),
                    P("activation", N("silu")), P("hidden", I(96))}),
      kFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(ffn_ungated.has_value()) << ffn_ungated.error();
  const auto ffn_shapes = ffn_ungated->def->shapes(*ffn_ungated);
  ASSERT_TRUE(ffn_shapes.has_value());
  EXPECT_EQ(ffn_shapes->size(), 3U);
  std::vector<format::TensorFormat> ffn_ungated_formats(4);
  ffn_ungated_formats[0] = Vector(kWidth);
  ffn_ungated_formats[1] = Vector(1);
  ffn_ungated_formats[2] = Matrix(Encoding::kF32, kWidth, 192);
  ffn_ungated_formats[3] = Matrix(Encoding::kF32, 96, kWidth);
  Compare(*ffn_ungated, ffn_ungated_formats, {}, rows, 1e-5);
}

TEST(ComponentsTest, LongRopeAndFusedQkvAndNoPeMatchReference) {
  const std::array<std::uint64_t, 2> cells{64, 64};
  // 1. NoPE: rope_dims = 0
  auto nope =
      MakeInstance(C("attention.dense",
                     {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(4)),
                      P("kv_heads", I(2)), P("key_dim", I(32)), P("value_dim", I(32)),
                      P("scale", R(0.125)), P("window", I(0)), P("rotation", N("normal")),
                      P("rope_dims", I(0)), P("rope_base", R(10000.0)), P("rope_scale", R(1.0))}),
                   kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(nope.has_value()) << nope.error();
  const std::vector<format::TensorFormat> attn_formats{
      Vector(kWidth), Matrix(Encoding::kF32, kWidth, 128), Matrix(Encoding::kF32, kWidth, 64),
      Matrix(Encoding::kF32, kWidth, 64), Matrix(Encoding::kF32, 128, kWidth)};
  Compare(*nope, attn_formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance);

  // 2. Fused QKV: qkv_fused = true
  auto qkv_fused = MakeInstance(
      C("attention.dense",
        {P("qkv_fused", ParamValue(true)), P("placement", N("pre")), P("eps", R(1e-5)),
         P("heads", I(4)), P("kv_heads", I(2)), P("key_dim", I(32)), P("value_dim", I(32)),
         P("scale", R(0.125)), P("window", I(0)), P("rotation", N("normal")), P("rope_dims", I(32)),
         P("rope_base", R(10000.0)), P("rope_scale", R(1.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(qkv_fused.has_value()) << qkv_fused.error();
  const auto qkv_shapes = qkv_fused->def->shapes(*qkv_fused);
  ASSERT_TRUE(qkv_shapes.has_value());
  EXPECT_EQ(qkv_shapes->size(), 3U);
  std::vector<format::TensorFormat> qkv_fused_formats(16);
  qkv_fused_formats[0] = Vector(kWidth);
  qkv_fused_formats[4] = Matrix(Encoding::kF32, 128, kWidth);
  qkv_fused_formats[15] = Matrix(Encoding::kF32, kWidth, 256);
  Compare(*qkv_fused, qkv_fused_formats, cells, AttentionSteps(32), kOutputTolerance,
          kF16StateTolerance);

  // 3. LongRoPE: longrope = true
  for (const std::uint32_t ctx : {32U, 128U}) {
    StageFacts facts = kFacts;
    facts.context = ctx;
    auto longrope = MakeInstance(
        C("attention.dense",
          {P("longrope", ParamValue(true)), P("yarn_context", I(64)), P("rope_factor", R(4.0)),
           P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(4)), P("kv_heads", I(2)),
           P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
           P("rotation", N("normal")), P("rope_dims", I(32)), P("rope_base", R(10000.0)),
           P("rope_scale", R(1.0))}),
        facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(longrope.has_value()) << longrope.error();
    std::vector<format::TensorFormat> lr_formats(15);
    lr_formats[0] = Vector(kWidth);
    lr_formats[1] = Matrix(Encoding::kF32, kWidth, 128);
    lr_formats[2] = Matrix(Encoding::kF32, kWidth, 64);
    lr_formats[3] = Matrix(Encoding::kF32, kWidth, 64);
    lr_formats[4] = Matrix(Encoding::kF32, 128, kWidth);
    lr_formats[13] = Vector(16);
    lr_formats[14] = Vector(16);
    Compare(*longrope, lr_formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance,
            {{13, {1.0F, 0.5F}}, {14, {2.0F, 0.5F}}});
  }
}

TEST(ComponentsTest, LinearHeadBroadcastsBiasBeforeScaling) {
  auto head = MakeInstance(C("head.linear", {P("bias_width", I(40)), P("scale", R(0.5))}), kFacts,
                           Site::kOutput, 0, 4);
  ASSERT_TRUE(head) << head.error();
  auto shapes = head->def->shapes(*head);
  ASSERT_TRUE(shapes);
  ASSERT_EQ(shapes->size(), 2U);
  std::vector<format::TensorFormat> formats(head->def->roles.size());
  formats[shapes->front().role] = Matrix(Encoding::kF32, kWidth, 40);
  formats[shapes->back().role] = Vector(40);
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}, .tokens = {4, 0, 19}}};
  Compare(*head, formats, {}, rows, 1e-5);
  formats[shapes->back().role] = Vector(39);
  EXPECT_FALSE(BuildComponent(*head, rows.front().shape, formats, {}));
}

TEST(ComponentsTest, LinearHeadScaleMatchesReference) {
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}},
       .tokens = {4, 0, 19, 7, 3}},
  };
  for (const double scale : {0.5, 2.0}) {
    StageFacts facts = kFacts;
    auto head = MakeInstance(C("head.linear", {P("scale", R(scale))}), facts, Site::kOutput, 0, 4);
    ASSERT_TRUE(head.has_value());
    const std::vector<format::TensorFormat> hf{Matrix(Encoding::kF32, kWidth, 40)};
    Compare(*head, hf, {}, rows, 1e-5);
  }
}

TEST(ComponentsTest, DenseAttentionNoPeAndUnweightedQkNormMatchesReference) {
  const std::vector<std::uint64_t> cells{32, 32};
  auto in = MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N("normal")), P("rope_dims", I(0)), P("rope_base", R(10000.0)),
         P("rope_scale", R(1.0)), P("qk_norm_unweighted", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  EXPECT_EQ(shapes->size(), 5U);
  std::vector<format::TensorFormat> formats(5);
  formats[0] = Vector(kWidth);
  formats[1] = Matrix(Encoding::kF32, kWidth, 128);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, kWidth, 64);
  formats[4] = Matrix(Encoding::kF32, 128, kWidth);
  Compare(*in, formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance);
  auto g = BuildComponent(*in, AttentionSteps(32)[0].shape, formats, cells);
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kRope), 0U);
  EXPECT_GE(CountIn(g->step.graph, ir::Op::kRmsNorm), 3U);
}

// The Qwen3.5 family's interleaved multi-section rotation (M-RoPE,
// rope_sections): a text step rotates NEOX at the first of the step's four
// sections (every section a text row's position), a step holding media rows
// (an injected segment) by GGML's IMROPE over all four. Text steps match
// the reference (the rotation's NEOX at the rows' positions).
TEST(ComponentsTest, DenseAttentionMultiSectionRotation) {
  const auto ref = [](std::vector<std::int64_t> sections, bool stateless, bool contiguous = false,
                      bool video = false) {
    return C(
        "attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N(video ? "video_rope" : "neox")), P("rope_dims", I(16)),
         P("rope_base", R(10000.0)), P("rope_scale", R(1.0)),
         P("rope_sections", ParamValue(std::move(sections))),
         P("contiguous_sections", ParamValue(contiguous)), P("stateless", ParamValue(stateless))});
  };
  for (const bool video : {false, true}) {
    auto bad = MakeInstance(
        ref(video ? std::vector<std::int64_t>{4, 2, 2, 0} : std::vector<std::int64_t>{}, false,
            true, video),
        kFacts, Site::kLayer, 0, 1);
    EXPECT_TRUE(!bad || !bad->def->shapes(*bad));
  }
  auto in = MakeInstance(ref({4, 2, 2, 0}, false), kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  ASSERT_TRUE(in->def->shapes(*in).has_value());
  std::vector<format::TensorFormat> formats(5);
  formats[0] = Vector(kWidth);
  formats[1] = Matrix(Encoding::kF32, kWidth, 128);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, kWidth, 64);
  formats[4] = Matrix(Encoding::kF32, 128, kWidth);
  const std::vector<std::uint64_t> cells{32, 32};
  Compare(*in, formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance);
  for (const bool media : {false, true}) {
    SCOPED_TRACE(media ? "a step holding media rows" : "a text step");
    auto shape = AttentionSteps(32)[0].shape;
    shape.segments[1].embeds = media;
    auto g = BuildComponent(*in, shape, formats, cells);
    ASSERT_TRUE(g.has_value()) << g.error();
    EXPECT_TRUE(std::ranges::any_of(g->step.inputs, [](const StepInput& i) {
      return i.kind == InputKind::kPositions && i.sections == 4;
    }));
    std::size_t ropes = 0;
    for (const ir::Node& n : g->step.graph.nodes()) {
      if (n.key.op != ir::Op::kRope) continue;
      ++ropes;
      const auto p = n.Params<ir::RopeParams>();
      EXPECT_EQ(p.mode, media ? ir::RopeMode::kInterleavedMulti : ir::RopeMode::kNeox);
      EXPECT_EQ(p.sections, (media ? std::array<std::uint32_t, 4>{4, 2, 2, 0}
                                   : std::array<std::uint32_t, 4>{}));
    }
    EXPECT_EQ(ropes, 2U);  // Q's and K's
  }
  // Stateless attention also supports 4-section interleaved M-RoPE (e.g., Qwen3-VL text edit).
  {
    auto ok = MakeInstance(ref({4, 2, 2, 0}, true), kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(ok.has_value()) << ok.error();
    EXPECT_TRUE(ok->def->shapes(*ok).has_value());
  }
  // Sections whose pairs are not the rotation's or of another count are refused.
  for (const auto& [sections, stateless] : std::vector<std::pair<std::vector<std::int64_t>, bool>>{
           {{4, 2, 2, 1}, false}, {{8}, false}, {{4, 2, 2, 1}, true}, {{8}, true}}) {
    auto bad = MakeInstance(ref(sections, stateless), kFacts, Site::kLayer, 0, 1);
    EXPECT_TRUE(!bad.has_value() || !bad->def->shapes(*bad).has_value());
  }
}

TEST(ComponentsTest, DenseAttentionValueScaleAndOutputBiasMatchesReference) {
  const std::vector<std::uint64_t> cells{32, 32};
  auto in = MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N("normal")), P("rope_dims", I(32)), P("rope_base", R(10000.0)),
         P("rope_scale", R(1.0)), P("value_scale", R(0.707)), P("output_bias", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  EXPECT_EQ(shapes->size(), 6U);
  // Roles: kNorm (0), kQ (1), kK (2), kV (3), kOutput (4), kOutputBias (16)
  std::vector<format::TensorFormat> formats(17);
  formats[0] = Vector(kWidth);
  formats[1] = Matrix(Encoding::kF32, kWidth, 128);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, kWidth, 64);
  formats[4] = Matrix(Encoding::kF32, 128, kWidth);
  formats[16] = Vector(kWidth);
  Compare(*in, formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance);
  auto g = BuildComponent(*in, AttentionSteps(32)[0].shape, formats, cells);
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_GE(CountIn(g->step.graph, ir::Op::kScale), 1U);
}

TEST(ComponentsTest, FfnUngatedSquaredReluMatchesReference) {
  auto in = MakeInstance(
      C("ffn.glu", {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("relu2")),
                    P("ungated", ParamValue(true)), P("hidden", I(64))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  EXPECT_EQ(shapes->size(), 3U);
  // Roles: kNorm (0), kUp (2), kDown (3)
  std::vector<format::TensorFormat> formats(4);
  formats[0] = Vector(kWidth);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, 64, kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 0, 1), Seg(1, 2, 7, 0, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 0, 1)}}},
  };
  Compare(*in, formats, {}, steps, 1e-4);
  auto g = BuildComponent(*in, steps[0].shape, formats, {});
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kGlu), 0U);
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kMatMul), 2U);
}

TEST(ComponentsTest, MoeLatentAndUngatedSquaredReluWithSigmoidBiasMatchesReference) {
  constexpr std::uint64_t kLatentDim = 32;
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 16;
  auto in = MakeInstance(
      C("ffn.moe", {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("relu2")),
                    P("ungated", ParamValue(true)), P("latent_dim", I(kLatentDim)),
                    P("hidden", I(0)), P("experts", I(kExperts)), P("used", I(2)),
                    P("expert_hidden", I(kExpertHidden)), P("router", N("sigmoid_topk")),
                    P("router_bias", ParamValue(true)), P("router_input", N("stream"))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  // Roles:
  // kNorm (0): {kWidth}
  // kRouter (5): {kWidth, kExperts}
  // kDownExperts (11): {kExpertHidden, kLatentDim, kExperts}
  // kLatentIn (20): {kWidth, kLatentDim}
  // kLatentOut (21): {kLatentDim, kWidth}
  // kUpExperts (10): {kLatentDim, kExpertHidden, kExperts}
  // kRouterBias (19): {kExperts}
  std::vector<format::TensorFormat> formats(22);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[10] = Matrix3(Encoding::kF32, kLatentDim, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kF32, kExpertHidden, kLatentDim, kExperts);
  formats[19] = Vector(kExperts);
  formats[20] = Matrix(Encoding::kF32, kWidth, kLatentDim);
  formats[21] = Matrix(Encoding::kF32, kLatentDim, kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 0, 1), Seg(1, 2, 7, 0, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 0, 1)}}},
  };
  Compare(*in, formats, {}, steps, 1e-4);
  auto g = BuildComponent(*in, steps[0].shape, formats, {});
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kRoute), 1U);
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kExpertReduce), 1U);
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kMatMulId), 2U);
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kGlu), 0U);
}

TEST(ComponentsTest, MoeScaleExpertInputMatchesReference) {
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 32;
  auto in = MakeInstance(
      C("ffn.moe", {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("silu")),
                    P("hidden", I(0)), P("experts", I(kExperts)), P("used", I(2)),
                    P("expert_hidden", I(kExpertHidden)), P("router", N("softmax_topk")),
                    P("router_input", N("stream")), P("scale_expert_input", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  // Roles:
  // kNorm (0): {kWidth}
  // kRouter (5): {kWidth, kExperts}
  // kDownExperts (11): {kExpertHidden, kWidth, kExperts}
  // kGateExperts (9): {kWidth, kExpertHidden, kExperts}
  // kUpExperts (10): {kWidth, kExpertHidden, kExperts}
  std::vector<format::TensorFormat> formats(12);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[9] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[10] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kF32, kExpertHidden, kWidth, kExperts);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 0, 1), Seg(1, 2, 7, 0, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 0, 1)}}},
  };
  Compare(*in, formats, {}, steps, 1e-4);
  auto g = BuildComponent(*in, steps[0].shape, formats, {});
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kRoute), 1U);
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kExpertReduce), 1U);
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kMatMulId), 3U);
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kGlu), 1U);
}

TEST(ComponentsTest, MlaLoraAndRoPeMatchesReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 16;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
  auto in = MakeInstance(
      C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
                          P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
                          P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)),
                          P("v_dim", I(kVDim)), P("rope_base", R(10000.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(10);
  formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
  formats[2] = Vector(kQLoraRank);
  formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
  formats[5] = Vector(kKvLoraRank);
  formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[8] = Vector(kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  const std::array<std::uint64_t, 2> cells{256, 256};
  Compare(*in, formats, cells, steps, 1e-4);
}

TEST(ComponentsTest, MlaNoPeMatchesReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 32;
  constexpr std::uint64_t kQkRopeDim = 0;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim;
  auto in = MakeInstance(
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
         P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
         P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(10);
  formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
  formats[2] = Vector(kQLoraRank);
  formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank);
  formats[5] = Vector(kKvLoraRank);
  formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[8] = Vector(kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  const std::array<std::uint64_t, 2> cells{256, 256};
  Compare(*in, formats, cells, steps, 1e-4);
}

TEST(ComponentsTest, MlaDirectQueryMatchesReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 0;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 16;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
  auto in = MakeInstance(
      C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
                          P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
                          P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)),
                          P("v_dim", I(kVDim)), P("rope_base", R(10000.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(10);
  formats[0] = Matrix(Encoding::kF32, kWidth, kHeads * kQkDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
  formats[5] = Vector(kKvLoraRank);
  formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[8] = Vector(kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  const std::array<std::uint64_t, 2> cells{256, 256};
  Compare(*in, formats, cells, steps, 1e-4);
}

TEST(ComponentsTest, KdaPrefillDecodeMultiSegmentAndVerifyCommitMatchReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kHeadDim = 16;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kFRank = 8;
  constexpr std::uint64_t kGRank = 8;
  constexpr std::uint64_t kHd = kHeads * kHeadDim;
  const std::array<std::string, 1> folded_a{"ssm.a_neg_exp"};
  StageFacts folded_facts = kFacts;
  folded_facts.folds = folded_a;
  const auto kda_cfg =
      C("attention.kda",
        {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(kHeadDim)), P("heads", I(kHeads)),
         P("f_rank", I(kFRank)), P("g_rank", I(kGRank)), P("gate_lower_bound", R(-5.0))});
  // Exclusivity guard: a_log=false without ssm.a_neg_exp fold, and a_log=true with fold, both fail.
  EXPECT_FALSE(MakeInstance(kda_cfg, kFacts, Site::kLayer, 0, 1).has_value());
  EXPECT_FALSE(
      MakeInstance(
          C("attention.kda", {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(kHeadDim)),
                              P("heads", I(kHeads)), P("f_rank", I(kFRank)), P("g_rank", I(kGRank)),
                              P("gate_lower_bound", R(-5.0)), P("a_log", ParamValue(true))}),
          folded_facts, Site::kLayer, 0, 1)
          .has_value());
  auto in = MakeInstance(kda_cfg, folded_facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(17);
  formats[0] = Matrix(Encoding::kF32, kWidth, kHd);
  formats[1] = Matrix(Encoding::kF32, kWidth, kHd);
  formats[2] = Matrix(Encoding::kF32, kWidth, kHd);
  formats[3] = Matrix(Encoding::kF32, kConv, kHd);
  formats[4] = Matrix(Encoding::kF32, kConv, kHd);
  formats[5] = Matrix(Encoding::kF32, kConv, kHd);
  formats[6] = Matrix(Encoding::kF32, kWidth, kFRank);
  formats[7] = Matrix(Encoding::kF32, kFRank, kHd);
  formats[8] = Vector(kHd);
  formats[9] = Vector(kHeads);
  formats[10] = Matrix(Encoding::kF32, kWidth, kHeads);
  formats[11] = Matrix(Encoding::kF32, kWidth, kGRank);
  formats[12] = Matrix(Encoding::kF32, kGRank, kHd);
  formats[13] = Vector(kHeadDim);
  formats[14] = Matrix(Encoding::kF32, kHd, kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 0, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 0, 1)}}},
      {.shape = {.segments = {Seg(0, 2, 4, 0, 2), Seg(1, 3, 0, 0, 3)}}},
  };
  const std::array<std::uint64_t, 2> fixed_cells{1, 1};
  Compare(*in, formats, fixed_cells, steps, 1e-4);

  // Verify + Commit execution: verify 4 rows (segment 0) and 3 rows (segment 1),
  // commit 2 kept rows (segment 0) and 3 kept rows (segment 1), and check that
  // committed conv and recurrent states match a plain step of those kept rows
  // for both unfused (Kimi-Linear) and fused_qkv (GLM-5.3) layouts.
  for (const bool fused_qkv : {false, true}) {
    SCOPED_TRACE(fused_qkv ? "fused_qkv=true" : "fused_qkv=false");
    std::vector<Param> params{
        P("conv", I(kConv)),
        P("eps", R(1e-6)),
        P("head_dim", I(kHeadDim)),
        P("heads", I(kHeads)),
        P("f_rank", I(kFRank)),
        P("g_rank", I(kGRank)),
        P("gate_lower_bound", R(-5.0)),
    };
    if (fused_qkv) params.push_back(P("fused_qkv", ParamValue(true)));
    const ComponentRef comp = C("attention.kda", std::move(params));
    auto inst = MakeInstance(comp, folded_facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    const auto role_shapes = inst->def->shapes(*inst);
    ASSERT_TRUE(role_shapes.has_value());
    std::vector<format::TensorFormat> fmts(inst->def->roles.size(), Vector(1));
    std::vector<std::vector<float>> wvals(inst->def->roles.size());
    std::mt19937 rng(fused_qkv ? 912U : 911U);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    for (const RoleShape& r : *role_shapes) {
      const format::Shape sh{.ne = r.ne, .rank = r.rank};
      fmts[r.role] = ir::Dense(Encoding::kF32, sh);
      wvals[r.role].resize(ir::Elements(sh));
      for (float& x : wvals[r.role]) x = 0.25F * u(rng);
    }

    auto run_step =
        [&](const StepGraph& step, const planner::StepShape& shape,
            const std::vector<ir::TensorId>& w_leaves,
            const std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<float>>& state_in,
            const std::vector<float>& stream,
            const std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>,
                           std::vector<float>>& saved_in,
            std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<float>>& state_out,
            std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>>&
                saves_out) {
          auto exec = ref::Executor::Create(step.graph);
          ASSERT_TRUE(exec.has_value()) << exec.error().detail;
          for (std::size_t r = 0; r < w_leaves.size(); ++r) {
            if (w_leaves[r].valid()) ASSERT_TRUE(exec->BindValues(w_leaves[r], wvals[r]));
          }
          for (const StepState& st : step.state) {
            const std::uint8_t slot = shape.segments.at(st.ref.segment).slot;
            const auto it = state_in.find({slot, st.ref.tensor});
            if (it != state_in.end()) {
              ASSERT_TRUE(exec->BindValues(st.tensor, it->second));
            } else {
              std::vector<float> zeros(ir::Elements(step.graph.tensor(st.tensor).shape()), 0.0F);
              ASSERT_TRUE(exec->BindValues(st.tensor, zeros));
            }
          }
          for (const StepInput& inp : step.inputs) {
            if (inp.kind == InputKind::kStream) {
              ASSERT_TRUE(exec->BindValues(inp.tensor, stream));
            } else if (inp.kind == InputKind::kCommitRows) {
              const auto it = saved_in.find({inp.component, inp.what, inp.segment});
              ASSERT_NE(it, saved_in.end()) << "missing saved " << inp.what;
              ASSERT_TRUE(exec->BindValues(inp.tensor, it->second));
            } else {
              auto vals = InputValues(inp, shape, {});
              ASSERT_TRUE(vals.has_value()) << vals.error();
              ASSERT_TRUE(exec->BindInts(inp.tensor, *vals));
            }
          }
          auto ran = exec->Run();
          ASSERT_TRUE(ran.has_value()) << ran.error().detail;
          state_out.clear();
          for (const StepState& st : step.state) {
            const std::uint8_t slot = shape.segments.at(st.ref.segment).slot;
            auto vals = exec->Values(st.tensor);
            ASSERT_TRUE(vals.has_value());
            state_out[{slot, st.ref.tensor}] = *vals;
          }
          saves_out.clear();
          for (const CommitSave& sv : step.saves) {
            auto vals = exec->Values(sv.tensor);
            ASSERT_TRUE(vals.has_value());
            saves_out[{sv.component, sv.what, sv.segment}] = *vals;
          }
        };

    const auto rand_stream = [&](std::uint32_t rows) {
      std::vector<float> s(kWidth * rows);
      for (float& x : s) x = 1.5F * u(rng);
      return s;
    };
    std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<float>> start_state;
    std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> unused_saves;
    const planner::StepShape prefill{.segments = {Seg(0, 5, 0, 0, 1), Seg(1, 3, 0, 0, 1)}};
    auto prefill_g = BuildComponent(*inst, prefill, fmts, fixed_cells);
    ASSERT_TRUE(prefill_g.has_value()) << prefill_g.error();
    run_step(prefill_g->step, prefill, prefill_g->weights, {}, rand_stream(8), {}, start_state,
             unused_saves);

    const planner::StepShape verify_shape{
        .phase = planner::Phase::kVerify,
        .segments = {Seg(0, 4, 5, 0, 4), Seg(1, 3, 3, 0, 3)},
    };
    auto verify_g = BuildComponent(*inst, verify_shape, fmts, fixed_cells);
    ASSERT_TRUE(verify_g.has_value()) << verify_g.error();
    EXPECT_EQ(verify_g->step.saves.size(), 8U);
    EXPECT_NE(inst->def->commit, nullptr);
    const std::vector<float> verify_rows = rand_stream(7);
    std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<float>> verified_state;
    std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> saves;
    run_step(verify_g->step, verify_shape, verify_g->weights, start_state, verify_rows, {},
             verified_state, saves);
    EXPECT_EQ(verified_state, start_state);

    spec::ModelSpec spec{.stages = {{.name = "target",
                                     .embedding = C("embedding.token", {}),
                                     .stream = {.streams = 1, .width = kWidth},
                                     .layers = {{.components = {comp}}},
                                     .folds = {"ssm.a_neg_exp"}}}};
    const auto layout = StageLayout(spec, 0, 64, 8);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const planner::StepShape kept{.segments = {Seg(0, 2, 5, 0, 0), Seg(1, 3, 3, 0, 0)}};
    auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
    ASSERT_TRUE(commit.has_value()) << commit.error();
    const auto instances = InstancesOf(spec, 0);
    ASSERT_TRUE(instances.has_value());
    const std::uint16_t commit_comp = instances->layers[0][0].index;
    std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> kept_saves;
    for (const auto& [key, values] : saves) {
      const auto& [lone, what, seg] = key;
      const std::uint64_t width = what == "beta" ? kHeads : (what == "gate" ? kHd : 3 * kHd);
      const std::uint32_t keep = kept.segments.at(seg).rows;
      kept_saves[{commit_comp, what, seg}] = std::vector<float>(
          values.begin(), values.begin() + static_cast<std::ptrdiff_t>(width * keep));
    }
    std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<float>> committed_state;
    run_step(*commit, kept, {}, start_state, {}, kept_saves, committed_state, unused_saves);

    const planner::StepShape plain{.segments = {Seg(0, 2, 5, 0, 2), Seg(1, 3, 3, 0, 3)}};
    auto plain_g = BuildComponent(*inst, plain, fmts, fixed_cells);
    ASSERT_TRUE(plain_g.has_value()) << plain_g.error();
    std::vector<float> kept_stream(verify_rows.begin(), verify_rows.begin() + (2 * kWidth));
    kept_stream.insert(kept_stream.end(), verify_rows.begin() + (4 * kWidth), verify_rows.end());
    std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<float>> want_state;
    run_step(plain_g->step, plain, plain_g->weights, start_state, kept_stream, {}, want_state,
             unused_saves);
    ASSERT_EQ(committed_state.size(), want_state.size());
    for (const auto& [key, got] : committed_state) {
      const auto& want = want_state.at(key);
      ASSERT_EQ(got.size(), want.size());
      for (std::size_t i = 0; i < got.size(); ++i) {
        EXPECT_NEAR(got[i], want[i], 1e-5F)
            << "slot=" << int{key.first} << " tensor=" << key.second << " idx=" << i;
      }
    }
  }
}

TEST(ComponentsTest, Mamba2PrefillDecodeMultiSegmentAndVerifyCommitMatchReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kHeadDim = 16;
  constexpr std::uint64_t kStateSize = 16;
  constexpr std::uint64_t kGroups = 2;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kDInner = kHeads * kHeadDim;
  constexpr std::uint64_t kConvCh = kDInner + 2 * kGroups * kStateSize;
  constexpr std::uint64_t kTot = kDInner + kConvCh + kHeads;
  auto in = MakeInstance(
      C("attention.mamba2", {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(kHeadDim)),
                             P("heads", I(kHeads)), P("state_size", I(kStateSize)),
                             P("groups", I(kGroups)), P("conv_bias", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(10);
  formats[0] = Matrix(Encoding::kF32, kWidth, kTot);
  formats[1] = Matrix(Encoding::kF32, kConv, kConvCh);
  formats[2] = Vector(kConvCh);
  formats[3] = Vector(kHeads);
  formats[4] = Vector(kHeads);
  formats[5] = Vector(kHeads);
  formats[6] = Vector(kDInner);
  formats[7] = Matrix(Encoding::kF32, kDInner, kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 0, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 0, 1)}}},
      {.shape = {.segments = {Seg(0, 2, 4, 0, 2), Seg(1, 3, 0, 0, 3)}}},
  };
  const std::array<std::uint64_t, 2> fixed_cells{1, 1};
  Compare(*in, formats, fixed_cells, steps, 1e-4);

  const planner::StepShape verify_shape{
      .phase = planner::Phase::kVerify,
      .segments = {Seg(0, 4, 0, 0, 4)},
  };
  auto g = BuildComponent(*in, verify_shape, formats, fixed_cells);
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_EQ(g->step.saves.size(), 3U);
  EXPECT_NE(in->def->commit, nullptr);

  // 4-segment joined_prefill: balanced binary-tree Concat (64+64, 64+64, 128+128
  // instead of a quadratic 64+64, 128+64, 192+64 chain) and per-segment dt/gate
  // so SsmChunkMatch fuses dt+gate on every prefill segment.
  const planner::StepShape joined_prefill{
      .segments = {Seg(0, 64, 0, 0, 64), Seg(1, 64, 0, 0, 64), Seg(2, 64, 0, 0, 64),
                   Seg(3, 64, 0, 0, 64)},
  };
  auto jp = BuildComponent(*in, joined_prefill, formats, fixed_cells);
  ASSERT_TRUE(jp.has_value()) << jp.error();
  std::vector<std::pair<std::uint64_t, std::uint64_t>> dim2_concats;
  int softplus_nodes = 0;
  for (const auto& node : jp->step.graph.nodes()) {
    if (node.key == ir::Primitive(ir::Op::kConcat) && node.Params<ir::ConcatParams>().dim == 2) {
      dim2_concats.emplace_back(jp->step.graph.tensor(node.src[0]).ne(2),
                                jp->step.graph.tensor(node.src[1]).ne(2));
    }
    if (node.key == ir::Primitive(ir::Op::kUnary) &&
        node.Params<ir::UnaryParams>().fn == ir::UnaryFn::kSoftplus) {
      ++softplus_nodes;
    }
  }
  ASSERT_EQ(dim2_concats.size(), 3U);
  EXPECT_EQ(dim2_concats[0], (std::pair<std::uint64_t, std::uint64_t>{64, 64}));
  EXPECT_EQ(dim2_concats[1], (std::pair<std::uint64_t, std::uint64_t>{64, 64}));
  EXPECT_EQ(dim2_concats[2], (std::pair<std::uint64_t, std::uint64_t>{128, 128}));
  EXPECT_EQ(softplus_nodes, 4);
}

TEST(ComponentsTest, Mamba2SSDRectangularMatchesReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kHeadDim = 64;
  constexpr std::uint64_t kStateSize = 128;
  constexpr std::uint64_t kGroups = 2;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kDInner = kHeads * kHeadDim;
  constexpr std::uint64_t kConvCh = kDInner + 2 * kGroups * kStateSize;
  constexpr std::uint64_t kTot = kDInner + kConvCh + kHeads;
  auto in = MakeInstance(
      C("attention.mamba2",
        {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(kHeadDim)), P("heads", I(kHeads)),
         P("state_size", I(kStateSize)), P("groups", I(kGroups)), P("conv_bias", ParamValue(true)),
         P("dt_min", R(0.001)), P("dt_max", R(0.1))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(10);
  formats[0] = Matrix(Encoding::kF32, kWidth, kTot);
  formats[1] = Matrix(Encoding::kF32, kConv, kConvCh);
  formats[2] = Vector(kConvCh);
  formats[3] = Vector(kHeads);
  formats[4] = Vector(kHeads);
  formats[5] = Vector(kHeads);
  formats[6] = Vector(kDInner);
  formats[7] = Matrix(Encoding::kF32, kDInner, kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 0, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 0, 1)}}},
      {.shape = {.segments = {Seg(0, 2, 4, 0, 2), Seg(1, 3, 0, 0, 3)}}},
  };
  const std::array<std::uint64_t, 2> fixed_cells{1, 1};
  Compare(*in, formats, fixed_cells, steps, 1e-4);
}

TEST(ComponentsTest, Mamba2Q16_0StateContractAndOverride) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kHeadDim = 64;
  constexpr std::uint64_t kStateSize = 128;
  constexpr std::uint64_t kGroups = 2;
  constexpr std::uint64_t kConv = 4;

  // 1. state_size == 128 defaults to Q16_0 (260 B per 128-element row).
  auto in_default =
      MakeInstance(C("attention.mamba2", {P("conv", I(kConv)), P("eps", R(1e-6)),
                                          P("head_dim", I(kHeadDim)), P("heads", I(kHeads)),
                                          P("state_size", I(kStateSize)), P("groups", I(kGroups))}),
                   kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in_default.has_value()) << in_default.error();
  const auto st_default = in_default->def->state(*in_default);
  ASSERT_EQ(st_default.tensors.size(), 2U);
  EXPECT_EQ(st_default.tensors[1].encoding, Encoding::kQ16_0);
  EXPECT_EQ(st_default.tensors[1].cell_bytes, kHeads * kHeadDim * 260U);

  // 2. state_size != 128 defaults to F32 and rejects explicit q16_0.
  auto in_small =
      MakeInstance(C("attention.mamba2",
                     {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(16)),
                      P("heads", I(kHeads)), P("state_size", I(16)), P("groups", I(kGroups))}),
                   kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in_small.has_value()) << in_small.error();
  EXPECT_EQ(in_small->def->state(*in_small).tensors[1].encoding, Encoding::kF32);

  auto in_small_q16 = MakeInstance(
      C("attention.mamba2", {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(16)),
                             P("heads", I(kHeads)), P("state_size", I(16)), P("groups", I(kGroups)),
                             P("state_encoding", ParamValue(std::string("q16_0")))}),
      kFacts, Site::kLayer, 0, 1);
  EXPECT_FALSE(in_small_q16.has_value());

  // 3. ApplyRecurrentStateEncoding switches Mamba2 between f32, f16, and default q16_0
  //    without leaving a state_encoding param when restored to default q16_0.
  spec::ModelSpec model{};
  model.stages.push_back(spec::Stage{});
  model.stages[0].layers.push_back(spec::Layer{});
  model.stages[0].layers[0].components.push_back(
      C("attention.mamba2",
        {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(kHeadDim)), P("heads", I(kHeads)),
         P("state_size", I(kStateSize)), P("groups", I(kGroups))}));
  ASSERT_TRUE(ApplyRecurrentStateEncoding(model, Encoding::kF32).has_value());
  {
    const auto* p = model.stages[0].layers[0].components[0].Find("state_encoding");
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(p->value, ParamValue(std::string("f32")));
  }
  ASSERT_TRUE(ApplyRecurrentStateEncoding(model, Encoding::kF16).has_value());
  {
    const auto* p = model.stages[0].layers[0].components[0].Find("state_encoding");
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(p->value, ParamValue(std::string("f16")));
  }
  ASSERT_TRUE(ApplyRecurrentStateEncoding(model, Encoding::kQ16_0).has_value());
  EXPECT_EQ(model.stages[0].layers[0].components[0].Find("state_encoding"), nullptr);

  // 4. Explicit f32 and f16 state encodings match Reference.
  const std::uint64_t d_inner = kHeads * kHeadDim;
  const std::uint64_t conv_ch = d_inner + 2 * kGroups * kStateSize;
  const std::uint64_t tot = d_inner + conv_ch + kHeads;
  std::vector<format::TensorFormat> formats(10);
  formats[0] = Matrix(Encoding::kF32, kWidth, tot);
  formats[1] = Matrix(Encoding::kF32, kConv, conv_ch);
  formats[2] = Vector(conv_ch);
  formats[3] = Vector(kHeads);
  formats[4] = Vector(kHeads);
  formats[5] = Vector(kHeads);
  formats[6] = Vector(d_inner);
  formats[7] = Matrix(Encoding::kF32, d_inner, kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 2, 0, 1)}}},
  };
  const std::array<std::uint64_t, 2> fixed_cells{1, 1};
  for (const std::string_view enc : {"f32", "f16"}) {
    auto in = MakeInstance(
        C("attention.mamba2",
          {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(kHeadDim)),
           P("heads", I(kHeads)), P("state_size", I(kStateSize)), P("groups", I(kGroups)),
           P("conv_bias", ParamValue(true)), P("state_encoding", ParamValue(std::string(enc)))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    Compare(*in, formats, fixed_cells, steps, 1e-3);
  }
}

TEST(ComponentsTest, MlaSplitKvBMatchesReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 16;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
  auto in = MakeInstance(
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
         P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
         P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
         P("rope_base", R(10000.0)), P("split_kv_b", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(12);
  formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
  formats[2] = Vector(kQLoraRank);
  formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
  formats[5] = Vector(kKvLoraRank);
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[8] = Vector(kWidth);
  formats[10] = Matrix3(Encoding::kF32, kQkNopeDim, kKvLoraRank, kHeads);
  formats[11] = Matrix3(Encoding::kF32, kKvLoraRank, kVDim, kHeads);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  const std::array<std::uint64_t, 1> cells{256};
  Compare(*in, formats, cells, steps, 1e-4);
}

// Mistral Small 4's Llama 4 query scale (attn_temp_scale over attn_temp_length): the whole query
// times 1 + scale * log(1 + floor(pos / length)), in the latent (split k_b/v_b) and the expanded
// (merged kv_b) layouts, over a step whose rows cross a bucket and a step inside the next one. The
// graph is keyed by the rows' bucket, constant up to the announced next position.
TEST(ComponentsTest, MlaQueryTemperatureMatchesReferenceAndKeysByBucket) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 16;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
  for (const bool split : {true, false}) {
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
           P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
           P("rope_base", R(10000.0)), P("split_kv_b", ParamValue(split)),
           P("attn_temp_scale", R(0.5)), P("attn_temp_length", I(2))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    std::vector<format::TensorFormat> formats(12);
    formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
    formats[2] = Vector(kQLoraRank);
    formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
    formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
    formats[5] = Vector(kKvLoraRank);
    formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
    formats[8] = Vector(kWidth);
    if (split) {
      formats[10] = Matrix3(Encoding::kF32, kQkNopeDim, kKvLoraRank, kHeads);
      formats[11] = Matrix3(Encoding::kF32, kKvLoraRank, kVDim, kHeads);
    } else {
      formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
    }
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 5, 0, 256, 5)}}},
        {.shape = {.segments = {Seg(0, 1, 5, 256, 1)}}},
    };
    if (split) {
      const std::array<std::uint64_t, 1> cells{256};
      Compare(*in, formats, cells, steps, 1e-4);
    } else {
      const std::array<std::uint64_t, 2> cells{256, 256};
      Compare(*in, formats, cells, steps, 1e-4);
    }
    // A mixed batch: slot 0's decode row folds its temperature into its attention while slot 1's
    // prefill crosses buckets (its rows scaled at a non-zero row offset).
    {
      const std::vector<Step> mixed{
          {.shape = {.segments = {Seg(0, 1, 5, 256, 1), Seg(1, 4, 0, 256, 4)}}},
      };
      if (split) {
        const std::array<std::uint64_t, 1> cells{256};
        Compare(*in, formats, cells, mixed, 1e-4);
      } else {
        const std::array<std::uint64_t, 2> cells{256, 256};
        Compare(*in, formats, cells, mixed, 1e-4);
      }
    }
    // A segment inside one bucket (the decode row at 5: bucket 2, 1 + 0.5 ln 3) takes its
    // temperature in the attention's softmax scale, with no Scale on the query.
    {
      const std::vector<std::uint64_t> cells(split ? 1 : 2, 256);
      auto g = BuildComponent(*in, steps[1].shape, formats, cells);
      ASSERT_TRUE(g.has_value()) << g.error();
      bool attention = false;
      for (const ir::Node& n : g->step.graph.nodes()) {
        EXPECT_NE(n.key.op, ir::Op::kScale);
        if (n.key.op != ir::Op::kAttention) continue;
        attention = true;
        EXPECT_NEAR(n.Params<ir::AttnParams>().scale,
                    static_cast<float>((1.0 + 0.5 * std::log(3.0)) /
                                       std::sqrt(static_cast<double>(kQkDim))),
                    1e-6F);
      }
      EXPECT_TRUE(attention);
    }

    ASSERT_NE(in->def->shape_parameters, nullptr);
    const auto fact = [&](std::uint32_t rows, std::uint32_t past) {
      std::array<std::uint64_t, 1> word{};
      model::ShapeParameterSink fill(word);
      in->def->shape_parameters(in->def->shape_geometry(*in), rows, past, 256, fill);
      EXPECT_TRUE(fill.Finish().has_value());
      auto observe = model::ShapeParameterSink::Observe(past, 1U << 20U);
      in->def->shape_parameters(in->def->shape_geometry(*in), rows, past, 256, observe);
      const auto next = observe.Next();
      EXPECT_TRUE(next.has_value());
      return std::pair{word[0], next ? next->next : std::nullopt};
    };
    for (const std::uint32_t rows : {1U, 2U, 3U}) {
      for (std::uint32_t past = 0; past < 64; ++past) {
        const auto [value, next] = fact(rows, past);
        ASSERT_TRUE(next.has_value()) << rows << " " << past;
        ASSERT_GT(*next, past);
        if (*next - 1 > past) ASSERT_EQ(fact(rows, *next - 1).first, value) << rows << " " << past;
        ASSERT_NE(fact(rows, *next).first, value) << rows << " " << past;
      }
    }
  }
}

// A read in the capacity's last partial pad (a context that is not a multiple of 256 caps a step's
// read there: F5 review B1) is taken as the whole capacity (StepContext::ReadCells), a count the
// absorbed-MLA kernel accepts; the cells past the read are backed and masked, so the result is the
// reference's.
TEST(ComponentsTest, MlaReadsWholePadsAndMatchesReferenceAtARaggedRead) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 16;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
  auto in = MakeInstance(
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
         P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
         P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
         P("rope_base", R(10000.0)), P("split_kv_b", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(12);
  formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
  formats[2] = Vector(kQLoraRank);
  formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
  formats[5] = Vector(kKvLoraRank);
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[8] = Vector(kWidth);
  formats[10] = Matrix3(Encoding::kF32, kQkNopeDim, kKvLoraRank, kHeads);
  formats[11] = Matrix3(Encoding::kF32, kKvLoraRank, kVDim, kHeads);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 300, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 300, 1)}}},
  };
  const std::array<std::uint64_t, 1> cells{512};
  Compare(*in, formats, cells, steps, 1e-4);
}

TEST(ComponentsTest, MlaSplitKvBNoPeMatchesReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 16;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
  auto in = MakeInstance(
      C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
                          P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
                          P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)),
                          P("v_dim", I(kVDim)), P("rope_base", R(10000.0)),
                          P("split_kv_b", ParamValue(true)), P("nope", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(12);
  formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
  formats[2] = Vector(kQLoraRank);
  formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
  formats[5] = Vector(kKvLoraRank);
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[8] = Vector(kWidth);
  formats[10] = Matrix3(Encoding::kF32, kQkNopeDim, kKvLoraRank, kHeads);
  formats[11] = Matrix3(Encoding::kF32, kKvLoraRank, kVDim, kHeads);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  const std::array<std::uint64_t, 1> cells{256};
  Compare(*in, formats, cells, steps, 1e-4);
}

// MLA-MHA: a latent cache's prompt segments in the expanded multi-head form (the read cells'
// latents through kv_b into per-head K/V, then MHA; components/mla.cc ExpandedGroup), forced
// (MlaPrefill::kExpanded), against the independent reference, merged kv_b and split k_b/v_b (both
// Q8_0, decoded to F16; k_b transposed). The memory bound (ExpandedBytes against the absorbed
// form's AbsorbedBytes, with q_full, the outputs and the step's kv_b copies counted) runs step 1
// (256 rows over 256 cells) in one group of four heads and step 2 (256 rows over 512 cells) in two
// groups; step 3 (8 rows) keeps the absorbed form (its bound holds no head) and step 4 decodes
// absorbed; the joined step 5 mixes the forms (one owner's 256 rows expanded, the other's 8
// absorbed and projected by W_vb before the join), its expanded owner at one head a group so both
// queries fit (BoundMixedStep). The graph's attention nodes show which form ran. The expanded
// form rounds its K and V to F16 where the reference keeps them exact (the latent cells are F16 on
// both sides): two roundings in series of 2^-11 each, so its outputs may move by two F16 steps of
// the largest value (2^-10), the bound here. (The pre-registered 2^-11 counted one rounding; at
// this fixture's 192-wide latent it measured 5.1e-4: README.md.)
constexpr double kExpandedTolerance = 1.0 / 1024;
TEST(ComponentsTest, MlaExpandedPrefillMatchesReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 32;
  constexpr std::uint64_t kKvLoraRank = 192;
  constexpr std::uint64_t kQkNopeDim = 32;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
  const ComponentInputs expanded{.mla_prefill = MlaPrefill::kExpanded};
  for (const bool split : {false, true}) {
    SCOPED_TRACE(split ? "split k_b/v_b" : "merged kv_b");
    auto in = MakeInstance(
        C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
                            P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
                            P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)),
                            P("v_dim", I(kVDim)), P("rope_base", R(10000.0)),
                            P("split_kv_b", ParamValue(split)), P("cache", N("latent"))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    std::vector<format::TensorFormat> formats(12);
    formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
    formats[2] = Vector(kQLoraRank);
    formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
    formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
    formats[5] = Vector(kKvLoraRank);
    formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
    formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
    formats[8] = Vector(kWidth);
    formats[10] = Matrix3(Encoding::kQ8_0, kQkNopeDim, kKvLoraRank, kHeads);
    formats[11] = Matrix3(Encoding::kQ8_0, kKvLoraRank, kVDim, kHeads);
    // The query heads of each attention node's keys (1: the absorbed form's latent head).
    const auto key_heads = [&](const planner::StepShape& shape) {
      std::vector<std::uint64_t> heads;
      const std::array<std::uint64_t, 1> cells{768};
      auto graph = BuildComponent(*in, shape, formats, cells, expanded);
      EXPECT_TRUE(graph.has_value()) << graph.error();
      if (!graph) return heads;
      const ir::Graph& g = graph->step.graph;
      for (const auto& node : g.nodes()) {
        if (node.key == ir::Primitive(ir::Op::kAttention))
          heads.push_back(g.tensor(node.src[1]).ne(2));
      }
      return heads;
    };
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 256, 0, 256, 256)}}},
        {.shape = {.segments = {Seg(0, 256, 256, 512, 256)}}},
        {.shape = {.segments = {Seg(0, 8, 512, 768, 8)}}},
        {.shape = {.phase = planner::Phase::kDecode, .segments = {Seg(0, 1, 520, 768, 1)}}},
    };
    using H = std::vector<std::uint64_t>;
    EXPECT_EQ(key_heads(steps[0].shape), (H{4}));
    // Within ExpandedBudget (1.5x the absorbed form's bytes, GLM32K) the four heads run as one
    // group.
    EXPECT_EQ(key_heads(steps[1].shape), (H{4}));
    EXPECT_EQ(key_heads(steps[2].shape), (std::vector<std::uint64_t>{1}));
    EXPECT_EQ(key_heads(steps[3].shape), (std::vector<std::uint64_t>{1}));
    const std::array<std::uint64_t, 1> cells{768};
    Compare(*in, formats, cells, steps, kExpandedTolerance, kF16StateTolerance, {}, false,
            expanded);
    // Two owners joined: one expanded, one absorbed.
    const std::vector<Step> joined{
        {.shape = {.segments = {Seg(0, 256, 0, 256, 256), Seg(1, 8, 0, 256, 8)}}},
    };
    EXPECT_EQ(key_heads(joined[0].shape), (H{4, 1}));
    Compare(*in, formats, cells, joined, kExpandedTolerance, kF16StateTolerance, {}, false,
            expanded);
    // A deeper read splits the heads into groups (two of two), checked against the reference.
    const std::vector<Step> grouped{
        {.shape = {.segments = {Seg(0, 256, 0, 256, 256)}}},
        {.shape = {.segments = {Seg(0, 256, 256, 512, 256)}}},
        {.shape = {.segments = {Seg(0, 256, 512, 768, 256)}}},
    };
    EXPECT_EQ(key_heads(grouped[2].shape), (H{2, 2}));
    Compare(*in, formats, cells, grouped, kExpandedTolerance, kF16StateTolerance, {}, false,
            expanded);
  }
}

// MLA-MHA's general architectural/FLOP crossover (components/mla.cc ExpandedPrefillEligible):
// by default a prompt segment takes the expanded form on arch >= 120 for any MLA geometry with
// qk_dim <= 256, v_dim <= 256, qk_nope_dim + v_dim < 2 * kv_lora_rank, rows >= 512,
// read <= 8 * rows, and lower expanded-than-absorbed FLOPs, within ExpandedBudget.
TEST(ComponentsTest, MlaMeasuredPrefillFollowsTheTable) {
  struct Geometry {
    std::int64_t heads, kv_lora, nope, rope, v;
  };
  const auto expanded = [&](const Geometry& m, const planner::StepShape& shape,
                            std::uint32_t arch) {
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(m.heads)),
           P("q_lora_rank", I(32)), P("kv_lora_rank", I(m.kv_lora)), P("qk_nope_dim", I(m.nope)),
           P("qk_rope_dim", I(m.rope)), P("v_dim", I(m.v)), P("rope_base", R(10000.0)),
           P("split_kv_b", ParamValue(false)), P("cache", N("latent"))}),
        kFacts, Site::kLayer, 0, 1);
    EXPECT_TRUE(in.has_value()) << in.error();
    if (!in) return false;
    const auto u = [](std::int64_t x) { return static_cast<std::uint64_t>(x); };
    std::vector<format::TensorFormat> formats(12);
    formats[1] = Matrix(Encoding::kF32, kWidth, 32);
    formats[2] = Vector(32);
    formats[3] = Matrix(Encoding::kF32, 32, u(m.heads * (m.nope + m.rope)));
    formats[4] = Matrix(Encoding::kF32, kWidth, u(m.kv_lora + m.rope));
    formats[5] = Vector(u(m.kv_lora));
    formats[6] = Matrix(Encoding::kF32, u(m.kv_lora), u(m.heads * (m.nope + m.v)));
    formats[7] = Matrix(Encoding::kF32, u(m.heads * m.v), kWidth);
    formats[8] = Vector(kWidth);
    const std::array<std::uint64_t, 1> cells{40960};
    auto graph = BuildComponent(*in, shape, formats, cells,
                                {.mla_prefill = MlaPrefill::kMeasured, .device_arch = arch});
    EXPECT_TRUE(graph.has_value()) << graph.error();
    if (!graph) return false;
    const ir::Graph& g = graph->step.graph;
    return std::ranges::any_of(g.nodes(), [&](const auto& node) {
      // The expanded form's keys are qk_nope + rope wide, the absorbed form's latent + rope.
      return node.key == ir::Primitive(ir::Op::kAttention) &&
             g.tensor(node.src[1]).ne(0) == static_cast<std::uint64_t>(m.nope + m.rope);
    });
  };
  const auto from_start = [](std::uint32_t rows) {
    return planner::StepShape{.segments = {Seg(0, rows, 0, rows, rows)}};
  };
  // Mistral Small 4's geometry (expanded K 128 / V 128, kv_lora 256).
  const Geometry mistral{.heads = 32, .kv_lora = 256, .nope = 64, .rope = 64, .v = 128};
  EXPECT_TRUE(expanded(mistral, from_start(512), 121));
  EXPECT_TRUE(expanded(mistral, from_start(768), 121));
  EXPECT_TRUE(expanded(mistral, from_start(2048), 121));
  EXPECT_TRUE(expanded(mistral, {.segments = {Seg(0, 4096, 4096, 8192, 4096)}}, 121));
  EXPECT_TRUE(expanded(mistral, {.segments = {Seg(0, 4096, 8192, 12288, 4096)}}, 121));
  EXPECT_FALSE(expanded(mistral, from_start(256), 121));  // below 512-row floor
  EXPECT_TRUE(expanded(mistral, from_start(2048), 86));   // kF16Mma capable
  EXPECT_FALSE(expanded(mistral, from_start(2048), 75));  // no kF16Mma
  EXPECT_FALSE(expanded(
      mistral, {.phase = planner::Phase::kDecode, .segments = {Seg(0, 1, 2048, 2049, 1)}}, 121));
  // GLM-4.7-Flash's geometry (expanded K 256 / V 256, kv_lora 512).
  const Geometry glm{.heads = 20, .kv_lora = 512, .nope = 192, .rope = 64, .v = 256};
  EXPECT_TRUE(expanded(glm, from_start(512), 121));
  EXPECT_TRUE(expanded(glm, from_start(2048), 121));
  EXPECT_TRUE(expanded(glm, from_start(3072), 121));
  EXPECT_TRUE(expanded(glm, from_start(4096), 121));
  EXPECT_FALSE(expanded(glm, from_start(256), 121));
  EXPECT_TRUE(expanded(glm, from_start(2048), 86));
  EXPECT_FALSE(expanded(glm, from_start(2048), 75));
  EXPECT_TRUE(expanded(glm, {.segments = {Seg(0, 4096, 4096, 8192, 4096)}}, 121));
  EXPECT_TRUE(expanded(glm, {.segments = {Seg(0, 4096, 28672, 32768, 4096)}}, 121));
  // read > 8 * rows stays absorbed.
  EXPECT_FALSE(expanded(glm, {.segments = {Seg(0, 4096, 32768, 36864, 4096)}}, 121));
  EXPECT_FALSE(expanded(glm, {.segments = {Seg(0, 2048, 28672, 30720, 2048)}}, 121));
  // Generalization (D-107): DeepSeek-V3-style geometry (heads 128, kv_lora 512, nope 128, v 128)
  // is admitted on arch >= 120 without needing a model-specific table entry.
  const Geometry dsv3{.heads = 128, .kv_lora = 512, .nope = 128, .rope = 64, .v = 128};
  EXPECT_TRUE(expanded(dsv3, from_start(1024), 121));
  // Geometry where expanded attention is wider than 2 * kv_lora stays absorbed
  // (nope != kv_lora so absorbed key width kv_lora+rope != expanded nope+rope).
  const Geometry wide_v{.heads = 16, .kv_lora = 128, .nope = 192, .rope = 64, .v = 128};
  EXPECT_FALSE(expanded(wide_v, from_start(1024), 121));
}

TEST(ComponentsTest, MlaF16Kv32KContextStaysAbsorbedWithinInt32Bounds) {
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kNope = 256;
  constexpr std::uint64_t kV = 256;
  const auto attn_key_width = [&](bool indexer, const planner::StepShape& shape) -> std::uint64_t {
    std::vector<Param> params{P("placement", N("pre")),      P("eps", R(1e-5)),
                              P("heads", I(kHeads)),         P("q_lora_rank", I(64)),
                              P("kv_lora_rank", I(kKvLora)), P("qk_nope_dim", I(kNope)),
                              P("qk_rope_dim", I(0)),        P("v_dim", I(kV)),
                              P("kv_encoding", N("f16")),    P("split_kv_b", ParamValue(false)),
                              P("nope", ParamValue(true)),   P("cache", N("latent"))};
    if (indexer) {
      params.push_back(P("indexer", ParamValue(true)));
      params.push_back(P("index_heads", I(4)));
      params.push_back(P("index_dim", I(64)));
      params.push_back(P("index_topk", I(2048)));
      params.push_back(P("index_kpool", I(4)));
      params.push_back(P("index_select_tail", ParamValue(true)));
    }
    auto in = MakeInstance(C("attention.mla", std::move(params)),
                           {.width = kWidth, .context = 32768}, Site::kLayer, 0, 1);
    EXPECT_TRUE(in.has_value()) << in.error();
    if (!in) return 0;
    const auto shapes = in->def->shapes(*in);
    EXPECT_TRUE(shapes.has_value()) << shapes.error();
    if (!shapes) return 0;
    std::vector<format::TensorFormat> formats(in->def->roles.size(), Vector(kWidth));
    for (const RoleShape& r : *shapes) {
      const auto enc = in->def->roles[r.role].name == "kv_b" ? Encoding::kF16 : Encoding::kF32;
      formats[r.role] = Matrix(enc, r.ne[0], r.ne[1]);
      if (r.rank == 1) formats[r.role] = Vector(r.ne[0]);
    }
    const model::StateContract contract = in->def->state(*in);
    const std::vector<std::uint64_t> cells(contract.tensors.size(), 32768);
    auto graph = BuildComponent(*in, shape, formats, cells,
                                {.mla_prefill = MlaPrefill::kMeasured, .device_arch = 121});
    EXPECT_TRUE(graph.has_value()) << graph.error();
    if (!graph) return 0;
    const ir::Graph& g = graph->step.graph;
    for (const auto& node : g.nodes()) {
      if (node.key == ir::Primitive(ir::Op::kAttention)) return g.tensor(node.src[1]).ne(0);
    }
    return 0;
  };
  // At 8K prefix without overflow, dense causal expands (key width == 256).
  EXPECT_EQ(attn_key_width(false, {.segments = {Seg(0, 8192, 0, 8192, 8192)}}), kNope);
  // At 32K context (rows=8192, read=32768), [512, 64, 32768] * 2B = INT32_MAX + 1; both
  // sparse DSA and dense causal stay absorbed (key width == 512) without overflowing INT32_MAX.
  EXPECT_EQ(attn_key_width(false, {.segments = {Seg(0, 8192, 24576, 32768, 8192)}}), kKvLora);
  EXPECT_EQ(attn_key_width(true, {.segments = {Seg(0, 8192, 24576, 32768, 8192)}}), kKvLora);
  // F16 KV sparse DSA at T=4096, KV=8192 also stays absorbed like FP8.
  EXPECT_EQ(attn_key_width(true, {.segments = {Seg(0, 4096, 4096, 8192, 4096)}}), kKvLora);
}

TEST(ComponentsTest, MlaAbsorbedSplitKvBMatchesUnabsorbed) {
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kQLoraRank = 8;
  constexpr std::uint64_t kKvLoraRank = 8;
  constexpr std::uint64_t kQkNopeDim = 8;
  constexpr std::uint64_t kQkRopeDim = 8;
  constexpr std::uint64_t kVDim = 8;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;

  auto unsplit = MakeInstance(
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
         P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
         P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
         P("rope_base", R(10000.0)), P("split_kv_b", ParamValue(false))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(unsplit.has_value()) << unsplit.error();

  auto split = MakeInstance(
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
         P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
         P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
         P("rope_base", R(10000.0)), P("split_kv_b", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(split.has_value()) << split.error();

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);

  std::vector<float> w_norm(kWidth, 1.0F);
  std::vector<float> w_qa(kWidth * kQLoraRank);
  for (float& x : w_qa) x = dist(rng);
  std::vector<float> w_qa_norm(kQLoraRank, 1.0F);
  std::vector<float> w_qb(kQLoraRank * kHeads * kQkDim);
  for (float& x : w_qb) x = dist(rng);
  std::vector<float> w_kva(kWidth * (kKvLoraRank + kQkRopeDim));
  for (float& x : w_kva) x = dist(rng);
  std::vector<float> w_kva_norm(kKvLoraRank, 1.0F);
  std::vector<float> w_out(kHeads * kVDim * kWidth);
  for (float& x : w_out) x = dist(rng);

  std::vector<float> w_kb(kQkNopeDim * kKvLoraRank * kHeads);
  for (float& x : w_kb) x = dist(rng);
  std::vector<float> w_vb(kKvLoraRank * kVDim * kHeads);
  for (float& x : w_vb) x = dist(rng);

  std::vector<float> w_kvb(kKvLoraRank * kHeads * (kQkNopeDim + kVDim), 0.0F);
  for (std::uint64_t h = 0; h < kHeads; ++h) {
    for (std::uint64_t k_idx = 0; k_idx < kQkNopeDim; ++k_idx) {
      const std::uint64_t col = h * (kQkNopeDim + kVDim) + k_idx;
      for (std::uint64_t j = 0; j < kKvLoraRank; ++j) {
        w_kvb[col * kKvLoraRank + j] =
            w_kb[h * (kKvLoraRank * kQkNopeDim) + j * kQkNopeDim + k_idx];
      }
    }
    for (std::uint64_t m = 0; m < kVDim; ++m) {
      const std::uint64_t col = h * (kQkNopeDim + kVDim) + kQkNopeDim + m;
      for (std::uint64_t j = 0; j < kKvLoraRank; ++j) {
        w_kvb[col * kKvLoraRank + j] = w_vb[h * (kVDim * kKvLoraRank) + m * kKvLoraRank + j];
      }
    }
  }

  RefIO io_unsplit{.instance = &*unsplit};
  io_unsplit.store_row = &ref::StoreStateRow;
  io_unsplit.weights.resize(unsplit->def->roles.size());
  io_unsplit.weights[1] = w_qa;
  io_unsplit.weights[2] = w_qa_norm;
  io_unsplit.weights[3] = w_qb;
  io_unsplit.weights[4] = w_kva;
  io_unsplit.weights[5] = w_kva_norm;
  io_unsplit.weights[6] = w_kvb;
  io_unsplit.weights[7] = w_out;
  io_unsplit.weights[8] = w_norm;

  RefIO io_split{.instance = &*split};
  io_split.store_row = &ref::StoreStateRow;
  io_split.weights.resize(split->def->roles.size());
  io_split.weights[1] = w_qa;
  io_split.weights[2] = w_qa_norm;
  io_split.weights[3] = w_qb;
  io_split.weights[4] = w_kva;
  io_split.weights[5] = w_kva_norm;
  io_split.weights[7] = w_out;
  io_split.weights[8] = w_norm;
  io_split.weights[10] = w_kb;
  io_split.weights[11] = w_vb;

  constexpr std::uint64_t kRows = 4;
  std::vector<double> input_stream(kWidth * kRows);
  for (double& x : input_stream) x = dist(rng);

  io_unsplit.stream = input_stream;
  io_split.stream = input_stream;

  io_unsplit.segments = {{.rows = kRows, .past = 0, .read_cells = kRows, .outputs = true}};
  io_split.segments = {{.rows = kRows, .past = 0, .read_cells = kRows, .outputs = true}};

  io_unsplit.state = {{{std::vector<double>(kRows * kHeads * kQkDim, 0.0),
                        std::vector<double>(kRows * kHeads * kVDim, 0.0)}}};
  io_split.state = {{{std::vector<double>(kRows * (kKvLoraRank + kQkRopeDim), 0.0)}}};

  ASSERT_TRUE(unsplit->def->reference(io_unsplit).has_value());
  ASSERT_TRUE(split->def->reference(io_split).has_value());

  ASSERT_EQ(io_unsplit.stream.size(), io_split.stream.size());
  for (std::size_t i = 0; i < io_unsplit.stream.size(); ++i) {
    EXPECT_NEAR(io_unsplit.stream[i], io_split.stream[i], 1e-3) << "Mismatch at " << i;
  }
}

TEST(ComponentsTest, KdaSsmAImportTransformSqueezes2DTo1D) {
  const auto* t = ImportTransformOf("attention.kda", 1, "a");
  ASSERT_NE(t, nullptr);
  EXPECT_EQ(t->squeeze_rank, 2);
  EXPECT_EQ(t->squeeze_axes, 0b001);
}

TEST(ComponentsTest, DenseAttentionSeparateOutputGateMatchesReference) {
  const std::vector<std::uint64_t> cells{32, 32};
  auto in = MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N("normal")), P("rope_dims", I(32)), P("rope_base", R(10000.0)),
         P("rope_scale", R(1.0)), P("separate_output_gate", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  EXPECT_EQ(shapes->size(), 6U);
  // Roles: kNorm (0), kQ (1), kK (2), kV (3), kOutput (4), kGate (17)
  std::vector<format::TensorFormat> formats(18);
  formats[0] = Vector(kWidth);
  formats[1] = Matrix(Encoding::kF32, kWidth, 128);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, kWidth, 64);
  formats[4] = Matrix(Encoding::kF32, 128, kWidth);
  formats[17] = Matrix(Encoding::kF32, kWidth, 128);
  Compare(*in, formats, cells, AttentionSteps(32), 1e-5, kF16StateTolerance);
  auto g = BuildComponent(*in, AttentionSteps(32)[0].shape, formats, cells);
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_GE(CountIn(g->step.graph, ir::Op::kMatMul), 5U);
}

TEST(ComponentsTest, MoeSwigluOaiAndExpertBiasWithSoftmaxTopkMatchesReference) {
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 16;
  auto in = MakeInstance(
      C("ffn.moe",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("swiglu_oai")),
         P("limit", R(7.0)), P("hidden", I(0)), P("experts", I(kExperts)), P("used", I(2)),
         P("expert_hidden", I(kExpertHidden)), P("router", N("softmax_topk")),
         P("router_bias", ParamValue(true)), P("normalize", ParamValue(true)),
         P("expert_bias", ParamValue(true)), P("router_input", N("stream"))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(25);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[9] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[10] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kF32, kExpertHidden, kWidth, kExperts);
  formats[19] = Vector(kExperts);
  formats[22] = Matrix(Encoding::kF32, kExpertHidden, kExperts);
  formats[23] = Matrix(Encoding::kF32, kExpertHidden, kExperts);
  formats[24] = Matrix(Encoding::kF32, kWidth, kExperts);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 0, 1), Seg(1, 2, 7, 0, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 0, 1)}}},
  };
  Compare(*in, formats, {}, steps, 1e-5);
  auto g = BuildComponent(*in, steps[0].shape, formats, {});
  ASSERT_TRUE(g.has_value()) << g.error();
  EXPECT_EQ(CountIn(g->step.graph, ir::Op::kRoute), 1U);
}

TEST(ComponentsTest, LinearHeadScaleAndSoftcapMatchesReference) {
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}},
       .tokens = {4, 0, 19, 7, 3}},
  };
  StageFacts facts = kFacts;
  facts.softcap = 20.0;
  auto head = MakeInstance(C("head.linear", {P("scale", R(0.1961161345243454))}), facts,
                           Site::kOutput, 0, 4);
  ASSERT_TRUE(head.has_value()) << head.error();
  const std::vector<format::TensorFormat> hf{Matrix(Encoding::kF32, kWidth, 40)};
  Compare(*head, hf, {}, rows, 1e-5);
}

TEST(ComponentsTest, MoeExpertBiasGatherBeforeBroadcastNoRepeat) {
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 16;
  auto in = MakeInstance(
      C("ffn.moe",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("swiglu_oai")),
         P("limit", R(7.0)), P("hidden", I(0)), P("experts", I(kExperts)), P("used", I(2)),
         P("expert_hidden", I(kExpertHidden)), P("router", N("softmax_topk")),
         P("router_bias", ParamValue(true)), P("normalize", ParamValue(true)),
         P("expert_bias", ParamValue(true)), P("router_input", N("stream"))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value());
  std::vector<format::TensorFormat> formats(25);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[9] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[10] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kF32, kExpertHidden, kWidth, kExperts);
  formats[19] = Vector(kExperts);
  formats[22] = Matrix(Encoding::kF32, kExpertHidden, kExperts);
  formats[23] = Matrix(Encoding::kF32, kExpertHidden, kExperts);
  formats[24] = Matrix(Encoding::kF32, kWidth, kExperts);

  // Single row (rows = 1)
  const std::vector<Step> step1{
      {.shape = {.segments = {Seg(0, 1, 0, 0, 1)}}},
  };
  auto g1 = BuildComponent(*in, step1[0].shape, formats, {});
  ASSERT_TRUE(g1.has_value()) << g1.error();
  EXPECT_EQ(CountIn(g1->step.graph, ir::Op::kRepeat), 0U);
  Compare(*in, formats, {}, step1, 1e-5);

  // Multi-row (rows = 4)
  const std::vector<Step> step4{
      {.shape = {.segments = {Seg(0, 4, 0, 0, 4)}}},
  };
  auto g4 = BuildComponent(*in, step4[0].shape, formats, {});
  ASSERT_TRUE(g4.has_value()) << g4.error();
  EXPECT_EQ(CountIn(g4->step.graph, ir::Op::kRepeat), 0U);
  Compare(*in, formats, {}, step4, 1e-5);
}

TEST(ComponentsTest, MlaYarnLogMultiplierScaling) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 16;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
  constexpr double kRopeFactor = 2.0;
  constexpr double kYarnLogMultiplier = 0.5;

  auto in = MakeInstance(
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
         P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
         P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
         P("rope_base", R(10000.0)), P("rope_factor", R(kRopeFactor)), P("yarn_context", I(4096)),
         P("yarn_log_multiplier", R(kYarnLogMultiplier)), P("split_kv_b", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  const double mscale = 0.1 * kYarnLogMultiplier * std::log(kRopeFactor) + 1.0;
  const double rope_default_mscale = 0.1 * std::log(kRopeFactor) + 1.0;
  const double expected_scale = (1.0 / std::sqrt(static_cast<double>(kQkDim))) * (mscale * mscale);

  std::vector<format::TensorFormat> formats(12);
  formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
  formats[2] = Vector(kQLoraRank);
  formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
  formats[5] = Vector(kKvLoraRank);
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[8] = Vector(kWidth);
  formats[10] = Matrix3(Encoding::kF32, kQkNopeDim, kKvLoraRank, kHeads);
  formats[11] = Matrix3(Encoding::kF32, kKvLoraRank, kVDim, kHeads);

  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 256, 2)}}},
  };
  const std::array<std::uint64_t, 1> cells{256};
  auto g = BuildComponent(*in, steps[0].shape, formats, cells);
  ASSERT_TRUE(g.has_value()) << g.error();

  bool found_attn = false;
  bool found_rope = false;
  for (const ir::Node& n : g->step.graph.nodes()) {
    if (n.key.op == ir::Op::kAttention) {
      const auto p = n.Params<ir::AttnParams>();
      EXPECT_NEAR(p.scale, static_cast<float>(expected_scale), 1e-6F);
      found_attn = true;
    }
    if (n.key.op == ir::Op::kRope) {
      const auto rp = n.Params<ir::RopeParams>();
      EXPECT_NEAR(rp.attn_factor, static_cast<float>(1.0 / rope_default_mscale), 1e-6F);
      found_rope = true;
    }
  }
  EXPECT_TRUE(found_attn);
  EXPECT_TRUE(found_rope);

  // Verify RotateHeads with inverse_attn_scale = true (attn_factor = 1 / rope_default_mscale)
  // cancels the YaRN magnitude multiplier so the rope tail is unit-norm (not scaled 4x relative to
  // the unrotated nope prefix).
  ir::RopeParams rp_check{};
  rp_check.mode = ir::RopeMode::kNormal;
  rp_check.dims = kQkRopeDim;
  rp_check.base = 10000.0F;
  rp_check.scale = static_cast<float>(1.0 / kRopeFactor);
  rp_check.ext_factor = 1.0F;
  rp_check.attn_factor = static_cast<float>(1.0 / rope_default_mscale);
  rp_check.beta_fast = 32.0F;
  rp_check.beta_slow = 1.0F;
  rp_check.original_context = 4096U;
  std::vector<double> rope_vec(kQkRopeDim, 0.0);
  rope_vec[0] = 1.0;
  defs::RotateHeads(rope_vec, 1, kQkRopeDim, rp_check, {0, 0, 0, 0});
  // At position 0, angle is 0, so cos(0) = 1.0 and sin(0) = 0.0 with unit norm (NOT mscale).
  EXPECT_NEAR(rope_vec[0], 1.0, 1e-6);
  EXPECT_NEAR(rope_vec[1], 0.0, 1e-6);

  Compare(*in, formats, cells, steps, 1e-4);
}

// Mistral 4's plain softmax (plain_softmax): the YaRN multiplier still cancels the RoPE magnitude,
// but the softmax scale stays 1/sqrt(qk_dim), in the graph and in the reference.
TEST(ComponentsTest, MlaPlainSoftmaxKeepsRopeMagnitudeAndPlainScale) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kRank = 16;
  constexpr std::uint64_t kDim = 16;
  constexpr double kRopeFactor = 128.0;
  auto in = MakeInstance(
      C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
                          P("q_lora_rank", I(kRank)), P("kv_lora_rank", I(kRank)),
                          P("qk_nope_dim", I(kDim)), P("qk_rope_dim", I(kDim)), P("v_dim", I(kDim)),
                          P("rope_base", R(10000.0)), P("rope_factor", R(kRopeFactor)),
                          P("yarn_context", I(64)), P("yarn_log_multiplier", R(1.0)),
                          P("plain_softmax", ParamValue(true)), P("split_kv_b", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  std::vector<format::TensorFormat> formats(12);
  formats[1] = Matrix(Encoding::kF32, kWidth, kRank);
  formats[2] = Vector(kRank);
  formats[3] = Matrix(Encoding::kF32, kRank, kHeads * 2 * kDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kRank + kDim);
  formats[5] = Vector(kRank);
  formats[7] = Matrix(Encoding::kF32, kHeads * kDim, kWidth);
  formats[8] = Vector(kWidth);
  formats[10] = Matrix3(Encoding::kF32, kDim, kRank, kHeads);
  formats[11] = Matrix3(Encoding::kF32, kRank, kDim, kHeads);
  const std::vector<Step> steps{{.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}}};
  const std::array<std::uint64_t, 1> cells{256};
  auto g = BuildComponent(*in, steps[0].shape, formats, cells);
  ASSERT_TRUE(g.has_value()) << g.error();
  bool found_attn = false;
  bool found_rope = false;
  for (const ir::Node& n : g->step.graph.nodes()) {
    if (n.key.op == ir::Op::kAttention) {
      EXPECT_NEAR(n.Params<ir::AttnParams>().scale,
                  static_cast<float>(1.0 / std::sqrt(static_cast<double>(2 * kDim))), 1e-7F);
      found_attn = true;
    }
    if (n.key.op == ir::Op::kRope) {
      EXPECT_NEAR(n.Params<ir::RopeParams>().attn_factor,
                  static_cast<float>(1.0 / (0.1 * std::log(kRopeFactor) + 1.0)), 1e-6F);
      found_rope = true;
    }
  }
  EXPECT_TRUE(found_attn);
  EXPECT_TRUE(found_rope);
  Compare(*in, formats, cells, steps, 1e-4);
}

// Mistral 4 consolidated params.json (NVFP4 and EAGLE) sets yarn.apply_scale: false with no
// mscale/mscale_all_dim key, so yarn_log_multiplier is omitted (0). plain_softmax must still
// cancel YaRN's internal 1 + 0.1*ln(factor) RoPE magnitude scaling to 1.0 in both latent and
// expanded cache modes.
TEST(ComponentsTest, MlaPlainSoftmaxCancelsYarnRopeMagnitudeWithoutLogMultiplier) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kRank = 16;
  constexpr std::uint64_t kDim = 16;
  constexpr double kRopeFactor = 128.0;
  const float expected_attn_factor = static_cast<float>(1.0 / (0.1 * std::log(kRopeFactor) + 1.0));
  const float expected_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(2 * kDim)));

  for (const bool expanded : {false, true}) {
    SCOPED_TRACE(expanded ? "expanded" : "latent");
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("q_lora_rank", I(kRank)), P("kv_lora_rank", I(kRank)), P("qk_nope_dim", I(kDim)),
           P("qk_rope_dim", I(kDim)), P("v_dim", I(kDim)), P("rope_base", R(10000.0)),
           P("rope_factor", R(kRopeFactor)), P("yarn_context", I(64)),
           P("plain_softmax", ParamValue(true)), P("split_kv_b", ParamValue(false)),
           P("cache", N(expanded ? "expanded" : "latent"))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    std::vector<format::TensorFormat> formats(12);
    formats[1] = Matrix(Encoding::kF32, kWidth, kRank);
    formats[2] = Vector(kRank);
    formats[3] = Matrix(Encoding::kF32, kRank, kHeads * 2 * kDim);
    formats[4] = Matrix(Encoding::kF32, kWidth, kRank + kDim);
    formats[5] = Vector(kRank);
    formats[6] = Matrix(Encoding::kF32, kRank, kHeads * 2 * kDim);
    formats[7] = Matrix(Encoding::kF32, kHeads * kDim, kWidth);
    formats[8] = Vector(kWidth);
    const std::vector<Step> steps{{.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}}};
    const std::vector<std::uint64_t> cells =
        expanded ? std::vector<std::uint64_t>{256, 256} : std::vector<std::uint64_t>{256};
    auto g = BuildComponent(*in, steps[0].shape, formats, cells);
    ASSERT_TRUE(g.has_value()) << g.error();
    bool found_attn = false;
    int found_rope = 0;
    for (const ir::Node& n : g->step.graph.nodes()) {
      if (n.key.op == ir::Op::kAttention) {
        EXPECT_NEAR(n.Params<ir::AttnParams>().scale, expected_scale, 1e-7F);
        found_attn = true;
      }
      if (n.key.op == ir::Op::kRope) {
        EXPECT_NEAR(n.Params<ir::RopeParams>().attn_factor, expected_attn_factor, 1e-6F);
        ++found_rope;
      }
    }
    EXPECT_TRUE(found_attn);
    EXPECT_GE(found_rope, 1);
    Compare(*in, formats, cells, steps, 1e-4);
  }
}

TEST(ComponentsTest, MlaQ80InvalidGeometryRejected) {
  // Expanded mode: heads * qk_dim is not a multiple of 32
  {
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(1)), P("q_lora_rank", I(16)),
           P("kv_lora_rank", I(16)), P("qk_nope_dim", I(15)),
           P("qk_rope_dim", I(16)),  // qk_dim = 31 (not mult of 32)
           P("v_dim", I(32)), P("kv_encoding", N("q8_0")), P("split_kv_b", ParamValue(false))}),
        kFacts, Site::kLayer, 0, 1);
    EXPECT_FALSE(in.has_value());
    EXPECT_NE(in.error().find("invalid KV cache geometry"), std::string::npos);
  }

  // Latent mode: kv_lora_rank + qk_rope_dim is not a multiple of 32
  {
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
           P("kv_lora_rank", I(15)),  // 15 + 16 = 31 (not mult of 32)
           P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)), P("v_dim", I(16)),
           P("kv_encoding", N("q8_0")), P("split_kv_b", ParamValue(true))}),
        kFacts, Site::kLayer, 0, 1);
    EXPECT_FALSE(in.has_value());
    EXPECT_NE(in.error().find("invalid KV cache geometry"), std::string::npos);
  }
}

// An EXL3 export's padded kv_a (turboderp pads kv_lora_rank + qk_rope_dim outputs to a multiple
// of 128; ExLlamaV3's trim_padded_out reads the first ones): the graph and the reference read the
// first kv_lora_rank + qk_rope_dim outputs, in the latent and the expanded layouts, and any other
// width is refused.
TEST(ComponentsTest, MlaPaddedKvAReadsItsLeadingOutputs) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kRank = 16;
  constexpr std::uint64_t kDim = 16;
  constexpr std::uint64_t kPadded = 128;  // (kRank + kDim) padded to 128
  const auto instance = [&](bool split, std::uint64_t width) {
    return MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("q_lora_rank", I(kRank)), P("kv_lora_rank", I(kRank)), P("qk_nope_dim", I(kDim)),
           P("qk_rope_dim", I(kDim)), P("v_dim", I(kDim)), P("rope_base", R(10000.0)),
           P("split_kv_b", ParamValue(split)),
           P("kv_a_width", I(static_cast<std::int64_t>(width)))}),
        kFacts, Site::kLayer, 0, 1);
  };
  for (const bool split : {true, false}) {
    SCOPED_TRACE(split ? "latent" : "expanded");
    auto in = instance(split, kPadded);
    ASSERT_TRUE(in.has_value()) << in.error();
    std::vector<format::TensorFormat> formats(12);
    formats[1] = Matrix(Encoding::kF32, kWidth, kRank);
    formats[2] = Vector(kRank);
    formats[3] = Matrix(Encoding::kF32, kRank, kHeads * 2 * kDim);
    formats[4] = Matrix(Encoding::kF32, kWidth, kPadded);
    formats[5] = Vector(kRank);
    formats[7] = Matrix(Encoding::kF32, kHeads * kDim, kWidth);
    formats[8] = Vector(kWidth);
    if (split) {
      formats[10] = Matrix3(Encoding::kF32, kDim, kRank, kHeads);
      formats[11] = Matrix3(Encoding::kF32, kRank, kDim, kHeads);
    } else {
      formats[6] = Matrix(Encoding::kF32, kRank, kHeads * 2 * kDim);
    }
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}},
        {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
    };
    if (split) {
      const std::array<std::uint64_t, 1> cells{256};
      Compare(*in, formats, cells, steps, 1e-4);
    } else {
      const std::array<std::uint64_t, 2> cells{256, 256};
      Compare(*in, formats, cells, steps, 1e-4);
    }
  }
  auto bad = instance(true, kRank + kDim + 8);
  std::string error = bad.has_value() ? std::string{} : bad.error();
  if (bad.has_value()) {
    const auto shapes = bad->def->shapes(*bad);
    ASSERT_FALSE(shapes.has_value());
    error = shapes.error();
  }
  EXPECT_NE(error.find("kv_a_width is neither"), std::string::npos) << error;
}

// A query temperature scale without its length is refused, never run with an implied one.
TEST(ComponentsTest, MlaQueryTemperatureWithoutLengthIsRefused) {
  auto in = MakeInstance(
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
         P("kv_lora_rank", I(16)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)),
         P("v_dim", I(16)), P("split_kv_b", ParamValue(true)), P("attn_temp_scale", R(0.1))}),
      kFacts, Site::kLayer, 0, 1);
  std::string error = in.has_value() ? std::string{} : in.error();
  if (in.has_value()) {
    const auto shapes = in->def->shapes(*in);
    ASSERT_FALSE(shapes.has_value());
    error = shapes.error();
  }
  EXPECT_NE(error.find("attn_temp_scale needs a positive attn_temp_length"), std::string::npos)
      << error;
}

// The latent cache serves Q8_0 cells (GLM-F5): they decode to F16 beside
// the tensor-core MLA kernel, and the state contract carries Q8_0 cells.
TEST(ComponentsTest, MlaLatentQ80KvAcceptsQ8Cells) {
  // Q8_0-valid geometry: latent K 32 + 32 and V 32, expanded heads 64 and 32 wide.
  const auto mla = [](bool latent) {
    return C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)),
                               P("q_lora_rank", I(16)), P("kv_lora_rank", I(32)),
                               P("qk_nope_dim", I(32)), P("qk_rope_dim", I(32)), P("v_dim", I(32)),
                               P("kv_encoding", N("q8_0")), P("split_kv_b", ParamValue(latent))});
  };
  auto latent = MakeInstance(mla(true), kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(latent.has_value()) << latent.error();
  const auto contract = latent->def->state(*latent);
  ASSERT_EQ(contract.tensors.size(), 1U);
  EXPECT_EQ(contract.tensors[0].encoding, Encoding::kQ8_0);
  EXPECT_EQ(contract.tensors[0].cell_bytes, 2 * 34U);  // 64 values: two blocks of 34 bytes
  auto expanded = MakeInstance(mla(false), kFacts, Site::kLayer, 0, 1);
  EXPECT_TRUE(expanded.has_value()) << expanded.error();
}

TEST(ComponentsTest, MlaCacheStrategySelection) {
  // 1. "latent" with split_kv_b = true -> 1 state tensor "k"
  {
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
           P("kv_lora_rank", I(16)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)),
           P("v_dim", I(16)), P("cache", N("latent")), P("split_kv_b", ParamValue(true))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    EXPECT_TRUE(in->def->shapes(*in).has_value());
    const auto state = in->def->state(*in);
    ASSERT_EQ(state.tensors.size(), 1U);
    EXPECT_EQ(state.tensors[0].name, "k");
  }

  // 2. "expanded" with split_kv_b = false -> 2 state tensors "k" and "v"
  {
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
           P("kv_lora_rank", I(16)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)),
           P("v_dim", I(16)), P("cache", N("expanded")), P("split_kv_b", ParamValue(false))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    EXPECT_TRUE(in->def->shapes(*in).has_value());
    const auto state = in->def->state(*in);
    ASSERT_EQ(state.tensors.size(), 2U);
    EXPECT_EQ(state.tensors[0].name, "k");
    EXPECT_EQ(state.tensors[1].name, "v");
  }

  // 3. "auto" defaults to split_kv_b
  {
    auto in_split = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
           P("kv_lora_rank", I(16)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)),
           P("v_dim", I(16)), P("cache", N("auto")), P("split_kv_b", ParamValue(true))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in_split.has_value());
    EXPECT_EQ(in_split->def->state(*in_split).tensors.size(), 1U);

    auto in_unsplit = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
           P("kv_lora_rank", I(16)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)),
           P("v_dim", I(16)), P("cache", N("auto")), P("split_kv_b", ParamValue(false))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in_unsplit.has_value());
    EXPECT_EQ(in_unsplit->def->state(*in_unsplit).tensors.size(), 2U);
  }

  // 4. "latent" works with split_kv_b = false (combined kv_b weight sliced into k_b and v_b)
  {
    constexpr std::uint64_t kHeads = 4;
    constexpr std::uint64_t kQLoraRank = 16;
    constexpr std::uint64_t kKvLoraRank = 16;
    constexpr std::uint64_t kQkNopeDim = 16;
    constexpr std::uint64_t kQkRopeDim = 16;
    constexpr std::uint64_t kVDim = 16;
    constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
           P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
           P("cache", N("latent")), P("split_kv_b", ParamValue(false))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    EXPECT_TRUE(in->def->shapes(*in).has_value());
    const auto state = in->def->state(*in);
    ASSERT_EQ(state.tensors.size(), 1U);
    EXPECT_EQ(state.tensors[0].name, "k");

    std::vector<format::TensorFormat> formats(12);
    formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
    formats[2] = Vector(kQLoraRank);
    formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
    formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
    formats[5] = Vector(kKvLoraRank);
    formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
    formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
    formats[8] = Vector(kWidth);
    const std::array<std::uint64_t, 1> cells{32};
    Compare(*in, formats, cells, AttentionSteps(32), 1e-4, kF16StateTolerance);
  }

  // 5. "expanded" works with split_kv_b = true (split k_b and v_b projected into K and V caches)
  {
    constexpr std::uint64_t kHeads = 4;
    constexpr std::uint64_t kQLoraRank = 16;
    constexpr std::uint64_t kKvLoraRank = 16;
    constexpr std::uint64_t kQkNopeDim = 16;
    constexpr std::uint64_t kQkRopeDim = 16;
    constexpr std::uint64_t kVDim = 16;
    constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;
    auto in = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
           P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
           P("cache", N("expanded")), P("split_kv_b", ParamValue(true))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    EXPECT_TRUE(in->def->shapes(*in).has_value());
    const auto state = in->def->state(*in);
    ASSERT_EQ(state.tensors.size(), 2U);
    EXPECT_EQ(state.tensors[0].name, "k");
    EXPECT_EQ(state.tensors[1].name, "v");

    std::vector<format::TensorFormat> formats(12);
    formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
    formats[2] = Vector(kQLoraRank);
    formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
    formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
    formats[5] = Vector(kKvLoraRank);
    formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
    formats[8] = Vector(kWidth);
    formats[10] = Matrix3(Encoding::kF32, kQkNopeDim, kKvLoraRank, kHeads);
    formats[11] = Matrix3(Encoding::kF32, kKvLoraRank, kVDim, kHeads);
    const std::array<std::uint64_t, 2> cells{32, 32};
    Compare(*in, formats, cells, AttentionSteps(32), 1e-4, kF16StateTolerance);
  }

  // 6. "expanded" with Q8_0 kv_encoding rejects per-head dimensions not divisible by 32 even when
  // heads * dim is divisible by 32.
  {
    constexpr std::uint64_t kHeads = 8;
    constexpr std::uint64_t kQLoraRank = 16;
    constexpr std::uint64_t kKvLoraRank = 16;
    constexpr std::uint64_t kQkNopeDim = 12;
    constexpr std::uint64_t kQkRopeDim = 8;  // qk_dim = 20; 8 * 20 = 160 (% 32 == 0), 20 % 32 != 0
    constexpr std::uint64_t kVDim = 32;
    auto in_bad_k = MakeInstance(
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
           P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)),
           P("cache", N("expanded")), P("kv_encoding", N("q8_0"))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_FALSE(in_bad_k.has_value());
    EXPECT_NE(in_bad_k.error().find("invalid KV cache geometry"), std::string::npos);

    auto in_bad_v = MakeInstance(
        C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
                            P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
                            P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)), P("v_dim", I(20)),
                            P("cache", N("expanded")), P("kv_encoding", N("q8_0"))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_FALSE(in_bad_v.has_value());
    EXPECT_NE(in_bad_v.error().find("invalid KV cache geometry"), std::string::npos);
  }

  // 7. FP8 latent KV cache admits only geometries the FP8-to-F16 decoder can unpack
  //    (kv_lora_rank in {256, 512}, qk_rope_dim in {0, 64}).
  {
    const auto make_fp8_latent = [&](std::int64_t kv_lora, std::int64_t rope) {
      return MakeInstance(
          C("attention.mla",
            {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
             P("kv_lora_rank", I(kv_lora)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(rope)),
             P("v_dim", I(16)), P("cache", N("latent")), P("kv_encoding", N("fp8"))}),
          kFacts, Site::kLayer, 0, 1);
    };
    for (const auto [kv_lora, rope] :
         {std::pair{512, 64}, std::pair{256, 64}, std::pair{512, 0}, std::pair{256, 0}}) {
      auto ok = make_fp8_latent(kv_lora, rope);
      EXPECT_TRUE(ok.has_value()) << kv_lora << "/" << rope << ": " << ok.error();
    }
    for (const auto [kv_lora, rope] :
         {std::pair{128, 64}, std::pair{384, 64}, std::pair{512, 32}, std::pair{256, 128}}) {
      auto bad = make_fp8_latent(kv_lora, rope);
      ASSERT_FALSE(bad.has_value()) << "unexpectedly accepted " << kv_lora << "/" << rope;
      EXPECT_NE(bad.error().find("kv_lora_rank in {256, 512}"), std::string::npos) << bad.error();
    }
  }
}

TEST(ComponentsTest, Mamba2MultiGroupUsesContiguousHeadGroupAssignment) {
  // Real Lightning-style multi-group ratio: 8 heads, 2 groups (4 contiguous heads per group).
  // Head 1 must use group 0 (1 / (8 / 2) = 0), NOT group 1 (1 % 2 = 1).
  constexpr std::uint64_t kHeads = 8;
  constexpr std::uint64_t kGroups = 2;
  constexpr std::uint64_t kHeadDim = 4;
  constexpr std::uint64_t kStateSize = 4;
  constexpr std::uint64_t kConvKernel = 2;
  const StageFacts facts{.width = 16, .context = 64, .streams = 1};
  auto in = MakeInstance(
      C("attention.mamba2",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
         P("groups", I(kGroups)), P("head_dim", I(kHeadDim)), P("state_size", I(kStateSize)),
         P("conv", I(kConvKernel)), P("conv_bias", ParamValue(true))}),
      facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  const std::uint64_t inner = kHeads * kHeadDim;
  const std::uint64_t conv_ch = inner + 2 * kGroups * kStateSize;
  const std::uint64_t ssm_in_rows = 2 * inner + 2 * kGroups * kStateSize + kHeads;
  std::vector<format::TensorFormat> formats(10);
  formats[0] = Matrix(Encoding::kF32, facts.width, ssm_in_rows);
  formats[1] = Matrix(Encoding::kF32, kConvKernel, conv_ch);
  formats[2] = Vector(conv_ch);
  formats[3] = Vector(kHeads);
  formats[4] = Vector(kHeads);
  formats[5] = Vector(kHeads);
  formats[6] = Vector(inner);
  formats[7] = Matrix(Encoding::kF32, inner, facts.width);
  formats[8] = Vector(facts.width);
  const std::array<std::uint64_t, 2> cells{1, 1};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 2, 0, 1)}}},
  };
  Compare(*in, formats, cells, steps, 1e-5);
}

TEST(ComponentsTest, Llama4LowFreqEqualsHighFreqAndNopeTempTuningMatchesReference) {
  constexpr std::uint64_t kTestWidth = 32;
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kKeyDim = 8;
  constexpr std::uint64_t kValueDim = 8;
  const StageFacts facts{.width = kTestWidth, .context = 4096, .streams = 1};

  // 1. R4-N3: low_freq_factor == high_freq_factor == 1.0 validates cleanly.
  {
    auto in = MakeInstance(
        C("attention.dense",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("kv_heads", I(kKvHeads)), P("key_dim", I(kKeyDim)), P("value_dim", I(kValueDim)),
           P("scale", R(1.0 / std::sqrt(8.0))), P("window", I(0)), P("rotation", N("normal")),
           P("rope_dims", I(8)), P("rope_base", R(500000.0)), P("rope_scale", R(1.0)),
           P("llama3_rope", ParamValue(true)), P("rope_factor", R(16.0)),
           P("yarn_context", I(8192)), P("low_freq_factor", R(1.0)),
           P("high_freq_factor", R(1.0))}),
        facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    EXPECT_TRUE(in->def->shapes(*in).has_value());
  }

  // 2. R4-N3: high_freq_factor < low_freq_factor is still refused.
  {
    auto in = MakeInstance(
        C("attention.dense",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("kv_heads", I(kKvHeads)), P("key_dim", I(kKeyDim)), P("value_dim", I(kValueDim)),
           P("scale", R(1.0 / std::sqrt(8.0))), P("window", I(0)), P("rotation", N("normal")),
           P("rope_dims", I(8)), P("rope_base", R(500000.0)), P("rope_scale", R(1.0)),
           P("llama3_rope", ParamValue(true)), P("rope_factor", R(16.0)),
           P("yarn_context", I(8192)), P("low_freq_factor", R(2.0)),
           P("high_freq_factor", R(1.0))}),
        facts, Site::kLayer, 0, 1);
    EXPECT_FALSE(in.has_value());
  }

  // 3. R4-N1: NoPE temperature tuning records bucket in shape_parameters and matches reference.
  {
    auto in = MakeInstance(
        C("attention.dense",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("kv_heads", I(kKvHeads)), P("key_dim", I(kKeyDim)), P("value_dim", I(kValueDim)),
           P("scale", R(1.0 / std::sqrt(8.0))), P("window", I(0)), P("rotation", N("none")),
           P("rope_dims", I(0)), P("rope_base", R(10000.0)), P("rope_scale", R(1.0)),
           P("attn_temp_tuning", ParamValue(true)), P("attn_temp_floor_scale", R(8.0)),
           P("attn_temp_scale", R(0.1))}),
        facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    ASSERT_NE(in->def->shape_parameters, nullptr);
    EXPECT_TRUE(in->def->shape_parameter_intervals);

    std::array<std::uint64_t, 4> p0{};
    std::array<std::uint64_t, 4> p1{};
    std::array<std::uint64_t, 4> p2{};
    model::ShapeParameterSink sink0(p0);
    model::ShapeParameterSink sink1(p1);
    model::ShapeParameterSink sink2(p2);
    in->def->shape_parameters(in->def->shape_geometry(*in), 1, 0, 1, sink0);
    in->def->shape_parameters(in->def->shape_geometry(*in), 1, 7, 1, sink1);
    in->def->shape_parameters(in->def->shape_geometry(*in), 1, 8, 1, sink2);
    EXPECT_EQ(p0[0], 0U);  // bucket 0 << 1 = 0
    EXPECT_EQ(p1[0], 2U);  // bucket 1 << 1 = 2
    EXPECT_EQ(p2[0], 2U);  // bucket 1 << 1 = 2

    std::vector<format::TensorFormat> formats(18);
    formats[0] = Vector(kTestWidth);
    formats[1] = Matrix(Encoding::kF32, kTestWidth, kHeads * kKeyDim);
    formats[2] = Matrix(Encoding::kF32, kTestWidth, kKvHeads * kKeyDim);
    formats[3] = Matrix(Encoding::kF32, kTestWidth, kKvHeads * kValueDim);
    formats[4] = Matrix(Encoding::kF32, kHeads * kValueDim, kTestWidth);
    const std::array<std::uint64_t, 2> cells{32, 32};
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 4, 0, 16, 4)}}},
        {.shape = {.segments = {Seg(0, 4, 4, 16, 4)}}},
        {.shape = {.segments = {Seg(0, 1, 8, 16, 1)}}},
    };
    Compare(*in, formats, cells, steps, 1e-5, kF16StateTolerance);
  }
}

TEST(ComponentsTest, LongRopeSelectsShortOrLongFactorsByTheContextNotTheStep) {
  constexpr std::uint64_t kTestWidth = 32;
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kKeyDim = 8;
  constexpr std::uint64_t kValueDim = 8;
  const StageFacts facts{.width = kTestWidth, .context = 256, .streams = 2};

  auto in = MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
         P("kv_heads", I(kKvHeads)), P("key_dim", I(kKeyDim)), P("value_dim", I(kValueDim)),
         P("scale", R(1.0 / std::sqrt(8.0))), P("window", I(0)), P("rotation", N("neox")),
         P("rope_dims", I(8)), P("rope_base", R(10000.0)), P("rope_scale", R(1.0)),
         P("longrope", ParamValue(true)), P("rope_factor", R(4.0)), P("yarn_context", I(8)),
         P("attn_factor", R(1.0))}),
      facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  ASSERT_NE(in->def->shape_parameters, nullptr);

  // A stateful instance's table follows its context (the cells), so no step length is a shape
  // parameter: llama.cpp's n_ctx_seq and vLLM's max_model_len rule, no stale keys at a crossing.
  model::ShapeParameterSink count;
  in->def->shape_parameters(in->def->shape_geometry(*in), 1, 10, 1, count);
  ASSERT_TRUE(count.Finish().has_value());
  EXPECT_EQ(*count.Finish(), 0U);

  // Ragged step: segment 0 stays under the original context (past 2 + 1 row <= 8), segment 1
  // crosses it (past 10 + 1 > 8). With 64 cells (> 8) both use the long table; with 8 cells (<= 8)
  // a step that never crosses it uses the short one.
  const planner::StepShape ragged{.segments = {Seg(0, 1, 2, 16, 1), Seg(1, 1, 10, 16, 1)}};

  std::vector<format::TensorFormat> formats(18);
  formats[0] = Vector(kTestWidth);
  formats[1] = Matrix(Encoding::kF32, kTestWidth, kHeads * kKeyDim);
  formats[2] = Matrix(Encoding::kF32, kTestWidth, kKvHeads * kKeyDim);
  formats[3] = Matrix(Encoding::kF32, kTestWidth, kKvHeads * kValueDim);
  formats[4] = Matrix(Encoding::kF32, kHeads * kValueDim, kTestWidth);
  formats[13] = Vector(4);  // rope_freqs_short
  formats[14] = Vector(4);  // rope_freqs_long
  const std::array<std::uint64_t, 2> cells{64, 64};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 16, 2), Seg(1, 10, 0, 16, 10)}}},
      {.shape = ragged},
  };
  Compare(*in, formats, cells, steps, 1e-5, kF16StateTolerance,
          {{13, {1.0F, 1.5F}}, {14, {2.0F, 4.0F}}});
  // Cells at the original context: the short table, whatever the step.
  const std::array<std::uint64_t, 2> short_cells{8, 8};
  const std::vector<Step> short_steps{
      {.shape = {.segments = {Seg(0, 2, 0, 8, 2), Seg(1, 4, 0, 8, 4)}}},
      {.shape = {.segments = {Seg(0, 1, 2, 8, 1), Seg(1, 1, 4, 8, 1)}}},
  };
  Compare(*in, formats, short_cells, short_steps, 1e-5, kF16StateTolerance,
          {{13, {1.0F, 1.5F}}, {14, {2.0F, 4.0F}}});
}

TEST(ComponentsTest, KdaLowerBoundUsesSigmoidAndMamba2InfiniteMaxClampsMin) {
  // 1. F6: KDA gate_lower_bound uses lower_bound * sigmoid(exp(A_log) * (alpha + dt_bias))
  {
    constexpr std::uint64_t kTestWidth = 16;
    constexpr std::uint64_t kHeads = 2;
    constexpr std::uint64_t kHeadDim = 8;
    constexpr std::uint64_t kConv = 4;
    constexpr std::uint64_t kFRank = 4;
    constexpr std::uint64_t kGRank = 4;
    const StageFacts facts{.width = kTestWidth, .context = 64, .streams = 1};
    auto in = MakeInstance(
        C("attention.kda",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("head_dim", I(kHeadDim)), P("conv", I(kConv)), P("f_rank", I(kFRank)),
           P("g_rank", I(kGRank)), P("a_log", ParamValue(true)), P("gate_lower_bound", R(-5.0))}),
        facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const std::uint64_t d_inner = kHeads * kHeadDim;
    std::vector<format::TensorFormat> formats(17);
    formats[0] = Matrix(Encoding::kF32, kTestWidth, d_inner);
    formats[1] = Matrix(Encoding::kF32, kTestWidth, d_inner);
    formats[2] = Matrix(Encoding::kF32, kTestWidth, d_inner);
    formats[3] = Matrix(Encoding::kF32, kConv, d_inner);
    formats[4] = Matrix(Encoding::kF32, kConv, d_inner);
    formats[5] = Matrix(Encoding::kF32, kConv, d_inner);
    formats[6] = Matrix(Encoding::kF32, kTestWidth, kFRank);
    formats[7] = Matrix(Encoding::kF32, kFRank, d_inner);
    formats[8] = Vector(d_inner);
    formats[9] = Vector(kHeads);
    formats[10] = Matrix(Encoding::kF32, kTestWidth, kHeads);
    formats[11] = Matrix(Encoding::kF32, kTestWidth, kGRank);
    formats[12] = Matrix(Encoding::kF32, kGRank, d_inner);
    formats[13] = Vector(kHeadDim);
    formats[14] = Matrix(Encoding::kF32, d_inner, kTestWidth);
    formats[15] = Vector(kTestWidth);
    const std::array<std::uint64_t, 2> cells{1, 1};
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 2, 0, 0, 2)}}},
        {.shape = {.segments = {Seg(0, 1, 2, 0, 1)}}},
    };
    Compare(*in, formats, cells, steps, 1e-5);
  }

  // 2. F2: Mamba2 with dt_min > 0 and dt_max == 0 (representing [dt_min, Infinity]) clamps from
  // below
  {
    constexpr std::uint64_t kHeads = 2;
    constexpr std::uint64_t kGroups = 1;
    constexpr std::uint64_t kHeadDim = 8;
    constexpr std::uint64_t kStateSize = 4;
    constexpr std::uint64_t kConvKernel = 2;
    const StageFacts facts{.width = 16, .context = 64, .streams = 1};
    auto in = MakeInstance(
        C("attention.mamba2",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("groups", I(kGroups)), P("head_dim", I(kHeadDim)), P("state_size", I(kStateSize)),
           P("conv", I(kConvKernel)), P("conv_bias", ParamValue(true)), P("dt_min", R(0.5)),
           P("dt_max", R(0.0))}),
        facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const std::uint64_t inner = kHeads * kHeadDim;
    const std::uint64_t conv_ch = inner + 2 * kGroups * kStateSize;
    const std::uint64_t ssm_in_rows = 2 * inner + 2 * kGroups * kStateSize + kHeads;
    std::vector<format::TensorFormat> formats(10);
    formats[0] = Matrix(Encoding::kF32, facts.width, ssm_in_rows);
    formats[1] = Matrix(Encoding::kF32, kConvKernel, conv_ch);
    formats[2] = Vector(conv_ch);
    formats[3] = Vector(kHeads);
    formats[4] = Vector(kHeads);
    formats[5] = Vector(kHeads);
    formats[6] = Vector(inner);
    formats[7] = Matrix(Encoding::kF32, inner, facts.width);
    formats[8] = Vector(facts.width);
    const std::array<std::uint64_t, 2> cells{1, 1};
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 2, 0, 0, 2)}}},
        {.shape = {.segments = {Seg(0, 1, 2, 0, 1)}}},
    };
    Compare(*in, formats, cells, steps, 1e-5);
  }
}

namespace {
// A two-layer stage: layer 0 owns its K and V, layer 1 reads them
// (kv_layer 0), Gemma 4 E-model style; width 64, F32 weights by name.
spec::ModelSpec KvSharedSpec(std::vector<spec::SourceTensor>& tensors) {
  spec::Stage stage{.name = "target", .context = 256};
  stage.stream.width = kWidth;
  stage.embedding = C("embedding.token", {});
  stage.embedding->weights = {{.role = "table", .tensor = "embed"}};
  tensors = {{.name = "embed", .format = Matrix(Encoding::kF32, kWidth, 40)}};
  const auto formats = AttentionFormats(Encoding::kF32);
  const std::array<std::string_view, 9> roles{
      "norm", "q", "k", "v", "output", "post_norm", "q_norm", "k_norm", "rope_freqs"};
  for (std::uint32_t l = 0; l < 2; ++l) {
    ComponentRef a = Gemma4Attention("attention.dense", 0, false, false);
    if (l == 1) {
      std::erase_if(a.params,
                    [](const Param& p) { return p.name == "kv_tie" || p.name == "v_norm"; });
      a.params.push_back(P("kv_layer", I(0)));
    }
    std::ranges::sort(a.params, {}, &Param::name);
    for (std::size_t r = 0; r < roles.size(); ++r) {
      if (roles[r] == "rope_freqs") continue;
      if (l == 1 && (roles[r] == "k" || roles[r] == "v" || roles[r] == "k_norm")) continue;
      const std::string name = std::format("blk.{}.{}", l, roles[r]);
      a.weights.push_back({.role = std::string(roles[r]), .tensor = name});
      tensors.push_back({.name = name, .format = formats[r]});
    }
    std::ranges::sort(a.weights, {}, [](const auto& w) { return std::tie(w.role, w.part); });
    spec::Layer layer;
    layer.components.push_back(std::move(a));
    stage.layers.push_back(std::move(layer));
  }
  stage.heads.output = C("head.linear", {});
  stage.heads.output->weights = {{.role = "weight", .tensor = "embed"}};
  return spec::ModelSpec{.stages = {stage}};
}
}  // namespace

// KV-shared layers in a step of two owners (review S3): each owner's shared
// read is that owner's own leaf of layer 0's cache, after layer 0's store in
// node order; the shared layer holds no state of its own; a step without
// outputs skips it; and two owners joined score exactly as each alone (the
// reference executor), so no owner reads another's rows through the sharing.
TEST(ComponentsTest, KvSharedLayersReadTheirOwnersCachePerSegmentInOneStep) {
  std::vector<spec::SourceTensor> tensors;
  const spec::ModelSpec model_spec = KvSharedSpec(tensors);
  const std::array<std::span<const spec::SourceTensor>, 1> tables{tensors};
  const auto valid = ValidateSpec(model_spec, tables);
  ASSERT_TRUE(valid) << valid.error();
  const auto layout = StageLayoutUniform(model_spec, 0, 256, 16, kExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  EXPECT_EQ(layout->items.size(), 2U);   // layer 0's k and v
  EXPECT_EQ(layout->shared.size(), 2U);  // layer 1's reads
  const std::vector<std::int32_t> tokens{3, 9, 1, 7, 7, 2, 30};
  const auto run = [&](const planner::StepShape& shape,
                       std::span<const std::int32_t> toks) -> std::vector<float> {
    auto step = BuildStep(model_spec, 0, shape, {.tensors = tensors, .state = &*layout});
    EXPECT_TRUE(step.has_value()) << (step ? "" : step.error());
    if (!step) return {};
    // One state leaf a segment and owned tensor: layer 0's only.
    EXPECT_EQ(step->state.size(), 2 * shape.segments.size());
    for (const StepState& st : step->state) EXPECT_EQ(st.ref.layer, 0U);
    // Every attention reads its segment's leaves after their stores.
    const auto& nodes = step->graph.nodes();
    std::size_t attention = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      if (nodes[i].key.op != ir::Op::kAttention) continue;
      ++attention;
      const ir::TensorId root = step->graph.root(nodes[i].src[1]);
      const auto leaf = std::ranges::find(step->state, root, &StepState::tensor);
      EXPECT_NE(leaf, step->state.end());
      bool stored_before = false;
      for (std::size_t j = 0; j < i; ++j)
        if (nodes[j].key.op == ir::Op::kCacheStore && step->graph.root(nodes[j].src[0]) == root)
          stored_before = true;
      EXPECT_TRUE(stored_before) << "attention node " << i;
    }
    EXPECT_EQ(attention, 2 * shape.segments.size());
    auto exec = ref::Executor::Create(step->graph);
    EXPECT_TRUE(exec.has_value());
    if (!exec) return {};
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-0.3F, 0.3F);
    std::map<std::string, std::vector<float>> values;
    for (const auto& t : tensors) {
      std::vector<float> v(ir::Elements(t.format.shape));
      for (float& x : v) x = (t.format.shape.rank == 1 ? 1.0F : 0.0F) + u(rng);
      values.emplace(t.name, std::move(v));
    }
    for (const StepWeight& sw : step->weights)
      EXPECT_TRUE(exec->BindValues(sw.tensor, values.at(sw.parts.front().first)));
    for (const StepState& st : step->state)
      EXPECT_TRUE(exec->BindValues(
          st.tensor,
          std::vector<float>(ir::Elements(step->graph.tensor(st.tensor).shape()), 0.0F)));
    for (const StepInput& in : step->inputs) {
      auto v = InputValues(in, shape, toks);
      EXPECT_TRUE(v.has_value()) << (v ? "" : v.error());
      if (v) EXPECT_TRUE(exec->BindInts(in.tensor, *v));
    }
    auto ran = exec->Run();
    EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error().detail);
    auto logits = exec->Values(step->logits);
    EXPECT_TRUE(logits.has_value());
    return logits ? std::vector<float>(logits->begin(), logits->end()) : std::vector<float>{};
  };
  const std::span<const std::int32_t> all(tokens);
  const auto joined = run({.segments = {Seg(0, 4, 0, 256, 4), Seg(1, 3, 0, 256, 3)}}, all);
  const auto first = run({.segments = {Seg(0, 4, 0, 256, 4)}}, all.first(4));
  const auto second = run({.segments = {Seg(1, 3, 0, 256, 3)}}, all.subspan(4));
  ASSERT_EQ(joined.size(), first.size() + second.size());
  EXPECT_TRUE(std::equal(first.begin(), first.end(), joined.begin()));
  EXPECT_TRUE(std::equal(second.begin(), second.end(),
                         joined.begin() + static_cast<std::ptrdiff_t>(first.size())));
  // Without outputs, the shared layer (past the last owner) is not emitted.
  auto quiet = BuildStep(model_spec, 0, {.segments = {Seg(0, 4, 0, 256, 0)}},
                         {.tensors = tensors, .state = &*layout});
  ASSERT_TRUE(quiet.has_value()) << quiet.error();
  EXPECT_EQ(std::ranges::count_if(quiet->graph.nodes(),
                                  [](const ir::Node& n) { return n.key.op == ir::Op::kAttention; }),
            0);
  EXPECT_EQ(
      std::ranges::count_if(quiet->graph.nodes(),
                            [](const ir::Node& n) { return n.key.op == ir::Op::kCacheStore; }),
      2);
}

// A drafter's borrowed attention names a layer of its target; where that
// layer reads an earlier layer's cache (shared_in_stage, E4B's assistant)
// it holds no bytes to borrow, and ValidateSpec refuses (F16 N2).
TEST(ComponentsTest, ADrafterCannotBorrowATargetTensorTheTargetShares) {
  std::vector<spec::SourceTensor> tensors;
  spec::ModelSpec model_spec = KvSharedSpec(tensors);
  model_spec.stages[0].name = "target";
  const auto drafter_for = [&](std::int64_t target_layer) {
    spec::Stage drafter = model_spec.stages[0];
    drafter.name = "assistant";
    drafter.role = spec::StageRole::kDrafter;
    drafter.layers.resize(1);
    ComponentRef a = Gemma4Attention("attention.borrowed", 0, false, false);
    for (Param& q : a.params) {
      if (q.name == "target_layer") q.value = I(target_layer);
    }
    for (const char* role : {"norm", "q", "output", "post_norm", "q_norm"}) {
      a.weights.push_back({.role = role, .tensor = std::format("blk.0.{}", role)});
    }
    std::ranges::sort(a.weights, {}, [](const auto& w) { return std::tie(w.role, w.part); });
    drafter.layers[0].components = {std::move(a)};
    drafter.reads = {{.stage = "target", .kind = spec::ReadKind::kState, .name = "k"},
                     {.stage = "target", .kind = spec::ReadKind::kState, .name = "v"}};
    return drafter;
  };
  const auto validate = [&](std::int64_t target_layer) {
    spec::ModelSpec s = model_spec;
    s.stages.push_back(drafter_for(target_layer));
    spec::Canonicalize(s);
    const std::array<std::span<const spec::SourceTensor>, 2> tables{tensors, tensors};
    return ValidateSpec(s, tables);
  };
  // Layer 0 owns its cache: borrowable.
  const auto owner = validate(0);
  EXPECT_TRUE(owner.has_value()) << owner.error();
  // Layer 1 reads layer 0's: refused, for what the stage it reads has.
  const auto shared = validate(1);
  ASSERT_FALSE(shared.has_value());
  EXPECT_NE(shared.error().find("not the tensor of that name of the stage it reads"),
            std::string::npos)
      << shared.error();
}

TEST(Components, ResidualDownsampleMatchesAvgDown3DReference) {
  const ComponentDef* def = Find("residual.downsample", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_NE(def->spatial, nullptr);
  // Case 1: factor_s=2, factor_t=2, C_in=2 -> C_out=4 (even channels 0, odd channels 2x2 mean).
  {
    spec::ComponentRef ref{
        .kind = "residual.downsample",
        .version = 1,
        .params = {{"factor_s", std::int64_t{2}}, {"factor_t", std::int64_t{2}}}};
    auto params = Params::Of(def->params, ref);
    ASSERT_TRUE(params.has_value()) << params.error();
    Instance inst{
        .def = def, .ref = &ref, .params = std::move(*params), .stage = {}, .site = Site::kLayer};
    const SpatialShape out_shape{2, 2, 4, 1};
    const SpatialShape aux_shape{4, 4, 2, 1};
    auto inferred = def->spatial->infer_shape(inst, out_shape, aux_shape);
    ASSERT_TRUE(inferred.has_value()) << inferred.error();
    EXPECT_EQ(*inferred, out_shape);
    std::vector<double> in_vals(16, 1.0);
    std::vector<double> aux_vals(32);
    for (std::size_t i = 0; i < 32; ++i) aux_vals[i] = static_cast<double>(i + 1);
    SpatialRefIO io{.instance = inst,
                    .shape = out_shape,
                    .input = in_vals,
                    .auxiliary = aux_vals,
                    .auxiliary_shape = aux_shape};
    ASSERT_TRUE(def->spatial->reference(io).has_value());
    ASSERT_EQ(io.output.size(), 16U);
    // Even output channels (c=0, c=2): shortcut is 0, so output == input (1.0).
    for (std::size_t p = 0; p < 4; ++p) {
      EXPECT_DOUBLE_EQ(io.output[p], 1.0);
      EXPECT_DOUBLE_EQ(io.output[8 + p], 1.0);
    }
    // Odd output channel c=1 at (0,0): mean of aux ch=0 at (0,0),(1,0),(0,1),(1,1) = (1+2+5+6)/4
    // = 3.5 -> +1 = 4.5.
    EXPECT_DOUBLE_EQ(io.output[4], 4.5);
  }
  // Case 2: factor_s=2, factor_t=1, C_in=2 -> C_out=2.
  {
    spec::ComponentRef ref{
        .kind = "residual.downsample",
        .version = 1,
        .params = {{"factor_s", std::int64_t{2}}, {"factor_t", std::int64_t{1}}}};
    auto params = Params::Of(def->params, ref);
    ASSERT_TRUE(params.has_value()) << params.error();
    Instance inst{
        .def = def, .ref = &ref, .params = std::move(*params), .stage = {}, .site = Site::kLayer};
    const SpatialShape out_shape{2, 2, 2, 1};
    const SpatialShape aux_shape{4, 4, 2, 1};
    std::vector<double> in_vals(8, 0.0);
    std::vector<double> aux_vals(32, 4.0);
    SpatialRefIO io{.instance = inst,
                    .shape = out_shape,
                    .input = in_vals,
                    .auxiliary = aux_vals,
                    .auxiliary_shape = aux_shape};
    ASSERT_TRUE(def->spatial->reference(io).has_value());
    for (double v : io.output) EXPECT_DOUBLE_EQ(v, 4.0);
  }
}

TEST(Components, ConvSpatialSupportsAsymmetricPadAndTemporalSum) {
  const ComponentDef* def = Find("conv.spatial", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_NE(def->spatial, nullptr);
  // Asymmetric right+bottom pad=1 with 3x3 stride=2: 4x4 -> 2x2.
  {
    spec::ComponentRef ref{.kind = "conv.spatial",
                           .version = 1,
                           .params = {{"in_channels", std::int64_t{1}},
                                      {"out_channels", std::int64_t{1}},
                                      {"kernel", std::int64_t{3}},
                                      {"stride", std::int64_t{2}},
                                      {"padding", std::int64_t{0}},
                                      {"pad_right", std::int64_t{1}},
                                      {"pad_bottom", std::int64_t{1}}}};
    auto params = Params::Of(def->params, ref);
    ASSERT_TRUE(params.has_value()) << params.error();
    Instance inst{
        .def = def, .ref = &ref, .params = std::move(*params), .stage = {}, .site = Site::kLayer};
    auto shape = def->spatial->infer_shape(inst, SpatialShape{4, 4, 1, 1}, std::nullopt);
    ASSERT_TRUE(shape.has_value()) << shape.error();
    EXPECT_EQ(*shape, (SpatialShape{2, 2, 1, 1}));
  }
  // Temporal sum (taps=2) sums both temporal slices.
  {
    spec::ComponentRef ref{.kind = "conv.spatial",
                           .version = 1,
                           .params = {{"in_channels", std::int64_t{1}},
                                      {"out_channels", std::int64_t{1}},
                                      {"kernel", std::int64_t{2}},
                                      {"stride", std::int64_t{2}},
                                      {"padding", std::int64_t{0}},
                                      {"temporal_kernel", std::int64_t{2}},
                                      {"temporal_sum", true}}};
    auto params = Params::Of(def->params, ref);
    ASSERT_TRUE(params.has_value()) << params.error();
    Instance inst{
        .def = def, .ref = &ref, .params = std::move(*params), .stage = {}, .site = Site::kLayer};
    std::vector<double> in_vals = {1.0, 1.0, 1.0, 1.0};
    // Tap 0 = all 2.0, Tap 1 = all 3.0 -> sum per pixel = 5.0 * 4 = 20.0 + bias 1.0 = 21.0.
    std::vector<float> kern = {2.0f, 2.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f, 3.0f};
    std::vector<float> bias = {1.0f};
    SpatialRefIO io{.instance = inst,
                    .shape = SpatialShape{2, 2, 1, 1},
                    .input = in_vals,
                    .kernel = kern,
                    .bias = bias};
    ASSERT_TRUE(def->spatial->reference(io).has_value());
    ASSERT_EQ(io.output.size(), 1U);
    EXPECT_DOUBLE_EQ(io.output[0], 21.0);
  }
  // Bias-free conv.spatial rejects asymmetric pad_right / pad_bottom.
  {
    spec::ComponentRef ref{.kind = "conv.spatial",
                           .version = 1,
                           .params = {{"in_channels", std::int64_t{3}},
                                      {"out_channels", std::int64_t{4}},
                                      {"kernel", std::int64_t{3}},
                                      {"stride", std::int64_t{2}},
                                      {"padding", std::int64_t{0}},
                                      {"pad_right", std::int64_t{1}},
                                      {"pad_bottom", std::int64_t{1}}},
                           .weights = {{.role = "kernel", .tensor = "w"}}};
    auto params = Params::Of(def->params, ref);
    ASSERT_TRUE(params.has_value()) << params.error();
    Instance inst{
        .def = def, .ref = &ref, .params = std::move(*params), .stage = {}, .site = Site::kLayer};
    EXPECT_FALSE(def->shapes(inst).has_value());
  }
  // temporal_sum with temporal_kernel > 12 exceeds kConvMaxNodes (3*taps + 2 > 40) and is refused.
  {
    spec::ComponentRef ref{.kind = "conv.spatial",
                           .version = 1,
                           .params = {{"in_channels", std::int64_t{1}},
                                      {"out_channels", std::int64_t{1}},
                                      {"kernel", std::int64_t{2}},
                                      {"stride", std::int64_t{2}},
                                      {"padding", std::int64_t{0}},
                                      {"temporal_kernel", std::int64_t{13}},
                                      {"temporal_sum", true}}};
    auto params = Params::Of(def->params, ref);
    ASSERT_TRUE(params.has_value()) << params.error();
    Instance inst{
        .def = def, .ref = &ref, .params = std::move(*params), .stage = {}, .site = Site::kLayer};
    EXPECT_FALSE(def->shapes(inst).has_value());
  }
}

TEST(Components, ConcatSpatialBroadcastsSingleImagePrefixAcrossBatch) {
  const ComponentDef* def = Find("concat.spatial", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_NE(def->spatial, nullptr);
  for (const std::int64_t axis : {1, 2}) {
    spec::ComponentRef ref{.kind = "concat.spatial", .version = 1, .params = {{"axis", axis}}};
    auto params = Params::Of(def->params, ref);
    ASSERT_TRUE(params.has_value()) << params.error();
    Instance inst{
        .def = def, .ref = &ref, .params = std::move(*params), .stage = {}, .site = Site::kLayer};
    const SpatialShape lhs = axis == 1 ? SpatialShape{1, 3, 4, 1} : SpatialShape{1, 2, 3, 1};
    const SpatialShape rhs = axis == 1 ? SpatialShape{1, 2, 4, 3} : SpatialShape{1, 2, 5, 3};
    auto out_shape = def->spatial->infer_shape(inst, lhs, rhs);
    ASSERT_TRUE(out_shape.has_value()) << out_shape.error();
    EXPECT_EQ(out_shape->images, 3U);
    EXPECT_EQ(out_shape->height, axis == 1 ? 5U : 2U);
    EXPECT_EQ(out_shape->channels, axis == 1 ? 4U : 8U);

    std::vector<double> lhs_vals(static_cast<std::size_t>(*SpatialElements(lhs)));
    std::vector<double> rhs_vals(static_cast<std::size_t>(*SpatialElements(rhs)));
    for (std::size_t i = 0; i < lhs_vals.size(); ++i) lhs_vals[i] = static_cast<double>(i + 1);
    for (std::size_t i = 0; i < rhs_vals.size(); ++i) rhs_vals[i] = 100.0 + static_cast<double>(i);

    SpatialRefIO io{.instance = inst,
                    .shape = lhs,
                    .input = lhs_vals,
                    .auxiliary = rhs_vals,
                    .auxiliary_shape = rhs};
    ASSERT_TRUE(def->spatial->reference(io).has_value());
    ASSERT_EQ(io.output.size(), static_cast<std::size_t>(*SpatialElements(*out_shape)));

    // Verify each image n in [0..2] has identical broadcast prefix from lhs and its own rhs slice.
    const std::size_t out_per_img = io.output.size() / 3;
    const std::size_t rhs_per_img = rhs_vals.size() / 3;
    for (std::size_t n = 0; n < 3; ++n) {
      SpatialRefIO solo{
          .instance = inst,
          .shape = lhs,
          .input = lhs_vals,
          .auxiliary = std::span<const double>(rhs_vals).subspan(n * rhs_per_img, rhs_per_img),
          .auxiliary_shape = SpatialShape{rhs.width, rhs.height, rhs.channels, 1}};
      ASSERT_TRUE(def->spatial->reference(solo).has_value());
      ASSERT_EQ(solo.output.size(), out_per_img);
      for (std::size_t k = 0; k < out_per_img; ++k) {
        EXPECT_DOUBLE_EQ(io.output[(n * out_per_img) + k], solo.output[k])
            << "axis=" << axis << " image=" << n << " idx=" << k;
      }
    }
  }
}

TEST(ComponentsTest, DsparkMarkovRnnMatchesReferenceAtSingleAndMultiSlot) {
  // Verify head.linear with markov_rnn = true matches the scalar FP64 reference
  // for both single-segment (C1) and multi-segment (C2) batched draft blocks.
  const std::uint64_t width = 16;
  const std::uint64_t vocab = 32;
  const std::uint64_t rank = 8;
  StageFacts facts{.width = width, .context = 256, .softcap = 30.0};
  auto head = MakeInstance(
      C("head.linear", {P("gather", ParamValue(true)), P("markov_rnn", ParamValue(true)),
                        P("rows", I(static_cast<std::int64_t>(vocab)))}),
      facts, Site::kOutput, 0, 1);
  ASSERT_TRUE(head.has_value()) << head.error();

  // Populate deterministic weights (padded lm_head > vocab to exercise rows slicing).
  const std::uint64_t padded_vocab = vocab + 4;
  const std::uint16_t r_weight = *RoleIndex(*head->def, "weight");
  const std::uint16_t r_w1 = *RoleIndex(*head->def, "markov_w1");
  const std::uint16_t r_rproj = *RoleIndex(*head->def, "rnn_proj");
  const std::uint16_t r_rbias = *RoleIndex(*head->def, "rnn_bias");
  const std::uint16_t r_hout = *RoleIndex(*head->def, "hidden_out");
  const std::uint16_t r_hbias = *RoleIndex(*head->def, "hidden_out_bias");
  std::vector<format::TensorFormat> formats(head->def->roles.size(), Vector(1));
  formats[r_weight] = Matrix(Encoding::kF32, width, padded_vocab);
  formats[r_w1] = Matrix(Encoding::kF32, rank, padded_vocab);
  formats[r_rproj] = Matrix(Encoding::kF32, (2 * rank) + (2 * width), 3 * rank);
  formats[r_rbias] = Vector(3 * rank);
  formats[r_hout] = Matrix(Encoding::kF32, rank, width);
  formats[r_hbias] = Vector(width);

  std::vector<std::vector<float>> weights(formats.size());
  for (std::size_t r = 0; r < formats.size(); ++r) {
    const std::size_t n = formats[r].shape.ne[0] * formats[r].shape.ne[1];
    weights[r].resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      weights[r][i] = 0.1F * std::sin(static_cast<float>((r + 1) * 131 + (i * 17)) * 0.037F);
    }
  }

  for (const std::size_t segs : {std::size_t{1}, std::size_t{2}}) {
    planner::StepShape shape{};
    std::vector<SegmentRows> seg_rows;
    std::vector<std::int32_t> tokens;
    std::vector<RefSegment> ref_segs;
    for (std::size_t s = 0; s < segs; ++s) {
      const auto past = static_cast<std::uint32_t>(10 + (s * 5));
      shape.segments.push_back(Seg(static_cast<std::uint8_t>(s), 4, past, 256, 3, true));
      seg_rows.push_back({.first_row = static_cast<std::uint32_t>(s * 4),
                          .rows = 4,
                          .past = past,
                          .read_cells = 256,
                          .outputs = 3});
      ref_segs.push_back({.rows = 4, .outputs = 3});
      tokens.push_back(static_cast<std::int32_t>(3 + (s * 7)));
      tokens.push_back(0);
      tokens.push_back(0);
      tokens.push_back(0);
    }
    const std::size_t total_rows = segs * 4;
    std::vector<float> stream_f32(width * total_rows);
    std::vector<double> stream_f64(width * total_rows);
    for (std::size_t i = 0; i < stream_f32.size(); ++i) {
      stream_f32[i] = 0.25F * std::cos(static_cast<float>(i * 23 + 5) * 0.071F);
      stream_f64[i] = stream_f32[i];
    }
    std::vector<float> frnn_f32(width * segs);
    std::vector<double> frnn_f64(width * segs);
    for (std::size_t i = 0; i < frnn_f32.size(); ++i) {
      frnn_f32[i] = 0.2F * std::sin(static_cast<float>(i * 19 + 11) * 0.053F);
      frnn_f64[i] = frnn_f32[i];
    }

    // Scalar FP64 reference.
    RefIO ref_io{.instance = &*head,
                 .segments = ref_segs,
                 .tokens = tokens,
                 .stream = stream_f64,
                 .side = frnn_f64,
                 .weights = weights,
                 .greedy = true};
    ASSERT_TRUE(head->def->reference(ref_io).has_value());
    ASSERT_EQ(ref_io.logits.size(), segs * 3 * vocab);
    ASSERT_EQ(ref_io.tokens_out.size(), segs * 3);

    // Emit IR via StepContext + Fragment and execute on CPU reference executor.
    ir::Builder b;
    StepContext ctx(b, seg_rows, true);
    std::vector<ir::TensorId> w_ids(formats.size());
    for (const std::uint16_t r : {r_weight, r_w1, r_rproj, r_rbias, r_hout, r_hbias}) {
      w_ids[r] =
          b.Weight(formats[r], ir::WeightRef{.stage = 0, .component = 0, .role = r, .layer = 0},
                   head->def->roles[r].name);
    }
    const ir::TensorId stream_id =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, total_rows})), "stream");
    const ir::TensorId frnn_id =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, segs})), "f_rnn");
    Fragment frag{
        .b = b,
        .instance = *head,
        .step = ctx,
        .stream = stream_id,
        .weight = [&](std::uint16_t role) { return w_ids.at(role); },
        .side = [&](std::string_view name) { return name == "f_rnn" ? frnn_id : ir::TensorId{}; }};
    auto emitted = head->def->emit(frag);
    ASSERT_TRUE(emitted.has_value()) << emitted.error();
    ASSERT_TRUE(emitted->logits.valid());
    ASSERT_TRUE(emitted->greedy.valid());
    b.Output(emitted->logits);
    b.Output(emitted->greedy);
    const std::vector<StepInput> step_inputs = ctx.TakeInputs();
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    auto exec = ref::Executor::Create(*graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;
    for (std::size_t r = 0; r < formats.size(); ++r) {
      if (w_ids[r].valid()) ASSERT_TRUE(exec->BindValues(w_ids[r], weights[r]));
    }
    ASSERT_TRUE(exec->BindValues(stream_id, stream_f32));
    ASSERT_TRUE(exec->BindValues(frnn_id, frnn_f32));
    for (const StepInput& input : step_inputs) {
      auto values = InputValues(input, shape, tokens);
      ASSERT_TRUE(values.has_value()) << values.error();
      ASSERT_TRUE(exec->BindInts(input.tensor, *values));
    }
    auto ran = exec->Run();
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;

    auto got_logits = exec->Values(emitted->logits);
    ASSERT_TRUE(got_logits.has_value());
    EXPECT_LE(Gap(*got_logits, ref_io.logits), 1e-5);
    auto got_tokens = exec->Ints(emitted->greedy);
    ASSERT_TRUE(got_tokens.has_value());
    ASSERT_EQ(got_tokens->size(), ref_io.tokens_out.size());
    for (std::size_t i = 0; i < got_tokens->size(); ++i) {
      EXPECT_EQ((*got_tokens)[i], ref_io.tokens_out[i]) << "segs=" << segs << " i=" << i;
    }

    // Folded path: fold_weight = lm_head[:vocab] @ hidden_out, fold_bias = lm_head[:vocab] @ bias.
    // Must match the unfolded logits and tokens identically.
    auto folded_head = MakeInstance(
        C("head.linear",
          {P("gather", ParamValue(true)), P("markov_rnn", ParamValue(true)),
           P("markov_folded", ParamValue(true)), P("rows", I(static_cast<std::int64_t>(vocab)))}),
        facts, Site::kOutput, 0, 1);
    ASSERT_TRUE(folded_head.has_value()) << folded_head.error();
    const std::uint16_t r_fw = *RoleIndex(*folded_head->def, "markov_fold_weight");
    const std::uint16_t r_fb = *RoleIndex(*folded_head->def, "markov_fold_bias");
    std::vector<format::TensorFormat> f_formats = formats;
    f_formats[r_fw] = Matrix(Encoding::kF32, rank, vocab);
    f_formats[r_fb] = Vector(vocab);
    std::vector<std::vector<float>> f_weights = weights;
    f_weights[r_fw].assign(vocab * rank, 0.0F);
    f_weights[r_fb].assign(vocab, 0.0F);
    for (std::uint64_t v = 0; v < vocab; ++v) {
      double b_acc = 0.0;
      for (std::uint64_t k = 0; k < width; ++k) {
        const double lm = weights[r_weight][(v * width) + k];
        b_acc += lm * weights[r_hbias][k];
        for (std::uint64_t r = 0; r < rank; ++r) {
          f_weights[r_fw][(v * rank) + r] +=
              static_cast<float>(lm * weights[r_hout][(k * rank) + r]);
        }
      }
      f_weights[r_fb][v] = static_cast<float>(b_acc);
    }

    RefIO f_ref_io{.instance = &*folded_head,
                   .segments = ref_segs,
                   .tokens = tokens,
                   .stream = stream_f64,
                   .side = frnn_f64,
                   .weights = f_weights,
                   .greedy = true};
    ASSERT_TRUE(folded_head->def->reference(f_ref_io).has_value());
    ASSERT_EQ(f_ref_io.logits.size(), ref_io.logits.size());
    for (std::size_t i = 0; i < ref_io.logits.size(); ++i) {
      EXPECT_NEAR(f_ref_io.logits[i], ref_io.logits[i], 1e-5);
    }

    ir::Builder fb;
    StepContext fctx(fb, seg_rows, true);
    std::vector<ir::TensorId> fw_ids(f_formats.size());
    for (const std::uint16_t r : {r_weight, r_w1, r_rproj, r_rbias, r_fw, r_fb}) {
      fw_ids[r] =
          fb.Weight(f_formats[r], ir::WeightRef{.stage = 0, .component = 0, .role = r, .layer = 0},
                    folded_head->def->roles[r].name);
    }
    const ir::TensorId fstream_id =
        fb.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, total_rows})), "stream");
    const ir::TensorId ffrnn_id =
        fb.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, segs})), "f_rnn");
    Fragment ffrag{
        .b = fb,
        .instance = *folded_head,
        .step = fctx,
        .stream = fstream_id,
        .weight = [&](std::uint16_t role) { return fw_ids.at(role); },
        .side = [&](std::string_view name) { return name == "f_rnn" ? ffrnn_id : ir::TensorId{}; }};
    auto femitted = folded_head->def->emit(ffrag);
    ASSERT_TRUE(femitted.has_value()) << femitted.error();
    fb.Output(femitted->logits);
    fb.Output(femitted->greedy);
    const std::vector<StepInput> fstep_inputs = fctx.TakeInputs();
    auto fgraph = std::move(fb).Finish();
    ASSERT_TRUE(fgraph.has_value()) << fgraph.error().detail;

    auto fexec = ref::Executor::Create(*fgraph);
    ASSERT_TRUE(fexec.has_value()) << fexec.error().detail;
    for (std::size_t r = 0; r < f_formats.size(); ++r) {
      if (fw_ids[r].valid()) ASSERT_TRUE(fexec->BindValues(fw_ids[r], f_weights[r]));
    }
    ASSERT_TRUE(fexec->BindValues(fstream_id, stream_f32));
    ASSERT_TRUE(fexec->BindValues(ffrnn_id, frnn_f32));
    for (const StepInput& input : fstep_inputs) {
      auto values = InputValues(input, shape, tokens);
      ASSERT_TRUE(values.has_value()) << values.error();
      ASSERT_TRUE(fexec->BindInts(input.tensor, *values));
    }
    ASSERT_TRUE(fexec->Run().has_value());
    auto fgot_logits = fexec->Values(femitted->logits);
    ASSERT_TRUE(fgot_logits.has_value());
    EXPECT_LE(Gap(*fgot_logits, ref_io.logits), 1e-5);
    auto fgot_tokens = fexec->Ints(femitted->greedy);
    ASSERT_TRUE(fgot_tokens.has_value());
    ASSERT_EQ(fgot_tokens->size(), ref_io.tokens_out.size());
    for (std::size_t i = 0; i < fgot_tokens->size(); ++i) {
      EXPECT_EQ((*fgot_tokens)[i], ref_io.tokens_out[i]) << "folded segs=" << segs << " i=" << i;
    }
  }

  // Negative check: markov_w1 with fewer rows than output vocabulary must be refused at emit time.
  {
    ir::Builder bad_b;
    StepContext bad_ctx(
        bad_b, {{.first_row = 0, .rows = 4, .past = 10, .read_cells = 256, .outputs = 3}}, true);
    std::vector<ir::TensorId> bad_w(formats.size());
    for (const std::uint16_t r : {r_weight, r_w1, r_rproj, r_rbias, r_hout, r_hbias}) {
      const auto fmt = (r == r_w1) ? Matrix(Encoding::kF32, rank, vocab - 1) : formats[r];
      bad_w[r] = bad_b.Weight(fmt, ir::WeightRef{.stage = 0, .component = 0, .role = r, .layer = 0},
                              head->def->roles[r].name);
    }
    const ir::TensorId bad_stream =
        bad_b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, 4})), "stream");
    const ir::TensorId bad_frnn =
        bad_b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, 1})), "f_rnn");
    Fragment bad_frag{
        .b = bad_b,
        .instance = *head,
        .step = bad_ctx,
        .stream = bad_stream,
        .weight = [&](std::uint16_t role) { return bad_w.at(role); },
        .side = [&](std::string_view name) { return name == "f_rnn" ? bad_frnn : ir::TensorId{}; }};
    EXPECT_FALSE(head->def->emit(bad_frag).has_value());
  }
}

TEST(Components, UnpatchifySpatialMatchesReference) {
  const ComponentDef* def = Find("unpatchify.spatial", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_NE(def->spatial, nullptr);
  spec::ComponentRef ref{.kind = "unpatchify.spatial",
                         .version = 1,
                         .params = {{"channels", std::int64_t{2}},
                                    {"grid_h", std::int64_t{2}},
                                    {"grid_w", std::int64_t{2}},
                                    {"patch_h", std::int64_t{2}},
                                    {"patch_w", std::int64_t{2}}}};
  auto params = Params::Of(def->params, ref);
  ASSERT_TRUE(params.has_value()) << params.error();
  Instance inst{
      .def = def, .ref = &ref, .params = std::move(*params), .stage = {}, .site = Site::kLayer};
  const SpatialShape in_shape{1, 4, 8, 1};
  auto out_shape = def->spatial->infer_shape(inst, in_shape, std::nullopt);
  ASSERT_TRUE(out_shape.has_value()) << out_shape.error();
  EXPECT_EQ(out_shape->height, 16U);
  EXPECT_EQ(out_shape->channels, 2U);

  std::vector<double> vals(32);
  for (std::size_t i = 0; i < vals.size(); ++i) vals[i] = static_cast<double>(i + 1);
  SpatialRefIO io{.instance = inst, .shape = in_shape, .input = vals};
  ASSERT_TRUE(def->spatial->reference(io).has_value());
  ASSERT_EQ(io.output.size(), 32U);
  // Patch (ht=0, wt=0) has row 0; (py=0, px=0, c=0) is ch 0 -> flat src 0 -> dst (y=0,x=0,c=0)=0.
  EXPECT_DOUBLE_EQ(io.output[0], vals[0]);
  // Patch (ht=0, wt=0), (py=0, px=1, c=0) is ch 2 -> src 0 + 4*2 = 8 -> dst (y=0,x=1,c=0)=1.
  EXPECT_DOUBLE_EQ(io.output[1], vals[8]);
  // Patch (ht=0, wt=0), (py=1, px=0, c=0) is ch 4 -> src 0 + 4*4 = 16 -> dst (y=1,x=0,c=0)=4.
  EXPECT_DOUBLE_EQ(io.output[4], vals[16]);
}

TEST(Components, FfnMoeDualRouterGroupTopKAndSpatial) {
  const ComponentDef* def = Find("ffn.moe", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_NE(def->spatial, nullptr);
  EXPECT_TRUE(def->spatial->optional_carry);
  spec::ComponentRef ref{.kind = "ffn.moe",
                         .version = 1,
                         .params = {{"activation", std::string("silu")},
                                    {"dual_router", true},
                                    {"eps", 1e-6},
                                    {"expert_hidden", std::int64_t{16}},
                                    {"experts", std::int64_t{8}},
                                    {"hidden", std::int64_t{16}},
                                    {"n_group", std::int64_t{4}},
                                    {"normalize", true},
                                    {"placement", std::string("none")},
                                    {"route_scale", 2.5},
                                    {"router", std::string("sigmoid_topk")},
                                    {"router_bias", true},
                                    {"router_input", std::string("stream")},
                                    {"topk_group", std::int64_t{2}},
                                    {"used", std::int64_t{2}}}};
  auto params = Params::Of(def->params, ref);
  ASSERT_TRUE(params.has_value()) << params.error();
  Instance inst{.def = def,
                .ref = &ref,
                .params = std::move(*params),
                .stage = {.width = 8, .context = 16, .streams = 1},
                .site = Site::kLayer};
  auto shapes = def->shapes(inst);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();
  EXPECT_EQ(shapes->size(), 10U);
}

TEST(ComponentsTest, DsparkMarkovMatchesReferenceAtSingleAndMultiSlot) {
  // Verify head.linear with markov_w1/markov_w2 (with and without conf_proj)
  // matches the scalar FP64 reference for both single-segment (C1) and uniform
  // multi-segment (C2) batched Markov steps.
  const std::uint64_t width = 16;
  const std::uint64_t vocab = 32;
  const std::uint64_t rank = 8;
  StageFacts facts{.width = width, .context = 256};

  for (const bool with_conf : {false, true}) {
    auto head = MakeInstance(
        C("head.linear", {P("gather", ParamValue(false)), P("markov", ParamValue(true)),
                          P("confidence", ParamValue(with_conf))}),
        facts, Site::kOutput, 0, 1);
    ASSERT_TRUE(head.has_value()) << head.error();

    const std::uint16_t r_weight = *RoleIndex(*head->def, "weight");
    const std::uint16_t r_w1 = *RoleIndex(*head->def, "markov_w1");
    const std::uint16_t r_w2 = *RoleIndex(*head->def, "markov_w2");
    const std::uint16_t r_conf = *RoleIndex(*head->def, "conf_proj");
    std::vector<format::TensorFormat> formats(head->def->roles.size(), Vector(1));
    formats[r_weight] = Matrix(Encoding::kF32, width, vocab);
    formats[r_w1] = Matrix(Encoding::kF32, rank, vocab);
    formats[r_w2] = Matrix(Encoding::kF32, rank, vocab);
    formats[r_conf] = Matrix(Encoding::kF32, width + rank, 1);

    std::vector<std::vector<float>> weights(formats.size());
    for (const std::uint16_t r : {r_weight, r_w1, r_w2, r_conf}) {
      const std::size_t n = formats[r].shape.ne[0] * formats[r].shape.ne[1];
      weights[r].resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        weights[r][i] = 0.1F * std::sin(static_cast<float>((r + 1) * 97 + (i * 13)) * 0.041F);
      }
    }

    for (const std::size_t segs : {std::size_t{1}, std::size_t{2}}) {
      planner::StepShape shape{};
      std::vector<SegmentRows> seg_rows;
      std::vector<std::int32_t> tokens;
      std::vector<RefSegment> ref_segs;
      for (std::size_t s = 0; s < segs; ++s) {
        const auto past = static_cast<std::uint32_t>(10 + (s * 5));
        shape.segments.push_back(Seg(static_cast<std::uint8_t>(s), 3, past, 256, 3));
        seg_rows.push_back({.first_row = static_cast<std::uint32_t>(s * 3),
                            .rows = 3,
                            .past = past,
                            .read_cells = 256,
                            .outputs = 3});
        ref_segs.push_back({.rows = 3, .outputs = 3});
        tokens.push_back(static_cast<std::int32_t>(2 + (s * 9)));
        tokens.push_back(0);
        tokens.push_back(0);
      }
      const std::size_t total_rows = segs * 3;
      std::vector<float> stream_f32(width * total_rows);
      std::vector<double> stream_f64(width * total_rows);
      for (std::size_t i = 0; i < stream_f32.size(); ++i) {
        stream_f32[i] = 0.25F * std::cos(static_cast<float>(i * 19 + 3) * 0.067F);
        stream_f64[i] = stream_f32[i];
      }

      RefIO ref_io{.instance = &*head,
                   .segments = ref_segs,
                   .tokens = tokens,
                   .stream = stream_f64,
                   .weights = weights,
                   .greedy = true};
      ASSERT_TRUE(head->def->reference(ref_io).has_value());
      ASSERT_EQ(ref_io.logits.size(), total_rows * vocab);
      ASSERT_EQ(ref_io.tokens_out.size(), total_rows);
      if (with_conf) ASSERT_EQ(ref_io.confidence_out.size(), total_rows);

      ir::Builder b;
      StepContext ctx(b, seg_rows, true);
      std::vector<ir::TensorId> w_ids(formats.size());
      for (const std::uint16_t r : {r_weight, r_w1, r_w2, r_conf}) {
        w_ids[r] =
            b.Weight(formats[r], ir::WeightRef{.stage = 0, .component = 0, .role = r, .layer = 0},
                     head->def->roles[r].name);
      }
      const ir::TensorId stream_id =
          b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, total_rows})), "stream");
      Fragment frag{.b = b,
                    .instance = *head,
                    .step = ctx,
                    .stream = stream_id,
                    .weight = [&](std::uint16_t role) { return w_ids.at(role); }};
      auto emitted = head->def->emit(frag);
      ASSERT_TRUE(emitted.has_value()) << emitted.error();
      ASSERT_TRUE(emitted->logits.valid());
      ASSERT_TRUE(emitted->greedy.valid());
      b.Output(emitted->logits);
      b.Output(emitted->greedy);
      if (with_conf) {
        ASSERT_TRUE(emitted->confidence.valid());
        b.Output(emitted->confidence);
      }
      const std::vector<StepInput> step_inputs = ctx.TakeInputs();
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph.has_value()) << graph.error().detail;

      auto exec = ref::Executor::Create(*graph);
      ASSERT_TRUE(exec.has_value()) << exec.error().detail;
      for (const std::uint16_t r : {r_weight, r_w1, r_w2, r_conf}) {
        ASSERT_TRUE(exec->BindValues(w_ids[r], weights[r]));
      }
      ASSERT_TRUE(exec->BindValues(stream_id, stream_f32));
      for (const StepInput& input : step_inputs) {
        auto values = InputValues(input, shape, tokens);
        ASSERT_TRUE(values.has_value()) << values.error();
        ASSERT_TRUE(exec->BindInts(input.tensor, *values));
      }
      ASSERT_TRUE(exec->Run().has_value());

      auto got_logits = exec->Values(emitted->logits);
      ASSERT_TRUE(got_logits.has_value());
      EXPECT_LE(Gap(*got_logits, ref_io.logits), 1e-5);
      auto got_tokens = exec->Ints(emitted->greedy);
      ASSERT_TRUE(got_tokens.has_value());
      ASSERT_EQ(got_tokens->size(), ref_io.tokens_out.size());
      for (std::size_t i = 0; i < got_tokens->size(); ++i) {
        EXPECT_EQ((*got_tokens)[i], ref_io.tokens_out[i])
            << "with_conf=" << with_conf << " segs=" << segs << " i=" << i;
      }
      if (with_conf) {
        auto got_conf = exec->Values(emitted->confidence);
        ASSERT_TRUE(got_conf.has_value());
        EXPECT_LE(Gap(*got_conf, ref_io.confidence_out), 1e-5);
      }
    }
  }
}

TEST(ComponentsTest, SelectorWalkEmitsExactConditionedSoftmaxConfidence) {
  const std::uint64_t width = 16;
  const std::uint64_t rank = 8;
  const std::int64_t top_k = 8;
  StageFacts facts{.width = width, .context = 256};

  for (const std::uint64_t vocab : {std::uint64_t{32}, std::uint64_t{16384}}) {
    auto head = MakeInstance(
        C("head.linear", {P("gather", ParamValue(true)), P("selector_top_k", ParamValue(top_k))}),
        facts, Site::kOutput, 0, 1);
    ASSERT_TRUE(head.has_value()) << head.error();

    const std::uint16_t r_weight = *RoleIndex(*head->def, "weight");
    const std::uint16_t r_hidden = *RoleIndex(*head->def, "selector_hidden");
    const std::uint16_t r_prev = *RoleIndex(*head->def, "selector_prev");
    const std::uint16_t r_next = *RoleIndex(*head->def, "selector_next");
    std::vector<format::TensorFormat> formats(head->def->roles.size(), Vector(1));
    formats[r_weight] = Matrix(Encoding::kF32, width, vocab);
    formats[r_hidden] = Matrix(Encoding::kF32, width, rank);
    formats[r_prev] = Matrix(Encoding::kF32, rank, vocab);
    formats[r_next] = Matrix(Encoding::kF32, rank, vocab);

    std::vector<std::vector<float>> weights(formats.size());
    const float w_amp = vocab > 64U ? 2.5F : 0.2F;
    for (const std::uint16_t r : {r_weight, r_hidden, r_prev, r_next}) {
      const std::size_t n = formats[r].shape.ne[0] * formats[r].shape.ne[1];
      weights[r].resize(n);
      const float amp = r == r_weight ? w_amp : 0.2F;
      for (std::size_t i = 0; i < n; ++i) {
        weights[r][i] =
            amp * std::sin(static_cast<float>((std::size_t{r + 1U} * 73U) + (i * 17U)) * 0.053F);
      }
    }

    const std::initializer_list<std::size_t> seg_counts =
        vocab <= 64U ? std::initializer_list<std::size_t>{1, 2}
                     : std::initializer_list<std::size_t>{1};
    const std::initializer_list<std::uint32_t> out_counts =
        vocab <= 64U ? std::initializer_list<std::uint32_t>{1U, 3U}
                     : std::initializer_list<std::uint32_t>{1U};
    for (const std::size_t segs : seg_counts) {
      for (const std::uint32_t out_per_seg : out_counts) {
        const std::uint32_t rows_per_seg = out_per_seg + 1U;
        planner::StepShape shape{};
        std::vector<SegmentRows> seg_rows;
        std::vector<std::int32_t> tokens;
        std::vector<RefSegment> ref_segs;
        for (std::size_t s = 0; s < segs; ++s) {
          const auto past = static_cast<std::uint32_t>(10 + (s * 5));
          shape.segments.push_back(
              Seg(static_cast<std::uint8_t>(s), rows_per_seg, past, 256, out_per_seg));
          seg_rows.push_back({.first_row = static_cast<std::uint32_t>(s * rows_per_seg),
                              .rows = rows_per_seg,
                              .past = past,
                              .read_cells = 256,
                              .outputs = out_per_seg});
          ref_segs.push_back({.rows = rows_per_seg, .outputs = out_per_seg});
          tokens.push_back(static_cast<std::int32_t>(3 + (s * 7)));
          for (std::uint32_t i = 0; i < out_per_seg; ++i) tokens.push_back(0);
        }
        const std::size_t total_rows = segs * rows_per_seg;
        const std::size_t total_outputs = segs * out_per_seg;
        std::vector<float> stream_f32(width * total_rows);
        std::vector<double> stream_f64(width * total_rows);
        for (std::size_t i = 0; i < stream_f32.size(); ++i) {
          stream_f32[i] = 0.35F * std::cos(static_cast<float>((i * 23U) + 5U) * 0.071F);
          stream_f64[i] = stream_f32[i];
        }

        RefIO ref_io{.instance = &*head,
                     .segments = ref_segs,
                     .tokens = tokens,
                     .stream = stream_f64,
                     .weights = weights,
                     .greedy = true};
        ASSERT_TRUE(head->def->reference(ref_io).has_value());
        ASSERT_EQ(ref_io.tokens_out.size(), total_outputs);
        ASSERT_EQ(ref_io.confidence_out.size(), total_outputs);

        ir::Builder b;
        StepContext ctx(b, seg_rows, true);
        std::vector<ir::TensorId> w_ids(formats.size());
        for (const std::uint16_t r : {r_weight, r_hidden, r_prev, r_next}) {
          w_ids[r] =
              b.Weight(formats[r], ir::WeightRef{.stage = 0, .component = 0, .role = r, .layer = 0},
                       head->def->roles[r].name);
        }
        const ir::TensorId stream_id =
            b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, total_rows})), "stream");
        Fragment frag{.b = b,
                      .instance = *head,
                      .step = ctx,
                      .stream = stream_id,
                      .weight = [&](std::uint16_t role) { return w_ids.at(role); }};
        auto emitted = head->def->emit(frag);
        ASSERT_TRUE(emitted.has_value()) << emitted.error();
        ASSERT_TRUE(emitted->logits.valid());
        ASSERT_TRUE(emitted->greedy.valid());
        ASSERT_TRUE(emitted->confidence.valid());
        EXPECT_EQ(b.tensor(emitted->confidence).ne(0), 1U);
        EXPECT_EQ(b.tensor(emitted->confidence).ne(1), total_outputs);
        b.Output(emitted->logits);
        b.Output(emitted->greedy);
        b.Output(emitted->confidence);

        const std::vector<StepInput> step_inputs = ctx.TakeInputs();
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph.has_value()) << graph.error().detail;

        auto exec = ref::Executor::Create(*graph);
        ASSERT_TRUE(exec.has_value()) << exec.error().detail;
        for (const std::uint16_t r : {r_weight, r_hidden, r_prev, r_next}) {
          ASSERT_TRUE(exec->BindValues(w_ids[r], weights[r]));
        }
        ASSERT_TRUE(exec->BindValues(stream_id, stream_f32));
        for (const StepInput& input : step_inputs) {
          auto values = InputValues(input, shape, tokens);
          ASSERT_TRUE(values.has_value()) << values.error();
          ASSERT_TRUE(exec->BindInts(input.tensor, *values));
        }
        ASSERT_TRUE(exec->Run().has_value());

        auto got_tokens = exec->Ints(emitted->greedy);
        ASSERT_TRUE(got_tokens.has_value());
        ASSERT_EQ(got_tokens->size(), ref_io.tokens_out.size());
        for (std::size_t i = 0; i < got_tokens->size(); ++i) {
          EXPECT_EQ((*got_tokens)[i], ref_io.tokens_out[i]);
        }
        auto got_conf = exec->Values(emitted->confidence);
        ASSERT_TRUE(got_conf.has_value());
        ASSERT_EQ(got_conf->size(), total_outputs);
        for (const float c : *got_conf) {
          EXPECT_GT(c, 0.0F);
          EXPECT_LE(c, 1.0F);
        }
        EXPECT_LE(Gap(*got_conf, ref_io.confidence_out), 1e-5);
        // Verify conditioned top-k softmax (scale = 1.0 over conditioned scores)
        // differs from unconditioned full-vocab softmax.
        auto got_logits = exec->Values(emitted->logits);
        ASSERT_TRUE(got_logits.has_value());
        double max_uncond_diff = 0.0;
        for (std::size_t col = 0; col < total_outputs; ++col) {
          const auto row = std::span(*got_logits).subspan(col * vocab, vocab);
          double m = row[0];
          for (const float v : row) m = std::max(m, static_cast<double>(v));
          double denom_1 = 0.0;
          for (const float v : row) {
            denom_1 += std::exp(static_cast<double>(v) - m);
          }
          const auto chosen = static_cast<std::size_t>((*got_tokens)[col]);
          const double p1 = std::exp(static_cast<double>(row[chosen]) - m) / denom_1;
          max_uncond_diff =
              std::max(max_uncond_diff, std::abs(static_cast<double>((*got_conf)[col]) - p1));
        }
        EXPECT_GT(max_uncond_diff, 1e-4);
      }
    }
  }
}

// uP residual_scale in attention.dense, ffn.glu, and ffn.moe: default 1.0 emits
// zero extra kScale nodes; non-unit scale (e.g. 0.22) emits a kScale before the
// residual add and matches the reference implementation.
TEST(ComponentsTest, ResidualScaleMatchesReferenceAndIsNoOpAtOne) {
  const std::vector<Step> rows{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}},
       .tokens = {4, 0, 19, 7, 3}},
  };

  // 1. attention.dense
  {
    const ComponentRef attn_default = Attention(0, 0.0, false, "normal", "pre");
    ComponentRef attn_one = attn_default;
    attn_one.params.push_back(P("residual_scale", R(1.0)));
    ComponentRef attn_scaled = attn_default;
    attn_scaled.params.push_back(P("residual_scale", R(0.22)));

    auto in_default = MakeInstance(attn_default, kFacts, Site::kLayer, 0, 1);
    auto in_one = MakeInstance(attn_one, kFacts, Site::kLayer, 0, 1);
    auto in_scaled = MakeInstance(attn_scaled, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in_default.has_value()) << in_default.error();
    ASSERT_TRUE(in_one.has_value()) << in_one.error();
    ASSERT_TRUE(in_scaled.has_value()) << in_scaled.error();

    const std::array<std::uint64_t, 2> cells{32, 32};
    const auto formats = AttentionFormats(Encoding::kF32);
    auto g_default = BuildComponent(*in_default, AttentionSteps(32)[0].shape, formats, cells);
    auto g_one = BuildComponent(*in_one, AttentionSteps(32)[0].shape, formats, cells);
    auto g_scaled = BuildComponent(*in_scaled, AttentionSteps(32)[0].shape, formats, cells);
    ASSERT_TRUE(g_default.has_value()) << g_default.error();
    ASSERT_TRUE(g_one.has_value()) << g_one.error();
    ASSERT_TRUE(g_scaled.has_value()) << g_scaled.error();
    EXPECT_EQ(CountIn(g_one->step.graph, ir::Op::kScale),
              CountIn(g_default->step.graph, ir::Op::kScale));
    EXPECT_EQ(CountIn(g_scaled->step.graph, ir::Op::kScale),
              CountIn(g_default->step.graph, ir::Op::kScale) + 1U);

    Compare(*in_scaled, formats, cells, AttentionSteps(32), kOutputTolerance, kF16StateTolerance);
  }

  // 2. ffn.glu
  {
    const ComponentRef ffn_default = C("ffn.glu", {P("placement", N("pre")), P("eps", R(1e-6)),
                                                   P("activation", N("silu")), P("hidden", I(96))});
    ComponentRef ffn_one = ffn_default;
    ffn_one.params.push_back(P("residual_scale", R(1.0)));
    ComponentRef ffn_scaled = ffn_default;
    ffn_scaled.params.push_back(P("residual_scale", R(0.22)));

    auto in_default = MakeInstance(ffn_default, kFacts, Site::kLayer, 0, 2);
    auto in_one = MakeInstance(ffn_one, kFacts, Site::kLayer, 0, 2);
    auto in_scaled = MakeInstance(ffn_scaled, kFacts, Site::kLayer, 0, 2);
    ASSERT_TRUE(in_default.has_value()) << in_default.error();
    ASSERT_TRUE(in_one.has_value()) << in_one.error();
    ASSERT_TRUE(in_scaled.has_value()) << in_scaled.error();

    const std::vector<format::TensorFormat> f{Vector(kWidth), Matrix(Encoding::kF32, kWidth, 96),
                                              Matrix(Encoding::kF32, kWidth, 96),
                                              Matrix(Encoding::kF32, 96, kWidth), Vector(kWidth)};
    auto g_default = BuildComponent(*in_default, rows[0].shape, f, {});
    auto g_one = BuildComponent(*in_one, rows[0].shape, f, {});
    auto g_scaled = BuildComponent(*in_scaled, rows[0].shape, f, {});
    ASSERT_TRUE(g_default.has_value()) << g_default.error();
    ASSERT_TRUE(g_one.has_value()) << g_one.error();
    ASSERT_TRUE(g_scaled.has_value()) << g_scaled.error();
    EXPECT_EQ(CountIn(g_one->step.graph, ir::Op::kScale),
              CountIn(g_default->step.graph, ir::Op::kScale));
    EXPECT_EQ(CountIn(g_scaled->step.graph, ir::Op::kScale),
              CountIn(g_default->step.graph, ir::Op::kScale) + 1U);

    Compare(*in_scaled, f, {}, rows, 1e-5);
  }

  // 3. ffn.moe
  {
    const ComponentRef moe_default = Moe(true, true, true);
    ComponentRef moe_one = moe_default;
    moe_one.params.push_back(P("residual_scale", R(1.0)));
    ComponentRef moe_scaled = moe_default;
    moe_scaled.params.push_back(P("residual_scale", R(0.22)));

    auto in_default = MakeInstance(moe_default, kFacts, Site::kLayer, 0, 2);
    auto in_one = MakeInstance(moe_one, kFacts, Site::kLayer, 0, 2);
    auto in_scaled = MakeInstance(moe_scaled, kFacts, Site::kLayer, 0, 2);
    ASSERT_TRUE(in_default.has_value()) << in_default.error();
    ASSERT_TRUE(in_one.has_value()) << in_one.error();
    ASSERT_TRUE(in_scaled.has_value()) << in_scaled.error();

    const auto f = MoeFormats(Encoding::kF32, true);
    auto g_default = BuildComponent(*in_default, rows[0].shape, f, {});
    auto g_one = BuildComponent(*in_one, rows[0].shape, f, {});
    auto g_scaled = BuildComponent(*in_scaled, rows[0].shape, f, {});
    ASSERT_TRUE(g_default.has_value()) << g_default.error();
    ASSERT_TRUE(g_one.has_value()) << g_one.error();
    ASSERT_TRUE(g_scaled.has_value()) << g_scaled.error();
    EXPECT_EQ(CountIn(g_one->step.graph, ir::Op::kScale),
              CountIn(g_default->step.graph, ir::Op::kScale));
    EXPECT_EQ(CountIn(g_scaled->step.graph, ir::Op::kScale),
              CountIn(g_default->step.graph, ir::Op::kScale) + 1U);

    Compare(*in_scaled, f, {}, rows, 1e-5);
  }
}

TEST(ComponentsTest, EmbeddingTokenPagedMatchesResidentAndReferenceBitForBit) {
  const ComponentDef* def = Find("embedding.token", 1);
  ASSERT_NE(def, nullptr);
  ASSERT_FALSE(def->roles.empty());
  EXPECT_TRUE(def->roles[0].rows_on_demand);
  EXPECT_TRUE(def->roles[0].import_transform.row_table);
  EXPECT_TRUE(def->side_media_rows);
  ASSERT_NE(def->side_rows, nullptr);
  ASSERT_NE(def->side_count, nullptr);

  // Verify EmbeddingRows mapping (ordinary tokens, media keys -> 0, -1 / OOB refused).
  {
    auto inst = MakeInstance(C("embedding.token", {}), kFacts, Site::kEmbedding, 0, 0);
    ASSERT_TRUE(inst.has_value()) << inst.error();
    EXPECT_EQ(def->side_count(*inst), 1U);
    const std::array<std::int32_t, 4> history{5, -42, 11, -1};
    std::int32_t out = -99;
    ASSERT_TRUE(def->side_rows(*inst, history, 0, std::span(&out, 1)).has_value());
    EXPECT_EQ(out, 5);
    ASSERT_TRUE(def->side_rows(*inst, history, 1, std::span(&out, 1)).has_value());
    EXPECT_EQ(out, 0);
    ASSERT_TRUE(def->side_rows(*inst, history, 2, std::span(&out, 1)).has_value());
    EXPECT_EQ(out, 11);
    EXPECT_FALSE(def->side_rows(*inst, history, 3, std::span(&out, 1)).has_value());
    EXPECT_FALSE(def->side_rows(*inst, history, 4, std::span(&out, 1)).has_value());
  }

  // Test both plain scaled embedding (Gemma-style sqrt(d)) and scaled + RMS-normed
  // embedding (Inkling-2 style norm_eps + norm_weight) in a full StepGraph.
  constexpr std::uint64_t kVocab = 16;
  constexpr std::uint64_t kEmbWidth = 8;
  const std::vector<std::int32_t> tokens{3, 11, 3, 7, 11};
  const std::vector<std::int32_t> distinct{3, 7, 11};
  const std::vector<std::int32_t> remapped_slots{0, 2, 0, 1, 2};

  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> table_vals(kVocab * kEmbWidth);
  for (float& v : table_vals) v = 0.5F * dist(rng);
  std::vector<float> norm_vals(kEmbWidth);
  for (float& v : norm_vals) v = 1.0F + 0.25F * dist(rng);
  std::vector<float> head_vals(kVocab * kEmbWidth);
  for (float& v : head_vals) v = 0.25F * dist(rng);

  // Build compacted slot table matching the deduplicated distinct rows (as PleRowPlan stages).
  std::vector<float> paged_table_vals(kVocab * kEmbWidth, 0.0F);
  for (std::size_t slot = 0; slot < distinct.size(); ++slot) {
    const auto tok = static_cast<std::size_t>(distinct[slot]);
    std::copy_n(table_vals.data() + (tok * kEmbWidth), kEmbWidth,
                paged_table_vals.data() + (slot * kEmbWidth));
  }

  for (const bool with_norm : {false, true}) {
    SCOPED_TRACE(with_norm ? "scaled+norm" : "scaled-only");
    spec::Stage stage{
        .name = "target", .role = spec::StageRole::kTarget, .artifact = 0, .context = 64};
    stage.stream.width = kEmbWidth;
    if (with_norm) {
      stage.embedding =
          C("embedding.token", {P("scale", R(std::sqrt(static_cast<double>(kEmbWidth)))),
                                P("norm_eps", R(1e-5)), P("norm_weight", ParamValue(true))});
      stage.embedding->weights = {{.role = "table", .tensor = "emb.weight"},
                                  {.role = "norm", .tensor = "emb.norm"}};
    } else {
      stage.embedding =
          C("embedding.token", {P("scale", R(std::sqrt(static_cast<double>(kEmbWidth))))});
      stage.embedding->weights = {{.role = "table", .tensor = "emb.weight"}};
    }
    stage.heads.output = C("head.linear", {});
    stage.heads.output->weights = {{.role = "weight", .tensor = "lm_head.weight"}};
    spec::ModelSpec model{.pipeline = spec::PipelineKind::kLlm, .stages = {stage}};

    std::vector<BoundTensor> tensors{
        {.name = "emb.weight",
         .format = ir::Dense(Encoding::kF32, ir::ShapeOf({kEmbWidth, kVocab}))},
        {.name = "lm_head.weight",
         .format = ir::Dense(Encoding::kF32, ir::ShapeOf({kEmbWidth, kVocab}))},
    };
    if (with_norm) {
      tensors.push_back(
          {.name = "emb.norm", .format = ir::Dense(Encoding::kF32, ir::ShapeOf({kEmbWidth}))});
    }
    auto layout = StageLayout(model, 0, 64, 16);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const Bindings bindings{.tensors = tensors, .state = &*layout};
    const planner::StepShape shape{
        .stage = 0,
        .segments = {Seg(0, static_cast<std::uint32_t>(tokens.size()), 0, 64,
                         static_cast<std::uint32_t>(tokens.size()))}};

    auto resident_step =
        BuildStep(model, 0, shape, bindings, {.narrow = false, .paged_embedding = false});
    ASSERT_TRUE(resident_step.has_value()) << resident_step.error();
    auto paged_step =
        BuildStep(model, 0, shape, bindings, {.narrow = false, .paged_embedding = true});
    ASSERT_TRUE(paged_step.has_value()) << paged_step.error();

    // Resident uses kTokens; paged uses kSideRows(component=0) and no kTokens.
    EXPECT_TRUE(std::ranges::any_of(
        resident_step->inputs, [](const StepInput& in) { return in.kind == InputKind::kTokens; }));
    EXPECT_TRUE(std::ranges::none_of(resident_step->inputs, [](const StepInput& in) {
      return in.kind == InputKind::kSideRows;
    }));
    EXPECT_TRUE(std::ranges::none_of(
        paged_step->inputs, [](const StepInput& in) { return in.kind == InputKind::kTokens; }));
    const auto side_it = std::ranges::find_if(paged_step->inputs, [](const StepInput& in) {
      return in.kind == InputKind::kSideRows && in.component == 0;
    });
    ASSERT_NE(side_it, paged_step->inputs.end());

    const auto run_step = [&](const StepGraph& step, const std::vector<float>& emb_table,
                              const std::vector<std::int32_t>& ids) -> std::vector<float> {
      auto exec = ref::Executor::Create(step.graph);
      EXPECT_TRUE(exec.has_value());
      for (const StepWeight& w : step.weights) {
        if (w.ref.component == 0 && w.ref.role == 0) {
          EXPECT_TRUE(exec->BindValues(w.tensor, emb_table));
        } else if (w.ref.component == 0 && w.ref.role == 1) {
          EXPECT_TRUE(exec->BindValues(w.tensor, norm_vals));
        } else {
          EXPECT_TRUE(exec->BindValues(w.tensor, head_vals));
        }
      }
      for (const StepInput& in : step.inputs) {
        if (in.kind == InputKind::kTokens || in.kind == InputKind::kSideRows) {
          std::vector<std::int64_t> wide(ids.begin(), ids.end());
          EXPECT_TRUE(exec->BindInts(in.tensor, wide));
        } else {
          auto vals = InputValues(in, shape, tokens);
          EXPECT_TRUE(vals.has_value());
          EXPECT_TRUE(exec->BindInts(in.tensor, *vals));
        }
      }
      auto ran = exec->Run();
      EXPECT_TRUE(ran.has_value());
      auto out = exec->Values(step.logits);
      EXPECT_TRUE(out.has_value());
      return *out;
    };

    const auto resident_logits = run_step(*resident_step, table_vals, tokens);
    const auto paged_logits = run_step(*paged_step, paged_table_vals, remapped_slots);
    ASSERT_EQ(resident_logits.size(), paged_logits.size());
    // Bit-for-bit match between resident and paged execution.
    for (std::size_t i = 0; i < resident_logits.size(); ++i) {
      EXPECT_EQ(resident_logits[i], paged_logits[i]) << "mismatch at index " << i;
    }

    // Also verify against EmbeddingReference + linear head.
    auto emb_inst = MakeInstance(*stage.embedding, StageFacts{.width = kEmbWidth, .context = 64},
                                 Site::kEmbedding, 0, 0);
    ASSERT_TRUE(emb_inst.has_value()) << emb_inst.error();
    RefIO ref_io{.instance = &*emb_inst};
    ref_io.segments = {{.rows = static_cast<std::uint32_t>(tokens.size()),
                        .past = 0,
                        .read_cells = 64,
                        .outputs = static_cast<std::uint32_t>(tokens.size())}};
    ref_io.tokens = tokens;
    ref_io.weights = {table_vals, norm_vals};
    ASSERT_TRUE(def->reference(ref_io).has_value());
    for (std::size_t r = 0; r < tokens.size(); ++r) {
      for (std::uint64_t v = 0; v < kVocab; ++v) {
        double dot = 0.0;
        for (std::uint64_t k = 0; k < kEmbWidth; ++k) {
          dot += ref_io.stream[(r * kEmbWidth) + k] *
                 static_cast<double>(head_vals[(v * kEmbWidth) + k]);
        }
        EXPECT_NEAR(paged_logits[(r * kVocab) + v], static_cast<float>(dot), 1e-5F);
      }
    }
  }
}

TEST(ComponentsTest, FfnGluSiluClampMatchesReference) {
  constexpr std::uint64_t kHidden = 32;
  auto in = MakeInstance(
      C("ffn.glu", {P("placement", N("bare")), P("eps", R(1e-5)), P("activation", N("silu_clamp")),
                    P("hidden", I(kHidden)), P("limit", R(0.5))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();
  std::vector<format::TensorFormat> formats(7);
  formats[1] = Matrix(Encoding::kF32, kWidth, kHidden);
  formats[2] = Matrix(Encoding::kF32, kWidth, kHidden);
  formats[3] = Matrix(Encoding::kF32, kHidden, kWidth);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 4, 0, 0, 4)}}},
  };
  Compare(*in, formats, {}, steps, 1e-4);
}

TEST(ComponentsTest, KdaFusedQkvAndQkEpsMatchReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kHeadDim = 16;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kFRank = 8;
  constexpr std::uint64_t kGRank = 8;
  constexpr std::uint64_t kHd = kHeads * kHeadDim;
  auto in = MakeInstance(
      C("attention.kda",
        {P("placement", N("none")), P("output_gate", N("sigmoid")), P("conv", I(kConv)),
         P("eps", R(1e-5)), P("qk_eps", R(1e-6)), P("head_dim", I(kHeadDim)), P("heads", I(kHeads)),
         P("f_rank", I(kFRank)), P("g_rank", I(kGRank)), P("a_log", ParamValue(true)),
         P("fused_qkv", ParamValue(true)), P("gate_lower_bound", R(-5.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();
  std::vector<format::TensorFormat> formats(19);
  formats[6] = Matrix(Encoding::kF32, kWidth, kFRank);
  formats[7] = Matrix(Encoding::kF32, kFRank, kHd);
  formats[8] = Vector(kHd);
  formats[9] = Vector(kHeads);
  formats[10] = Matrix(Encoding::kF32, kWidth, kHeads);
  formats[11] = Matrix(Encoding::kF32, kWidth, kGRank);
  formats[12] = Matrix(Encoding::kF32, kGRank, kHd);
  formats[13] = Vector(kHeadDim);
  formats[14] = Matrix(Encoding::kF32, kHd, kWidth);
  formats[17] = Matrix(Encoding::kF32, kWidth, 3 * kHd);
  formats[18] = Matrix(Encoding::kF32, kConv, 3 * kHd);
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 0, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 0, 1)}}},
      {.shape = {.segments = {Seg(0, 2, 4, 0, 2), Seg(1, 3, 0, 0, 3)}}},
  };
  const std::array<std::uint64_t, 2> fixed_cells{1, 1};
  Compare(*in, formats, fixed_cells, steps, 1e-4);
}

TEST(ComponentsTest, MlaDsaKpoolIndexerShortAndLongSparseMatchReference) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 8;
  constexpr std::uint64_t kVDim = 8;
  constexpr std::uint64_t kIdxHeads = 2;
  constexpr std::uint64_t kIdxDim = 8;
  constexpr std::uint64_t kIdxKpool = 4;
  constexpr std::uint64_t kIdxTopK = 8;  // 2 groups of 4 tokens + up to 3 tail tokens
  auto in = MakeInstance(
      C("attention.mla",
        {P("placement", N("none")), P("eps", R(1e-5)), P("heads", I(kHeads)),
         P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
         P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(0)), P("v_dim", I(kVDim)),
         P("split_kv_b", ParamValue(false)), P("nope", ParamValue(true)), P("cache", N("latent")),
         P("indexer", ParamValue(true)), P("index_heads", I(kIdxHeads)), P("index_dim", I(kIdxDim)),
         P("index_topk", I(kIdxTopK)), P("index_kpool", I(kIdxKpool)),
         P("index_select_tail", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();
  std::vector<format::TensorFormat> formats(19);
  formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
  formats[2] = Vector(kQLoraRank);
  formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkNopeDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank);
  formats[5] = Vector(kKvLoraRank);
  formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[12] = Matrix(Encoding::kF32, kQLoraRank, kIdxHeads * kIdxDim);
  formats[13] = Matrix(Encoding::kF32, kWidth, kIdxDim);
  formats[14] = Vector(kIdxDim);
  formats[15] = Vector(kIdxDim);
  formats[16] = Matrix(Encoding::kF32, kWidth, kIdxHeads);
  formats[17] = Matrix(Encoding::kF32, kWidth, kIdxDim);
  formats[18] = Matrix(Encoding::kF32, kIdxDim, kIdxKpool);
  // Step 0: 3 tokens (read=8 <= index_topk=8 -> short-circuit path, ring only, 0 complete groups)
  // Step 1: 1 decode token -> pos 3 (read=8 <= 8 -> short-circuit, flushes group 0 from ring+row)
  // Step 2: 2 decode tokens -> pos 4..5 (read=8 <= 8 -> short-circuit, 2 tokens in ring)
  // Step 3: 7 tokens -> 13 total (read=64 > 8 -> sparse: 3 complete groups > 2 budget + 1 tail)
  // Step 4: 1 decode token -> 14 total (read=64 > 8 -> sparse: 3 complete groups + 2 tail)
  // Step 5: 1 decode token -> 15 total (read=64 > 8 -> sparse: 3 complete groups + 3 tail)
  // Step 6: 1 decode token -> 16 total (read=64 > 8 -> sparse: flushes group 3, 4 groups, 0 tail)
  // Step 7: 1 decode token -> 17 total (read=64 > 8 -> sparse: 4 complete groups + 1 tail)
  // Step 8: batched B=2: seg 0 sparse (pos 17, 2 tail) + seg 1 short-circuit (pos 0..2, read=8)
  // Step 9: batched B=2: seg 0 sparse (pos 18, 3 tail) + seg 1 sparse (pos 3..12, 13 total, 1 tail)
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 8, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 8, 1)}}},
      {.shape = {.segments = {Seg(0, 2, 4, 8, 2)}}},
      {.shape = {.segments = {Seg(0, 7, 6, 64, 7)}}},
      {.shape = {.segments = {Seg(0, 1, 13, 64, 1)}}},
      {.shape = {.segments = {Seg(0, 1, 14, 64, 1)}}},
      {.shape = {.segments = {Seg(0, 1, 15, 64, 1)}}},
      {.shape = {.segments = {Seg(0, 1, 16, 64, 1)}}},
      {.shape = {.segments = {Seg(0, 1, 17, 64, 1), Seg(1, 3, 0, 8, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 18, 64, 1), Seg(1, 10, 3, 64, 10)}}},
  };
  const std::array<std::uint64_t, 4> cells{64, 32, 32, 32};
  Compare(*in, formats, cells, steps, 2e-3);
}

TEST(ComponentsTest, MlaSelectTailDensePrefixSplitIsInShapeParameters) {
  auto make_mla = [](std::int64_t topk) {
    return MakeInstance(
        C("attention.mla",
          {P("placement", N("none")), P("eps", R(1e-5)), P("heads", I(4)), P("q_lora_rank", I(16)),
           P("kv_lora_rank", I(512)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(0)),
           P("v_dim", I(16)), P("split_kv_b", ParamValue(false)), P("nope", ParamValue(true)),
           P("cache", N("latent")), P("indexer", ParamValue(true)), P("index_heads", I(2)),
           P("index_dim", I(8)), P("index_topk", I(topk)), P("index_kpool", I(4)),
           P("index_select_tail", ParamValue(true))}),
        kFacts, Site::kLayer, 0, 1);
  };

  auto eval = [](const Instance& in, std::uint32_t rows, std::uint32_t past,
                 std::uint32_t read_align) {
    const ShapeGeometry g = in.def->shape_geometry(in);
    model::ShapeParameterSink count;
    in.def->shape_parameters(g, rows, past, read_align, count);
    const auto n = count.Finish();
    EXPECT_TRUE(n.has_value());
    std::vector<std::uint64_t> words(n.value_or(0));
    model::ShapeParameterSink fill(words);
    in.def->shape_parameters(g, rows, past, read_align, fill);
    EXPECT_TRUE(fill.Finish().has_value());
    auto observe = model::ShapeParameterSink::Observe(past, 1U << 20U);
    in.def->shape_parameters(g, rows, past, read_align, observe);
    const auto obs = observe.Next();
    EXPECT_TRUE(obs.has_value());
    return std::pair{std::move(words), obs ? *obs : model::ShapeParameterSink::Observation{}};
  };

  auto mla = make_mla(2048);
  ASSERT_TRUE(mla.has_value()) << mla.error();
  ASSERT_NE(mla->def->shape_parameters, nullptr);
  EXPECT_TRUE(mla->def->shape_parameter_intervals);

  // Word layout for select_tail MLA without temperature scaling:
  // [0]: compressor blocks, [1]: compressed read, [2]: sparse (0/1), [3]: split_dense.
  for (const std::uint32_t read_align : {256U, 2048U}) {
    SCOPED_TRACE(read_align);
    const auto [w_1952, o_1952] = eval(*mla, 128, 1952, read_align);
    const auto [w_2016, o_2016] = eval(*mla, 128, 2016, read_align);
    ASSERT_EQ(w_1952.size(), 4U);
    ASSERT_EQ(w_2016.size(), 4U);
    EXPECT_EQ(w_1952[2], 1U);
    EXPECT_EQ(w_1952[3], 96U);
    EXPECT_EQ(w_2016[2], 1U);
    EXPECT_EQ(w_2016[3], 0U);
    EXPECT_NE(w_1952, w_2016);
    ASSERT_TRUE(o_1952.next.has_value());
    EXPECT_EQ(*o_1952.next, 1953U);

    // Same Segment (past is ignored by Segment::operator==) must yield distinct PlanKeys and
    // hashes.
    const std::uint32_t read_cells = execution::ReadCellsFor(2016U + 128U, read_align, 0, 65536);
    planner::PlanKey k_1952{
        .shape = {.segments = {Seg(0, 128, 1952, read_cells, 128)}, .read_align = read_align},
        .parameters = w_1952};
    planner::PlanKey k_2016{
        .shape = {.segments = {Seg(0, 128, 2016, read_cells, 128)}, .read_align = read_align},
        .parameters = w_2016};
    EXPECT_NE(k_1952, k_2016);
    EXPECT_NE(execution::HashOf(k_1952), execution::HashOf(k_2016));

    // Case 1: past >= topk stays position-invariant (split_dense = 0, no boundary from word 3).
    const auto [w_2048, o_2048] = eval(*mla, 128, 2048, read_align);
    const auto [w_4096, o_4096] = eval(*mla, 128, 4096, read_align);
    ASSERT_EQ(w_2048.size(), 4U);
    ASSERT_EQ(w_4096.size(), 4U);
    EXPECT_EQ(w_2048[2], 1U);
    EXPECT_EQ(w_2048[3], 0U);
    EXPECT_EQ(w_4096[2], 1U);
    EXPECT_EQ(w_4096[3], 0U);
    if (o_2048.next) EXPECT_NE(o_2048.word, 3U);
    if (o_4096.next) EXPECT_NE(o_4096.word, 3U);

    // Case 2: past < topk with topk - past < 64 stays 0 forever (no boundary from word 3).
    if (o_2016.next) EXPECT_NE(o_2016.word, 3U);

    // Boundary around past = 1856, 1920 (dense: padded = 2048) vs 1921 (sparse: split_dense = 127).
    const auto [w_1856, o_1856] = eval(*mla, 128, 1856, read_align);
    const auto [w_1920, o_1920] = eval(*mla, 128, 1920, read_align);
    const auto [w_1921, o_1921] = eval(*mla, 128, 1921, read_align);
    ASSERT_EQ(w_1856.size(), 4U);
    ASSERT_EQ(w_1920.size(), 4U);
    ASSERT_EQ(w_1921.size(), 4U);
    EXPECT_EQ(w_1856[2], 0U);
    EXPECT_EQ(w_1856[3], 0U);
    EXPECT_EQ(w_1920[2], 0U);
    EXPECT_EQ(w_1920[3], 0U);
    EXPECT_EQ(w_1921[2], 1U);
    EXPECT_EQ(w_1921[3], 127U);
    ASSERT_TRUE(o_1920.next.has_value());
    EXPECT_EQ(*o_1920.next, 1921U);
    ASSERT_TRUE(o_1921.next.has_value());
    EXPECT_EQ(*o_1921.next, 1922U);
  }

  // 8K prefill: past = 0 splits at 2048 (next = 1), past = 8192 is invariant (split_dense = 0).
  {
    const auto [w_0, o_0] = eval(*mla, 8192, 0, 256);
    const auto [w_8192, o_8192] = eval(*mla, 8192, 8192, 256);
    ASSERT_EQ(w_0.size(), 4U);
    ASSERT_EQ(w_8192.size(), 4U);
    EXPECT_EQ(w_0[2], 1U);
    EXPECT_EQ(w_0[3], 2048U);
    ASSERT_TRUE(o_0.next.has_value());
    EXPECT_EQ(*o_0.next, 1U);
    EXPECT_EQ(w_8192[2], 1U);
    EXPECT_EQ(w_8192[3], 0U);
    if (o_8192.next) EXPECT_NE(o_8192.word, 3U);
  }

  // Rows <= 64 (including decode rows = 1) never split dense prefix.
  for (const std::uint32_t rows : {1U, 64U}) {
    for (const std::uint32_t past : {0U, 1920U, 1952U, 1984U, 2048U}) {
      const auto [w, o] = eval(*mla, rows, past, 256);
      ASSERT_EQ(w.size(), 4U);
      EXPECT_EQ(w[3], 0U);
      if (o.next) EXPECT_NE(o.word, 3U);
    }
  }

  // Case 4 when sparse is already true (non-aligned topk = 2000, read_align = 256, rows = 128):
  // past = 1800 -> end = 1928, padded = 2048 > 2000 (sparse = 1), rows <= 200 -> split_dense = 0,
  // next = 2000 - 128 + 1 = 1873.
  {
    auto mla_unaligned = make_mla(2000);
    ASSERT_TRUE(mla_unaligned.has_value()) << mla_unaligned.error();
    const auto [w_1800, o_1800] = eval(*mla_unaligned, 128, 1800, 256);
    const auto [w_1872, o_1872] = eval(*mla_unaligned, 128, 1872, 256);
    const auto [w_1873, o_1873] = eval(*mla_unaligned, 128, 1873, 256);
    ASSERT_EQ(w_1800.size(), 4U);
    ASSERT_EQ(w_1872.size(), 4U);
    ASSERT_EQ(w_1873.size(), 4U);
    EXPECT_EQ(w_1800[2], 1U);
    EXPECT_EQ(w_1800[3], 0U);
    EXPECT_EQ(w_1872[2], 1U);
    EXPECT_EQ(w_1872[3], 0U);
    EXPECT_EQ(w_1873[2], 1U);
    EXPECT_EQ(w_1873[3], 127U);
    ASSERT_TRUE(o_1872.next.has_value());
    EXPECT_EQ(*o_1872.next, 1873U);
    ASSERT_TRUE(o_1873.next.has_value());
    EXPECT_EQ(*o_1873.next, 1874U);
  }

  // Exact interval soundness sweep across all boundary transitions (rows = 65, 128).
  for (const std::uint32_t rows : {65U, 128U}) {
    for (const std::uint32_t past :
         {0U, 1856U, 1920U, 1921U, 1952U, 1983U, 1984U, 1985U, 2016U, 2048U}) {
      const auto [w, o] = eval(*mla, rows, past, 256);
      ASSERT_TRUE(o.complete);
      if (o.next) {
        ASSERT_GT(*o.next, past) << rows << " " << past;
        if (*o.next - 1 > past) {
          EXPECT_EQ(eval(*mla, rows, *o.next - 1, 256).first, w) << rows << " " << past;
        }
        EXPECT_NE(eval(*mla, rows, *o.next, 256).first, w) << rows << " " << past;
      }
    }
  }
}

TEST(ComponentsTest, KdaRuntimeKeepCommitEmitsOwnersOps) {
  auto make_spec = [](std::int64_t head_dim, bool fused_qkv) {
    std::vector<Param> params{P("conv", I(4)),   P("eps", R(1e-6)),          P("f_rank", I(8)),
                              P("g_rank", I(8)), P("head_dim", I(head_dim)), P("heads", I(4))};
    if (fused_qkv) {
      params.push_back(P("fused_qkv", ParamValue(true)));
    }
    const ComponentRef comp = C("attention.kda", std::move(params));
    return spec::ModelSpec{.stages = {{.name = "target",
                                       .embedding = C("embedding.token", {}),
                                       .stream = {.streams = 1, .width = kWidth},
                                       .layers = {{.components = {comp}}},
                                       .folds = {"ssm.a_neg_exp"}}}};
  };

  for (const bool fused : {false, true}) {
    const auto spec = make_spec(/*head_dim=*/128, fused);
    const auto layout = StageLayout(spec, 0, 64, 8);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const planner::StepShape kept{
        .phase = planner::Phase::kCommit,
        .segments = {Seg(0, 5, 1, 0, 0), Seg(1, 5, 1, 0, 0), Seg(2, 5, 1, 0, 0),
                     Seg(3, 5, 1, 0, 0)},
        .row_invariant = true,
    };
    auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
    ASSERT_TRUE(commit.has_value()) << commit.error();
    ASSERT_EQ(commit->state.size(), 8U);
    for (const StepState& st : commit->state) {
      EXPECT_TRUE(st.written);
    }

    bool saw_hist = false;
    bool saw_step = false;
    for (const ir::Node& node : commit->graph.nodes()) {
      if (node.key == ir::Fused(ir::FusedKind::kGdnOwnersCommitHist)) {
        saw_hist = true;
        const auto p = node.Params<ir::GdnOwnersCommitHistParams>();
        EXPECT_EQ(p.owners, 4U);
        EXPECT_EQ(p.max_rows, 5U);
        EXPECT_EQ(p.first_owner, 0U);
        EXPECT_EQ(p.taps, 3U);
        ASSERT_EQ(node.nsrc, 9U);
      } else if (node.key == ir::Fused(ir::FusedKind::kGdnOwnersCommitStep)) {
        saw_step = true;
        const auto p = node.Params<ir::GdnOwnersCommitStepParams>();
        EXPECT_EQ(p.owners, 4U);
        EXPECT_EQ(p.k_heads, 4U);
        EXPECT_EQ(p.head, 128U);
        EXPECT_EQ(p.max_rows, 5U);
        EXPECT_EQ(p.first_owner, 0U);
        EXPECT_FALSE(p.grouped);
        ASSERT_EQ(node.nsrc, 17U);
        for (std::uint32_t o = 0; o < p.owners; ++o) {
          const auto& st_t = commit->graph.tensor(node.src[1 + (4 * o)]);
          const auto& conv_t = commit->graph.tensor(node.src[2 + (4 * o)]);
          const auto& gate_t = commit->graph.tensor(node.src[3 + (4 * o)]);
          const auto& beta_t = commit->graph.tensor(node.src[4 + (4 * o)]);
          EXPECT_EQ(st_t.format.encoding, Encoding::kF32);
          EXPECT_EQ(conv_t.ne(0), 3U * 4U * 128U);
          EXPECT_EQ(conv_t.ne(1), 5U);
          EXPECT_EQ(gate_t.ne(0), 4U * 128U);
          EXPECT_EQ(gate_t.ne(1), 5U);
          EXPECT_EQ(beta_t.ne(0), 4U);
          EXPECT_EQ(beta_t.ne(1), 5U);
        }
      }
    }
    EXPECT_TRUE(saw_hist);
    EXPECT_TRUE(saw_step);
  }

  for (const auto [hd, fqkv] : {std::pair{64, false}, std::pair{64, true}}) {
    const auto spec = make_spec(hd, fqkv);
    const auto layout = StageLayout(spec, 0, 64, 8);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const planner::StepShape kept{
        .phase = planner::Phase::kCommit,
        .segments = {Seg(0, 5, 1, 0, 0), Seg(1, 5, 1, 0, 0)},
        .row_invariant = true,
    };
    auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
    ASSERT_TRUE(commit.has_value()) << commit.error();
    for (const ir::Node& node : commit->graph.nodes()) {
      EXPECT_NE(node.key, ir::Fused(ir::FusedKind::kGdnOwnersCommitHist));
      EXPECT_NE(node.key, ir::Fused(ir::FusedKind::kGdnOwnersCommitStep));
    }
  }
}

// Extent sharing (D-146) over the components' own state contracts: dense
// GQA in F16 and Q8_0, a window ring, MLA's latent cache with its block
// indexer and position ring, GDN, QSA's per-position and block keys, MQA's
// window with compressed banks (with and without the indexer), KDA and
// Mamba2's fixed state; each family's stage alone and all of them as one
// hybrid stage (packed small tensors beside growing ones): the shareable
// extents, the fork's copies and the cells past the cut partition the
// initialized state exactly (test_support::ExpectForkPartition's properties).
TEST(ComponentsTest, StateContractsShareCommittedExtentsAndForkTheRest) {
  const StageFacts gdn_facts{.width = 64, .context = 4096, .streams = 4, .folds = kGdnTestFolds};
  const StageFacts norm_facts{.width = 64, .context = 4096, .streams = 1, .folds = kNormTestFolds};
  const std::array<std::string, 1> a_fold{"ssm.a_neg_exp"};
  StageFacts kda_facts = kFacts;
  kda_facts.folds = a_fold;
  const auto mla = [](bool indexer) {
    std::vector<Param> params{
        P("placement", N("pre")), P("eps", R(1e-6)),         P("heads", I(4)),
        P("q_lora_rank", I(16)),  P("kv_lora_rank", I(512)), P("qk_nope_dim", I(16)),
        P("qk_rope_dim", I(64)),  P("v_dim", I(16)),         P("rope_base", R(10000.0))};
    if (indexer) {
      params.push_back(P("indexer", ParamValue(true)));
      params.push_back(P("index_heads", I(4)));
      params.push_back(P("index_dim", I(128)));
      params.push_back(P("index_topk", I(256)));
      params.push_back(P("index_kpool", I(4)));
    }
    return C("attention.mla", std::move(params));
  };
  const auto mqa = [](std::int64_t ratio, bool indexer) {
    std::vector<Param> params{
        P("placement", N("pre")), P("cache", N("ring")), P("eps", R(1e-6)),
        P("head_dim", I(512)),    P("heads", I(8)),      P("o_groups", I(4)),
        P("o_rank", I(64)),       P("q_rank", I(64)),    P("rope_base", R(10000.0)),
        P("rope_dims", I(64)),    P("window", I(128)),   P("ratio", I(ratio))};
    if (ratio == 4) params.push_back(P("overlap", ParamValue(true)));
    if (indexer) {
      params.push_back(P("indexer", ParamValue(true)));
      params.push_back(P("indexer_heads", I(4)));
      params.push_back(P("index_dim", I(128)));
      params.push_back(P("top_k", I(512)));
    }
    return C("attention.mqa", std::move(params));
  };
  // Quantized KV runs owned D64-D512 attention: heads of 128 (cells of
  // 2 · 128 / 32 blocks of 34 bytes, 272).
  ComponentRef q8 = Attention(0, 0.0, false, "neox", "pre");
  for (auto& p : q8.params) {
    if (p.name == "key_dim" || p.name == "value_dim" || p.name == "rope_dims") p.value = I(128);
  }
  q8.params.push_back(P("kv_encoding", N("q8_0")));
  std::ranges::sort(q8.params, {}, &Param::name);
  struct Family {
    std::string name;
    ComponentRef ref;
    StageFacts facts;
  };
  const std::vector<Family> families{
      {"dense", Attention(0, 0.0, false, "neox", "pre"), kFacts},
      {"dense-q8_0", q8, kFacts},
      {"window", Attention(512, 0.0, false, "neox", "pre"), kFacts},
      {"mla", mla(false), kFacts},
      {"mla-indexer", mla(true), kFacts},
      {"gdn",
       C("attention.gdn", {P("placement", N("pre")), P("conv", I(4)), P("eps", R(1e-6)),
                           P("head_dim", I(128)), P("k_heads", I(4)), P("v_heads", I(8))}),
       gdn_facts},
      {"qsa",
       C("attention.qsa",
         {P("placement", N("pre")), P("budget", I(256)), P("eps", R(1e-6)), P("head_dim", I(64)),
          P("heads", I(4)), P("indexer", N("fused")), P("indexer_dim", I(64)),
          P("indexer_heads", I(2)), P("kv_heads", I(2)), P("ratio", I(4)),
          P("rope_base", R(10000.0)), P("rope_dims", I(64)),
          P("rope_sections", ParamValue(std::vector<std::int64_t>{11, 11, 10, 0}))}),
       StageFacts{.width = 64, .context = 4096, .streams = 4, .folds = test_catalog::GdnFolds()}},
      {"mqa-window", mqa(0, false), norm_facts},
      {"mqa-csa", mqa(4, true), norm_facts},
      {"mqa-hca", mqa(128, false), norm_facts},
      {"kda",
       C("attention.kda",
         {P("conv", I(4)), P("eps", R(1e-6)), P("head_dim", I(128)), P("heads", I(8)),
          P("f_rank", I(8)), P("g_rank", I(8)), P("gate_lower_bound", R(-5.0))}),
       kda_facts},
      {"mamba2",
       C("attention.mamba2",
         {P("conv", I(4)), P("eps", R(1e-6)), P("head_dim", I(64)), P("heads", I(16)),
          P("state_size", I(128)), P("groups", I(2)), P("conv_bias", ParamValue(true))}),
       kFacts},
  };
  constexpr std::uint32_t kContext = 65536;
  constexpr std::uint32_t kRows = 2048;
  const std::vector<std::uint32_t> cuts{0,    1,    255,  256,   2047,  2048,  2049,  4097,
                                        8191, 8192, 8195, 15264, 20000, 32769, 65535, kContext};
  std::vector<std::pair<std::uint32_t, model::StateContract>> hybrid;
  for (const Family& f : families) {
    auto in = MakeInstance(f.ref, f.facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << f.name << ": " << in.error();
    ASSERT_NE(in->def->state, nullptr) << f.name;
    const model::StateContract contract = in->def->state(*in);
    std::vector<std::pair<std::uint32_t, model::StateContract>> own;
    for (std::uint32_t layer = 0; layer < 3; ++layer) own.emplace_back(layer, contract);
    hybrid.emplace_back(static_cast<std::uint32_t>(hybrid.size()), contract);
    const auto layout = model::ExtentLayout(own, kContext, kRows, model::kStateExtent);
    ASSERT_TRUE(layout.has_value()) << f.name << ": " << layout.error();
    test_support::ExpectForkPartitions(*layout, cuts, f.name);
  }
  const auto layout = model::ExtentLayout(hybrid, kContext, kRows, model::kStateExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  test_support::ExpectForkPartitions(*layout, cuts, "hybrid");
  // Dense GQA shares every whole extent of committed cells: 2 MiB / 128
  // bytes (two F16 heads of 32) = 16,384 positions an extent.
  const auto dense = MakeInstance(families[0].ref, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(dense.has_value());
  const std::vector<std::pair<std::uint32_t, model::StateContract>> one{
      {0, dense->def->state(*dense)}};
  const auto gqa = model::ExtentLayout(one, kContext, kRows, model::kStateExtent);
  ASSERT_TRUE(gqa.has_value());
  ASSERT_EQ(gqa->items.size(), 2U);
  ASSERT_EQ(gqa->items[0].contract.cell_bytes, 128U);
  const auto shared = model::ShareableExtents(*gqa, 40000);
  ASSERT_TRUE(shared.has_value());
  // K on extents 0-3, V on 4-7: two whole extents of each (32,768 positions).
  EXPECT_EQ(*shared, (std::vector<std::uint64_t>{0, 1, 4, 5}));
}

}  // namespace
}  // namespace llmp::components
