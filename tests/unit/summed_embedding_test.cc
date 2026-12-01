// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// embedding.sum (slice P6a-2): the graph (the reference executor) against the
// component's scalar reference, and the terms it promises: a negative id adds
// nothing, the stacked tables are each their own, the projected term is the
// MLP of its row with both biases.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "components/component.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "kernels/reference/exec.h"
#include "planner/step_shape.h"
#include "spec/spec.h"

namespace llmp::components {
namespace {
namespace ref = llmp::kernels::reference;
using format::Encoding;
using spec::ComponentRef;
using spec::Param;
using spec::ParamValue;

constexpr std::uint64_t kWidth = 16;
constexpr std::uint64_t kTable = 12;
constexpr std::uint64_t kStackVocab = 8;
constexpr std::uint64_t kStack = 3;
constexpr std::uint64_t kText = 10;
constexpr std::uint64_t kTextRows = 20;
constexpr std::uint64_t kHidden = 24;

ComponentRef C(std::vector<Param> params) {
  std::ranges::sort(params, {}, &Param::name);
  return {.kind = "embedding.sum", .version = 1, .params = std::move(params), .weights = {}};
}
Param P(std::string name, ParamValue v) { return {.name = std::move(name), .value = std::move(v)}; }

format::TensorFormat Dense(Encoding e, std::initializer_list<std::uint64_t> ne) {
  return ir::Dense(e, ir::ShapeOf(ne));
}

struct Weights {
  std::vector<format::TensorFormat> formats;
  std::vector<std::vector<std::byte>> encoded;
  std::vector<std::vector<float>> decoded;  // what both sides read
};

Weights Random(const Instance& in, std::vector<format::TensorFormat> formats) {
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  Weights w{.formats = std::move(formats), .encoded = {}, .decoded = {}};
  const auto shapes = in.def->shapes(in);
  EXPECT_TRUE(shapes.has_value());
  w.encoded.resize(in.def->roles.size());
  w.decoded.resize(in.def->roles.size());
  for (const RoleShape& r : *shapes) {
    const auto& f = w.formats.at(r.role);
    std::vector<float> v(ir::Elements(f.shape));
    for (float& x : v) x = 0.5F * u(rng);
    const auto parts = format::PartsOf(f);
    EXPECT_TRUE(parts.has_value());
    w.encoded[r.role].resize((*parts)[0].bytes);
    const std::uint64_t matrices = format::Matrices(f);
    const std::size_t per = v.size() / matrices;
    w.decoded[r.role].resize(v.size());
    for (std::uint64_t m = 0; m < matrices; ++m) {
      EXPECT_TRUE(ref::EncodeRows(f, m, 0, std::span(v).subspan(m * per, per), w.encoded[r.role]));
    }
    const ref::PartView part{.role = format::PartRole::kData, .bytes = w.encoded[r.role]};
    for (std::uint64_t m = 0; m < matrices; ++m) {
      EXPECT_TRUE(ref::DecodeRows(f, std::span(&part, 1), m, 0,
                                  f.shape.ne[1] * f.shape.ne[2] / matrices,
                                  std::span(w.decoded[r.role]).subspan(m * per, per)));
    }
  }
  return w;
}

// The graph's rows for `ids` ([count, rows], a row's together) and the
// reference's.
std::pair<std::vector<float>, std::vector<double>> RunSum(const Instance& in, const Weights& w,
                                                          const std::vector<std::int64_t>& ids,
                                                          std::uint32_t rows) {
  const planner::StepShape shape{
      .segments = {{.slot = 0, .rows = rows, .past = 0, .read_cells = 64, .outputs = rows}}};
  auto graph = BuildComponent(in, shape, w.formats, {});
  EXPECT_TRUE(graph.has_value()) << graph.error();
  if (!graph) return {};
  auto exec = ref::Executor::Create(graph->step.graph);
  EXPECT_TRUE(exec.has_value());
  const auto shapes = in.def->shapes(in);
  for (const RoleShape& r : *shapes) {
    const ir::TensorId leaf = graph->weights[r.role];
    if (!leaf.valid()) continue;
    const ref::PartView part{.role = format::PartRole::kData, .bytes = w.encoded[r.role]};
    EXPECT_TRUE(exec->Bind(leaf, std::span(&part, 1)));
  }
  bool bound = false;
  for (const StepInput& input : graph->step.inputs) {
    if (input.kind == InputKind::kSideRows) {
      EXPECT_TRUE(exec->BindInts(input.tensor, ids));
      bound = true;
    } else {
      auto values = InputValues(input, shape, std::vector<std::int32_t>(rows, 0));
      EXPECT_TRUE(values.has_value());
      EXPECT_TRUE(exec->BindInts(input.tensor, *values));
    }
  }
  EXPECT_TRUE(bound) << "the ids are a side-rows input";
  auto ran = exec->Run();
  EXPECT_TRUE(ran.has_value()) << ran.error().detail;
  auto got = exec->Values(graph->stream_out);
  EXPECT_TRUE(got.has_value());
  RefIO io{.instance = &in};
  io.segments.push_back({.rows = rows, .past = 0, .read_cells = 64, .outputs = rows});
  io.weights.resize(in.def->roles.size());
  for (std::size_t r = 0; r < w.decoded.size(); ++r) io.weights[r] = w.decoded[r];
  io.side_rows = ids;
  auto r = in.def->reference(io);
  EXPECT_TRUE(r.has_value()) << r.error();
  return {std::vector<float>(got->begin(), got->end()), io.stream};
}

double Gap(std::span<const float> got, std::span<const double> want) {
  EXPECT_EQ(got.size(), want.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - want[i]);
    if (!std::isfinite(d)) return std::nan("");
    worst = std::max(worst, d);
  }
  return worst;
}

const StageFacts kFacts{.width = kWidth, .context = 4096};

Instance Talker() {
  auto in = MakeInstance(C({P("stack", ParamValue(std::int64_t{kStack})),
                            P("table_rows", ParamValue(std::int64_t{kTable})),
                            P("stack_rows", ParamValue(std::int64_t{kStackVocab})),
                            P("text_rows", ParamValue(std::int64_t{kTextRows})),
                            P("text_width", ParamValue(std::int64_t{kText})),
                            P("projection_hidden", ParamValue(std::int64_t{kHidden}))}),
                         kFacts, Site::kEmbedding, 0, 0);
  EXPECT_TRUE(in.has_value()) << in.error();
  return *in;
}

std::vector<format::TensorFormat> TalkerFormats() {
  return {Dense(Encoding::kBF16, {kWidth, kTable}),
          Dense(Encoding::kBF16, {kWidth, kStackVocab, kStack}),
          Dense(Encoding::kBF16, {kText, kTextRows}),
          Dense(Encoding::kBF16, {kText, kHidden}),
          Dense(Encoding::kF32, {kHidden}),
          Dense(Encoding::kBF16, {kHidden, kWidth}),
          Dense(Encoding::kF32, {kWidth})};
}

TEST(SummedEmbeddingTest, TheGraphMatchesItsReferenceWithAbsentTerms) {
  const Instance in = Talker();
  const Weights w = Random(in, TalkerFormats());
  // Rows: every term; text only (a role row); a code and text without the
  // stack (a prompt row); every stacked code, no text; nothing.
  const std::vector<std::int64_t> ids{
      3,  1,  7,  0,  19,  //
      -1, -1, -1, -1, 5,   //
      11, -1, -1, -1, 0,   //
      0,  7,  6,  5,  -1,  //
      -1, -1, -1, -1, -1,
  };
  const auto [got, want] = RunSum(in, w, ids, 5);
  EXPECT_LE(Gap(got, want), 1e-5);
  // The empty row is zero; the stack-only row is the sum of its tables'.
  for (std::uint64_t i = 0; i < kWidth; ++i) EXPECT_EQ(got[(4 * kWidth) + i], 0.0F);
  for (std::uint64_t i = 0; i < kWidth; ++i) {
    double s = w.decoded[0][(0 * kWidth) + i];
    for (std::uint64_t k = 0; k < kStack; ++k) {
      const std::uint64_t id = 7 - k;
      s += w.decoded[1][(k * kStackVocab * kWidth) + (id * kWidth) + i];
    }
    EXPECT_NEAR(got[(3 * kWidth) + i], s, 1e-5);
  }
}

TEST(SummedEmbeddingTest, ATextOnlyRowIsTheProjectionWithBothBiases) {
  const Instance in = Talker();
  const Weights w = Random(in, TalkerFormats());
  const std::vector<std::int64_t> ids{-1, -1, -1, -1, 4};
  const auto [got, want] = RunSum(in, w, ids, 1);
  // An independent scalar SiLU MLP of the text row.
  std::vector<double> h(kHidden);
  for (std::uint64_t j = 0; j < kHidden; ++j) {
    double s = w.decoded[4][j];
    for (std::uint64_t i = 0; i < kText; ++i) {
      s += static_cast<double>(w.decoded[3][(j * kText) + i]) * w.decoded[2][(4 * kText) + i];
    }
    h[j] = s / (1.0 + std::exp(-s));
  }
  for (std::uint64_t o = 0; o < kWidth; ++o) {
    double s = w.decoded[6][o];
    for (std::uint64_t j = 0; j < kHidden; ++j) s += w.decoded[5][(o * kHidden) + j] * h[j];
    EXPECT_NEAR(got[o], s, 1e-5);
  }
  EXPECT_LE(Gap(got, want), 1e-5);
}

TEST(SummedEmbeddingTest, APlainSumNeedsOnlyItsTable) {
  auto in = MakeInstance(C({P("table_rows", ParamValue(std::int64_t{kTable}))}), kFacts,
                         Site::kEmbedding, 0, 0);
  ASSERT_TRUE(in.has_value()) << in.error();
  EXPECT_EQ(in->def->side_count(*in), 1U);
  const Weights w = Random(*in, {Dense(Encoding::kF32, {kWidth, kTable})});
  const std::vector<std::int64_t> ids{2, -1, 11};
  const auto [got, want] = RunSum(*in, w, ids, 3);
  EXPECT_LE(Gap(got, want), 0.0);
}

TEST(SummedEmbeddingTest, ItsIdsAreNeverReadFromTheHistory) {
  const Instance in = Talker();
  EXPECT_EQ(in.def->side_count(in), 1 + kStack + 1);
  std::vector<std::int32_t> out(5);
  const std::vector<std::int32_t> history{1, 2, 3};
  EXPECT_FALSE(in.def->side_rows(in, history, 1, out).has_value());
}

TEST(SummedEmbeddingTest, TheEngineCheckTakesAbsentTermsAndRefusesIdsPastTheirTables) {
  const Instance in = Talker();
  using V = std::vector<std::int32_t>;
  EXPECT_TRUE(in.def->side_check(in, V{11, 7, 7, 7, 19, -1, -1, -1, -1, -1}).has_value());
  // Past the table, a stacked table (it would read the next one's row) and
  // the text table; a count that is not whole rows.
  EXPECT_FALSE(in.def->side_check(in, V{12, 0, 0, 0, 0}).has_value());
  EXPECT_FALSE(in.def->side_check(in, V{0, 8, 0, 0, 0}).has_value());
  EXPECT_FALSE(in.def->side_check(in, V{0, 0, 0, 8, 0}).has_value());
  EXPECT_FALSE(in.def->side_check(in, V{0, 0, 0, 0, 20}).has_value());
  EXPECT_FALSE(in.def->side_check(in, V{0, 0, 0}).has_value());
}

TEST(SummedEmbeddingTest, ItsParametersAreRefusedWhenHalfAProjection) {
  // A projected table without its MLP's width, and the component anywhere
  // but a stage's embedding, are refused when instantiated.
  const Param rows = P("table_rows", ParamValue(std::int64_t{kTable}));
  EXPECT_FALSE(MakeInstance(C({rows, P("text_width", ParamValue(std::int64_t{kText}))}), kFacts,
                            Site::kEmbedding, 0, 0)
                   .has_value());
  // A stack without its rows.
  EXPECT_FALSE(MakeInstance(C({rows, P("stack", ParamValue(std::int64_t{kStack}))}), kFacts,
                            Site::kEmbedding, 0, 0)
                   .has_value());
  EXPECT_FALSE(MakeInstance(C({rows}), kFacts, Site::kLayer, 0, 0).has_value());
}

}  // namespace
}  // namespace llmp::components
