// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3.8 components (components/hc.cc, gdn.cc, qsa.cc, ple.cc, the
// MoE's hyper-connection form) and the framework they need (several
// streams, side inputs, layer taps, drafter cascades, verify saves and
// commits, state access flags), on the CPU:
//
// - each component's fragment, run by the reference executor over several
//   steps (prefill, decode, several owners) against its own scalar
//   reference, with the streams, carry and side input it reads;
// - a verify's saves and their commit against a plain step of the kept
//   rows (Gated DeltaNet and the n-gram block's fixed state);
// - the n-gram rows' hash against llama.cpp's (families/qwen.h
//   Qwen38PleRows);
// - the qwen4exp and qwen4exp-mtp mappings over every import's tensor
//   table (tests/unit/qwen38_fixture.h): one spec structure, the forms each
//   import's tensors take, the folds, the stage layout against the M3
//   runner's state and the drafter's (families/qwen.h); and steps
//   built from them (the target writing its drafter's streams every row,
//   state-only included; the drafter's pass);
// - reads widened: a drafter reading a layer's streams, a cascade (a
//   drafter reading the drafter before it), and the refusals.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "base/sha256.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/rotation_reference.h"
#include "components/step.h"
#include "families/qwen.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/reference/exec.h"
#include "model/state_contract.h"
#include "planner/step_shape.h"
#include "qwen38_fixture.h"
#include "spec/mapping.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/qwen35.h"
#include "spec/mappings/qwen38.h"
#include "spec/spec.h"
#include "state_layouts.h"

namespace llmp::components {
namespace {

namespace ref = llmp::kernels::reference;
namespace fx = llmp::test_support::qwen38;
namespace fam = llmp::test_support::families;
using format::Encoding;
using spec::ComponentRef;
using spec::Param;
using spec::ParamValue;

ComponentRef C(std::string kind, std::vector<Param> params) {
  std::ranges::sort(params, {}, &Param::name);
  return {.kind = std::move(kind), .version = 1, .params = std::move(params), .weights = {}};
}
Param P(std::string name, ParamValue v) { return {.name = std::move(name), .value = std::move(v)}; }
ParamValue I(std::int64_t v) { return ParamValue(v); }
ParamValue R(double v) { return ParamValue(v); }
ParamValue N(std::string v) { return ParamValue(std::move(v)); }
ParamValue B(bool v) { return ParamValue(v); }
ParamValue L(std::vector<std::int64_t> v) { return ParamValue(std::move(v)); }

planner::Segment Seg(std::uint8_t slot, std::uint32_t rows, std::uint32_t past, std::uint32_t read,
                     std::uint32_t outputs, bool greedy = false) {
  return {.slot = slot,
          .rows = rows,
          .past = past,
          .read_cells = read,
          .outputs = outputs,
          .greedy = greedy};
}

format::TensorFormat Matrix(Encoding e, std::uint64_t k, std::uint64_t n, std::uint64_t m = 1) {
  format::TensorFormat f = ir::Dense(e, m > 1 ? ir::ShapeOf({k, n, m}) : ir::ShapeOf({k, n}));
  if (format::Info(e).quantized) f.layout = format::Layout::kGgmlBlocks;
  return f;
}
format::TensorFormat Vector(std::uint64_t n) { return ir::Dense(Encoding::kF32, ir::ShapeOf({n})); }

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

const std::vector<std::string>& Folds() {
  static const std::vector<std::string> folds{"gdn.value_heads_tiled", "norm.plus_one",
                                              "ssm.a_neg_exp"};
  return folds;
}
// The value heads in the checkpoint's key-grouped order: no
// gdn.value_heads_tiled fold (an import that could not permute them).
const std::vector<std::string>& GroupedFolds() {
  static const std::vector<std::string> folds{"norm.plus_one", "ssm.a_neg_exp"};
  return folds;
}

struct Step {
  planner::StepShape shape;
  std::vector<std::int32_t> tokens{};
};

// What a lone component reads beside its stream, and the side table's rows
// for a side source.
struct Lone {
  ComponentInputs inputs{};
  std::uint64_t table_rows = 0;  // a side source's (kSideRows values below it)
};

// Runs `in`'s fragment (the reference executor) and its reference over
// `steps`, carrying the state by slot, and compares every output (stream,
// streams, carry, logits, features) and the state within `tolerance` of
// the largest value (`state_tolerance` for the state). Weights are random
// in `formats` (a role's own range in `ranges`), both sides reading the
// decoded values.
void Compare(const Instance& in, std::span<const format::TensorFormat> formats,
             std::span<const std::uint64_t> cells, std::span<const Step> steps, double tolerance,
             double state_tolerance, const Lone& lone = {},
             const std::map<std::uint16_t, std::pair<float, float>>& ranges = {}) {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  const auto shapes = in.def->shapes(in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();
  RefIO io{.instance = &in};
  io.weights.resize(in.def->roles.size());
  io.weight_shapes.resize(in.def->roles.size());
  std::vector<std::vector<std::byte>> encoded(in.def->roles.size());
  for (const RoleShape& r : *shapes) {
    const auto& f = formats[r.role];
    std::vector<float> v(ir::Elements(f.shape));
    const bool norm = f.shape.rank == 1;
    const auto range = ranges.find(r.role);
    for (float& x : v) {
      x = range != ranges.end() ? range->second.first + (range->second.second * (1.0F + u(rng)))
          : norm                ? 1.0F + (0.25F * u(rng))
                                : 0.3F * u(rng);
    }
    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    encoded[r.role].resize((*parts)[0].bytes);
    if (f.encoding == Encoding::kI32) {
      // Integers (a selected head's ids): ascending.
      io.weights[r.role].resize(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        const auto id = static_cast<std::int32_t>(3 + (5 * i));
        std::memcpy(encoded[r.role].data() + (i * 4), &id, 4);
        io.weights[r.role][i] = static_cast<float>(id);
      }
      io.weight_shapes[r.role] = f.shape;
      continue;
    }
    const std::uint64_t matrices = format::Matrices(f);
    const std::size_t per = v.size() / matrices;
    io.weights[r.role].resize(v.size());
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::EncodeRows(f, m, 0, std::span(v).subspan(m * per, per), encoded[r.role]));
    }
    const ref::PartView part{.role = format::PartRole::kData, .bytes = encoded[r.role]};
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::DecodeRows(f, std::span(&part, 1), m, 0,
                                  f.shape.ne[1] * f.shape.ne[2] / matrices,
                                  std::span(io.weights[r.role]).subspan(m * per, per)));
    }
    io.weight_shapes[r.role] = f.shape;
  }
  const model::StateContract contract =
      in.def->state != nullptr ? in.def->state(in) : model::StateContract{};
  io.state_cells.assign(cells.begin(), cells.end());
  std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<std::byte>> carried;
  std::map<std::uint8_t, std::vector<std::vector<double>>> ref_state;
  for (std::size_t si = 0; si < steps.size(); ++si) {
    SCOPED_TRACE(std::format("step {}", si));
    const Step& step = steps[si];
    auto graph = BuildComponent(in, step.shape, formats, cells, lone.inputs);
    ASSERT_TRUE(graph.has_value()) << graph.error();
    auto exec = ref::Executor::Create(graph->step.graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;
    for (const RoleShape& r : *shapes) {
      const ir::TensorId leaf = graph->weights[r.role];
      if (!leaf.valid()) continue;
      const ref::PartView part{.role = format::PartRole::kData, .bytes = encoded[r.role]};
      ASSERT_TRUE(exec->Bind(leaf, std::span(&part, 1)));
    }
    io.state.clear();
    io.segments.clear();
    for (const StepState& st : graph->step.state) {
      const std::uint8_t slot = step.shape.segments.at(st.ref.segment).slot;
      const auto at = carried.find({slot, st.ref.tensor});
      auto& start = ref_state[slot];
      if (start.empty()) start.resize(contract.tensors.size());
      if (at == carried.end()) {
        std::vector<float> values(ir::Elements(graph->step.graph.tensor(st.tensor).shape()), 0.0F);
        ASSERT_TRUE(exec->BindValues(st.tensor, values));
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
    // Inputs: the caller's random, the framework's from the shape.
    io.stream.clear();
    io.residual.clear();
    io.carry.clear();
    io.side.clear();
    io.side_rows.clear();
    io.features.clear();
    for (const StepInput& input : graph->step.inputs) {
      const auto random = [&](std::vector<double>& into, float scale) {
        std::vector<float> f(ir::Elements(graph->step.graph.tensor(input.tensor).shape()));
        for (float& x : f) x = scale * u(rng);
        EXPECT_TRUE(exec->BindValues(input.tensor, f));
        into.assign(f.begin(), f.end());
      };
      switch (input.kind) {
        case InputKind::kStream:
          random(io.stream, 2.0F);
          continue;
        case InputKind::kResidual:
          random(io.residual, 2.0F);
          continue;
        case InputKind::kCarry:
          random(io.carry, 1.0F);
          continue;
        case InputKind::kSide:
          random(io.side, 1.0F);
          continue;
        case InputKind::kFeatures:
          random(io.features, 2.0F);
          continue;
        case InputKind::kSideRows: {
          std::uniform_int_distribution<std::int64_t> pick(
              0, static_cast<std::int64_t>(lone.table_rows) - 1);
          std::vector<std::int64_t> rows(
              ir::Elements(graph->step.graph.tensor(input.tensor).shape()));
          for (auto& r : rows) r = pick(rng);
          ASSERT_TRUE(exec->BindInts(input.tensor, rows));
          io.side_rows = rows;
          continue;
        }
        default:
          break;
      }
      auto values = InputValues(input, step.shape, step.tokens);
      ASSERT_TRUE(values.has_value()) << values.error();
      ASSERT_TRUE(exec->BindInts(input.tensor, *values));
    }
    auto ran = exec->Run();
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    io.tokens = step.tokens;
    io.greedy = graph->step.greedy.valid();
    io.greedy_nan = in.def->kind == "head.linear" && in.params.Flag("native_argmax") &&
                            (step.shape.phase == planner::Phase::kVerify ||
                             step.shape.phase == planner::Phase::kDraft)
                        ? ir::ArgmaxNan::kIgnore
                        : ir::ArgmaxNan::kFirstColumn;
    auto r = in.def->reference(io);
    ASSERT_TRUE(r.has_value()) << r.error();
    const auto check = [&](ir::TensorId t, std::span<const double> want, std::string_view what) {
      if (!t.valid()) return;
      auto got = exec->Values(t);
      ASSERT_TRUE(got.has_value());
      EXPECT_LE(Gap(*got, want), tolerance) << what;
    };
    if (graph->step.logits.valid()) {
      check(graph->step.logits, io.logits, "logits");
      if (graph->step.greedy.valid()) {
        auto tokens = exec->Ints(graph->step.greedy);
        ASSERT_TRUE(tokens.has_value());
        ASSERT_EQ(tokens->size(), io.tokens_out.size());
        for (std::size_t i = 0; i < tokens->size(); ++i) EXPECT_EQ((*tokens)[i], io.tokens_out[i]);
      }
    } else {
      check(graph->stream_out, io.stream, "stream");
      check(graph->residual_out, io.residual, "streams");
      check(graph->carry_out, io.carry, "carry");
    }
    check(graph->step.features, io.features_out, "features");
    for (const StepState& st : graph->step.state) {
      const std::uint8_t slot = step.shape.segments.at(st.ref.segment).slot;
      auto values = exec->Values(st.tensor);
      ASSERT_TRUE(values.has_value());
      EXPECT_LE(Gap(*values, io.state[st.ref.segment][st.ref.tensor]), state_tolerance)
          << "state " << st.ref.tensor << " of slot " << int{slot};
      const auto bytes = exec->Bytes(st.tensor);
      carried[{slot, st.ref.tensor}] = std::vector<std::byte>(bytes.begin(), bytes.end());
    }
    for (std::size_t s = 0; s < step.shape.segments.size(); ++s) {
      ref_state[step.shape.segments[s].slot] = io.state[s];
    }
  }
}

std::size_t Count(const ir::Graph& g, ir::Op op) {
  return static_cast<std::size_t>(
      std::ranges::count_if(g.nodes(), [op](const ir::Node& n) { return n.key.op == op; }));
}

constexpr double kTolerance = 1e-4;
constexpr double kF16State = 1.0 / 1024;

// ---------------------------------------------------------------- catalog

TEST(ComponentsQwen38Test, TheCatalogHoldsTheQwenKinds) {
  for (const char* kind : {"residual.hc", "hc.mix", "hc.combine", "attention.gdn", "attention.qsa",
                           "side.ngram", "residual.ple", "embedding.mtp"}) {
    EXPECT_NE(Find(kind, 1), nullptr) << kind;
  }
  const auto all = Catalog();
  EXPECT_TRUE(std::ranges::is_sorted(all, {}, [](const ComponentDef* d) { return d->kind; }));
  EXPECT_TRUE(Find("residual.hc", 1)->mixing);
  EXPECT_TRUE(Find("side.ngram", 1)->side_source);
  EXPECT_TRUE(Find("side.ngram", 1)->roles[0].rows_on_demand);
  EXPECT_NE(Find("attention.gdn", 1)->commit, nullptr);
  EXPECT_NE(Find("residual.ple", 1)->commit, nullptr);
  // The source bounds hold Qwen3.8's ModelOpt checkpoint (301,730 tensors).
  EXPECT_GE(spec::kMaxSourceTensors, 301730U);
}

// ---------------------------------------------------------------- hyper-connections

constexpr std::uint64_t kHcWidth = 32;
constexpr std::uint32_t kStreams = 4;
const StageFacts kHcFacts{
    .width = kHcWidth, .context = 4096, .streams = kStreams, .folds = Folds()};

std::vector<Step> RowSteps() {
  return {
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1), Seg(1, 2, 7, 256, 2)}},
       .tokens = {4, 0, 9, 7, 3}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}, .tokens = {5}},
  };
}

TEST(ComponentsQwen38Test, HyperConnectionsMatchTheirReferences) {
  const std::uint64_t hw = kHcWidth * kStreams;
  auto mixing =
      MakeInstance(C("residual.hc", {P("mix", N("sigmoid"))}), kHcFacts, Site::kMixing, 0, 1);
  ASSERT_TRUE(mixing.has_value()) << mixing.error();
  Compare(*mixing, {}, {}, RowSteps(), kTolerance, kTolerance);
  // A block's mix: the mixed stream, and its carry for the combine.
  auto mix =
      MakeInstance(C("hc.mix", {P("eps", R(1e-6)), P("rank", I(8))}), kHcFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(mix.has_value()) << mix.error();
  const std::vector<format::TensorFormat> mf{Vector(hw), Matrix(Encoding::kF16, hw, 8),
                                             Matrix(Encoding::kF16, 8, hw)};
  Compare(*mix, mf, {}, RowSteps(), kTolerance, kTolerance, {.inputs = {.residual = true}});
  // The head's: the output rows' streams gathered first, and returned.
  auto head = MakeInstance(C("hc.mix", {P("eps", R(1e-6)), P("rank", I(8)), P("inject", B(false)),
                                        P("features", B(true))}),
                           kHcFacts, Site::kFinalNorm, 0, 3);
  ASSERT_TRUE(head.has_value()) << head.error();
  Compare(*head, mf, {}, RowSteps(), kTolerance, kTolerance, {.inputs = {.residual = true}});
  // The combine.
  auto combine = MakeInstance(C("hc.combine", {}), kHcFacts, Site::kLayer, 0, 4);
  ASSERT_TRUE(combine.has_value()) << combine.error();
  const std::vector<format::TensorFormat> cf{Matrix(Encoding::kF32, hw, kStreams)};
  Compare(*combine, cf, {}, RowSteps(), kTolerance, kTolerance,
          {.inputs = {.residual = true, .carry = hw}});
  // Refused: in a stage of one stream; a head's mix that injects.
  StageFacts one = kHcFacts;
  one.streams = 1;
  EXPECT_FALSE(MakeInstance(C("hc.combine", {}), one, Site::kLayer, 0, 4));
  EXPECT_FALSE(MakeInstance(C("hc.mix", {P("eps", R(1e-6)), P("rank", I(8))}), kHcFacts,
                            Site::kFinalNorm, 0, 3));
}

// ---------------------------------------------------------------- Gated DeltaNet

constexpr std::uint64_t kWidth = 64;
const StageFacts kFacts{.width = kWidth, .context = 4096, .streams = kStreams, .folds = Folds()};

ComponentRef Gdn() {
  return C("attention.gdn", {P("eps", R(1e-6)), P("k_heads", I(2)), P("v_heads", I(4)),
                             P("head_dim", I(16)), P("conv", I(4))});
}
// qkv, gate, beta, alpha, dt_bias, a, conv, norm, output.
std::vector<format::TensorFormat> GdnFormats(Encoding e) {
  const std::uint64_t ch = (2 * 2 * 16) + (4 * 16);
  return {Matrix(e, kWidth, ch),
          Matrix(e, kWidth, 64),
          Matrix(Encoding::kF32, kWidth, 4),
          Matrix(Encoding::kF32, kWidth, 4),
          Vector(4),
          Vector(4),
          Matrix(Encoding::kF32, 4, ch),
          Vector(16),
          Matrix(e, 64, kWidth)};
}
// A's decay negative (-exp(A_log), folded), dt_bias small, the kernel small.
const std::map<std::uint16_t, std::pair<float, float>> kGdnRanges{
    {5, {-1.2F, 0.5F}}, {4, {-0.5F, 0.5F}}, {6, {-0.6F, 0.6F}}};

TEST(ComponentsQwen38Test, GdnOutputGateIsExplicitAndDoesNotInheritSigmoidEvidence) {
  const std::array<std::uint64_t, 2> cells{1, 1};
  const std::vector<Step> steps{{.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}},
                                {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}}};
  for (const auto gate : {"sigmoid", "silu"}) {
    auto ref = Gdn();
    ref.params.push_back(P("output_gate", N(gate)));
    std::ranges::sort(ref.params, {}, &Param::name);
    auto in = MakeInstance(ref, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in) << (in ? "" : in.error());
    EXPECT_EQ(in->params.Name("output_gate"), gate);
    Compare(*in, GdnFormats(Encoding::kF32), cells, steps, kTolerance, kTolerance, {}, kGdnRanges);
    for (const auto& site : in->def->numerical) {
      ASSERT_FALSE(site.roles.empty());
      const bool silu_only = (site.change == ir::NumericalChange::kBf16ProductInputAndResult &&
                              site.encodings.front() == Encoding::kFp8Scaled) ||
                             (site.change == ir::NumericalChange::kBf16VectorProductInput &&
                              site.semantic == "product.bf16_vector_input");
      EXPECT_EQ(NumericalSiteApplies(site, *in, ir::Primitive(ir::Op::kMatMul), site.roles.front(),
                                     site.encodings.front()),
                std::string_view(gate) == (silu_only ? "silu" : "sigmoid"));
    }
  }
  auto legacy = MakeInstance(Gdn(), kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(legacy);
  EXPECT_EQ(legacy->params.Name("output_gate"), "sigmoid");
  auto invalid = Gdn();
  invalid.params.push_back(P("output_gate", N("relu")));
  std::ranges::sort(invalid.params, {}, &Param::name);
  EXPECT_FALSE(MakeInstance(invalid, kFacts, Site::kLayer, 0, 1));
}

TEST(ComponentsQwen38Test, Qwen4ExpBf16VectorProductSitesApplyToAffineWeightsOnly) {
  auto has_site = [](const Instance& in, ir::OpKey anchor, std::string_view semantic,
                     std::string_view role, Encoding encoding) {
    return std::ranges::any_of(in.def->numerical, [&](const NumericalSite& site) {
      return site.change == ir::NumericalChange::kBf16VectorProductInput &&
             site.semantic == semantic && NumericalSiteApplies(site, in, anchor, role, encoding);
    });
  };
  const auto gdn = MakeInstance(Gdn(), kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(gdn) << (gdn ? "" : gdn.error());
  for (const auto role : {"qkv", "gate", "beta", "alpha", "output"}) {
    EXPECT_TRUE(has_site(*gdn, ir::Primitive(ir::Op::kMatMul), "gdn.sigmoid_bf16_vector_input",
                         role, Encoding::kAffine))
        << role;
    EXPECT_FALSE(has_site(*gdn, ir::Primitive(ir::Op::kMatMul), "product.bf16_vector_input", role,
                          Encoding::kAffine))
        << role;
    EXPECT_FALSE(has_site(*gdn, ir::Primitive(ir::Op::kMatMul), "gdn.sigmoid_bf16_vector_input",
                          role, Encoding::kBF16))
        << role;
  }

  // Catalog-level check for attention.qsa, ffn.moe, hc.mix, hc.combine, and residual.ple.
  const auto find_def = [](std::string_view kind) -> const ComponentDef* {
    for (const ComponentDef* def : Catalog())
      if (def->kind == kind) return def;
    return nullptr;
  };
  const auto check_def = [&](std::string_view kind, ir::OpKey anchor, std::string_view semantic,
                             std::initializer_list<std::string_view> roles) {
    const ComponentDef* def = find_def(kind);
    ASSERT_NE(def, nullptr) << kind;
    for (const auto role : roles) {
      EXPECT_TRUE(std::ranges::any_of(
          def->numerical,
          [&](const NumericalSite& site) {
            return site.change == ir::NumericalChange::kBf16VectorProductInput &&
                   site.semantic == semantic && std::ranges::contains(site.anchors, anchor) &&
                   std::ranges::contains(site.roles, role) &&
                   std::ranges::contains(site.encodings, Encoding::kAffine) &&
                   !std::ranges::contains(site.encodings, Encoding::kBF16);
          }))
          << kind << "." << role;
    }
  };
  check_def("attention.qsa", ir::Primitive(ir::Op::kMatMul), "product.bf16_vector_input",
            {"q", "k", "v", "output", "indexer_qk", "indexer_q", "indexer_k"});
  check_def("ffn.moe", ir::Primitive(ir::Op::kMatMul), "product.bf16_vector_input",
            {"gate", "up", "down", "router"});
  // Rank-1 shared_gate is excluded from product.bf16_vector_input.
  {
    const ComponentDef* def = find_def("ffn.moe");
    ASSERT_NE(def, nullptr);
    EXPECT_FALSE(std::ranges::any_of(def->numerical, [](const NumericalSite& site) {
      return site.change == ir::NumericalChange::kBf16VectorProductInput &&
             site.semantic == "product.bf16_vector_input" &&
             std::ranges::contains(site.roles, "shared_gate");
    }));
  }
  check_def("ffn.moe", ir::Primitive(ir::Op::kMatMulId), "product.selected_bf16_vector_input",
            {"gate_up_experts", "gate_experts", "up_experts", "down_experts"});
  check_def("hc.mix", ir::Primitive(ir::Op::kMatMul), "product.bf16_vector_input",
            {"down", "up", "fn"});
  check_def("hc.combine", ir::Primitive(ir::Op::kMatMul), "product.bf16_vector_input", {"inject"});
  check_def("residual.ple", ir::Primitive(ir::Op::kMatMul), "product.bf16_vector_input",
            {"key", "value"});
}

TEST(ComponentsQwen38Test, GatedDeltaNetMatchesItsReference) {
  auto in = MakeInstance(Gdn(), kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const std::array<std::uint64_t, 2> cells{1, 1};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 5, 0, 256, 5), Seg(3, 3, 0, 256, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 5, 256, 1), Seg(3, 1, 3, 256, 1)}}},
      {.shape = {.segments = {Seg(0, 2, 6, 256, 2)}}},
      // State-only, then a row that reads it.
      {.shape = {.segments = {Seg(3, 4, 4, 256, 0)}}},
      {.shape = {.segments = {Seg(3, 1, 8, 256, 1)}}},
  };
  for (const Encoding e : {Encoding::kF32, Encoding::kQ8_0}) {
    SCOPED_TRACE(format::Info(e).name);
    Compare(*in, GdnFormats(e), cells, steps, kTolerance, kTolerance, {}, kGdnRanges);
  }
  // Without the folds its arithmetic assumes, refused.
  StageFacts bare = kFacts;
  bare.folds = {};
  EXPECT_FALSE(MakeInstance(Gdn(), bare, Site::kLayer, 0, 1));
  // Its contract: fixed state a verify never writes.
  const auto contract = in->def->state(*in);
  ASSERT_EQ(contract.tensors.size(), 2U);
  for (const auto& t : contract.tensors) {
    EXPECT_EQ(t.cells, model::CellRule::kFixed);
    EXPECT_EQ(t.rollback, model::Rollback::kCommit);
  }
}

TEST(ComponentsQwen38Test, GatedDeltaNetInGroupedValueHeadOrderMatchesItsReference) {
  // No gdn.value_heads_tiled fold: value head h reads key head h / 2, q and
  // k repeated in place before the recurrence.
  StageFacts facts = kFacts;
  facts.folds = GroupedFolds();
  auto in = MakeInstance(Gdn(), facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const std::array<std::uint64_t, 2> cells{1, 1};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 5, 0, 256, 5), Seg(3, 3, 0, 256, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 5, 256, 1), Seg(3, 1, 3, 256, 1)}}},
      {.shape = {.segments = {Seg(0, 2, 6, 256, 2)}}},
  };
  for (const Encoding e : {Encoding::kF32, Encoding::kQ8_0}) {
    SCOPED_TRACE(format::Info(e).name);
    Compare(*in, GdnFormats(e), cells, steps, kTolerance, kTolerance, {}, kGdnRanges);
  }
  const auto g = BuildComponent(*in, steps[0].shape, GdnFormats(Encoding::kF32), cells);
  ASSERT_TRUE(g) << g.error();
  EXPECT_EQ(Count(g->step.graph, ir::Op::kRepeat), 4U);  // q and k, two owners
}

TEST(ComponentsQwen38Test, GroupedValueHeadsComputeWhatTheirTiledPermutationDoes) {
  // The fold's own definition (HF's key-grouped value heads to llama.cpp's
  // tiled ones: grouped head g = key head kh * r + i goes to i * k_heads +
  // kh): the grouped reference over a checkpoint's weights equals the tiled
  // reference over those weights permuted so, row by row.
  constexpr std::uint64_t kHk = 2, kHv = 6, kD = 8, kConv = 4, kRows = 5;
  const auto gdn = C("attention.gdn", {P("conv", I(kConv)), P("eps", R(1e-6)), P("head_dim", I(kD)),
                                       P("k_heads", I(kHk)), P("v_heads", I(kHv))});
  StageFacts grouped_facts = kFacts, tiled_facts = kFacts;
  grouped_facts.folds = GroupedFolds();
  auto grouped = MakeInstance(gdn, grouped_facts, Site::kLayer, 0, 1);
  auto tiled = MakeInstance(gdn, tiled_facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(grouped && tiled);
  const std::uint64_t r = kHv / kHk, ch = (2 * kHk * kD) + (kHv * kD);
  const auto to_tiled = [&](std::uint64_t g) { return ((g % r) * kHk) + (g / r); };
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  const auto random = [&](std::uint64_t n, float lo, float span) {
    std::vector<float> v(n);
    for (float& x : v) x = lo + (span * u(rng));
    return v;
  };
  // qkv, gate, beta, alpha, dt_bias, a, conv, norm, output.
  std::vector<std::vector<float>> w{random(kWidth * ch, 0.0F, 0.3F),
                                    random(kWidth * kHv * kD, 0.0F, 0.3F),
                                    random(kWidth * kHv, 0.0F, 0.3F),
                                    random(kWidth * kHv, 0.0F, 0.3F),
                                    random(kHv, 0.0F, 0.5F),
                                    random(kHv, -0.7F, 0.5F),
                                    random(kConv * ch, 0.0F, 0.6F),
                                    random(kD, 1.0F, 0.25F),
                                    random(kHv * kD * kWidth, 0.0F, 0.3F)};
  auto t = w;
  // Rows of `per` values a head (from row `first`), or a row's columns.
  const auto rows = [&](std::size_t role, std::uint64_t first, std::uint64_t per) {
    for (std::uint64_t g = 0; g < kHv; ++g)
      std::copy_n(w[role].begin() + static_cast<std::ptrdiff_t>((first + (g * per))),
                  static_cast<std::ptrdiff_t>(per),
                  t[role].begin() + static_cast<std::ptrdiff_t>(first + (to_tiled(g) * per)));
  };
  rows(0, 2 * kHk * kD * kWidth, kD * kWidth);  // qkv's value rows
  rows(1, 0, kD * kWidth);                      // the output gate's rows
  rows(2, 0, kWidth);
  rows(3, 0, kWidth);
  rows(4, 0, 1);
  rows(5, 0, 1);
  rows(6, 2 * kHk * kD * kConv, kD * kConv);  // the value channels' taps
  for (std::uint64_t o = 0; o < kWidth; ++o)  // the output product's columns
    for (std::uint64_t g = 0; g < kHv; ++g)
      std::copy_n(w[8].begin() + static_cast<std::ptrdiff_t>((o * kHv * kD) + (g * kD)), kD,
                  t[8].begin() + static_cast<std::ptrdiff_t>((o * kHv * kD) + (to_tiled(g) * kD)));
  const std::vector<float> x = random(kWidth * kRows, 0.0F, 2.0F);
  const auto run = [&](const Instance& in, const std::vector<std::vector<float>>& weights) {
    RefIO io{.instance = &in};
    io.weights = weights;
    io.segments = {{.rows = kRows, .past = 0, .read_cells = kRows, .outputs = kRows}};
    io.state = {
        {std::vector<double>((kConv - 1) * ch, 0.0), std::vector<double>(kD * kD * kHv, 0.0)}};
    io.stream.assign(x.begin(), x.end());
    const auto ran = in.def->reference(io);
    EXPECT_TRUE(ran) << (ran ? "" : ran.error());
    return io.stream;
  };
  const std::vector<double> want = run(*tiled, t);
  const std::vector<double> got = run(*grouped, w);
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], want[i], 1e-9) << i;
}

// Runs a step of `graph` from `state` (by StateRef tensor and segment),
// returning the state after it and the step's saves' values.
struct Ran {
  std::map<std::pair<std::uint16_t, std::uint8_t>, std::vector<std::byte>> state;
  std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> saves;
};
Ran RunStep(const StepGraph& step, const planner::StepShape& shape,
            const std::map<std::pair<std::uint16_t, std::uint8_t>, std::vector<std::byte>>& state,
            const std::vector<std::vector<std::byte>>& weights,
            const std::vector<ir::TensorId>& leaves, const std::vector<float>& stream,
            const std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>,
                           std::vector<float>>& saved = {},
            const std::map<InputKind, std::vector<float>>& lone = {}) {
  Ran out;
  auto exec = ref::Executor::Create(step.graph);
  EXPECT_TRUE(exec.has_value());
  if (!exec) return out;
  for (std::size_t r = 0; r < leaves.size(); ++r) {
    if (!leaves[r].valid()) continue;
    const ref::PartView part{.role = format::PartRole::kData, .bytes = weights[r]};
    EXPECT_TRUE(exec->Bind(leaves[r], std::span(&part, 1)));
  }
  for (const StepState& st : step.state) {
    const auto at = state.find({st.ref.tensor, st.ref.segment});
    if (at == state.end()) {
      std::vector<float> zeros(ir::Elements(step.graph.tensor(st.tensor).shape()), 0.0F);
      EXPECT_TRUE(exec->BindValues(st.tensor, zeros));
    } else {
      const ref::PartView part{.role = format::PartRole::kData, .bytes = at->second};
      EXPECT_TRUE(exec->Bind(st.tensor, std::span(&part, 1)));
    }
  }
  for (const StepInput& input : step.inputs) {
    if (input.kind == InputKind::kStream) {
      EXPECT_TRUE(exec->BindValues(input.tensor, stream));
      continue;
    }
    // A lone component's streams and side input.
    if (const auto at = lone.find(input.kind); at != lone.end()) {
      EXPECT_TRUE(exec->BindValues(input.tensor, at->second));
      continue;
    }
    if (input.kind == InputKind::kCommitRows) {
      const auto at = saved.find({input.component, input.what, input.segment});
      EXPECT_NE(at, saved.end()) << input.what;
      if (at == saved.end()) return out;
      EXPECT_TRUE(exec->BindValues(input.tensor, at->second));
      continue;
    }
    auto values = InputValues(input, shape, {});
    EXPECT_TRUE(values.has_value()) << (values ? "" : values.error());
    EXPECT_TRUE(exec->BindInts(input.tensor, *values));
  }
  const auto ran = exec->Run();
  EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error().detail);
  for (const StepState& st : step.state) {
    const auto bytes = exec->Bytes(st.tensor);
    out.state[{st.ref.tensor, st.ref.segment}] = std::vector<std::byte>(bytes.begin(), bytes.end());
  }
  for (const CommitSave& save : step.saves) {
    auto values = exec->Values(save.tensor);
    EXPECT_TRUE(values.has_value());
    out.saves[{save.component, save.what, save.segment}] = *values;
  }
  return out;
}

// Under `folds`: the value heads tiled (the gdn.value_heads_tiled fold) or
// in the checkpoint's key-grouped order.
void VerifyCommitLeavesTheStateItsKeptRowsWould(const std::vector<std::string>& folds) {
  StageFacts facts = kFacts;
  facts.folds = folds;
  // A one-layer stage of a hyper-connected Gated DeltaNet (the n-gram
  // block's commit: TheNgramBlocksCommitLeavesTheStateItsKeptRowsWould),
  // two owners: a prefill, then a verify of 4 and 3 rows
  // whose saves commit the first 2 and 3; the state equals a plain step of
  // those rows bit for bit (the reference executor's arithmetic is a row's
  // whatever the other rows).
  auto gdn = MakeInstance(Gdn(), facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(gdn.has_value());
  const auto formats = GdnFormats(Encoding::kF32);
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  std::vector<std::vector<std::byte>> weights(formats.size());
  for (std::size_t r = 0; r < formats.size(); ++r) {
    std::vector<float> v(ir::Elements(formats[r].shape));
    for (float& x : v) x = r == 5 ? -0.5F - (0.4F * u(rng)) : 0.3F * u(rng);
    weights[r].resize(v.size() * 4);
    ASSERT_TRUE(ref::EncodeRows(formats[r], 0, 0, v, weights[r]));
  }
  const std::array<std::uint64_t, 2> cells{1, 1};
  const auto build = [&](const planner::StepShape& shape) {
    auto g = BuildComponent(*gdn, shape, formats, cells);
    EXPECT_TRUE(g.has_value()) << (g ? "" : g.error());
    return std::move(*g);
  };
  const auto random_rows = [&](std::uint32_t rows) {
    std::vector<float> s(kWidth * rows);
    for (float& x : s) x = 2.0F * u(rng);
    return s;
  };
  const planner::StepShape prefill{.segments = {Seg(0, 6, 0, 256, 1), Seg(1, 3, 0, 256, 1)}};
  const auto first = build(prefill);
  const std::vector<float> prompt = random_rows(9);
  const Ran start = RunStep(first.step, prefill, {}, weights, first.weights, prompt);
  // The verify: rows past the prompt; no fixed state written, rows saved.
  const planner::StepShape verify{.phase = planner::Phase::kVerify,
                                  .segments = {Seg(0, 4, 6, 256, 4), Seg(1, 3, 3, 256, 3)}};
  const auto checked = build(verify);
  for (const StepState& st : checked.step.state) {
    EXPECT_TRUE(st.read);
    EXPECT_FALSE(st.written);
  }
  EXPECT_EQ(checked.step.saves.size(), 2U * 4U);  // qkv, conv, gate and beta a segment
  const std::vector<float> rows = random_rows(7);
  const Ran verified = RunStep(checked.step, verify, start.state, weights, checked.weights, rows);
  EXPECT_EQ(verified.state, start.state);
  // Its commit of the first 2 and all 3 rows, from the saves of those rows.
  spec::ModelSpec spec{.stages = {{.name = "target",
                                   .embedding = C("embedding.token", {}),
                                   .stream = {.streams = kStreams,
                                              .width = kWidth,
                                              .mixing = C("residual.hc", {P("mix", N("sigmoid"))})},
                                   .layers = {{.components = {Gdn()}}},
                                   .folds = folds}}};
  const auto layout = StageLayout(spec, 0, 64, 8);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const planner::StepShape kept{.segments = {Seg(0, 2, 6, 256, 0), Seg(1, 3, 3, 256, 0)}};
  auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
  ASSERT_TRUE(commit.has_value()) << commit.error();
  EXPECT_EQ(Count(commit->graph, ir::Op::kGatedDeltaNet), 2U);
  for (const StepState& st : commit->state) EXPECT_TRUE(st.written);
  // The saves' first kept rows, by (the spec's component, save, owner).
  const auto instances = InstancesOf(spec, 0);
  ASSERT_TRUE(instances.has_value());
  const std::uint16_t component = instances->layers[0][0].index;
  std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> saved;
  for (const auto& [key, values] : verified.saves) {
    const auto& [lone, what, segment] = key;
    EXPECT_EQ(lone, gdn->index);
    const std::uint64_t width = what == "gate" || what == "beta" ? 4 : (2 * 2 * 16) + (4 * 16);
    const std::uint32_t keep = kept.segments.at(segment).rows;
    saved[{component, what, segment}] = std::vector<float>(
        values.begin(), values.begin() + static_cast<std::ptrdiff_t>(width * keep));
  }
  const Ran committed = RunStep(*commit, kept, start.state, weights, {}, {}, saved);
  // A plain step of the kept rows.
  const planner::StepShape plain{.segments = {Seg(0, 2, 6, 256, 2), Seg(1, 3, 3, 256, 3)}};
  const auto direct = build(plain);
  std::vector<float> kept_rows(rows.begin(), rows.begin() + (2 * kWidth));
  kept_rows.insert(kept_rows.end(), rows.begin() + (4 * kWidth), rows.end());
  const Ran want = RunStep(direct.step, plain, start.state, weights, direct.weights, kept_rows);
  EXPECT_EQ(committed.state, want.state);
  // A stage with nothing to commit is refused.
  spec::ModelSpec none = spec;
  none.stages[0].layers = {{.components = {C("hc.combine", {})}}};
  const auto plain_layout = StageLayout(none, 0, 64, 8);
  ASSERT_TRUE(plain_layout.has_value());
  EXPECT_FALSE(BuildCommit(none, 0, kept, {.state = &*plain_layout}));
}

TEST(ComponentsQwen38Test, AVerifysCommitLeavesTheStateItsKeptRowsWould) {
  VerifyCommitLeavesTheStateItsKeptRowsWould(Folds());
}

TEST(ComponentsQwen38Test, AVerifysCommitInGroupedValueHeadOrderLeavesItsKeptRowsState) {
  VerifyCommitLeavesTheStateItsKeptRowsWould(GroupedFolds());
}

// conv.short (Inkling 2's short convolutions) through a verify and its
// commit, as attention.gdn's: a prefill of two owners, a verify of 4 and 3
// rows that writes no state and saves its rows, then the commit of the
// first 2 and all 3 from those saves; the history equals a plain step of
// the kept rows bit for bit.
TEST(ShortConvCommitTest, AVerifysCommitLeavesTheHistoryItsKeptRowsWould) {
  const StageFacts facts{.width = kWidth, .context = 4096};
  const ComponentRef ref =
      C("conv.short", {P("kernel", I(4)), P("residual", B(true)), P("scale", R(0.5))});
  auto conv = MakeInstance(ref, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(conv.has_value()) << conv.error();
  const std::vector<format::TensorFormat> formats{
      ir::Dense(Encoding::kF32, ir::ShapeOf({4, kWidth}))};
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  std::vector<float> taps(4 * kWidth);
  for (float& x : taps) x = 0.5F * u(rng);
  std::vector<std::vector<std::byte>> weights(1, std::vector<std::byte>(taps.size() * 4));
  ASSERT_TRUE(ref::EncodeRows(formats[0], 0, 0, taps, weights[0]));
  const std::array<std::uint64_t, 1> cells{1};
  const auto build = [&](const planner::StepShape& shape) {
    auto g = BuildComponent(*conv, shape, formats, cells);
    if (!g) {
      std::fprintf(stderr, "conv.short build: %s\n", g.error().c_str());
      std::abort();  // a test fixture failure, never a moved-from error
    }
    return std::move(*g);
  };
  const auto random_rows = [&](std::uint32_t rows) {
    std::vector<float> v(kWidth * rows);
    for (float& x : v) x = 2.0F * u(rng);
    return v;
  };
  const planner::StepShape prefill{.segments = {Seg(0, 6, 0, 256, 1), Seg(1, 2, 0, 256, 1)}};
  const auto first = build(prefill);
  const Ran start = RunStep(first.step, prefill, {}, weights, first.weights, random_rows(8));
  const planner::StepShape verify{.phase = planner::Phase::kVerify,
                                  .segments = {Seg(0, 4, 6, 256, 4), Seg(1, 3, 2, 256, 3)}};
  const auto checked = build(verify);
  for (const StepState& st : checked.step.state) {
    EXPECT_TRUE(st.read);
    EXPECT_FALSE(st.written);
  }
  EXPECT_EQ(checked.step.saves.size(), 2U);  // the rows, a segment
  const std::vector<float> rows = random_rows(7);
  const Ran verified = RunStep(checked.step, verify, start.state, weights, checked.weights, rows);
  EXPECT_EQ(verified.state, start.state);

  spec::ModelSpec spec{.stages = {{.name = "target",
                                   .embedding = C("embedding.token", {}),
                                   .stream = {.width = kWidth},
                                   .layers = {{.components = {ref}}}}}};
  const auto layout = StageLayout(spec, 0, 64, 8);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const planner::StepShape kept{.segments = {Seg(0, 2, 6, 256, 0), Seg(1, 3, 2, 256, 0)}};
  auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
  ASSERT_TRUE(commit.has_value()) << commit.error();
  ASSERT_EQ(commit->state.size(), 2U);
  for (const StepState& st : commit->state) EXPECT_TRUE(st.written);
  const auto instances = InstancesOf(spec, 0);
  ASSERT_TRUE(instances.has_value());
  const std::uint16_t component = instances->layers[0][0].index;
  std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> saved;
  for (const auto& [key, values] : verified.saves) {
    const auto& [lone, what, segment] = key;
    EXPECT_EQ(lone, conv->index);
    EXPECT_EQ(what, "x");
    const std::uint32_t keep = kept.segments.at(segment).rows;
    saved[{component, what, segment}] = std::vector<float>(
        values.begin(), values.begin() + static_cast<std::ptrdiff_t>(kWidth * keep));
  }
  const Ran committed = RunStep(*commit, kept, start.state, weights, {}, {}, saved);
  const planner::StepShape plain{.segments = {Seg(0, 2, 6, 256, 2), Seg(1, 3, 2, 256, 3)}};
  const auto direct = build(plain);
  std::vector<float> kept_rows(rows.begin(), rows.begin() + (2 * kWidth));
  kept_rows.insert(kept_rows.end(), rows.begin() + (4 * kWidth), rows.end());
  const Ran want = RunStep(direct.step, plain, start.state, weights, direct.weights, kept_rows);
  EXPECT_EQ(committed.state, want.state);
  EXPECT_NE(committed.state, start.state);
}

// conv.gated_short (LFM2/LFM2.5 gated short convolution) through prefill,
// multi-row verify (saving pre-conv bx = B * x with read-only histories), and
// commit of a kept prefix: the committed history equals a plain step of the
// kept rows bit for bit, and verify output matches the plain step's prefix.
TEST(ShortConvCommitTest, GatedShortConvVerifyAndCommitMatchPlainStep) {
  const StageFacts facts{.width = kWidth, .context = 4096};
  const ComponentRef ref =
      C("conv.gated_short", {P("kernel", I(3)), P("placement", N("pre")), P("eps", R(1e-5))});
  auto conv = MakeInstance(ref, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(conv.has_value()) << conv.error();
  const std::vector<format::TensorFormat> formats{
      ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth, 3 * kWidth})),  // in_proj
      ir::Dense(Encoding::kF32, ir::ShapeOf({3, kWidth})),           // conv
      ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth, kWidth})),      // out_proj
      ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth})),              // input_norm
  };
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> u(-0.5F, 0.5F);
  std::vector<std::vector<std::byte>> weights(formats.size());
  for (std::size_t i = 0; i < formats.size(); ++i) {
    const std::uint64_t ne = formats[i].shape.ne[0] * formats[i].shape.ne[1];
    std::vector<float> vals(ne);
    for (float& x : vals) x = (i == 3) ? (1.0F + 0.1F * u(rng)) : u(rng);
    weights[i].resize(ne * sizeof(float));
    ASSERT_TRUE(ref::EncodeRows(formats[i], 0, 0, vals, weights[i]));
  }
  const std::array<std::uint64_t, 1> cells{1};
  const auto build = [&](const planner::StepShape& shape) {
    auto g = BuildComponent(*conv, shape, formats, cells);
    if (!g) {
      std::fprintf(stderr, "conv.gated_short build: %s\n", g.error().c_str());
      std::abort();
    }
    return std::move(*g);
  };
  const auto random_rows = [&](std::uint32_t rows) {
    std::vector<float> v(kWidth * rows);
    for (float& x : v) x = 2.0F * u(rng);
    return v;
  };
  const planner::StepShape prefill{.segments = {Seg(0, 6, 0, 256, 1), Seg(1, 2, 0, 256, 1)}};
  const auto first = build(prefill);
  const Ran start = RunStep(first.step, prefill, {}, weights, first.weights, random_rows(8));
  const planner::StepShape verify{.phase = planner::Phase::kVerify,
                                  .segments = {Seg(0, 4, 6, 256, 4), Seg(1, 3, 2, 256, 3)}};
  const auto checked = build(verify);
  for (const StepState& st : checked.step.state) {
    EXPECT_TRUE(st.read);
    EXPECT_FALSE(st.written);
  }
  EXPECT_EQ(checked.step.saves.size(), 2U);
  const std::vector<float> rows = random_rows(7);
  const Ran verified = RunStep(checked.step, verify, start.state, weights, checked.weights, rows);
  EXPECT_EQ(verified.state, start.state);

  spec::ModelSpec spec{.stages = {{.name = "target",
                                   .embedding = C("embedding.token", {}),
                                   .stream = {.width = kWidth},
                                   .layers = {{.components = {ref}}}}}};
  const auto layout = StageLayout(spec, 0, 64, 8);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const planner::StepShape kept{.segments = {Seg(0, 2, 6, 256, 0), Seg(1, 3, 2, 256, 0)}};
  auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
  ASSERT_TRUE(commit.has_value()) << commit.error();
  ASSERT_EQ(commit->state.size(), 2U);
  for (const StepState& st : commit->state) EXPECT_TRUE(st.written);
  const auto instances = InstancesOf(spec, 0);
  ASSERT_TRUE(instances.has_value());
  const std::uint16_t component = instances->layers[0][0].index;
  std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> saved;
  for (const auto& [key, values] : verified.saves) {
    const auto& [lone, what, segment] = key;
    EXPECT_EQ(lone, conv->index);
    EXPECT_EQ(what, "bx");
    const std::uint32_t keep = kept.segments.at(segment).rows;
    saved[{component, what, segment}] = std::vector<float>(
        values.begin(), values.begin() + static_cast<std::ptrdiff_t>(kWidth * keep));
  }
  const Ran committed = RunStep(*commit, kept, start.state, weights, {}, {}, saved);
  const planner::StepShape plain{.segments = {Seg(0, 2, 6, 256, 2), Seg(1, 3, 2, 256, 3)}};
  const auto direct = build(plain);
  std::vector<float> kept_rows(rows.begin(), rows.begin() + (2 * kWidth));
  kept_rows.insert(kept_rows.end(), rows.begin() + (4 * kWidth), rows.end());
  const Ran want = RunStep(direct.step, plain, start.state, weights, direct.weights, kept_rows);
  EXPECT_EQ(committed.state, want.state);
  EXPECT_NE(committed.state, start.state);

  // Also test equal-row multi-owner verify (count == 2 slicing owner_bx from
  // bx_chunk) and partial commit with accepted == 1 (< l_cache - 1 == 2, so 1
  // old history row + 1 new bx row are kept).
  const planner::StepShape eq_verify{.phase = planner::Phase::kVerify,
                                     .segments = {Seg(0, 3, 6, 256, 3), Seg(1, 3, 2, 256, 3)}};
  const auto eq_checked = build(eq_verify);
  const std::vector<float> eq_rows = random_rows(6);
  const Ran eq_verified =
      RunStep(eq_checked.step, eq_verify, start.state, weights, eq_checked.weights, eq_rows);
  EXPECT_EQ(eq_verified.state, start.state);
  const planner::StepShape kept_one{.segments = {Seg(0, 1, 6, 256, 0), Seg(1, 2, 2, 256, 0)}};
  auto commit_one = BuildCommit(spec, 0, kept_one, {.state = &*layout});
  ASSERT_TRUE(commit_one.has_value()) << commit_one.error();
  std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> saved_one;
  for (const auto& [key, values] : eq_verified.saves) {
    const auto& [lone, what, segment] = key;
    EXPECT_EQ(lone, conv->index);
    const std::uint32_t keep = kept_one.segments.at(segment).rows;
    saved_one[{component, what, segment}] = std::vector<float>(
        values.begin(), values.begin() + static_cast<std::ptrdiff_t>(kWidth * keep));
  }
  const Ran committed_one = RunStep(*commit_one, kept_one, start.state, weights, {}, {}, saved_one);
  const planner::StepShape plain_one{.segments = {Seg(0, 1, 6, 256, 1), Seg(1, 2, 2, 256, 2)}};
  const auto direct_one = build(plain_one);
  std::vector<float> kept_one_rows(eq_rows.begin(), eq_rows.begin() + kWidth);
  kept_one_rows.insert(kept_one_rows.end(), eq_rows.begin() + (3 * kWidth),
                       eq_rows.begin() + (5 * kWidth));
  const Ran want_one =
      RunStep(direct_one.step, plain_one, start.state, weights, direct_one.weights, kept_one_rows);
  EXPECT_EQ(committed_one.state, want_one.state);
}

TEST(ShortConvCommitTest, RuntimeKeepBatchedCommitEmitsOwnersCommitHist) {
  for (const std::string_view kind : {"conv.short", "conv.gated_short"}) {
    std::vector<spec::Param> params{P("kernel", I(4))};
    if (kind == "conv.gated_short") {
      params.push_back(P("placement", N("none")));
    }
    const ComponentRef ref = C(std::string(kind), std::move(params));
    spec::ModelSpec spec{.stages = {{.name = "target",
                                     .embedding = C("embedding.token", {}),
                                     .stream = {.width = 128},
                                     .layers = {{.components = {ref}}}}}};
    const auto layout = StageLayout(spec, 0, 256, 16);
    ASSERT_TRUE(layout.has_value()) << kind << ": " << layout.error();
    const planner::StepShape kept{
        .phase = planner::Phase::kCommit,
        .segments = {Seg(0, 4, 1, 256, 0), Seg(1, 4, 1, 256, 0)},
        .row_invariant = true,
    };
    auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
    ASSERT_TRUE(commit.has_value()) << kind << ": " << commit.error();
    bool saw_owners_hist = false;
    ASSERT_EQ(commit->state.size(), 2U) << kind;
    for (const StepState& st : commit->state) EXPECT_TRUE(st.written) << kind;
    for (const ir::Node& node : commit->graph.nodes()) {
      if (node.key == ir::Fused(ir::FusedKind::kGdnOwnersCommitHist)) {
        saw_owners_hist = true;
        const auto p = node.Params<ir::GdnOwnersCommitHistParams>();
        EXPECT_EQ(p.owners, 2U) << kind;
        EXPECT_EQ(p.max_rows, 4U) << kind;
        EXPECT_EQ(p.first_owner, 0U) << kind;
        EXPECT_EQ(p.taps, 3U) << kind;
        ASSERT_EQ(node.nsrc, 5U) << kind;
        for (std::uint32_t o = 0; o < p.owners; ++o) {
          const auto& hist_t = commit->graph.tensor(node.src[1 + (2 * o)]);
          const auto& saved_t = commit->graph.tensor(node.src[2 + (2 * o)]);
          EXPECT_EQ(hist_t.format.encoding, format::Encoding::kF32) << kind;
          EXPECT_EQ(hist_t.ne(0), 3U * 128U) << kind;
          EXPECT_EQ(saved_t.format.encoding, format::Encoding::kF32) << kind;
          EXPECT_EQ(saved_t.ne(0), 128U) << kind;
          EXPECT_EQ(saved_t.ne(1), 4U) << kind;
        }
      }
    }
    EXPECT_TRUE(saw_owners_hist) << kind;
  }
}

// attention.dense's K and V convolutions (Inkling 2's, INK-3c) through a
// verify and its commit, as conv.short's: a verify writes neither history
// (tensors 2 and 3, k_conv and v_conv) and saves its K and V products; the
// commit of the first 2 and all 3 rows from those saves leaves both
// histories a plain step of the kept rows would, bit for bit. Static and
// dynamic convolutions.
TEST(ShortConvCommitTest, AttentionKvConvCommitLeavesTheHistoriesItsKeptRowsWould) {
  for (const bool dynamic : {false, true}) {
    SCOPED_TRACE(dynamic ? "dynamic" : "static");
    std::vector<Param> params{P("eps", R(1e-6)),
                              P("heads", I(4)),
                              P("key_dim", I(16)),
                              P("kv_conv", I(4)),
                              P("kv_conv_residual", B(true)),
                              P("kv_conv_scale", R(0.5)),
                              P("kv_heads", I(2)),
                              P("placement", N("pre")),
                              P("rope_base", R(10000.0)),
                              P("rope_dims", I(0)),
                              P("rope_scale", R(1.0)),
                              P("rotation", N("none")),
                              P("scale", R(0.25)),
                              P("softcap", R(0.0)),
                              P("value_dim", I(16)),
                              P("window", I(0))};
    if (dynamic) params.push_back(P("kv_conv_dynamic", B(true)));
    const ComponentRef ref = C("attention.dense", std::move(params));
    const StageFacts facts{.width = kWidth, .context = 4096};
    auto attn = MakeInstance(ref, facts, Site::kLayer, 0, 1);
    ASSERT_TRUE(attn.has_value()) << attn.error();
    const auto shapes = attn->def->shapes(*attn);
    ASSERT_TRUE(shapes.has_value()) << shapes.error();
    std::vector<format::TensorFormat> formats(attn->def->roles.size(),
                                              ir::Dense(Encoding::kF32, ir::ShapeOf({1})));
    for (const RoleShape& r : *shapes) {
      format::Shape sh;
      sh.rank = r.rank;
      for (std::uint8_t d = 0; d < r.rank; ++d) sh.ne[d] = r.ne[d];
      formats[r.role] = ir::Dense(Encoding::kF32, sh);
    }
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::vector<std::vector<std::byte>> weights(formats.size());
    for (std::size_t r = 0; r < formats.size(); ++r) {
      std::vector<float> v(ir::Elements(formats[r].shape));
      for (float& x : v) x = 0.3F * u(rng);
      weights[r].resize(v.size() * 4);
      ASSERT_TRUE(ref::EncodeRows(formats[r], 0, 0, v, weights[r]));
    }
    const std::array<std::uint64_t, 4> cells{256, 256, 1, 1};
    const auto build = [&](const planner::StepShape& shape) {
      auto g = BuildComponent(*attn, shape, formats, cells);
      if (!g) {
        std::fprintf(stderr, "attention.dense build: %s\n", g.error().c_str());
        std::abort();  // a test fixture failure, never a moved-from error
      }
      return std::move(*g);
    };
    const auto random_rows = [&](std::uint32_t rows) {
      std::vector<float> v(kWidth * rows);
      for (float& x : v) x = 2.0F * u(rng);
      return v;
    };
    // The histories (tensors 2 and 3) of a run's state.
    const auto histories = [](const Ran& ran) {
      std::map<std::pair<std::uint16_t, std::uint8_t>, std::vector<std::byte>> out;
      for (const auto& [key, bytes] : ran.state)
        if (key.first == 2 || key.first == 3) out[key] = bytes;
      return out;
    };
    const planner::StepShape prefill{.segments = {Seg(0, 6, 0, 256, 1), Seg(1, 2, 0, 256, 1)}};
    const auto first = build(prefill);
    const Ran start = RunStep(first.step, prefill, {}, weights, first.weights, random_rows(8));
    ASSERT_EQ(histories(start).size(), 4U);  // two histories, two owners
    const planner::StepShape verify{.phase = planner::Phase::kVerify,
                                    .segments = {Seg(0, 4, 6, 256, 4), Seg(1, 3, 2, 256, 3)}};
    const auto checked = build(verify);
    std::size_t verified_histories = 0;
    for (const StepState& st : checked.step.state) {
      if (st.ref.tensor != 2 && st.ref.tensor != 3) continue;
      ++verified_histories;
      EXPECT_TRUE(st.read);
      EXPECT_FALSE(st.written);
    }
    EXPECT_EQ(verified_histories, 4U);
    EXPECT_EQ(checked.step.saves.size(), 2U * 2U);  // the K and V products, a segment
    const std::vector<float> rows = random_rows(7);
    const Ran verified = RunStep(checked.step, verify, start.state, weights, checked.weights, rows);
    EXPECT_EQ(histories(verified), histories(start));

    spec::ModelSpec spec{.stages = {{.name = "target",
                                     .embedding = C("embedding.token", {}),
                                     .stream = {.width = kWidth},
                                     .layers = {{.components = {ref}}}}}};
    const auto layout = StageLayout(spec, 0, 64, 8);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const planner::StepShape kept{.segments = {Seg(0, 2, 6, 256, 0), Seg(1, 3, 2, 256, 0)}};
    auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
    ASSERT_TRUE(commit.has_value()) << commit.error();
    // It writes both histories of both owners, and never the K/V cache.
    std::size_t written = 0;
    for (const StepState& st : commit->state) {
      const bool history = st.ref.tensor == 2 || st.ref.tensor == 3;
      EXPECT_EQ(st.written, history) << st.ref.tensor;
      written += st.written ? 1U : 0U;
    }
    EXPECT_EQ(written, 4U);
    const auto instances = InstancesOf(spec, 0);
    ASSERT_TRUE(instances.has_value());
    const std::uint16_t component = instances->layers[0][0].index;
    std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> saved;
    for (const auto& [key, values] : verified.saves) {
      const auto& [lone, what, segment] = key;
      EXPECT_EQ(lone, attn->index);
      EXPECT_TRUE(what == "k" || what == "v") << what;
      const std::uint32_t keep = kept.segments.at(segment).rows;
      saved[{component, what, segment}] = std::vector<float>(
          values.begin(), values.begin() + static_cast<std::ptrdiff_t>(2 * 16 * keep));
    }
    const Ran committed = RunStep(*commit, kept, start.state, weights, {}, {}, saved);
    const planner::StepShape plain{.segments = {Seg(0, 2, 6, 256, 2), Seg(1, 3, 2, 256, 3)}};
    const auto direct = build(plain);
    std::vector<float> kept_rows(rows.begin(), rows.begin() + (2 * kWidth));
    kept_rows.insert(kept_rows.end(), rows.begin() + (4 * kWidth), rows.end());
    const Ran want = RunStep(direct.step, plain, start.state, weights, direct.weights, kept_rows);
    EXPECT_EQ(histories(committed), histories(want));
    EXPECT_NE(histories(committed), histories(start));
  }
}

// ---------------------------------------------------------------- QSA

ComponentRef Qsa(std::string indexer, std::int64_t budget = 8) {
  return C("attention.qsa",
           {P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)), P("head_dim", I(32)),
            P("rope_dims", I(16)), P("rope_base", R(10000.0)), P("rope_sections", L({3, 3, 2, 0})),
            P("indexer_heads", I(2)), P("indexer_dim", I(32)), P("ratio", I(4)),
            P("budget", I(budget)), P("indexer", N(std::move(indexer)))});
}
// q, k, v, output, q_norm, k_norm, indexer_qk, indexer_q, indexer_k, its norms.
std::vector<format::TensorFormat> QsaFormats(Encoding e) {
  return {Matrix(e, kWidth, 256),
          Matrix(e, kWidth, 64),
          Matrix(e, kWidth, 64),
          Matrix(e, 128, kWidth),
          Vector(32),
          Vector(32),
          Matrix(e, kWidth, 96),
          Matrix(e, kWidth, 64),
          Matrix(e, kWidth, 32),
          Vector(32),
          Vector(32)};
}

TEST(ComponentsQwen38Test, QsaAttentionMatchesItsReferenceWithAndWithoutSelection) {
  for (const char* indexer : {"fused", "split"}) {
    SCOPED_TRACE(indexer);
    auto in = MakeInstance(Qsa(indexer), kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    // 64 cells (16 blocks of 4); a budget of 8 keeps 11 cells: reads of 8
    // cells keep every one, of 64 select.
    const std::array<std::uint64_t, 4> cells{64, 64, 64, 16};
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 5, 0, 8, 5), Seg(3, 3, 0, 8, 3)}}},
        {.shape = {.segments = {Seg(0, 23, 5, 64, 23)}}},
        {.shape = {.segments = {Seg(0, 1, 28, 64, 1), Seg(3, 6, 3, 64, 6)}}},
        {.shape = {.segments = {Seg(3, 30, 9, 64, 0)}}},
        {.shape = {.segments = {Seg(3, 2, 39, 64, 2)}}},
    };
    Compare(*in, QsaFormats(Encoding::kF32), cells, steps, kTolerance, kF16State);
    // A selecting step's attention promises its kept cells; every step
    // keeps the block keys' cache (its complete blocks' pooled keys) and a
    // selecting one reads it.
    auto g = BuildComponent(*in, steps[2].shape, QsaFormats(Encoding::kF32), cells);
    ASSERT_TRUE(g.has_value()) << g.error();
    std::size_t sparse = 0;
    for (const ir::Node& n : g->step.graph.nodes()) {
      if (n.key.op != ir::Op::kAttention) continue;
      const auto p = n.Params<ir::AttnParams>();
      sparse += p.sparse_any && p.n_kv_max == 11 ? 1 : 0;
    }
    EXPECT_EQ(sparse, 2U);
    EXPECT_EQ(Count(g->step.graph, ir::Op::kTopK), 2U);
    for (const StepState& st : g->step.state) {
      EXPECT_TRUE(st.written);
      if (st.ref.tensor == 3) EXPECT_TRUE(st.read);
    }
    // The selection's mask is built by a store into an activation: the
    // step's own, not state.
    EXPECT_TRUE(CheckStateWrites(g->step, 0));
  }
}

// ---------------------------------------------------------------- the MoE

ComponentRef QwenMoe(bool stacked, bool scales) {
  return C(
      "ffn.moe",
      {P("placement", N("none")), P("eps", R(1e-6)), P("activation", N("silu")), P("hidden", I(24)),
       P("experts", I(8)), P("used", I(3)), P("expert_hidden", I(16)),
       P("router", N("softmax_topk")), P("router_input", N("stream")), P("normalize", B(true)),
       P("stacked", B(stacked)), P("projection_scales", B(scales)), P("shared_gate", B(true))});
}

TEST(ComponentsQwen38Test, TheMoeInsideHyperConnectionsMatchesItsReference) {
  for (const auto& [stacked, scales] :
       {std::pair{false, true}, std::pair{true, true}, std::pair{false, false}}) {
    SCOPED_TRACE(std::format("stacked {} scales {}", stacked, scales));
    auto in = MakeInstance(QwenMoe(stacked, scales), kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    std::vector<format::TensorFormat> f(19, Vector(kWidth));
    f[1] = Matrix(Encoding::kF16, kWidth, 24);     // the shared expert's gate
    f[2] = Matrix(Encoding::kF16, kWidth, 24);     // up
    f[3] = Matrix(Encoding::kF16, 24, kWidth);     // down
    f[5] = Matrix(Encoding::kF32, kWidth, 8);      // router
    f[8] = Matrix(Encoding::kF32, kWidth, 32, 8);  // gate_up experts
    f[9] = Matrix(Encoding::kF32, kWidth, 16, 8);  // gate experts
    f[10] = Matrix(Encoding::kF32, kWidth, 16, 8);
    f[11] = Matrix(Encoding::kF32, 16, kWidth, 8);
    for (const std::size_t r : {15U, 16U, 17U}) f[r] = Vector(8);
    f[18] = Vector(kWidth);  // shared gate
    const std::map<std::uint16_t, std::pair<float, float>> ranges{
        {15, {0.5F, 0.5F}}, {16, {0.5F, 0.5F}}, {17, {0.5F, 0.5F}}};
    Compare(*in, f, {}, RowSteps(), 1e-5, 1e-5, {}, ranges);
  }
}

TEST(ComponentsQwen38Test, SharedAndIndividualExpertScalesHaveIdenticalGraphsAndArithmetic) {
  for (const bool stacked : {false, true}) {
    SCOPED_TRACE(stacked);
    const auto legacy_ref = QwenMoe(stacked, true);
    auto individual_ref = QwenMoe(stacked, false);
    for (const auto name : {"gate_scale", "up_scale", "down_scale"})
      individual_ref.params.push_back(P(name, B(true)));
    std::ranges::sort(individual_ref.params, {}, &Param::name);
    auto partial_ref = individual_ref;
    const auto down = std::ranges::find(partial_ref.params, "down_scale", &Param::name);
    ASSERT_NE(down, partial_ref.params.end());
    down->value = false;
    const auto legacy = MakeInstance(legacy_ref, kFacts, Site::kLayer, 0, 1);
    const auto individual = MakeInstance(individual_ref, kFacts, Site::kLayer, 0, 1);
    const auto partial = MakeInstance(partial_ref, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(legacy && individual && partial);
    const auto old_roles = legacy->def->shapes(*legacy);
    const auto new_roles = individual->def->shapes(*individual);
    const auto partial_roles = partial->def->shapes(*partial);
    ASSERT_TRUE(old_roles && new_roles && partial_roles);
    ASSERT_EQ(old_roles->size(), new_roles->size());
    for (std::size_t i = 0; i < old_roles->size(); ++i) {
      EXPECT_EQ((*old_roles)[i].role, (*new_roles)[i].role);
      EXPECT_EQ((*old_roles)[i].ne, (*new_roles)[i].ne);
      EXPECT_EQ((*old_roles)[i].rank, (*new_roles)[i].rank);
    }
    const auto down_role = RoleIndex(*legacy->def, "down_scale");
    ASSERT_TRUE(down_role);
    EXPECT_TRUE(std::ranges::contains(*old_roles, *down_role, &RoleShape::role));
    EXPECT_FALSE(std::ranges::contains(*partial_roles, *down_role, &RoleShape::role));

    std::vector<format::TensorFormat> formats(legacy->def->roles.size());
    RefIO inputs{.instance = &*legacy};
    inputs.weights.resize(formats.size());
    inputs.weight_shapes.resize(formats.size());
    std::mt19937 rng(7319);
    std::uniform_real_distribution<float> random(-0.2F, 0.2F);
    for (const auto& role : *old_roles) {
      const format::Shape shape{.ne = role.ne, .rank = role.rank};
      formats[role.role] = ir::Dense(Encoding::kF32, shape);
      inputs.weight_shapes[role.role] = shape;
      inputs.weights[role.role].resize(ir::Elements(shape));
      for (auto& value : inputs.weights[role.role]) value = random(rng);
    }
    // Distinct, non-unit values make every scale role observable.
    float base = 0.4F;
    for (const auto name : {"gate_scale", "up_scale", "down_scale"}) {
      const auto role = RoleIndex(*legacy->def, name);
      ASSERT_TRUE(role);
      auto& values = inputs.weights[*role];
      for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = base + 0.03F * static_cast<float>(i);
      base += 0.7F;
    }
    for (const auto& step : RowSteps()) {
      const auto old_graph = BuildComponent(*legacy, step.shape, formats, {});
      const auto new_graph = BuildComponent(*individual, step.shape, formats, {});
      const auto partial_graph = BuildComponent(*partial, step.shape, formats, {});
      ASSERT_TRUE(old_graph && new_graph && partial_graph);
      EXPECT_EQ(old_graph->step.graph.Digest(), new_graph->step.graph.Digest());
      EXPECT_NE(old_graph->step.graph.Digest(), partial_graph->step.graph.Digest());
      inputs.segments.clear();
      std::uint64_t rows = 0;
      for (const auto& segment : step.shape.segments) {
        inputs.segments.push_back({.rows = segment.rows});
        rows += segment.rows;
      }
      inputs.stream.resize(kWidth * rows);
      for (auto& value : inputs.stream) value = random(rng);
      auto old_result = inputs;
      auto new_result = inputs;
      auto partial_result = inputs;
      new_result.instance = &*individual;
      partial_result.instance = &*partial;
      ASSERT_TRUE(legacy->def->reference(old_result));
      ASSERT_TRUE(individual->def->reference(new_result));
      ASSERT_TRUE(partial->def->reference(partial_result));
      EXPECT_EQ(old_result.stream, new_result.stream);
      EXPECT_NE(old_result.stream, partial_result.stream);
    }
  }
}

// ---------------------------------------------------------------- the n-gram embedding

TEST(ComponentsQwen38Test, TheNgramRowsAreLlamaCppsHash) {
  const auto& p = fam::Qwen38Flash();
  // A 64-bit multiplier past 2^63 is a negative integer (GGUF's I64).
  std::vector<std::int64_t> mult{static_cast<std::int64_t>(0x9E3779B97F4A7C15ULL), 7,
                                 1099511628211LL};
  std::vector<std::int64_t> offsets;
  std::vector<std::int64_t> vocab;
  for (std::int64_t h = 0; h < 16; ++h) {
    offsets.push_back(h * 20000096);
    vocab.push_back(20000096 - (h * 8));
  }
  const auto hash = fam::CheckQwen38PleHash(p, mult, offsets, vocab, fx::kTableRows);
  ASSERT_TRUE(hash.has_value()) << hash.error();
  auto in =
      MakeInstance(C("side.ngram", {P("ngram", I(3)), P("heads_per_ngram", I(8)), P("row", I(160)),
                                    P("eos", I(p.ple_eos)), P("multipliers", L(mult)),
                                    P("offsets", L(offsets)), P("vocab", L(vocab))}),
                   kFacts, Site::kSide, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  ASSERT_EQ(in->def->side_count(*in), 16U);
  const std::vector<std::int32_t> history{17, p.ple_eos, 5, 248000, 3, 3, 9};
  std::vector<std::int32_t> got(16);
  for (std::uint32_t pos = 0; pos < history.size(); ++pos) {
    ASSERT_TRUE(in->def->side_rows(*in, history, pos, got));
    EXPECT_EQ(got, fam::Qwen38PleRows(p, *hash, history, pos)) << pos;
  }
  EXPECT_FALSE(in->def->side_rows(*in, history, 7, got));
}

TEST(ComponentsQwen38Test, TheNgramSideInputAndItsBlockMatchTheirReferences) {
  // The table's lookup (rows of 32 values: whole Q8_0 blocks).
  const std::vector<format::TensorFormat> table{Matrix(Encoding::kQ8_0, 32, 80)};
  auto ngram32 =
      MakeInstance(C("side.ngram", {P("ngram", I(3)), P("heads_per_ngram", I(1)), P("row", I(32)),
                                    P("eos", I(0)), P("multipliers", L({3, 5, 7})),
                                    P("offsets", L({0, 40})), P("vocab", L({40, 40}))}),
                   kHcFacts, Site::kSide, 0, 1);
  ASSERT_TRUE(ngram32.has_value());
  Compare(*ngram32, table, {}, RowSteps(), kTolerance, kTolerance, {.table_rows = 80});
  // Heads past the table are refused when built.
  const std::vector<format::TensorFormat> small{Matrix(Encoding::kQ8_0, 32, 60)};
  EXPECT_FALSE(BuildComponent(*ngram32, RowSteps()[0].shape, small, {}));
  // The block: its key against the streams, the gated value, the
  // convolution over its history; two owners, carried.
  auto ple = MakeInstance(C("residual.ple", {P("eps", R(1e-6)), P("input", N("ngram")),
                                             P("conv", I(4)), P("dilation", I(3))}),
                          kHcFacts, Site::kLayer, 1, 2);
  ASSERT_TRUE(ple.has_value()) << ple.error();
  const std::uint64_t hw = kHcWidth * kStreams;
  const std::vector<format::TensorFormat> pf{Matrix(Encoding::kF16, 64, hw),
                                             Matrix(Encoding::kF16, 64, kHcWidth),
                                             Vector(hw),
                                             Vector(hw),
                                             Vector(hw),
                                             Matrix(Encoding::kF32, 4, hw)};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 5, 0, 256, 5), Seg(3, 2, 0, 256, 2)}}},
      {.shape = {.segments = {Seg(0, 1, 5, 256, 1)}}},
      {.shape = {.segments = {Seg(3, 11, 2, 256, 11), Seg(0, 1, 6, 256, 1)}}},
  };
  const std::array<std::uint64_t, 1> cells{1};
  Compare(*ple, pf, cells, steps, kTolerance, kTolerance,
          {.inputs = {.residual = true, .side = 64}}, {{5, {-0.6F, 0.6F}}});
  // Zero the query norm weights so every PLE dot is exactly zero. Its
  // sigmoid gate must be 0.5 even though the magnitude has a positive floor.
  Compare(*ple, pf, cells, steps, kTolerance, kTolerance,
          {.inputs = {.residual = true, .side = 64}}, {{3, {0.0F, 0.0F}}, {5, {-0.6F, 0.6F}}});
}

TEST(ComponentsQwen38Test, TheNgramBlocksCommitLeavesTheStateItsKeptRowsWould) {
  // The n-gram block's convolution history (dilated: 9 rows) over two
  // owners: a prefill, then a verify of 4 and 3 rows whose saves commit
  // the first 1 and all 3; the history equals a plain step of those rows'
  // bit for bit, and the verify leaves it as it was.
  const ComponentRef ple_ref = C("residual.ple", {P("eps", R(1e-6)), P("input", N("ngram")),
                                                  P("conv", I(4)), P("dilation", I(3))});
  auto ple = MakeInstance(ple_ref, kHcFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(ple.has_value()) << ple.error();
  const std::uint64_t hw = kHcWidth * kStreams;
  constexpr std::uint64_t kSideWidth = 64;
  const std::vector<format::TensorFormat> pf{Matrix(Encoding::kF32, kSideWidth, hw),
                                             Matrix(Encoding::kF32, kSideWidth, kHcWidth),
                                             Vector(hw),
                                             Vector(hw),
                                             Vector(hw),
                                             Matrix(Encoding::kF32, 4, hw)};
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  std::vector<std::vector<std::byte>> weights(pf.size());
  for (std::size_t r = 0; r < pf.size(); ++r) {
    std::vector<float> v(ir::Elements(pf[r].shape));
    for (float& x : v) x = pf[r].shape.rank == 1 ? 1.0F + (0.25F * u(rng)) : 0.3F * u(rng);
    weights[r].resize(v.size() * 4);
    ASSERT_TRUE(ref::EncodeRows(pf[r], 0, 0, v, weights[r]));
  }
  const std::array<std::uint64_t, 1> cells{1};
  const ComponentInputs inputs{.residual = true, .side = kSideWidth};
  const auto build = [&](const planner::StepShape& shape) {
    auto g = BuildComponent(*ple, shape, pf, cells, inputs);
    EXPECT_TRUE(g.has_value()) << (g ? "" : g.error());
    return std::move(*g);
  };
  const auto random = [&](std::uint64_t width, std::uint32_t rows) {
    std::vector<float> s(width * rows);
    for (float& x : s) x = 2.0F * u(rng);
    return s;
  };
  const auto lone = [](std::vector<float> residual, std::vector<float> side) {
    return std::map<InputKind, std::vector<float>>{{InputKind::kResidual, std::move(residual)},
                                                   {InputKind::kSide, std::move(side)}};
  };
  // Prefills of 12 and 5 rows (past the history and within it).
  const planner::StepShape prefill{.segments = {Seg(0, 12, 0, 256, 1), Seg(1, 5, 0, 256, 1)}};
  const auto first = build(prefill);
  // (The block returns its stream as it is: an input bound, never read.)
  const Ran start = RunStep(first.step, prefill, {}, weights, first.weights, random(kHcWidth, 17),
                            {}, lone(random(hw, 17), random(kSideWidth, 17)));
  // The verify: no history written, the rows' convolution inputs saved.
  const planner::StepShape verify{.phase = planner::Phase::kVerify,
                                  .segments = {Seg(0, 4, 12, 256, 4), Seg(1, 3, 5, 256, 3)}};
  const auto checked = build(verify);
  for (const StepState& st : checked.step.state) {
    EXPECT_TRUE(st.read);
    EXPECT_FALSE(st.written);
  }
  ASSERT_EQ(checked.step.saves.size(), 2U);
  const std::vector<float> residual = random(hw, 7);
  const std::vector<float> side = random(kSideWidth, 7);
  const Ran verified = RunStep(checked.step, verify, start.state, weights, checked.weights,
                               random(kHcWidth, 7), {}, lone(residual, side));
  EXPECT_EQ(verified.state, start.state);
  // Its commit, from the saves of the kept rows.
  spec::ModelSpec spec{
      .stages = {
          {.name = "target",
           .embedding = C("embedding.token", {}),
           .stream = {.streams = kStreams,
                      .width = kHcWidth,
                      .mixing = C("residual.hc", {P("mix", N("sigmoid"))})},
           .side = {{.name = "ngram",
                     .source = C("side.ngram",
                                 {P("ngram", I(3)), P("heads_per_ngram", I(1)), P("row", I(32)),
                                  P("eos", I(0)), P("multipliers", L({3, 5, 7})),
                                  P("offsets", L({0, 40})), P("vocab", L({40, 40}))}),
                     .layers = {0}}},
           .layers = {{.components = {ple_ref}}},
           .folds = Folds()}}};
  const auto layout = StageLayout(spec, 0, 64, 8);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const planner::StepShape kept{.segments = {Seg(0, 1, 12, 256, 0), Seg(1, 3, 5, 256, 0)}};
  auto commit = BuildCommit(spec, 0, kept, {.state = &*layout});
  ASSERT_TRUE(commit.has_value()) << commit.error();
  for (const StepState& st : commit->state) EXPECT_TRUE(st.written);
  const auto instances = InstancesOf(spec, 0);
  ASSERT_TRUE(instances.has_value());
  const std::uint16_t component = instances->layers[0][0].index;
  std::map<std::tuple<std::uint16_t, std::string, std::uint8_t>, std::vector<float>> saved;
  for (const auto& [key, values] : verified.saves) {
    const auto& [index, what, segment] = key;
    EXPECT_EQ(index, ple->index);
    EXPECT_EQ(what, "ple");
    const std::uint32_t keep = kept.segments.at(segment).rows;
    saved[{component, what, segment}] =
        std::vector<float>(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(hw * keep));
  }
  const Ran committed = RunStep(*commit, kept, start.state, weights, {}, {}, saved);
  // A plain step of the kept rows: owner 0's first, owner 1's three.
  const planner::StepShape plain{.segments = {Seg(0, 1, 12, 256, 1), Seg(1, 3, 5, 256, 3)}};
  const auto direct = build(plain);
  const auto rows_of = [&](const std::vector<float>& all, std::uint64_t width) {
    std::vector<float> out(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(width));
    out.insert(out.end(), all.begin() + static_cast<std::ptrdiff_t>(4 * width), all.end());
    return out;
  };
  const Ran want =
      RunStep(direct.step, plain, start.state, weights, direct.weights, random(kHcWidth, 4), {},
              lone(rows_of(residual, hw), rows_of(side, kSideWidth)));
  EXPECT_EQ(committed.state, want.state);
  EXPECT_NE(committed.state, start.state);
}

TEST(ComponentsQwen38Test, TheMtpDraftersInputMatchesItsReference) {
  auto in = MakeInstance(C("embedding.mtp", {P("eps", R(1e-6)), P("tap", N("streams"))}), kHcFacts,
                         Site::kEmbedding, 0, 0);
  ASSERT_TRUE(in.has_value()) << in.error();
  const std::vector<format::TensorFormat> f{Matrix(Encoding::kF16, kHcWidth, 40), Vector(kHcWidth),
                                            Matrix(Encoding::kF16, kHcWidth, kHcWidth),
                                            Vector(kHcWidth * kStreams),
                                            Matrix(Encoding::kF16, kHcWidth, kHcWidth)};
  const std::array<std::uint64_t, 1> cells{9};
  Compare(*in, f, cells, RowSteps(), kTolerance, kTolerance);
  // Its tap: every row's streams, a cell a chunk row, written by its target.
  const auto contract = in->def->state(*in);
  ASSERT_EQ(contract.tensors.size(), 1U);
  EXPECT_EQ(contract.tensors[0].cells, model::CellRule::kPerRow);
  EXPECT_TRUE(contract.tensors[0].target_writes);
  EXPECT_EQ(contract.tensors[0].cell_bytes, kHcWidth * kStreams * 4);
}

// The joined single-stream form (llama.cpp's qwen35 graph_mtp): the token's
// row and the feature, each RMS-normed, joined [embedding; feature] and
// projected by one matrix; refused in a stage of streams, as the summed form
// is in a stage of one.
TEST(ComponentsQwen38Test, TheJoinedMtpDraftersInputMatchesItsReference) {
  const StageFacts one{.width = kHcWidth, .context = 4096, .streams = 1, .folds = Folds()};
  const auto joined =
      C("embedding.mtp", {P("eps", R(1e-6)), P("tap", N("features")), P("joined", B(true))});
  auto in = MakeInstance(joined, one, Site::kEmbedding, 0, 0);
  ASSERT_TRUE(in.has_value()) << in.error();
  // table, norm_embd, (fc_embd), norm_hidden, (fc_hidden), fc.
  const std::vector<format::TensorFormat> f{Matrix(Encoding::kQ8_0, kHcWidth, 40),
                                            Vector(kHcWidth),
                                            Vector(1),
                                            Vector(kHcWidth),
                                            Vector(1),
                                            Matrix(Encoding::kQ8_0, 2 * kHcWidth, kHcWidth)};
  const std::array<std::uint64_t, 1> cells{9};
  Compare(*in, f, cells, RowSteps(), kTolerance, kTolerance);
  const auto contract = in->def->state(*in);
  ASSERT_EQ(contract.tensors.size(), 1U);
  EXPECT_EQ(contract.tensors[0].cells, model::CellRule::kPerRow);
  EXPECT_TRUE(contract.tensors[0].target_writes);
  EXPECT_EQ(contract.tensors[0].cell_bytes, kHcWidth * 4);
  // Joined MTP also supports multi-stream HC stages (Qwen4 GGUF nextn.eh_proj).
  auto streams = MakeInstance(joined, kHcFacts, Site::kEmbedding, 0, 0);
  EXPECT_TRUE(streams.has_value() && in->def->shapes(*streams).has_value());
  auto summed = MakeInstance(C("embedding.mtp", {P("eps", R(1e-6)), P("tap", N("features"))}), one,
                             Site::kEmbedding, 0, 0);
  EXPECT_FALSE(summed.has_value() && in->def->shapes(*summed).has_value());
}

// ---------------------------------------------------------------- native tiny parameters

struct ParameterCase {
  ComponentRef component;
  StageFacts facts;
  Site site;
  std::vector<format::TensorFormat> formats;
  std::vector<std::uint16_t> tiny;
  std::vector<std::uint64_t> cells;
  Lone lone{};
  std::map<std::uint16_t, std::pair<float, float>> ranges{};
};

std::vector<ParameterCase> ParameterCases() {
  const auto hw = kHcWidth * kStreams;
  return {
      {C("hc.mix", {P("eps", R(1e-6)), P("rank", I(8))}),
       kHcFacts,
       Site::kLayer,
       {Vector(hw), Matrix(Encoding::kF16, hw, 8), Matrix(Encoding::kF16, 8, hw)},
       {0},
       {},
       {.inputs = {.residual = true}},
       {}},
      {Gdn(),
       kFacts,
       Site::kLayer,
       GdnFormats(Encoding::kF32),
       {4, 5, 6, 7},
       {1, 1},
       {},
       kGdnRanges},
      {Qsa("fused"),
       kFacts,
       Site::kLayer,
       QsaFormats(Encoding::kF32),
       {4, 5, 9, 10},
       {256, 256, 256, 64},
       {},
       {}},
      {C("residual.ple",
         {P("eps", R(1e-6)), P("input", N("ngram")), P("conv", I(4)), P("dilation", I(3))}),
       kHcFacts,
       Site::kLayer,
       {Matrix(Encoding::kF16, 64, hw), Matrix(Encoding::kF16, 64, kHcWidth), Vector(hw),
        Vector(hw), Vector(hw), Matrix(Encoding::kF32, 4, hw)},
       {2, 3, 4, 5},
       {1},
       {.inputs = {.residual = true, .side = 64}},
       {{5, {-0.6F, 0.6F}}}},
      {C("embedding.mtp", {P("eps", R(1e-6)), P("tap", N("streams"))}),
       kHcFacts,
       Site::kEmbedding,
       {Matrix(Encoding::kF16, kHcWidth, 40), Vector(kHcWidth),
        Matrix(Encoding::kF16, kHcWidth, kHcWidth), Vector(hw),
        Matrix(Encoding::kF16, kHcWidth, kHcWidth)},
       {1, 3},
       {9},
       {},
       {}},
  };
}

// This same control is supplied as a test-only patch for the frozen parent.
// Matching XML properties across that binary and the candidate authenticates
// the pre-change graphs, including lazy leaf/node order, not just two new paths.
TEST(ComponentsQwen38Test, LegacyF32ParameterGraphDigests) {
  std::size_t ci = 0;
  for (const auto& c : ParameterCases()) {
    const auto in = MakeInstance(c.component, c.facts, c.site, 0, 1);
    ASSERT_TRUE(in) << in.error();
    const auto steps = RowSteps();
    for (std::size_t si = 0; si < steps.size(); ++si) {
      const auto g = BuildComponent(*in, steps[si].shape, c.formats, c.cells, c.lone.inputs);
      ASSERT_TRUE(g) << g.error();
      RecordProperty(std::format("case_{}_step_{}", ci, si),
                     llmp::base::ToHex(g->step.graph.Digest()));
    }
    ++ci;
  }
}

void CheckNativeParameters(const ComponentGraph& component, std::span<const std::uint16_t> roles) {
  const auto& graph = component.step.graph;
  for (const auto role : roles) {
    const auto leaf = component.weights.at(role);
    ASSERT_TRUE(leaf.valid()) << role;
    const auto& source = graph.tensor(leaf);
    EXPECT_EQ(source.role, ir::Role::kWeight);
    EXPECT_EQ(source.format.encoding, Encoding::kBF16);
    const auto source_parts = format::PartsOf(source.format);
    ASSERT_TRUE(source_parts);
    ASSERT_EQ(source_parts->size(), 1U);
    EXPECT_EQ((*source_parts)[0].bytes, ir::Elements(source.shape()) * 2);
    std::size_t conversions = 0;
    for (const auto& node : graph.nodes()) {
      if (node.nsrc != 1 || node.src[0] != leaf || node.key != ir::Primitive(ir::Op::kConvert))
        continue;
      ++conversions;
      EXPECT_EQ(node.batch, ir::Batch::kJoined);
      const auto& converted = graph.tensor(node.out[0]);
      EXPECT_EQ(converted.role, ir::Role::kActivation);
      EXPECT_EQ(converted.segment, ir::kJoinedSegment);
      EXPECT_EQ(converted.format.encoding, Encoding::kF32);
      EXPECT_FALSE(converted.is_view());
      EXPECT_TRUE(std::holds_alternative<std::monostate>(converted.binding));
      EXPECT_EQ(converted.shape(), source.shape());
    }
    EXPECT_EQ(conversions, 1U) << role;
  }
}

TEST(ComponentsQwen38Test, TinyParametersKeepNativeBytesAndOneJoinedConversionPerRole) {
  for (auto c : ParameterCases()) {
    SCOPED_TRACE(c.component.kind);
    const auto in = MakeInstance(c.component, c.facts, c.site, 0, 1);
    ASSERT_TRUE(in) << in.error();
    for (auto role : c.tiny) c.formats[role].encoding = Encoding::kBF16;
    const auto g = BuildComponent(*in, RowSteps()[0].shape, c.formats, c.cells, c.lone.inputs);
    ASSERT_TRUE(g) << g.error();
    CheckNativeParameters(*g, c.tiny);
    // The graph retains each structurally valid encoding. Planning decides
    // whether a registered conversion implementation supports it.
    for (auto role : c.tiny) {
      for (const auto encoding : {Encoding::kF16, Encoding::kI32}) {
        auto formats = c.formats;
        formats[role].encoding = encoding;
        const auto graph =
            BuildComponent(*in, RowSteps()[0].shape, formats, c.cells, c.lone.inputs);
        ASSERT_TRUE(graph) << graph.error();
        EXPECT_EQ(graph->step.graph.tensor(graph->weights.at(role)).format, formats[role]);
      }
    }
  }
}

TEST(ComponentsQwen38Test, Bf16TinyParametersMatchIndependentScalarReferencesAcrossOwners) {
  for (auto c : ParameterCases()) {
    SCOPED_TRACE(c.component.kind);
    const auto in = MakeInstance(c.component, c.facts, c.site, 0, 1);
    ASSERT_TRUE(in) << in.error();
    for (auto role : c.tiny) c.formats[role].encoding = Encoding::kBF16;
    // Compare decodes the actual BF16 bytes for the independent scalar oracle,
    // then checks every output and initialized state over two carried steps.
    Compare(*in, c.formats, c.cells, RowSteps(), kTolerance,
            c.component.kind == "attention.qsa" ? kF16State : kTolerance, c.lone, c.ranges);
  }
}

ComponentRef LogGdn(bool logarithmic) {
  auto c = Gdn();
  c.params.push_back(P("a_log", B(logarithmic)));
  std::ranges::sort(c.params, {}, &Param::name);
  return c;
}

TEST(ComponentsQwen38Test, LogarithmicARequiresAnExclusiveARepresentation) {
  EXPECT_FALSE(MakeInstance(LogGdn(true), kFacts, Site::kLayer, 0, 1));
  const std::vector<std::string> tiled{"gdn.value_heads_tiled", "norm.plus_one"};
  auto facts = kFacts;
  facts.folds = tiled;
  EXPECT_TRUE(MakeInstance(LogGdn(true), facts, Site::kLayer, 0, 1));
  EXPECT_FALSE(MakeInstance(Gdn(), facts, Site::kLayer, 0, 1));
  EXPECT_FALSE(MakeInstance(LogGdn(false), facts, Site::kLayer, 0, 1));
  // Value heads in key-grouped order (no gdn.value_heads_tiled fold) run
  // either A representation, still exclusive.
  const std::vector<std::string> only_exp{"norm.plus_one", "ssm.a_neg_exp"};
  facts.folds = only_exp;
  EXPECT_TRUE(MakeInstance(Gdn(), facts, Site::kLayer, 0, 1));
  EXPECT_TRUE(MakeInstance(LogGdn(false), facts, Site::kLayer, 0, 1));
  EXPECT_FALSE(MakeInstance(LogGdn(true), facts, Site::kLayer, 0, 1));
  facts.folds = {};
  EXPECT_TRUE(MakeInstance(LogGdn(true), facts, Site::kLayer, 0, 1));
  EXPECT_FALSE(MakeInstance(Gdn(), facts, Site::kLayer, 0, 1));
}

TEST(ComponentsQwen38Test, LogarithmicAIsTransientAndMatchesItsScalarDecay) {
  const std::vector<std::string> folds{"gdn.value_heads_tiled", "norm.plus_one"};
  auto facts = kFacts;
  facts.folds = folds;
  const auto ref = LogGdn(true);
  const auto in = MakeInstance(ref, facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in) << in.error();
  const std::array<std::uint64_t, 2> cells{1, 1};
  for (const auto encoding : {Encoding::kF32, Encoding::kBF16}) {
    auto formats = GdnFormats(Encoding::kF32);
    for (const auto role : {4U, 5U, 6U, 7U}) formats[role].encoding = encoding;
    const auto g = BuildComponent(*in, RowSteps()[0].shape, formats, cells);
    ASSERT_TRUE(g) << g.error();
    if (encoding == Encoding::kBF16) {
      constexpr std::array<std::uint16_t, 4> roles{4, 5, 6, 7};
      CheckNativeParameters(*g, roles);
    }
    std::size_t exponentials = 0, negations = 0;
    for (const auto& n : g->step.graph.nodes()) {
      if (n.key != ir::Primitive(ir::Op::kUnary)) continue;
      const auto fn = n.Params<ir::UnaryParams>().fn;
      if (fn != ir::UnaryFn::kExp && fn != ir::UnaryFn::kNeg) continue;
      exponentials += fn == ir::UnaryFn::kExp ? 1U : 0U;
      negations += fn == ir::UnaryFn::kNeg ? 1U : 0U;
      EXPECT_EQ(n.batch, ir::Batch::kJoined);
      EXPECT_EQ(g->step.graph.tensor(n.out[0]).role, ir::Role::kActivation);
    }
    EXPECT_EQ(exponentials, 1U);
    EXPECT_EQ(negations, 1U);
    Compare(*in, formats, cells, RowSteps(), kTolerance, kTolerance, {}, kGdnRanges);
  }
}

TEST(ComponentsQwen38Test, ExplicitFalsePreservesTheDefaultGdnGraphDigest) {
  const auto absent_ref = Gdn();
  const auto false_ref = LogGdn(false);
  const auto absent = MakeInstance(absent_ref, kFacts, Site::kLayer, 0, 1);
  const auto explicit_false = MakeInstance(false_ref, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(absent);
  ASSERT_TRUE(explicit_false);
  const std::array<std::uint64_t, 2> cells{1, 1};
  auto steps = RowSteps();
  steps.push_back({.shape = {.phase = planner::Phase::kVerify,
                             .segments = {Seg(0, 2, 4, 256, 2), Seg(1, 1, 9, 256, 1)}}});
  steps.push_back({.shape = {.segments = {Seg(0, 3, 6, 256, 0)}}});
  for (const auto& step : steps) {
    const auto a = BuildComponent(*absent, step.shape, GdnFormats(Encoding::kF32), cells);
    const auto b = BuildComponent(*explicit_false, step.shape, GdnFormats(Encoding::kF32), cells);
    ASSERT_TRUE(a) << a.error();
    ASSERT_TRUE(b) << b.error();
    EXPECT_EQ(a->step.graph.Digest(), b->step.graph.Digest());
  }
}

TEST(ComponentsQwen38Test, ASelectedHeadsTokensAreItsRowsIds) {
  auto head = MakeInstance(C("head.linear", {P("selected", B(true))}), kFacts, Site::kOutput, 0, 4);
  ASSERT_TRUE(head.has_value()) << head.error();
  const std::vector<format::TensorFormat> hf{Matrix(Encoding::kF32, kWidth, 12), Vector(1),
                                             ir::Dense(Encoding::kI32, ir::ShapeOf({1, 12}))};
  const std::vector<Step> greedy{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 1, true), Seg(1, 2, 7, 256, 1, true)}}}};
  Compare(*head, hf, {}, greedy, 1e-5, 1e-5);
}

// ---------------------------------------------------------------- specs

struct Imports {
  spec::Source modelopt_cutlass, modelopt_ggml, gguf, mtp;
};
const Imports& Sources() {
  static const Imports imports = [] {
    const auto& p = fam::Qwen38Flash();
    return Imports{.modelopt_cutlass = fx::TargetSource(p, fx::Form::kCutlass),
                   .modelopt_ggml = fx::TargetSource(p, fx::Form::kGgmlExperts),
                   .gguf = fx::TargetSource(p, fx::Form::kGguf),
                   .mtp = fx::MtpSource(p)};
  }();
  return imports;
}

fam::Qwen38PleHash Hash() {
  std::vector<std::int64_t> offsets;
  std::vector<std::int64_t> vocab;
  for (std::int64_t h = 0; h < 16; ++h) {
    offsets.push_back(h * 20000096);
    vocab.push_back(20000096 - (h * 8));
  }
  return *fam::CheckQwen38PleHash(fam::Qwen38Flash(), std::vector<std::int64_t>{3, 5, 7}, offsets,
                                  vocab, fx::kTableRows);
}

std::expected<spec::ModelSpec, std::string> TargetSpec(const spec::Source& source, fx::Form form) {
  auto values = fx::TargetValues(fam::Qwen38Flash(), Hash(), form);
  if (!values) return std::unexpected(values.error());
  return spec::Synthesize(spec::mappings::Qwen38Mapping(), source, *values);
}

std::expected<spec::ModelSpec, std::string> WithMtp(const spec::ModelSpec& target) {
  auto values = fam::Qwen38MtpValues(fam::Qwen38Flash(), 0);
  if (!values) return std::unexpected(values.error());
  return spec::ComposeDrafter(target, spec::mappings::Qwen38Mapping(),
                              spec::mappings::Qwen38MtpMapping(), Sources().mtp, *values);
}

TEST(ComponentsQwen38Test, DrafterBorrowsCompleteMultipartTargetTablesAndHeads) {
  const auto target = fx::NativeMlx();
  ASSERT_TRUE(ValidateSpec(target.model, target.source.tensors));
  auto composed = WithMtp(target.model);
  ASSERT_TRUE(composed) << composed.error();
  const std::array<std::span<const spec::SourceTensor>, 2> tables{target.source.tensors,
                                                                  Sources().mtp.tensors};
  const auto valid = ValidateSpec(*composed, tables);
  ASSERT_TRUE(valid) << valid.error();
  const auto check = [&](const spec::ComponentRef& owner, const spec::ComponentRef& borrower,
                         std::string_view role) {
    std::vector<spec::WeightBinding> expected, actual;
    for (auto binding : owner.weights) {
      if (binding.role != role) continue;
      binding.stage = target.model.stages.front().name;
      expected.push_back(std::move(binding));
    }
    for (const auto& binding : borrower.weights)
      if (binding.role == role) actual.push_back(binding);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(actual.size(), 3U);
  };
  check(*target.model.stages.front().embedding, *composed->stages.back().embedding, "table");
  check(*target.model.stages.front().heads.output, *composed->stages.back().heads.output, "weight");
  // Complete role borrowing must not hide a missing physical source part.
  auto incomplete = target.source;
  std::erase_if(incomplete.tensors, [](const spec::SourceTensor& tensor) {
    return tensor.name == "token_embd.weight_bias";
  });
  const std::array<std::span<const spec::SourceTensor>, 2> missing{incomplete.tensors,
                                                                   Sources().mtp.tensors};
  EXPECT_FALSE(ValidateSpec(*composed, missing));
  auto bad_geometry = target.source;
  for (auto& tensor : bad_geometry.tensors)
    if (tensor.name.starts_with("token_embd.")) tensor.format.shape.ne[0] /= 2;
  const std::array<std::span<const spec::SourceTensor>, 2> wrong{bad_geometry.tensors,
                                                                 Sources().mtp.tensors};
  EXPECT_FALSE(ValidateSpec(*composed, wrong));
}

TEST(ComponentsQwen38Test, TargetWeightAliasesMustResolveToOneCompleteRole) {
  auto target = fx::NativeMlx();
  // A tied output is another valid component role naming the same physical table.
  auto& head = *target.model.stages.front().heads.output;
  head.weights = target.model.stages.front().embedding->weights;
  for (auto& binding : head.weights) binding.role = "weight";
  spec::Canonicalize(target.model);
  ASSERT_TRUE(ValidateSpec(target.model, target.source.tensors));
  const auto source = fx::MtpSource(fam::Qwen38Flash(), 321);
  auto values = fam::Qwen38MtpValues(fam::Qwen38Flash(), 321);
  ASSERT_TRUE(values);
  const auto compose = [&](const spec::ModelSpec& model) {
    return spec::ComposeDrafter(model, spec::mappings::Qwen38Mapping(),
                                spec::mappings::Qwen38MtpMapping(), source, *values);
  };
  auto composed = compose(target.model);
  ASSERT_TRUE(composed) << composed.error();
  const std::array<std::span<const spec::SourceTensor>, 2> tables{target.source.tensors,
                                                                  source.tensors};
  ASSERT_TRUE(ValidateSpec(*composed, tables));
  EXPECT_EQ(std::ranges::count_if(composed->stages.back().embedding->weights,
                                  [](const auto& binding) { return !binding.stage.empty(); }),
            3);

  auto conflicting = target.model;
  for (auto& binding : conflicting.stages.front().heads.output->weights)
    if (binding.part == format::PartRole::kBlockScales) binding.tensor = "other.scales";
  const auto ambiguous = compose(conflicting);
  ASSERT_FALSE(ambiguous);
  EXPECT_NE(ambiguous.error().find("ambiguous target weight role"), std::string::npos);

  auto absent = target.model;
  spec::EachComponent(absent.stages.front(), [&](spec::ComponentRef& component, const auto&) {
    for (auto& binding : component.weights)
      if (binding.tensor == "token_embd.weight") binding.tensor = "renamed.codes";
  });
  const auto missing = compose(absent);
  ASSERT_FALSE(missing);
  EXPECT_NE(missing.error().find("no target weight role"), std::string::npos);
}

TEST(ComponentsQwen38Test, BorrowedTargetRolesPreserveTheirExternalHolderStage) {
  auto target = fx::NativeMlx();
  auto& main = target.model.stages.front();
  spec::Stage holder{.name = "tables",
                     .role = spec::StageRole::kEncoder,
                     .artifact = 1,
                     .context = main.context,
                     .embedding = main.embedding,
                     .stream = {.width = main.stream.width}};
  for (auto& binding : main.embedding->weights) binding.stage = holder.name;
  target.model.stages.push_back(std::move(holder));
  spec::Canonicalize(target.model);
  auto composed = WithMtp(target.model);
  ASSERT_TRUE(composed) << composed.error();
  const auto& embedding = *composed->stages.back().embedding;
  EXPECT_EQ(std::ranges::count_if(embedding.weights,
                                  [](const auto& binding) { return binding.stage == "tables"; }),
            3);
  const std::array<std::span<const spec::SourceTensor>, 3> tables{
      target.source.tensors, target.source.tensors, Sources().mtp.tensors};
  const auto valid = ValidateSpec(*composed, tables);
  EXPECT_TRUE(valid) << (valid ? "" : valid.error());
}

// A verify's saves on Qwen3.8's real component contracts (the serving
// composition: the target with its replay MTP drafter, as the build makes
// it; and the original MTP mapping) are what its verify writes, byte for
// byte: each row's K, V and indexer cells and the indexer block it
// completes on every attention layer, none of the linear layers' state
// (its commit rebuilds that), and in the drafter's stage only the streams
// the target writes, each row's cell, with the carried tail cell on row 0.
// The reference is the profile's geometry, independent of WritesFor's
// rules (the retired Qwen38VerifySaves' rule, which the legacy runner's
// test compared byte for byte).
TEST(ComponentsQwen38Test, VerifySavesAreTheRealContractsWritesByteForByte) {
  const auto& p = fam::Qwen38Flash();
  auto target = TargetSpec(Sources().modelopt_cutlass, fx::Form::kCutlass);
  ASSERT_TRUE(target) << target.error();
  auto values = fam::Qwen38MtpValues(p, 0);
  ASSERT_TRUE(values);
  const std::uint64_t kv = std::uint64_t{p.head_dim} * p.kv_heads * 2;  // f16 cells
  const std::uint64_t index = std::uint64_t{p.indexer_head_dim} * 4;
  const std::uint64_t block = std::uint64_t{p.indexer_head_dim} * 2;
  const std::uint64_t stream = std::uint64_t{p.hc_width()} * 4;
  const spec::Mapping* drafter_mapping = &spec::mappings::Qwen38MtpMapping();
  auto composed = spec::ComposeDrafter(*target, spec::mappings::Qwen38Mapping(), *drafter_mapping,
                                       Sources().mtp, *values);
  ASSERT_TRUE(composed) << composed.error();
  for (const auto& [context, max_rows] : {std::pair{8192U, 512U}, {4000U, 300U}}) {
    auto t = StageLayout(*composed, 0, context, max_rows);
    auto d = StageLayout(*composed, 1, context, max_rows);
    ASSERT_TRUE(t) << t.error();
    ASSERT_TRUE(d) << d.error();
    // The contracts themselves: what the reference below relies on.
    std::uint32_t attention = 0;
    for (const auto& item : t->items) {
      const auto& c = item.contract;
      if (c.kind == model::StateKind::kRecurrent || c.kind == model::StateKind::kConvolution) {
        EXPECT_TRUE(p.linear(item.layer)) << c.name;
        EXPECT_EQ(c.cells, model::CellRule::kFixed) << c.name;
        EXPECT_EQ(c.rollback, model::Rollback::kCommit) << c.name;
        continue;
      }
      ASSERT_FALSE(p.linear(item.layer)) << item.layer << " " << c.name;
      EXPECT_EQ(c.rollback, model::Rollback::kSnapshot) << c.name;
      if (c.name == "k" || c.name == "v") {
        EXPECT_EQ(c.cell_bytes, kv);
        ++attention;
      } else if (c.name == "indexer_k") {
        EXPECT_EQ(c.cell_bytes, index);
      } else {
        ASSERT_EQ(c.name, "indexer_blocks");
        EXPECT_EQ(c.cell_bytes, block);
        EXPECT_EQ(c.block_ratio, p.indexer_ratio);
      }
    }
    std::uint32_t attention_layers = 0;
    for (std::uint32_t il = 0; il < p.layers; ++il) attention_layers += p.linear(il) ? 0 : 1;
    EXPECT_EQ(attention, 2 * attention_layers);
    const model::StateLayoutDerived::Item* streams = nullptr;
    for (const auto& item : d->items)
      if (item.contract.target_writes) {
        ASSERT_EQ(streams, nullptr) << "one tensor the target writes";
        streams = &item;
      }
    ASSERT_NE(streams, nullptr);
    ASSERT_EQ(streams->contract.kind, model::StateKind::kFeatures);
    ASSERT_EQ(streams->contract.cell_bytes, stream);
    const std::uint64_t carried = streams->contract.row_carry;
    ASSERT_EQ(carried, 1U);
    // Its linear layers' state needs the commit.
    EXPECT_FALSE(model::WritesFor(*t, 0, 4).has_value());
    for (const std::uint32_t past : {0U, 1U, 62U, 63U, 64U, 65U, 127U, 1000U, context - 8}) {
      for (std::uint32_t rows = 1; rows <= 8; ++rows) {
        std::vector<std::vector<model::StateRange>> want_target(rows), want_drafter(rows);
        for (std::uint32_t i = 0; i < rows; ++i) {
          const std::uint64_t position = std::uint64_t{past} + i;
          for (const auto& item : t->items) {
            const auto& c = item.contract;
            if (c.name == "k" || c.name == "v") {
              want_target[i].push_back({.offset = item.offset + (position * kv), .bytes = kv});
            } else if (c.name == "indexer_k") {
              want_target[i].push_back(
                  {.offset = item.offset + (position * index), .bytes = index});
            } else if (c.name == "indexer_blocks" && (position + 1) % p.indexer_ratio == 0) {
              want_target[i].push_back(
                  {.offset = item.offset + ((position / p.indexer_ratio) * block), .bytes = block});
            }
          }
          want_drafter[i].push_back(
              {.offset = streams->offset + ((carried + i) * stream), .bytes = stream});
        }
        want_drafter[0].push_back({.offset = streams->offset, .bytes = carried * stream});
        auto got = model::WritesFor(*t, past, rows, {.commits = true, .drafter = false});
        auto into = model::WritesFor(*d, past, rows, {.commits = false, .drafter = true});
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(into) << into.error();
        // The linear layers' state is the commit's (kCommit): not saved.
        EXPECT_TRUE(got->scratch.empty());
        EXPECT_TRUE(into->scratch.empty());
        ASSERT_EQ(got->rows.size(), rows);
        ASSERT_EQ(into->rows.size(), rows);
        const auto sorted = [](std::vector<model::StateRange> v) {
          std::ranges::sort(v, {}, &model::StateRange::offset);
          return v;
        };
        for (std::uint32_t i = 0; i < rows; ++i) {
          const auto what = std::format("{} verify {}+{} row {} (context {})",
                                        drafter_mapping->stage, past, rows, i, context);
          const auto a = sorted(got->rows[i]), b = sorted(want_target[i]);
          ASSERT_EQ(a.size(), b.size()) << what;
          for (std::size_t k = 0; k < a.size(); ++k) {
            EXPECT_EQ(a[k].offset, b[k].offset) << what;
            EXPECT_EQ(a[k].bytes, b[k].bytes) << what;
          }
          const auto c = sorted(into->rows[i]), e = sorted(want_drafter[i]);
          ASSERT_EQ(c.size(), e.size()) << what << " streams";
          for (std::size_t k = 0; k < c.size(); ++k) {
            EXPECT_EQ(c[k].offset, e[k].offset) << what << " streams";
            EXPECT_EQ(c[k].bytes, e[k].bytes) << what << " streams";
          }
        }
      }
    }
  }
}

// Each layer's component kinds.
std::vector<std::vector<std::string>> Kinds(const spec::Stage& s) {
  std::vector<std::vector<std::string>> out;
  for (const spec::Layer& l : s.layers) {
    auto& kinds = out.emplace_back();
    for (const spec::ComponentRef& c : l.components) kinds.push_back(c.kind);
  }
  return out;
}

TEST(ComponentsQwen38Test, EveryImportsTensorsMakeOneSpecStructure) {
  const auto& p = fam::Qwen38Flash();
  struct Case {
    const spec::Source* source;
    fx::Form form;
  };
  std::optional<std::vector<std::vector<std::string>>> kinds;
  for (const Case& c : {Case{&Sources().modelopt_cutlass, fx::Form::kCutlass},
                        Case{&Sources().modelopt_ggml, fx::Form::kGgmlExperts},
                        Case{&Sources().gguf, fx::Form::kGguf}}) {
    SCOPED_TRACE(static_cast<int>(c.form));
    auto spec = TargetSpec(*c.source, c.form);
    ASSERT_TRUE(spec.has_value()) << spec.error();
    const auto valid = ValidateSpec(*spec, c.source->tensors);
    ASSERT_TRUE(valid.has_value()) << valid.error();
    const spec::Stage& s = spec->stages.front();
    EXPECT_EQ(s.stream.streams, p.hc);
    EXPECT_EQ(s.stream.width, p.width);
    ASSERT_TRUE(s.stream.mixing.has_value());
    ASSERT_EQ(s.side.size(), 1U);
    EXPECT_EQ(s.side[0].layers, std::vector<std::uint32_t>{p.ple_layer});
    ASSERT_EQ(s.layers.size(), p.layers);
    // Every import's folds: (1 + w) norms, A, tiled value heads.
    EXPECT_EQ(s.folds, (std::vector<std::string>{"gdn.value_heads_tiled", "norm.plus_one",
                                                 "ssm.a_neg_exp"}));
    if (!kinds) {
      kinds = Kinds(s);
    } else {
      EXPECT_EQ(Kinds(s), *kinds);
    }
    // The forms: the ModelOpt import's MXFP8 matrices (codes and scales
    // bound), a GGUF's whole.
    const auto& gdn = s.layers[0].components[1];
    ASSERT_EQ(gdn.kind, "attention.gdn");
    const auto qkv_parts = std::ranges::count_if(
        gdn.weights, [](const spec::WeightBinding& w) { return w.role == "qkv"; });
    EXPECT_EQ(qkv_parts, c.form == fx::Form::kGguf ? 1 : 2);
    const auto& qsa = s.layers[3].components[1];
    ASSERT_EQ(qsa.kind, "attention.qsa");
    EXPECT_EQ(std::get<std::string>(qsa.Find("indexer")->value),
              c.form == fx::Form::kGguf ? "split" : "fused");
    const auto& moe = s.layers[0].components[4];
    ASSERT_EQ(moe.kind, "ffn.moe");
    EXPECT_EQ(std::get<bool>(moe.Find("stacked")->value), c.form == fx::Form::kCutlass);
    EXPECT_FALSE(std::get<bool>(moe.Find("projection_scales")->value));
    for (const auto& [param, role] :
         {std::pair{"gate_scale", "gate_scale"}, std::pair{"up_scale", "up_scale"},
          std::pair{"down_scale", "down_scale"}}) {
      const bool expected_scale = c.form != fx::Form::kGguf;
      const auto* scale = moe.Find(param);
      if (expected_scale) {
        ASSERT_NE(scale, nullptr) << param;
        EXPECT_TRUE(std::get<bool>(scale->value)) << param;
      } else {
        EXPECT_EQ(scale, nullptr) << param;
      }
      EXPECT_EQ(std::ranges::count(moe.weights, role, &spec::WeightBinding::role),
                expected_scale ? 1 : 0)
          << role;
    }
  }
  ASSERT_TRUE(kinds.has_value());
  // Layer 1 (the n-gram layer) first reads the side input; a QSA layer every fourth.
  EXPECT_EQ((*kinds)[1].front(), "residual.ple");
  EXPECT_EQ((*kinds)[0], (std::vector<std::string>{"hc.mix", "attention.gdn", "hc.combine",
                                                   "hc.mix", "ffn.moe", "hc.combine"}));
  EXPECT_EQ((*kinds)[3][1], "attention.qsa");
  // Without the importer's folds (a checkpoint read as it is), the spec
  // declares what the checkpoint holds: the zero-centered norms and log A
  // as parameters, the value heads in key-grouped order, which the gated
  // delta rule runs too (F17c).
  spec::Source bare = Sources().modelopt_cutlass;
  bare.folds.clear();
  auto unfolded = TargetSpec(bare, fx::Form::kCutlass);
  ASSERT_TRUE(unfolded.has_value()) << unfolded.error();
  EXPECT_TRUE(unfolded->stages.front().folds.empty());
  EXPECT_TRUE(ValidateSpec(*unfolded, bare.tensors));
}

TEST(ComponentsQwen38Test, TheStageLayoutsHoldTodaysQwenState) {
  const auto& p = fam::Qwen38Flash();
  auto spec = TargetSpec(Sources().modelopt_cutlass, fx::Form::kCutlass);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  auto composed = WithMtp(*spec);
  ASSERT_TRUE(composed.has_value()) << composed.error();
  // Each stage lists its own artifact's folds: the MTP import's are the
  // target's.
  ASSERT_EQ(composed->stages.size(), 2U);
  EXPECT_EQ(composed->stages[0].folds, Folds());
  EXPECT_EQ(composed->stages[1].folds, Folds());
  for (const auto& [context, rows] : {std::pair{8192U, 512U}, {262144U, 2048U}}) {
    auto got = StageLayoutUniform(*composed, 0, context, rows, 256);
    ASSERT_TRUE(got.has_value()) << got.error();
    EXPECT_EQ(got->bytes, fam::Qwen38StateBytes(p, context, rows));
    // The drafter's: its caches and the streams its target writes.
    auto drafter = StageLayoutUniform(*composed, 1, context, rows, 256);
    ASSERT_TRUE(drafter.has_value()) << drafter.error();
    EXPECT_EQ(drafter->bytes, fam::Qwen38MtpStateBytes(p, context, rows));
    const auto streams = std::ranges::find(drafter->items, std::string("streams"),
                                           [](const auto& i) { return i.contract.name; });
    ASSERT_NE(streams, drafter->items.end());
    EXPECT_EQ(streams->cells, rows + 1);
    // Each tensor's cells and 256-byte-padded extent: K, V, the indexer's
    // keys, its block keys and the streams (here the streams first).
    const auto pad = [](std::uint64_t b) { return (b + 255) / 256 * 256; };
    std::multiset<std::pair<std::uint64_t, std::uint64_t>> drafter_mine;
    for (const auto& item : drafter->items) drafter_mine.emplace(item.cells, pad(item.bytes));
    const std::uint64_t cells = (context + 255) / 256 * 256;
    const std::uint64_t blocks = (cells + p.indexer_ratio - 1) / p.indexer_ratio;
    const std::uint64_t kv = std::uint64_t{p.head_dim} * p.kv_heads * cells * 2;
    const std::multiset<std::pair<std::uint64_t, std::uint64_t>> drafter_theirs{
        {cells, pad(kv)},
        {cells, pad(kv)},
        {cells, pad(cells * p.indexer_head_dim * 4)},
        {blocks, pad(blocks * p.indexer_head_dim * 2)},
        {rows + 1, pad(std::uint64_t{rows + 1} * p.hc_width() * 4)}};
    EXPECT_EQ(drafter_mine, drafter_theirs);
  }
}

TEST(ComponentsQwen38Test, TheTargetWritesItsDraftersStreamsEveryRow) {
  auto target = TargetSpec(Sources().modelopt_cutlass, fx::Form::kCutlass);
  ASSERT_TRUE(target.has_value()) << target.error();
  auto spec = WithMtp(*target);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const std::array<std::span<const BoundTensor>, 2> artifacts{Sources().modelopt_cutlass.tensors,
                                                              Sources().mtp.tensors};
  const auto valid = ValidateSpec(*spec, artifacts);
  ASSERT_TRUE(valid.has_value()) << valid.error();
  // The target's tap: its last layer's streams.
  ASSERT_EQ(spec->stages[0].taps.size(), 1U);
  EXPECT_EQ(spec->stages[0].taps[0].point, spec::TapPoint::kStreams);
  EXPECT_EQ(spec->stages[0].taps[0].layer, fam::Qwen38Flash().layers - 1);
  const auto t_layout = StageLayout(*spec, 0, 8192, 64);
  const auto d_layout = StageLayout(*spec, 1, 8192, 64);
  ASSERT_TRUE(t_layout.has_value() && d_layout.has_value());
  const std::array<const model::StateLayoutDerived*, 2> layouts{&*t_layout, &*d_layout};
  const Bindings target_bindings{.tensors = Sources().modelopt_cutlass.tensors,
                                 .state = &*t_layout,
                                 .stages = layouts,
                                 .artifacts = artifacts};
  const auto streams_stores = [](const StepGraph& step) {
    std::size_t n = 0;
    for (const StepState& st : step.state) n += st.tap && st.written ? 1 : 0;
    return n;
  };
  for (const auto& [shape, outputs] :
       {std::pair{planner::StepShape{.segments = {Seg(0, 7, 0, 256, 1), Seg(2, 3, 40, 256, 1)}},
                  true},
        std::pair{planner::StepShape{.segments = {Seg(0, 16, 0, 256, 0)}}, false}}) {
    auto step = BuildStep(*spec, 0, shape, target_bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
    auto indexed_policy = BuildStep(*spec, 0, shape, target_bindings, {.rounded_index_mask = true});
    ASSERT_TRUE(indexed_policy) << indexed_policy.error();
    EXPECT_EQ(indexed_policy->graph.Digest(), step->graph.Digest());
    // Every owner's rows at their cells (the rows before the chunk first).
    EXPECT_EQ(streams_stores(*step), shape.segments.size());
    EXPECT_EQ(step->logits.valid(), outputs);
    for (const StepInput& in : step->inputs) {
      if (in.kind != InputKind::kStoreCells || !in.cells.per_row) continue;
      const auto cells = InputValues(in, shape, {});
      ASSERT_TRUE(cells.has_value());
      EXPECT_EQ(cells->front(), 1);
      EXPECT_EQ(cells->size(), shape.segments.at(in.segment).rows);
    }
    EXPECT_EQ(Count(step->graph, ir::Op::kGatedDeltaNet), 36U * shape.segments.size());
    // (State-only, the last layer runs whole: its streams are tapped.)
    EXPECT_EQ(Count(step->graph, ir::Op::kAttention), 12U * shape.segments.size());
    // The n-gram rows: one input of 16 a row.
    const auto side = std::ranges::count_if(
        step->inputs, [](const StepInput& in) { return in.kind == InputKind::kSideRows; });
    EXPECT_EQ(side, 1);
  }
  // The drafter's pass: its token's row beside a feature, its own layer, the
  // head's mix returning its streams as the next feature.
  const Bindings drafter_bindings{.tensors = Sources().mtp.tensors,
                                  .state = &*d_layout,
                                  .stages = layouts,
                                  .artifacts = artifacts};
  const planner::StepShape pass{
      .stage = 1, .phase = planner::Phase::kDraft, .segments = {Seg(0, 3, 40, 256, 1, true)}};
  auto draft = BuildStep(*spec, 1, pass, drafter_bindings);
  ASSERT_TRUE(draft.has_value()) << draft.error();
  ASSERT_TRUE(draft->features.valid());
  EXPECT_EQ(draft->graph.tensor(draft->features).ne(0), fam::Qwen38Flash().hc_width());
  ASSERT_TRUE(draft->greedy.valid());
  // It never writes its own streams tap (its target does).
  for (const StepState& st : draft->state) {
    if (st.ref.tensor == 0) EXPECT_FALSE(st.written);
  }
  // A drafter's state-only catch-up pass writes its caches only: K, V,
  // the indexer's keys and its blocks' pooled keys.
  auto catch_up =
      BuildStep(*spec, 1, {.stage = 1, .segments = {Seg(0, 2, 40, 256, 0)}}, drafter_bindings);
  ASSERT_TRUE(catch_up.has_value()) << catch_up.error();
  EXPECT_EQ(Count(catch_up->graph, ir::Op::kCacheStore), 4U);
}

// A target whose drafter reads its final norm's output of every row (the
// dense Qwen3.5/3.6 MTP drafter, qwen35-mtp): every step of the target, a
// headless prompt chunk included, runs its final norm over every row and
// writes it to the drafter's per-row tap; nothing narrows the rows first; a
// stage without a final norm is refused. A tiny synthesized pair (one
// full-attention layer, width 64, F32 tensors).
TEST(ComponentsQwen38Test, TheTargetWritesItsMtpDraftersFinalNormEveryRow) {
  constexpr std::uint64_t kW = 64, kFf = 96, kVocab = 40;
  const auto add = [](spec::Source& source, std::string name, std::vector<std::uint64_t> ne) {
    source.tensors.push_back(
        {.name = std::move(name),
         .format = ne.size() == 1 ? Vector(ne[0]) : Matrix(Encoding::kF32, ne[0], ne[1]),
         .part = format::PartRole::kData,
         .experts = false});
  };
  const auto block = [&](spec::Source& source) {
    add(source, "blk.0.attn_norm.weight", {kW});
    add(source, "blk.0.attn_q.weight", {kW, 2 * 2 * 32});
    add(source, "blk.0.attn_k.weight", {kW, 32});
    add(source, "blk.0.attn_v.weight", {kW, 32});
    add(source, "blk.0.attn_q_norm.weight", {32});
    add(source, "blk.0.attn_k_norm.weight", {32});
    add(source, "blk.0.attn_output.weight", {2 * 32, kW});
    add(source, "blk.0.ffn_norm.weight", {kW});
    add(source, "blk.0.ffn_gate.weight", {kW, kFf});
    add(source, "blk.0.ffn_up.weight", {kW, kFf});
    add(source, "blk.0.ffn_down.weight", {kFf, kW});
  };
  std::vector<spec::SourceValue> values{
      {"qwen35.context_length", std::int64_t{4096}},
      {"qwen35.embedding_length", std::int64_t{kW}},
      {"qwen35.feed_forward_length", std::int64_t{kFf}},
      {"qwen35.full_attention_interval", std::int64_t{1}},
      {"qwen35.attention.layer_norm_rms_epsilon", 1e-6},
      {"qwen35.attention.head_count", std::int64_t{2}},
      {"qwen35.attention.head_count_kv", std::int64_t{1}},
      {"qwen35.attention.key_length", std::int64_t{32}},
      {"qwen35.attention.value_length", std::int64_t{32}},
      {"qwen35.rope.dimension_count", std::int64_t{16}},
      {"qwen35.rope.freq_base", 10000000.0},
  };
  spec::Source target_source{.architecture = "qwen35", .container = "gguf"};
  add(target_source, "token_embd.weight", {kW, kVocab});
  add(target_source, "output_norm.weight", {kW});
  add(target_source, "output.weight", {kW, kVocab});
  block(target_source);
  std::vector<spec::SourceValue> target_values = values;
  target_values.push_back({"qwen35.block_count", std::int64_t{1}});
  auto target = spec::Synthesize(spec::mappings::Qwen35Mapping(), target_source, target_values);
  ASSERT_TRUE(target) << target.error();
  spec::Source drafter_source{.architecture = "qwen35", .container = "gguf"};
  add(drafter_source, "token_embd.weight", {kW, kVocab});
  add(drafter_source, "nextn.enorm.weight", {kW});
  add(drafter_source, "nextn.hnorm.weight", {kW});
  add(drafter_source, "nextn.eh_proj.weight", {2 * kW, kW});
  block(drafter_source);
  add(drafter_source, "nextn.shared_head_norm.weight", {kW});
  add(drafter_source, "output.weight", {kW, kVocab});
  std::vector<spec::SourceValue> drafter_values = values;
  drafter_values.push_back({"qwen35.block_count", std::int64_t{2}});
  drafter_values.push_back({"qwen35.nextn_predict_layers", std::int64_t{1}});
  auto spec =
      spec::ComposeDrafter(*target, spec::mappings::Qwen35Mapping(),
                           spec::mappings::Qwen35MtpMapping(), drafter_source, drafter_values);
  ASSERT_TRUE(spec) << spec.error();
  const std::array<std::span<const BoundTensor>, 2> artifacts{target_source.tensors,
                                                              drafter_source.tensors};
  const auto valid = ValidateSpec(*spec, artifacts);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(spec->stages[0].taps.size(), 1U);
  EXPECT_EQ(spec->stages[0].taps[0].point, spec::TapPoint::kPostFinalNorm);
  const auto t_layout = StageLayout(*spec, 0, 4096, 64);
  const auto d_layout = StageLayout(*spec, 1, 4096, 64);
  ASSERT_TRUE(t_layout && d_layout);
  const std::array<const model::StateLayoutDerived*, 2> layouts{&*t_layout, &*d_layout};
  const Bindings bindings{.tensors = target_source.tensors,
                          .state = &*t_layout,
                          .stages = layouts,
                          .artifacts = artifacts};
  // The tap's stores: of the full width, one row a step row.
  const auto tap_rows = [&](const StepGraph& step) {
    std::vector<std::uint64_t> rows;
    for (const auto& node : step.graph.nodes()) {
      if (node.key.op != ir::Op::kCacheStore) continue;
      for (std::uint8_t i = 0; i < node.nsrc; ++i) {
        const auto& t = step.graph.tensor(node.src[i]);
        if (t.role == ir::Role::kActivation && t.ne(0) == kW) rows.push_back(t.ne(1));
      }
    }
    return rows;
  };
  for (const auto outputs : {0U, 1U}) {
    SCOPED_TRACE(outputs);
    const planner::StepShape shape{.phase = planner::Phase::kPrefill,
                                   .segments = {Seg(0, 16, 0, 256, outputs)}};
    auto step = BuildStep(*spec, 0, shape, bindings, {.narrow = true});
    ASSERT_TRUE(step) << step.error();
    EXPECT_EQ(step->logits.valid(), outputs != 0);
    // Every row's feature, headless or not: the final norm over all 16 rows
    // (no narrowing to the output row before it), at the rows' cells.
    EXPECT_EQ(tap_rows(*step), std::vector<std::uint64_t>{16});
    const auto taps = std::ranges::count_if(
        step->state, [](const StepState& st) { return st.tap && st.written; });
    EXPECT_EQ(taps, 1);
    for (const StepInput& in : step->inputs) {
      if (in.kind != InputKind::kStoreCells || !in.cells.per_row) continue;
      const auto cells = InputValues(in, shape, {});
      ASSERT_TRUE(cells);
      EXPECT_EQ(cells->size(), 16U);
    }
  }
  // Without the drafter, the same target narrows a head step to its output
  // row before the final norm (the tap is what keeps every row).
  const std::array<std::span<const BoundTensor>, 1> alone{target_source.tensors};
  const auto alone_layout = StageLayout(*target, 0, 4096, 64);
  ASSERT_TRUE(alone_layout);
  const std::array<const model::StateLayoutDerived*, 1> alone_layouts{&*alone_layout};
  auto narrowed = BuildStep(
      *target, 0, {.phase = planner::Phase::kPrefill, .segments = {Seg(0, 16, 0, 256, 1)}},
      {.tensors = target_source.tensors,
       .state = &*alone_layout,
       .stages = alone_layouts,
       .artifacts = alone},
      {.narrow = true});
  ASSERT_TRUE(narrowed) << narrowed.error();
  // The rows the final norm normalizes: its stage-width RMS norm, the last.
  const auto final_norm_rows = [&](const StepGraph& step) {
    std::uint64_t rows = 0;
    for (const auto& node : step.graph.nodes())
      if (node.key.op == ir::Op::kRmsNorm && step.graph.tensor(node.out[0]).ne(0) == kW)
        rows = step.graph.tensor(node.out[0]).ne(1);
    return rows;
  };
  EXPECT_EQ(final_norm_rows(*narrowed), 1U);
  auto composed =
      BuildStep(*spec, 0, {.phase = planner::Phase::kPrefill, .segments = {Seg(0, 16, 0, 256, 1)}},
                bindings, {.narrow = true});
  ASSERT_TRUE(composed) << composed.error();
  EXPECT_EQ(final_norm_rows(*composed), 16U);
  // A stage without a final norm has no final norm's tap to write.
  spec::ModelSpec headless = *spec;
  headless.stages[0].heads.final_norm.reset();
  auto refused =
      BuildStep(headless, 0,
                {.phase = planner::Phase::kPrefill, .segments = {Seg(0, 16, 0, 256, 0)}}, bindings);
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("a final norm's tap of a stage without one"), std::string::npos)
      << refused.error();
}

// The DFlash2 injection (attention.dense's Inject fragment, slice P2b) on a
// tiny synthesized pair: a six-layer qwen35 target (width 64, F32 tensors)
// composed with a one-layer dflash2 drafter (spec/mappings/drafters.cc's
// GGUF mapping; window 16, so a ring of 16 + 256 cells). A target step of
// two owners (one of 300 rows, more than the ring keeps: the kept-rows
// join; one of 5 after 2) writes each drafter ring cell p mod cells of each
// owner's last kept rows: the K of the injected input (fc of the taps'
// features, enc.output_norm), per-head K norm and NEOX rotation of the whole
// head at p, and the V; compared with that same-author arithmetic over the
// features the step fed fc (a unit test of the fragment's norm, rotation,
// cells and join; the golden test qualifies the drafter).
TEST(ComponentsQwen38Test, ATargetsStepInjectsItsDflash2DraftersRing) {
  constexpr std::uint64_t kW = 64, kFf = 96, kVocab = 40;
  constexpr std::uint64_t kHeads = 2, kKvHeads = 1, kKd = 128, kRank = 8;
  // Dflash2Ring uses Transform::kPlusRoundUp with step 256: round_up(kWindow + 256, 256).
  constexpr std::uint64_t kWindow = 16, kCells = ((kWindow + 256 + 255) / 256) * 256;
  constexpr std::uint32_t kTargetLayers = 6;
  const auto add = [](spec::Source& source, std::string name, std::vector<std::uint64_t> ne) {
    source.tensors.push_back({.name = std::move(name),
                              .format = ne.size() == 1 ? Vector(ne[0])
                                        : ne.size() == 2
                                            ? Matrix(Encoding::kF32, ne[0], ne[1])
                                            : Matrix(Encoding::kF32, ne[0], ne[1], ne[2]),
                              .part = format::PartRole::kData,
                              .experts = false});
  };
  spec::Source target_source{.architecture = "qwen35", .container = "gguf"};
  add(target_source, "token_embd.weight", {kW, kVocab});
  add(target_source, "output_norm.weight", {kW});
  add(target_source, "output.weight", {kW, kVocab});
  for (std::uint32_t l = 0; l < kTargetLayers; ++l) {
    const auto n = [&](std::string_view what) { return std::format("blk.{}.{}", l, what); };
    add(target_source, n("attn_norm.weight"), {kW});
    add(target_source, n("attn_q.weight"), {kW, 2 * 2 * 32});
    add(target_source, n("attn_k.weight"), {kW, 32});
    add(target_source, n("attn_v.weight"), {kW, 32});
    add(target_source, n("attn_q_norm.weight"), {32});
    add(target_source, n("attn_k_norm.weight"), {32});
    add(target_source, n("attn_output.weight"), {2 * 32, kW});
    add(target_source, n("ffn_norm.weight"), {kW});
    add(target_source, n("ffn_gate.weight"), {kW, kFf});
    add(target_source, n("ffn_up.weight"), {kW, kFf});
    add(target_source, n("ffn_down.weight"), {kFf, kW});
  }
  const std::vector<spec::SourceValue> target_values{
      {"qwen35.context_length", std::int64_t{4096}},
      {"qwen35.embedding_length", std::int64_t{kW}},
      {"qwen35.feed_forward_length", std::int64_t{kFf}},
      {"qwen35.full_attention_interval", std::int64_t{1}},
      {"qwen35.attention.layer_norm_rms_epsilon", 1e-6},
      {"qwen35.attention.head_count", std::int64_t{2}},
      {"qwen35.attention.head_count_kv", std::int64_t{1}},
      {"qwen35.attention.key_length", std::int64_t{32}},
      {"qwen35.attention.value_length", std::int64_t{32}},
      {"qwen35.rope.dimension_count", std::int64_t{16}},
      {"qwen35.rope.freq_base", 10000000.0},
      {"qwen35.block_count", std::int64_t{kTargetLayers}},
  };
  auto target = spec::Synthesize(spec::mappings::Qwen35Mapping(), target_source, target_values);
  ASSERT_TRUE(target) << target.error();

  spec::Source drafter_source{.architecture = "dflash", .container = "gguf"};
  add(drafter_source, "fc.weight", {5 * kW, kW});
  add(drafter_source, "enc.output_norm.weight", {kW});
  add(drafter_source, "output_norm.weight", {kW});
  add(drafter_source, "selector_hidden.weight", {kW, kRank});
  add(drafter_source, "selector_predecessor.weight", {kRank, kVocab});
  add(drafter_source, "selector_successor.weight", {kRank, kVocab});
  const std::uint64_t conv_coefficients = (kW / 16) * 2 * 2;
  add(drafter_source, "blk.0.attn_norm.weight", {kW});
  add(drafter_source, "blk.0.attn_q.weight", {kW, kHeads * kKd});
  add(drafter_source, "blk.0.attn_k.weight", {kW, kKvHeads * kKd});
  add(drafter_source, "blk.0.attn_v.weight", {kW, kKvHeads * kKd});
  add(drafter_source, "blk.0.attn_q_norm.weight", {kKd});
  add(drafter_source, "blk.0.attn_k_norm.weight", {kKd});
  add(drafter_source, "blk.0.attn_output.weight", {kHeads * kKd, kW});
  add(drafter_source, "blk.0.attn_conv_base", {kW, 2, 2});
  add(drafter_source, "blk.0.attn_conv_proj.weight", {kW, conv_coefficients});
  add(drafter_source, "blk.0.ffn_norm.weight", {kW});
  add(drafter_source, "blk.0.ffn_gate.weight", {kW, kFf});
  add(drafter_source, "blk.0.ffn_up.weight", {kW, kFf});
  add(drafter_source, "blk.0.ffn_down.weight", {kFf, kW});
  add(drafter_source, "blk.0.ffn_conv_base", {kW, 2, 2});
  add(drafter_source, "blk.0.ffn_conv_proj.weight", {kW, conv_coefficients});
  const std::vector<spec::SourceValue> drafter_values{
      {"dflash.block_count", std::int64_t{1}},
      {"dflash.context_length", std::int64_t{4096}},
      {"dflash.embedding_length", std::int64_t{kW}},
      {"dflash.feed_forward_length", std::int64_t{kFf}},
      {"dflash.attention.head_count", std::int64_t{kHeads}},
      {"dflash.attention.head_count_kv", std::int64_t{kKvHeads}},
      {"dflash.attention.causal", false},
      {"dflash.rope.freq_base", 10000000.0},
      {"dflash.attention.layer_norm_rms_epsilon", 1e-6},
      {"dflash.attention.key_length", std::int64_t{kKd}},
      {"dflash.attention.value_length", std::int64_t{kKd}},
      {"dflash.block_size", std::int64_t{8}},
      {"dflash.conv_kernel_size", std::int64_t{2}},
      {"dflash.conv_group_size", std::int64_t{16}},
      {"dflash.selector_rank", std::int64_t{kRank}},
      {"dflash.selector_top_k", std::int64_t{4}},
      {"dflash.target_layers", std::vector<std::int64_t>{1, 2, 3, 4, 5}},
      {"dflash.attention.sliding_window", std::int64_t{kWindow}},
      {"dflash.attention.sliding_window_pattern", std::vector<std::int64_t>{1}},
      {"dflash.rope.dimension_sections",
       std::vector<std::int64_t>{static_cast<std::int64_t>(kKd / 2), 0, 0, 0}},
      {"tokenizer.ggml.mask_token_id", std::int64_t{kVocab - 1}},
  };
  auto spec =
      spec::ComposeDrafter(*target, spec::mappings::Qwen35Mapping(),
                           spec::mappings::Dflash2GgufMapping(), drafter_source, drafter_values);
  ASSERT_TRUE(spec) << spec.error();
  // The taps join in layer order: a target-layer list out of order, or naming
  // a layer twice, is refused rather than fed to fc's columns as stated.
  for (const auto& layers :
       {std::vector<std::int64_t>{1, 3, 2, 4, 5}, std::vector<std::int64_t>{1, 2, 2, 4, 5}}) {
    auto values = drafter_values;
    const auto at = std::ranges::find(values, std::string_view("dflash.target_layers"),
                                      &spec::SourceValue::key);
    ASSERT_NE(at, values.end());
    at->value = layers;
    auto refused =
        spec::ComposeDrafter(*target, spec::mappings::Qwen35Mapping(),
                             spec::mappings::Dflash2GgufMapping(), drafter_source, values);
    ASSERT_FALSE(refused);
    EXPECT_NE(refused.error().find("does not name ascending distinct layers"), std::string::npos)
        << refused.error();
  }
  const std::array<std::span<const BoundTensor>, 2> artifacts{target_source.tensors,
                                                              drafter_source.tensors};
  const auto valid = ValidateSpec(*spec, artifacts);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(spec->stages.size(), 2U);
  ASSERT_EQ(spec->stages[1].layers.size(), 1U);
  const auto& attention = spec->stages[1].layers[0].components.at(0);
  ASSERT_EQ(attention.kind, "attention.dense");
  ASSERT_NE(attention.Find("cells"), nullptr);
  EXPECT_EQ(std::get<std::int64_t>(attention.Find("cells")->value),
            static_cast<std::int64_t>(kCells));

  const auto t_layout = StageLayout(*spec, 0, 4096, 320);
  const auto d_layout = StageLayout(*spec, 1, 4096, 320);
  ASSERT_TRUE(t_layout && d_layout);
  const std::array<const model::StateLayoutDerived*, 2> layouts{&*t_layout, &*d_layout};
  const Bindings bindings{.tensors = target_source.tensors,
                          .state = &*t_layout,
                          .stages = layouts,
                          .artifacts = artifacts};
  const planner::StepShape shape{.phase = planner::Phase::kPrefill,
                                 .segments = {Seg(0, 300, 0, 512, 1), Seg(1, 5, 2, 512, 2)}};
  auto step = BuildStep(*spec, 0, shape, bindings);
  ASSERT_TRUE(step.has_value()) << step.error();
  auto exec = ref::Executor::Create(step->graph);
  ASSERT_TRUE(exec.has_value()) << exec.error().detail;

  // Every weight random in its (F32) format, its values kept by stage/name.
  std::mt19937 rng(23);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  std::map<std::string, std::vector<float>> weights;
  std::map<ir::TensorId, std::string> leaf_names;
  for (const StepWeight& w : step->weights) {
    const std::string& name = w.parts.front().first;
    const auto& table = artifacts[spec->stages.at(w.ref.stage).artifact];
    const auto found = std::ranges::find(table, name, &BoundTensor::name);
    ASSERT_NE(found, table.end()) << name;
    std::vector<float> v(ir::Elements(found->format.shape));
    const bool norm = name.find("norm") != std::string::npos;
    for (float& x : v) x = norm ? 1.0F + (0.25F * u(rng)) : 0.3F * u(rng);
    ASSERT_EQ(found->format.encoding, Encoding::kF32) << name;
    std::vector<std::byte> bytes(v.size() * sizeof(float));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    const ref::PartView part{.role = format::PartRole::kData, .bytes = bytes};
    ASSERT_TRUE(exec->Bind(w.tensor, std::span(&part, 1))) << name;
    const std::string key = std::format("{}/{}", w.ref.stage, name);
    weights[key] = std::move(v);
    leaf_names[w.tensor] = key;
  }
  for (const StepState& st : step->state) {
    std::vector<float> zeros(ir::Elements(step->graph.tensor(st.tensor).shape()), 0.0F);
    ASSERT_TRUE(exec->BindValues(st.tensor, zeros));
  }
  std::vector<std::int32_t> tokens(shape.rows());
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>((i * 7) % kVocab);
  for (const StepInput& input : step->inputs) {
    auto values = InputValues(input, shape, tokens);
    ASSERT_TRUE(values.has_value()) << values.error();
    ASSERT_TRUE(exec->BindInts(input.tensor, *values));
  }
  auto ran = exec->Run();
  ASSERT_TRUE(ran.has_value()) << ran.error().detail;

  // The features fc reads: the five taps of each owner's kept rows, joined.
  std::optional<ir::TensorId> features;
  for (const ir::Node& n : step->graph.nodes()) {
    if (n.key != ir::Primitive(ir::Op::kMatMul)) continue;
    const auto weight = leaf_names.find(n.src[0]);
    if (weight == leaf_names.end() || weight->second != "1/fc.weight") continue;
    features = n.src[1];
  }
  ASSERT_TRUE(features.has_value()) << "no fc product of the injection";
  const auto x = exec->Values(*features);
  ASSERT_TRUE(x.has_value());
  const std::uint64_t kept0 = std::min<std::uint64_t>(300, kCells);
  ASSERT_EQ(x->size(), 5 * kW * (kept0 + 5));
  std::vector<double> inp = defs::Product(weights.at("1/fc.weight"), 5 * kW, kW,
                                          std::vector<double>(x->begin(), x->end()));
  defs::RmsRows(inp, kW, 1e-6, weights.at("1/enc.output_norm.weight"));
  std::vector<double> k =
      defs::Product(weights.at("1/blk.0.attn_k.weight"), kW, kKvHeads * kKd, inp);
  defs::RmsRows(k, kKd, 1e-6, weights.at("1/blk.0.attn_k_norm.weight"));
  const std::vector<double> v =
      defs::Product(weights.at("1/blk.0.attn_v.weight"), kW, kKvHeads * kKd, inp);
  const ir::RopeParams rope{
      .mode = ir::RopeMode::kNeox, .dims = static_cast<std::uint32_t>(kKd), .base = 10000000.0F};
  std::uint64_t row = 0;
  for (std::size_t s = 0; s < shape.segments.size(); ++s) {
    const planner::Segment& seg = shape.segments[s];
    const std::uint64_t kept = std::min<std::uint64_t>(seg.rows, kCells);
    std::array<std::vector<float>, 2> got;
    std::array<std::vector<double>, 2> want;
    for (std::uint16_t tensor = 0; tensor < 2; ++tensor) {
      const StepState* ring = nullptr;
      for (const StepState& st : step->state)
        if (st.ref.stage == 1 && st.ref.segment == s && st.ref.tensor == tensor) ring = &st;
      ASSERT_NE(ring, nullptr) << s << " " << tensor;
      EXPECT_TRUE(ring->written);
      auto cells = exec->Values(ring->tensor);
      ASSERT_TRUE(cells.has_value());
      ASSERT_EQ(cells->size(), kCells * kKvHeads * kKd);
      for (std::uint64_t i = 0; i < kept; ++i) {
        const std::uint64_t pos = seg.past + seg.rows - kept + i;
        std::vector<double> expected(kKvHeads * kKd);
        const auto& from = tensor == 0 ? k : v;
        for (std::uint64_t j = 0; j < expected.size(); ++j)
          expected[j] = from[((row + i) * kKvHeads * kKd) + j];
        if (tensor == 0)
          defs::RotateHeads(expected, kKvHeads, kKd, rope, static_cast<std::int64_t>(pos));
        const std::uint64_t cell = pos % kCells;
        for (std::uint64_t j = 0; j < expected.size(); ++j) {
          want[tensor].push_back(expected[j]);
          got[tensor].push_back((*cells)[(cell * kKvHeads * kKd) + j]);
        }
      }
      EXPECT_LE(Gap(got[tensor], want[tensor]), kF16State)
          << "segment " << s << (tensor == 0 ? " K" : " V");
    }
    row += kept;
  }
}

// ---------------------------------------------------------------- reads

TEST(ComponentsQwen38Test, ReadsReachAnyEarlierStageAndAreRefusedOtherwise) {
  auto target = TargetSpec(Sources().modelopt_cutlass, fx::Form::kCutlass);
  ASSERT_TRUE(target.has_value()) << target.error();
  auto spec = WithMtp(*target);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  // A cascade: a second drafter reading the first's streams after its layer.
  spec::ModelSpec cascade = *spec;
  spec::Stage second = cascade.stages[1];
  second.name = "mtp2";
  second.artifact = 1;
  second.reads = {{.stage = "mtp", .kind = spec::ReadKind::kTap, .name = "streams"}};
  cascade.stages[1].taps = {{.name = "streams", .layer = 0, .point = spec::TapPoint::kStreams}};
  cascade.stages.push_back(second);
  const std::array<std::span<const BoundTensor>, 2> artifacts{Sources().modelopt_cutlass.tensors,
                                                              Sources().mtp.tensors};
  ASSERT_TRUE(spec::Validate(cascade).has_value());
  const auto valid = ValidateSpec(cascade, artifacts);
  ASSERT_TRUE(valid.has_value()) << valid.error();
  // The first drafter's step writes the second's streams, every row.
  const auto t = StageLayout(cascade, 0, 4096, 16);
  const auto d1 = StageLayout(cascade, 1, 4096, 16);
  const auto d2 = StageLayout(cascade, 2, 4096, 16);
  ASSERT_TRUE(t && d1 && d2);
  const std::array<const model::StateLayoutDerived*, 3> layouts{&*t, &*d1, &*d2};
  auto step = BuildStep(
      cascade, 1, {.stage = 1, .segments = {Seg(0, 2, 40, 256, 1)}},
      {.tensors = Sources().mtp.tensors, .state = &*d1, .stages = layouts, .artifacts = artifacts});
  ASSERT_TRUE(step.has_value()) << step.error();
  const auto taps = std::ranges::count_if(
      step->state, [](const StepState& st) { return st.tap && st.written && st.ref.stage == 2; });
  EXPECT_EQ(taps, 1);
  // Refused: reading a later stage; one name of two stages; a tap of
  // another width.
  spec::ModelSpec later = cascade;
  later.stages[1].reads.push_back(
      {.stage = "mtp2", .kind = spec::ReadKind::kTap, .name = "streams"});
  std::ranges::sort(later.stages[1].reads, {},
                    [](const spec::Read& r) { return std::tuple(r.stage, r.kind, r.name); });
  later.stages[2].taps = {{.name = "streams", .layer = 0, .point = spec::TapPoint::kStreams}};
  EXPECT_FALSE(ValidateSpec(later, artifacts));
  spec::ModelSpec twice = cascade;
  twice.stages[2].reads.push_back(
      {.stage = "target", .kind = spec::ReadKind::kTap, .name = "streams"});
  std::ranges::sort(twice.stages[2].reads, {},
                    [](const spec::Read& r) { return std::tuple(r.stage, r.kind, r.name); });
  EXPECT_FALSE(ValidateSpec(twice, artifacts));
  spec::ModelSpec narrow = *spec;
  narrow.stages[0].taps[0].point = spec::TapPoint::kLayerOut;
  EXPECT_FALSE(ValidateSpec(narrow, artifacts));
}

}  // namespace
}  // namespace llmp::components

namespace llmp::components {
namespace {

std::vector<ParameterCase> ZeroCenteredCases() {
  auto cases = ParameterCases();
  std::erase_if(cases, [](const auto& c) { return c.component.kind == "attention.gdn"; });
  for (auto& c : cases) {
    if (c.component.kind == "residual.ple") c.tiny = {2, 3, 4};
    for (const auto role : c.tiny) c.ranges[role] = {-0.25F, 0.25F};
  }
  auto head = cases.front();
  head.site = Site::kFinalNorm;
  head.component.params.push_back(P("inject", B(false)));
  head.component.params.push_back(P("features", B(true)));
  std::ranges::sort(head.component.params, {}, &Param::name);
  cases.push_back(std::move(head));
  auto split = cases[1];
  split.component = Qsa("split");
  split.formats = QsaFormats(Encoding::kF32);
  cases.push_back(std::move(split));
  return cases;
}
ComponentRef RawNorm(ComponentRef component, bool enabled) {
  component.params.push_back(P("norm_zero_centered", B(enabled)));
  std::ranges::sort(component.params, {}, &Param::name);
  return component;
}

TEST(ComponentsQwen38Test, ZeroCenteredNormsRejectFoldContradictionsAndKeepDefaultGraphs) {
  for (const auto& c : ZeroCenteredCases()) {
    SCOPED_TRACE(c.component.kind);
    EXPECT_FALSE(MakeInstance(RawNorm(c.component, true), c.facts, c.site, 0, 1));
    const auto old = MakeInstance(c.component, c.facts, c.site, 0, 1);
    const auto unchanged = MakeInstance(RawNorm(c.component, false), c.facts, c.site, 0, 1);
    ASSERT_TRUE(old);
    ASSERT_TRUE(unchanged);
    for (const auto& step : RowSteps()) {
      auto a = BuildComponent(*old, step.shape, c.formats, c.cells, c.lone.inputs);
      auto b = BuildComponent(*unchanged, step.shape, c.formats, c.cells, c.lone.inputs);
      ASSERT_TRUE(a) << a.error();
      ASSERT_TRUE(b) << b.error();
      EXPECT_EQ(a->step.graph.Digest(), b->step.graph.Digest());
    }
  }
  auto facts = kHcFacts;
  facts.folds = {};
  EXPECT_FALSE(
      MakeInstance(C("hc.mix", {P("eps", R(1e-6)), P("hc_eps", R(1e-6)), P("mix", N("sinkhorn")),
                                P("iterations", I(2)), P("norm_zero_centered", B(true))}),
                   facts, Site::kLayer, 0, 1));
  // GDN's norm is not zero-centered in the approved raw source. This option
  // is not part of that component contract, rather than being ignored.
  EXPECT_FALSE(MakeInstance(RawNorm(Gdn(), true), kFacts, Site::kLayer, 0, 1));
  auto mtp = C("embedding.mtp", {P("eps", R(1e-6)), P("tap", N("streams"))});
  EXPECT_FALSE(MakeInstance(RawNorm(mtp, true), kHcFacts, Site::kEmbedding, 0, 1));
  EXPECT_TRUE(MakeInstance(RawNorm(mtp, true), facts, Site::kEmbedding, 0, 1));
}

TEST(ComponentsQwen38Test, RawNormsKeepSourceBytesAndOneJoinedOffsetPerRole) {
  for (auto c : ZeroCenteredCases()) {
    SCOPED_TRACE(c.component.kind);
    auto facts = c.facts;
    facts.folds = {};
    const auto in = MakeInstance(RawNorm(c.component, true), facts, c.site, 0, 1);
    ASSERT_TRUE(in) << in.error();
    for (const auto encoding : {Encoding::kBF16, Encoding::kF32}) {
      for (auto role : c.tiny) c.formats[role].encoding = encoding;
      const auto g = BuildComponent(*in, RowSteps()[0].shape, c.formats, c.cells, c.lone.inputs);
      ASSERT_TRUE(g) << g.error();
      if (encoding == Encoding::kBF16) CheckNativeParameters(*g, c.tiny);
      for (const auto role : c.tiny) {
        const auto leaf = g->weights.at(role);
        EXPECT_EQ(g->step.graph.tensor(leaf).format.encoding, encoding);
        std::size_t offsets = 0;
        for (const auto& node : g->step.graph.nodes()) {
          if (node.key != ir::Primitive(ir::Op::kScale)) continue;
          const auto param = node.Params<ir::ScaleParams>();
          if (param.scale != 1.0F || param.bias != 1.0F) continue;
          const auto& producer = g->step.graph.node(g->step.graph.producer(node.src[0]));
          const auto source =
              producer.key == ir::Primitive(ir::Op::kConvert) ? producer.src[0] : node.src[0];
          if (source != leaf) continue;
          ++offsets;
          const auto& value = g->step.graph.tensor(node.out[0]);
          EXPECT_EQ(node.batch, ir::Batch::kJoined);
          EXPECT_EQ(value.format.encoding, Encoding::kF32);
          EXPECT_EQ(value.role, ir::Role::kActivation);
          EXPECT_EQ(value.segment, ir::kJoinedSegment);
          EXPECT_EQ(value.shape(), g->step.graph.tensor(leaf).shape());
          EXPECT_TRUE(std::holds_alternative<std::monostate>(value.binding));
        }
        EXPECT_EQ(offsets, 1U) << role;
      }
    }
  }
}

TEST(ComponentsQwen38Test, RawNormBf16AndF32MatchIndependentReferencesAcrossOwners) {
  for (auto c : ZeroCenteredCases()) {
    SCOPED_TRACE(c.component.kind);
    auto facts = c.facts;
    facts.folds = {};
    const auto in = MakeInstance(RawNorm(c.component, true), facts, c.site, 0, 1);
    ASSERT_TRUE(in) << in.error();
    for (const auto encoding : {Encoding::kBF16, Encoding::kF32}) {
      for (auto role : c.tiny) c.formats[role].encoding = encoding;
      Compare(*in, c.formats, c.cells, RowSteps(), kTolerance,
              c.component.kind == "attention.qsa" ? kF16State : kTolerance, c.lone, c.ranges);
    }
  }
}

TEST(ComponentsQwen38Test, RawNormOffsetRoundsOnceToF32WithoutBf16Roundtrip) {
  auto c = ZeroCenteredCases().front();
  auto facts = c.facts;
  facts.folds = {};
  const auto in = MakeInstance(RawNorm(c.component, true), facts, c.site, 0, 1);
  ASSERT_TRUE(in);
  const std::array samples{-1.0F,   -0.0F,    0.0F,       0x1p-9F,     0x1p-24F,
                           0x1p24F, -0x1p24F, 1.0078125F, -0.99609375F};
  for (const auto encoding : {Encoding::kBF16, Encoding::kF32}) {
    c.formats[0].encoding = encoding;
    auto built = BuildComponent(*in, RowSteps()[0].shape, c.formats, {}, c.lone.inputs);
    ASSERT_TRUE(built) << built.error();
    const auto& graph = built->step.graph;
    auto exec = ref::Executor::Create(graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    for (const auto& node : graph.nodes()) {
      if (node.key != ir::Primitive(ir::Op::kInput) && node.key != ir::Primitive(ir::Op::kWeight))
        continue;
      const auto leaf = node.out[0];
      const auto& tensor = graph.tensor(leaf);
      std::vector<float> values(ir::Elements(tensor.shape()), 0.0F);
      if (leaf == built->weights[0])
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = samples[i % samples.size()];
      ASSERT_TRUE(exec->BindValues(leaf, values));
    }
    ASSERT_TRUE(exec->Run());
    const auto source = exec->Values(built->weights[0]);
    ASSERT_TRUE(source);
    bool found = false;
    for (const auto& node : graph.nodes()) {
      if (node.key != ir::Primitive(ir::Op::kScale)) continue;
      const auto param = node.Params<ir::ScaleParams>();
      if (param.scale != 1.0F || param.bias != 1.0F) continue;
      auto got = exec->Values(node.out[0]);
      ASSERT_TRUE(got);
      ASSERT_EQ(got->size(), source->size());
      for (std::size_t i = 0; i < got->size(); ++i) {
        const float expected = (*source)[i] + 1.0F;
        EXPECT_EQ(std::bit_cast<std::uint32_t>((*got)[i]), std::bit_cast<std::uint32_t>(expected));
      }
      found = true;
    }
    EXPECT_TRUE(found);
  }
}

}  // namespace

namespace {
TEST(ComponentsQwen38Test, ParameterCacheSeparatesRawAndOffsetWithoutAnotherCast) {
  auto facts = kHcFacts;
  facts.folds = {};
  const auto in =
      MakeInstance(RawNorm(ZeroCenteredCases().front().component, true), facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in);
  for (const bool offset_first : {false, true}) {
    ir::Builder b;
    const auto weight =
        b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({4})), {.component = 1, .role = 0});
    StepContext context(
        b, {{.rows = 1, .outputs = 1}, {.slot = 1, .first_row = 1, .rows = 1, .outputs = 1}},
        false);
    Fragment fragment{.b = b, .instance = *in, .step = context, .weight = [&](std::uint16_t role) {
                        EXPECT_EQ(role, 0);
                        return weight;
                      }};
    defs::F32Parameters<1> parameters(fragment);
    b.SetOwner(1);
    const auto first = offset_first ? parameters.Norm(0) : parameters.Get(0);
    const auto second = offset_first ? parameters.Get(0) : parameters.Norm(0);
    EXPECT_EQ(b.segment(), 1);
    EXPECT_NE(first, second);
    const auto plain = parameters.Get(0);
    const auto shifted = parameters.Norm(0);
    EXPECT_EQ(offset_first ? first : second, shifted);
    EXPECT_EQ(offset_first ? second : first, plain);
    b.Output(plain);
    b.Output(shifted);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    EXPECT_EQ(
        std::ranges::count_if(
            graph->nodes(), [](const auto& n) { return n.key == ir::Primitive(ir::Op::kConvert); }),
        1);
    auto exec = ref::Executor::Create(*graph);
    ASSERT_TRUE(exec);
    const std::array raw{-1.0F, 0.0F, 0x1p-9F, 1.0F};
    ASSERT_TRUE(exec->BindValues(weight, raw));
    ASSERT_TRUE(exec->Run());
    const auto a = exec->Values(plain);
    const auto z = exec->Values(shifted);
    ASSERT_TRUE(a);
    ASSERT_TRUE(z);
    EXPECT_EQ(*a, (std::vector<float>{-1.0F, 0.0F, 0x1p-9F, 1.0F}));
    EXPECT_EQ(*z, (std::vector<float>{0.0F, 1.0F, 1.0F + 0x1p-9F, 2.0F}));
  }
}
}  // namespace

// The importer's parameter folds (import/parameter_folds.h) against the
// derivation they replace, forward through each component's step graph on
// the reference executor: for every role that derives a value under its
// instance's flag (WeightRole::derived), the instance with the flag set over
// the role's raw BF16 values computes what the instance whose stage carries
// the fold computes over the folded F32 values (1 + w, or -exp(w), each in
// double and rounded once): the norms bit for bit (their offset is exact),
// A within an ulp of the executor's exp.
namespace {

// One step's every output and state image, with weights `values` (a role's
// values; the format encodes them) and the same inputs for any instance.
std::vector<std::vector<float>> Forward(const Instance& in,
                                        std::span<const format::TensorFormat> formats,
                                        std::span<const std::uint64_t> cells, const Lone& lone,
                                        const std::vector<std::vector<float>>& values) {
  std::vector<std::vector<float>> out;
  const auto shape = RowSteps()[0].shape;
  auto graph = BuildComponent(in, shape, formats, cells, lone.inputs);
  EXPECT_TRUE(graph.has_value()) << (graph ? "" : graph.error());
  if (!graph) return out;
  auto exec = ref::Executor::Create(graph->step.graph);
  EXPECT_TRUE(exec.has_value());
  if (!exec) return out;
  for (std::size_t r = 0; r < values.size(); ++r) {
    const ir::TensorId leaf = r < graph->weights.size() ? graph->weights[r] : ir::TensorId{};
    if (!leaf.valid() || values[r].empty()) continue;
    const auto& f = formats[r];
    const auto parts = format::PartsOf(f);
    EXPECT_TRUE(parts.has_value());
    if (!parts) return out;
    std::vector<std::byte> bytes((*parts)[0].bytes);
    const std::uint64_t matrices = format::Matrices(f);
    const std::size_t per = values[r].size() / matrices;
    for (std::uint64_t m = 0; m < matrices; ++m)
      EXPECT_TRUE(ref::EncodeRows(f, m, 0, std::span(values[r]).subspan(m * per, per), bytes));
    const ref::PartView part{.role = format::PartRole::kData, .bytes = bytes};
    EXPECT_TRUE(exec->Bind(leaf, std::span(&part, 1)));
  }
  for (const StepState& st : graph->step.state) {
    std::vector<float> zeros(ir::Elements(graph->step.graph.tensor(st.tensor).shape()), 0.0F);
    EXPECT_TRUE(exec->BindValues(st.tensor, zeros));
  }
  std::mt19937 rng(91);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  for (const StepInput& input : graph->step.inputs) {
    const auto elements = ir::Elements(graph->step.graph.tensor(input.tensor).shape());
    switch (input.kind) {
      case InputKind::kStream:
      case InputKind::kResidual:
      case InputKind::kCarry:
      case InputKind::kSide:
      case InputKind::kFeatures: {
        std::vector<float> f(elements);
        for (float& x : f) x = u(rng);
        EXPECT_TRUE(exec->BindValues(input.tensor, f));
        continue;
      }
      case InputKind::kSideRows: {
        EXPECT_NE(lone.table_rows, 0U);
        if (lone.table_rows == 0) return out;
        std::vector<std::int64_t> rows(elements);
        for (auto& r : rows) r = static_cast<std::int64_t>(rng() % lone.table_rows);
        EXPECT_TRUE(exec->BindInts(input.tensor, rows));
        continue;
      }
      default:
        break;
    }
    auto ints = InputValues(input, shape, RowSteps()[0].tokens);
    EXPECT_TRUE(ints.has_value()) << (ints ? "" : ints.error());
    if (!ints) return out;
    EXPECT_TRUE(exec->BindInts(input.tensor, *ints));
  }
  const auto ran = exec->Run();
  EXPECT_TRUE(ran.has_value()) << (ran ? "" : ran.error().detail);
  if (!ran) return out;
  for (const ir::TensorId t : graph->step.graph.outputs()) {
    auto v = exec->Values(t);
    EXPECT_TRUE(v.has_value());
    if (v) out.push_back(*v);
  }
  for (const StepState& st : graph->step.state) {
    auto v = exec->Values(st.tensor);
    EXPECT_TRUE(v.has_value());
    if (v) out.push_back(*v);
  }
  return out;
}

struct FoldCase {
  ParameterCase c;
  ComponentRef raw;                    // the flag set
  std::vector<std::string> raw_folds;  // its stage's folds: c's without the one
};
std::vector<std::string> Without(std::span<const std::string> folds, std::string_view fold) {
  std::vector<std::string> out;
  for (const auto& f : folds)
    if (f != fold) out.push_back(f);
  return out;
}

std::vector<FoldCase> FoldCases() {
  std::vector<FoldCase> out;
  for (auto c : ZeroCenteredCases()) {
    auto folds = Without(c.facts.folds, "norm.plus_one");
    auto raw = RawNorm(c.component, true);
    out.push_back({.c = std::move(c), .raw = std::move(raw), .raw_folds = std::move(folds)});
  }
  for (const auto& c : ParameterCases()) {
    if (c.component.kind != "attention.gdn") continue;
    auto raw = c.component;
    raw.params.push_back(P("a_log", B(true)));
    std::ranges::sort(raw.params, {}, &Param::name);
    out.push_back(
        {.c = c, .raw = std::move(raw), .raw_folds = Without(c.facts.folds, "ssm.a_neg_exp")});
  }
  return out;
}

TEST(ComponentsQwen38Test, FoldedParametersForwardAsTheirRawDerivations) {
  std::size_t roles = 0;
  for (const auto& [c, raw, raw_folds] : FoldCases()) {
    SCOPED_TRACE(c.component.kind);
    StageFacts raw_facts = c.facts;
    raw_facts.folds = raw_folds;
    const auto flagged = MakeInstance(raw, raw_facts, c.site, 0, 1);
    const auto folded = MakeInstance(c.component, c.facts, c.site, 0, 1);
    ASSERT_TRUE(flagged) << flagged.error();
    ASSERT_TRUE(folded) << folded.error();
    const ComponentDef& def = *flagged->def;
    const auto shapes = def.shapes(*flagged);
    ASSERT_TRUE(shapes) << shapes.error();
    // Raw values: a derived role's exactly representable in BF16 (k / 256
    // for a norm's offset, k / 64 for A_log); the others random, shared.
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::vector<std::vector<float>> raw_values(def.roles.size()), fold_values(def.roles.size());
    auto raw_formats = c.formats, fold_formats = c.formats;
    bool a = false;
    for (const RoleShape& r : *shapes) {
      std::vector<float> v(ir::Elements(c.formats[r.role].shape));
      const DerivedValue& derived = def.roles[r.role].derived;
      if (derived.fold.empty()) {
        for (float& x : v)
          x = c.formats[r.role].shape.rank == 1 ? 1.0F + (0.25F * u(rng)) : 0.3F * u(rng);
        raw_values[r.role] = fold_values[r.role] = std::move(v);
        continue;
      }
      ++roles;
      const bool decay = derived.fold == "ssm.a_neg_exp";
      a = a || decay;
      std::vector<float> f(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        const int k = static_cast<int>(rng() % 129) - 64;
        v[i] = static_cast<float>(k) / (decay ? 64.0F : 256.0F);
        const double w = static_cast<double>(v[i]);
        f[i] = static_cast<float>(decay ? -std::exp(w) : w + 1.0);
      }
      raw_formats[r.role].encoding = Encoding::kBF16;
      fold_formats[r.role].encoding = Encoding::kF32;
      raw_values[r.role] = std::move(v);
      fold_values[r.role] = std::move(f);
    }
    const auto want = Forward(*flagged, raw_formats, c.cells, c.lone, raw_values);
    const auto got = Forward(*folded, fold_formats, c.cells, c.lone, fold_values);
    ASSERT_EQ(got.size(), want.size());
    ASSERT_FALSE(got.empty());
    for (std::size_t o = 0; o < got.size(); ++o) {
      ASSERT_EQ(got[o].size(), want[o].size()) << o;
      for (std::size_t i = 0; i < got[o].size(); ++i) {
        if (a) {
          EXPECT_NEAR(got[o][i], want[o][i], 1e-5 * std::max(1.0F, std::fabs(want[o][i])))
              << o << ':' << i;
        } else {
          EXPECT_EQ(std::bit_cast<std::uint32_t>(got[o][i]),
                    std::bit_cast<std::uint32_t>(want[o][i]))
              << o << ':' << i;
        }
      }
    }
  }
  // Every derived role of these components: four QSA norms (twice: fused and
  // split), three n-gram norms, the mix's norm (twice: a block's and the
  // head's), the MTP embedding's two (twice) and A.
  EXPECT_GE(roles, 12U);
}
TEST(ComponentsQwen38Test, MultiOwnerGdnPrefillAndJoinSegmentOutputsMatchReference) {
  const std::array<std::uint64_t, 2> cells{1, 1};
  auto ref = Gdn();
  ref.params.push_back(P("output_gate", N("silu")));
  std::ranges::sort(ref.params, {}, &Param::name);
  auto in = MakeInstance(ref, kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in) << (in ? "" : in.error());
  for (const std::size_t owners : {std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{5},
                                   std::size_t{8}, std::size_t{9}}) {
    SCOPED_TRACE(std::format("owners {}", owners));
    Step step;
    step.shape.segments.reserve(owners);
    for (std::size_t s = 0; s < owners; ++s) {
      step.shape.segments.push_back(
          Seg(static_cast<std::uint8_t>(s), static_cast<std::uint32_t>(2 + (s % 3)), 0, 256, 1));
    }
    const std::vector<Step> steps{std::move(step)};
    Compare(*in, GdnFormats(Encoding::kF32), cells, steps, kTolerance, kTolerance, {}, kGdnRanges);
  }
}

TEST(ComponentsQwen38Test, PromptRowsFollowActualF32MaskGeometry) {
  auto target = TargetSpec(Sources().modelopt_cutlass, fx::Form::kCutlass);
  ASSERT_TRUE(target) << target.error();
  for (const std::uint32_t context : {65535U, 131073U, 262144U}) {
    const auto cells = (std::uint64_t{context} + 255) / 256 * 256;
    const auto expected = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(context, std::numeric_limits<std::int32_t>::max() / (cells * 4)));
    auto rows = StagePrefillRows(*target, 0, context, context);
    ASSERT_TRUE(rows) << rows.error();
    EXPECT_EQ(*rows, expected);
    auto boundary = StagePrefillRows(*target, 0, context, expected + 1);
    ASSERT_TRUE(boundary);
    EXPECT_EQ(*boundary, expected);
    EXPECT_EQ(*StagePrefillRows(*target, 0, context, expected - 1), expected - 1);
  }
  // No selection score exists below the declared indexer budget.
  EXPECT_EQ(*StagePrefillRows(*target, 0, 1024, 1024), 1024U);
  EXPECT_FALSE(StagePrefillRows(*target, 0, 0, 1));
  EXPECT_FALSE(StagePrefillRows(*target, 0, target->stages.front().context + 1, 1));
  EXPECT_FALSE(StagePrefillRows(*target, 1, 16, 1));
}

TEST(ComponentsQwen38Test, QsaAttentionSpeculativeVerifyRollbackMatchesSingleRowDecode) {
  // Verify power-of-2 cell alignment on QSA state contract (both ratio=4 and ratio=512).
  {
    auto in4 = MakeInstance(Qsa("fused"), kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in4.has_value()) << in4.error();
    const model::StateContract st4 = in4->def->state(*in4);
    ASSERT_EQ(st4.tensors.size(), 4U);
    for (const auto& t : st4.tensors) {
      EXPECT_EQ(t.cell_pad, 256U);
      EXPECT_EQ(t.cell_pad & (t.cell_pad - 1U), 0U);
    }
    ComponentRef qsa512 = Qsa("fused");
    for (auto& p : qsa512.params) {
      if (p.name == "ratio") p.value = std::int64_t{512};
    }
    auto in512 = MakeInstance(qsa512, kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in512.has_value()) << in512.error();
    const model::StateContract st512 = in512->def->state(*in512);
    for (const auto& t : st512.tensors) {
      EXPECT_EQ(t.cell_pad, 512U);
      EXPECT_EQ(t.cell_pad & (t.cell_pad - 1U), 0U);
    }
  }

  // Exercise speculative verify (K=7, B=8) + partial rejection + truncate rollback
  // across ratio=4 block boundaries for every starting phase past % 4 in {0, 1, 2, 3}.
  auto in = MakeInstance(Qsa("fused", /*budget=*/8), kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << shapes.error();
  std::mt19937 rng(20261208);
  std::uniform_real_distribution<float> dist(-0.25F, 0.25F);
  std::vector<std::vector<float>> weights(in->def->roles.size());
  for (const RoleShape& rs : *shapes) {
    std::uint64_t n = 1;
    for (std::uint8_t d = 0; d < rs.rank; ++d) n *= rs.ne[d];
    weights[rs.role].resize(n);
    const bool norm = in->def->roles[rs.role].f32_read;
    for (float& v : weights[rs.role]) v = norm ? 1.0F + 0.1F * dist(rng) : dist(rng);
  }
  const std::array<std::uint64_t, 4> state_cells{64, 64, 64, 16};
  const auto make_state = [&] {
    std::vector<std::vector<double>> s(4);
    s[0].assign(64 * 64, 0.0);  // k
    s[1].assign(64 * 64, 0.0);  // v
    s[2].assign(64 * 32, 0.0);  // indexer_k
    s[3].assign(16 * 32, 0.0);  // indexer_blocks
    return s;
  };
  constexpr std::uint32_t kTotal = 32;
  std::vector<std::vector<double>> true_rows(kTotal, std::vector<double>(kWidth));
  std::vector<std::vector<double>> bad_rows(8, std::vector<double>(kWidth));
  for (auto& row : true_rows)
    for (double& v : row) v = dist(rng);
  for (auto& row : bad_rows)
    for (double& v : row) v = 2.0 * dist(rng);

  auto run_ref = [&](std::vector<std::vector<double>>& state, std::uint32_t past,
                     std::span<const std::vector<double>> rows_in) {
    RefIO io;
    io.instance = &*in;
    io.weights.resize(weights.size());
    for (std::size_t i = 0; i < weights.size(); ++i) io.weights[i] = weights[i];
    io.segments = {{.rows = static_cast<std::uint32_t>(rows_in.size()),
                    .past = past,
                    .read_cells = 64,
                    .outputs = static_cast<std::uint32_t>(rows_in.size())}};
    io.state_cells.assign(state_cells.begin(), state_cells.end());
    io.state = {state};
    io.stream.reserve(rows_in.size() * kWidth);
    for (const auto& r : rows_in) io.stream.insert(io.stream.end(), r.begin(), r.end());
    auto ok = in->def->reference(io);
    EXPECT_TRUE(ok.has_value()) << (ok ? "" : ok.error());
    state = std::move(io.state[0]);
    return io.stream;
  };

  for (const std::uint32_t start_past : {12U, 13U, 14U, 15U}) {
    for (const std::uint32_t keep : {1U, 2U, 3U, 5U}) {
      SCOPED_TRACE(std::format("start_past={} keep={}", start_past, keep));
      auto ref_state = make_state();
      // Prefill [0..start_past).
      run_ref(ref_state, 0, std::span(true_rows).first(start_past));
      auto spec_state = ref_state;

      // Ground truth: 1-row-at-a-time decode for 12 tokens [start_past..start_past+12).
      std::vector<std::vector<double>> ref_outs;
      for (std::uint32_t i = 0; i < 12; ++i) {
        ref_outs.push_back(
            run_ref(ref_state, start_past + i, std::span(&true_rows[start_past + i], 1)));
      }

      // Speculative verify B=8 (K=7): first `keep` rows match true_rows, remaining 8-keep are bad.
      std::vector<std::vector<double>> verify_batch(8);
      for (std::uint32_t i = 0; i < 8; ++i) {
        verify_batch[i] = i < keep ? true_rows[start_past + i] : bad_rows[i];
      }
      const auto verify_out = run_ref(spec_state, start_past, verify_batch);
      for (std::uint32_t i = 0; i < keep; ++i) {
        for (std::uint64_t j = 0; j < kWidth; ++j) {
          EXPECT_NEAR(verify_out[(i * kWidth) + j], ref_outs[i][j], 1e-6)
              << "verify accepted row " << i << " col " << j;
        }
      }
      // Partial rejection (truncate rollback): past advances by `keep`, rejected indexer_k and
      // indexer_blocks remain dirty until overwritten; continue decoding
      // true_rows[start_past+keep..].
      std::uint32_t cur = start_past + keep;
      while (cur < start_past + 12) {
        const std::uint32_t idx = cur - start_past;
        const auto got = run_ref(spec_state, cur, std::span(&true_rows[cur], 1));
        for (std::uint64_t j = 0; j < kWidth; ++j) {
          EXPECT_NEAR(got[j], ref_outs[idx][j], 1e-6)
              << "post-rollback row " << idx << " col " << j;
        }
        ++cur;
      }
      // All completed blocks at start_past + 12 must match exactly.
      const std::uint32_t completed_blocks = (start_past + 12) / 4;
      for (std::uint32_t b = 0; b < completed_blocks; ++b) {
        for (std::uint32_t j = 0; j < 32; ++j) {
          EXPECT_EQ(spec_state[3][(b * 32) + j], ref_state[3][(b * 32) + j])
              << "completed block " << b << " col " << j;
        }
      }
    }
  }
}

TEST(ComponentsQwen38Test, MtpJoinedEmbeddingAndFusedHcInjectMatchReference) {
  // 1. embedding.mtp with joined=true on a 4-stream HC stage (Qwen4 GGUF MTP eh_proj).
  {
    ComponentRef ref =
        C("embedding.mtp", {P("eps", R(1e-6)), P("tap", N("streams")), P("joined", B(true))});
    auto in = MakeInstance(ref, kHcFacts, Site::kEmbedding, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const std::vector<format::TensorFormat> fmts{
        Matrix(Encoding::kF32, kHcWidth, 40),            // table
        Vector(kHcWidth),                                // norm_embd
        Vector(1),                                       // fc_embd (unused)
        Vector(kHcWidth * kStreams),                     // norm_hidden
        Vector(1),                                       // fc_hidden (unused)
        Matrix(Encoding::kF32, 2 * kHcWidth, kHcWidth),  // fc (joined eh_proj)
    };
    const std::array<std::uint64_t, 1> cells{9};
    Compare(*in, fmts, cells, RowSteps(), kTolerance, kTolerance);
  }
  // 2. hc.mix + hc.combine with fused_inject=true (Qwen4 GGUF hc_*_down_inject).
  {
    ComponentRef mix = C("hc.mix", {P("eps", R(1e-6)), P("rank", I(8)), P("inject", B(true)),
                                    P("fused_inject", B(true))});
    auto mix_in = MakeInstance(mix, kHcFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(mix_in.has_value()) << mix_in.error();
    const std::uint64_t hw = kHcWidth * kStreams;
    const std::vector<format::TensorFormat> mix_fmts{
        Vector(hw),
        Matrix(Encoding::kF32, hw, 8 + kStreams),  // fused down + inject
        Matrix(Encoding::kF32, 8, hw),
        Vector(1),
        Vector(1),
        Vector(1),
        Vector(1),
    };
    Compare(*mix_in, mix_fmts, {}, RowSteps(), kTolerance, kTolerance,
            {.inputs = {.residual = true}});

    ComponentRef comb = C("hc.combine", {P("fused_inject", B(true))});
    auto comb_in = MakeInstance(comb, kHcFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(comb_in.has_value()) << comb_in.error();
    const auto comb_shapes = comb_in->def->shapes(*comb_in);
    ASSERT_TRUE(comb_shapes.has_value()) << comb_shapes.error();
    EXPECT_TRUE(comb_shapes->empty());
  }
}

TEST(ComponentsQwen38Test, Dflash2HfComposesOntoQwen4ExpWithLayerMixedTapsAndCausalAttention) {
  auto target = TargetSpec(Sources().modelopt_cutlass, fx::Form::kCutlass);
  ASSERT_TRUE(target) << target.error();
  ASSERT_EQ(target->stages.front().stream.streams, 4U);
  const std::uint64_t w = target->stages.front().stream.width;
  const std::uint64_t vocab = 64;
  constexpr std::uint64_t kKd = 16;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kKv = 1;
  constexpr std::uint64_t kFfn = 32;
  constexpr std::uint64_t kRank = 8;
  constexpr std::uint64_t kWindow = 2048;

  spec::Source drafter_source{.architecture = "qwen3", .container = "safetensors"};
  const auto add_d = [&](std::string name, std::initializer_list<std::uint64_t> ne) {
    drafter_source.tensors.push_back(
        {.name = std::move(name),
         .format = {.encoding = Encoding::kF32, .shape = ir::ShapeOf(ne)}});
  };
  add_d("fc.weight", {5 * w, w});
  add_d("enc.output_norm.weight", {w});
  add_d("blk.0.attn_norm.weight", {w});
  add_d("blk.0.attn_q.weight", {w, kHeads * kKd});
  add_d("blk.0.attn_k.weight", {w, kKv * kKd});
  add_d("blk.0.attn_v.weight", {w, kKv * kKd});
  add_d("blk.0.attn_output.weight", {kHeads * kKd, w});
  add_d("blk.0.attn_q_norm.weight", {kKd});
  add_d("blk.0.attn_k_norm.weight", {kKd});
  add_d("blk.0.attn_conv_base", {2, 2, w});
  add_d("blk.0.attn_conv_proj.weight", {w, 2 * 2 * (w / 16)});
  add_d("blk.0.ffn_norm.weight", {w});
  add_d("blk.0.ffn_gate.weight", {w, kFfn});
  add_d("blk.0.ffn_up.weight", {w, kFfn});
  add_d("blk.0.ffn_down.weight", {kFfn, w});
  add_d("blk.0.ffn_conv_base", {2, 2, w});
  add_d("blk.0.ffn_conv_proj.weight", {w, 2 * 2 * (w / 16)});
  add_d("output_norm.weight", {w});
  add_d("selector_hidden.weight", {w, kRank});
  add_d("selector_predecessor.weight", {kRank, vocab});
  add_d("selector_successor.weight", {kRank, vocab});

  const std::vector<spec::SourceValue> drafter_values{
      {"block_count", std::int64_t{1}},
      {"context_length", std::int64_t{4096}},
      {"embedding_length", static_cast<std::int64_t>(w)},
      {"feed_forward_length", static_cast<std::int64_t>(kFfn)},
      {"attention.layer_norm_rms_epsilon", 1e-6},
      {"attention.head_count", static_cast<std::int64_t>(kHeads)},
      {"attention.head_count_kv", static_cast<std::int64_t>(kKv)},
      {"attention.key_length", static_cast<std::int64_t>(kKd)},
      {"attention.sliding_window", static_cast<std::int64_t>(kWindow)},
      {"rope.freq_base", 10000000.0},
      {"rope.scaling.type", std::string("default")},
      {"attention.causal", true},
      {"use_sliding_window", true},
      {"tie_word_embeddings", false},
      {"attention_bias", false},
      {"hidden_act", std::string("silu")},
      {"layer_types", std::vector<std::int64_t>{1}},
      {"dflash.block_size", std::int64_t{8}},
      {"tokenizer.ggml.mask_token_id", std::int64_t{vocab - 1}},
      {"conv_kernel_size", std::int64_t{2}},
      {"conv_group_size", std::int64_t{16}},
      {"selector_top_k", std::int64_t{16}},
      {"target_layers", std::vector<std::int64_t>{19, 23, 27, 31, 35}},
  };
  const auto& dflash2_hf = spec::mappings::Dflash2HfMapping();
  ASSERT_NE(dflash2_hf.draft, nullptr);
  EXPECT_TRUE(dflash2_hf.draft->SupportsTarget("qwen4exp"));
  EXPECT_TRUE(dflash2_hf.draft->SupportsTarget("qwen35"));
  EXPECT_FALSE(dflash2_hf.draft->SupportsTarget("llama"));

  ASSERT_GE(target->stages.front().layers.size(), 40U);
  auto composed = spec::ComposeDrafter(*target, spec::mappings::Qwen38Mapping(), dflash2_hf,
                                       drafter_source, drafter_values);
  ASSERT_TRUE(composed.has_value()) << composed.error();
  ASSERT_EQ(composed->stages.size(), 2U);
  // All 5 target taps must resolve to TapPoint::kLayerMixed at target_layer_id + 1
  // (the attn_mix collapsed single-width input of the next layer on qwen4exp).
  ASSERT_EQ(composed->stages[0].taps.size(), 5U);
  const std::array<std::uint32_t, 5> want_layers{20, 24, 28, 32, 36};
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(composed->stages[0].taps[i].point, spec::TapPoint::kLayerMixed);
    EXPECT_EQ(composed->stages[0].taps[i].layer, want_layers[i]);
  }
  // Causal DFlash2 must set injected_causal=true and ring cells = window + 256.
  const auto& attn = composed->stages[1].layers[0].components.at(0);
  ASSERT_EQ(attn.kind, "attention.dense");
  ASSERT_NE(attn.Find("injected_causal"), nullptr);
  EXPECT_TRUE(std::get<bool>(attn.Find("injected_causal")->value));
  ASSERT_NE(attn.Find("cells"), nullptr);
  EXPECT_EQ(std::get<std::int64_t>(attn.Find("cells")->value),
            static_cast<std::int64_t>(kWindow + 256));
}

TEST(ComponentsQwen38Test, GgufMtpFoldClosureContainsOnlyNormPlusOne) {
  const auto& mtp = spec::mappings::Qwen38MtpMapping();
  const auto gguf_resolved = spec::ResolveSourceMapping(mtp, "qwen4exp", "gguf");
  ASSERT_TRUE(gguf_resolved) << gguf_resolved.error();
  ASSERT_EQ(gguf_resolved->mapping.folds.size(), 1U);
  EXPECT_EQ(gguf_resolved->mapping.folds[0].fold, "norm.plus_one");
  EXPECT_EQ(gguf_resolved->mapping.folds[0].container, "gguf");
  EXPECT_FALSE(gguf_resolved->mapping.folds[0].imported);

  auto target = TargetSpec(Sources().gguf, fx::Form::kGguf);
  ASSERT_TRUE(target) << target.error();
  auto mtp_values = fam::Qwen38MtpValues(fam::Qwen38Flash(), 0);
  ASSERT_TRUE(mtp_values) << mtp_values.error();
  auto composed = spec::ComposeDrafter(*target, spec::mappings::Qwen38Mapping(), mtp, Sources().mtp,
                                       *mtp_values);
  ASSERT_TRUE(composed) << composed.error();
  auto norm_closure = components::FoldTensors(*composed, 1, "norm.plus_one");
  ASSERT_TRUE(norm_closure) << norm_closure.error();
  EXPECT_FALSE(norm_closure->empty());
  auto ssm_closure = components::FoldTensors(*composed, 1, "ssm.a_neg_exp");
  ASSERT_TRUE(ssm_closure) << ssm_closure.error();
  EXPECT_TRUE(ssm_closure->empty());
  auto gdn_closure = components::FoldTensors(*composed, 1, "gdn.value_heads_tiled");
  ASSERT_TRUE(gdn_closure) << gdn_closure.error();
  EXPECT_TRUE(gdn_closure->empty());
}

TEST(ComponentsQwen38Test, SideNgramHandlesMediaRowsAndStepAcceptsInjectedRows) {
  // side.ngram maps media keys (< -1) to media_token (or EOS when absent),
  // matching llama.cpp's llm_graph_input_ple, and refuses -1.
  const auto make_ngram = [](std::optional<std::int64_t> media_token) {
    std::vector<Param> p{
        P("ngram", I(3)),       P("heads_per_ngram", I(1)),     P("row", I(32)),
        P("eos", I(99)),        P("multipliers", L({3, 5, 7})), P("offsets", L({0, 40})),
        P("vocab", L({40, 40}))};
    if (media_token) p.push_back(P("media_token", I(*media_token)));
    std::ranges::sort(p, {}, &Param::name);
    return MakeInstance(C("side.ngram", std::move(p)), kHcFacts, Site::kSide, 0, 1);
  };
  const auto fallback = make_ngram(std::nullopt);
  ASSERT_TRUE(fallback) << fallback.error();
  EXPECT_TRUE(fallback->def->side_media_rows);
  EXPECT_FALSE(fallback->def->side_reads_stream);
  const auto marked = make_ngram(248056);
  ASSERT_TRUE(marked) << marked.error();

  // History: [text 5, media -2, media -9, text 11, missing -1].
  const std::vector<std::int32_t> history{5, -2, -9, 11, -1};
  const std::vector<std::int32_t> expected_eos{5, 99, 99, 11};
  const std::vector<std::int32_t> expected_img{5, 248056, 248056, 11};
  std::vector<std::int32_t> got(2), want(2);
  for (std::uint32_t pos = 0; pos < 4; ++pos) {
    ASSERT_TRUE(fallback->def->side_rows(*fallback, history, pos, got));
    ASSERT_TRUE(fallback->def->side_rows(*fallback, expected_eos, pos, want));
    EXPECT_EQ(got, want) << "fallback pos=" << pos;
    ASSERT_TRUE(marked->def->side_rows(*marked, history, pos, got));
    ASSERT_TRUE(marked->def->side_rows(*marked, expected_img, pos, want));
    EXPECT_EQ(got, want) << "media_token pos=" << pos;
  }
  EXPECT_FALSE(fallback->def->side_rows(*fallback, history, 4, got));  // -1: no token
  EXPECT_FALSE(fallback->def->side_rows(*fallback, history, 5, got));  // past history

  // BuildStep accepts injected media rows (embeds=true) on a Qwen4 stage
  // with side.ngram + residual.hc mixing.
  auto spec = TargetSpec(Sources().gguf, fx::Form::kGguf);
  ASSERT_TRUE(spec) << spec.error();
  auto layout = StageLayout(*spec, 0, 64, 8);
  ASSERT_TRUE(layout) << layout.error();
  const std::array<std::span<const BoundTensor>, 1> artifacts{Sources().gguf.tensors};
  planner::Segment seg = Seg(0, 4, 0, 64, 1);
  seg.embeds = true;
  const planner::StepShape shape{.segments = {seg}};
  const Bindings bindings{
      .tensors = Sources().gguf.tensors, .state = &*layout, .artifacts = artifacts};
  auto step = BuildStep(*spec, 0, shape, bindings);
  ASSERT_TRUE(step) << step.error();
  EXPECT_TRUE(std::ranges::any_of(
      step->inputs, [](const StepInput& in) { return in.kind == InputKind::kEmbeds; }));
  EXPECT_TRUE(std::ranges::any_of(
      step->inputs, [](const StepInput& in) { return in.kind == InputKind::kSideRows; }));
}

TEST(ComponentsQwen38Test, QsaNonPowerOfTwoRatioFinalPrefill) {
  auto spec = TargetSpec(Sources().gguf, fx::Form::kGguf);
  ASSERT_TRUE(spec) << spec.error();
  bool patched = false;
  for (auto& layer : spec->stages[0].layers) {
    for (auto& comp : layer.components) {
      if (comp.kind == "attention.qsa") {
        for (auto& p : comp.params) {
          if (p.name == "ratio") p.value = I(384);
          if (p.name == "budget") p.value = I(256);
        }
        patched = true;
      }
    }
  }
  ASSERT_TRUE(patched);
  const std::array<std::span<const BoundTensor>, 1> artifacts{Sources().gguf.tensors};
  for (const std::uint32_t context : {750U, 1000U}) {
    SCOPED_TRACE(std::format("context={}", context));
    auto layout = StageLayout(*spec, 0, context, context);
    ASSERT_TRUE(layout) << layout.error();
    const planner::StepShape shape{.segments = {Seg(0, context, 0, context, 1)}};
    const Bindings bindings{
        .tensors = Sources().gguf.tensors, .state = &*layout, .artifacts = artifacts};
    auto step = BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step) << step.error();
  }
}

TEST(ComponentsQwen38Test, QsaDensePrefillPadsNon32AlignedMasksTo32Rows) {
  auto spec = TargetSpec(Sources().gguf, fx::Form::kGguf);
  ASSERT_TRUE(spec) << spec.error();
  const std::array<std::span<const BoundTensor>, 1> artifacts{Sources().gguf.tensors};
  for (const std::uint32_t rows : {1030U, 1040U}) {
    SCOPED_TRACE(std::format("rows={}", rows));
    auto layout = StageLayout(*spec, 0, 2048, rows);
    ASSERT_TRUE(layout) << layout.error();
    const planner::StepShape shape{.segments = {Seg(0, rows, 0, 1280, 1)}};
    const Bindings bindings{
        .tensors = Sources().gguf.tensors, .state = &*layout, .artifacts = artifacts};
    auto step = BuildStep(*spec, 0, shape, bindings);
    ASSERT_TRUE(step) << step.error();
    std::size_t attn_nodes = 0;
    for (const ir::Node& n : step->graph.nodes()) {
      if (n.key != ir::Primitive(ir::Op::kAttention)) continue;
      ++attn_nodes;
      ASSERT_TRUE(n.source(3).valid());
      EXPECT_EQ(step->graph.tensor(n.source(3)).ne(1), 1056U);
    }
    EXPECT_GT(attn_nodes, 0U);
  }
}

}  // namespace

}  // namespace llmp::components
