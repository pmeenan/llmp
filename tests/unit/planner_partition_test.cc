// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Partitioning (planner/partition.h): a small Gemma-like spec's steps and a
// test-only routed-expert component, partitioned by tensor, pipeline and
// expert parallelism and mixes of them over three to eight simulated devices
// (the reference executor's RunDevices), give the unpartitioned graph's
// logits, greedy tokens and state; the partitions' collectives carry what
// the traffic model counts; Assign's choices for described topologies (one
// device when it fits, the fewest pipeline stages on uniform links, tensor
// parallelism inside fast-linked pairs and a pipeline across the slow link,
// expert parallelism for routed experts, the two Sparks' link) match the
// optima derived by hand and, on random topologies with twins, a
// brute-force enumeration; infeasible memory and a search past its bound
// are refused. Attention whose mask or ALiBi cannot follow a head split
// runs whole and still agrees.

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
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/moe.h"
#include "components/step.h"
#include "families/gemma.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/reference/exec.h"
#include "planner/cell_placement.h"
#include "planner/local_step.h"
#include "planner/partition.h"
#include "planner/step_shape.h"
#include "spec/mapping.h"
#include "spec/mappings/gemma2.h"
#include "spec/spec.h"
#include "spec_fixtures.h"

namespace llmp::planner {
namespace {

namespace ref = llmp::kernels::reference;
namespace fam = llmp::test_support::families;
using components::BoundTensor;
using components::SplitKind;
using format::Encoding;
using spec::ComponentRef;
using spec::Param;
using spec::ParamValue;

// ----------------------------------------------------------- a tiny Gemma

constexpr std::uint64_t kWidth = 32;
constexpr std::uint64_t kHeads = 24;
constexpr std::uint64_t kKvHeads = 12;  // GQA: two query heads a KV head
constexpr std::uint64_t kDim = 4;
constexpr std::uint64_t kHidden = 48;
constexpr std::uint64_t kVocab = 48;
constexpr std::uint32_t kLayers = 6;
constexpr std::uint32_t kContext = 64;
constexpr std::uint32_t kMaxRows = 8;
constexpr std::uint32_t kRead = 256;

Param P(std::string name, ParamValue v) { return {.name = std::move(name), .value = std::move(v)}; }
template <typename T>
ParamValue I(T v) {
  return ParamValue(static_cast<std::int64_t>(v));
}
ParamValue R(double v) { return ParamValue(v); }
ParamValue N(std::string v) { return ParamValue(std::move(v)); }

ComponentRef C(std::string kind, std::vector<Param> params,
               std::vector<std::pair<std::string, std::string>> weights) {
  ComponentRef c{.kind = std::move(kind), .version = 1, .params = std::move(params), .weights = {}};
  for (auto& [role, tensor] : weights) {
    c.weights.push_back({.role = role, .tensor = tensor, .part = format::PartRole::kData});
  }
  return c;
}

format::TensorFormat Format(Encoding e, std::initializer_list<std::uint64_t> ne) {
  format::TensorFormat f = ir::Dense(e, ir::ShapeOf(ne));
  if (format::Info(e).quantized) f.layout = format::Layout::kGgmlBlocks;
  return f;
}

struct Tiny {
  spec::ModelSpec spec{};
  std::vector<BoundTensor> tensors{};
};

// Six Gemma 2-like layers (sliding and global, sandwich norms, Q and K
// norms, softcaps), F32 weights unless the feed-forward blocks' encoding is
// given; the head tied to the embedding or its own.
Tiny TinyGemma(bool tied, Encoding ffn = Encoding::kF32, std::uint64_t hidden = kHidden,
               std::uint64_t dim = kDim, Encoding kv = Encoding::kF16) {
  Tiny t;
  const auto bind = [&](std::string name, std::initializer_list<std::uint64_t> ne,
                        Encoding e = Encoding::kF32) {
    t.tensors.push_back({.name = name, .format = Format(e, ne)});
    return name;
  };
  spec::Stage s{
      .name = "target", .role = spec::StageRole::kTarget, .artifact = 0, .context = kContext};
  s.embedding = C("embedding.token", {P("scale", R(2.0))},
                  {{"table", bind("token_embd.weight", {kWidth, kVocab})}});
  s.stream = {.streams = 1, .width = kWidth, .mixing = std::nullopt};
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    const std::string p = std::format("blk.{}.", l);
    spec::Layer layer;
    layer.components.push_back(
        C("attention.dense",
          {P("placement", N("sandwich")), P("eps", R(1e-6)), P("heads", I(kHeads)),
           P("kv_heads", I(kKvHeads)), P("key_dim", I(dim)), P("value_dim", I(dim)),
           P("scale", R(0.5)), P("softcap", R(kv == Encoding::kQ8_0 ? 0.0 : 30.0)),
           P("kv_encoding", N(kv == Encoding::kQ8_0 ? "q8_0" : "f16")),
           P("window", I(l % 2 == 0 ? 4 : 0)), P("rotation", N("neox")), P("rope_dims", I(dim)),
           P("rope_base", R(10000.0)), P("rope_scale", R(1.0)), P("qk_norm", ParamValue(true))},
          {{"norm", bind(p + "attn_norm.weight", {kWidth})},
           {"q", bind(p + "attn_q.weight", {kWidth, kHeads * dim})},
           {"k", bind(p + "attn_k.weight", {kWidth, kKvHeads * dim})},
           {"v", bind(p + "attn_v.weight", {kWidth, kKvHeads * dim})},
           {"output", bind(p + "attn_output.weight", {kHeads * dim, kWidth})},
           {"post_norm", bind(p + "post_attention_norm.weight", {kWidth})},
           {"q_norm", bind(p + "attn_q_norm.weight", {dim})},
           {"k_norm", bind(p + "attn_k_norm.weight", {dim})}}));
    layer.components.push_back(
        C("ffn.glu",
          {P("placement", N("sandwich")), P("eps", R(1e-6)), P("activation", N("gelu_tanh")),
           P("hidden", I(static_cast<std::int64_t>(hidden)))},
          {{"norm", bind(p + "ffn_norm.weight", {kWidth})},
           {"gate", bind(p + "ffn_gate.weight", {kWidth, hidden}, ffn)},
           {"up", bind(p + "ffn_up.weight", {kWidth, hidden}, ffn)},
           {"down", bind(p + "ffn_down.weight", {hidden, kWidth}, ffn)},
           {"post_norm", bind(p + "post_ffw_norm.weight", {kWidth})}}));
    s.layers.push_back(std::move(layer));
  }
  s.heads.final_norm =
      C("norm.rms", {P("eps", R(1e-6))}, {{"weight", bind("output_norm.weight", {kWidth})}});
  s.heads.output = C("head.linear", {},
                     {{"weight", tied ? std::string("token_embd.weight")
                                      : bind("output.weight", {kWidth, kVocab})}});
  s.heads.softcap = 20.0;
  t.spec.pipeline = spec::PipelineKind::kLlm;
  t.spec.stages.push_back(std::move(s));
  spec::Canonicalize(t.spec);
  return t;
}

// Two small hyper-connected layers consume the same side-table lookup.
Tiny TinyHcSide(bool sparse = false) {
  Tiny t;
  const auto bind = [&](std::string name, std::initializer_list<std::uint64_t> ne) {
    t.tensors.push_back({.name = name, .format = Format(Encoding::kF32, ne)});
    return name;
  };
  spec::Stage stage{.name = "target", .context = kContext};
  stage.embedding = C("embedding.token", {}, {{"table", bind("tokens", {4, 8})}});
  stage.stream = {
      .streams = 2, .width = 4, .mixing = C("residual.hc", {P("mix", N("sigmoid"))}, {})};
  stage.side = {{.name = "ngram",
                 .source = C("side.ngram",
                             {P("ngram", I(2)), P("heads_per_ngram", I(1)), P("row", I(2)),
                              P("eos", I(0)), P("multipliers", std::vector<std::int64_t>{3, 5}),
                              P("offsets", std::vector<std::int64_t>{0}),
                              P("vocab", std::vector<std::int64_t>{8})},
                             {{"table", bind("side", {2, 8})}}),
                 .layers = {0, 1}}};
  if (sparse) {
    stage.side[0].layers = {0, 2};
    auto alternate = stage.side[0];
    alternate.name = "alternate";
    alternate.layers = {1, 3};
    alternate.source.weights[0].tensor = bind("side.alternate", {2, 8});
    stage.side.push_back(std::move(alternate));
  }
  for (std::uint32_t l = 0; l < (sparse ? 4U : 2U); ++l) {
    const auto prefix = std::format("layer.{}.", l);
    stage.layers.push_back(
        {.components = {
             C("residual.ple",
               {P("eps", R(1e-6)), P("input", N(sparse && l % 2 == 1 ? "alternate" : "ngram")),
                P("conv", I(2)), P("dilation", I(1))},
               {{"key", bind(prefix + "key", {2, 8})},
                {"value", bind(prefix + "value", {2, 4})},
                {"norm_key", bind(prefix + "norm_key", {8})},
                {"norm_query", bind(prefix + "norm_query", {8})},
                {"norm_conv", bind(prefix + "norm_conv", {8})},
                {"conv", bind(prefix + "conv", {2, 8})}})}});
  }
  stage.heads.final_norm = C("hc.mix", {P("eps", R(1e-6)), P("rank", I(2)), P("inject", false)},
                             {{"norm", bind("head.norm", {8})},
                              {"down", bind("head.down", {8, 2})},
                              {"up", bind("head.up", {2, 8})}});
  stage.heads.output = C("head.linear", {}, {{"weight", bind("head.output", {4, 8})}});
  t.spec.stages.push_back(std::move(stage));
  spec::Canonicalize(t.spec);
  return t;
}

planner::Segment Seg(std::uint8_t slot, std::uint32_t rows, std::uint32_t past,
                     std::uint32_t outputs, bool greedy = false) {
  return {.slot = slot,
          .rows = rows,
          .past = past,
          .read_cells = kRead,
          .outputs = outputs,
          .greedy = greedy};
}

// ------------------------------------------------- a test routed-expert FFN

// moe.test, version 1 (tests only): a pre-normed routed feed-forward block
// from the op set's routing ops: softmax top-`used` of `experts`, SwiGLU
// experts as expert arrays, their weighted sum (with `scaled`, each slot's
// learned expert scale gathered before it, as ffn.moe gathers Gemma 4's),
// the residual add. Splits:
// experts placed whole (expert parallelism) first, the hidden columns
// inside every expert second.
namespace moe {

constexpr std::array kParams{
    components::ParamSpec{
        .name = "eps", .type = components::ParamType::kReal, .least = 0.0, .most = 1.0},
    components::ParamSpec{
        .name = "experts", .type = components::ParamType::kInt, .least = 1, .most = 1024},
    components::ParamSpec{
        .name = "hidden", .type = components::ParamType::kInt, .least = 1, .most = 1 << 20},
    components::ParamSpec{
        .name = "used", .type = components::ParamType::kInt, .least = 1, .most = 64},
    components::ParamSpec{
        .name = "scaled", .type = components::ParamType::kBool, .required = false},
};
enum : std::uint16_t { kNorm, kRouter, kGate, kUp, kDown, kScale };
constexpr std::array<Encoding, 1> kF32Only{Encoding::kF32};
constexpr std::array kRoles{components::WeightRole{.name = "norm", .encodings = kF32Only},
                            components::WeightRole{.name = "router"},
                            components::WeightRole{.name = "gate"},
                            components::WeightRole{.name = "up"},
                            components::WeightRole{.name = "down"},
                            components::WeightRole{.name = "scale", .encodings = kF32Only}};

std::uint64_t E(const components::Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("experts"));
}
std::uint64_t F(const components::Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("hidden"));
}

components::RoleShape Role(std::uint16_t role, std::initializer_list<std::uint64_t> ne) {
  components::RoleShape r{.role = role};
  std::size_t i = 0;
  for (const std::uint64_t n : ne) r.ne.at(i++) = n;
  r.rank = static_cast<std::uint8_t>(ne.size());
  return r;
}

std::expected<std::vector<components::RoleShape>, std::string> Shapes(
    const components::Instance& in) {
  const std::uint64_t w = in.stage.width;
  std::vector<components::RoleShape> out{
      Role(kNorm, {w}), Role(kRouter, {w, E(in)}), Role(kGate, {w, F(in), E(in)}),
      Role(kUp, {w, F(in), E(in)}), Role(kDown, {F(in), w, E(in)})};
  if (in.params.Flag("scaled")) out.push_back(Role(kScale, {E(in)}));
  return out;
}

std::uint64_t Stream(const components::SplitStep& s) {
  return s.instance->stage.width * s.rows * 4;
}

constexpr std::array kExpertRoles{components::RoleSplit{.role = kGate, .dim = 2},
                                  components::RoleSplit{.role = kUp, .dim = 2},
                                  components::RoleSplit{.role = kDown, .dim = 2},
                                  components::RoleSplit{.role = kNorm, .dim = 0xFF},
                                  components::RoleSplit{.role = kRouter, .dim = 0xFF},
                                  components::RoleSplit{.role = kScale, .dim = 0xFF}};
constexpr std::array kColumnRoles{components::RoleSplit{.role = kGate, .dim = 1},
                                  components::RoleSplit{.role = kUp, .dim = 1},
                                  components::RoleSplit{.role = kDown, .dim = 0},
                                  components::RoleSplit{.role = kNorm, .dim = 0xFF},
                                  components::RoleSplit{.role = kRouter, .dim = 0xFF},
                                  components::RoleSplit{.role = kScale, .dim = 0xFF}};
constexpr std::array kSplits{
    components::SplitOption{
        .kind = SplitKind::kExperts,
        .collective = ir::Op::kAllReduce,
        .units = [](const components::Instance& in) { return static_cast<std::uint32_t>(E(in)); },
        .bytes_per_step = Stream,
        .weights = kExpertRoles,
        .state = {}},
    components::SplitOption{.kind = SplitKind::kColumns,
                            .collective = ir::Op::kAllReduce,
                            .units = nullptr,
                            .bytes_per_step = Stream,
                            .weights = kColumnRoles,
                            .state = {}}};

std::expected<components::FragmentOut, std::string> Emit(components::Fragment& f) {
  ir::Builder& b = f.b;
  const auto& in = f.instance;
  const std::uint64_t rows = f.step.rows();
  const ir::TensorId x = f.stream;
  const ir::TensorId h =
      b.Mul(b.RmsNorm(x, static_cast<float>(in.params.Real("eps"))), f.Weight(kNorm));
  const ir::TensorId logits = b.MatMul(f.Weight(kRouter), h);
  const ir::Outputs routed = b.Route(logits, {}, {}, {},
                                     {.kind = ir::RouteKind::kSoftmaxTopK,
                                      .normalize = true,
                                      .experts = static_cast<std::uint32_t>(E(in)),
                                      .used = static_cast<std::uint32_t>(in.params.Int("used")),
                                      .scale = 1.0F});
  const ir::TensorId hb = b.Reshape(h, ir::ShapeOf({in.stage.width, 1, rows}));
  const ir::TensorId gate = b.MatMulId(f.Weight(kGate), hb, routed[0]);
  const ir::TensorId up = b.MatMulId(f.Weight(kUp), hb, routed[0]);
  const ir::TensorId act = b.Glu(gate, up, {.kind = ir::GluKind::kSwiGlu});
  const ir::TensorId down = b.MatMulId(f.Weight(kDown), act, routed[0]);
  ir::TensorId scale{};
  if (in.params.Flag("scaled")) {
    const ir::TensorId table = b.Repeat(b.Reshape(f.Weight(kScale), ir::ShapeOf({1, E(in), 1})),
                                        ir::ShapeOf({1, E(in), rows}));
    scale = b.GetRows(table, routed[0]);  // [1, used, rows]
  }
  const ir::TensorId sum = b.ExpertReduce(down, routed[1], routed[0], scale);
  return components::FragmentOut{.stream = b.Add(sum, x)};
}

const components::ComponentDef& Def() {
  static const components::ComponentDef def{
      .kind = "moe.test",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
      .shapes = Shapes,
      .splits = kSplits,
      .emit = Emit,
  };
  return def;
}

constexpr std::uint64_t kExperts = 12;
constexpr std::uint64_t kExpertHidden = 48;

const ComponentRef& Ref(bool scaled = false) {
  static const ComponentRef r = C("moe.test",
                                  {P("eps", R(1e-6)), P("experts", I(kExperts)),
                                   P("hidden", I(kExpertHidden)), P("used", I(3))},
                                  {});
  static const ComponentRef with_scale =
      C("moe.test",
        {P("eps", R(1e-6)), P("experts", I(kExperts)), P("hidden", I(kExpertHidden)),
         P("used", I(3)), P("scaled", ParamValue(true))},
        {});
  return scaled ? with_scale : r;
}

components::Instance Instance(bool scaled = false) {
  auto params = components::Params::Of(Def().params, Ref(scaled));
  EXPECT_TRUE(params.has_value()) << params.error();
  return {.def = &Def(),
          .ref = &Ref(scaled),
          .params = *params,
          .stage = {.width = kWidth},
          .site = components::Site::kLayer,
          .layer = 0,
          .index = 1};
}

// Every role's (the scale's used only `scaled`).
std::vector<format::TensorFormat> Formats() {
  return {Format(Encoding::kF32, {kWidth}),
          Format(Encoding::kF32, {kWidth, kExperts}),
          Format(Encoding::kF32, {kWidth, kExpertHidden, kExperts}),
          Format(Encoding::kF32, {kWidth, kExpertHidden, kExperts}),
          Format(Encoding::kF32, {kExpertHidden, kWidth, kExperts}),
          Format(Encoding::kF32, {kExperts})};
}

// One layer of the routed block, as a stage model.
StageModel Model(bool scaled = false) {
  StageModel m;
  m.instances.layers.push_back({Instance(scaled)});
  m.roles.resize(2);
  const std::array<const char*, 6> names{"norm", "router", "gate", "up", "down", "scale"};
  const auto formats = Formats();
  const std::size_t roles = scaled ? names.size() : std::size_t{kScale};
  for (std::size_t r = 0; r < roles; ++r) {
    m.roles[1].push_back({.name = names.at(r), .format = formats[r]});
  }
  return m;
}

}  // namespace moe

// ---------------------------------------------------------------- topologies

// `n` devices of `memory` bytes, every pair linked alike.
Topology Uniform(std::size_t n, std::uint64_t memory, double bytes_per_s = 50e9,
                 double latency_s = 2e-6) {
  Topology t;
  for (std::uint32_t i = 0; i < n; ++i) t.devices.push_back({.id = i, .memory = memory});
  for (std::uint32_t a = 0; a < n; ++a) {
    for (std::uint32_t b = a + 1; b < n; ++b) {
      t.links.push_back({.a = a, .b = b, .bytes_per_s = bytes_per_s, .latency_s = latency_s});
    }
  }
  return t;
}

// Two nodes of two devices: a fast link inside a node, a slow one between.
Topology TwoNodes(std::uint64_t memory) {
  Topology t;
  for (std::uint32_t i = 0; i < 4; ++i) t.devices.push_back({.id = i, .memory = memory});
  for (std::uint32_t a = 0; a < 4; ++a) {
    for (std::uint32_t b = a + 1; b < 4; ++b) {
      const bool inside = a / 2 == b / 2;
      t.links.push_back({.a = a,
                         .b = b,
                         .bytes_per_s = inside ? 100e9 : 10e9,
                         .latency_s = inside ? 1e-6 : 10e-6});
    }
  }
  return t;
}

constexpr std::uint64_t kAmple = std::uint64_t{1} << 40U;

Workload Mix() {
  return {
      .prefill_rows = 16, .decode_rows = 1, .decode_share = 0.5, .context = kContext, .slots = 1};
}

// ------------------------------------------------------------- equivalence

double Gap(std::span<const float> got, std::span<const float> want) {
  EXPECT_EQ(got.size(), want.size());
  double worst = 0.0;
  double scale = 1.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - want[i]);
    if (!std::isfinite(d) || !std::isfinite(want[i])) return std::nan("");
    worst = std::max(worst, d);
    scale = std::max(scale, std::fabs(static_cast<double>(want[i])));
  }
  return worst / scale;
}

// The index of (i0, i1, i2, i3) in logical order.
std::size_t Ix(const format::Shape& s, std::uint64_t i0, std::uint64_t i1, std::uint64_t i2,
               std::uint64_t i3) {
  return static_cast<std::size_t>(i0 + (s.ne[0] * (i1 + (s.ne[1] * (i2 + (s.ne[2] * i3))))));
}

// A slice's values of a whole tensor's, or (back) the whole's from a slice.
template <typename T>
std::vector<T> Part(std::span<const T> whole, const format::Shape& shape, const Slice& slice) {
  if (slice.parts == 1) return {whole.begin(), whole.end()};
  format::Shape local = shape;
  local.ne.at(slice.dim) /= slice.parts;
  std::vector<T> out;
  for (std::uint64_t i3 = 0; i3 < local.ne[3]; ++i3) {
    for (std::uint64_t i2 = 0; i2 < local.ne[2]; ++i2) {
      for (std::uint64_t i1 = 0; i1 < local.ne[1]; ++i1) {
        for (std::uint64_t i0 = 0; i0 < local.ne[0]; ++i0) {
          std::array<std::uint64_t, 4> i{i0, i1, i2, i3};
          const auto band = local.ne.at(slice.dim) / slice.stacked;
          i.at(slice.dim) += (slice.part + (i.at(slice.dim) / band) * (slice.parts - 1)) * band;
          out.push_back(whole[Ix(shape, i[0], i[1], i[2], i[3])]);
        }
      }
    }
  }
  return out;
}
void Unpart(std::span<const float> part, const format::Shape& shape, const Slice& slice,
            std::vector<float>& whole, std::vector<int>& covered) {
  format::Shape local = shape;
  local.ne.at(slice.dim) /= slice.parts;
  std::size_t k = 0;
  for (std::uint64_t i3 = 0; i3 < local.ne[3]; ++i3) {
    for (std::uint64_t i2 = 0; i2 < local.ne[2]; ++i2) {
      for (std::uint64_t i1 = 0; i1 < local.ne[1]; ++i1) {
        for (std::uint64_t i0 = 0; i0 < local.ne[0]; ++i0) {
          std::array<std::uint64_t, 4> i{i0, i1, i2, i3};
          const auto band = local.ne.at(slice.dim) / slice.stacked;
          i.at(slice.dim) += (slice.part + (i.at(slice.dim) / band) * (slice.parts - 1)) * band;
          const std::size_t at = Ix(shape, i[0], i[1], i[2], i[3]);
          whole.at(at) = part[k++];
          ++covered.at(at);
        }
      }
    }
  }
}

// A step's leaves' values, by the primitive graph's leaf.
struct Leaves {
  std::map<std::uint32_t, std::vector<float>> floats{};
  std::map<std::uint32_t, std::vector<std::int64_t>> ints{};
};

void Bind(ref::Executor& e, ir::TensorId local, const Leaves& leaves, ir::TensorId source,
          const format::Shape& shape, const Slice& slice) {
  if (const auto at = leaves.ints.find(source.v); at != leaves.ints.end()) {
    auto v = Part<std::int64_t>(at->second, shape, slice);
    for (auto& id : v) id -= static_cast<std::int64_t>(slice.row_offset);
    auto bound = e.BindInts(local, v);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    return;
  }
  const auto at = leaves.floats.find(source.v);
  ASSERT_NE(at, leaves.floats.end()) << "leaf " << source.v;
  const auto v = Part<float>(at->second, shape, slice);
  auto bound = e.BindValues(local, v);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;
}

struct Check {
  std::vector<ir::TensorId> results{};  // compared values
  std::vector<ir::TensorId> saves{};
  std::vector<ir::TensorId> tokens{};  // compared exactly (greedy)
  std::vector<ir::TensorId> state{};   // state leaves, compared after the step
  std::uint32_t rows = 0;
  std::uint32_t outputs = 0;
  double tolerance = 0.0;
  bool traffic = true;  // the collectives held against the model
  std::optional<std::uint32_t> driver{};
};

// Runs `graph` whole and partitioned under `a` over the reference
// executor's simulated devices; compares results, tokens and state, and the
// partition's collectives with the traffic model. `after` receives the whole
// run's state leaves' values.
void Equivalent(const ir::Graph& graph, const Leaves& leaves, const Assignment& a,
                const StageModel& model, const Check& check,
                std::map<std::uint32_t, std::vector<float>>* after = nullptr) {
  // Whole.
  auto whole = ref::Executor::Create(graph);
  ASSERT_TRUE(whole.has_value()) << whole.error().detail;
  for (const ir::Node& node : graph.nodes()) {
    if (node.key.op != ir::Op::kInput && node.key.op != ir::Op::kWeight &&
        node.key.op != ir::Op::kState) {
      continue;
    }
    Bind(*whole, node.out[0], leaves, node.out[0], graph.tensor(node.out[0]).shape(), {});
  }
  auto ran = whole->Run();
  ASSERT_TRUE(ran.has_value()) << ran.error().detail;

  // Partitioned.
  auto parts = Partition(graph, a, {}, check.driver);
  ASSERT_TRUE(parts.has_value()) << parts.error();
  std::vector<ref::Executor> execs;
  std::map<std::uint32_t, std::size_t> index;
  for (const DeviceGraph& d : parts->devices) {
    auto e = ref::Executor::Create(d.graph);
    ASSERT_TRUE(e.has_value()) << "device " << d.device << ": " << e.error().detail;
    for (const LeafBinding& lb : d.leaves) {
      const auto& local = d.graph.tensor(lb.local);
      if (local.role == ir::Role::kWeight && lb.slice.parts > 1 &&
          local.ne(lb.slice.dim) != graph.tensor(lb.source).ne(lb.slice.dim)) {
        EXPECT_EQ(local.weight_parts, lb.slice.parts);
        EXPECT_EQ(local.weight_axis, lb.slice.dim);
      }
      Bind(*e, lb.local, leaves, lb.source, graph.tensor(lb.source).shape(), lb.slice);
    }
    for (const ConstantValues& c : d.constants) {
      if (!c.ints.empty()) {
        const std::vector<std::int64_t> i64(c.ints.begin(), c.ints.end());
        ASSERT_TRUE(e->BindInts(c.local, i64));
      } else {
        ASSERT_TRUE(e->BindValues(c.local, c.values));
      }
    }
    index[d.device] = execs.size();
    execs.push_back(std::move(*e));
  }
  std::vector<ref::Executor*> devices;
  for (auto& e : execs) devices.push_back(&e);
  std::vector<ref::DeviceGroup> groups;
  for (const CollectiveGroup& g : parts->groups) {
    ref::DeviceGroup group{.group = g.group, .devices = {}};
    for (const std::uint32_t id : g.devices) {
      group.devices.push_back(static_cast<std::uint32_t>(index.at(id)));
    }
    groups.push_back(std::move(group));
  }
  auto all = ref::RunDevices(devices, groups);
  ASSERT_TRUE(all.has_value()) << all.error().detail;

  const auto placed = [&](ir::TensorId t) -> const PlacedTensor* {
    for (const PlacedTensor& p : parts->outputs) {
      if (p.source == t) {
        if (check.driver) EXPECT_EQ(p.device, *check.driver);
        return &p;
      }
    }
    return nullptr;
  };
  for (const ir::TensorId t : check.results) {
    const PlacedTensor* p = placed(t);
    ASSERT_NE(p, nullptr);
    auto got = execs[index.at(p->device)].Values(p->local);
    auto want = whole->Values(t);
    ASSERT_TRUE(got.has_value() && want.has_value());
    EXPECT_LE(Gap(*got, *want), check.tolerance) << graph.name(t);
  }
  for (const auto t : check.saves) {
    const auto* p = placed(t);
    ASSERT_NE(p, nullptr);
    const auto got = execs[index.at(p->device)].Values(p->local);
    const auto want = whole->Values(t);
    ASSERT_TRUE(got && want);
    EXPECT_TRUE(std::ranges::equal(std::as_bytes(std::span(*got)), std::as_bytes(std::span(*want))))
        << graph.name(t);
  }
  for (const ir::TensorId t : check.tokens) {
    const PlacedTensor* p = placed(t);
    ASSERT_NE(p, nullptr);
    auto got = execs[index.at(p->device)].Ints(p->local);
    auto want = whole->Ints(t);
    ASSERT_TRUE(got.has_value() && want.has_value());
    EXPECT_EQ(*got, *want);
  }
  for (const ir::TensorId s : check.state) {
    const format::Shape& shape = graph.tensor(s).shape();
    auto want = whole->Values(s);
    ASSERT_TRUE(want.has_value());
    std::vector<float> got(want->size(), 0.0F);
    std::vector<int> covered(want->size(), 0);
    std::size_t copies = 0;
    for (const DeviceGraph& d : parts->devices) {
      for (const LeafBinding& lb : d.leaves) {
        if (lb.source != s) continue;
        auto local = execs[index.at(d.device)].Values(lb.local);
        ASSERT_TRUE(local.has_value());
        if (lb.slice.parts == 1) {
          EXPECT_LE(Gap(*local, *want), check.tolerance) << graph.name(s);
          ++copies;
        } else {
          Unpart(*local, shape, lb.slice, got, covered);
        }
      }
    }
    if (copies == 0) {
      EXPECT_TRUE(std::ranges::all_of(covered, [](int c) { return c == 1; })) << graph.name(s);
      EXPECT_LE(Gap(got, *want), check.tolerance) << graph.name(s);
    }
    if (after != nullptr) (*after)[s.v] = *want;
  }
  // The collectives carry what the model counts.
  if (!check.traffic) return;
  const Traffic modelled = ModelTraffic(model, a, check.rows, check.outputs);
  EXPECT_EQ(parts->traffic.bytes, modelled.bytes);
  EXPECT_NEAR(parts->traffic.seconds, modelled.seconds, 1e-12 + (1e-9 * modelled.seconds));
}

// The tiny Gemma's weights, random and fixed by name.
std::map<std::string, std::vector<float>> Weights(const Tiny& t) {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  std::map<std::string, std::vector<float>> out;
  for (const BoundTensor& b : t.tensors) {
    std::vector<float> v(ir::Elements(b.format.shape));
    const bool norm = b.format.shape.rank == 1;
    for (float& x : v) x = norm ? 1.0F + (0.25F * u(rng)) : 0.3F * u(rng);
    out[b.name] = std::move(v);
  }
  return out;
}

// A prefill step of two owners, then a greedy decode step of both, whole
// and partitioned under `a`, state carried between them.
void TinySteps(const Tiny& t, const Assignment& a, double tolerance, bool verify = false,
               bool route = false,
               components::MlaPrefill prefill = components::MlaPrefill::kAbsorbed) {
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model.has_value()) << model.error();
  const auto layout = components::StageLayout(
      t.spec, 0, kContext, prefill == components::MlaPrefill::kExpanded ? kContext : kMaxRows);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const auto weights = Weights(t);
  std::map<ir::StateRef, std::vector<float>> state;
  std::mt19937 rng(5);
  std::vector<StepShape> shapes{
      StepShape{.segments = {Seg(0, 5, 0, 1), Seg(1, 3, 0, 1)}},
      StepShape{.segments = {Seg(0, 1, 5, 1, true), Seg(1, 1, 3, 1, true)}}};
  if (prefill == components::MlaPrefill::kExpanded)
    shapes = {StepShape{.segments = {Seg(0, kContext, 0, 1)}}};
  if (verify) shapes.push_back({.phase = Phase::kVerify, .segments = {Seg(0, 3, 6, 3)}});
  if (route)
    shapes.push_back({.phase = Phase::kVerify, .segments = {Seg(0, 3, 6, 3), Seg(1, 3, 4, 3)}});
  for (std::size_t si = 0; si < shapes.size(); ++si) {
    SCOPED_TRACE(std::format("step {}", si));
    const StepShape& shape = shapes[si];
    auto step = components::BuildStep(t.spec, 0, shape, {.tensors = t.tensors, .state = &*layout},
                                      {.mla_prefill = prefill});
    ASSERT_TRUE(step.has_value()) << step.error();
    std::vector<std::int32_t> tokens;
    for (std::uint32_t i = 0; i < shape.rows(); ++i) {
      tokens.push_back(static_cast<std::int32_t>(rng() % kVocab));
    }
    Leaves leaves;
    for (const components::StepInput& in : step->inputs) {
      auto v = components::InputValues(in, shape, tokens);
      ASSERT_TRUE(v.has_value()) << v.error();
      leaves.ints[in.tensor.v] = *v;
    }
    for (const components::StepWeight& w : step->weights) {
      leaves.floats[w.tensor.v] = weights.at(w.parts.front().first);
    }
    Check check{.results = {step->logits},
                .tokens = {},
                .state = {},
                .rows = shape.rows(),
                .outputs = shape.outputs(),
                .tolerance = tolerance};
    // The grouped TP2 case checks the additional query gather separately.
    if (prefill == components::MlaPrefill::kExpanded) check.traffic = false;
    if (route) {
      check.driver = 0;
      check.traffic = false;
    }
    if (verify && shape.phase == Phase::kVerify) {
      ASSERT_EQ(step->saves.size(), 4U);
      for (const auto& save : step->saves) check.saves.push_back(save.tensor);
      check.traffic = false;  // Verify exports additional commit buffers.
    }
    if (step->greedy.valid()) check.tokens.push_back(step->greedy);
    for (const components::StepState& s : step->state) {
      const auto at = state.find(s.ref);
      leaves.floats[s.tensor.v] =
          at != state.end()
              ? at->second
              : std::vector<float>(ir::Elements(step->graph.tensor(s.tensor).shape()));
      check.state.push_back(s.tensor);
    }
    std::map<std::uint32_t, std::vector<float>> after;
    Equivalent(step->graph, leaves, a, *model, check, &after);
    for (const components::StepState& s : step->state) state[s.ref] = after.at(s.tensor.v);
  }
}

// The tiny Gemma's assignment for a pipeline on uniform devices; with
// `split_head`, its output head split over its stage as well.
Assignment TinyAssignment(const Tiny& t, std::size_t devices, const Pipeline& pipeline,
                          bool split_head = false) {
  auto model = ModelOf(t.spec, 0, t.tensors);
  EXPECT_TRUE(model.has_value());
  auto a = AssignPipeline(*model, Uniform(devices, kAmple), Mix(), pipeline);
  EXPECT_TRUE(a.has_value()) << a.error();
  if (split_head && a->output->devices.size() > 1) {
    a->output->option = 0;
    a->output->split = SplitKind::kColumns;
  }
  return *a;
}

// Tensor parallelism splits within whole values: a step's partial sums
// differ from the whole product's in rounding only, which the F16 caches
// may round a step apart.
constexpr double kTpTolerance = 2e-3;

TEST(PartitionTest, TinyGemmaComponentsSplitAsDeclared) {
  const Tiny t = TinyGemma(false);
  ASSERT_TRUE(components::ValidateSpec(t.spec, t.tensors));
  const Assignment a = TinyAssignment(t, 4, {.stages = {{0, 1, 2, 3}}, .first_layer = {0}});
  ASSERT_EQ(a.per_layer.size(), kLayers);
  for (const auto& layer : a.per_layer) {
    ASSERT_EQ(layer.size(), 2U);
    EXPECT_EQ(layer[0].split, SplitKind::kHeads);
    EXPECT_EQ(layer[1].split, SplitKind::kColumns);
    EXPECT_EQ(layer[0].devices, (std::vector<std::uint32_t>{0, 1, 2, 3}));
  }
  // The embedding, final norm and head fit whole on each device.
  EXPECT_EQ(a.embedding->split, SplitKind::kNone);
  EXPECT_EQ(a.output->split, SplitKind::kNone);
  EXPECT_EQ(a.stage_of_layer, std::vector<std::uint32_t>(kLayers, 0));
}

TEST(PartitionTest, TensorParallelOverFourDevices) {
  const Tiny t = TinyGemma(false);
  TinySteps(t, TinyAssignment(t, 4, {.stages = {{0, 1, 2, 3}}, .first_layer = {0}}), kTpTolerance);
}

TEST(PartitionTest, TensorParallelWithTheHeadSplitByVocabulary) {
  for (const bool tied : {false, true}) {
    SCOPED_TRACE(tied ? "tied" : "untied");
    const Tiny t = TinyGemma(tied);
    TinySteps(t, TinyAssignment(t, 4, {.stages = {{0, 1, 2, 3}}, .first_layer = {0}}, true),
              kTpTolerance);
  }
}

TEST(PartitionTest, TensorParallelOverOddAndUnevenGroups) {
  // Three ways: four KV heads (eight query heads) a device, odd parts of
  // every split. Eight ways: twelve KV heads do not divide, so attention
  // runs whole on every device beside the split feed-forward blocks and
  // head.
  const Tiny t = TinyGemma(true);
  for (const std::size_t n : {std::size_t{3}, std::size_t{8}}) {
    SCOPED_TRACE(std::format("{} devices", n));
    std::vector<std::uint32_t> all;
    for (std::uint32_t i = 0; i < n; ++i) all.push_back(i);
    const Assignment a = TinyAssignment(t, n, {.stages = {all}, .first_layer = {0}}, true);
    for (const auto& layer : a.per_layer) {
      EXPECT_EQ(layer[0].split, n == 3 ? SplitKind::kHeads : SplitKind::kNone);
      EXPECT_EQ(layer[1].split, SplitKind::kColumns);
    }
    TinySteps(t, a, kTpTolerance);
  }
}

// Attention by heads where its mask or ALiBi cannot follow the split: a
// mask broadcast over heads is read whole where each part's heads read it
// alike, split where it is per head, and otherwise (like ALiBi, whose
// slopes follow the global head) gathers the heads and runs whole.
TEST(PartitionTest, AttentionMasksAndAlibiUnderAHeadSplit) {
  const Tiny t = TinyGemma(false);
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model.has_value());
  const Assignment a = TinyAssignment(t, 4, {.stages = {{0, 1, 2, 3}}, .first_layer = {0}});
  const std::uint16_t c = a.per_layer[0][0].component;
  ASSERT_EQ(a.per_layer[0][0].split, SplitKind::kHeads);
  constexpr std::uint64_t kRows = 5;
  struct Case {
    std::uint64_t mask_heads;
    float max_bias;
  };
  for (const Case k : {Case{1, 0.0F}, Case{kHeads, 0.0F}, Case{2, 0.0F}, Case{8, 0.0F},
                       Case{1, 8.0F}, Case{kHeads, 8.0F}}) {
    SCOPED_TRACE(std::format("mask heads {}, max_bias {}", k.mask_heads, k.max_bias));
    ir::Builder b;
    b.SetComponent(c);
    const auto f32 = [](std::initializer_list<std::uint64_t> ne) {
      return ir::Dense(Encoding::kF32, ir::ShapeOf(ne));
    };
    const auto weight = [&](std::uint16_t role, std::initializer_list<std::uint64_t> ne) {
      return b.Weight(f32(ne), {.stage = 0, .component = c, .role = role, .layer = 0});
    };
    const ir::TensorId x = b.Input(f32({kWidth, kRows}));
    const ir::TensorId mask = b.Input(f32({kRows, kRows, k.mask_heads}));
    const auto heads = [&](std::uint16_t role, std::uint64_t n) {
      const ir::TensorId p = b.MatMul(weight(role, {kWidth, n * kDim}), x);
      return b.Permute(b.Reshape(p, ir::ShapeOf({kDim, n, kRows})), {0, 2, 1, 3});
    };
    const ir::TensorId q = heads(1, kHeads);
    const ir::TensorId kk = heads(2, kKvHeads);
    const ir::TensorId v = heads(3, kKvHeads);
    const ir::TensorId att =
        b.Attention(q, kk, v, mask, {},
                    {.scale = 0.5F, .max_bias = k.max_bias, .accumulate = ir::Accumulate::kF32});
    const ir::TensorId out = b.MatMul(weight(4, {kHeads * kDim, kWidth}),
                                      b.Reshape(att, ir::ShapeOf({kHeads * kDim, kRows})));
    b.Output(out);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g.has_value()) << g.error().detail;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    Leaves leaves;
    for (const ir::Node& node : g->nodes()) {
      if (node.key.op != ir::Op::kInput && node.key.op != ir::Op::kWeight) continue;
      std::vector<float> values(ir::Elements(g->tensor(node.out[0]).shape()));
      for (float& value : values) value = u(rng);
      leaves.floats[node.out[0].v] = std::move(values);
    }
    Equivalent(
        *g, leaves, a, *model,
        {.results = {out}, .rows = kRows, .outputs = kRows, .tolerance = 1e-5, .traffic = false});
  }
}

TEST(PartitionTest, PipelineReturnsJoinedLogitsAndGreedyToDriver) {
  const Tiny t = TinyGemma(false);
  const auto a = TinyAssignment(t, 2, {.stages = {{0}, {1}}, .first_layer = {0, 3}});
  ASSERT_TRUE(a.output);
  EXPECT_EQ(a.output->devices, std::vector<std::uint32_t>{1});
  TinySteps(t, a, 0.0, false, true);
  auto whole = components::StageLayout(t.spec, 0, kContext, kMaxRows);
  ASSERT_TRUE(whole);
  for (unsigned rank = 0; rank < 2; ++rank) {
    auto local = components::StageLayout(t.spec, 0, kContext, kMaxRows, 0, rank * 3, rank * 3 + 3);
    ASSERT_TRUE(local) << local.error();
    EXPECT_EQ(local->items.size() * 2, whole->items.size());
    EXPECT_LT(local->bytes, whole->bytes);
    for (const auto& item : local->items) EXPECT_EQ(item.layer / 3, rank);
  }
}

TEST(PartitionTest, PipelineOverFourDevicesIsExact) {
  const Tiny t = TinyGemma(true);
  TinySteps(t, TinyAssignment(t, 4, {.stages = {{0}, {1}, {2}, {3}}, .first_layer = {0, 2, 4, 5}}),
            0.0);
}

TEST(PartitionTest, TensorTimesPipelineOverFourDevices) {
  for (const bool tied : {false, true}) {
    SCOPED_TRACE(tied ? "tied" : "untied");
    const Tiny t = TinyGemma(tied);
    TinySteps(t, TinyAssignment(t, 4, {.stages = {{0, 1}, {2, 3}}, .first_layer = {0, 3}}, true),
              kTpTolerance);
  }
}

TEST(PartitionTest, MixesOverSixDevices) {
  const Tiny t = TinyGemma(true);
  const std::array<Pipeline, 4> pipelines{
      Pipeline{.stages = {{0, 1, 2, 3, 4, 5}}, .first_layer = {0}},
      Pipeline{.stages = {{0, 1, 2}, {3, 4, 5}}, .first_layer = {0, 3}},
      Pipeline{.stages = {{0, 1}, {2, 3}, {4, 5}}, .first_layer = {0, 2, 4}},
      Pipeline{.stages = {{0}, {1}, {2}, {3}, {4}, {5}}, .first_layer = {0, 1, 2, 3, 4, 5}}};
  for (std::size_t i = 0; i < pipelines.size(); ++i) {
    SCOPED_TRACE(std::format("pipeline {}", i));
    TinySteps(t, TinyAssignment(t, 6, pipelines[i], i == 1), i == 3 ? 0.0 : kTpTolerance);
  }
}

TEST(PartitionTest, AStreamCrossesTheSlowLinkOnce) {
  // A stage on one node's devices hands its stream to the other node's: one
  // send over the slow link, one over the fast link inside the node.
  const Tiny t = TinyGemma(false);
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model.has_value());
  auto a = AssignPipeline(*model, TwoNodes(kAmple), Mix(),
                          {.stages = {{0, 1}, {2, 3}}, .first_layer = {0, 3}});
  ASSERT_TRUE(a.has_value()) << a.error();
  TinySteps(t, *a, kTpTolerance);
  // Decode: twelve two-device all-reduces of one row and the boundary.
  const std::uint64_t row = kWidth * 4;
  EXPECT_EQ(a->decode.bytes, (12 * 2 * row) + (2 * row));
  EXPECT_NEAR(
      a->decode.seconds,
      (12 * 2 * ((row / 2.0 / 100e9) + 1e-6)) + ((row / 10e9) + 10e-6) + ((row / 100e9) + 1e-6),
      1e-15);
}

// ---------------------------------------------------------- expert parallel

void MoeStep(const Assignment& a, double tolerance, bool scaled = false) {
  const components::Instance in = moe::Instance(scaled);
  const StepShape shape{.segments = {Seg(0, 5, 0, 1), Seg(1, 3, 0, 1)}};
  auto graph = components::BuildComponent(in, shape, moe::Formats(), {});
  ASSERT_TRUE(graph.has_value()) << graph.error();
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  Leaves leaves;
  const auto formats = moe::Formats();
  for (std::size_t r = 0; r < formats.size(); ++r) {
    if (!graph->weights[r].valid()) continue;
    std::vector<float> v(ir::Elements(formats[r].shape));
    for (float& x : v) {
      x = r == moe::kNorm || r == moe::kScale ? 1.0F + (0.25F * u(rng)) : 0.3F * u(rng);
    }
    leaves.floats[graph->weights[r].v] = std::move(v);
  }
  std::vector<float> stream(kWidth * shape.rows());
  for (float& x : stream) x = 2.0F * u(rng);
  leaves.floats[graph->stream_in.v] = stream;
  const StageModel model = moe::Model(scaled);
  Equivalent(
      graph->step.graph, leaves, a, model,
      {.results = {graph->stream_out}, .rows = shape.rows(), .outputs = 0, .tolerance = tolerance});
}

TEST(PartitionTest, ManyEqualCostExpertChoicesStayWithinSearchBound) {
  auto model = moe::Model();
  // Tied tensors keep both alternatives in the joint capacity search.
  for (std::uint16_t layer = 1; layer < 64; ++layer) {
    auto instance = moe::Instance();
    instance.layer = layer;
    instance.index = layer + 1;
    model.instances.layers.push_back({instance});
    model.roles.push_back(model.roles[1]);
  }
  auto a =
      AssignPipeline(model, Uniform(2, kAmple, 25e9), {}, {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(a.has_value()) << a.error();
  for (const auto& layer : a->per_layer) EXPECT_EQ(layer[0].split, SplitKind::kExperts);
}

void MixedWeightReaders(bool nested) {
  for (bool whole_first : {false, true}) {
    ir::Builder b;
    b.SetComponent(1);
    auto w = b.Weight(Format(Encoding::kF32, {16, 8}), {.component = 1, .role = moe::kGate});
    auto x = b.Input(Format(Encoding::kF32, {16, 2}));
    for (bool whole : {whole_first, !whole_first}) {
      b.SetComponent(whole ? 2 : 1);
      auto weight = w;
      auto input = x;
      if (nested && !whole) {
        const auto strides = b.tensor(w).nb;
        weight = b.View(w, ir::ShapeOf({12, 8}), strides, 2 * sizeof(float));
        weight = b.View(weight, ir::ShapeOf({8, 8}), strides, sizeof(float));
        input = b.Input(Format(Encoding::kF32, {8, 2}));
      }
      b.Output(b.MatMul(weight, input));
    }
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    Assignment assignment{
        .topology = Uniform(2, kAmple), .stages = {{0, 1}}, .stage_of_layer = {0}};
    assignment.per_layer.push_back(
        {ComponentPlacement{.component = 1,
                            .def = &moe::Def(),
                            .split = SplitKind::kColumns,
                            .option = 1,
                            .devices = {0, 1}},
         ComponentPlacement{.component = 2, .def = &moe::Def(), .devices = {0, 1}}});
    auto ref = C("moe.test", {}, {{"gate", "shared"}});
    auto split = moe::Instance(), full = split;
    split.ref = full.ref = &ref;
    full.index = 2;
    StageModel model;
    model.instances.layers = {{split, full}};
    if (whole_first) std::ranges::reverse(model.instances.layers.front());
    auto parts = Partition(*graph, assignment);
    ASSERT_TRUE(parts) << parts.error();
    ASSERT_EQ(parts->devices.size(), 2U);
    for (const auto& device : parts->devices) {
      auto slices = LocalSlices(model, assignment, device.device);
      ASSERT_TRUE(slices) << slices.error();
      EXPECT_FALSE(slices->contains("shared"));
      unsigned weights = 0, views = 0;
      for (const auto& leaf : device.leaves)
        if (leaf.source == w) {
          ++weights;
          EXPECT_EQ(leaf.slice.parts, 1U);
          EXPECT_EQ(device.graph.tensor(leaf.local).ne(1), 8U);
          EXPECT_EQ(ir::StorageBytes(device.graph.tensor(leaf.local)).value(),
                    16 * 8 * sizeof(float));
        }
      for (const auto& node : device.graph.nodes())
        if (node.key.op == ir::Op::kMatMul && node.component == 1) {
          ++views;
          const auto& view = device.graph.tensor(node.src[0]);
          EXPECT_EQ(view.ne(1), 4U);
          EXPECT_EQ(view.view_offset,
                    (device.device * 4U * 16U + (nested ? 3U : 0U)) * sizeof(float));
          EXPECT_EQ(device.graph.node(device.graph.producer(node.src[0])).key.op, ir::Op::kView);
        }
      EXPECT_EQ(weights, 1U);
      EXPECT_EQ(views, 1U);
    }
  }
}

TEST(PartitionTest, MixedWeightReadersUseOneWholeLeafInEitherOrder) { MixedWeightReaders(false); }

TEST(PartitionTest, NestedWeightViewsReadTheirOwnRankHalf) { MixedWeightReaders(true); }

TEST(PartitionTest, LocalKdaVerifyPreservesQkvBandsWithoutGather) {
  const auto& def = components::defs::AttentionKda();
  const auto role = std::ranges::find(def.roles, "qkv", &components::WeightRole::name);
  ASSERT_NE(role, def.roles.end());
  ir::Builder b;
  b.SetComponent(1);
  auto w = b.Weight(Format(Encoding::kF32, {16, 24}),
                    {.component = 1, .role = static_cast<std::uint16_t>(role - def.roles.begin())});
  auto x = b.Input(Format(Encoding::kF32, {16, 3}));
  auto rows = b.Input(Format(Encoding::kI64, {3}));
  auto save = b.MatMul(w, x);
  b.Output(save);
  b.Keep(rows);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  Assignment assignment{.topology = Uniform(2, kAmple), .stages = {{0, 1}}, .stage_of_layer = {0}};
  assignment.per_layer.push_back({ComponentPlacement{.component = 1,
                                                     .def = &def,
                                                     .split = SplitKind::kHeads,
                                                     .option = 0,
                                                     .state_bands = 3,
                                                     .devices = {0, 1}}});
  const std::array saves{
      components::CommitSave{.component = 1, .what = "qkv", .tensor = save, .rows = rows}};
  auto parts = Partition(*graph, assignment, saves, {}, true);
  ASSERT_TRUE(parts) << parts.error();
  EXPECT_TRUE(parts->groups.empty());
  ASSERT_EQ(parts->outputs.size(), 2U);
  for (const auto& out : parts->outputs) {
    const auto& device = parts->devices.at(out.device);
    EXPECT_EQ(device.graph.tensor(out.local).ne(0), 12U);
    EXPECT_EQ(device.graph.tensor(out.local).ne(1), 3U);
    for (const auto& leaf : device.leaves)
      if (leaf.source == w) EXPECT_EQ(leaf.slice.stacked, 3U);
  }
}

// Interpret the fused commit operands on CPU. The reference executor supports
// the primitive recurrence, but has no fused owners kernels.
void CheckFusedKda(const Assignment& assignment, unsigned keep,
                   const std::array<std::vector<float>, 6>& data,
                   const std::array<std::vector<float>, 2>& expected) {
  constexpr unsigned rows = 16;
  const auto& def = components::defs::AttentionKda();
  ir::Builder v, c;
  v.SetComponent(1);
  c.SetComponent(1);
  const auto ids = v.Input(Format(Encoding::kI64, {rows}));
  const auto x = v.Input(Format(Encoding::kF32, {rows, rows}));
  const auto positions = c.Input(Format(Encoding::kI32, {rows}));
  const auto history = c.State(Format(Encoding::kF32, {72, 1}), {.tensor = 0});
  const auto state = c.State(Format(Encoding::kF32, {16, 1}), {.tensor = 1});
  std::array<ir::TensorId, 4> inputs;
  std::vector<components::CommitSave> saves;
  Leaves values;
  values.ints[ids.v].resize(rows);
  values.floats[x.v].resize(rows * rows);
  for (unsigned i = 0; i < rows; ++i) {
    values.ints[ids.v][i] = i;
    values.floats[x.v][i * rows + i] = 1;
  }
  // Project an identity input to reproduce each saved row exactly. Poison
  // the rejected suffix so reading even one extra row changes the result.
  for (unsigned i = 0; i < 4; ++i) {
    const auto width = std::array{24U, 24U, 8U, 4U}[i];
    auto role = components::RoleIndex(def, std::array{"qkv", "conv", "g_b", "beta"}[i]);
    ASSERT_TRUE(role);
    auto weight = v.Weight(Format(Encoding::kF32, {rows, width}), {.component = 1, .role = *role});
    auto& w = values.floats[weight.v];
    w.resize(rows * width, 7.F);
    for (unsigned r = 0; r < keep; ++r)
      for (unsigned j = 0; j < width; ++j) w[j * rows + r] = data[i + 2][r * width + j];
    auto save = v.MatMul(weight, x);
    v.Output(save);
    saves.push_back({.component = 1,
                     .what = std::array{"qkv", "conv", "gate", "beta"}[i],
                     .tensor = save,
                     .rows = ids});
    inputs[i] = c.Input(Format(Encoding::kF32, {width, rows}));
  }
  v.Keep(ids);
  c.Fused(ir::FusedKind::kGdnOwnersCommitHist, std::array{positions, history, inputs[0]},
          ir::GdnOwnersCommitHistParams{.owners = 1, .max_rows = rows, .taps = 3});
  c.Fused(ir::FusedKind::kGdnOwnersCommitStep,
          std::array{positions, state, inputs[1], inputs[2], inputs[3]},
          ir::GdnOwnersCommitStepParams{.owners = 1, .k_heads = 4, .head = 2, .max_rows = rows});
  auto verify = std::move(v).Finish(), commit = std::move(c).Finish();
  ASSERT_TRUE(verify && commit);
  auto vp = Partition(*verify, assignment, saves, {}, true);
  auto cp = Partition(*commit, assignment, {}, {}, true);
  ASSERT_TRUE(vp) << vp.error();
  ASSERT_TRUE(cp) << cp.error();
  ASSERT_TRUE(vp->groups.empty() && cp->groups.empty());
  ASSERT_EQ(cp->devices.size(), 2U);
  for (const auto& d : cp->devices) {
    const auto& producer = vp->devices.at(d.device);
    auto exec = ref::Executor::Create(producer.graph);
    ASSERT_TRUE(exec);
    for (const auto& leaf : producer.leaves)
      Bind(*exec, leaf.local, values, leaf.source, verify->tensor(leaf.source).shape(), leaf.slice);
    ASSERT_TRUE(exec->Run());
    std::map<ir::TensorId, std::vector<float>> local;
    std::map<ir::TensorId, std::vector<float>> want;
    for (const auto& leaf : d.leaves) {
      if (leaf.source == positions) {
        local[leaf.local] = {static_cast<float>(keep)};
      } else if (leaf.source == history || leaf.source == state) {
        const auto index = leaf.source == history ? 0U : 1U;
        const auto shape = commit->tensor(leaf.source).shape();
        local[leaf.local] = Part<float>(data[index], shape, leaf.slice);
        want[leaf.local] = Part<float>(expected[index], shape, leaf.slice);
      } else {
        auto i = std::ranges::find(inputs, leaf.source);
        ASSERT_NE(i, inputs.end());
        auto output = saves.at(static_cast<std::size_t>(i - inputs.begin())).tensor;
        auto placed = std::ranges::find_if(
            vp->outputs, [&](const auto& p) { return p.device == d.device && p.source == output; });
        ASSERT_NE(placed, vp->outputs.end());
        auto saved = exec->Values(placed->local);
        ASSERT_TRUE(saved);
        ASSERT_EQ(saved->size(), ir::Elements(d.graph.tensor(leaf.local).shape()));
        local[leaf.local] = std::move(*saved);
      }
    }
    unsigned commits = 0;
    for (const auto& n : d.graph.nodes()) {
      if (n.key.op != ir::Op::kFused) continue;
      ++commits;
      const auto count = static_cast<unsigned>(local.at(n.src[0]).front());
      auto& out = local.at(n.src[1]);
      const auto& src = local.at(n.src[2]);
      if (n.key == ir::Fused(ir::FusedKind::kGdnOwnersCommitHist)) {
        const auto taps = n.Params<ir::GdnOwnersCommitHistParams>().taps;
        const auto channels = out.size() / taps;
        for (unsigned j = 0; j < channels; ++j)
          for (unsigned t = 0; t < taps; ++t)
            out[j * taps + t] = t + count < taps ? out[j * taps + t + count]
                                                 : src[(t + count - taps) * channels + j];
      } else {
        ASSERT_EQ(n.key, ir::Fused(ir::FusedKind::kGdnOwnersCommitStep));
        auto p = n.Params<ir::GdnOwnersCommitStepParams>();
        const auto& gate = local.at(n.src[3]);
        const auto& beta = local.at(n.src[4]);
        const auto width = p.k_heads * p.head;
        for (unsigned t = 0; t < count; ++t)
          for (unsigned h = 0; h < p.k_heads; ++h)
            for (unsigned j = 0; j < p.head; ++j) {
              auto base = (h * p.head + j) * p.head;
              auto key = (3 * t + 1) * width + h * p.head;
              double dot = 0;
              for (unsigned k = 0; k < p.head; ++k) {
                out.at(base + k) *= std::exp(gate.at(t * width + h * p.head + k));
                dot += out[base + k] * src.at(key + k);
              }
              double delta = beta.at(t * p.k_heads + h) * (src.at(key + width + j) - dot);
              for (unsigned k = 0; k < p.head; ++k)
                out[base + k] += static_cast<float>(delta * src[key + k]);
            }
      }
      EXPECT_LE(Gap(out, want.at(n.src[1])), 1e-6);
    }
    EXPECT_EQ(commits, 2U);
  }
}

TEST(PartitionTest, PrimitiveAndFusedKdaCommitMatchWholeForEveryKeptPrefix) {
  Assignment assignment{.topology = Uniform(2, kAmple), .stages = {{0, 1}}, .stage_of_layer = {0}};
  assignment.per_layer.push_back({ComponentPlacement{.component = 1,
                                                     .def = &components::defs::AttentionKda(),
                                                     .split = SplitKind::kHeads,
                                                     .option = 0,
                                                     .state_bands = 3,
                                                     .devices = {0, 1}}});
  // Four heads of width two, three history taps. Primitive commit graphs
  // are built for the actual number of accepted rows.
  for (std::uint64_t keep = 1; keep <= 16; ++keep) {
    SCOPED_TRACE(keep);
    ir::Builder b;
    b.SetComponent(1);
    const auto history = b.State(Format(Encoding::kF32, {72, 1}), {.tensor = 0});
    const auto state = b.State(Format(Encoding::kF32, {16, 1}), {.tensor = 1});
    const auto row = b.Input(Format(Encoding::kI64, {1}));
    const auto qkv = b.Input(Format(Encoding::kF32, {24, keep}));
    const auto h = b.Reshape(history, ir::ShapeOf({3, 24, 1}));
    const auto joined = b.Concat(h, b.Cont(b.Transpose(qkv)), 0);
    const auto desc = b.tensor(joined);
    const auto tail = b.View(joined, ir::ShapeOf({3, 24, 1}), desc.nb, keep * desc.nb[0]);
    b.CacheStore(history, b.Reshape(b.Cont(tail), ir::ShapeOf({72, 1})), row);
    const auto conv = b.Input(Format(Encoding::kF32, {24, keep}));
    const auto head = [&](std::uint64_t first) {
      return b.View(conv, ir::ShapeOf({2, 4, keep, 1}), {4, 8, 96, 96 * keep}, first * 4);
    };
    const auto gate = b.Input(Format(Encoding::kF32, {8, keep}));
    const auto beta = b.Input(Format(Encoding::kF32, {4, keep}));
    const auto ran = b.GatedDeltaNet(
        head(0), head(8), head(16), b.Reshape(gate, ir::ShapeOf({2, 4, keep, 1})),
        b.Reshape(beta, ir::ShapeOf({1, 4, keep, 1})), b.Reshape(state, ir::ShapeOf({2, 2, 4, 1})));
    b.CacheStore(state, b.Reshape(ran[1], ir::ShapeOf({16, 1})), row);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    Leaves leaves;
    leaves.ints[row.v] = {0};
    for (auto t : {history, state, qkv, conv, gate, beta}) {
      auto& data = leaves.floats[t.v];
      data.resize(ir::Elements(graph->tensor(t).shape()));
      for (std::size_t j = 0; j < data.size(); ++j)
        data[j] = (t == gate ? -1.F : 1.F) * static_cast<float>(j + 1) / 1024.F;
    }
    // Equivalent reassembles each rank's state from its banded leaf slices.
    std::map<std::uint32_t, std::vector<float>> after;
    ASSERT_NO_FATAL_FAILURE(Equivalent(*graph, leaves, assignment, {},
                                       {.state = {history, state}, .traffic = false}, &after));
    const auto& f = leaves.floats;
    CheckFusedKda(
        assignment, static_cast<unsigned>(keep),
        {f.at(history.v), f.at(state.v), f.at(qkv.v), f.at(conv.v), f.at(gate.v), f.at(beta.v)},
        {after.at(history.v), after.at(state.v)});
  }
}

TEST(PartitionTest, ShiftedSinkhornKeepsPreviousMixAndAllOutputsOnBothRanks) {
  for (const bool shifted : {false, true}) {
    SCOPED_TRACE(shifted);
    ir::Builder b;
    b.SetComponent(1);
    const auto x = b.Input(Format(Encoding::kF32, {64, 4, 33}));
    const auto fn = b.Weight(Format(Encoding::kF32, {256, 24}), {.component = 1, .role = 0});
    const auto scale = b.Input(Format(Encoding::kF32, {3}));
    const auto base = b.Input(Format(Encoding::kF32, {24}));
    const auto norm = b.Input(Format(Encoding::kF32, {64}));
    const auto previous = b.Input(Format(Encoding::kF32, {4, 33}));
    const std::array sources{x, fn, scale, base, norm, previous};
    const auto out = b.Fused(
        ir::FusedKind::kSinkhornHcInit, std::span(sources).first(shifted ? 6U : 5U),
        ir::SinkhornPreParams{.streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 20});
    ASSERT_EQ(out.n, shifted ? 4U : 3U);
    for (unsigned i = 0; i < out.n; ++i) b.Output(out[i]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    Assignment assignment{
        .topology = Uniform(2, kAmple), .stages = {{0, 1}}, .stage_of_layer = {0}};
    assignment.per_layer.push_back(
        {ComponentPlacement{.component = 1, .def = &components::defs::HcMix(), .devices = {0, 1}}});
    auto parts = Partition(*graph, assignment);
    if (!shifted) {
      ASSERT_FALSE(parts);
      EXPECT_NE(parts.error().find("partition the primitive graph"), std::string::npos);
      continue;
    }
    ASSERT_TRUE(parts) << parts.error();
    ASSERT_EQ(parts->devices.size(), 2U);
    EXPECT_TRUE(parts->groups.empty());
    for (const auto& device : parts->devices) {
      const auto& local = device.graph;
      const auto nodes = local.nodes();
      const auto it = std::ranges::find_if(nodes, [](const auto& node) {
        return node.key == ir::Fused(ir::FusedKind::kSinkhornHcInit);
      });
      ASSERT_NE(it, nodes.end());
      ASSERT_TRUE(it->source(5).valid());
      EXPECT_EQ(local.tensor(it->src[5]).shape().ne, graph->tensor(previous).shape().ne);
      ASSERT_EQ(it->nout, 4U);
      for (unsigned i = 0; i < it->nout; ++i)
        EXPECT_EQ(local.tensor(it->out[i]).shape().ne, graph->tensor(out[i]).shape().ne);
    }
  }
}

TEST(PartitionTest, CommitSlicesEachSavedQkvBandForTheLocalHeads) {
  ir::Builder b;
  b.SetComponent(1);
  const auto positions = b.Input(Format(Encoding::kI32, {8}));
  const auto history = b.State(Format(Encoding::kF32, {4608, 1}), {.tensor = 0});
  const auto state = b.State(Format(Encoding::kF32, {65536, 1}), {.tensor = 1});
  const auto qkv = b.Input(Format(Encoding::kF32, {1536, 8}));
  const auto conv = b.Input(Format(Encoding::kF32, {1536, 8}));
  const auto gate = b.Input(Format(Encoding::kF32, {512, 8}));
  const auto beta = b.Input(Format(Encoding::kF32, {4, 8}));
  b.Fused(ir::FusedKind::kGdnOwnersCommitHist, std::array{positions, history, qkv},
          ir::GdnOwnersCommitHistParams{.owners = 1, .max_rows = 8, .taps = 3});
  b.Fused(ir::FusedKind::kGdnOwnersCommitStep, std::array{positions, state, conv, gate, beta},
          ir::GdnOwnersCommitStepParams{.owners = 1, .k_heads = 4, .head = 128, .max_rows = 8});
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  Assignment assignment{.topology = Uniform(2, kAmple), .stages = {{0, 1}}, .stage_of_layer = {0}};
  assignment.per_layer.push_back({ComponentPlacement{.component = 1,
                                                     .def = &components::defs::AttentionKda(),
                                                     .split = SplitKind::kHeads,
                                                     .option = 0,
                                                     .state_bands = 3,
                                                     .devices = {0, 1}}});
  auto parts = Partition(*graph, assignment);
  ASSERT_TRUE(parts) << parts.error();
  EXPECT_TRUE(parts->groups.empty());
  ASSERT_EQ(parts->devices.size(), 2U);
  for (const auto& device : parts->devices) {
    const auto& local = device.graph;
    unsigned commits = 0;
    for (const auto& node : local.nodes()) {
      if (node.key == ir::Fused(ir::FusedKind::kGdnOwnersCommitStep)) {
        EXPECT_EQ(node.Params<ir::GdnOwnersCommitStepParams>().k_heads, 2U);
        EXPECT_EQ(local.tensor(node.src[1]).ne(0), 32768U);
        EXPECT_EQ(local.tensor(node.src[3]).ne(0), 256U);
        EXPECT_EQ(local.tensor(node.src[4]).ne(0), 2U);
      } else if (node.key == ir::Fused(ir::FusedKind::kGdnOwnersCommitHist)) {
        EXPECT_EQ(local.tensor(node.src[1]).ne(0), 2304U);
      } else {
        continue;
      }
      ++commits;
      EXPECT_EQ(local.tensor(node.src[2]).ne(0), 768U);
      const auto& view = local.node(local.producer(node.src[2]));
      ASSERT_EQ(view.key.op, ir::Op::kCont);
      const auto& band = local.tensor(view.src[0]);
      EXPECT_EQ(band.ne(0), 256U);
      EXPECT_EQ(band.ne(1), 3U);
      EXPECT_EQ(band.view_offset, device.device * 256U * sizeof(float));
    }
    EXPECT_EQ(commits, 2U);
  }
  auto sharded = Partition(*graph, assignment, {}, {}, true);
  ASSERT_TRUE(sharded) << sharded.error();
  ASSERT_EQ(sharded->devices.size(), 2U);
  for (const auto& device : sharded->devices) {
    EXPECT_TRUE(sharded->groups.empty());
    for (auto& leaf : device.leaves) {
      if (leaf.source == qkv || leaf.source == conv || leaf.source == gate || leaf.source == beta) {
        EXPECT_EQ(leaf.slice.parts, 2U);
        EXPECT_EQ(device.graph.tensor(leaf.local).ne(0), graph->tensor(leaf.source).ne(0) / 2);
      }
    }
  }
}

TEST(PartitionTest, ReplicatedInjectionAndCommitSavesBelongToBothRanks) {
  ir::Builder b;
  b.SetComponent(1);
  // A drafter component shares a target ordinal but has no expert axis.
  const auto w =
      b.Weight(Format(Encoding::kF32, {16, 2}), {.stage = 1, .component = 1, .role = moe::kGate});
  const auto rows = b.Input(Format(Encoding::kI64, {2}));
  b.Keep(rows);
  const auto save = b.Scale(w, 2.0F);
  b.Output(save);
  const auto logits = b.Scale(save, 3.0F);
  b.Output(logits);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  components::StepGraph step{
      .graph = std::move(*graph),
      .inputs = {},
      .weights = {},
      .state = {},
      .logits = logits,
      .hidden = save,
      .saves = {{.component = 1, .what = "conv", .tensor = save, .rows = rows}}};
  Assignment assignment{.topology = Uniform(2, kAmple), .stages = {{0, 1}}, .stage_of_layer = {0}};
  assignment.per_layer.push_back({ComponentPlacement{.component = 1,
                                                     .def = &moe::Def(),
                                                     .split = SplitKind::kExperts,
                                                     .option = 0,
                                                     .devices = {0, 1}}});
  auto parts = Partition(step.graph, assignment, step.saves);
  ASSERT_TRUE(parts) << parts.error();
  ASSERT_EQ(parts->devices.size(), 2U);
  for (auto& device : parts->devices) {
    auto local = LocalStep(step, device, parts->outputs);
    ASSERT_TRUE(local) << local.error();
    ASSERT_EQ(local->saves.size(), 1U);
    EXPECT_TRUE(std::ranges::contains(local->graph.outputs(), local->saves.front().tensor));
    EXPECT_TRUE(std::ranges::contains(local->graph.keep(), local->saves.front().rows));
    EXPECT_EQ(local->hidden, local->saves.front().tensor);
    EXPECT_EQ(local->logits.valid(), device.device == 0);
  }
}

TEST(PartitionTest, PipelineCommitSavesStayWithTheirLayer) {
  ir::Builder b;
  b.SetComponent(1);
  const auto input = b.Input(Format(Encoding::kF32, {16, 2}));
  const auto rows = b.Input(Format(Encoding::kI64, {2}));
  b.Keep(rows);
  const auto first = b.Scale(input, 2.0F);
  b.Output(first);
  b.SetComponent(2);
  const auto last = b.Scale(first, 3.0F);
  b.Output(last);
  const auto logits = b.Scale(last, 4.0F);
  b.Output(logits);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  components::StepGraph step{
      .graph = std::move(*graph),
      .inputs = {},
      .weights = {},
      .state = {},
      .logits = logits,
      .saves = {{.component = 1, .what = "first", .tensor = first, .rows = rows},
                {.layer = 1, .component = 2, .what = "last", .tensor = last, .rows = rows}}};
  Assignment a{.topology = Uniform(2, kAmple), .stages = {{0}, {1}}, .stage_of_layer = {0, 1}};
  a.per_layer = {{{.component = 1, .def = &moe::Def(), .devices = {0}}},
                 {{.component = 2, .def = &moe::Def(), .devices = {1}}}};
  auto parts = Partition(step.graph, a, step.saves, 0);
  ASSERT_TRUE(parts) << parts.error();
  ASSERT_EQ(parts->devices.size(), 2U);
  for (auto& device : parts->devices) {
    auto local = LocalStep(step, device, parts->outputs);
    ASSERT_TRUE(local) << local.error();
    ASSERT_EQ(local->saves.size(), 1U);
    EXPECT_EQ(local->saves.front().layer, device.device);
    EXPECT_TRUE(std::ranges::contains(local->graph.keep(), local->saves.front().rows));
    EXPECT_EQ(local->logits.valid(), device.device == 0);
  }
}

TEST(PartitionTest, Exl3ExpertShardsSkipOnlyForeignProducts) {
  ir::Builder b;
  b.SetComponent(1);
  const auto matrix = b.Weight({.encoding = Encoding::kExl3Trellis,
                                .params = {.k_bits = 4, .codebook = format::Codebook::kMcg},
                                .layout = format::Layout::kExl3Tiles,
                                .shape = ir::ShapeOf({256, 256, moe::kExperts})},
                               {.component = 1, .role = moe::kGate});
  const auto input = b.Input(Format(Encoding::kF32, {256, 1, 1}));
  const auto ids = b.Input(Format(Encoding::kI32, {2, 1}));
  const auto weights = b.Input(Format(Encoding::kF32, {2, 1}));
  b.Output(b.ExpertReduce(b.MatMulId(matrix, input, ids), weights, ids, {}));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  Assignment assignment{.topology = Uniform(2, kAmple), .stages = {{0, 1}}, .stage_of_layer = {0}};
  assignment.per_layer.push_back({ComponentPlacement{.component = 1,
                                                     .def = &moe::Def(),
                                                     .split = SplitKind::kExperts,
                                                     .option = 0,
                                                     .devices = {0, 1}}});
  auto partition = Partition(*graph, assignment);
  ASSERT_TRUE(partition) << partition.error();
  for (const auto& device : partition->devices) {
    const auto& constants = device.constants;
    auto table = std::ranges::find_if(
        constants, [](const auto& c) { return std::ranges::contains(c.ints, -1); });
    ASSERT_NE(table, constants.end());
    ASSERT_EQ(table->ints.size(), moe::kExperts);
    constexpr auto own = static_cast<std::int32_t>(moe::kExperts / 2);
    for (std::int32_t e = 0; e < 2 * own; ++e)
      EXPECT_EQ(table->ints[static_cast<std::size_t>(e)],
                e / own == static_cast<std::int32_t>(device.device) ? e % own : -1);
  }
}

TEST(PartitionTest, TensorParallelKeepsBorrowedHeadWhole) {
  auto t = TinyGemma(false);
  auto topology = Uniform(2, kAmple);
  auto resolve = [&]() -> std::expected<Assignment, std::string> {
    auto model = ModelOf(t.spec, 0, t.tensors);
    if (!model) return std::unexpected(model.error());
    return ResolvePlacement(*model, topology, {.mode = "tp2"}, {});
  };
  auto plain = resolve();
  ASSERT_TRUE(plain && plain->output);
  EXPECT_EQ(plain->output->split, SplitKind::kColumns);
  auto head = *t.spec.stages.front().heads.output;
  head.weights.front().stage = "target";
  spec::Stage draft{.name = "draft", .role = spec::StageRole::kDrafter, .artifact = 1};
  draft.heads.output = std::move(head);
  t.spec.stages.push_back(std::move(draft));
  auto paired = resolve();
  ASSERT_TRUE(paired && paired->output);
  EXPECT_EQ(paired->output->option, kWhole);
  EXPECT_NE(plain->placement_sha256, paired->placement_sha256);
  EXPECT_EQ(paired->per_layer.front().back().split, SplitKind::kColumns);
}

TEST(PartitionTest, PlacementPinsAndDigestAreDeterministic) {
  auto model = moe::Model();
  auto topology = Uniform(2, kAmple);
  PlacementSpec spec{.mode = "hybrid", .pins = {{"moe.test", 0, 1, 1}}};
  auto a = ResolvePlacement(model, topology, spec, {});
  auto b = ResolvePlacement(model, topology, spec, {});
  ASSERT_TRUE(a);
  ASSERT_TRUE(b);
  EXPECT_EQ(a->per_layer[0][0].split, SplitKind::kColumns);
  EXPECT_EQ(a->placement_sha256, b->placement_sha256);
  EXPECT_NE(PartitionDigest(*a, 0), PartitionDigest(*b, 1));
  auto c = ResolvePlacement(model, topology, spec, {1});
  ASSERT_TRUE(c);
  EXPECT_NE(a->placement_sha256, c->placement_sha256);
  spec.pins.push_back({"moe.test", 0, 1, 0});
  EXPECT_FALSE(ResolvePlacement(model, topology, spec, {}));
  auto ep = ResolvePlacement(model, topology, {.mode = "ep2"}, {});
  ASSERT_TRUE(ep);
  EXPECT_EQ(ep->per_layer[0][0].split, SplitKind::kExperts);
}

TEST(PartitionTest, TensorPreferenceBreaksEqualTrafficExpertTieWithoutRenumbering) {
  auto topology = Uniform(2, kAmple);
  topology.prefer_columns = true;
  auto plan =
      AssignPipeline(moe::Model(), topology, Mix(), {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(plan.has_value()) << plan.error();
  ASSERT_EQ(plan->per_layer[0][0].split, SplitKind::kColumns);
  EXPECT_EQ(plan->per_layer[0][0].option, 1);
  MoeStep(*plan, 1e-5);
}

TEST(PartitionTest, ExpertParallelOverFourAndSixDevices) {
  const StageModel model = moe::Model();
  for (const std::uint32_t n : {4U, 6U}) {
    SCOPED_TRACE(std::format("{} devices", n));
    std::vector<std::uint32_t> all;
    for (std::uint32_t i = 0; i < n; ++i) all.push_back(i);
    auto a =
        AssignPipeline(model, Uniform(n, kAmple), Mix(), {.stages = {all}, .first_layer = {0}});
    ASSERT_TRUE(a.has_value()) << a.error();
    ASSERT_EQ(a->per_layer[0][0].split, SplitKind::kExperts);  // the first option
    MoeStep(*a, 1e-5);
    // The same block split inside each expert instead.
    a->per_layer[0][0].option = 1;
    a->per_layer[0][0].split = SplitKind::kColumns;
    MoeStep(*a, 1e-5);
  }
}

// With each slot's learned scale gathered before the reduce (ffn.moe's
// Gemma 4 form, op.h kExpertReduce's [1, U, T] scale): each device's
// foreign products/weights/scales selected before the reduction.
TEST(PartitionTest, ExpertParallelWithGatheredScales) {
  const StageModel model = moe::Model(true);
  for (const std::uint32_t n : {4U, 6U}) {
    SCOPED_TRACE(std::format("{} devices", n));
    std::vector<std::uint32_t> all;
    for (std::uint32_t i = 0; i < n; ++i) all.push_back(i);
    auto a =
        AssignPipeline(model, Uniform(n, kAmple), Mix(), {.stages = {all}, .first_layer = {0}});
    ASSERT_TRUE(a.has_value()) << a.error();
    ASSERT_EQ(a->per_layer[0][0].split, SplitKind::kExperts);
    MoeStep(*a, 1e-5, true);
    a->per_layer[0][0].option = 1;
    a->per_layer[0][0].split = SplitKind::kColumns;
    MoeStep(*a, 1e-5, true);
  }
}

TEST(PartitionTest, ExpertOwnershipSelectsForeignNonfiniteContributionsToLiteralZero) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (bool gathered : {false, true}) {
    for (const auto& values :
         std::array{std::array{nan, 3.0F, 2.0F, 1.0F, 12.0F}, std::array{inf, 3.0F, inf, 1.0F, inf},
                    std::array{inf, 3.0F, 2.0F, inf, inf}, std::array{0.0F, inf, 2.0F, 1.0F, inf},
                    std::array{0.0F, nan, 2.0F, 1.0F, nan}}) {
      SCOPED_TRACE(std::format("gathered {}, foreign {}, own {}, weight {}, scale {}", gathered,
                               values[0], values[1], values[2], values[3]));
      ir::Builder builder;
      builder.SetComponent(1);
      const auto matrix = builder.Weight(Format(Encoding::kF32, {1, 1, moe::kExperts}),
                                         {.component = 1, .role = moe::kGate});
      const auto input = builder.Input(Format(Encoding::kF32, {1, 1, 1}));
      const auto ids = builder.Input(Format(Encoding::kI32, {1, 1}));
      const auto weights = builder.Input(Format(Encoding::kF32, {1, 1}));
      const auto scales = builder.Input(gathered ? Format(Encoding::kF32, {1, 1, 1})
                                                 : Format(Encoding::kF32, {moe::kExperts}));
      const auto products = builder.MatMulId(matrix, input, ids);
      const auto result = builder.ExpertReduce(products, weights, ids, scales);
      builder.Output(result);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      Assignment assignment{
          .topology = Uniform(2, kAmple), .stages = {{0, 1}}, .stage_of_layer = {0}};
      assignment.per_layer.push_back({ComponentPlacement{.component = 1,
                                                         .def = &moe::Def(),
                                                         .split = SplitKind::kExperts,
                                                         .option = 0,
                                                         .devices = {0, 1}}});
      auto partition = Partition(*graph, assignment);
      ASSERT_TRUE(partition) << partition.error();
      Leaves leaves;
      leaves.floats[matrix.v] = std::vector<float>(moe::kExperts, 1.0F);
      leaves.floats[matrix.v][0] = values[0];  // foreign rank's fallback expert
      leaves.floats[matrix.v][7] = values[1];  // selected expert belongs to rank 1
      leaves.floats[input.v] = {2};
      leaves.ints[ids.v] = {7};
      leaves.floats[weights.v] = {values[2]};
      leaves.floats[scales.v] = std::vector<float>(gathered ? 1 : moe::kExperts, values[3]);
      std::vector<ref::Executor> executors;
      for (const auto& device : partition->devices) {
        auto executor = ref::Executor::Create(device.graph);
        ASSERT_TRUE(executor) << executor.error().detail;
        for (const auto& leaf : device.leaves)
          Bind(*executor, leaf.local, leaves, leaf.source, graph->tensor(leaf.source).shape(),
               leaf.slice);
        for (const auto& constant : device.constants) {
          if (!constant.ints.empty()) {
            EXPECT_EQ(std::as_bytes(std::span(constant.ints)).size(),
                      constant.ints.size() * sizeof(std::int32_t));
            EXPECT_EQ(constant.ints.size(), moe::kExperts);
            const std::vector<std::int64_t> i64(constant.ints.begin(), constant.ints.end());
            ASSERT_TRUE(executor->BindInts(constant.local, i64));
          } else {
            ASSERT_TRUE(executor->BindValues(constant.local, constant.values));
          }
        }
        executors.push_back(std::move(*executor));
      }
      std::vector<ref::Executor*> devices;
      for (auto& executor : executors) devices.push_back(&executor);
      std::vector<ref::DeviceGroup> groups;
      for (const auto& group : partition->groups)
        groups.push_back({.group = group.group, .devices = group.devices});
      auto run = ref::RunDevices(devices, groups);
      ASSERT_TRUE(run) << run.error().detail;
      ASSERT_EQ(partition->outputs.size(), 1U);
      const auto& output = partition->outputs[0];
      auto got = executors[output.device].Values(output.local);
      ASSERT_TRUE(got);
      ASSERT_EQ(got->size(), 1U);
      if (std::isnan(values[4]))
        EXPECT_TRUE(std::isnan((*got)[0]));
      else
        EXPECT_EQ((*got)[0], values[4]);
      // Every neutralized product/weight on the foreign rank is literal zero;
      // every neutralized scale is one, even when its source is nonfinite.
      std::size_t selections = 0;
      for (const auto& node : partition->devices[0].graph.nodes()) {
        if (node.key.op != ir::Op::kSelect) continue;
        auto selected = executors[0].Values(node.out[0]);
        ASSERT_TRUE(selected);
        const auto foreign_values = selections == 2 && !gathered
                                        ? std::span(*selected).last(moe::kExperts / 2)
                                        : std::span(*selected);
        EXPECT_TRUE(std::ranges::all_of(
            foreign_values, [&](float value) { return value == (selections == 2 ? 1.0F : 0.0F); }));
        if (selections == 2 && !gathered) {
          const auto owned_values = std::span(*selected).first(moe::kExperts / 2);
          EXPECT_TRUE(std::ranges::all_of(owned_values, [&](float value) {
            return std::isnan(values[3]) ? std::isnan(value) : value == values[3];
          }));
        }
        ++selections;
      }
      EXPECT_EQ(selections, 3U);
    }
  }
}

// ------------------------------------------------------------ the choices

// The tiny Gemma's bytes, from its shapes: a layer's on one device and on
// each of two (Q, K, V, the output product and the feed-forward products
// halved; norms whole; F16 K and V of 256 cells halved), the embedding and
// head tables, and the final norm.
constexpr std::uint64_t kAttention = 4 * kWidth * ((2 * kHeads * kDim) + (2 * kKvHeads * kDim));
constexpr std::uint64_t kAttentionNorms = 4 * ((2 * kWidth) + (2 * kDim));
constexpr std::uint64_t kFfn = 4 * 3 * kWidth * kHidden;
constexpr std::uint64_t kFfnNorms = 4 * 2 * kWidth;
constexpr std::uint64_t kKv = 2 * (kKvHeads * kDim) * 256 * 2;
constexpr std::uint64_t kLayer1 = kAttention + kAttentionNorms + kFfn + kFfnNorms + kKv;
constexpr std::uint64_t kLayer2 =
    (kAttention / 2) + kAttentionNorms + (kFfn / 2) + kFfnNorms + (kKv / 2);
constexpr std::uint64_t kTable = 4 * kWidth * kVocab;
constexpr std::uint64_t kFinalNorm = 4 * kWidth;

TEST(PartitionTest, TheModelsBytesAreTheDerivedOnes) {
  const Tiny t = TinyGemma(false);
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model.has_value());
  auto one =
      AssignPipeline(*model, Uniform(1, kAmple), Mix(), {.stages = {{0}}, .first_layer = {0}});
  ASSERT_TRUE(one.has_value()) << one.error();
  EXPECT_EQ(one->memory.at(0).second, (kLayers * kLayer1) + (2 * kTable) + kFinalNorm);
  auto two =
      AssignPipeline(*model, Uniform(2, kAmple), Mix(), {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(two.has_value()) << two.error();
  EXPECT_EQ(two->memory.at(0).second, (kLayers * kLayer2) + (2 * kTable) + kFinalNorm);
}

TEST(PartitionTest, AModelThatFitsStaysOnOneDevice) {
  const Tiny t = TinyGemma(true);
  auto a = Assign(t.spec, t.tensors, Uniform(4, kAmple), Mix());
  ASSERT_TRUE(a.has_value()) << a.error();
  EXPECT_EQ(a->stages, (std::vector<std::vector<std::uint32_t>>{{0}}));
  EXPECT_EQ(a->modelled_seconds_per_step, 0.0);
  EXPECT_EQ(a->modelled_bytes_per_step, 0.0);
}

TEST(PartitionTest, UniformLinksTakeTheFewestPipelineStages) {
  // Room for three layers a device: two stages of three (one boundary)
  // beat any tensor split (two all-reduces a layer).
  const Tiny t = TinyGemma(false);
  {
    const std::uint64_t m = (3 * kLayer1) + kTable + kFinalNorm + 64;
    ASSERT_LT(m, (4 * kLayer1));
    auto a = Assign(t.spec, t.tensors, Uniform(4, m), Mix());
    ASSERT_TRUE(a.has_value()) << a.error();
    EXPECT_EQ(a->stages, (std::vector<std::vector<std::uint32_t>>{{0}, {1}}));
    EXPECT_EQ(a->stage_of_layer, (std::vector<std::uint32_t>{0, 0, 0, 1, 1, 1}));
    EXPECT_EQ(a->decode.bytes, kWidth * 4);  // one row across one boundary
  }
  {
    // Room for two: three stages of two, two boundaries, rather than two
    // stages of three layers split over two devices each.
    const std::uint64_t m = (2 * kLayer1) + kTable + kFinalNorm + 64;
    ASSERT_LT(m, 3 * kLayer1);
    auto a = Assign(t.spec, t.tensors, Uniform(4, m), Mix());
    ASSERT_TRUE(a.has_value()) << a.error();
    EXPECT_EQ(a->stages, (std::vector<std::vector<std::uint32_t>>{{0}, {1}, {2}}));
    EXPECT_EQ(a->stage_of_layer, (std::vector<std::uint32_t>{0, 0, 1, 1, 2, 2}));
  }
}

TEST(PartitionTest, FastPairsSplitTensorsAndTheSlowLinkCutsThePipeline) {
  // A device holds one layer but not two, so six layers on four devices
  // need tensor splits; a pair holds three layers split in halves, and four
  // ways do not fit beside the whole tables. Tensor parallelism inside each
  // node and the pipeline cut across the slow link beats pairing devices
  // across it (all-reduces over the slow link).
  const Tiny t = TinyGemma(false);
  const std::uint64_t m = (3 * kLayer2) + kTable + kFinalNorm + 64;
  ASSERT_LT(m, 2 * kLayer1);
  ASSERT_GE(m, kLayer1 + kTable);
  auto a = Assign(t.spec, t.tensors, TwoNodes(m), Mix());
  ASSERT_TRUE(a.has_value()) << a.error();
  EXPECT_EQ(a->stages, (std::vector<std::vector<std::uint32_t>>{{0, 1}, {2, 3}}));
  EXPECT_EQ(a->stage_of_layer, (std::vector<std::uint32_t>{0, 0, 0, 1, 1, 1}));
  for (const auto& layer : a->per_layer) {
    EXPECT_EQ(layer[0].split, SplitKind::kHeads);
    EXPECT_EQ(layer[1].split, SplitKind::kColumns);
  }
  // The alternatives the search rejected cost more.
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model.has_value());
  auto across = AssignPipeline(*model, TwoNodes(m), Mix(),
                               {.stages = {{0, 2}, {1, 3}}, .first_layer = {0, 3}});
  ASSERT_TRUE(across.has_value()) << across.error();
  EXPECT_GT(across->modelled_seconds_per_step, a->modelled_seconds_per_step);
  EXPECT_FALSE(
      AssignPipeline(*model, TwoNodes(m), Mix(), {.stages = {{0, 1, 2, 3}}, .first_layer = {0}}));
}

TEST(PartitionTest, MemoryNoPlacementHoldsIsRefused) {
  const Tiny t = TinyGemma(false);
  auto a = Assign(t.spec, t.tensors, Uniform(4, kLayer2 / 2), Mix());
  EXPECT_FALSE(a.has_value());
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model.has_value());
  auto p = AssignPipeline(*model, Uniform(2, kLayer1), Mix(),
                          {.stages = {{0}, {1}}, .first_layer = {0, 3}});
  ASSERT_FALSE(p.has_value());
  EXPECT_NE(p.error().find("memory"), std::string::npos) << p.error();
}

TEST(PartitionTest, RoutedExpertsArePlacedWhole) {
  // Each device holds a quarter of the experts but not a third: four ways,
  // experts placed whole (both splits move one all-reduce; expert
  // parallelism is the first option).
  const StageModel model = moe::Model();
  const std::uint64_t arrays = 3 * 4 * kWidth * moe::kExpertHidden * moe::kExperts;
  const std::uint64_t rest = (4 * kWidth) + (4 * kWidth * moe::kExperts);
  const std::uint64_t m = (arrays / 4) + rest + 64;
  ASSERT_LT(m, (arrays / 3) + rest);
  auto a = Assign(model, Uniform(4, m), Mix());
  ASSERT_TRUE(a.has_value()) << a.error();
  EXPECT_EQ(a->stages, (std::vector<std::vector<std::uint32_t>>{{0, 1, 2, 3}}));
  EXPECT_EQ(a->per_layer[0][0].split, SplitKind::kExperts);
}

TEST(PartitionTest, SplitsKeepWholeBlocksOfTheirEncodings) {
  // Q8_0 down products of 96 hidden columns: halves of 48 are not whole
  // 32-value blocks, thirds are.
  const Tiny t = TinyGemma(false, Encoding::kQ8_0, 96);
  ASSERT_TRUE(components::ValidateSpec(t.spec, t.tensors));
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model.has_value());
  auto two =
      AssignPipeline(*model, Uniform(2, kAmple), Mix(), {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(two.has_value()) << two.error();
  EXPECT_EQ(two->per_layer[0][1].split, SplitKind::kNone);
  auto three = AssignPipeline(*model, Uniform(3, kAmple), Mix(),
                              {.stages = {{0, 1, 2}}, .first_layer = {0}});
  ASSERT_TRUE(three.has_value()) << three.error();
  EXPECT_EQ(three->per_layer[0][1].split, SplitKind::kColumns);
}

TEST(PartitionTest, GemmaTwoOnTwoSparks) {
  // The two Sparks' direct link as measured (docs/environment.md: NCCL
  // SendRecv 22.35 GB/s; 1.4 µs one-way latency) and Gemma 2 2B: it fits
  // one; given less than it needs on each, a pipeline of two.
  auto values = fam::Gemma2Values(fam::Gemma2_2B());
  ASSERT_TRUE(values.has_value());
  const spec::Source source = test_support::Gemma2Source();
  auto s = spec::Synthesize(spec::mappings::Gemma2Mapping(), source, *values);
  ASSERT_TRUE(s.has_value()) << s.error();
  const auto sparks = [](std::uint64_t memory) {
    return Topology{.devices = {{.id = 0, .memory = memory}, {.id = 1, .memory = memory}},
                    .links = {{.a = 0, .b = 1, .bytes_per_s = 22.35e9, .latency_s = 1.4e-6}}};
  };
  const Workload w{
      .prefill_rows = 512, .decode_rows = 1, .decode_share = 0.9, .context = 8192, .slots = 2};
  auto one = Assign(*s, source.tensors, sparks(std::uint64_t{100} << 30U), w);
  ASSERT_TRUE(one.has_value()) << one.error();
  EXPECT_EQ(one->stages, (std::vector<std::vector<std::uint32_t>>{{0}}));
  const std::uint64_t whole = one->memory.at(0).second;
  auto two = Assign(*s, source.tensors, sparks(whole * 7 / 10), w);
  ASSERT_TRUE(two.has_value()) << two.error();
  EXPECT_EQ(two->stages, (std::vector<std::vector<std::uint32_t>>{{0}, {1}}));
  EXPECT_EQ(two->decode.bytes, 2304U * 4);  // one row of Gemma 2 2B's stream
}

// ------------------------------------------------- the search, by brute force

// Devices whose links are fast or slow at random, some made twins of
// another (equal memory, equal links to every other device).
Topology RandomTopology(std::size_t n, std::uint64_t memory, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::vector<bool>> fast(n, std::vector<bool>(n, false));
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = a + 1; b < n; ++b) fast[a][b] = fast[b][a] = (rng() % 2) == 0;
  }
  for (std::size_t twins = 0; twins < 2; ++twins) {
    const std::size_t a = rng() % n;
    const std::size_t b = rng() % n;
    if (a == b) continue;
    for (std::size_t k = 0; k < n; ++k) {
      if (k != a && k != b) fast[b][k] = fast[k][b] = fast[a][k];
    }
  }
  Topology t;
  for (std::uint32_t i = 0; i < n; ++i) t.devices.push_back({.id = i, .memory = memory});
  for (std::uint32_t a = 0; a < n; ++a) {
    for (std::uint32_t b = a + 1; b < n; ++b) {
      t.links.push_back({.a = a,
                         .b = b,
                         .bytes_per_s = fast[a][b] ? 100e9 : 10e9,
                         .latency_s = fast[a][b] ? 1e-6 : 10e-6});
    }
  }
  return t;
}

// The search's ring order of a group (ids = slots here): by twin class (a
// class numbered by its lowest device), then id.
std::vector<std::uint32_t> RingOrder(const Topology& t, std::vector<std::uint32_t> ids) {
  const std::size_t n = t.devices.size();
  const auto link = [&](std::size_t a, std::size_t b) -> std::optional<std::pair<double, double>> {
    for (const Link& l : t.links) {
      if ((l.a == a && l.b == b) || (l.a == b && l.b == a)) {
        return std::pair{l.bytes_per_s, l.latency_s};
      }
    }
    return std::nullopt;
  };
  std::vector<std::size_t> cls(n, n);
  for (std::size_t i = 0; i < n; ++i) {
    if (cls[i] != n) continue;
    cls[i] = i;
    for (std::size_t j = i + 1; j < n; ++j) {
      if (cls[j] != n || t.devices[i].memory != t.devices[j].memory ||
          t.devices[i].performance != t.devices[j].performance)
        continue;
      bool twin = true;
      for (std::size_t k = 0; k < n; ++k) {
        if (k != i && k != j) twin = twin && link(i, k) == link(j, k);
      }
      if (twin) cls[j] = i;
    }
  }
  std::ranges::sort(ids, {}, [&](std::uint32_t id) { return std::pair(cls[id], id); });
  return ids;
}

struct Best {
  double cost = std::numeric_limits<double>::infinity();
  std::size_t devices = 0;
  std::size_t stages = 0;
};

// Every pipeline over the topology's devices, each stage's group in ring
// order, evaluated by AssignPipeline: the least cost, then devices, then
// stages.
Best Enumerate(const StageModel& model, const Topology& t, const Workload& w,
               std::uint32_t layers) {
  Best best;
  const auto n = static_cast<std::uint32_t>(t.devices.size());
  Pipeline p;
  std::size_t used_devices = 0;
  const auto visit = [&](auto&& self, std::uint32_t first, std::uint32_t used) -> void {
    for (std::uint32_t mask = 1; mask < (1U << n); ++mask) {
      if ((mask & used) != 0) continue;
      std::vector<std::uint32_t> ids;
      for (std::uint32_t i = 0; i < n; ++i) {
        if ((mask & (1U << i)) != 0) ids.push_back(i);
      }
      p.stages.push_back(RingOrder(t, ids));
      p.first_layer.push_back(first);
      used_devices += ids.size();
      for (std::uint32_t end = first + 1; end <= layers; ++end) {
        if (end < layers) {
          self(self, end, used | mask);
          continue;
        }
        auto a = AssignPipeline(model, t, w, p);
        if (!a) continue;
        const double c = a->modelled_seconds_per_step;
        const double eps = 1e-12 * std::max({1.0, c, std::isinf(best.cost) ? 1.0 : best.cost});
        if (c < best.cost - eps ||
            (c <= best.cost + eps &&
             std::pair(used_devices, p.stages.size()) < std::pair(best.devices, best.stages))) {
          best = {.cost = c, .devices = used_devices, .stages = p.stages.size()};
        }
      }
      used_devices -= ids.size();
      p.stages.pop_back();
      p.first_layer.pop_back();
    }
  };
  visit(visit, 0, 0);
  return best;
}

void ExpectSearchExact(const StageModel& model, const Topology& t, const Workload& w,
                       std::uint32_t layers) {
  const Best want = Enumerate(model, t, w, layers);
  auto got = Assign(model, t, w);
  ASSERT_EQ(got.has_value(), std::isfinite(want.cost)) << (got ? "" : got.error());
  if (!got) return;
  std::size_t devices = 0;
  for (const auto& stage : got->stages) devices += stage.size();
  EXPECT_NEAR(got->modelled_seconds_per_step, want.cost, 1e-12 * std::max(1.0, want.cost));
  EXPECT_EQ(devices, want.devices);
  EXPECT_EQ(got->stages.size(), want.stages);
}

TEST(PartitionTest, TheSearchIsExactOverRandomTopologiesWithTwins) {
  // The routed block's one layer on six devices with room for a quarter of
  // its experts (four or six ways): every group's ring, twins included.
  {
    const StageModel model = moe::Model();
    const std::uint64_t arrays = 3 * 4 * kWidth * moe::kExpertHidden * moe::kExperts;
    const std::uint64_t rest = (4 * kWidth) + (4 * kWidth * moe::kExperts);
    const std::uint64_t m = (arrays / 4) + rest + 64;
    for (std::uint32_t seed = 0; seed < 64; ++seed) {
      SCOPED_TRACE(std::format("routed block, seed {}", seed));
      ExpectSearchExact(model, RandomTopology(6, m, seed), Mix(), 1);
    }
  }
  // The tiny Gemma's six layers on four devices, a device holding one
  // layer but not two: pipelines, tensor splits and their boundaries.
  {
    const Tiny t = TinyGemma(false);
    auto model = ModelOf(t.spec, 0, t.tensors);
    ASSERT_TRUE(model.has_value());
    const std::uint64_t m = (3 * kLayer2) + kTable + kFinalNorm + 64;
    for (std::uint32_t seed = 0; seed < 4; ++seed) {
      SCOPED_TRACE(std::format("tiny Gemma, seed {}", seed));
      ExpectSearchExact(*model, RandomTopology(4, m, seed), Mix(), kLayers);
    }
  }
}

TEST(PartitionTest, SparseSideHolderSearchMatchesEnumeration) {
  const Tiny t = TinyHcSide(true);
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model) << model.error();
  for (const std::uint64_t memory : {600U, 900U, 1300U})
    for (std::uint32_t seed = 0; seed < 4; ++seed) {
      SCOPED_TRACE(std::format("memory {} seed {}", memory, seed));
      ExpectSearchExact(*model, RandomTopology(4, memory, seed), Mix(), 4);
    }
}

TEST(PartitionTest, ASearchPastItsBoundIsRefusedPromptly) {
  // Sixteen devices without twins (every link its own bandwidth): 65,535
  // candidate groups, refused at once; AssignPipeline still evaluates a
  // configured placement on them.
  const Tiny t = TinyGemma(false);
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model.has_value());
  Topology topo;
  for (std::uint32_t i = 0; i < kMaxDevices; ++i)
    topo.devices.push_back({.id = i, .memory = kAmple});
  double bw = 10e9;
  for (std::uint32_t a = 0; a < kMaxDevices; ++a) {
    for (std::uint32_t b = a + 1; b < kMaxDevices; ++b) {
      topo.links.push_back({.a = a, .b = b, .bytes_per_s = bw, .latency_s = 1e-6});
      bw += 1e8;
    }
  }
  auto a = Assign(*model, topo, Mix());
  ASSERT_FALSE(a.has_value());
  EXPECT_NE(a.error().find("past the exact search"), std::string::npos) << a.error();
  EXPECT_TRUE(
      AssignPipeline(*model, topo, Mix(), {.stages = {{0, 1}, {2, 3}}, .first_layer = {0, 3}}));
}

// ------------------------------------------------------------- refusals

TEST(PartitionTest, TopologiesAndGraphsItCannotTakeAreRefused) {
  EXPECT_FALSE(Validate(Topology{}));
  EXPECT_FALSE(Validate({.devices = {{.id = 1}, {.id = 1}}, .links = {}}));
  EXPECT_FALSE(Validate({.devices = {{.id = 0}, {.id = 1}},
                         .links = {{.a = 0, .b = 2, .bytes_per_s = 1.0, .latency_s = 0.0}}}));
  EXPECT_FALSE(Validate({.devices = {{.id = 0}, {.id = 1}},
                         .links = {{.a = 0, .b = 1, .bytes_per_s = 0.0, .latency_s = 0.0}}}));
  EXPECT_FALSE(Validate({.devices = {{.id = 0}, {.id = 1}},
                         .links = {{.a = 0, .b = 1, .bytes_per_s = 1.0, .latency_s = 0.0},
                                   {.a = 1, .b = 0, .bytes_per_s = 1.0, .latency_s = 0.0}}}));
  // A fused node, and a component the assignment does not place.
  const Tiny t = TinyGemma(false);
  const Assignment a = TinyAssignment(t, 2, {.stages = {{0, 1}}, .first_layer = {0}});
  {
    ir::Builder b;
    const auto f = ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth, 2}));
    const ir::TensorId x = b.Input(f);
    const ir::TensorId w = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth})));
    b.SetComponent(1);
    b.Output(
        b.Fused(ir::FusedKind::kRmsNormMul, std::array{x, w}, ir::NormParams{.eps = 1e-6F})[0]);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g.has_value());
    EXPECT_FALSE(Partition(*g, a));
  }
  {
    ir::Builder b;
    const ir::TensorId x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth, 2})));
    const ir::TensorId w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth})),
                                    {.stage = 0, .component = 999, .role = 0, .layer = 0});
    b.SetComponent(999);
    b.Output(b.Mul(x, w));
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g.has_value());
    EXPECT_FALSE(Partition(*g, a));
  }
}

TEST(PartitionTest, EngramHashHeadSplit) {
  auto t = TinyHcSide();
  auto& stage = t.spec.stages[0];
  stage.side[0].source = C(
      "side.ngram",
      {P("ngram", I(2)), P("heads_per_ngram", I(2)), P("row", I(2)), P("eos", I(0)),
       P("multipliers", std::vector<std::int64_t>{3, 5}),
       P("offsets", std::vector<std::int64_t>{0, 4}), P("vocab", std::vector<std::int64_t>{4, 4})},
      {{"table", "side"}});
  stage.layers.resize(1);
  stage.side[0].layers = {0};
  stage.layers[0].components = {
      C("residual.engram", {P("input", N("ngram")), P("input_width", I(4)), P("eps", R(1e-6))},
        {{"q_weight", "q"}, {"k_weight", "k"}, {"wkv", "kv"}})};
  std::erase_if(t.tensors, [](const auto& t) { return t.name.starts_with("layer."); });
  for (auto name : {"q", "k"})
    t.tensors.push_back({.name = name, .format = Format(Encoding::kF32, {4, 2})});
  t.tensors.push_back({.name = "kv", .format = Format(Encoding::kF32, {4, 12})});
  spec::Canonicalize(t.spec);
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model) << model.error();
  auto a =
      AssignPipeline(*model, Uniform(2, kAmple), Mix(), {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(a) << a.error();
  ASSERT_EQ(a->per_layer[0][0].split, SplitKind::kColumns);
  ASSERT_EQ(a->side[0].split, SplitKind::kHeads);
  const StepShape shape{.segments = {Seg(0, 2, 0, 2)}};
  auto step = components::BuildStep(t.spec, 0, shape, {.tensors = t.tensors});
  ASSERT_TRUE(step) << step.error();
  Leaves leaves;
  for (auto& input : step->inputs) {
    if (input.kind == components::InputKind::kSideRows)
      leaves.ints[input.tensor.v] = {1, 7, 3, 4};
    else {
      auto values = components::InputValues(input, shape, std::array<std::int32_t, 2>{1, 2});
      ASSERT_TRUE(values) << values.error();
      leaves.ints[input.tensor.v] = *values;
    }
  }
  const auto weights = Weights(t);
  for (auto& w : step->weights) leaves.floats[w.tensor.v] = weights.at(w.parts.front().first);
  Equivalent(step->graph, leaves, *a, *model,
             {.results = {step->logits}, .rows = 2, .outputs = 2, .tolerance = 1e-5});
}

TEST(PartitionTest, HyperConnectionsAndSideSourcesHavePlacementsAndPayTheirWeights) {
  const Tiny t = TinyHcSide();
  ASSERT_TRUE(components::ValidateSpec(t.spec, t.tensors));
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model) << model.error();
  ASSERT_EQ(model->instances.side.size(), 1U);
  ASSERT_TRUE(model->instances.mixing);
  const auto side = model->instances.side[0].index;
  const auto mixing = model->instances.mixing->index;
  ASSERT_EQ(model->roles[side][0].name, "side");
  const auto layout = components::StageLayout(t.spec, 0, kContext, kMaxRows);
  ASSERT_TRUE(layout) << layout.error();
  const StepShape shape{.segments = {Seg(0, 2, 0, 2)}};
  auto step = components::BuildStep(t.spec, 0, shape, {.tensors = t.tensors, .state = &*layout});
  ASSERT_TRUE(step) << step.error();
  Leaves leaves;
  const std::array<std::int32_t, 2> tokens{1, 2};
  for (const auto& input : step->inputs) {
    if (input.kind == components::InputKind::kSideRows) {
      leaves.ints[input.tensor.v] = {3, 4};
    } else {
      auto values = components::InputValues(input, shape, tokens);
      ASSERT_TRUE(values) << values.error();
      leaves.ints[input.tensor.v] = *values;
    }
  }
  const auto weights = Weights(t);
  for (const auto& weight : step->weights)
    leaves.floats[weight.tensor.v] = weights.at(weight.parts.front().first);
  Check check{.results = {step->logits}, .rows = 2, .outputs = 2, .tolerance = 1e-5};
  for (const auto& state : step->state) {
    leaves.floats[state.tensor.v].resize(ir::Elements(step->graph.tensor(state.tensor).shape()));
    check.state.push_back(state.tensor);
  }
  std::uint64_t bytes = 0;
  for (const auto& tensor : t.tensors) bytes += 4 * ir::Elements(tensor.format.shape);
  // Each layer owns one fixed history row of two four-wide streams.
  bytes += 2 * 2 * 4 * 4;
  for (const Pipeline& pipeline : {Pipeline{.stages = {{0, 1}}, .first_layer = {0}},
                                   Pipeline{.stages = {{0}, {1}}, .first_layer = {0, 1}}}) {
    auto assignment = AssignPipeline(*model, Uniform(2, kAmple), Mix(), pipeline);
    ASSERT_TRUE(assignment) << assignment.error();
    ASSERT_NE(assignment->Find(side), nullptr);
    ASSERT_NE(assignment->Find(mixing), nullptr);
    EXPECT_EQ(assignment->Find(side)->devices, pipeline.stages[0]);
    EXPECT_EQ(assignment->Find(mixing)->devices, pipeline.stages[0]);
    Equivalent(step->graph, leaves, *assignment, *model, check);
    if (pipeline.stages.size() == 1) {
      for (const auto& [device, memory] : assignment->memory) EXPECT_EQ(memory, bytes) << device;
    } else {
      EXPECT_EQ(ModelTraffic(*model, *assignment, 2, 2).bytes, 80U);
    }
  }
  auto exact = Assign(*model, Uniform(1, bytes), Mix());
  ASSERT_TRUE(exact) << exact.error();
  EXPECT_EQ(exact->memory[0].second, bytes);
  // Without the side table this budget fits; it must now be refused.
  EXPECT_FALSE(Assign(*model, Uniform(1, bytes - 1), Mix()));
}

TEST(PartitionTest, SideTableSharedWithReaderCountsOnceAtTheExactBudget) {
  Tiny t = TinyHcSide();
  auto& key = t.spec.stages[0].layers[0].components[0].weights;
  const auto bound = std::ranges::find(key, "key", &spec::WeightBinding::role);
  ASSERT_NE(bound, key.end());
  bound->tensor = "side";
  spec::Canonicalize(t.spec);
  ASSERT_TRUE(components::ValidateSpec(t.spec, t.tensors));
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model) << model.error();
  const Pipeline pipeline{.stages = {{0}}, .first_layer = {0}};
  auto ample = AssignPipeline(*model, Uniform(1, kAmple), Mix(), pipeline);
  ASSERT_TRUE(ample) << ample.error();
  const auto bytes = ample->memory[0].second;
  auto explicit_exact = AssignPipeline(*model, Uniform(1, bytes), Mix(), pipeline);
  ASSERT_TRUE(explicit_exact) << explicit_exact.error();
  auto searched = Assign(*model, Uniform(1, bytes), Mix());
  ASSERT_TRUE(searched) << searched.error();
  EXPECT_EQ(searched->memory[0].second, bytes);
  EXPECT_FALSE(Assign(*model, Uniform(1, bytes - 1), Mix()));
}

TEST(PartitionTest, TiedEmbeddingHeadAndLayerNormsUseTheExactBudget) {
  Tiny t = TinyGemma(true);
  for (auto& layer : t.spec.stages[0].layers) {
    auto& weights = layer.components[0].weights;
    const auto norm = std::ranges::find(weights, "norm", &spec::WeightBinding::role);
    ASSERT_NE(norm, weights.end());
    norm->tensor = "output_norm.weight";
  }
  spec::Canonicalize(t.spec);
  ASSERT_TRUE(components::ValidateSpec(t.spec, t.tensors));
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model) << model.error();
  const Pipeline pipeline{.stages = {{0}}, .first_layer = {0}};
  auto ample = AssignPipeline(*model, Uniform(1, kAmple), Mix(), pipeline);
  ASSERT_TRUE(ample) << ample.error();
  const auto bytes = ample->memory[0].second;
  auto explicit_exact = AssignPipeline(*model, Uniform(1, bytes), Mix(), pipeline);
  ASSERT_TRUE(explicit_exact) << explicit_exact.error();
  auto searched = Assign(*model, Uniform(1, bytes), Mix());
  ASSERT_TRUE(searched) << searched.error();
  EXPECT_EQ(searched->memory[0].second, bytes);
  EXPECT_FALSE(Assign(*model, Uniform(1, bytes - 1), Mix()));
}

TEST(PartitionTest, SparseSideReadersTransferOnlyOnceToEachReadingGroup) {
  const Tiny t = TinyHcSide(true);
  ASSERT_TRUE(components::ValidateSpec(t.spec, t.tensors));
  auto model = ModelOf(t.spec, 0, t.tensors);
  ASSERT_TRUE(model) << model.error();
  auto topology = Uniform(4, kAmple);
  // The last reader relays from its earlier reader rather than the source.
  for (auto& link : topology.links)
    if (link.a == 1 && link.b == 3) link.bytes_per_s *= 10;
  const Pipeline pipeline{.stages = {{0}, {1}, {2}, {3}}, .first_layer = {0, 1, 2, 3}};
  auto assignment = AssignPipeline(*model, topology, Mix(), pipeline);
  ASSERT_TRUE(assignment) << assignment.error();
  const auto layout = components::StageLayout(t.spec, 0, kContext, kMaxRows);
  ASSERT_TRUE(layout) << layout.error();
  const StepShape shape{.segments = {Seg(0, 2, 0, 2)}};
  auto step = components::BuildStep(t.spec, 0, shape, {.tensors = t.tensors, .state = &*layout});
  ASSERT_TRUE(step) << step.error();
  Leaves leaves;
  const std::array<std::int32_t, 2> tokens{1, 2};
  for (const auto& input : step->inputs) {
    if (input.kind == components::InputKind::kSideRows) {
      leaves.ints[input.tensor.v] = {3, 4};
    } else {
      auto values = components::InputValues(input, shape, tokens);
      ASSERT_TRUE(values) << values.error();
      leaves.ints[input.tensor.v] = *values;
    }
  }
  const auto weights = Weights(t);
  for (const auto& weight : step->weights)
    leaves.floats[weight.tensor.v] = weights.at(weight.parts.front().first);
  Check check{.results = {step->logits}, .rows = 2, .outputs = 2, .tolerance = 1e-5};
  for (const auto& state : step->state) {
    leaves.floats[state.tensor.v].resize(ir::Elements(step->graph.tensor(state.tensor).shape()));
    check.state.push_back(state.tensor);
  }
  Equivalent(step->graph, leaves, *assignment, *model, check);
  EXPECT_EQ(ModelTraffic(*model, *assignment, 2, 2).bytes, 240U);
  // Missing reader metadata must refuse rather than silently omit traffic.
  auto incomplete = *model;
  incomplete.side_layers.clear();
  EXPECT_FALSE(Assign(incomplete, topology, Mix()));
}

TEST(PartitionTest, StreamBytesScalesWithStreamsCount) {
  Tiny t1 = TinyGemma(false);
  auto model1 = ModelOf(t1.spec, 0, t1.tensors);
  ASSERT_TRUE(model1.has_value());
  const Pipeline pipeline{.stages = {{0}, {1}}, .first_layer = {0, 3}};
  auto a1 = AssignPipeline(*model1, Uniform(2, kAmple), Mix(), pipeline);
  ASSERT_TRUE(a1.has_value()) << a1.error();
  const Traffic traffic1 = ModelTraffic(*model1, *a1, 4, 4);

  StageModel model2 = *model1;
  ASSERT_TRUE(model2.instances.embedding.has_value());
  model2.instances.embedding->stage.streams = 2;
  auto a2 = AssignPipeline(model2, Uniform(2, kAmple), Mix(), pipeline);
  ASSERT_TRUE(a2.has_value()) << a2.error();
  const Traffic traffic2 = ModelTraffic(model2, *a2, 4, 4);

  EXPECT_GT(traffic1.bytes, 0U);
  EXPECT_EQ(traffic2.bytes, 2 * traffic1.bytes);
}

TEST(PartitionTest, DeclaredAlgebraReducesPartialSumsAtTheCorrectBoundary) {
  const Tiny t = TinyGemma(false);
  const Assignment a = TinyAssignment(t, 2, {.stages = {{0, 1}}, .first_layer = {0}});
  const std::uint16_t component = a.per_layer[0][1].component;
  struct Case {
    ir::Op op;
    bool whole_left;
    float bias;
    bool reduce_before;
  };
  const Case cases[] = {
      {ir::Op::kScale, false, 0, false},
      {ir::Op::kScale, false, 1, true},
      {ir::Op::kUnary, false, 0, true},
      {ir::Op::kAdd, false, 0, false},
      {ir::Op::kSub, false, 0, false},
      {ir::Op::kMul, false, 0, true},   // two partial factors must be reduced
      {ir::Op::kDiv, false, 0, false},  // partial / whole stays partial
      {ir::Op::kDiv, true, 0, true},    // whole / partial cannot
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(
        std::format("{} whole_left={} bias={}", ir::OpName(test.op), test.whole_left, test.bias));
    ir::Builder b;
    b.SetComponent(component);
    const auto f32 = [](std::initializer_list<std::uint64_t> ne) {
      return ir::Dense(Encoding::kF32, ir::ShapeOf(ne));
    };
    const auto weight = [&](std::uint16_t role, std::initializer_list<std::uint64_t> ne) {
      return b.Weight(f32(ne), {.stage = 0, .component = component, .role = role, .layer = 0});
    };
    const auto x = b.Input(f32({kWidth, 2}));
    const auto gate = weight(1, {kWidth, kHidden});
    const auto down = weight(3, {kHidden, kWidth});
    const auto partial = b.MatMul(down, b.MatMul(gate, x));
    ir::TensorId out;
    switch (test.op) {
      case ir::Op::kScale:
        out = b.Scale(partial, 2, test.bias);
        break;
      case ir::Op::kUnary:
        out = b.Unary(partial, ir::UnaryFn::kSilu);
        break;
      case ir::Op::kAdd:
        out = b.Add(partial, partial);
        break;
      case ir::Op::kSub:
        out = b.Sub(partial, partial);
        break;
      case ir::Op::kMul:
        out = b.Mul(partial, partial);
        break;
      case ir::Op::kDiv:
        out = test.whole_left ? b.Div(x, partial) : b.Div(partial, x);
        break;
      default:
        FAIL() << "unexpected test operation";
    }
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto parts = Partition(*graph, a);
    ASSERT_TRUE(parts) << parts.error();
    for (const auto& device : parts->devices) {
      std::size_t reduction = 0, operation = 0, reductions = 0;
      for (std::size_t i = 0; i < device.graph.nodes().size(); ++i) {
        const auto op = device.graph.nodes()[i].key.op;
        if (op == ir::Op::kAllReduce) {
          reduction = i;
          ++reductions;
        }
        if (op == test.op) operation = i;
      }
      ASSERT_EQ(reductions, 1U);
      EXPECT_EQ(reduction < operation, test.reduce_before);
    }
    Leaves leaves;
    leaves.floats[x.v] = std::vector<float>(kWidth * 2, 0.5F);
    leaves.floats[gate.v] = std::vector<float>(kWidth * kHidden, 0.125F);
    leaves.floats[down.v] = std::vector<float>(kHidden * kWidth, 0.0625F);
    Equivalent(*graph, leaves, a, {}, {.results = {out}, .tolerance = 1e-5, .traffic = false});
  }
}

// Small primitive fragments use the registered roles and collective pricing.
void CheckSplitFragment(const components::ComponentDef& definition, std::uint8_t option,
                        ir::Builder b, ir::TensorId out, Leaves leaves = {}, bool traffic = true) {
  b.Output(out);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  std::mt19937 rng(39);
  std::uniform_real_distribution<float> rand(-0.25F, 0.25F);
  for (const auto& node : graph->nodes()) {
    if (node.key.op != ir::Op::kWeight && node.key.op != ir::Op::kInput) continue;
    auto t = node.out[0];
    if (leaves.ints.contains(t.v) || leaves.floats.contains(t.v)) continue;
    auto& values = leaves.floats[t.v];
    values.resize(ir::Elements(graph->tensor(t).shape()));
    for (auto& v : values) v = rand(rng);
  }
  auto def = definition;
  // This graph is already built. No other component roles need binding.
  def.state = nullptr;
  def.shapes = [](const components::Instance&)
      -> std::expected<std::vector<components::RoleShape>, std::string> {
    return std::vector<components::RoleShape>{};
  };
  StageModel m;
  m.roles.resize(1);
  m.instances.layers.push_back({components::Instance{
      .def = &def, .params = {}, .stage = {.width = 4}, .site = components::Site::kLayer}});
  Assignment a{.topology = Uniform(2, kAmple),
               .stages = {{0, 1}},
               .stage_of_layer = {0},
               .per_layer = {{{.component = 0,
                               .def = &def,
                               .split = def.splits[option].kind,
                               .option = option,
                               .devices = {0, 1}}}}};
  if (definition.kind == "attention.mqa") {
    auto parts = Partition(*graph, a);
    ASSERT_TRUE(parts) << parts.error();
    for (const auto& device : parts->devices) {
      for (const auto& node : device.graph.nodes()) EXPECT_NE(node.key.op, ir::Op::kAllGather);
      for (const auto& leaf : device.leaves) {
        const auto& desc = graph->tensor(leaf.source);
        const auto* weight = std::get_if<ir::WeightRef>(&desc.binding);
        if (weight && weight->role == *components::RoleIndex(def, "out_a")) {
          EXPECT_EQ(leaf.slice.dim, desc.shape().rank == 3 ? 2 : 1);
          EXPECT_EQ(leaf.slice.parts, 2U);
        }
      }
    }
  }
  if (definition.kind == "ffn.moe" && def.splits[option].kind == SplitKind::kColumns) {
    auto parts = Partition(*graph, a);
    ASSERT_TRUE(parts) << parts.error();
    for (const auto& device : parts->devices) {
      unsigned biases = 0, reductions = 0, sums = 0;
      for (const auto& n : device.graph.nodes()) {
        if (n.key == ir::Fused(ir::FusedKind::kAddId)) ++biases;
        if (n.key.op == ir::Op::kExpertReduce) ++reductions;
        if (n.key.op == ir::Op::kAllReduce) {
          ++sums;
          EXPECT_EQ(device.graph.tensor(n.src[0]).shape(), ir::ShapeOf({4, 2}));
        }
      }
      EXPECT_EQ(biases, device.device == 0 ? 3U : 2U);
      EXPECT_EQ(reductions, 1U);
      EXPECT_EQ(sums, 1U);
    }
  }
  Equivalent(*graph, leaves, a, m,
             {.results = {out},
              .rows = 2,
              .outputs = 2,
              .tolerance = definition.kind == "attention.mqa" ? 0.0 : 1e-5,
              .traffic = traffic});
}

TEST(PartitionTest, GluHalvesRequireBandedProjection) {
  for (bool stacked : {false, true}) {
    ir::Builder b;
    b.SetComponent(0);
    auto format = Format(Encoding::kF32, {4, 16});
    format.stacked = stacked ? 2 : 1;
    auto w = b.Weight(format, {.component = 0, .role = moe::kGate});
    auto x = b.Input(Format(Encoding::kF32, {4, 2}));
    auto out = b.Glu(b.MatMul(w, x), {}, {});
    // The contiguous split must gather before GLU, the banded split after it.
    CheckSplitFragment(moe::Def(), 1, std::move(b), out, {}, false);
  }
}

TEST(PartitionTest, FortyMoeLayersFitFourDevices) {
  auto model = moe::Model();
  for (std::uint16_t layer = 1; layer < 40; ++layer) {
    auto in = moe::Instance();
    in.layer = layer;
    in.index = static_cast<std::uint16_t>(layer + 1);
    model.instances.layers.push_back({in});
    auto roles = model.roles[1];
    for (auto& role : roles) role.name += std::to_string(layer);
    model.roles.push_back(std::move(roles));
  }
  const Pipeline pipeline{.stages = {{0, 1, 2, 3}}, .first_layer = {0}};
  auto fit = AssignPipeline(model, Uniform(4, kAmple), Mix(), pipeline);
  ASSERT_TRUE(fit) << fit.error();
  const auto capacity = fit->memory.front().second;
  EXPECT_FALSE(AssignPipeline(model, Uniform(4, capacity - 1), Mix(), pipeline));
  auto assigned = Assign(model, Uniform(4, capacity), Mix());
  ASSERT_TRUE(assigned) << assigned.error();
  EXPECT_EQ(assigned->per_layer.size(), 40U);
}

TEST(PartitionTest, MoeColumnsStackedAndBiased) {
  const auto* def = components::Find("ffn.moe", 1);
  ASSERT_NE(def, nullptr);
  for (std::uint8_t option : {std::uint8_t{0}, std::uint8_t{1}}) {
    ir::Builder b;
    b.SetComponent(0);
    auto w = [&](std::string_view role, std::initializer_list<std::uint64_t> dims) {
      return b.Weight(Format(Encoding::kF32, dims),
                      {.component = 0, .role = *components::RoleIndex(*def, role)});
    };
    auto x = b.Input(Format(Encoding::kF32, {4, 2}));
    auto ids = b.Input(Format(Encoding::kI32, {2, 2}));
    auto weights = b.Input(Format(Encoding::kF32, {2, 2}));
    auto out = components::moe::EmitExperts(
        b, x, {.ids = ids, .weights = weights}, w("gate_up_experts", {4, 16, 4}), {},
        w("down_experts", {8, 4, 4}), {}, {.width = 4, .hidden = 8, .stacked = true}, {}, {},
        w("gate_experts_bias", {8, 4}), w("up_experts_bias", {8, 4}),
        w("down_experts_bias", {4, 4}));
    Leaves leaves;
    leaves.ints[ids.v] = {0, 3, 2, 1};
    CheckSplitFragment(*def, option, std::move(b), out, leaves);
  }
}

TEST(PartitionTest, MqaAndDsaSingleKvHeadSplit) {
  for (int variant : {0, 1, 2}) {
    const bool mqa = variant != 0;
    const auto* def = components::Find(mqa ? "attention.mqa" : "attention.dsa", 1);
    ASSERT_NE(def, nullptr);
    ir::Builder b;
    b.SetComponent(0);
    auto w = [&](std::string_view role, std::initializer_list<std::uint64_t> dims) {
      return b.Weight(Format(Encoding::kF32, dims),
                      {.component = 0, .role = *components::RoleIndex(*def, role)});
    };
    auto x = b.Input(Format(Encoding::kF32, {4, 2}));
    auto q =
        b.Permute(b.Reshape(b.MatMul(w(mqa ? "q_b" : "q", {4, 16}), x), ir::ShapeOf({4, 4, 2})),
                  {0, 2, 1, 3});
    auto k = b.Input(Format(Encoding::kF32, {4, 2, 1}));
    auto v = b.Input(Format(Encoding::kF32, {4, 2, 1}));
    auto att = b.Attention(q, k, v, {}, mqa ? w("sinks", {4}) : ir::TensorId{},
                           {.scale = 0.5F, .sinks = mqa, .accumulate = ir::Accumulate::kF32});
    if (mqa) {
      auto groups = variant == 2 ? w("out_a", {8, 8, 2})
                                 : b.Reshape(w("out_a", {8, 16}), ir::ShapeOf({8, 8, 2}));
      auto grouped = b.Permute(b.Reshape(att, ir::ShapeOf({8, 2, 2})), {0, 2, 1, 3});
      att = b.Cont(b.Permute(b.MatMul(groups, grouped), {0, 2, 1, 3}));
    }
    const auto projection = w(mqa ? "out_b" : "output", {16, 4});
    auto out = b.MatMul(projection, b.Reshape(att, ir::ShapeOf({16, 2})));
    Leaves leaves;
    if (mqa) {
      // One contribution from each group per output keeps the addition order
      // identical across ranks, so this checks group alignment exactly.
      auto& values = leaves.floats[projection.v];
      values.resize(16 * 4);
      for (unsigned j = 0; j < 4; ++j) {
        values[j * 16 + j] = 1;
        values[j * 16 + 15 - j] = -0.5F;
      }
    }
    CheckSplitFragment(*def, variant == 2 ? 1 : 0, std::move(b), out, leaves);
  }
}

TEST(PartitionTest, MixedSplitAndReplicatedStage) {
  const auto t = TinyGemma(false);
  auto a = TinyAssignment(t, 2, {.stages = {{0, 1}}, .first_layer = {0}});
  for (auto& layer : a.per_layer) {
    layer[0].option = kWhole;
    layer[0].split = SplitKind::kNone;
    ASSERT_EQ(layer[1].split, SplitKind::kColumns);
  }
  TinySteps(t, a, kTpTolerance);
}

TEST(PartitionTest, PlanKeyPartitionDigest) {
  auto a = TinyAssignment(TinyGemma(false), 2, {.stages = {{0, 1}}, .first_layer = {0}});
  const auto key = PartitionDigest(a, 0);
  EXPECT_NE(key, base::Sha256Digest{});
  EXPECT_NE(key, PartitionDigest(a, 1));
  a.modelled_seconds_per_step += 1;
  EXPECT_EQ(key, PartitionDigest(a, 0));
  a.per_layer[0][0].option = kWhole;
  EXPECT_NE(key, PartitionDigest(a, 0));
}

TEST(PartitionTest, VocabParallelGreedyArgmax) {
  const auto tiny = TinyGemma(false);
  const auto a = TinyAssignment(tiny, 2, {.stages = {{0, 1}}, .first_layer = {0}}, true);
  for (std::uint64_t vocab : {2U, 5U, 6U})
    for (auto mode : {ir::ArgmaxNan::kIgnore, ir::ArgmaxNan::kFirstColumn}) {
      ir::Builder b;
      const auto c = a.output->component;
      b.SetComponent(c);
      const auto w =
          b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({4, 6})), {.component = c, .role = 0});
      const auto logits = b.Cont(b.Transpose(w));
      const auto view = vocab < 6 ? b.View(logits, ir::ShapeOf({vocab, 4}), b.tensor(logits).nb, 0)
                                  : b.View(logits, ir::ShapeOf({6, 3}), b.tensor(logits).nb, 24);
      const auto id = b.Argmax(view, mode);
      b.Output(id);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      Leaves leaves;
      const float nan = std::numeric_limits<float>::quiet_NaN();
      leaves.floats[w.v] = {0, nan, 2, 0,   0, 2, 4, 1, 0, 3, 1, 2,
                            0, 4,   4, nan, 0, 5, 0, 8, 0, 0, 0, 2};
      auto parts = Partition(*graph, a);
      ASSERT_TRUE(parts) << parts.error();
      auto model = ModelOf(tiny.spec, 0, tiny.tensors);
      ASSERT_TRUE(model);
      auto head = a;
      for (auto& layer : head.per_layer)
        for (auto& p : layer) p.option = kWhole;
      const auto rows = vocab < 6 ? 4U : 3U;
      EXPECT_EQ(parts->traffic.bytes, ModelTraffic(*model, head, rows, rows, true).bytes);
      EXPECT_EQ(parts->traffic.bytes, 16U * rows);
      Equivalent(*graph, leaves, a, {}, {.tokens = {id}, .traffic = false});
    }
}

TEST(PartitionTest, MakeFullDoesNotEmitDuplicateAllGather) {
  const Tiny t = TinyGemma(false);
  const Assignment a = TinyAssignment(t, 2, {.stages = {{0, 1}}, .first_layer = {0}});
  const std::uint16_t c = a.per_layer[0][1].component;
  ASSERT_EQ(a.per_layer[0][1].split, SplitKind::kColumns);
  ir::Builder b;
  b.SetComponent(c);
  const auto f32 = [](std::initializer_list<std::uint64_t> ne) {
    return ir::Dense(Encoding::kF32, ir::ShapeOf(ne));
  };
  const auto weight = [&](std::uint16_t role, std::initializer_list<std::uint64_t> ne) {
    return b.Weight(f32(ne), {.stage = 0, .component = c, .role = role, .layer = 0});
  };
  const ir::TensorId x = b.Input(f32({kWidth, 2}));
  const ir::TensorId p = b.MatMul(weight(1, {kWidth, kHidden}), x);
  const ir::TensorId norm1 = b.RmsNorm(p, 1e-6F);
  const ir::TensorId norm2 = b.RmsNorm(p, 1e-5F);
  b.Output(norm1);
  b.Output(norm2);
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value()) << g.error().detail;
  auto parts = Partition(*g, a);
  ASSERT_TRUE(parts.has_value()) << parts.error();
  ASSERT_EQ(parts->devices.size(), 2U);
  for (const DeviceGraph& d : parts->devices) {
    const auto gathers = std::ranges::count_if(
        d.graph.nodes(), [](const ir::Node& n) { return n.key.op == ir::Op::kAllGather; });
    EXPECT_EQ(gathers, 1U);
  }
}

// Synthetic described rates below are test inputs, not measurements of any GPU.
namespace cost {
constexpr std::array kRoles{components::WeightRole{.name = "matrix"}};
constexpr std::array kWeightSplit{components::RoleSplit{.role = 0, .dim = 1}};
constexpr std::array kSplits{components::SplitOption{.kind = SplitKind::kColumns,
                                                     .collective = ir::Op::kAllGather,
                                                     .bytes_per_step =
                                                         [](const components::SplitStep& step) {
                                                           return step.instance->stage.width *
                                                                  step.rows * 4;
                                                         },
                                                     .weights = kWeightSplit}};
const components::ComponentDef& Def() {
  static const components::ComponentDef def{
      .kind = "cost.test",
      .roles = kRoles,
      .shapes = [](const components::Instance& in)
          -> std::expected<std::vector<components::RoleShape>, std::string> {
        return std::vector{moe::Role(0, {in.stage.width, in.stage.width})};
      },
      .splits = kSplits,
      .emit = [](components::Fragment& f) -> std::expected<components::FragmentOut, std::string> {
        return components::FragmentOut{.stream = f.b.MatMul(f.Weight(0), f.stream)};
      }};
  return def;
}
StageModel Model(std::uint32_t layers = 1) {
  StageModel model;
  for (std::uint32_t layer = 0; layer < layers; ++layer) {
    const auto index = static_cast<std::uint16_t>(layer);
    model.instances.layers.push_back({components::Instance{.def = &Def(),
                                                           .params = {},
                                                           .stage = {.width = kWidth},
                                                           .site = components::Site::kLayer,
                                                           .layer = layer,
                                                           .index = index}});
    model.roles.push_back({RoleTensor{.name = std::format("matrix.{}", layer),
                                      .format = Format(Encoding::kF32, {kWidth, kWidth})}});
  }
  return model;
}
Topology Described(std::size_t devices = 2, double bandwidth = 1e12, double rate = 1e6,
                   double link_bandwidth = 1e12) {
  auto topology = Uniform(devices, kAmple, link_bandwidth, 0);
  topology.cost_model = CostModel::kExecution;
  for (auto& device : topology.devices) {
    device.performance =
        DevicePerformance{.memory_bytes_per_s = bandwidth,
                          .rates = {{.op = ir::Primitive(ir::Op::kMatMul), .units_per_s = rate}},
                          .provenance = "synthetic planner test input; not a hardware measurement"};
  }
  return topology;
}
Workload Work() {
  return {.prefill_rows = 8, .decode_rows = 1, .decode_share = 0.5, .context = 64, .slots = 1};
}
}  // namespace cost

TEST(PartitionTest, ExecutionCostsUseActualSplitShapesAndReportedObjective) {
  const auto model = cost::Model();
  const auto topology = cost::Described();
  const auto workload = cost::Work();
  const Pipeline whole{.stages = {{0}}, .first_layer = {0}};
  const Pipeline split{.stages = {{0, 1}}, .first_layer = {0}};
  auto one = AssignPipeline(model, topology, workload, whole);
  auto two = AssignPipeline(model, topology, workload, split);
  ASSERT_TRUE(one) << one.error();
  ASSERT_TRUE(two) << two.error();
  ASSERT_TRUE(one->prefill_execution_seconds);
  ASSERT_TRUE(two->prefill_execution_seconds);
  // 2*K*N*M FLOPs; local N halves, while every rank reads all input rows.
  EXPECT_DOUBLE_EQ(*one->prefill_execution_seconds, 2.0 * 32 * 32 * 8 / 1e6);
  EXPECT_DOUBLE_EQ(*two->prefill_execution_seconds, 2.0 * 32 * 16 * 8 / 1e6);
  EXPECT_DOUBLE_EQ(*two->decode_execution_seconds, 2.0 * 32 * 16 / 1e6);
  EXPECT_NEAR(two->modelled_seconds_per_step,
              0.5 * (*two->prefill_execution_seconds + two->prefill.seconds) +
                  0.5 * (*two->decode_execution_seconds + two->decode.seconds),
              1e-15);
  auto chosen = Assign(model, topology, workload);
  ASSERT_TRUE(chosen) << chosen.error();
  EXPECT_EQ(chosen->stages, split.stages);
  EXPECT_DOUBLE_EQ(chosen->modelled_seconds_per_step, two->modelled_seconds_per_step);
}

TEST(PartitionTest, ExecutionBandwidthIncludesReusedWeightsAndPerStepReadsWrites) {
  const auto model = cost::Model();
  const auto topology = cost::Described(2, 1e3, 1e12);
  auto one = AssignPipeline(model, topology, cost::Work(), {.stages = {{0}}, .first_layer = {0}});
  auto two =
      AssignPipeline(model, topology, cost::Work(), {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(one) << one.error();
  ASSERT_TRUE(two) << two.error();
  EXPECT_DOUBLE_EQ(*one->prefill_execution_seconds, (4096.0 + 256 * 8) / 1e3);
  EXPECT_DOUBLE_EQ(*one->decode_execution_seconds, (4096.0 + 256) / 1e3);
  EXPECT_DOUBLE_EQ(*two->prefill_execution_seconds, (2048.0 + 192 * 8) / 1e3);
}

TEST(PartitionTest, ExecutionWholeAndSplitCompeteWithJointCapacityFeasibility) {
  const auto model = cost::Model();
  auto topology = cost::Described(2, 1e12, 1e6, 1);
  const Pipeline both{.stages = {{0, 1}}, .first_layer = {0}};
  auto whole = AssignPipeline(model, topology, cost::Work(), both);
  ASSERT_TRUE(whole) << whole.error();
  EXPECT_EQ(whole->per_layer[0][0].option, kWhole);
  // Communication makes whole cheaper, but only split fits this exact budget.
  for (auto& device : topology.devices) device.memory = 2048;
  auto split = AssignPipeline(model, topology, cost::Work(), both);
  ASSERT_TRUE(split) << split.error();
  EXPECT_EQ(split->per_layer[0][0].option, 0);
  EXPECT_EQ(split->memory[0].second, 2048);
  EXPECT_EQ(split->memory[1].second, 2048);
  auto searched = Assign(model, topology, cost::Work());
  ASSERT_TRUE(searched) << searched.error();
  EXPECT_DOUBLE_EQ(searched->modelled_seconds_per_step, split->modelled_seconds_per_step);
}

TEST(PartitionTest, ExecutionFactsPreventFalseTopologyTwinsAndWeightBothPhases) {
  const auto model = cost::Model();
  auto topology = cost::Described(2, 1e3, 1e9, 1e-9);
  topology.devices[1].performance->memory_bytes_per_s = 1e9;
  topology.devices[1].performance->rates[0].units_per_s = 1e3;
  auto workload = cost::Work();
  workload.decode_share = 1;
  auto decode = Assign(model, topology, workload);
  ASSERT_TRUE(decode) << decode.error();
  EXPECT_EQ(decode->stages, (std::vector<std::vector<std::uint32_t>>{{1}}));
  workload.decode_share = 0;
  auto prefill = Assign(model, topology, workload);
  ASSERT_TRUE(prefill) << prefill.error();
  EXPECT_EQ(prefill->stages, (std::vector<std::vector<std::uint32_t>>{{0}}));
  workload.decode_share = 0.5;
  auto mix = Assign(model, topology, workload);
  ASSERT_TRUE(mix) << mix.error();
  EXPECT_EQ(mix->stages, prefill->stages);
  EXPECT_NEAR(mix->modelled_seconds_per_step,
              0.5 * ((4096.0 + 256 * 8) / 1e3 + (4096.0 + 256) / 1e3), 1e-12);
}

TEST(PartitionTest, UnknownExecutionFactsAreExplicitAndTypedRatesAreRequired) {
  const auto model = cost::Model();
  auto topology = Uniform(1, kAmple);
  auto traffic = Assign(model, topology, cost::Work());
  ASSERT_TRUE(traffic) << traffic.error();
  EXPECT_FALSE(traffic->prefill_execution_seconds);
  EXPECT_FALSE(traffic->decode_execution_seconds);
  topology.cost_model = CostModel::kExecution;
  EXPECT_FALSE(Validate(topology));
  EXPECT_FALSE(Assign(model, topology, cost::Work()));
  topology = cost::Described(1);
  topology.devices[0].performance->rates.clear();
  auto missing = Assign(model, topology, cost::Work());
  ASSERT_FALSE(missing);
  EXPECT_NE(missing.error().find("lacks described rate"), std::string::npos);
  topology = cost::Described(1);
  topology.devices[0].performance->rates[0].accumulate = ir::Accumulate::kF32;
  EXPECT_FALSE(Assign(model, topology, cost::Work()));
  topology = cost::Described(1);
  topology.devices[0].performance->rates[0].encoding = Encoding::kBF16;
  EXPECT_FALSE(Assign(model, topology, cost::Work()));
  topology = cost::Described(1);
  topology.devices[0].performance->rates[0].params[0] = std::byte{1};
  EXPECT_FALSE(Assign(model, topology, cost::Work()));
}

TEST(PartitionTest, DescribedPerformanceRejectsInvalidMetricsAndProvenance) {
  for (double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
    auto topology = cost::Described(1);
    topology.devices[0].performance->memory_bytes_per_s = invalid;
    EXPECT_FALSE(Validate(topology));
    topology = cost::Described(1);
    topology.devices[0].performance->rates[0].units_per_s = invalid;
    EXPECT_FALSE(Validate(topology));
  }
  auto topology = cost::Described(1);
  topology.devices[0].performance->provenance.clear();
  EXPECT_FALSE(Validate(topology));
  topology = cost::Described(1);
  topology.devices[0].performance->rates.push_back(topology.devices[0].performance->rates.front());
  EXPECT_FALSE(Validate(topology));
}

TEST(PartitionTest, ExecutionSearchMatchesConfiguredPipelineEnumeration) {
  const auto model = cost::Model(3);
  auto topology = cost::Described(3, 1e5, 1e7, 2e4);
  topology.devices[1].performance->rates[0].units_per_s *= 2;
  topology.devices[2].performance->memory_bytes_per_s *= 3;
  for (auto& device : topology.devices) device.memory = 6144;
  ExpectSearchExact(model, topology, cost::Work(), 3);
}

TEST(PartitionTest, ExecutionReadsStateAndCapacityRetainsEverySlot) {
  const components::ComponentDef definition{
      .kind = "cost.state.test",
      .shapes = [](const components::Instance&)
          -> std::expected<std::vector<components::RoleShape>, std::string> {
        return std::vector<components::RoleShape>{};
      },
      .state =
          [](const components::Instance&) {
            return model::StateContract{.tensors = {{.name = "fixed",
                                                     .kind = model::StateKind::kFeatures,
                                                     .encoding = Encoding::kF32,
                                                     .cell_bytes = 128,
                                                     .cells = model::CellRule::kFixed,
                                                     .fixed_cells = 1,
                                                     .cell_pad = 1,
                                                     .rollback = model::Rollback::kSnapshot}}};
          },
      .max_state_tensors = 1,
      .emit = [](components::Fragment& fragment)
          -> std::expected<components::FragmentOut, std::string> {
        return components::FragmentOut{.stream =
                                           fragment.b.Add(fragment.stream, fragment.State(0, 0))};
      }};
  StageModel model;
  model.instances.layers.push_back({components::Instance{.def = &definition,
                                                         .params = {},
                                                         .stage = {.width = kWidth},
                                                         .site = components::Site::kLayer}});
  model.roles.resize(1);
  auto topology = cost::Described(1, 1e3, 1e30);
  topology.devices[0].performance->rates[0].op = ir::Primitive(ir::Op::kAdd);
  auto workload = cost::Work();
  workload.slots = 3;
  auto assignment = Assign(model, topology, workload);
  ASSERT_TRUE(assignment) << assignment.error();
  EXPECT_EQ(assignment->memory[0].second, 3 * 128U);
  EXPECT_DOUBLE_EQ(*assignment->prefill_execution_seconds, (128.0 + 256 * 8) / 1e3);
  EXPECT_DOUBLE_EQ(*assignment->decode_execution_seconds, (128.0 + 256) / 1e3);
}

// Describe the actual synthetic graph's typed operations, including the EP
// ownership/select auxiliaries. These are test rates, not measured capabilities.
void AddSyntheticRates(Topology& topology, const ir::Graph& graph) {
  for (const auto& node : graph.nodes()) {
    if (node.nout == 0) continue;
    OperationRate rate{.op = node.key,
                       .params = node.params,
                       .encoding = graph.tensor(node.out[0]).format.encoding,
                       .units_per_s = 1e30};
    if (node.key.op == ir::Op::kMatMul || node.key.op == ir::Op::kMatMulId) {
      rate.encoding = graph.tensor(node.src[0]).format.encoding;
      rate.accumulate = node.Params<ir::ProductParams>().accumulate;
      if (node.key.op == ir::Op::kMatMulId) rate.units_per_s = 1e3;
    } else if (node.key.op == ir::Op::kAttention) {
      rate.encoding = graph.tensor(node.src[1]).format.encoding;
      rate.accumulate = node.Params<ir::AttnParams>().accumulate;
    }
    for (auto& device : topology.devices) {
      auto& rates = device.performance->rates;
      if (std::ranges::none_of(rates, [&](const auto& existing) {
            return existing.op == rate.op && existing.params == rate.params &&
                   existing.encoding == rate.encoding && existing.accumulate == rate.accumulate;
          }))
        rates.push_back(rate);
    }
  }
}

TEST(PartitionTest, ExpertParallelCostKeepsEveryRoutedSlotOnEveryRank) {
  auto definition = moe::Def();
  definition.splits = definition.splits.first(1);  // whole-expert placement only
  auto model = moe::Model(true);
  model.instances.layers[0][0].def = &definition;
  auto topology = cost::Described(2, 1e30, 1e30);
  for (auto& device : topology.devices) device.performance->rates.clear();
  auto workload = cost::Work();
  workload.decode_share = 1;
  const StepShape shape{.phase = Phase::kDecode,
                        .segments = {{.rows = 1, .past = 63, .read_cells = 256, .outputs = 1}}};
  auto fragment =
      components::BuildComponent(model.instances.layers[0][0], shape, moe::Formats(), {});
  ASSERT_TRUE(fragment) << fragment.error();
  for (std::uint32_t ways : {1U, 2U}) {
    Assignment assignment{.topology = Uniform(ways, kAmple)};
    std::vector<std::uint32_t> group;
    for (std::uint32_t rank = 0; rank < ways; ++rank) group.push_back(rank);
    assignment.per_layer.push_back(
        {ComponentPlacement{.component = 1,
                            .def = &definition,
                            .split = ways == 1 ? SplitKind::kNone : SplitKind::kExperts,
                            .option = ways == 1 ? kWhole : std::uint8_t{0},
                            .devices = group}});
    auto partition = Partition(fragment->step.graph, assignment);
    ASSERT_TRUE(partition) << partition.error();
    for (const auto& device : partition->devices) AddSyntheticRates(topology, device.graph);
  }
  auto one = AssignPipeline(model, topology, workload, {.stages = {{0}}, .first_layer = {0}});
  ASSERT_TRUE(one) << one.error();
  // Determine exact EP capacity independently using the traffic-only inventory.
  auto capacity =
      AssignPipeline(model, Uniform(2, kAmple), workload, {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(capacity) << capacity.error();
  for (auto& device : topology.devices) device.memory = capacity->memory[0].second;
  auto experts =
      AssignPipeline(model, topology, workload, {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(experts) << experts.error();
  ASSERT_EQ(experts->per_layer[0][0].split, SplitKind::kExperts);
  const double routed = 3.0 * 2 * kWidth * moe::kExpertHidden * 3 / 1e3;
  EXPECT_NEAR(*one->decode_execution_seconds, routed, 1e-12);
  EXPECT_NEAR(*experts->decode_execution_seconds, routed, 1e-12);
  // Re-enable the column option. With identical bandwidth and a group
  // constrained to two devices, TP halves each active expert's weight read.
  definition.splits = moe::Def().splits;
  for (auto& device : topology.devices) {
    device.memory = kAmple;
    device.performance->memory_bytes_per_s = 1e3;
    for (auto& rate : device.performance->rates) rate.units_per_s = 1e30;
  }
  const auto tp =
      AssignPipeline(model, topology, workload, {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(tp) << tp.error();
  EXPECT_EQ(tp->per_layer[0][0].split, SplitKind::kColumns);
  // A column cut through a 16-channel input rotation excludes TP.
  auto& down = model.roles[1][moe::kDown].format;
  down = {.encoding = Encoding::kFitqTrellis,
          .params = {.fitq_code = format::FitqCode::kFq4p5,
                     .fitq_scale = format::AffineScale::kF32,
                     .rot_in = 16,
                     .rot_out = 1,
                     .unit_bits = 0x3DFCE181U,
                     .fitq_input_major = true},
          .layout = format::Layout::kFitqTiles,
          .shape = ir::ShapeOf({moe::kExpertHidden, kWidth, moe::kExperts})};
  for (auto& device : topology.devices) {
    auto& rates = device.performance->rates;
    auto rate =
        *std::ranges::find_if(rates, [](const auto& r) { return r.op.op == ir::Op::kMatMulId; });
    rate.encoding = Encoding::kFitqTrellis;
    rates.push_back(rate);
  }
  auto ep = AssignPipeline(model, topology, workload, {.stages = {{0, 1}}, .first_layer = {0}});
  ASSERT_TRUE(ep) << ep.error();
  EXPECT_EQ(ep->per_layer[0][0].split, SplitKind::kExperts);
}

TEST(PartitionTest, ExecutionSourceWorkIncludesFrameworkMasksAndActualNarrowing) {
  const Tiny tiny = TinyGemma(true);
  auto model = ModelOf(tiny.spec, 0, tiny.tensors);
  ASSERT_TRUE(model) << model.error();
  auto workload = cost::Work();
  auto topology = cost::Described(1, 1e3, 1e30);
  topology.devices[0].performance->rates.clear();
  auto layout = components::StageLayout(tiny.spec, 0, workload.context, workload.prefill_rows);
  ASSERT_TRUE(layout) << layout.error();
  for (const auto rows : {workload.prefill_rows, workload.decode_rows}) {
    const bool prefill = rows == workload.prefill_rows;
    const StepShape shape{.phase = prefill ? Phase::kPrefill : Phase::kDecode,
                          .segments = {{.rows = rows,
                                        .past = workload.context - rows,
                                        .read_cells = 256,
                                        .outputs = prefill ? 1U : rows}}};
    auto step =
        components::BuildStep(tiny.spec, 0, shape, {.tensors = tiny.tensors, .state = &*layout});
    ASSERT_TRUE(step) << step.error();
    AddSyntheticRates(topology, step->graph);
    for (const auto& node : step->graph.nodes()) {
      if (node.component == model->instances.output->index && node.key.op == ir::Op::kMatMul)
        EXPECT_EQ(step->graph.tensor(node.out[0]).ne(1), 1U);
    }
  }
  auto assignment = Assign(*model, topology, workload);
  ASSERT_TRUE(assignment) << assignment.error();
  ASSERT_TRUE(assignment->prefill_execution_seconds);
  EXPECT_GT(*assignment->prefill_execution_seconds, *assignment->decode_execution_seconds);
  // Mask construction must be priced, even though its nodes are framework
  // dependencies rather than members of the attention's component ordinal.
  std::erase_if(topology.devices[0].performance->rates,
                [](const auto& rate) { return rate.op.op == ir::Op::kMaskBuild; });
  auto missing = Assign(*model, topology, workload);
  ASSERT_FALSE(missing);
  EXPECT_NE(missing.error().find("mask_build"), std::string::npos);
}

TEST(PartitionTest, ExecutionCostsPreserveTheActualQuantizedCacheLayout) {
  std::array<double, 2> decode{};
  std::size_t encoding_index = 0;
  for (const auto encoding : {Encoding::kF16, Encoding::kQ8_0}) {
    SCOPED_TRACE(static_cast<unsigned>(encoding));
    // D64 is a supported quantized attention domain. The producer submits F32
    // rows, while the cache stores either dense F16 or GGML Q8_0 blocks.
    auto tiny = TinyGemma(true, Encoding::kF32, kHidden, 64, encoding);
    // Match all arithmetic across the representation comparison.
    for (auto& layer : tiny.spec.stages[0].layers)
      for (auto& param : layer.components[0].params)
        if (param.name == "softcap") param.value = R(0.0);
    auto model = ModelOf(tiny.spec, 0, tiny.tensors);
    ASSERT_TRUE(model) << model.error();
    const auto workload = cost::Work();
    auto topology = cost::Described(1, 1e6, 1e30);
    topology.devices[0].performance->rates.clear();
    auto layout = components::StageLayout(tiny.spec, 0, workload.context, workload.prefill_rows);
    ASSERT_TRUE(layout) << layout.error();
    std::size_t stores = 0;
    for (const auto rows : {workload.prefill_rows, workload.decode_rows}) {
      const bool prefill = rows == workload.prefill_rows;
      const StepShape shape{.phase = prefill ? Phase::kPrefill : Phase::kDecode,
                            .segments = {{.rows = rows,
                                          .past = workload.context - rows,
                                          .read_cells = 256,
                                          .outputs = prefill ? 1U : rows}}};
      auto step =
          components::BuildStep(tiny.spec, 0, shape, {.tensors = tiny.tensors, .state = &*layout});
      ASSERT_TRUE(step) << step.error();
      AddSyntheticRates(topology, step->graph);
      for (const auto& node : step->graph.nodes()) {
        if (node.key != ir::Primitive(ir::Op::kCacheStore)) continue;
        const auto& destination = step->graph.tensor(node.src[0]).format;
        const auto& submitted = step->graph.tensor(node.src[1]).format;
        EXPECT_EQ(destination.encoding, encoding);
        EXPECT_EQ(submitted.encoding, Encoding::kF32);
        auto written = destination;
        written.shape = submitted.shape;
        auto parts = format::PartsOf(written);
        ASSERT_TRUE(parts);
        if (encoding == Encoding::kQ8_0) {
          EXPECT_EQ(written.layout, format::Layout::kGgmlBlocks);
          EXPECT_EQ(parts->parts()[0].bytes, ir::Elements(submitted.shape) / 32 * 34);
        }
        ++stores;
      }
    }
    EXPECT_GT(stores, 0U);
    auto assignment = Assign(*model, topology, workload);
    ASSERT_TRUE(assignment) << assignment.error();
    ASSERT_TRUE(assignment->prefill_execution_seconds);
    ASSERT_TRUE(assignment->decode_execution_seconds);
    decode.at(encoding_index++) = *assignment->decode_execution_seconds;
  }
  EXPECT_GT(decode[0], decode[1]);  // Both cache reads and stores use their real representations.
}

TEST(PartitionTest, CapacityInventoryCannotWrapOrAliasConflictingFormats) {
  auto model = cost::Model(5);
  constexpr std::uint64_t width = std::uint64_t{1} << 30;
  for (auto& layer : model.instances.layers) layer[0].stage.width = width;
  for (auto& roles : model.roles) roles[0].format = Format(Encoding::kF32, {width, width});
  // Each tensor fits the byte type and each is distinct; their sum does not.
  EXPECT_FALSE(Assign(model, Uniform(1, std::numeric_limits<std::uint64_t>::max()), cost::Work()));
  model.instances.layers.resize(3);
  model.roles.resize(3);
  auto feasible =
      Assign(model, Uniform(1, std::numeric_limits<std::uint64_t>::max()), cost::Work());
  ASSERT_TRUE(feasible) << feasible.error();
  EXPECT_EQ(feasible->memory[0].second, 3 * (std::uint64_t{1} << 62));
  model = cost::Model(2);
  model.roles[1][0].name = model.roles[0][0].name;
  model.roles[1][0].format.encoding = Encoding::kF16;
  auto conflict = Assign(model, Uniform(1, kAmple), cost::Work());
  ASSERT_FALSE(conflict);
  EXPECT_NE(conflict.error().find("conflicting formats"), std::string::npos);
}

TEST(PartitionTest, M35AttentionComponentsExposeValidHeadSplitsForMultiDeviceAssignment) {
  for (const std::string_view kind :
       {"attention.mla", "attention.kda", "attention.mamba2", "attention.gdn"}) {
    SCOPED_TRACE(kind);
    const auto* def = components::Find(kind, 1);
    ASSERT_NE(def, nullptr);
    EXPECT_FALSE(def->splits.empty());
    for (const auto& split : def->splits) {
      EXPECT_EQ(split.kind, SplitKind::kHeads);
      EXPECT_EQ(split.collective, ir::Op::kAllReduce);
      EXPECT_NE(split.units, nullptr);
      EXPECT_EQ(split.weights.size(), def->roles.size());
    }
  }

  std::size_t checked = 0;
  const auto verify_tp = [&checked](
                             std::string_view label, std::uint32_t tp,
                             const spec::ComponentRef& comp, std::vector<BoundTensor> layer_tensors,
                             std::vector<std::string> folds = {}, bool divides = true,
                             components::MlaPrefill prefill = components::MlaPrefill::kAbsorbed) {
    SCOPED_TRACE(label);
    ++checked;
    spec::ModelSpec s;
    s.pipeline = spec::PipelineKind::kLlm;
    spec::Stage stage{
        .name = "target", .role = spec::StageRole::kTarget, .artifact = 0, .context = kContext};
    stage.folds = std::move(folds);
    stage.embedding = C("embedding.token", {P("scale", R(1.0))}, {{"table", "token_embd.weight"}});
    stage.stream = {.streams = 1, .width = 64, .mixing = std::nullopt};
    stage.heads.final_norm = C("norm.rms", {P("eps", R(1e-6))}, {{"weight", "output_norm.weight"}});
    stage.heads.output = C("head.linear", {}, {{"weight", "output.weight"}});
    spec::Layer l;
    l.components.push_back(comp);
    stage.layers.push_back(std::move(l));
    s.stages.push_back(std::move(stage));
    spec::Canonicalize(s);

    std::vector<BoundTensor> tensors{
        {.name = "token_embd.weight", .format = Format(Encoding::kF32, {64, kVocab})},
        {.name = "output_norm.weight", .format = Format(Encoding::kF32, {64})},
        {.name = "output.weight", .format = Format(Encoding::kF32, {64, kVocab})},
    };
    for (auto& bt : layer_tensors) tensors.push_back(std::move(bt));

    const auto valid = components::ValidateSpec(s, tensors);
    ASSERT_TRUE(valid.has_value()) << valid.error();
    auto model = ModelOf(s, 0, tensors);
    ASSERT_TRUE(model.has_value()) << model.error();
    std::vector<std::uint32_t> stage_devs(tp);
    for (std::uint32_t d = 0; d < tp; ++d) stage_devs[d] = d;
    auto a = AssignPipeline(*model, Uniform(tp, kAmple), Mix(),
                            {.stages = {stage_devs}, .first_layer = {0}});
    ASSERT_TRUE(a.has_value()) << a.error();
    ASSERT_EQ(a->per_layer.size(), 1U);
    ASSERT_EQ(a->per_layer[0].size(), 1U);
    if (!divides) {
      // The unit count does not divide the ways: the planner refuses the
      // split honestly and the layer runs whole on every device.
      EXPECT_EQ(a->per_layer[0][0].split, SplitKind::kNone);
      Tiny whole{.spec = std::move(s), .tensors = std::move(tensors)};
      TinySteps(whole, *a, 5e-3);
      return;
    }
    EXPECT_EQ(a->per_layer[0][0].split, SplitKind::kHeads);

    const bool expanded = prefill == components::MlaPrefill::kExpanded;
    const auto layout = components::StageLayout(s, 0, kContext, expanded ? kContext : kMaxRows);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const StepShape shape{.segments = {Seg(0, expanded ? kContext : 4, 0, 1)}};
    auto step = components::BuildStep(s, 0, shape, {.tensors = tensors, .state = &*layout},
                                      {.mla_prefill = prefill});
    ASSERT_TRUE(step.has_value()) << step.error();
    auto part = Partition(step->graph, *a);
    ASSERT_TRUE(part.has_value()) << part.error();
    ASSERT_EQ(part->devices.size(), tp);

    if (expanded) {
      // The placement model counts the output reduction. Partial groups
      // also gather the full query once, one half per link on TP2.
      const auto base = ModelTraffic(*model, *a, shape.rows(), shape.outputs());
      const auto query = shape.rows() * 32U * 32U * sizeof(float);
      const auto& link = a->topology.links.front();
      EXPECT_EQ(part->traffic.bytes, base.bytes + query);
      EXPECT_NEAR(
          part->traffic.seconds,
          base.seconds + link.latency_s + static_cast<double>(query) / (2 * link.bytes_per_s),
          1e-12);
    }
    const auto* def = components::Find(comp.kind, comp.version);
    ASSERT_NE(def, nullptr);
    const auto& split_opt = def->splits[a->per_layer[0][0].option];

    for (DeviceGraph& dg : part->devices) {
      for (const components::StepWeight& sw : step->weights) {
        if (sw.ref.component != 1) continue;
        const auto& rs = split_opt.weights[sw.ref.role];
        if (def->roles[sw.ref.role].name == "kv_b" && split_opt.state.empty()) {
          EXPECT_EQ(rs.dim, 0xFF);
          EXPECT_EQ(rs.view_dim, 1);
          auto leaf = std::ranges::find(dg.leaves, sw.tensor, &LeafBinding::source);
          ASSERT_NE(leaf, dg.leaves.end());
          EXPECT_EQ(leaf->slice.parts, 1U);
          if (expanded) {
            // Force partial groups. A fallback to absorbed MLA must fail this test.
            unsigned groups = 0;
            for (const auto& node : step->graph.nodes()) {
              if (node.key.op != ir::Op::kView || node.src[0] != sw.tensor) continue;
              const auto& rows = step->graph.tensor(node.out[0]);
              if (rows.shape().rank == 2 && rows.ne(1) < step->graph.tensor(sw.tensor).ne(1))
                ++groups;
            }
            EXPECT_GT(groups, 1U);
            continue;
          }
          bool local_view = false;
          for (const auto& node : dg.graph.nodes()) {
            if (node.key.op != ir::Op::kView || node.src[0] != leaf->local) continue;
            const auto& view = dg.graph.tensor(node.out[0]);
            if (view.shape().rank != 2) continue;
            EXPECT_EQ(view.nb, ir::NaturalStrides(view.format));
            local_view = true;
          }
          EXPECT_TRUE(local_view);
        }
        if (rs.dim == 0xFF) continue;
        bool found = false;
        for (const LeafBinding& lb : dg.leaves) {
          if (lb.source == sw.tensor) {
            found = true;
            EXPECT_EQ(lb.slice.parts, tp)
                << "role " << def->roles[sw.ref.role].name << " on device " << dg.device;
          }
        }
        EXPECT_TRUE(found) << "role " << def->roles[sw.ref.role].name;
      }
      for (const components::StepState& ss : step->state) {
        bool should_split = false;
        for (const auto& st_split : split_opt.state) {
          if (st_split.tensor == ss.ref.tensor && st_split.dim != 0xFF) should_split = true;
        }
        if (!should_split) continue;
        bool found = false;
        for (const LeafBinding& lb : dg.leaves) {
          if (lb.source == ss.tensor) {
            found = true;
            EXPECT_EQ(lb.slice.parts, tp)
                << "state " << ss.ref.tensor << " on device " << dg.device;
          }
        }
        EXPECT_TRUE(found) << "state " << ss.ref.tensor;
      }
      std::size_t all_reduce = 0;
      std::size_t all_gather = 0;
      for (const ir::Node& n : dg.graph.nodes()) {
        if (n.key.op == ir::Op::kAllReduce) ++all_reduce;
        if (n.key.op == ir::Op::kAllGather) ++all_gather;
      }
      EXPECT_EQ(all_reduce, 1U) << "device " << dg.device;
      EXPECT_EQ(all_gather, expanded ? 1U : 0U) << "device " << dg.device;
      if (expanded) {
        auto slices = LocalSlices(*model, *a, dg.device);
        ASSERT_TRUE(slices) << slices.error();
        EXPECT_FALSE(slices->contains("blk.0.attn_kv_b.weight"));
        // Mirror activation's fits_weight check against the assigned resources.
        std::map<std::string, std::uint64_t> bound;
        std::uint64_t charge = 0;
        for (const auto& item : layout->items) charge += item.bytes;
        for (const auto& tensor : tensors) {
          const auto it = slices->find(tensor.name);
          const auto parts = it == slices->end() ? 1U : it->second.bands;
          bound[tensor.name] = ir::Elements(tensor.format.shape) * sizeof(float) / parts;
          charge += bound.at(tensor.name);
        }
        EXPECT_EQ(a->memory.at(dg.device).second, charge);
        auto local = LocalStep(*step, dg, part->outputs);
        ASSERT_TRUE(local) << local.error();
        for (const auto& weight : local->weights) {
          auto extents = format::PartsOf(local->graph.tensor(weight.tensor).format);
          ASSERT_TRUE(extents);
          ASSERT_EQ(extents->parts().size(), 1U);
          EXPECT_EQ(extents->parts().front().bytes, bound.at(weight.parts.front().first));
        }
      }
    }

    Tiny tiny{.spec = std::move(s), .tensors = std::move(tensors)};
    TinySteps(tiny, *a, 5e-3, comp.kind == "attention.kda", false, prefill);
  };
  const auto verify_tp2 = [&](std::string_view label, const spec::ComponentRef& comp,
                              std::vector<BoundTensor> layer_tensors,
                              std::vector<std::string> folds = {}) {
    verify_tp(label, 2, comp, std::move(layer_tensors), std::move(folds));
  };

  // 1. attention.mla (expanded)
  verify_tp2(
      "attention.mla (expanded)",
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
         P("kv_lora_rank", I(16)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)),
         P("v_dim", I(16)), P("cache", N("expanded")), P("split_kv_b", ParamValue(true))},
        {{"norm", "blk.0.attn_norm.weight"},
         {"q_a", "blk.0.attn_q_a.weight"},
         {"q_a_norm", "blk.0.attn_q_a_norm.weight"},
         {"q_b", "blk.0.attn_q_b.weight"},
         {"kv_a", "blk.0.attn_kv_a_mqa.weight"},
         {"kv_a_norm", "blk.0.attn_kv_a_norm.weight"},
         {"k_b", "blk.0.attn_k_b.weight"},
         {"v_b", "blk.0.attn_v_b.weight"},
         {"output", "blk.0.attn_output.weight"}}),
      {
          {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
          {.name = "blk.0.attn_q_a.weight", .format = Format(Encoding::kF32, {64, 16})},
          {.name = "blk.0.attn_q_a_norm.weight", .format = Format(Encoding::kF32, {16})},
          {.name = "blk.0.attn_q_b.weight", .format = Format(Encoding::kF32, {16, 128})},
          {.name = "blk.0.attn_kv_a_mqa.weight", .format = Format(Encoding::kF32, {64, 32})},
          {.name = "blk.0.attn_kv_a_norm.weight", .format = Format(Encoding::kF32, {16})},
          {.name = "blk.0.attn_k_b.weight", .format = Format(Encoding::kF32, {16, 16, 4})},
          {.name = "blk.0.attn_v_b.weight", .format = Format(Encoding::kF32, {16, 16, 4})},
          {.name = "blk.0.attn_output.weight", .format = Format(Encoding::kF32, {64, 64})},
      });

  // 2. attention.mla (latent)
  verify_tp2(
      "attention.mla (latent)",
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("q_lora_rank", I(16)),
         P("kv_lora_rank", I(16)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)),
         P("v_dim", I(16)), P("cache", N("latent")), P("split_kv_b", ParamValue(true))},
        {{"norm", "blk.0.attn_norm.weight"},
         {"q_a", "blk.0.attn_q_a.weight"},
         {"q_a_norm", "blk.0.attn_q_a_norm.weight"},
         {"q_b", "blk.0.attn_q_b.weight"},
         {"kv_a", "blk.0.attn_kv_a_mqa.weight"},
         {"kv_a_norm", "blk.0.attn_kv_a_norm.weight"},
         {"k_b", "blk.0.attn_k_b.weight"},
         {"v_b", "blk.0.attn_v_b.weight"},
         {"output", "blk.0.attn_output.weight"}}),
      {
          {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
          {.name = "blk.0.attn_q_a.weight", .format = Format(Encoding::kF32, {64, 16})},
          {.name = "blk.0.attn_q_a_norm.weight", .format = Format(Encoding::kF32, {16})},
          {.name = "blk.0.attn_q_b.weight", .format = Format(Encoding::kF32, {16, 128})},
          {.name = "blk.0.attn_kv_a_mqa.weight", .format = Format(Encoding::kF32, {64, 32})},
          {.name = "blk.0.attn_kv_a_norm.weight", .format = Format(Encoding::kF32, {16})},
          {.name = "blk.0.attn_k_b.weight", .format = Format(Encoding::kF32, {16, 16, 4})},
          {.name = "blk.0.attn_v_b.weight", .format = Format(Encoding::kF32, {16, 16, 4})},
          {.name = "blk.0.attn_output.weight", .format = Format(Encoding::kF32, {64, 64})},
      });

  // Merged KV-B also serves expanded prefill groups that span rank boundaries.
  for (auto mode : {components::MlaPrefill::kAbsorbed, components::MlaPrefill::kExpanded}) {
    SCOPED_TRACE(mode == components::MlaPrefill::kExpanded ? "grouped expanded" : "absorbed");
    verify_tp(
        "attention.mla (latent, merged TP2)", 2,
        C("attention.mla",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(32)), P("q_lora_rank", I(16)),
           P("kv_lora_rank", I(16)), P("qk_nope_dim", I(16)), P("qk_rope_dim", I(16)),
           P("v_dim", I(16)), P("cache", N("latent")), P("split_kv_b", ParamValue(false))},
          {{"norm", "blk.0.attn_norm.weight"},
           {"q_a", "blk.0.attn_q_a.weight"},
           {"q_a_norm", "blk.0.attn_q_a_norm.weight"},
           {"q_b", "blk.0.attn_q_b.weight"},
           {"kv_a", "blk.0.attn_kv_a_mqa.weight"},
           {"kv_a_norm", "blk.0.attn_kv_a_norm.weight"},
           {"kv_b", "blk.0.attn_kv_b.weight"},
           {"output", "blk.0.attn_output.weight"}}),
        {
            {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
            {.name = "blk.0.attn_q_a.weight", .format = Format(Encoding::kF32, {64, 16})},
            {.name = "blk.0.attn_q_a_norm.weight", .format = Format(Encoding::kF32, {16})},
            {.name = "blk.0.attn_q_b.weight", .format = Format(Encoding::kF32, {16, 1024})},
            {.name = "blk.0.attn_kv_a_mqa.weight", .format = Format(Encoding::kF32, {64, 32})},
            {.name = "blk.0.attn_kv_a_norm.weight", .format = Format(Encoding::kF32, {16})},
            {.name = "blk.0.attn_kv_b.weight", .format = Format(Encoding::kF32, {16, 1024})},
            {.name = "blk.0.attn_output.weight", .format = Format(Encoding::kF32, {512, 64})},
        },
        {}, true, mode);
  }

  // 3. attention.kda
  verify_tp2("attention.kda",
             C("attention.kda",
               {P("placement", N("pre")), P("output_gate", N("sigmoid")), P("eps", R(1e-6)),
                P("heads", I(4)), P("head_dim", I(16)), P("conv", I(4)), P("f_rank", I(16)),
                P("g_rank", I(16)), P("a_log", ParamValue(false))},
               {{"input_norm", "blk.0.attn_norm.weight"},
                {"q", "blk.0.attn_q.weight"},
                {"k", "blk.0.attn_k.weight"},
                {"v", "blk.0.attn_v.weight"},
                {"q_conv", "blk.0.ssm_q_conv.weight"},
                {"k_conv", "blk.0.ssm_k_conv.weight"},
                {"v_conv", "blk.0.ssm_v_conv.weight"},
                {"f_a", "blk.0.ssm_f_a.weight"},
                {"f_b", "blk.0.ssm_f_b.weight"},
                {"dt_bias", "blk.0.ssm_dt.bias"},
                {"a", "blk.0.ssm_a"},
                {"beta", "blk.0.ssm_beta.weight"},
                {"g_a", "blk.0.ssm_g_a.weight"},
                {"g_b", "blk.0.ssm_g_b.weight"},
                {"norm", "blk.0.ssm_norm.weight"},
                {"output", "blk.0.attn_output.weight"}}),
             {
                 {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
                 {.name = "blk.0.attn_q.weight", .format = Format(Encoding::kF32, {64, 64})},
                 {.name = "blk.0.attn_k.weight", .format = Format(Encoding::kF32, {64, 64})},
                 {.name = "blk.0.attn_v.weight", .format = Format(Encoding::kF32, {64, 64})},
                 {.name = "blk.0.ssm_q_conv.weight", .format = Format(Encoding::kF32, {4, 64})},
                 {.name = "blk.0.ssm_k_conv.weight", .format = Format(Encoding::kF32, {4, 64})},
                 {.name = "blk.0.ssm_v_conv.weight", .format = Format(Encoding::kF32, {4, 64})},
                 {.name = "blk.0.ssm_f_a.weight", .format = Format(Encoding::kF32, {64, 16})},
                 {.name = "blk.0.ssm_f_b.weight", .format = Format(Encoding::kF32, {16, 64})},
                 {.name = "blk.0.ssm_dt.bias", .format = Format(Encoding::kF32, {64})},
                 {.name = "blk.0.ssm_a", .format = Format(Encoding::kF32, {4})},
                 {.name = "blk.0.ssm_beta.weight", .format = Format(Encoding::kF32, {64, 4})},
                 {.name = "blk.0.ssm_g_a.weight", .format = Format(Encoding::kF32, {64, 16})},
                 {.name = "blk.0.ssm_g_b.weight", .format = Format(Encoding::kF32, {16, 64})},
                 {.name = "blk.0.ssm_norm.weight", .format = Format(Encoding::kF32, {16})},
                 {.name = "blk.0.attn_output.weight", .format = Format(Encoding::kF32, {64, 64})},
             },
             {"ssm.a_neg_exp"});

  // 3. attention.kda
  verify_tp2("KdaFusedQkvHeadSplit",
             C("attention.kda",
               {P("placement", N("pre")), P("output_gate", N("sigmoid")), P("eps", R(1e-6)),
                P("fused_qkv", true), P("heads", I(4)), P("head_dim", I(16)), P("conv", I(4)),
                P("f_rank", I(16)), P("g_rank", I(16)), P("a_log", ParamValue(false))},
               {{"input_norm", "blk.0.attn_norm.weight"},
                {"qkv", "qkv"},
                {"conv", "conv"},
                {"f_a", "blk.0.ssm_f_a.weight"},
                {"f_b", "blk.0.ssm_f_b.weight"},
                {"dt_bias", "blk.0.ssm_dt.bias"},
                {"a", "blk.0.ssm_a"},
                {"beta", "blk.0.ssm_beta.weight"},
                {"g_a", "blk.0.ssm_g_a.weight"},
                {"g_b", "blk.0.ssm_g_b.weight"},
                {"norm", "blk.0.ssm_norm.weight"},
                {"output", "blk.0.attn_output.weight"}}),
             {
                 {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
                 {.name = "qkv", .format = Format(Encoding::kF32, {64, 192})},
                 {.name = "conv", .format = Format(Encoding::kF32, {4, 192})},
                 {.name = "blk.0.ssm_f_a.weight", .format = Format(Encoding::kF32, {64, 16})},
                 {.name = "blk.0.ssm_f_b.weight", .format = Format(Encoding::kF32, {16, 64})},
                 {.name = "blk.0.ssm_dt.bias", .format = Format(Encoding::kF32, {64})},
                 {.name = "blk.0.ssm_a", .format = Format(Encoding::kF32, {4})},
                 {.name = "blk.0.ssm_beta.weight", .format = Format(Encoding::kF32, {64, 4})},
                 {.name = "blk.0.ssm_g_a.weight", .format = Format(Encoding::kF32, {64, 16})},
                 {.name = "blk.0.ssm_g_b.weight", .format = Format(Encoding::kF32, {16, 64})},
                 {.name = "blk.0.ssm_norm.weight", .format = Format(Encoding::kF32, {16})},
                 {.name = "blk.0.attn_output.weight", .format = Format(Encoding::kF32, {64, 64})},
             },
             {"ssm.a_neg_exp"});

  // 4. attention.mamba2
  verify_tp2("attention.mamba2",
             C("attention.mamba2",
               {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("head_dim", I(16)),
                P("state_size", I(16)), P("groups", I(2)), P("conv", I(4)),
                P("a_log", ParamValue(false)), P("conv_bias", ParamValue(false))},
               {{"input_norm", "blk.0.attn_norm.weight"},
                {"in_proj", "blk.0.ssm_in.weight"},
                {"conv", "blk.0.ssm_conv1d.weight"},
                {"dt_bias", "blk.0.ssm_dt.bias"},
                {"a", "blk.0.ssm_a"},
                {"d", "blk.0.ssm_d"},
                {"norm", "blk.0.ssm_norm.weight"},
                {"output", "blk.0.ssm_out.weight"}}),
             {
                 {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
                 {.name = "blk.0.ssm_in.weight", .format = Format(Encoding::kF32, {64, 196})},
                 {.name = "blk.0.ssm_conv1d.weight", .format = Format(Encoding::kF32, {4, 128})},
                 {.name = "blk.0.ssm_dt.bias", .format = Format(Encoding::kF32, {4})},
                 {.name = "blk.0.ssm_a", .format = Format(Encoding::kF32, {4})},
                 {.name = "blk.0.ssm_d", .format = Format(Encoding::kF32, {4})},
                 {.name = "blk.0.ssm_norm.weight", .format = Format(Encoding::kF32, {64})},
                 {.name = "blk.0.ssm_out.weight", .format = Format(Encoding::kF32, {64, 64})},
             });

  // 5. attention.gdn
  verify_tp2("attention.gdn",
             C("attention.gdn",
               {P("placement", N("pre")), P("output_gate", N("silu")), P("eps", R(1e-6)),
                P("k_heads", I(2)), P("v_heads", I(4)), P("head_dim", I(16)), P("conv", I(4)),
                P("a_log", ParamValue(false))},
               {{"input_norm", "blk.0.attn_norm.weight"},
                {"qkv", "blk.0.attn_qkv.weight"},
                {"gate", "blk.0.attn_gate.weight"},
                {"beta", "blk.0.ssm_beta.weight"},
                {"alpha", "blk.0.ssm_alpha.weight"},
                {"dt_bias", "blk.0.ssm_dt.bias"},
                {"a", "blk.0.ssm_a"},
                {"conv", "blk.0.ssm_conv1d.weight"},
                {"norm", "blk.0.ssm_norm.weight"},
                {"output", "blk.0.ssm_out.weight"}}),
             {
                 {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
                 {.name = "blk.0.attn_qkv.weight", .format = Format(Encoding::kF32, {64, 128})},
                 {.name = "blk.0.attn_gate.weight", .format = Format(Encoding::kF32, {64, 64})},
                 {.name = "blk.0.ssm_beta.weight", .format = Format(Encoding::kF32, {64, 4})},
                 {.name = "blk.0.ssm_alpha.weight", .format = Format(Encoding::kF32, {64, 4})},
                 {.name = "blk.0.ssm_dt.bias", .format = Format(Encoding::kF32, {4})},
                 {.name = "blk.0.ssm_a", .format = Format(Encoding::kF32, {4})},
                 {.name = "blk.0.ssm_conv1d.weight", .format = Format(Encoding::kF32, {4, 128})},
                 {.name = "blk.0.ssm_norm.weight", .format = Format(Encoding::kF32, {16})},
                 {.name = "blk.0.ssm_out.weight", .format = Format(Encoding::kF32, {64, 64})},
             },
             {"gdn.value_heads_tiled", "ssm.a_neg_exp"});

  for (const auto [k_heads, v_heads] : {std::pair{16U, 48U}, std::pair{16U, 32U}}) {
    for (const std::uint32_t tp : {2U, 4U}) {
      const std::uint32_t hd = 4;
      const std::uint32_t qk_dim = k_heads * hd;
      const std::uint32_t v_dim = v_heads * hd;
      const std::uint32_t qkv_dim = (2 * qk_dim) + v_dim;
      verify_tp(
          std::format("attention.gdn (k_heads={}, v_heads={}, tp={})", k_heads, v_heads, tp), tp,
          C("attention.gdn",
            {P("placement", N("pre")), P("output_gate", N("silu")), P("eps", R(1e-6)),
             P("k_heads", I(k_heads)), P("v_heads", I(v_heads)), P("head_dim", I(hd)),
             P("conv", I(4)), P("a_log", ParamValue(false))},
            {{"input_norm", "blk.0.attn_norm.weight"},
             {"qkv", "blk.0.attn_qkv.weight"},
             {"gate", "blk.0.attn_gate.weight"},
             {"beta", "blk.0.ssm_beta.weight"},
             {"alpha", "blk.0.ssm_alpha.weight"},
             {"dt_bias", "blk.0.ssm_dt.bias"},
             {"a", "blk.0.ssm_a"},
             {"conv", "blk.0.ssm_conv1d.weight"},
             {"norm", "blk.0.ssm_norm.weight"},
             {"output", "blk.0.ssm_out.weight"}}),
          {
              {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
              {.name = "blk.0.attn_qkv.weight", .format = Format(Encoding::kF32, {64, qkv_dim})},
              {.name = "blk.0.attn_gate.weight", .format = Format(Encoding::kF32, {64, v_dim})},
              {.name = "blk.0.ssm_beta.weight", .format = Format(Encoding::kF32, {64, v_heads})},
              {.name = "blk.0.ssm_alpha.weight", .format = Format(Encoding::kF32, {64, v_heads})},
              {.name = "blk.0.ssm_dt.bias", .format = Format(Encoding::kF32, {v_heads})},
              {.name = "blk.0.ssm_a", .format = Format(Encoding::kF32, {v_heads})},
              {.name = "blk.0.ssm_conv1d.weight", .format = Format(Encoding::kF32, {4, qkv_dim})},
              {.name = "blk.0.ssm_norm.weight", .format = Format(Encoding::kF32, {hd})},
              {.name = "blk.0.ssm_out.weight", .format = Format(Encoding::kF32, {v_dim, 64})},
          },
          {"gdn.value_heads_tiled", "ssm.a_neg_exp"});
    }
  }

  // Real head and group counts from the archived configs, with small
  // head_dim/state sizes so the CPU reference stays fast. Tolerance 5e-3
  // (the cases above), declared before the first run.
  //  - MLA: Kimi-Linear-48B-A3B (GGUF attention.head_count 32) and
  //    GLM-5.3-Flash (text_config.num_attention_heads 64).
  //  - KDA: Kimi-Linear (kda heads 32) and GLM-5.3-Flash
  //    (linear_attn_config.num_heads 64).
  //  - Mamba2: NVIDIA-Nemotron-3.5-Lightning-30B (mamba_num_heads 64,
  //    n_groups 8) and Nemotron-3-Super-120B (128 heads, 8 groups).
  // TP=2 and 4 divide every count; TP=3 divides none, so each is refused
  // (SplitKind::kNone) and the layer runs whole on every device.
  for (const std::uint32_t tp : {2U, 4U, 3U}) {
    const bool divides = tp != 3;
    for (const std::uint32_t heads : {32U, 64U}) {
      for (const char* cache : {"expanded", "latent"}) {
        const std::uint32_t r = 16;
        verify_tp(
            std::format("attention.mla ({}, heads={}, tp={})", cache, heads, tp), tp,
            C("attention.mla",
              {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(heads)),
               P("q_lora_rank", I(r)), P("kv_lora_rank", I(r)), P("qk_nope_dim", I(r)),
               P("qk_rope_dim", I(r)), P("v_dim", I(r)), P("cache", N(cache)),
               P("split_kv_b", ParamValue(true))},
              {{"norm", "blk.0.attn_norm.weight"},
               {"q_a", "blk.0.attn_q_a.weight"},
               {"q_a_norm", "blk.0.attn_q_a_norm.weight"},
               {"q_b", "blk.0.attn_q_b.weight"},
               {"kv_a", "blk.0.attn_kv_a_mqa.weight"},
               {"kv_a_norm", "blk.0.attn_kv_a_norm.weight"},
               {"k_b", "blk.0.attn_k_b.weight"},
               {"v_b", "blk.0.attn_v_b.weight"},
               {"output", "blk.0.attn_output.weight"}}),
            {
                {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
                {.name = "blk.0.attn_q_a.weight", .format = Format(Encoding::kF32, {64, r})},
                {.name = "blk.0.attn_q_a_norm.weight", .format = Format(Encoding::kF32, {r})},
                {.name = "blk.0.attn_q_b.weight",
                 .format = Format(Encoding::kF32, {r, heads * 2 * r})},
                {.name = "blk.0.attn_kv_a_mqa.weight",
                 .format = Format(Encoding::kF32, {64, 2 * r})},
                {.name = "blk.0.attn_kv_a_norm.weight", .format = Format(Encoding::kF32, {r})},
                {.name = "blk.0.attn_k_b.weight", .format = Format(Encoding::kF32, {r, r, heads})},
                {.name = "blk.0.attn_v_b.weight", .format = Format(Encoding::kF32, {r, r, heads})},
                {.name = "blk.0.attn_output.weight",
                 .format = Format(Encoding::kF32, {heads * r, 64})},
            },
            {}, divides);
      }

      const std::uint32_t hd = 4;
      const std::uint32_t dim = heads * hd;
      verify_tp(
          std::format("attention.kda (heads={}, tp={})", heads, tp), tp,
          C("attention.kda",
            {P("placement", N("pre")), P("output_gate", N("sigmoid")), P("eps", R(1e-6)),
             P("heads", I(heads)), P("head_dim", I(hd)), P("conv", I(4)), P("f_rank", I(16)),
             P("g_rank", I(16)), P("a_log", ParamValue(false))},
            {{"input_norm", "blk.0.attn_norm.weight"},
             {"q", "blk.0.attn_q.weight"},
             {"k", "blk.0.attn_k.weight"},
             {"v", "blk.0.attn_v.weight"},
             {"q_conv", "blk.0.ssm_q_conv.weight"},
             {"k_conv", "blk.0.ssm_k_conv.weight"},
             {"v_conv", "blk.0.ssm_v_conv.weight"},
             {"f_a", "blk.0.ssm_f_a.weight"},
             {"f_b", "blk.0.ssm_f_b.weight"},
             {"dt_bias", "blk.0.ssm_dt.bias"},
             {"a", "blk.0.ssm_a"},
             {"beta", "blk.0.ssm_beta.weight"},
             {"g_a", "blk.0.ssm_g_a.weight"},
             {"g_b", "blk.0.ssm_g_b.weight"},
             {"norm", "blk.0.ssm_norm.weight"},
             {"output", "blk.0.attn_output.weight"}}),
          {
              {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
              {.name = "blk.0.attn_q.weight", .format = Format(Encoding::kF32, {64, dim})},
              {.name = "blk.0.attn_k.weight", .format = Format(Encoding::kF32, {64, dim})},
              {.name = "blk.0.attn_v.weight", .format = Format(Encoding::kF32, {64, dim})},
              {.name = "blk.0.ssm_q_conv.weight", .format = Format(Encoding::kF32, {4, dim})},
              {.name = "blk.0.ssm_k_conv.weight", .format = Format(Encoding::kF32, {4, dim})},
              {.name = "blk.0.ssm_v_conv.weight", .format = Format(Encoding::kF32, {4, dim})},
              {.name = "blk.0.ssm_f_a.weight", .format = Format(Encoding::kF32, {64, 16})},
              {.name = "blk.0.ssm_f_b.weight", .format = Format(Encoding::kF32, {16, dim})},
              {.name = "blk.0.ssm_dt.bias", .format = Format(Encoding::kF32, {dim})},
              {.name = "blk.0.ssm_a", .format = Format(Encoding::kF32, {heads})},
              {.name = "blk.0.ssm_beta.weight", .format = Format(Encoding::kF32, {64, heads})},
              {.name = "blk.0.ssm_g_a.weight", .format = Format(Encoding::kF32, {64, 16})},
              {.name = "blk.0.ssm_g_b.weight", .format = Format(Encoding::kF32, {16, dim})},
              {.name = "blk.0.ssm_norm.weight", .format = Format(Encoding::kF32, {hd})},
              {.name = "blk.0.attn_output.weight", .format = Format(Encoding::kF32, {dim, 64})},
          },
          {"ssm.a_neg_exp"}, divides);
    }

    for (const std::uint32_t heads : {64U, 128U}) {
      const std::uint32_t hd = 4;
      const std::uint32_t state = 4;
      const std::uint32_t groups = 8;
      const std::uint32_t inner = heads * hd;
      const std::uint32_t conv_ch = inner + 2 * groups * state;
      const std::uint32_t in_proj = inner + conv_ch + heads;
      verify_tp(
          std::format("attention.mamba2 (heads={}, groups={}, tp={})", heads, groups, tp), tp,
          C("attention.mamba2",
            {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(heads)),
             P("head_dim", I(hd)), P("state_size", I(state)), P("groups", I(groups)),
             P("conv", I(4)), P("a_log", ParamValue(false)), P("conv_bias", ParamValue(false))},
            {{"input_norm", "blk.0.attn_norm.weight"},
             {"in_proj", "blk.0.ssm_in.weight"},
             {"conv", "blk.0.ssm_conv1d.weight"},
             {"dt_bias", "blk.0.ssm_dt.bias"},
             {"a", "blk.0.ssm_a"},
             {"d", "blk.0.ssm_d"},
             {"norm", "blk.0.ssm_norm.weight"},
             {"output", "blk.0.ssm_out.weight"}}),
          {
              {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
              {.name = "blk.0.ssm_in.weight", .format = Format(Encoding::kF32, {64, in_proj})},
              {.name = "blk.0.ssm_conv1d.weight", .format = Format(Encoding::kF32, {4, conv_ch})},
              {.name = "blk.0.ssm_dt.bias", .format = Format(Encoding::kF32, {heads})},
              {.name = "blk.0.ssm_a", .format = Format(Encoding::kF32, {heads})},
              {.name = "blk.0.ssm_d", .format = Format(Encoding::kF32, {heads})},
              {.name = "blk.0.ssm_norm.weight", .format = Format(Encoding::kF32, {inner})},
              {.name = "blk.0.ssm_out.weight", .format = Format(Encoding::kF32, {inner, 64})},
          },
          {}, divides);
    }
  }

  // Exercise the actual emitters, including cache updates and grouped output.
  for (bool mqa : {false, true}) {
    auto comp = mqa ? C("attention.mqa",
                        {P("placement", N("pre")), P("cache", N("ring")), P("eps", R(1e-6)),
                         P("head_dim", I(32)), P("heads", I(4)), P("o_groups", I(2)),
                         P("o_rank", I(16)), P("q_rank", I(16)), P("rope_base", R(10000)),
                         P("rope_dims", I(16)), P("window", I(64))},
                        {})
                    : C("attention.dsa",
                        {P("eps", R(1e-5)), P("fp8_indexer", false), P("head_dim", I(32)),
                         P("heads", I(4)), P("index_dim", I(32)), P("indexer_eps", R(1e-6)),
                         P("indexer_heads", I(2)), P("kv_encoding", N("f16")), P("kv_heads", I(1)),
                         P("sharing", N("full")), P("top_k", I(16))},
                        {});
    std::ranges::sort(comp.params, {}, &Param::name);
    const auto* def = components::Find(comp.kind, 1);
    ASSERT_NE(def, nullptr);
    auto params = components::Params::Of(def->params, comp);
    ASSERT_TRUE(params) << params.error();
    components::Instance in{.def = def,
                            .ref = &comp,
                            .params = *params,
                            .stage = {.width = 64, .context = kContext, .streams = 1}};
    auto shapes = def->shapes(in);
    ASSERT_TRUE(shapes) << shapes.error();
    std::vector<BoundTensor> tensors;
    for (const auto& role : *shapes) {
      std::string name(def->roles[role.role].name);
      comp.weights.push_back({.role = name, .tensor = name, .part = format::PartRole::kData});
      tensors.push_back(
          {.name = name, .format = ir::Dense(Encoding::kF32, {.ne = role.ne, .rank = role.rank})});
    }
    verify_tp2(comp.kind, comp, std::move(tensors));
    if (!mqa) {
      std::ranges::find(comp.params, "kv_encoding", &Param::name)->value = N("fp8_ds");
      auto fp8 = components::Params::Of(def->params, comp);
      ASSERT_TRUE(fp8) << fp8.error();
      in.params = *fp8;
      EXPECT_EQ(def->splits[0].units(in), 0U);
    }
  }

  // 10 single-TP2 cases, 4 GDN, and per ways (2, 4, 3): MLA 2 heads x 2
  // caches, KDA 2 heads, Mamba2 2 heads.
  EXPECT_EQ(checked, 10U + 4U + (3U * 8U));

  // F3: Verify that attention.dense with output_bias = true (gpt-oss) and ffn.glu with
  // gated = false / ungated = false (Phi-3 fused gate_up) are refused by multi-device TP Fits
  // and remain unsplit (SplitKind::kNone).
  {
    spec::ModelSpec s;
    s.pipeline = spec::PipelineKind::kLlm;
    spec::Stage stage{
        .name = "target", .role = spec::StageRole::kTarget, .artifact = 0, .context = 256};
    stage.embedding = C("embedding.token", {P("scale", R(1.0))}, {{"table", "token_embd.weight"}});
    stage.stream = {.streams = 1, .width = 64, .mixing = std::nullopt};
    stage.heads.final_norm = C("norm.rms", {P("eps", R(1e-6))}, {{"weight", "output_norm.weight"}});
    stage.heads.output = C("head.linear", {}, {{"weight", "output.weight"}});
    spec::Layer l;
    l.components.push_back(
        C("attention.dense",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
           P("key_dim", I(16)), P("value_dim", I(16)), P("scale", R(0.25)), P("window", I(0)),
           P("rotation", N("normal")), P("rope_dims", I(16)), P("rope_base", R(10000.0)),
           P("rope_scale", R(1.0)), P("output_bias", ParamValue(true))},
          {{"norm", "blk.0.attn_norm.weight"},
           {"q", "blk.0.attn_q.weight"},
           {"k", "blk.0.attn_k.weight"},
           {"v", "blk.0.attn_v.weight"},
           {"output", "blk.0.attn_output.weight"},
           {"output_bias", "blk.0.attn_output.bias"}}));
    l.components.push_back(
        C("ffn.glu",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("silu")),
           P("hidden", I(128)), P("gated", ParamValue(false))},
          {{"norm", "blk.0.ffn_norm.weight"},
           {"up", "blk.0.ffn_up.weight"},
           {"down", "blk.0.ffn_down.weight"}}));
    stage.layers.push_back(std::move(l));
    s.stages.push_back(std::move(stage));
    spec::Canonicalize(s);

    std::vector<BoundTensor> tensors{
        {.name = "token_embd.weight", .format = Format(Encoding::kF32, {64, 128})},
        {.name = "output_norm.weight", .format = Format(Encoding::kF32, {64})},
        {.name = "output.weight", .format = Format(Encoding::kF32, {64, 128})},
        {.name = "blk.0.attn_norm.weight", .format = Format(Encoding::kF32, {64})},
        {.name = "blk.0.attn_q.weight", .format = Format(Encoding::kF32, {64, 64})},
        {.name = "blk.0.attn_k.weight", .format = Format(Encoding::kF32, {64, 32})},
        {.name = "blk.0.attn_v.weight", .format = Format(Encoding::kF32, {64, 32})},
        {.name = "blk.0.attn_output.weight", .format = Format(Encoding::kF32, {64, 64})},
        {.name = "blk.0.attn_output.bias", .format = Format(Encoding::kF32, {64})},
        {.name = "blk.0.ffn_norm.weight", .format = Format(Encoding::kF32, {64})},
        {.name = "blk.0.ffn_up.weight", .format = Format(Encoding::kF32, {64, 256})},
        {.name = "blk.0.ffn_down.weight", .format = Format(Encoding::kF32, {128, 64})},
    };
    ASSERT_TRUE(components::ValidateSpec(s, tensors).has_value());
    auto model = ModelOf(s, 0, tensors);
    ASSERT_TRUE(model.has_value()) << model.error();
    auto a =
        AssignPipeline(*model, Uniform(2, kAmple), Mix(), {.stages = {{0, 1}}, .first_layer = {0}});
    ASSERT_TRUE(a.has_value()) << a.error();
    ASSERT_EQ(a->per_layer.size(), 1U);
    ASSERT_EQ(a->per_layer[0].size(), 2U);
    EXPECT_EQ(a->per_layer[0][0].split, SplitKind::kNone);
    EXPECT_EQ(a->per_layer[0][1].split, SplitKind::kNone);
  }
}

}  // namespace
}  // namespace llmp::planner
