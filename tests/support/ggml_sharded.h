// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_TESTS_SUPPORT_GGML_SHARDED_H_
#define LLMP_TESTS_SUPPORT_GGML_SHARDED_H_

#include <format>

#include "components/step.h"
#include "ir/builder.h"
#include "planner/partition.h"
#include "planner/step_shape.h"
#include "spec/spec.h"

namespace llmp::test_support::sharded {
using components::BoundTensor;
using format::Encoding;
using spec::ComponentRef;
using spec::Param;
using spec::ParamValue;
constexpr std::uint64_t kWidth = 32;
constexpr std::uint64_t kHeads = 4;
constexpr std::uint64_t kKvHeads = 2;  // GQA: two query heads a KV head
constexpr std::uint64_t kDim = 64;
constexpr std::uint64_t kHidden = 64;
constexpr std::uint64_t kVocab = 48;
constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kContext = 64;
constexpr std::uint32_t kMaxRows = 8;
constexpr std::uint32_t kRead = 256;

inline Param P(std::string name, ParamValue v) {
  return {.name = std::move(name), .value = std::move(v)};
}
template <typename T>
ParamValue I(T v) {
  return ParamValue(static_cast<std::int64_t>(v));
}
inline ParamValue R(double v) { return ParamValue(v); }
inline ParamValue N(std::string v) { return ParamValue(std::move(v)); }

inline ComponentRef C(std::string kind, std::vector<Param> params,
                      std::vector<std::pair<std::string, std::string>> weights) {
  ComponentRef c{.kind = std::move(kind), .version = 1, .params = std::move(params), .weights = {}};
  for (auto& [role, tensor] : weights) {
    c.weights.push_back({.role = role, .tensor = tensor, .part = format::PartRole::kData});
  }
  return c;
}

inline format::TensorFormat Format(Encoding e, std::initializer_list<std::uint64_t> ne) {
  format::TensorFormat f = ir::Dense(e, ir::ShapeOf(ne));
  if (format::Info(e).quantized) f.layout = format::Layout::kGgmlBlocks;
  return f;
}

struct Tiny {
  spec::ModelSpec spec{};
  std::vector<BoundTensor> tensors{};
};

inline Tiny Transformer() {
  constexpr auto dim = kDim;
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
           P("scale", R(0.5)), P("softcap", R(0.0)), P("kv_encoding", N("f16")),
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
        C("ffn.moe",
          {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("silu")),
           P("experts", I(4)), P("used", I(2)), P("expert_hidden", I(kHidden)),
           P("router", N("softmax_topk")), P("router_input", N("stream")),
           P("normalize", ParamValue(true))},
          {{"norm", bind(p + "ffn_norm", {kWidth})},
           {"router", bind(p + "router", {kWidth, 4})},
           {"gate_experts", bind(p + "gate", {kWidth, kHidden, 4}, Encoding::kQ8_0)},
           {"up_experts", bind(p + "up", {kWidth, kHidden, 4}, Encoding::kQ8_0)},
           {"down_experts", bind(p + "down", {kHidden, kWidth, 4}, Encoding::kQ8_0)}}));
    s.layers.push_back(std::move(layer));
  }
  s.heads.final_norm =
      C("norm.rms", {P("eps", R(1e-6))}, {{"weight", bind("output_norm.weight", {kWidth})}});
  s.heads.output = C("head.linear", {}, {{"weight", bind("output.weight", {kWidth, kVocab})}});

  t.spec.pipeline = spec::PipelineKind::kLlm;
  t.spec.stages.push_back(std::move(s));
  spec::Canonicalize(t.spec);
  return t;
}

inline std::vector<ir::TensorId> Staged(const components::StepGraph& step) {
  std::vector<ir::TensorId> staged;
  for (const auto& input : step.inputs)
    if (input.kind != components::InputKind::kCellPositions || input.values)
      staged.push_back(input.tensor);
  for (auto id : step.graph.inputs())
    if (step.graph.tensor(id).role == ir::Role::kConstant) staged.push_back(id);
  return staged;
}
inline std::vector<float> Weights(const ir::TensorDesc& t, const ir::WeightRef& ref,
                                  planner::Slice slice) {
  std::uint64_t stride = 1;
  for (unsigned i = 0; i <= slice.dim; ++i) stride *= t.ne(i);
  std::vector<float> values(llmp::ir::Elements(t.shape()));
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto j = (i / stride * slice.parts + slice.part) * stride + i % stride;
    auto seed = static_cast<unsigned>(j) + 131U * ref.role + 313U * ref.component;
    seed = (seed ^ (seed >> 16)) * 0x7feb352dU;
    seed = (seed ^ (seed >> 15)) * 0x846ca68bU;
    values[i] = t.shape().rank == 1 ? 1.F : (static_cast<float>(seed >> 16) / 32768.F - 1.F) * 0.1F;
  }
  return values;
}
struct Model {
  planner::StepShape shape;
  components::StepGraph whole;
  planner::Partitioned parts;
  components::StepGraph Local(unsigned rank) const {
    const auto& local = parts.devices.at(rank);
    components::StepGraph step{
        .graph = local.graph.Clone().value(), .inputs = {}, .weights = {}, .state = {}};
    for (const auto& leaf : local.leaves) {
      auto map = [&](const auto& source, auto& target) {
        for (auto entry : source)
          if (entry.tensor == leaf.source) {
            entry.tensor = leaf.local;
            target.push_back(std::move(entry));
          }
      };
      map(whole.inputs, step.inputs);
      map(whole.weights, step.weights);
      map(whole.state, step.state);
    }
    for (const auto& output : parts.outputs)
      if (output.device == rank) {
        if (output.source == whole.logits) step.logits = output.local;
        if (output.source == whole.greedy) step.greedy = output.local;
      }
    return step;
  }
};
enum class Placement { kTensor, kExpert, kPipeline };
inline std::expected<Model, std::string> Make(bool greedy, Placement placement = Placement::kTensor,
                                              std::uint32_t rows = 2, std::uint32_t past = 0) {
  auto t = Transformer();
  const auto layout = components::StageLayout(t.spec, 0, kContext, kMaxRows);
  if (!layout) return std::unexpected(layout.error());
  planner::StepShape shape{.segments = {{.slot = 0,
                                         .rows = rows,
                                         .past = past,
                                         .read_cells = kRead,
                                         .outputs = rows,
                                         .greedy = greedy}}};
  auto step = components::BuildStep(t.spec, 0, shape, {.tensors = t.tensors, .state = &*layout},
                                    {.greedy_only = greedy});
  if (!step) return std::unexpected(step.error());
  auto model = planner::ModelOf(t.spec, 0, t.tensors);
  if (!model) return std::unexpected(model.error());
  auto a = planner::AssignPipeline(
      *model, {.devices = {{0, 1ULL << 30}, {1, 1ULL << 30}}, .links = {{0, 1, 50e9, 1e-6}}},
      {.prefill_rows = 16, .decode_rows = 1, .decode_share = 0.5, .context = kContext, .slots = 1},
      placement == Placement::kPipeline
          ? planner::Pipeline{.stages = {{0}, {1}}, .first_layer = {0, 1}}
          : planner::Pipeline{.stages = {{0, 1}}, .first_layer = {0}});
  if (!a) return std::unexpected(a.error());
  if (placement != Placement::kPipeline) {
    const bool expert = placement == Placement::kExpert;
    for (auto& layer : a->per_layer) {
      layer[0].split = components::SplitKind::kHeads;
      layer[0].option = 0;
      layer[1].split = expert ? components::SplitKind::kExperts : components::SplitKind::kColumns;
      layer[1].option = expert ? 0 : 1;
    }
    a->output->option = 0;
    a->output->split = components::SplitKind::kColumns;
  }
  auto parts = planner::Partition(step->graph, *a);
  if (!parts) return std::unexpected(parts.error());
  return Model{shape, std::move(*step), std::move(*parts)};
}
}  // namespace llmp::test_support::sharded
#endif
