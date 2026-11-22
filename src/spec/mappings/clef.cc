// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/clef.h"

#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llmp::spec::mappings {
namespace {

using Facts = ClefHeadFacts;
using Naming = ClefHeadFacts::Naming;

std::unexpected<std::string> Refuse(std::string what) {
  return std::unexpected("clef head: " + std::move(what));
}

Param N(std::string name, std::uint64_t value) {
  return {.name = std::move(name), .value = static_cast<std::int64_t>(value)};
}
Param R(std::string name, double value) { return {.name = std::move(name), .value = value}; }
Param F(std::string name, bool value) { return {.name = std::move(name), .value = value}; }
WeightBinding W(std::string role, std::string tensor) {
  return {.role = std::move(role), .tensor = std::move(tensor)};
}

std::uint16_t Port(DecisionPort port) { return static_cast<std::uint16_t>(port); }

// One attention's bindings: upstream's packed in_proj, or llama.cpp's
// split projections under `prefix` (e.g. "dec.blk.0.cross_attn_").
void AttentionWeights(std::vector<WeightBinding>& out, Naming naming, const std::string& prefix) {
  if (naming == Naming::kTorch) {
    out.push_back(W("qkv", prefix + "in_proj_weight"));
    out.push_back(W("qkv_bias", prefix + "in_proj_bias"));
    out.push_back(W("output", prefix + "out_proj.weight"));
    out.push_back(W("output_bias", prefix + "out_proj.bias"));
    return;
  }
  for (const char* p : {"q", "k", "v"}) {
    out.push_back(W(p, prefix + p + ".weight"));
    out.push_back(W(std::string(p) + "_bias", prefix + p + ".bias"));
  }
  out.push_back(W("output", prefix + "o.weight"));
  out.push_back(W("output_bias", prefix + "o.bias"));
}

struct Builder {
  const Facts& facts;
  Stage stage;
  // Value IDs: 0 the stage input (the tap's rows), component i makes i + 1.
  std::uint16_t Add(ComponentRef ref, GraphLink link) {
    stage.layers.push_back({.components = {std::move(ref)}});
    stage.links.push_back(link);
    return static_cast<std::uint16_t>(stage.links.size());
  }
};

// The head's tensors by naming.
struct Names {
  Naming naming;
  std::string Torch(std::string_view torch, std::string_view gguf) const {
    return std::string(naming == Naming::kTorch ? torch : gguf);
  }
};

}  // namespace

std::expected<Stage, std::string> ClefHeadStage(const ClefHeadFacts& facts, std::string_view name,
                                                std::string_view tap) {
  const auto h = facts.hidden;
  const auto w = facts.width;
  if (h == 0 || w == 0 || facts.heads == 0 || w % facts.heads != 0 || facts.feedforward == 0 ||
      facts.routing_layers == 0 || facts.layers == 0 || facts.routing_layers > 64 ||
      facts.layers > 64 || facts.lexical_tensor.empty() || facts.backbone_stage.empty() ||
      !(facts.eps > 0.0))
    return Refuse("its widths, heads, layers, epsilon or lexical table are invalid");
  if (facts.naming == Naming::kGguf && facts.routing_layers + facts.layers > 64)
    return Refuse("too many GGUF decision blocks");
  const Names n{facts.naming};
  Builder b{.facts = facts, .stage = {}};
  b.stage.name = std::string(name);
  b.stage.role = StageRole::kEncoder;
  b.stage.artifact = 1;
  b.stage.stream.width = h;
  b.stage.reads = {
      {.stage = facts.backbone_stage, .kind = ReadKind::kTap, .name = std::string(tap)}};
  const auto eps = facts.eps;

  // The normalized rows [hidden, T] from the tap's channel layout.
  ComponentRef norm{.kind = "norm.layer", .version = 1};
  norm.params = {N("width", h), R("eps", eps), F("from_channels", true)};
  norm.weights = {W("weight", n.Torch("hidden_norm.weight", "decision.hidden_norm.weight")),
                  W("bias", n.Torch("hidden_norm.bias", "decision.hidden_norm.bias"))};
  const auto rows = b.Add(std::move(norm), {.input = 0});
  // The question, option and last-row means [hidden, Q + O + 1].
  const auto pooled = b.Add({.kind = "pool.matrix", .version = 1},
                            {.input = rows, .auxiliary_port = Port(DecisionPort::kPool)});
  ComponentRef memory_ref{.kind = "linear.rows", .version = 1};
  memory_ref.params = {N("in", h), N("out", w)};
  memory_ref.weights = {
      W("weight", n.Torch("memory_projection.weight", "decision.proj_memory.weight"))};
  const auto memory = b.Add(std::move(memory_ref), {.input = rows});
  // Each option's tokens' output-head rows, borrowed from the backbone.
  ComponentRef lookup{.kind = "lookup.rows", .version = 1};
  lookup.params = {N("width", h)};
  lookup.weights = {WeightBinding{
      .role = "table", .tensor = facts.lexical_tensor, .stage = facts.backbone_stage}};
  const auto tokens =
      b.Add(std::move(lookup), {.input = 0, .input_port = Port(DecisionPort::kLexicalIds)});
  const auto lexical = b.Add({.kind = "pool.matrix", .version = 1},
                             {.input = tokens, .auxiliary_port = Port(DecisionPort::kLexicalPool)});
  ComponentRef query{.kind = "decision.option_query", .version = 1};
  query.params = {N("hidden", h), N("width", w)};
  query.weights = {
      W("context",
        n.Torch("option_context_projection.weight", "decision.proj_option_context.weight")),
      W("lexical",
        n.Torch("option_lexical_projection.weight", "decision.proj_option_lexical.weight")),
      W("question",
        n.Torch("option_question_projection.weight", "decision.proj_option_question.weight"))};
  auto options = b.Add(
      std::move(query),
      {.input = pooled, .auxiliary = lexical, .carry_port = Port(DecisionPort::kOptionField)});
  const auto cross = [&](bool evidence, std::uint64_t layer) {
    ComponentRef ref{.kind = "decision.cross_block", .version = 1};
    ref.params = {
        N("width", w), N("heads", facts.heads),    N("feedforward", facts.feedforward),
        R("eps", eps), F("memory_norm", evidence), F("packed", facts.naming == Naming::kTorch)};
    auto& out = ref.weights;
    if (facts.naming == Naming::kTorch) {
      const std::string p =
          evidence ? std::format("evidence_layers.{}.", layer) : std::format("layers.{}.", layer);
      AttentionWeights(out, facts.naming, p + (evidence ? "attention." : "multihead_attn."));
      out.push_back(W("query_norm", p + (evidence ? "query_norm.weight" : "norm2.weight")));
      out.push_back(W("query_norm_bias", p + (evidence ? "query_norm.bias" : "norm2.bias")));
      if (evidence) {
        out.push_back(W("memory_norm", p + "memory_norm.weight"));
        out.push_back(W("memory_norm_bias", p + "memory_norm.bias"));
      }
      out.push_back(W("ffn_norm", p + (evidence ? "feedforward_norm.weight" : "norm3.weight")));
      out.push_back(W("ffn_norm_bias", p + (evidence ? "feedforward_norm.bias" : "norm3.bias")));
      out.push_back(W("up", p + (evidence ? "feedforward.0.weight" : "linear1.weight")));
      out.push_back(W("up_bias", p + (evidence ? "feedforward.0.bias" : "linear1.bias")));
      out.push_back(W("down", p + (evidence ? "feedforward.3.weight" : "linear2.weight")));
      out.push_back(W("down_bias", p + (evidence ? "feedforward.3.bias" : "linear2.bias")));
    } else {
      // llama.cpp's blocks: the evidence layers first, then the decoder's.
      const std::string p =
          std::format("dec.blk.{}.", evidence ? layer : facts.routing_layers + layer);
      AttentionWeights(out, facts.naming, p + "cross_attn_");
      out.push_back(W("query_norm", p + "cross_attn_norm.weight"));
      out.push_back(W("query_norm_bias", p + "cross_attn_norm.bias"));
      if (evidence) {
        out.push_back(W("memory_norm", p + "cross_attn_norm_kv.weight"));
        out.push_back(W("memory_norm_bias", p + "cross_attn_norm_kv.bias"));
      }
      out.push_back(W("ffn_norm", p + "ffn_norm.weight"));
      out.push_back(W("ffn_norm_bias", p + "ffn_norm.bias"));
      out.push_back(W("up", p + "ffn_up.weight"));
      out.push_back(W("up_bias", p + "ffn_up.bias"));
      out.push_back(W("down", p + "ffn_down.weight"));
      out.push_back(W("down_bias", p + "ffn_down.bias"));
    }
    return ref;
  };
  for (std::uint64_t l = 0; l < facts.routing_layers; ++l)
    options =
        b.Add(cross(true, l),
              {.input = options, .auxiliary = memory, .carry_port = Port(DecisionPort::kRowMask)});
  ComponentRef summary{.kind = "decision.summary", .version = 1};
  summary.params = {N("hidden", h), N("width", w), R("eps", eps)};
  summary.weights = {
      W("global", n.Torch("global_projection.weight", "decision.proj_global.weight")),
      W("norm", n.Torch("option_summary_norm.weight", "decision.option_summary_norm.weight")),
      W("norm_bias", n.Torch("option_summary_norm.bias", "decision.option_summary_norm.bias")),
      W("question", n.Torch("question_projection.weight", "decision.proj_question.weight"))};
  auto fields = b.Add(
      std::move(summary),
      {.input = options, .auxiliary = pooled, .carry_port = Port(DecisionPort::kSummaryMask)});
  ComponentRef types{.kind = "lookup.add", .version = 1};
  types.params = {N("width", w)};
  types.weights = {W("table", n.Torch("type_embedding.weight", "token_types.weight"))};
  fields =
      b.Add(std::move(types), {.input = fields, .auxiliary_port = Port(DecisionPort::kFieldType)});
  for (std::uint64_t l = 0; l < facts.layers; ++l) {
    ComponentRef self{.kind = "decision.self_block", .version = 1};
    self.params = {N("width", w), N("heads", facts.heads), R("eps", eps),
                   F("packed", facts.naming == Naming::kTorch)};
    if (facts.naming == Naming::kTorch) {
      const std::string p = std::format("layers.{}.", l);
      AttentionWeights(self.weights, facts.naming, p + "self_attn.");
      self.weights.push_back(W("norm", p + "norm1.weight"));
      self.weights.push_back(W("norm_bias", p + "norm1.bias"));
    } else {
      const std::string p = std::format("dec.blk.{}.", facts.routing_layers + l);
      AttentionWeights(self.weights, facts.naming, p + "attn_");
      self.weights.push_back(W("norm", p + "attn_norm.weight"));
      self.weights.push_back(W("norm_bias", p + "attn_norm.bias"));
    }
    fields =
        b.Add(std::move(self), {.input = fields, .carry_port = Port(DecisionPort::kFieldMask)});
    fields =
        b.Add(cross(false, l),
              {.input = fields, .auxiliary = memory, .carry_port = Port(DecisionPort::kRowMask)});
  }
  ComponentRef prior{.kind = "decision.prior", .version = 1};
  prior.params = {N("hidden", h)};
  ComponentRef score{.kind = "decision.score", .version = 1};
  score.params = {N("width", w), R("eps", eps)};
  ComponentRef logits{.kind = "decision.logits", .version = 1};
  if (facts.naming == Naming::kTorch) {
    prior.weights = {W("scale", "prior_logit_scale")};
    score.weights = {W("field_norm", "field_norm.weight"),
                     W("field_norm_bias", "field_norm.bias"),
                     W("option_norm", "option_norm.weight"),
                     W("option_norm_bias", "option_norm.bias"),
                     W("scale", "joint_logit_scale"),
                     W("scorer", "residual_scorer.0.weight"),
                     W("scorer_bias", "residual_scorer.0.bias"),
                     W("scorer_out", "residual_scorer.3.weight"),
                     W("scorer_out_bias", "residual_scorer.3.bias")};
    logits.weights = {W("gate", "residual_gate")};
  } else {
    // llama.cpp's converter (conversion/clef.py at v0.6.0) keeps the three
    // scalars as one F32 [3], decision.scales, already transformed:
    // [exp(min(prior, ln 100)), exp(min(joint, ln 100)), sigmoid(gate)].
    const auto folded = [](ComponentRef& ref, std::int64_t index) {
      ref.params.push_back(F("folded", true));
      ref.params.push_back({.name = "index", .value = index});
      ref.weights.push_back(W(ref.kind == "decision.logits" ? "gate" : "scale", "decision.scales"));
    };
    folded(prior, 0);
    score.weights = {W("field_norm", "decision.field_norm.weight"),
                     W("field_norm_bias", "decision.field_norm.bias"),
                     W("option_norm", "decision.option_norm.weight"),
                     W("option_norm_bias", "decision.option_norm.bias"),
                     W("scorer", "decision.scorer.weight"),
                     W("scorer_bias", "decision.scorer.bias"),
                     W("scorer_out", "decision.scorer_out.weight"),
                     W("scorer_out_bias", "decision.scorer_out.bias")};
    folded(score, 1);
    folded(logits, 2);
  }
  const auto prior_value = b.Add(
      std::move(prior),
      {.input = lexical, .auxiliary = pooled, .carry_port = Port(DecisionPort::kOptionField)});
  const auto joint = b.Add(
      std::move(score),
      {.input = fields, .auxiliary = options, .carry_port = Port(DecisionPort::kOptionField)});
  b.Add(std::move(logits), {.input = joint, .auxiliary = prior_value});
  return std::move(b.stage);
}

std::expected<ModelSpec, std::string> ClefDecisionSpec(Stage backbone, const ClefHeadFacts& facts) {
  if (backbone.role != StageRole::kTarget || backbone.stream.width != facts.hidden)
    return Refuse("the backbone is no target of the head's hidden width");
  constexpr std::string_view kTap = "hidden";
  backbone.name = facts.backbone_stage;
  backbone.artifact = 0;
  backbone.taps.push_back(
      {.name = std::string(kTap), .layer = 0, .point = TapPoint::kPostFinalNorm});
  auto head = ClefHeadStage(facts, "head", kTap);
  if (!head) return std::unexpected(head.error());
  ModelSpec out{.pipeline = PipelineKind::kDecision, .stages = {}};
  out.stages.push_back(std::move(backbone));
  out.stages.push_back(std::move(*head));
  Canonicalize(out);
  if (auto valid = Validate(out); !valid) return std::unexpected(valid.error());
  return out;
}

// upstream joint_schema_model.py's encode_record and question_options, as
// both archived Clef revisions ship them (SHA-256 0e304cf7…).
const DecisionTemplate& ClefRecordTemplate() {
  static constexpr DecisionTemplate kTemplate{
      .prefix =
          "<|im_start|>system\nRead the complete state and schema. Decide every field "
          "jointly. Each answer must be exactly one of that field's allowed "
          "options.<|im_end|>\n<|im_start|>user\nSTATE:\n",
      .schema = "\n\nSCHEMA FIELDS:\n",
      .field = "\nFIELD ",
      .field_id = "\nID: ",
      .field_type = "\nTYPE: ",
      .instruction = "\nINSTRUCTION: ",
      .options = "\nALLOWED OPTIONS:\n",
      .option = "OPTION ",
      .option_colon = ": ",
      .option_end = "\n",
      .field_end = "END FIELD\n",
      .suffix =
          "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA "
          "DECISIONS:",
      .media_begin = "<|vision_start|>",
      .media_end = "<|vision_end|>",
      .media_after = "\n",
      .noul_true = "The proposition is true or the answer is yes.",
      .noul_false = "The proposition is false or the answer is no.",
      .max_length = 16384,
  };
  return kTemplate;
}

}  // namespace llmp::spec::mappings

namespace llmp::spec {
const DecisionTemplate* DecisionTemplateOf(std::string_view architecture) {
  return architecture == mappings::kClefDecisionArchitecture ? &mappings::ClefRecordTemplate()
                                                             : nullptr;
}
}  // namespace llmp::spec
