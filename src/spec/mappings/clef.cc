// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/clef.h"

#include <array>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"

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

const DecisionTemplate& ClefOmniRecordTemplate() {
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
      .media_after_each = true,
      .audio_begin = "<|audio_start|>",
      .audio_end = "<|audio_end|>",
      .audio_after = "\n",
      .noul_true = "The proposition is true or the answer is yes.",
      .noul_false = "The proposition is false or the answer is no.",
      .max_length = 64000,
  };
  return kTemplate;
}

namespace {
using enum ValueType;

constexpr std::array kOmniSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kOmniTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q", .any_part = true},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k", .any_part = true},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .any_part = true},
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm"},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .any_part = true},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "moe", .role = "norm"},
    TensorRule{
        .pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router", .any_part = true},
    TensorRule{.pattern = names::kFfnGateExps.gguf,
               .slot = "moe",
               .role = "gate_experts",
               .experts = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnUpExps.gguf,
               .slot = "moe",
               .role = "up_experts",
               .experts = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnDownExps.gguf,
               .slot = "moe",
               .role = "down_experts",
               .experts = true,
               .any_part = true},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

constexpr auto kOmniTensorAliases =
    Aliases(names::kTokenEmbd, names::kAttnNorm, names::kAttnQ, names::kAttnK, names::kAttnV,
            names::kAttnQNorm, names::kAttnKNorm, names::kAttnOutput, names::kFfnNorm,
            names::kFfnGateInp, names::kFfnGateExps, names::kFfnUpExps, names::kFfnDownExps,
            names::kOutputNorm, names::kOutput);

constexpr std::array kOmniParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    Int(kStageSlot, "inject_layer_count", 3),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.key_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    FromKey("attention", "rope_sections", "rope.dimension_sections", kInts),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Name("moe", "placement", "pre"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "silu"),
    Int("moe", "hidden", 0),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe", "router", "softmax_topk"),
    Name("moe", "router_input", "stream"),
    FromKey("moe", "normalize", "norm_topk_prob", kBool),
    Flag("moe", "shared_gate", false),
    Flag("moe", "stacked", false),
    Flag("moe", "projection_scales", false),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Require("hidden_act", "silu", false),
    Require("rope.scaling.type", "default", true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "use_sliding_window", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "use_qk_norm", .type = kBool, .value = {.flag = true}, .optional = true},
    ParamRule{
        .key = "decoder_sparse_step", .type = kInt, .value = {.integer = 1}, .optional = true},
    ParamRule{.key = "shared_expert_intermediate_size",
              .type = kInt,
              .value = {.integer = 0},
              .optional = true},
    ParamRule{
        .key = "is_encoder_decoder", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "rope.mrope_interleaved", .type = kBool, .value = {.flag = true}, .optional = true},
};

constexpr std::array kOmniKeyAliases = {
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeTheta,
    keys::kHiddenAct,
    keys::kAttentionBias,
    keys::kEncoderDecoder,
    keys::kExperts,
    keys::kExpertsUsed,
    keys::kExpertWidth,
    KeyAlias{"norm_topk_prob", "norm_topk_prob"},
    KeyAlias{"use_qk_norm", "use_qk_norm"},
    KeyAlias{"use_sliding_window", "use_sliding_window"},
    KeyAlias{"decoder_sparse_step", "decoder_sparse_step"},
    KeyAlias{"shared_expert_intermediate_size", "shared_expert_intermediate_size"},
    KeyAlias{"rope_scaling.mrope_section", "rope.dimension_sections"},
    KeyAlias{"rope_scaling.interleaved", "rope.mrope_interleaved"},
    KeyAlias{"rope_scaling.mrope_interleaved", "rope.mrope_interleaved"},
    KeyAlias{"rope_scaling.rope_type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.type", "rope.scaling.type"},
};

constexpr std::array kOmniLists = {
    ListRequirement{
        .key = "rope.dimension_sections", .size = 3, .sections_of = "attention.key_length"},
};

constexpr std::string_view kOmniControl = "omni prompt/audio control token id";
constexpr std::array kOmniAuxiliary = {
    AuxiliaryNamespace{"talker_config.", "talker sub-model outside this thinker import"},
    AuxiliaryNamespace{"code2wav_config.", "code2wav vocoder outside this thinker import"},
    AuxiliaryNamespace{"thinker_config.vision_config.",
                       "vision tower outside this thinker text import"},
    AuxiliaryNamespace{"thinker_config.audio_config.",
                       "audio tower outside this thinker text import"},
    AuxiliaryNamespace{"enable_audio_output", "talker audio output switch"},
    AuxiliaryNamespace{"assistant_token_id", kOmniControl},
    AuxiliaryNamespace{"im_start_token_id", kOmniControl},
    AuxiliaryNamespace{"im_end_token_id", kOmniControl},
    AuxiliaryNamespace{"system_token_id", kOmniControl},
    AuxiliaryNamespace{"user_token_id", kOmniControl},
    AuxiliaryNamespace{"tts_bos_token_id", kOmniControl},
    AuxiliaryNamespace{"tts_eos_token_id", kOmniControl},
    AuxiliaryNamespace{"tts_pad_token_id", kOmniControl},
    AuxiliaryNamespace{"thinker_config.audio_start_token_id", kOmniControl},
    AuxiliaryNamespace{"thinker_config.audio_end_token_id", kOmniControl},
    AuxiliaryNamespace{"thinker_config.user_token_id", kOmniControl},
    AuxiliaryNamespace{"thinker_config.position_id_per_seconds",
                       "timed media grid rate outside text import"},
    AuxiliaryNamespace{"thinker_config.seconds_per_chunk",
                       "timed media chunk size outside text import"},
    AuxiliaryNamespace{"thinker_config.text_config.intermediate_size",
                       "unused dense FFN width (every layer is MoE with moe_intermediate_size)"},
    AuxiliaryNamespace{"thinker_config.text_config.mlp_only_layers",
                       "dense-FFN layer list (empty: every layer is MoE)"},
    AuxiliaryNamespace{"thinker_config.text_config.tie_word_embeddings",
                       "weight tying flag (lm_head is separate)"},
    AuxiliaryNamespace{"thinker_config.text_config.tie_encoder_decoder",
                       "encoder-decoder tying flag"},
    AuxiliaryNamespace{"thinker_config.text_config.vocab_size",
                       "vocabulary size stated by embedding table",
                       "thinker.model.embed_tokens.weight", 1},
    AuxiliaryNamespace{"thinker_config.text_config.add_cross_attention",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.attention_dropout",
                       "training dropout configuration"},
    AuxiliaryNamespace{"thinker_config.text_config.diversity_penalty",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.early_stopping",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.encoder_no_repeat_ngram_size",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.is_decoder",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.no_repeat_ngram_size",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.num_beam_groups",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.num_beams", "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.num_return_sequences",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.output_scores",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.remove_invalid_values",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.return_dict_in_generate",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.tf_legacy_loss",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.torchscript",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.use_bfloat16",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.bad_words_ids",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.begin_suppress_tokens",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.cross_attention_hidden_size",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.decoder_start_token_id",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.exponential_decay_length_penalty",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.finetuning_task",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.forced_bos_token_id",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.forced_eos_token_id",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.prefix",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.suppress_tokens",
                       "transformers generation default"},
    AuxiliaryNamespace{"thinker_config.text_config.task_specific_params",
                       "transformers PretrainedConfig default"},
    AuxiliaryNamespace{"thinker_config.text_config.tokenizer_class",
                       "transformers PretrainedConfig default"},
};

constexpr std::array<std::string_view, 4> kOmniIgnoredPrefixes{
    "talker.", "code2wav.", "thinker.visual.", "thinker.audio_tower."};

constexpr std::array<std::string_view, 1> kOmniNulls{"sliding_window"};
constexpr std::array<std::string_view, 1> kOmniContainers{"safetensors"};

constexpr std::array kOmniPolicies = {
    PolicyRule{.text = kDensePolicies[0].text, .prompts_alone = false, .joined_prompt_rows = 2048},
};

constexpr std::array kOmniDialects = {
    SourceDialect{.architecture = "qwen3_omni_moe",
                  .container = "safetensors",
                  .tensor_prefix = "thinker.",
                  .source_key_prefix = "thinker_config.text_config.",
                  .tensor_aliases = kOmniTensorAliases,
                  .key_aliases = kOmniKeyAliases,
                  .auxiliary = kOmniAuxiliary,
                  .semantic = kHfSemantic,
                  .null_semantics = kOmniNulls,
                  .ignored_tensor_prefixes = kOmniIgnoredPrefixes,
                  .lists = kOmniLists},
};

constexpr Mapping kQwen3OmniMoeMapping{
    .architecture = "qwen3_omni_moe",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kOmniSlots,
    .tensors = kOmniTensors,
    .params = kOmniParams,
    .policies = kOmniPolicies,
    .containers = kOmniContainers,
    .extended_components = true,
    .dialects = kOmniDialects,
};
}  // namespace

const Mapping& Qwen3OmniMoeMapping() { return kQwen3OmniMoeMapping; }

}  // namespace llmp::spec::mappings

namespace llmp::spec {
const DecisionTemplate* DecisionTemplateOf(std::string_view architecture) {
  if (architecture == mappings::kClefDecisionArchitecture) return &mappings::ClefRecordTemplate();
  if (architecture == mappings::kClefOmniDecisionArchitecture)
    return &mappings::ClefOmniRecordTemplate();
  return nullptr;
}
}  // namespace llmp::spec
