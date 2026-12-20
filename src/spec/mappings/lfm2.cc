// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// LiquidAI LFM2 / LFM2.5 hybrid short-conv + GQA (+ MoE) mapping
// (llama.cpp src/models/lfm2.cpp, lfm2moe.cpp, lfm-base.cpp).
// Verified against LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831:
//   - general.architecture = "lfm2moe" (also covers dense "lfm2")
//   - 24 layers: 2 leading dense + 22 MoE (32 experts, top_k = 4, sigmoid + exp_probs_b.bias)
//   - 6 GQA attention layers ([2, 6, 10, 14, 18, 21], 32Q / 8KV, head_dim = 64, QK-norm, NeoX RoPE)
//   - 18 gated short-conv layers (l_cache = 3, in_proj [W -> 3W], conv [3, W], out_proj [W -> W])
//   - final RMSNorm is stored under token_embd_norm.weight (fallback output_norm.weight)
//   - tied embeddings (output.weight falls back to token_embd.weight)

#include "spec/mappings/lfm2.h"

#include <array>
#include <string_view>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {
using enum ValueType;

constexpr std::array<std::string_view, 1> kLfm2SourceArchitectures{"Lfm2ForCausalLM"};
constexpr std::array<std::string_view, 2> kLfm2MoeSourceArchitectures{
    "lfm2_moe",
    "Lfm2MoeForCausalLM",
};
constexpr std::array<std::string_view, 2> kLfm2Containers{"gguf", "safetensors"};

constexpr std::array kLfm2LayerTypeCodes{
    LayerTypeCode{.value = 0, .type = 'c', .label = "conv"},
    LayerTypeCode{.value = 1, .type = 'a', .label = "full_attention"},
};

constexpr std::array kLfm2Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{
        .slot = "shortconv", .site = Site::kLayer, .kind = "conv.gated_short", .layer_types = "c"},
    SlotRule{
        .slot = "attention", .site = Site::kLayer, .kind = "attention.dense", .layer_types = "a"},
    SlotRule{.slot = "ffn_all",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .gate = "expert_count",
             .gate_absent = true},
    SlotRule{.slot = "ffn_dense",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .gate = "expert_count",
             .count_key = "leading_dense_block_count"},
    SlotRule{.slot = "moe",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .gate = "expert_count",
             .count_key = "leading_dense_block_count",
             .count_above = true},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kLfm2Tensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},

    // gated short-conv (layer_types = "c")
    TensorRule{.pattern = names::kAttnNorm.gguf,
               .slot = "shortconv",
               .role = "input_norm",
               .layer_types = "c"},
    TensorRule{.pattern = "blk.{layer}.shortconv.in_proj.weight",
               .slot = "shortconv",
               .role = "in_proj",
               .layer_types = "c",
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.shortconv.conv.weight",
               .slot = "shortconv",
               .role = "conv",
               .layer_types = "c"},
    TensorRule{.pattern = "blk.{layer}.shortconv.out_proj.weight",
               .slot = "shortconv",
               .role = "out_proj",
               .layer_types = "c",
               .any_part = true},

    // GQA attention (layer_types = "a")
    TensorRule{
        .pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm", .layer_types = "a"},
    TensorRule{.pattern = names::kAttnQ.gguf,
               .slot = "attention",
               .role = "q",
               .layer_types = "a",
               .any_part = true},
    TensorRule{.pattern = names::kAttnK.gguf,
               .slot = "attention",
               .role = "k",
               .layer_types = "a",
               .any_part = true},
    TensorRule{.pattern = names::kAttnV.gguf,
               .slot = "attention",
               .role = "v",
               .layer_types = "a",
               .any_part = true},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .layer_types = "a",
               .any_part = true},
    TensorRule{.pattern = names::kAttnQNorm.gguf,
               .slot = "attention",
               .role = "q_norm",
               .optional = true,
               .layer_types = "a"},
    TensorRule{.pattern = names::kAttnKNorm.gguf,
               .slot = "attention",
               .role = "k_norm",
               .optional = true,
               .layer_types = "a"},

    // dense FFN (all layers for dense lfm2)
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn_all", .role = "norm"},
    TensorRule{
        .pattern = names::kFfnGate.gguf, .slot = "ffn_all", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn_all", .role = "up", .any_part = true},
    TensorRule{
        .pattern = names::kFfnDown.gguf, .slot = "ffn_all", .role = "down", .any_part = true},

    // leading dense FFN (layers < leading_dense_block_count for lfm2moe)
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn_dense", .role = "norm"},
    TensorRule{
        .pattern = names::kFfnGate.gguf, .slot = "ffn_dense", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn_dense", .role = "up", .any_part = true},
    TensorRule{
        .pattern = names::kFfnDown.gguf, .slot = "ffn_dense", .role = "down", .any_part = true},

    // MoE FFN (layers >= leading_dense_block_count for lfm2moe)
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "moe", .role = "norm"},
    TensorRule{
        .pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router", .any_part = true},
    TensorRule{.pattern = "blk.{layer}.exp_probs_b.bias",
               .slot = "moe",
               .role = "router_bias",
               .optional = true},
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

    // final norm (LFM2 GGUF names it token_embd_norm.weight) & tied output head
    TensorRule{.pattern = "token_embd_norm.weight",
               .slot = "final_norm",
               .role = "weight",
               .fallback = names::kOutputNorm.gguf},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

constexpr std::array kLfm2Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    Int(kStageSlot, "context", 128000),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),

    // shortconv
    Name("shortconv", "placement", "pre"),
    FromKey("shortconv", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("shortconv", "kernel", "shortconv.l_cache", kInt),

    // attention (GQA + QK-norm + NeoX RoPE)
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    PerLayer("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromOrRatio("attention", "key_dim", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromOrRatio("attention", "value_dim", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromOrRatio("attention", "scale", "attention.key_length", "embedding_length",
                "attention.head_count", kReal, Transform::kRsqrt),
    FromKey("attention", "window", "attention.sliding_window", kInt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromOrRatio("attention", "rope_dims", "rope.dimension_count", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 1000000.0),
    Real("attention", "rope_scale", 1.0),
    FromTensor("attention", "qk_norm", names::kAttnQNorm.gguf),
    Flag("attention", "qk_norm", false),
    Flag("attention", "output_gate", false),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),

    // dense FFN (ffn_all)
    Name("ffn_all", "placement", "pre"),
    FromKey("ffn_all", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn_all", "activation", "silu"),
    PerLayer("ffn_all", "hidden", "feed_forward_length", kInt),

    // leading dense FFN (ffn_dense)
    Name("ffn_dense", "placement", "pre"),
    FromKey("ffn_dense", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn_dense", "activation", "silu"),
    PerLayer("ffn_dense", "hidden", "feed_forward_length", kInt),

    // MoE FFN (moe)
    Name("moe", "placement", "pre"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "silu"),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    PerLayer("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    ParamRule{.slot = "moe",
              .param = "router",
              .type = kString,
              .value = {.text = "sigmoid_topk"},
              .when_key = "expert_gating_func",
              .when_int = 2},
    ParamRule{.slot = "moe",
              .param = "router",
              .type = kString,
              .value = {.text = "softmax_topk"},
              .when_key = "expert_gating_func",
              .when_int = 1},
    Name("moe", "router", "sigmoid_topk"),
    Name("moe", "router_input", "stream"),
    FromKey("moe", "normalize", "expert_weights_norm", kBool),
    Flag("moe", "normalize", true),
    FromKey("moe", "route_scale", "expert_weights_scale", kReal),
    Real("moe", "route_scale", 1.0),
    FromTensor("moe", "router_bias", "blk.{layer}.exp_probs_b.bias"),
    Flag("moe", "router_bias", false),
    Flag("moe", "shared_gate", false),
    Flag("moe", "stacked", false),
    Flag("moe", "projection_scales", false),
    Flag("moe", "gate_scale", false),
    Flag("moe", "up_scale", false),
    Flag("moe", "down_scale", false),

    // final_norm
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Require("rope.scaling.type", "default", true),
};

constexpr std::array kLfm2KeyAliases = {
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    KeyAlias{"norm_eps", "attention.layer_norm_rms_epsilon"},
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeTheta,
    keys::kRopeParametersTheta,
    keys::kRopeParametersType,
    KeyAlias{"rope_parameters.type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.rope_type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.type", "rope.scaling.type"},
    keys::kExperts,
    keys::kExpertsUsed,
    KeyAlias{"moe_intermediate_size", "expert_feed_forward_length"},
    KeyAlias{"num_dense_layers", "leading_dense_block_count"},
    KeyAlias{"conv_L_cache", "shortconv.l_cache"},
    KeyAlias{"norm_topk_prob", "expert_weights_norm"},
    KeyAlias{"routed_scaling_factor", "expert_weights_scale"},
    keys::kLayerTypes,
};

constexpr auto kLfm2TensorAliases = Aliases(
    names::kTokenEmbd, TensorAlias{"model.embedding_norm.weight", "token_embd_norm.weight"},
    TensorAlias{"model.norm.weight", "token_embd_norm.weight"}, names::kOutput, names::kAttnNorm,
    TensorAlias{"model.layers.{layer}.operator_norm.weight", names::kAttnNorm.gguf},
    TensorAlias{"model.layers.{layer}.conv.in_proj.weight", "blk.{layer}.shortconv.in_proj.weight"},
    TensorAlias{"model.layers.{layer}.conv.conv.weight", "blk.{layer}.shortconv.conv.weight"},
    TensorAlias{"model.layers.{layer}.conv.out_proj.weight",
                "blk.{layer}.shortconv.out_proj.weight"},
    names::kAttnQ, names::kAttnK, names::kAttnV, names::kAttnOutput,
    TensorAlias{"model.layers.{layer}.self_attn.q_layernorm.weight", names::kAttnQNorm.gguf},
    TensorAlias{"model.layers.{layer}.self_attn.k_layernorm.weight", names::kAttnKNorm.gguf},
    names::kAttnQNorm, names::kAttnKNorm,
    TensorAlias{"model.layers.{layer}.ffn_norm.weight", names::kFfnNorm.gguf}, names::kFfnNorm,
    TensorAlias{"model.layers.{layer}.feed_forward.w1.weight", names::kFfnGate.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.w3.weight", names::kFfnUp.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.w2.weight", names::kFfnDown.gguf},
    names::kFfnGate, names::kFfnUp, names::kFfnDown,
    TensorAlias{"model.layers.{layer}.feed_forward.gate.weight", names::kFfnGateInp.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.expert_bias", "blk.{layer}.exp_probs_b.bias"},
    TensorAlias{"model.layers.{layer}.feed_forward.experts.{expert}.w1.weight",
                names::kFfnGateExps.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.experts.{expert}.w3.weight",
                names::kFfnUpExps.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.experts.{expert}.w2.weight",
                names::kFfnDownExps.gguf},
    names::kFfnGateInp, names::kFfnGateExps, names::kFfnUpExps, names::kFfnDownExps);

constexpr std::array<std::string_view, 2> kLfm2HfNulls{"rope_scaling", "rope_parameters"};

constexpr std::array kLfm2Auxiliary = {
    AuxiliaryNamespace{"vocab_size", "tokenizer vocabulary size; table shape carries it"},
    AuxiliaryNamespace{"lfm2.vocab_size", "tokenizer vocabulary size; table shape carries it"},
    AuxiliaryNamespace{"lfm2moe.vocab_size", "tokenizer vocabulary size; table shape carries it"},
    AuxiliaryNamespace{"use_expert_bias", "exp_probs_b.bias presence carries router_bias"},
    AuxiliaryNamespace{"conv_bias", "LFM2 shortconv is bias-free"},
    AuxiliaryNamespace{"block_auto_adjust_ff_dim", "HF config derivation flag"},
    AuxiliaryNamespace{"block_ff_dim", "HF config base FFN dim"},
    AuxiliaryNamespace{"block_multiple_of", "HF config FFN alignment"},
    AuxiliaryNamespace{"block_ffn_dim_multiplier", "HF config FFN multiplier"},
    AuxiliaryNamespace{"full_attn_idxs", "redundant with layer_types / tensor presence"},
};

constexpr Mapping kLfm2Mapping{
    .architecture = "lfm2",
    .source_architectures = kLfm2SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "ca",
    .layer_type_key = "layer_types",
    .layer_type_codes = kLfm2LayerTypeCodes,
    .slots = kLfm2Slots,
    .tensors = kLfm2Tensors,
    .params = kLfm2Params,
    .policies = kDensePolicies,
    .containers = kLfm2Containers,
    .tensor_aliases = kLfm2TensorAliases,
    .key_aliases = kLfm2KeyAliases,
    .auxiliary = kLfm2Auxiliary,
    .extended_components = true,
    .semantic = kHfSemantic,
    .null_semantics = kLfm2HfNulls,
};

constexpr Mapping kLfm2MoeMapping = [] {
  Mapping m = kLfm2Mapping;
  m.architecture = "lfm2moe";
  m.source_architectures = kLfm2MoeSourceArchitectures;
  m.key_prefix = "lfm2moe";
  return m;
}();

}  // namespace

const Mapping& Lfm2Mapping() { return kLfm2Mapping; }
const Mapping& Lfm2MoeMapping() { return kLfm2MoeMapping; }

}  // namespace llmp::spec::mappings
