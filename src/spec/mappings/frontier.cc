// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/frontier.h"

#include <array>
#include <string_view>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {

using enum ValueType;

constexpr std::array<std::string_view, 4> kFrontierContainers{"gguf", "safetensors", "exl3", "mlx"};

// ============================================================================
// 1. gpt-oss
// ============================================================================

constexpr std::array<std::string_view, 2> kGptOssSourceArchitectures{"gpt_oss",
                                                                     "GptOssForCausalLM"};

constexpr std::array kGptOssCodes{
    LayerTypeCode{.value = 0, .type = 's', .label = "sliding_attention"},
    LayerTypeCode{.value = 1, .type = 'f', .label = "full_attention"},
};

constexpr std::array kGptOssSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kGptOssTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{
        .pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm", .any_part = true},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q", .any_part = true},
    TensorRule{.pattern = names::kAttnQBias.gguf, .slot = "attention", .role = "q_bias"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k", .any_part = true},
    TensorRule{.pattern = names::kAttnKBias.gguf, .slot = "attention", .role = "k_bias"},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .any_part = true},
    TensorRule{.pattern = names::kAttnVBias.gguf, .slot = "attention", .role = "v_bias"},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .any_part = true},
    TensorRule{
        .pattern = "blk.{layer}.attn_output.bias", .slot = "attention", .role = "output_bias"},
    TensorRule{.pattern = "blk.{layer}.attn_sinks.weight",
               .slot = "attention",
               .role = "sinks",
               .optional = true,
               .fallback = "blk.{layer}.attn_sinks",
               .any_part = true},
    TensorRule{.pattern = names::kFfnNorm.gguf,
               .slot = "moe",
               .role = "norm",
               .fallback = "blk.{layer}.post_attention_norm.weight",
               .any_part = true},
    TensorRule{
        .pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router", .any_part = true},
    TensorRule{.pattern = "blk.{layer}.ffn_gate_inp.bias", .slot = "moe", .role = "router_bias"},
    TensorRule{.pattern = names::kFfnGateExps.gguf,
               .slot = "moe",
               .role = "gate_experts",
               .experts = true,
               .any_part = true},
    TensorRule{
        .pattern = "blk.{layer}.ffn_gate_exps.bias", .slot = "moe", .role = "gate_experts_bias"},
    TensorRule{.pattern = names::kFfnUpExps.gguf,
               .slot = "moe",
               .role = "up_experts",
               .experts = true,
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.ffn_up_exps.bias", .slot = "moe", .role = "up_experts_bias"},
    TensorRule{.pattern = names::kFfnDownExps.gguf,
               .slot = "moe",
               .role = "down_experts",
               .experts = true,
               .any_part = true},
    TensorRule{
        .pattern = "blk.{layer}.ffn_down_exps.bias", .slot = "moe", .role = "down_experts_bias"},
    TensorRule{.pattern = names::kOutputNorm.gguf,
               .slot = "final_norm",
               .role = "weight",
               .any_part = true},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

constexpr auto kGptOssTensorAliases = Aliases(
    names::kTokenEmbd, names::kOutputNorm, names::kOutput, names::kAttnNorm, names::kAttnQ,
    names::kAttnK, names::kAttnV, names::kAttnQBias, names::kAttnKBias, names::kAttnVBias,
    names::kAttnOutput,
    TensorAlias{"model.layers.{layer}.self_attn.o_proj.bias", "blk.{layer}.attn_output.bias"},
    TensorAlias{"model.layers.{layer}.self_attn.sinks", "blk.{layer}.attn_sinks.weight"},
    TensorAlias{"blk.{layer}.post_attention_norm.weight", "blk.{layer}.ffn_norm.weight"},
    names::kFfnNorm, names::kFfnGateInp,
    TensorAlias{"model.layers.{layer}.mlp.gate.bias", "blk.{layer}.ffn_gate_inp.bias"},
    TensorAlias{"model.layers.{layer}.mlp.router.weight", names::kFfnGateInp.gguf},
    TensorAlias{"model.layers.{layer}.mlp.router.bias", "blk.{layer}.ffn_gate_inp.bias"},
    names::kFfnGateExps,
    TensorAlias{"model.layers.{layer}.mlp.experts.gate_proj.weight", names::kFfnGateExps.gguf},
    TensorAlias{"model.layers.{layer}.mlp.experts.gate_proj.bias",
                "blk.{layer}.ffn_gate_exps.bias"},
    TensorAlias{"model.layers.{layer}.mlp.experts.{expert}.gate_proj.bias",
                "blk.{layer}.ffn_gate_exps.bias"},
    names::kFfnUpExps,
    TensorAlias{"model.layers.{layer}.mlp.experts.up_proj.weight", names::kFfnUpExps.gguf},
    TensorAlias{"model.layers.{layer}.mlp.experts.up_proj.bias", "blk.{layer}.ffn_up_exps.bias"},
    TensorAlias{"model.layers.{layer}.mlp.experts.{expert}.up_proj.bias",
                "blk.{layer}.ffn_up_exps.bias"},
    names::kFfnDownExps,
    TensorAlias{"model.layers.{layer}.mlp.experts.down_proj.weight", names::kFfnDownExps.gguf},
    TensorAlias{"model.layers.{layer}.mlp.experts.down_proj.bias",
                "blk.{layer}.ffn_down_exps.bias"},
    TensorAlias{"model.layers.{layer}.mlp.experts.{expert}.down_proj.bias",
                "blk.{layer}.ffn_down_exps.bias"});

constexpr std::array kGptOssKeyAliases{
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeTheta,
    keys::kSlidingWindow,
    keys::kLayerTypes,
    keys::kExperts,
    keys::kExpertsUsed,
    KeyAlias{"experts_per_token", "expert_used_count"},
    keys::kExpertWidth,
    KeyAlias{"num_local_experts", "expert_count"},
    KeyAlias{"swiglu_limit", "swiglu_limit"},
    KeyAlias{"rope_scaling.factor", "rope.scaling.factor"},
    KeyAlias{"rope_scaling.original_max_position_embeddings",
             "rope.scaling.original_context_length"},
    KeyAlias{"initial_context_length", "rope.scaling.original_context_length",
             "rope_scaling.original_max_position_embeddings"},
    KeyAlias{"rope_scaling.beta_fast", "rope.scaling.yarn_beta_fast"},
    KeyAlias{"rope_scaling.beta_slow", "rope.scaling.yarn_beta_slow"},
    KeyAlias{"rope_scaling.rope_type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.truncate", "rope.scaling.truncate"},
    keys::kHiddenAct,
    keys::kAttentionBias,
};

// gpt-oss's rotation: rope.scaling.type yarn reads the factor, original
// context and betas (llama.cpp's GGUF keys, or HF's rope_scaling), with
// HF's GptOssConfig defaults where a key is absent; absent, none or default
// leave the frequencies unscaled (a factor beside them is refused); any
// other type is refused by the flag's string match. The correction range
// follows rope_scaling.truncate; where the source does not say (llama.cpp's
// converter drops the key, as for ggml-org's GGUF), it is gpt-oss's own
// definition: unrounded (OpenAI's reference implementation; the config of
// every openai/gpt-oss checkpoint states truncate: false). llama.cpp rounds
// it regardless (ggml_rope_yarn_corr_dims).
#define LLMP_GPT_OSS_YARN(RULE) When(RULE, "rope.scaling.type", "yarn")

constexpr std::array kGptOssParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromKey("attention", "value_dim", "attention.key_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Flag("attention", "qkv_bias", true),
    Flag("attention", "output_bias", true),
    Flag("attention", "sinks", true),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 150000.0),
    Real("attention", "rope_scale", 1.0),
    KeyEquals("attention", "yarn", "rope.scaling.type", "yarn"),
    LLMP_GPT_OSS_YARN(FromKey("attention", "yarn_context", "rope.scaling.original_context_length",
                              kInt, Transform::kNone, {}, true)),
    LLMP_GPT_OSS_YARN(Int("attention", "yarn_context", 4096)),
    LLMP_GPT_OSS_YARN(FromKey("attention", "rope_factor", "rope.scaling.factor", kReal,
                              Transform::kNone, {}, true)),
    LLMP_GPT_OSS_YARN(Real("attention", "rope_factor", 32.0)),
    LLMP_GPT_OSS_YARN(FromKey("attention", "beta_fast", "rope.scaling.yarn_beta_fast", kReal,
                              Transform::kNone, {}, true)),
    LLMP_GPT_OSS_YARN(Real("attention", "beta_fast", 32.0)),
    LLMP_GPT_OSS_YARN(FromKey("attention", "beta_slow", "rope.scaling.yarn_beta_slow", kReal,
                              Transform::kNone, {}, true)),
    LLMP_GPT_OSS_YARN(Real("attention", "beta_slow", 1.0)),
    LLMP_GPT_OSS_YARN(FromKey("attention", "yarn_truncate", "rope.scaling.truncate", kBool,
                              Transform::kNone, {}, true)),
    LLMP_GPT_OSS_YARN(Flag("attention", "yarn_truncate", false)),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", {}),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", "none"),
    When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", "default"),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "s"),
    Int("attention", "window", 128, "s"),
    Int("attention", "window", 0, "f"),
    Name("moe", "placement", "pre"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "swiglu_oai"),
    FromKey("moe", "limit", "swiglu_limit", kReal, Transform::kNone, {}, true),
    Real("moe", "limit", 7.0),
    Int("moe", "hidden", 0),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    FromKey("moe", "expert_hidden", "feed_forward_length", kInt),
    Name("moe", "router", "softmax_topk"),
    Flag("moe", "router_bias", true),
    Flag("moe", "normalize", true),
    Flag("moe", "expert_bias", true),
    Name("moe", "router_input", "stream"),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Require("hidden_act", "silu", true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = true}, .optional = true},
};

#undef LLMP_GPT_OSS_YARN

constexpr auto kGptOssAuxiliary =
    Concat(kNativeAuxiliary,
           std::array{
               AuxiliaryNamespace{"initial_context_length", "initial pre-YaRN context length"},
               AuxiliaryNamespace{"output_router_logits", "router logits diagnostic flag"},
               AuxiliaryNamespace{"router_aux_loss_coef", "training router aux loss coefficient"},
               AuxiliaryNamespace{"pad_token_id", "tokenizer pad token id"},
           });

// ============================================================================
// 2. MiMo-V2.6-Flash
// ============================================================================

constexpr std::array<std::string_view, 2> kMimo2SourceArchitectures{"mimo_v2", "MiMoV2ForCausalLM"};

constexpr std::array kMimo2Codes{
    LayerTypeCode{.value = 0, .type = 'f', .label = "full_attention"},
    LayerTypeCode{.value = 1, .type = 's', .label = "sliding_attention"},
};

constexpr std::array kMimo2Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn_dense",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .count_key = "leading_dense_block_count",
             .freq_key = "moe_layer_freq"},
    SlotRule{.slot = "moe",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .count_key = "leading_dense_block_count",
             .count_above = true,
             .freq_key = "moe_layer_freq"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kMimo2Tensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q", .any_part = true},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k", .any_part = true},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .any_part = true},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.attn_sinks.weight",
               .slot = "attention",
               .role = "sinks",
               .optional = true,
               .fallback = "blk.{layer}.attn_sinks",
               .layer_types = "s"},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn_dense", .role = "norm"},
    TensorRule{
        .pattern = names::kFfnGate.gguf, .slot = "ffn_dense", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn_dense", .role = "up", .any_part = true},
    TensorRule{
        .pattern = names::kFfnDown.gguf, .slot = "ffn_dense", .role = "down", .any_part = true},
    TensorRule{.pattern = names::kFfnNorm.gguf,
               .slot = "moe",
               .role = "norm",
               .fallback = "blk.{layer}.post_attention_norm.weight"},
    TensorRule{
        .pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router", .any_part = true},
    TensorRule{.pattern = "blk.{layer}.ffn_gate_inp.bias",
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
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

constexpr auto kMimo2TensorAliases =
    Aliases(names::kTokenEmbd, names::kOutputNorm, names::kOutput, names::kAttnNorm, names::kAttnQ,
            names::kAttnK, names::kAttnV, names::kAttnOutput,
            TensorAlias{"model.layers.{layer}.self_attn.sinks", "blk.{layer}.attn_sinks.weight"},
            TensorAlias{"model.layers.{layer}.self_attn.attention_sink_bias",
                        "blk.{layer}.attn_sinks.weight"},
            TensorAlias{"blk.{layer}.post_attention_norm.weight", "blk.{layer}.ffn_norm.weight"},
            names::kFfnNorm, names::kFfnGate, names::kFfnUp, names::kFfnDown, names::kFfnGateInp,
            TensorAlias{"model.layers.{layer}.mlp.gate.bias", "blk.{layer}.ffn_gate_inp.bias"},
            TensorAlias{"model.layers.{layer}.mlp.gate.e_score_correction_bias",
                        "blk.{layer}.ffn_gate_inp.bias"},
            names::kFfnGateExps, names::kFfnUpExps, names::kFfnDownExps);

constexpr std::array kMimo2KeyAliases{
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeTheta,
    keys::kRopeParametersTheta,
    keys::kRopeParametersType,
    KeyAlias{"rope_parameters.type", "rope.scaling.type"},
    keys::kRopeParametersPartial,
    keys::kPartialRotary,
    keys::kSlidingWindow,
    KeyAlias{"attention_chunk_size", "attention.sliding_window"},
    keys::kHiddenAct,
    keys::kExperts,
    keys::kExpertsUsed,
    keys::kExpertWidth,
    KeyAlias{"n_routed_experts", "expert_count"},
    KeyAlias{"swa_num_attention_heads", "attention.head_count_swa"},
    KeyAlias{"swa_num_key_value_heads", "attention.head_count_kv_swa"},
    KeyAlias{"swa_head_dim", "attention.key_length_swa"},
    KeyAlias{"swa_v_head_dim", "attention.value_length_swa"},
    KeyAlias{"swa_rope_theta", "rope.freq_base_swa"},
    KeyAlias{"add_full_attention_sink_bias", "add_full_attention_sink_bias"},
    KeyAlias{"add_swa_attention_sink_bias", "add_swa_attention_sink_bias"},
    KeyAlias{"leading_dense_block_count", "leading_dense_block_count"},
    KeyAlias{"first_k_dense_replace", "leading_dense_block_count"},
    KeyAlias{"layernorm_epsilon", "attention.layer_norm_rms_epsilon"},
    KeyAlias{"v_head_dim", "attention.value_length"},
    KeyAlias{"moe_layer_freq", "moe_layer_freq"},
    KeyAlias{"hybrid_layer_pattern", "hybrid_layer_pattern"},
    KeyAlias{"attention_projection_layout", "attention_projection_layout"},
    KeyAlias{"attention_value_scale", "attention.value_scale"},
    KeyAlias{"sliding_window_size", "attention.sliding_window"},
    KeyAlias{"norm_topk_prob", "expert_weights_norm"},
    KeyAlias{"routed_scaling_factor", "expert_weights_scale"},
    KeyAlias{"scoring_func", "scoring_func"},
    KeyAlias{"topk_method", "topk_method"},
    KeyAlias{"n_group", "expert_group_count"},
    KeyAlias{"topk_group", "expert_group_used_count"},
    KeyAlias{"n_shared_experts", "expert_shared_count"},
    KeyAlias{"attention_bias", "attention.bias"},
};

constexpr std::array kMimo2Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt, Transform::kNone, "f"),
    FromKey("attention", "heads", "attention.head_count_swa", kInt, Transform::kNone, "s"),
    FromKey("attention", "heads", "attention.head_count", kInt, Transform::kNone, "s"),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt, Transform::kNone, "f"),
    FromKey("attention", "kv_heads", "attention.head_count_kv_swa", kInt, Transform::kNone, "s"),
    Int("attention", "kv_heads", 8, "s"),
    FromKey("attention", "key_dim", "attention.key_length", kInt, Transform::kNone, "f"),
    FromKey("attention", "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "s"),
    FromKey("attention", "key_dim", "attention.key_length", kInt, Transform::kNone, "s"),
    FromKey("attention", "value_dim", "attention.value_length", kInt, Transform::kNone, "f", true),
    FromKey("attention", "value_dim", "attention.key_length", kInt, Transform::kNone, "f"),
    FromKey("attention", "value_dim", "attention.value_length_swa", kInt, Transform::kNone, "s",
            true),
    FromKey("attention", "value_dim", "attention.value_length", kInt, Transform::kNone, "s", true),
    FromKey("attention", "value_dim", "attention.key_length_swa", kInt, Transform::kNone, "s"),
    FromKey("attention", "value_dim", "attention.key_length", kInt, Transform::kNone, "s"),
    When(Flag("attention", "padded_v", true), "attention_projection_layout", "fused_qkv"),
    FromKey("attention", "value_scale", "attention.value_scale", kReal, Transform::kNone, {}, true),
    Real("attention", "value_scale", 0.707),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt, "f"),
    FromKey("attention", "scale", "attention.key_length_swa", kReal, Transform::kRsqrt, "s"),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt, "s"),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "s"),
    Int("attention", "window", 128, "s"),
    Int("attention", "window", 0, "f"),
    Flag("attention", "sinks", true, "s"),
    Flag("attention", "sinks", false, "f"),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt, Transform::kNone, {}, true),
    Int("attention", "rope_dims", 64),
    FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, "f"),
    Real("attention", "rope_base", 10000000.0, "f"),
    FromKey("attention", "rope_base", "rope.freq_base_swa", kReal, Transform::kNone, "s"),
    Real("attention", "rope_base", 10000.0, "s"),
    Real("attention", "rope_scale", 1.0),
    Name("ffn_dense", "placement", "pre"),
    FromKey("ffn_dense", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn_dense", "activation", "silu"),
    FromKey("ffn_dense", "hidden", "feed_forward_length", kInt),
    Int("ffn_dense", "hidden", 16384),
    Name("moe", "placement", "pre"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "silu"),
    Int("moe", "hidden", 0),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    FromKey("moe", "expert_hidden", "feed_forward_length", kInt),
    Name("moe", "router", "sigmoid_topk"),
    Flag("moe", "router_bias", true),
    FromKey("moe", "normalize", "expert_weights_norm", kBool, Transform::kNone, {}, true),
    Flag("moe", "normalize", true),
    FromKey("moe", "route_scale", "expert_weights_scale", kReal, Transform::kNone, {}, true),
    Real("moe", "route_scale", 1.0),
    Name("moe", "router_input", "stream"),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Require("scoring_func", "sigmoid", true),
    Require("topk_method", "noaux_tc", true),
    RequireInt("expert_group_count", 1, true),
    RequireInt("expert_group_used_count", 1, true),
    RequireInt("expert_shared_count", 0, true),
    Require("hidden_act", "silu", true),
    Require("rope.scaling.type", "default", true),
    RequireReal("rope.partial_rotary_factor", 0.334, true),
    ParamRule{.key = "attention.bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "add_full_attention_sink_bias",
              .type = kBool,
              .value = {.flag = false},
              .optional = true},
    ParamRule{.key = "add_swa_attention_sink_bias",
              .type = kBool,
              .value = {.flag = true},
              .optional = true},
};

constexpr auto kMimo2Auxiliary = [] {
  std::array<AuxiliaryNamespace, kNativeAuxiliary.size() + 8> out{};
  std::ranges::copy(kNativeAuxiliary, out.begin());
  std::size_t next = kNativeAuxiliary.size();
  out[next++] = AuxiliaryNamespace{"audio_end_token_id", "tokenizer audio token"};
  out[next++] = AuxiliaryNamespace{"audio_start_token_id", "tokenizer audio token"};
  out[next++] = AuxiliaryNamespace{"auto_map.", "transformers auto class mapping"};
  out[next++] = AuxiliaryNamespace{"hybrid_block_size", "hybrid block size"};
  out[next++] = AuxiliaryNamespace{"moe_router_dtype", "router computation dtype"};
  out[next++] = AuxiliaryNamespace{"num_nextn_predict_layers", "MTP next-n prediction layer count"};
  out[next++] = AuxiliaryNamespace{"processor_config.", "multimodal processor configuration"};
  out[next++] = AuxiliaryNamespace{"vision_model_type", "vision model type"};
  return out;
}();

constexpr std::array<std::string_view, 4> kMimo2NullSemantics{
    "bos_token_id",
    "hybrid_block_size",
    "n_shared_experts",
    "routed_scaling_factor",
};

constexpr std::array<std::string_view, 3> kMimo2IgnoredPrefixes{
    "visual.",
    "model.mtp.",
    "mtp.",
};

// Trellis quantization (exllamav3/architecture/mimo_v2.py):
//  1. Folds `attention_value_scale` (0.707) into `o_proj`'s trellis weights before
//     quantization (`attn.o_proj.weight_scale = config.attention_value_scale`),
//     so serving applies `value_scale = 1.0`.
//  2. Scales layer 47's routed expert `up_proj` weights by `1/128` before
//     quantization (`interm_div = 128.0 if idx == 47 else 1.0`) so intermediate
//     activations stay within FP16 range, and compensates in the router with
//     `routed_scaling_factor * 128.0` on layer 47.
constexpr std::array kMimo2TrellisOverrides{
    ParamOverride{
        .slot = "attention", .param = "value_scale", .rule = Real("attention", "value_scale", 1.0)},
    ParamOverride{.slot = "moe",
                  .param = "route_scale",
                  .key = "expert_weights_scale",
                  .rule = ParamRule{.slot = "moe",
                                    .param = "route_scale",
                                    .key = "expert_weights_scale",
                                    .type = kReal,
                                    .transform = Transform::kScale,
                                    .value = {.real = 128.0},
                                    .optional = true,
                                    .when_layer = 47}},
    ParamOverride{.slot = "moe",
                  .param = "route_scale",
                  .key = "",
                  .rule = ParamRule{.slot = "moe",
                                    .param = "route_scale",
                                    .type = kReal,
                                    .value = {.real = 128.0},
                                    .when_layer = 47}},
};

constexpr std::array kMimo2TrellisDefaults{
    FromKey("moe", "route_scale", "expert_weights_scale", kReal, Transform::kNone, {}, true),
    Real("moe", "route_scale", 1.0),
};

constexpr auto kMimo2TrellisKeyAliases = [] {
  std::array<KeyAlias, kMimo2KeyAliases.size() - 1> out{};
  std::size_t next = 0;
  for (const KeyAlias& alias : kMimo2KeyAliases) {
    if (alias.source == "attention_value_scale") continue;
    out[next++] = alias;
  }
  return out;
}();

constexpr auto kMimo2TrellisAuxiliary = [] {
  std::array<AuxiliaryNamespace, kMimo2Auxiliary.size() + 1> out{};
  std::ranges::copy(kMimo2Auxiliary, out.begin());
  out[kMimo2Auxiliary.size()] =
      AuxiliaryNamespace{"attention_value_scale", "folded into trellis o_proj weights"};
  return out;
}();

constexpr SourceDialect Mimo2Dialect(std::string_view container,
                                     std::string_view architecture = "mimo2",
                                     std::string_view execution_architecture = {}) {
  if (container == "exl3") {
    return SourceDialect{
        .architecture = architecture,
        .container = container,
        .execution_architecture = execution_architecture,
        .overrides = kMimo2TrellisOverrides,
        .defaults = kMimo2TrellisDefaults,
        .tensor_aliases = kMimo2TensorAliases,
        .key_aliases = kMimo2TrellisKeyAliases,
        .auxiliary = kMimo2TrellisAuxiliary,
        .null_semantics = kMimo2NullSemantics,
        .ignored_tensor_prefixes = kMimo2IgnoredPrefixes,
    };
  }
  return SourceDialect{
      .architecture = architecture,
      .container = container,
      .execution_architecture = execution_architecture,
      .tensor_aliases = kMimo2TensorAliases,
      .key_aliases = kMimo2KeyAliases,
      .auxiliary = kMimo2Auxiliary,
      .null_semantics = kMimo2NullSemantics,
      .ignored_tensor_prefixes = kMimo2IgnoredPrefixes,
  };
}

constexpr std::array kMimo2Dialects{
    Mimo2Dialect("gguf"),
    Mimo2Dialect("safetensors"),
    Mimo2Dialect("safetensors", "mimo_v2"),
    Mimo2Dialect("safetensors", "MiMoV2ForCausalLM", "mimo2"),
    Mimo2Dialect("exl3"),
    Mimo2Dialect("exl3", "mimo_v2"),
    Mimo2Dialect("exl3", "MiMoV2ForCausalLM", "mimo2"),
    Mimo2Dialect("mlx"),
    Mimo2Dialect("mlx", "mimo_v2"),
    Mimo2Dialect("mlx", "MiMoV2ForCausalLM", "mimo2"),
};

// ============================================================================
// 3. Llama 4 Scout 17B-16E
// ============================================================================

constexpr std::array<std::string_view, 2> kLlama4SourceArchitectures{
    "llama4_text", "Llama4ForConditionalGeneration"};

constexpr std::array kLlama4Codes{
    LayerTypeCode{.value = 0, .type = 's', .label = "chunked_attention"},
    LayerTypeCode{.value = 1, .type = 'g', .label = "full_attention"},
};

constexpr std::array kLlama4Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn_dense",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .count_key = "interleave_moe_layer_step",
             .count_above = false,
             .count_is_step = true,
             .step_layers_key = "moe_layers"},
    SlotRule{.slot = "moe",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .count_key = "interleave_moe_layer_step",
             .count_above = true,
             .count_is_step = true,
             .step_layers_key = "moe_layers"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kLlama4Tensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{
        .pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm", .any_part = true},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q", .any_part = true},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k", .any_part = true},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .any_part = true},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .any_part = true},
    TensorRule{.pattern = names::kRopeFreqs.gguf,
               .slot = "attention",
               .role = "rope_freqs",
               .optional = true,
               .layer_types = "s",
               .any_part = true},
    TensorRule{
        .pattern = names::kFfnNorm.gguf, .slot = "ffn_dense", .role = "norm", .any_part = true},
    TensorRule{
        .pattern = names::kFfnGate.gguf, .slot = "ffn_dense", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn_dense", .role = "up", .any_part = true},
    TensorRule{
        .pattern = names::kFfnDown.gguf, .slot = "ffn_dense", .role = "down", .any_part = true},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "moe", .role = "norm", .any_part = true},
    TensorRule{
        .pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router", .any_part = true},
    TensorRule{
        .pattern = names::kFfnGateShexp.gguf, .slot = "moe", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUpShexp.gguf, .slot = "moe", .role = "up", .any_part = true},
    TensorRule{
        .pattern = names::kFfnDownShexp.gguf, .slot = "moe", .role = "down", .any_part = true},
    TensorRule{.pattern = names::kFfnGateUpExpsFused.gguf,
               .slot = "moe",
               .role = "gate_up_experts",
               .experts = true,
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnGateExps.gguf,
               .slot = "moe",
               .role = "gate_experts",
               .experts = true,
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnUpExps.gguf,
               .slot = "moe",
               .role = "up_experts",
               .experts = true,
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnDownExps.gguf,
               .slot = "moe",
               .role = "down_experts",
               .experts = true,
               .any_part = true},
    // NVFP4 routed experts' per-expert tensor scales, gathered by the importer
    // (import/expert_relayout.h): a gate_up stacked at its source has one
    // vector, which its gate and its up both read.
    TensorRule{.pattern = "blk.{layer}.ffn_gate_exps.weight_scale_2",
               .slot = "moe",
               .role = "gate_scale",
               .optional = true,
               .fallback = "blk.{layer}.ffn_gate_up_exps.weight_scale_2"},
    TensorRule{.pattern = "blk.{layer}.ffn_up_exps.weight_scale_2",
               .slot = "moe",
               .role = "up_scale",
               .optional = true,
               .fallback = "blk.{layer}.ffn_gate_up_exps.weight_scale_2"},
    TensorRule{.pattern = "blk.{layer}.ffn_down_exps.weight_scale_2",
               .slot = "moe",
               .role = "down_scale",
               .optional = true},
    // ModelOpt NVFP4's routed experts' static activation scale: unread (the
    // W4A4 products quantize activations with a dynamic per-row scale).
    TensorRule{.pattern = "blk.{layer}.ffn_gate_up_exps.input_scale",
               .slot = "moe",
               .optional = true,
               .unbound = true},
    TensorRule{.pattern = names::kOutputNorm.gguf,
               .slot = "final_norm",
               .role = "weight",
               .any_part = true},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

constexpr auto kLlama4TensorAliases = Aliases(
    names::kTokenEmbd, names::kOutputNorm, names::kOutput, names::kAttnNorm, names::kAttnQ,
    names::kAttnK, names::kAttnV, names::kAttnOutput, names::kFfnNorm, names::kFfnGate,
    names::kFfnUp, names::kFfnDown, names::kFfnGateInp, names::kFfnGateShexp, names::kFfnUpShexp,
    names::kFfnDownShexp, names::kFfnGateUpExpsFused, names::kFfnGateUpExpsFusedWeight,
    names::kFfnDownExpsFused, names::kFfnDownExpsFusedWeight, names::kFfnGateExps,
    names::kFfnUpExps, names::kFfnDownExps,
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.router.weight",
                names::kFfnGateInp.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.router.weight", names::kFfnGateInp.gguf},
    // HF's Llama4TextExperts: gate_up_proj's output columns are each expert's
    // gate, then its up (`gate, up = gate_up.chunk(2, dim=-1)`), the
    // gate_up_experts role's order; ModelOpt NVFP4's codes and block scales
    // (import/readers/hf_quant.cc) are read with the same columns.
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.experts.gate_up_proj",
                names::kFfnGateUpExpsFused.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.experts.gate_up_proj",
                names::kFfnGateUpExpsFused.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.experts.gate_up_proj.weight",
                names::kFfnGateUpExpsFused.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.experts.gate_up_proj.weight",
                names::kFfnGateUpExpsFused.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.experts.gate_up_proj_input_scale",
                "blk.{layer}.ffn_gate_up_exps.input_scale"},
    TensorAlias{"model.layers.{layer}.feed_forward.experts.gate_up_proj_input_scale",
                "blk.{layer}.ffn_gate_up_exps.input_scale"},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.experts.down_proj",
                names::kFfnDownExps.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.experts.down_proj", names::kFfnDownExps.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.experts.down_proj.weight",
                names::kFfnDownExps.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.experts.down_proj.weight",
                names::kFfnDownExps.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.shared_expert.gate_proj.weight",
                names::kFfnGateShexp.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.shared_expert.gate_proj.weight",
                names::kFfnGateShexp.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.shared_expert.up_proj.weight",
                names::kFfnUpShexp.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.shared_expert.up_proj.weight",
                names::kFfnUpShexp.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.shared_expert.down_proj.weight",
                names::kFfnDownShexp.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.shared_expert.down_proj.weight",
                names::kFfnDownShexp.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.gate_proj.weight",
                names::kFfnGate.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.gate_proj.weight", names::kFfnGate.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.up_proj.weight",
                names::kFfnUp.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.up_proj.weight", names::kFfnUp.gguf},
    TensorAlias{"language_model.model.layers.{layer}.feed_forward.down_proj.weight",
                names::kFfnDown.gguf},
    TensorAlias{"model.layers.{layer}.feed_forward.down_proj.weight", names::kFfnDown.gguf});

constexpr std::array kLlama4KeyAliases{
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeTheta,
    keys::kSlidingWindow,
    keys::kLayerTypes,
    keys::kExperts,
    keys::kExpertsUsed,
    keys::kExpertWidth,
    keys::kSharedExpertWidth,
    keys::kHiddenAct,
    KeyAlias{"num_local_experts", "expert_count"},
    KeyAlias{"interleave_moe_layer_step", "interleave_moe_layer_step"},
    KeyAlias{"moe_layers", "moe_layers"},
    KeyAlias{"no_rope_layers", "no_rope_layers"},
    KeyAlias{"intermediate_size_mlp", "feed_forward_length_mlp"},
    KeyAlias{"attention_chunk_size", "attention.sliding_window"},
    KeyAlias{"use_qk_norm", "attention.use_qk_norm"},
    KeyAlias{"attn_temperature_tuning", "attention.temperature_tuning"},
    KeyAlias{"floor_scale", "attention.floor_scale"},
    KeyAlias{"attn_scale", "attention.temperature_scale"},
    KeyAlias{"rope_scaling.rope_type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.type", "rope.scaling.type"},
    KeyAlias{"rope_scaling.factor", "rope.scaling.factor"},
    KeyAlias{"rope_scaling.original_max_position_embeddings",
             "rope.scaling.original_context_length"},
    KeyAlias{"rope_scaling.low_freq_factor", "rope.scaling.low_freq_factor"},
    KeyAlias{"rope_scaling.high_freq_factor", "rope.scaling.high_freq_factor"},
    keys::kRopeParametersTheta,
    keys::kRopeParametersType,
    KeyAlias{"rope_parameters.factor", "rope.scaling.factor"},
    KeyAlias{"rope_parameters.original_max_position_embeddings",
             "rope.scaling.original_context_length"},
    KeyAlias{"rope_parameters.low_freq_factor", "rope.scaling.low_freq_factor"},
    KeyAlias{"rope_parameters.high_freq_factor", "rope.scaling.high_freq_factor"},
};

constexpr std::array kLlama4Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromKey("attention", "value_dim", "attention.key_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "s"),
    Int("attention", "window", 8192, "s"),
    Int("attention", "window", 0, "g"),
    Flag("attention", "chunked_attention", true, "s"),
    Flag("attention", "chunked_attention", false, "g"),
    Flag("attention", "qk_norm", false),
    FromKey("attention", "qk_norm_unweighted", "attention.use_qk_norm", kBool, Transform::kNone,
            "s"),
    WhenInt(Flag("attention", "qk_norm_unweighted", false, "s"), "expert_count", 128),
    Flag("attention", "qk_norm_unweighted", true, "s"),
    Flag("attention", "qk_norm_unweighted", false, "g"),
    Name("attention", "rotation", "normal"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt, Transform::kNone, "s"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt, Transform::kNone, "s"),
    Int("attention", "rope_dims", 128, "s"),
    Int("attention", "rope_dims", 0, "g"),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 500000.0),
    FromTensor("attention", "rope_freqs", names::kRopeFreqs.gguf, "s"),
    Flag("attention", "rope_freqs", false),
    KeyEquals("attention", "llama3_rope", "rope.scaling.type", "llama3", "s"),
    When(FromKey("attention", "rope_scale", "rope.scaling.factor", kReal, Transform::kReciprocal,
                 "s", true),
         "rope.scaling.type", "linear"),
    Real("attention", "rope_scale", 1.0),
    When(FromKey("attention", "rope_factor", "rope.scaling.factor", kReal, Transform::kNone, "s",
                 true),
         "rope.scaling.type", "llama3"),
    When(FromKey("attention", "yarn_context", "rope.scaling.original_context_length", kInt,
                 Transform::kNone, "s", true),
         "rope.scaling.type", "llama3"),
    When(FromKey("attention", "low_freq_factor", "rope.scaling.low_freq_factor", kReal,
                 Transform::kNone, "s", true),
         "rope.scaling.type", "llama3"),
    When(FromKey("attention", "high_freq_factor", "rope.scaling.high_freq_factor", kReal,
                 Transform::kNone, "s", true),
         "rope.scaling.type", "llama3"),
    FromKey("attention", "attn_temp_tuning", "attention.temperature_tuning", kBool,
            Transform::kNone, "g"),
    Flag("attention", "attn_temp_tuning", true, "g"),
    Flag("attention", "attn_temp_tuning", false, "s"),
    FromKey("attention", "attn_temp_floor_scale", "attention.floor_scale", kReal, Transform::kNone,
            "g"),
    Real("attention", "attn_temp_floor_scale", 8192.0, "g"),
    FromKey("attention", "attn_temp_scale", "attention.temperature_scale", kReal, Transform::kNone,
            "g"),
    Real("attention", "attn_temp_scale", 0.1, "g"),
    Name("ffn_dense", "placement", "pre"),
    FromKey("ffn_dense", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn_dense", "activation", "silu"),
    FromKey("ffn_dense", "hidden", "feed_forward_length_mlp", kInt, Transform::kNone, {}, true),
    FromKey("ffn_dense", "hidden", "feed_forward_length", kInt),
    Int("ffn_dense", "hidden", 16384),
    Name("moe", "placement", "pre"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "silu"),
    FromKey("moe", "hidden", "expert_shared_feed_forward_length", kInt),
    FromKey("moe", "hidden", "expert_feed_forward_length", kInt),
    FromKey("moe", "hidden", "feed_forward_length", kInt),
    Int("moe", "hidden", 8192),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    FromKey("moe", "expert_hidden", "feed_forward_length", kInt),
    Name("moe", "router", "sigmoid_topk"),
    Name("moe", "router_input", "stream"),
    Flag("moe", "scale_expert_input", true),
    FromTensor("moe", "stacked", names::kFfnGateUpExpsFused.gguf),
    Flag("moe", "stacked", false),
    FromTensor("moe", "gate_scale", "blk.{layer}.ffn_gate_exps.weight_scale_2"),
    FromTensor("moe", "gate_scale", "blk.{layer}.ffn_gate_up_exps.weight_scale_2"),
    Flag("moe", "gate_scale", false),
    FromTensor("moe", "up_scale", "blk.{layer}.ffn_up_exps.weight_scale_2"),
    FromTensor("moe", "up_scale", "blk.{layer}.ffn_gate_up_exps.weight_scale_2"),
    Flag("moe", "up_scale", false),
    FromTensor("moe", "down_scale", "blk.{layer}.ffn_down_exps.weight_scale_2"),
    Flag("moe", "down_scale", false),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Require("hidden_act", "silu", true),
};

constexpr std::array kLlama4Lists{
    ListRequirement{.key = "moe_layers", .size = 1024, .min_size = 1, .optional = true},
};

constexpr std::array<std::string_view, 2> kLlama4NullSemantics{
    "moe_layers",
    "no_rope_layers",
};

constexpr auto kLlama4Auxiliary = Concat(
    kNativeAuxiliary,
    std::array{
        AuxiliaryNamespace{"llama4.vocab_size", "matches token_embd.weight rows",
                           "token_embd.weight", 1},
        AuxiliaryNamespace{"for_llm_compressor", "LLM Compressor export flag"},
        AuxiliaryNamespace{"attention_bias", "attention projection bias flag"},
        // The text config's training, router-loss and provenance keys.
        AuxiliaryNamespace{"text_config.attention_bias", "attention projection bias flag"},
        AuxiliaryNamespace{"text_config.attention_dropout", "training dropout configuration"},
        AuxiliaryNamespace{"text_config.initializer_range", "weight initializer scale"},
        AuxiliaryNamespace{"text_config.use_cache", "transformers generation cache default"},
        AuxiliaryNamespace{"text_config.torch_dtype", "checkpoint nominal dtype"},
        AuxiliaryNamespace{"text_config.bos_token_id", "tokenizer bos token id"},
        AuxiliaryNamespace{"text_config.pad_token_id", "tokenizer pad token id"},
        AuxiliaryNamespace{"text_config.output_router_logits", "training router-loss output"},
        AuxiliaryNamespace{"text_config.router_aux_loss_coef",
                           "training router auxiliary loss weight"},
        AuxiliaryNamespace{"text_config.router_jitter_noise",
                           "training router jitter (zero at inference)"},
        AuxiliaryNamespace{"text_config.for_llm_compressor", "LLM Compressor export flag"},
        AuxiliaryNamespace{"text_config._attn_implementation_autoset",
                           "transformers attention implementation record"},
        AuxiliaryNamespace{"boi_token_index", "vision begin-of-image token"},
        AuxiliaryNamespace{"eoi_token_index", "vision end-of-image token"},
        AuxiliaryNamespace{"image_token_index", "vision image token"},
    });

// ModelOpt NVFP4's per-tensor activation scales (unread but for the routed experts' gate_up
// one, whose presence declares W4A4: the matrices' own encodings are
// bound and activations stay in the model's precision) and its FP8 KV-cache scales (the KV
// cache here is F16, which the FP8 scales would only coarsen).
constexpr std::array<std::string_view, 20> kLlama4HfIgnored{
    "language_model.model.layers.{layer}.feed_forward.experts.down_proj_input_scale",
    "language_model.model.layers.{layer}.feed_forward.shared_expert.gate_proj.input_scale",
    "language_model.model.layers.{layer}.feed_forward.shared_expert.up_proj.input_scale",
    "language_model.model.layers.{layer}.feed_forward.shared_expert.down_proj.input_scale",
    "language_model.model.layers.{layer}.self_attn.q_proj.input_scale",
    "language_model.model.layers.{layer}.self_attn.k_proj.input_scale",
    "language_model.model.layers.{layer}.self_attn.v_proj.input_scale",
    "language_model.model.layers.{layer}.self_attn.o_proj.input_scale",
    "language_model.model.layers.{layer}.self_attn.k_proj.k_scale",
    "language_model.model.layers.{layer}.self_attn.v_proj.v_scale",
    "model.layers.{layer}.feed_forward.experts.down_proj_input_scale",
    "model.layers.{layer}.feed_forward.shared_expert.gate_proj.input_scale",
    "model.layers.{layer}.feed_forward.shared_expert.up_proj.input_scale",
    "model.layers.{layer}.feed_forward.shared_expert.down_proj.input_scale",
    "model.layers.{layer}.self_attn.q_proj.input_scale",
    "model.layers.{layer}.self_attn.k_proj.input_scale",
    "model.layers.{layer}.self_attn.v_proj.input_scale",
    "model.layers.{layer}.self_attn.o_proj.input_scale",
    "model.layers.{layer}.self_attn.k_proj.k_scale",
    "model.layers.{layer}.self_attn.v_proj.v_scale",
};

constexpr std::array<std::string_view, 4> kLlama4IgnoredPrefixes{
    "vision_model.", "multi_modal_projector.", "model.vision_tower.", "vision_tower."};

// ============================================================================
// 4. Muse Glimmer 30B
// ============================================================================

constexpr std::array<std::string_view, 2> kMuseGlimmerSourceArchitectures{
    "muse_glimmer", "MuseGlimmerForConditionalGeneration"};

constexpr std::array kMuseGlimmerCodes{
    LayerTypeCode{.value = 1, .type = 's', .label = "sliding_attention"},
    LayerTypeCode{.value = 0, .type = 'g', .label = "full_attention"},
};

constexpr std::array<std::string_view, 2> kMuseGlimmerIgnoredPrefixes{"model.vision_tower.",
                                                                      "vision_tower."};

constexpr std::array kMuseGlimmerSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kMuseGlimmerTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{
        .pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm", .any_part = true},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q", .any_part = true},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k", .any_part = true},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .any_part = true},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.attn_gate.weight",
               .slot = "attention",
               .role = "gate",
               .any_part = true},
    TensorRule{
        .pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm", .any_part = true},
    TensorRule{
        .pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm", .any_part = true},
    TensorRule{.pattern = names::kAttnPostNorm.gguf,
               .slot = "attention",
               .role = "post_norm",
               .any_part = true},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm", .any_part = true},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up", .any_part = true},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down", .any_part = true},
    TensorRule{
        .pattern = names::kFfnPostNorm.gguf, .slot = "ffn", .role = "post_norm", .any_part = true},
    TensorRule{.pattern = names::kOutputNorm.gguf,
               .slot = "final_norm",
               .role = "weight",
               .any_part = true},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

constexpr auto kMuseGlimmerTensorAliases = Aliases(
    names::kTokenEmbd, names::kOutputNorm, names::kOutput, names::kAttnNorm, names::kAttnQ,
    names::kAttnK, names::kAttnV, names::kAttnOutput,
    TensorAlias{"model.layers.{layer}.self_attn.gate_proj.weight", "blk.{layer}.attn_gate.weight"},
    TensorAlias{"model.language_model.layers.{layer}.self_attn.gate_proj.weight",
                "blk.{layer}.attn_gate.weight"},
    names::kAttnQNorm, names::kAttnKNorm, names::kAttnPostNorm, names::kFfnPreNorm, names::kFfnGate,
    names::kFfnUp, names::kFfnDown, names::kFfnPostNorm);

constexpr std::array kMuseGlimmerKeyAliases{
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeTheta,
    keys::kSlidingWindow,
    KeyAlias{"logit_scale", "logit_scale"},
    KeyAlias{"final_logit_scale", "logit_scale"},
    KeyAlias{"final_logit_softcapping", "final_logit_softcapping"},
};

constexpr std::array kMuseGlimmerParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    // The embedding rows are RMS-normed without a weight (llama.cpp's
    // `embd_norm`, the checkpoint's `embed_norm`) at the block epsilon, and
    // the sandwich's post-norms run at 1e-8 (`post_norm_eps`), not the block's.
    FromKey("embedding", "norm_eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("attention", "placement", "sandwich"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Real("attention", "post_eps", 1e-8),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromKey("attention", "value_dim", "attention.key_length", kInt),
    FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt),
    Flag("attention", "qk_norm", true),
    Flag("attention", "separate_output_gate", true),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "s"),
    Int("attention", "window", 2048, "s"),
    Int("attention", "window", 0, "g"),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt, Transform::kNone, "s"),
    Int("attention", "rope_dims", 128, "s"),
    Int("attention", "rope_dims", 0, "g"),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 500000.0),
    Real("attention", "rope_scale", 1.0),
    Name("ffn", "placement", "sandwich"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Real("ffn", "post_eps", 1e-8),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("output", "scale", "logit_scale", kReal, Transform::kNone, {}, true),
    Real("output", "scale", 0.1961161345243454),
    FromKey(kHeadsSlot, "softcap", "final_logit_softcapping", kReal, Transform::kNone, {}, true),
    Real(kHeadsSlot, "softcap", 20.0),
};

constexpr auto kMuseGlimmerGgufAuxiliary =
    Concat(kNativeAuxiliary,
           std::array{
               AuxiliaryNamespace{"muse-glimmer.vocab_size", "matches token_embd.weight rows",
                                  "token_embd.weight", 1},
               AuxiliaryNamespace{"muse-glimmer.rope.freq_base_swa",
                                  "SWA rotary base, matches rope.freq_base"},
               AuxiliaryNamespace{"general.sampling.", "checkpoint recommended sampling defaults"},
           });

constexpr std::array kMuseGlimmerGgufOverrides{
    ParamOverride{.slot = "attention",
                  .param = "rotation",
                  .key = std::string_view{},
                  .rule = Name("attention", "rotation", "normal")},
};

// The transformers spellings of the checkpoint (a conditional-generation
// model: the text tower under `model.language_model.`, which the importer reads as `model.`
// (spec::StripSourceTensorPrefix) beside the nested `text_config`, the head at the top).
constexpr TensorName kMuseEmbed{names::kTokenEmbd.gguf, "model.embed_tokens.weight"};
constexpr TensorName kMuseFinalNorm{names::kOutputNorm.gguf, "model.norm.weight"};
constexpr TensorName kMuseAttnNorm{names::kAttnNorm.gguf,
                                   "model.layers.{layer}.input_layernorm.weight"};
constexpr TensorName kMuseAttnQ{names::kAttnQ.gguf, "model.layers.{layer}.self_attn.q_proj.weight"};
constexpr TensorName kMuseAttnK{names::kAttnK.gguf, "model.layers.{layer}.self_attn.k_proj.weight"};
constexpr TensorName kMuseAttnV{names::kAttnV.gguf, "model.layers.{layer}.self_attn.v_proj.weight"};
constexpr TensorName kMuseAttnOutput{names::kAttnOutput.gguf,
                                     "model.layers.{layer}.self_attn.o_proj.weight"};
constexpr TensorName kMuseAttnGate{"blk.{layer}.attn_gate.weight",
                                   "model.layers.{layer}.self_attn.gate_proj.weight"};
constexpr TensorName kMuseAttnPostNorm{names::kAttnPostNorm.gguf,
                                       "model.layers.{layer}.post_attention_layernorm.weight"};
constexpr TensorName kMuseFfnNorm{names::kFfnPreNorm.gguf,
                                  "model.layers.{layer}.pre_feedforward_layernorm.weight"};
constexpr TensorName kMuseFfnGate{names::kFfnGate.gguf,
                                  "model.layers.{layer}.mlp.gate_proj.weight"};
constexpr TensorName kMuseFfnUp{names::kFfnUp.gguf, "model.layers.{layer}.mlp.up_proj.weight"};
constexpr TensorName kMuseFfnDown{names::kFfnDown.gguf,
                                  "model.layers.{layer}.mlp.down_proj.weight"};
constexpr TensorName kMuseFfnPostNorm{names::kFfnPostNorm.gguf,
                                      "model.layers.{layer}.post_feedforward_layernorm.weight"};

// The transformers form has no query/key norm tensors (the norms carry no weight).
constexpr std::array kMuseHfDropQkNorm{
    TensorEdit{.slot = "attention", .role = "q_norm", .drop = true},
    TensorEdit{.slot = "attention", .role = "k_norm", .drop = true},
};
constexpr auto kMuseHfTensors = Overlay<kMuseGlimmerTensors, kMuseHfDropQkNorm, kNoTensorRules>();

constexpr auto kMuseHfTensorAliases =
    Aliases(kMuseEmbed, kMuseFinalNorm, names::kOutput, kMuseAttnNorm, kMuseAttnQ, kMuseAttnK,
            kMuseAttnV, kMuseAttnOutput, kMuseAttnGate, kMuseAttnPostNorm, kMuseFfnNorm,
            kMuseFfnGate, kMuseFfnUp, kMuseFfnDown, kMuseFfnPostNorm);

// An EXL3 checkpoint: its vectors whole, its matrices as their trellis parts.
constexpr std::array kMuseTrellisMatrices{
    TrellisMatrix{kMuseAttnQ, "attention", "q"},
    TrellisMatrix{kMuseAttnK, "attention", "k"},
    TrellisMatrix{kMuseAttnV, "attention", "v"},
    TrellisMatrix{kMuseAttnOutput, "attention", "output"},
    TrellisMatrix{kMuseAttnGate, "attention", "gate"},
    TrellisMatrix{kMuseFfnGate, "ffn", "gate"},
    TrellisMatrix{kMuseFfnUp, "ffn", "up"},
    TrellisMatrix{kMuseFfnDown, "ffn", "down"},
    TrellisMatrix{names::kOutput, "output", "weight"},
};
constexpr auto kMuseTrellisNames = TrellisNames(kMuseTrellisMatrices);
constexpr std::array kMuseTrellisVectors = {
    TensorRule{.pattern = kMuseEmbed.hf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = kMuseAttnNorm.hf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = kMuseAttnPostNorm.hf, .slot = "attention", .role = "post_norm"},
    TensorRule{.pattern = kMuseFfnNorm.hf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = kMuseFfnPostNorm.hf, .slot = "ffn", .role = "post_norm"},
    TensorRule{.pattern = kMuseFinalNorm.hf, .slot = "final_norm", .role = "weight"},
};
constexpr auto kMuseTrellisTensors =
    Concat(kMuseTrellisVectors, TrellisRules(kMuseTrellisMatrices, kMuseTrellisNames));
constexpr auto kMuseTrellisMarkers = TrellisMarkerAliases(kMuseTrellisNames);

// The checkpoint's config keys (the text tower nested under `text_config`).
constexpr std::array kMuseGlimmerHfKeyAliases{
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeParametersTheta,
    keys::kSlidingWindow,
    keys::kRopeParametersType,
    KeyAlias{"output_multiplier", "logit_scale"},
    KeyAlias{"final_logit_softcapping", "final_logit_softcapping"},
    KeyAlias{"post_norm_eps", "post_norm_eps"},
    KeyAlias{"qk_scale_factor", "qk_scale_factor"},
};

// The transformers form: queries are RMS-normed without a weight, then scaled
// by `qk_scale_factor` (which, rotation being linear, folds into the score
// scale: qk_scale_factor / sqrt(head_dim)); the keys are normed alone. The
// block norms are stored as w and folded to 1 + w in F32 at import by
// norm.plus_one (clearing the components' zero-centered flag); the final norm
// (`MuseGlimmerRMSNorm`) is not zero-centered and explicitly opts out with
// `norm_zero_centered = false` so FoldTensors / ValidateFoldReceipts cover
// only the block norms.
constexpr std::array kMuseGlimmerHfFolds{
    FoldRule{.fold = "norm.plus_one", .container = "safetensors", .imported = true},
    FoldRule{.fold = "norm.plus_one", .container = "exl3", .imported = true},
};
constexpr std::array kMuseGlimmerHfOverrides{
    ParamOverride{.slot = "attention",
                  .param = "qk_norm",
                  .key = std::string_view{},
                  .rule = Flag("attention", "qk_norm", false)},
    ParamOverride{.slot = "attention",
                  .param = "scale",
                  .rule = ParamRule{.slot = "attention",
                                    .param = "scale",
                                    .numerator_key = "qk_scale_factor",
                                    .divisor_key = "attention.key_length",
                                    .type = kReal,
                                    .transform = Transform::kQuotientRoot}},
};
constexpr std::array kMuseGlimmerHfParams = {
    Flag("attention", "qk_norm_unweighted", true),
    ZeroCenteredNorm("attention"),
    ZeroCenteredNorm("ffn"),
    Flag("final_norm", "norm_zero_centered", false),
    FromKey("attention", "post_eps", "post_norm_eps", kReal, Transform::kNone, {}, true),
    FromKey("ffn", "post_eps", "post_norm_eps", kReal, Transform::kNone, {}, true),
    // The checkpoint's own statements this mapping implements or the importer must refuse.
    Require("model_type", "muse_glimmer_text", false),
    Require("hidden_activation", "silu", false),
    Require("rope.scaling.type", "default", true),
    ParamRule{.key = "attention_bias",
              .type = ValueType::kBool,
              .value = {.flag = false},
              .optional = true},
};
// The text-only import's account of the other keys (the vision tower, its adapter and projector,
// the nested text config's provenance). The dialect reads `layer_types` as each layer's type
// and holds `layer_rope_theta` to it (MuseGlimmerDialect, kMuseGlimmerHfLayerValues).
constexpr auto kMuseGlimmerHfAuxiliary = Concat(
    kNativeAuxiliary,
    std::array{
        AuxiliaryNamespace{"image_token_id",
                           "vision placeholder token outside this text-only import"},
        AuxiliaryNamespace{"video_token_id",
                           "vision placeholder token outside this text-only import"},
        AuxiliaryNamespace{"out_hidden_size", "vision adapter width outside this text-only import"},
        AuxiliaryNamespace{"projector_hidden_act",
                           "vision projector outside this text-only import"},
        AuxiliaryNamespace{"projector_hidden_size",
                           "vision projector outside this text-only import"},
        AuxiliaryNamespace{"text_config.attention_dropout", "training dropout configuration"},
        AuxiliaryNamespace{"text_config.bos_token_id", "tokenizer bos token id"},
        AuxiliaryNamespace{"text_config.dtype", "checkpoint nominal dtype"},
        AuxiliaryNamespace{"text_config.initializer_range", "weight initializer scale"},
        AuxiliaryNamespace{"text_config.use_cache", "transformers generation cache default"},
        AuxiliaryNamespace{"text_config.pad_token_id", "tokenizer padding token id"},
    });
constexpr std::array<std::string_view, 3> kMuseGlimmerHfIgnoredPrefixes{
    "model.vision_tower.", "model.vision_adapter.", "model.vision_projection."};
// Static FP8 activation scales the engine does not apply (the ModelOpt
// projections run W8A16, as F2's Ornith FP8 projections do).
constexpr std::array<std::string_view, 9> kMuseGlimmerHfIgnored{
    "model.layers.{layer}.self_attn.q_proj.input_scale",
    "model.layers.{layer}.self_attn.k_proj.input_scale",
    "model.layers.{layer}.self_attn.v_proj.input_scale",
    "model.layers.{layer}.self_attn.o_proj.input_scale",
    "model.layers.{layer}.self_attn.gate_proj.input_scale",
    "model.layers.{layer}.mlp.gate_proj.input_scale",
    "model.layers.{layer}.mlp.up_proj.input_scale",
    "model.layers.{layer}.mlp.down_proj.input_scale",
    "lm_head.input_scale"};
constexpr std::array kMuseGlimmerHfPresence{
    TensorPresenceRequirement{.flag = "text_config.tie_word_embeddings",
                              .tensor = names::kOutput.gguf},
    TensorPresenceRequirement{.flag = "tie_word_embeddings", .tensor = names::kOutput.gguf}};
// An untied EXL3 head's codes are present.
constexpr std::array kMuseGlimmerTrellisPresence{TensorPresenceRequirement{
    .flag = "text_config.tie_word_embeddings",
    .tensor = TrellisPartName(kMuseTrellisNames, kMuseTrellisMatrices.size() - 1, 0)}};

// `layer_rope_theta`: 0 exactly on the global (NoPE) layers, the rotary base
// (`rope_parameters.rope_theta`) on every other.
constexpr std::array kMuseGlimmerHfLayerValues{
    LayerValueRequirement{.key = "layer_rope_theta",
                          .zero_type = 'g',
                          .equals_key = "rope.freq_base",
                          .confirms_types = true},
};

constexpr SourceDialect MuseGlimmerDialect(std::string_view container,
                                           std::string_view architecture = "muse-glimmer") {
  if (container == "gguf") {
    return SourceDialect{
        .architecture = "muse-glimmer",
        .container = container,
        .source_architectures = kMuseGlimmerSourceArchitectures,
        .overrides = kMuseGlimmerGgufOverrides,
        .tensor_aliases = kMuseGlimmerTensorAliases,
        .key_aliases = kMuseGlimmerKeyAliases,
        .auxiliary = kMuseGlimmerGgufAuxiliary,
        .ignored_tensor_prefixes = kMuseGlimmerIgnoredPrefixes,
    };
  }
  const bool trellis = container == "exl3";
  return SourceDialect{
      .architecture = architecture,  // "muse_glimmer": the config's model_type
      .container = container,
      .key_prefix = "text_config",
      .source_key_prefix = "text_config.",
      // The config's own per-layer schedule (`text_config.layer_types`,
      // "sliding_attention" / "full_attention") gives each layer's type, and
      // `layer_rope_theta` must agree with it. With `layer_types` absent the
      // "sssg" pattern repeats from layer 0 only when `layer_rope_theta`
      // confirms it: vLLM's default counts the pattern back from the last
      // layer instead, so a config stating neither is ambiguous and refused.
      .layer_count_key = "block_count",
      .layer_types = "sssg",
      .layer_type_key = "layer_types",
      .layer_type_codes = kMuseGlimmerCodes,
      .layer_values = kMuseGlimmerHfLayerValues,
      .explicit_layer_rules = true,
      .overrides = kMuseGlimmerHfOverrides,
      .params = kMuseGlimmerHfParams,
      .tensors = trellis ? std::span<const TensorRule>(kMuseTrellisTensors)
                         : std::span<const TensorRule>(kMuseHfTensors),
      .folds = kMuseGlimmerHfFolds,
      .tensor_aliases = trellis ? std::span<const TensorAlias>(kMuseTrellisMarkers)
                                : std::span<const TensorAlias>(kMuseHfTensorAliases),
      .key_aliases = kMuseGlimmerHfKeyAliases,
      .auxiliary = kMuseGlimmerHfAuxiliary,
      .ignored_tensors = kMuseGlimmerHfIgnored,
      .ignored_tensor_prefixes = kMuseGlimmerHfIgnoredPrefixes,
      .tensor_presence =
          trellis ? std::span<const TensorPresenceRequirement>(kMuseGlimmerTrellisPresence)
                  : std::span<const TensorPresenceRequirement>(kMuseGlimmerHfPresence),
  };
}

// The containers with an archived checkpoint and a checked dialect (no MLX conversion of Muse is
// archived, and its norm convention is unverified).
constexpr std::array<std::string_view, 3> kMuseContainers{"gguf", "safetensors", "exl3"};

// Join independent prompts within the batch budget while limiting each long prompt to 2K rows.
constexpr std::array kMusePolicies = {
    PolicyRule{.max_context = 16384,
               .max_slots = 4,
               .text = "max_decode_rows 16\nvector_rows 16\nenable owner_solo_prompts\n",
               .prompts_alone = false,
               .joined_prompt_rows = 4096,
               .prefill_chunk = 2048},
    PolicyRule{.text = "max_decode_rows 16\nvector_rows 16\n",
               .prompts_alone = true,
               .prefill_chunk = 1024},
};

constexpr std::array kMuseGlimmerDialects{
    MuseGlimmerDialect("gguf"),
    MuseGlimmerDialect("safetensors"),
    MuseGlimmerDialect("safetensors", "muse_glimmer"),
    MuseGlimmerDialect("exl3"),
    MuseGlimmerDialect("exl3", "muse_glimmer"),
};

// ============================================================================
// 5. MiniCPM5-MoE (MiniCPM5-15B-A2.5B)
// ============================================================================
// GGUF architecture `minicpm5_moe` (llama.cpp minicpm5-moe.cpp):
// - LLAMA_ROPE_TYPE_NEOX ("neox")
// - GQA with pre-o_proj sigmoid output gate (`blk.{layer}.attn_gate.weight`,
//   shape [width, heads * head_dim] -> `attention.dense` `separate_output_gate`)
// - `leading_dense_block_count` dense SwiGLU layers followed by sparse MoE
//   layers (160 routed experts, top-16, sigmoid routing with `exp_probs_b.bias`,
//   normalized & scaled by `expert_weights_scale`, plus 1 shared expert).

constexpr std::array kMiniCpm5MoeSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn_dense",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .count_key = "leading_dense_block_count"},
    SlotRule{.slot = "moe",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .count_key = "leading_dense_block_count",
             .count_above = true},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kMiniCpm5MoeTensors = {
    TensorRule{.pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v"},
    TensorRule{.pattern = "blk.{layer}.attn_gate.weight", .slot = "attention", .role = "gate"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn_dense", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn_dense", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn_dense", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn_dense", .role = "down"},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "moe", .role = "norm"},
    TensorRule{.pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router"},
    TensorRule{.pattern = "blk.{layer}.exp_probs_b.bias", .slot = "moe", .role = "router_bias"},
    TensorRule{.pattern = names::kFfnGateExps.gguf,
               .slot = "moe",
               .role = "gate_experts",
               .experts = true},
    TensorRule{
        .pattern = names::kFfnUpExps.gguf, .slot = "moe", .role = "up_experts", .experts = true},
    TensorRule{.pattern = names::kFfnDownExps.gguf,
               .slot = "moe",
               .role = "down_experts",
               .experts = true},
    TensorRule{.pattern = names::kFfnGateShexp.gguf, .slot = "moe", .role = "gate"},
    TensorRule{.pattern = names::kFfnUpShexp.gguf, .slot = "moe", .role = "up"},
    TensorRule{.pattern = names::kFfnDownShexp.gguf, .slot = "moe", .role = "down"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf},
};

constexpr std::array kMiniCpm5MoeParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromOrRatio("attention", "key_dim", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromOrRatio("attention", "value_dim", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromOrRatio("attention", "scale", "attention.key_length", "embedding_length",
                "attention.head_count", kReal, Transform::kRsqrt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt),
    FromOrRatio("attention", "rope_dims", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 10000.0),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "separate_output_gate", true),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Name("ffn_dense", "placement", "pre"),
    FromKey("ffn_dense", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn_dense", "activation", "silu"),
    FromKey("ffn_dense", "hidden", "feed_forward_length", kInt),
    Name("moe", "placement", "pre"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "silu"),
    FromKey("moe", "hidden", "expert_feed_forward_length", kInt),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe", "router", "sigmoid_topk"),
    Flag("moe", "router_bias", true),
    Flag("moe", "router_f32", true),
    FromKey("moe", "normalize", "expert_weights_norm", kBool, Transform::kNone, {}, true),
    Flag("moe", "normalize", true),
    FromKey("moe", "route_scale", "expert_weights_scale", kReal, Transform::kNone, {}, true),
    Real("moe", "route_scale", 1.0),
    Name("moe", "router_input", "stream"),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    RequireInt("expert_gating_func", 2, true),
    RequireInt("expert_shared_count", 1, true),
};

constexpr std::array kMiniCpm5MoeDialects{
    SourceDialect{.architecture = "minicpm5_moe", .container = "gguf", .auxiliary = kGgufAuxiliary},
};

}  // namespace

const Mapping& GptOssMapping() {
  static const Mapping mapping{
      .architecture = "gpt-oss",
      .source_architectures = kGptOssSourceArchitectures,
      .version = 1,
      .pipeline = PipelineKind::kLlm,
      .layer_count_key = "block_count",
      .layer_types = "sf",
      .layer_type_key = "layer_types",
      .layer_type_codes = kGptOssCodes,
      .slots = kGptOssSlots,
      .tensors = kGptOssTensors,
      .params = kGptOssParams,
      .policies = kDensePolicies,
      .containers = kFrontierContainers,
      .tensor_aliases = kGptOssTensorAliases,
      .key_aliases = kGptOssKeyAliases,
      .auxiliary = kGptOssAuxiliary,
      .extended_components = true,
  };
  return mapping;
}

const Mapping& Mimo2Mapping() {
  static const Mapping mapping{
      .architecture = "mimo2",
      .source_architectures = kMimo2SourceArchitectures,
      .version = 1,
      .pipeline = PipelineKind::kLlm,
      .layer_count_key = "block_count",
      .layer_types = "fs",
      .layer_type_key = "hybrid_layer_pattern",
      .layer_type_codes = kMimo2Codes,
      .slots = kMimo2Slots,
      .tensors = kMimo2Tensors,
      .params = kMimo2Params,
      .policies = kDensePolicies,
      .containers = kFrontierContainers,
      .tensor_aliases = kMimo2TensorAliases,
      .key_aliases = kMimo2KeyAliases,
      .auxiliary = kMimo2Auxiliary,
      .extended_components = true,
      .null_semantics = kMimo2NullSemantics,
      .ignored_tensor_prefixes = kMimo2IgnoredPrefixes,
      .dialects = kMimo2Dialects,
  };
  return mapping;
}

const Mapping& Llama4Mapping() {
  static const Mapping mapping{
      .architecture = "llama4",
      .source_architectures = kLlama4SourceArchitectures,
      .version = 1,
      .pipeline = PipelineKind::kLlm,
      .source_key_prefix = "text_config.",
      .layer_count_key = "block_count",
      .layer_types = "sssg",
      .layer_type_key = "layer_types",
      .layer_type_codes = kLlama4Codes,
      .slots = kLlama4Slots,
      .tensors = kLlama4Tensors,
      .params = kLlama4Params,
      .layer_flags_key = "no_rope_layers",
      .layer_flag_type = 's',
      .policies = kDensePolicies,
      .containers = kFrontierContainers,
      .tensor_aliases = kLlama4TensorAliases,
      .key_aliases = kLlama4KeyAliases,
      .auxiliary = kLlama4Auxiliary,
      .lists = kLlama4Lists,
      .extended_components = true,
      .ignored_tensors = kLlama4HfIgnored,
      .null_semantics = kLlama4NullSemantics,
      .ignored_tensor_prefixes = kLlama4IgnoredPrefixes,
  };
  return mapping;
}

const Mapping& MuseGlimmerMapping() {
  static const Mapping mapping{
      .architecture = "muse-glimmer",
      .source_architectures = kMuseGlimmerSourceArchitectures,
      .version = 1,
      .pipeline = PipelineKind::kLlm,
      .layer_count_key = "block_count",
      .layer_types = "sssg",
      .layer_type_key = "attention.sliding_window_pattern",
      .layer_type_codes = kMuseGlimmerCodes,
      .slots = kMuseGlimmerSlots,
      .tensors = kMuseGlimmerTensors,
      .params = kMuseGlimmerParams,
      .policies = kMusePolicies,
      .containers = kMuseContainers,
      .tensor_aliases = kMuseGlimmerTensorAliases,
      .key_aliases = kMuseGlimmerKeyAliases,
      .auxiliary = kMuseGlimmerGgufAuxiliary,
      .extended_components = true,
      .ignored_tensor_prefixes = kMuseGlimmerIgnoredPrefixes,
      .dialects = kMuseGlimmerDialects,
  };
  return mapping;
}

const Mapping& MiniCpm5MoeMapping() {
  static const Mapping mapping{
      .architecture = "minicpm5_moe",
      .version = 1,
      .pipeline = PipelineKind::kLlm,
      .layer_count_key = "block_count",
      .layer_types = "g",
      .slots = kMiniCpm5MoeSlots,
      .tensors = kMiniCpm5MoeTensors,
      .params = kMiniCpm5MoeParams,
      .policies = kDensePolicies,
      .containers = kGgufContainers,
      .extended_components = true,
      .dialects = kMiniCpm5MoeDialects,
  };
  return mapping;
}

}  // namespace llmp::spec::mappings
