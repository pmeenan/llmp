// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/mla.h"

#include <array>
#include <cstdint>
#include <string_view>

#include "format/encoding.h"
#include "format/tensor_format.h"
#include "spec/mapping.h"
#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"
#include "spec/spec.h"

namespace llmp::spec::mappings {
namespace {

using enum ValueType;

constexpr TensorRule Plain(std::string_view pattern, std::string_view slot, std::string_view role,
                           std::string_view layer_types = {}, bool optional = false) {
  return {.pattern = pattern,
          .slot = slot,
          .role = role,
          .optional = optional,
          .layer_types = layer_types};
}

constexpr TensorRule Experts(std::string_view pattern, std::string_view slot, std::string_view role,
                             std::string_view layer_types = {}, bool optional = false) {
  return {.pattern = pattern,
          .slot = slot,
          .role = role,
          .experts = true,
          .optional = optional,
          .layer_types = layer_types};
}

// ---------------------------------------------------------------- kimi-linear

constexpr std::array kKimiLinearCodes = {
    LayerTypeCode{.value = 0, .type = 'k'},
    LayerTypeCode{.value = 1, .type = 'm'},
};

constexpr std::array kKimiLinearSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "kda_attn", .site = Site::kLayer, .kind = "attention.kda", .layer_types = "k"},
    SlotRule{.slot = "mla_attn", .site = Site::kLayer, .kind = "attention.mla", .layer_types = "m"},
    SlotRule{.slot = "dense_ffn",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .count_key = "leading_dense_block_count",
             .count_above = false},
    SlotRule{.slot = "moe_ffn",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .count_key = "leading_dense_block_count",
             .count_above = true},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kKimiLinearFolds = {
    FoldRule{.fold = "ssm.a_neg_exp", .container = "gguf", .imported = false},
};

constexpr std::array kKimiLinearTensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    // 'k' attention (KDA)
    Plain(names::kAttnNorm.gguf, "kda_attn", "input_norm", "k"),
    Plain(names::kAttnQ.gguf, "kda_attn", "q", "k"),
    Plain(names::kAttnK.gguf, "kda_attn", "k", "k"),
    Plain(names::kAttnV.gguf, "kda_attn", "v", "k"),
    Plain("blk.{layer}.ssm_conv1d_q.weight", "kda_attn", "q_conv", "k"),
    Plain("blk.{layer}.ssm_conv1d_k.weight", "kda_attn", "k_conv", "k"),
    Plain("blk.{layer}.ssm_conv1d_v.weight", "kda_attn", "v_conv", "k"),
    Plain("blk.{layer}.ssm_f_a.weight", "kda_attn", "f_a", "k"),
    Plain("blk.{layer}.ssm_f_b.weight", "kda_attn", "f_b", "k"),
    Plain("blk.{layer}.ssm_beta.weight", "kda_attn", "beta", "k"),
    Plain("blk.{layer}.ssm_a", "kda_attn", "a", "k"),
    Plain("blk.{layer}.ssm_dt.bias", "kda_attn", "dt_bias", "k"),
    Plain("blk.{layer}.ssm_g_a.weight", "kda_attn", "g_a", "k"),
    Plain("blk.{layer}.ssm_g_b.weight", "kda_attn", "g_b", "k"),
    Plain("blk.{layer}.ssm_norm.weight", "kda_attn", "norm", "k"),
    Plain(names::kAttnOutput.gguf, "kda_attn", "output", "k"),
    // 'm' attention (MLA)
    Plain(names::kAttnNorm.gguf, "mla_attn", "norm", "m"),
    Plain(names::kAttnQ.gguf, "mla_attn", "q", "m"),
    Plain("blk.{layer}.attn_kv_a_mqa.weight", "mla_attn", "kv_a", "m"),
    Plain("blk.{layer}.attn_kv_a_norm.weight", "mla_attn", "kv_a_norm", "m"),
    Plain("blk.{layer}.attn_k_b.weight", "mla_attn", "k_b", "m"),
    Plain("blk.{layer}.attn_v_b.weight", "mla_attn", "v_b", "m"),
    Plain(names::kAttnOutput.gguf, "mla_attn", "output", "m"),
    // dense_ffn (layer 0)
    Plain(names::kFfnNorm.gguf, "dense_ffn", "norm"),
    Plain(names::kFfnGate.gguf, "dense_ffn", "gate"),
    Plain(names::kFfnUp.gguf, "dense_ffn", "up"),
    Plain(names::kFfnDown.gguf, "dense_ffn", "down"),
    // moe_ffn (layers 1..26)
    Plain(names::kFfnNorm.gguf, "moe_ffn", "norm"),
    Plain(names::kFfnGateInp.gguf, "moe_ffn", "router"),
    Plain("blk.{layer}.exp_probs_b.bias", "moe_ffn", "router_bias"),
    Experts(names::kFfnGateExps.gguf, "moe_ffn", "gate_experts"),
    Experts(names::kFfnUpExps.gguf, "moe_ffn", "up_experts"),
    Experts(names::kFfnDownExps.gguf, "moe_ffn", "down_experts"),
    Plain(names::kFfnGateShexp.gguf, "moe_ffn", "gate"),
    Plain(names::kFfnUpShexp.gguf, "moe_ffn", "up"),
    Plain(names::kFfnDownShexp.gguf, "moe_ffn", "down"),
    // head
    Plain(names::kOutputNorm.gguf, "final_norm", "weight"),
    Plain(names::kOutput.gguf, "output", "weight"),
};

constexpr std::array kKimiLinearTensorAliases = {
    TensorAlias{"blk.{layer}.ffn_gate_inp.bias", "blk.{layer}.exp_probs_b.bias"},
};

constexpr std::array kKimiLinearRequirements = {
    ScalarRequirement{
        .key = "expert_gating_func", .reject_equal = 2, .require_equal = true, .optional = true},
    ScalarRequirement{.key = "expert_group_used_count",
                      .reject_equal = 1,
                      .require_equal = true,
                      .optional = true},
    ScalarRequirement{
        .key = "expert_shared_count", .reject_equal = 1, .require_equal = true, .optional = true},
};

constexpr std::array kKimiLinearAuxiliary = {
    AuxiliaryNamespace{"general.", "GGUF general model and provenance metadata"},
    AuxiliaryNamespace{"tokenizer.", "GGUF tokenizer and chat template metadata"},
    AuxiliaryNamespace{"quantize.", "GGUF quantization tool metadata"},
    AuxiliaryNamespace{"kimi-linear.vocab_size", "matches token_embd.weight rows",
                       "token_embd.weight", 1},
    AuxiliaryNamespace{"kimi-linear.attention.key_length",
                       "MLA key cache width kv_lora_rank + qk_rope_dim"},
    AuxiliaryNamespace{"kimi-linear.attention.key_length_mla",
                       "MLA query head width qk_nope_dim + qk_rope_dim"},
    AuxiliaryNamespace{"kimi-linear.attention.value_length", "unread GGUF attention value length"},
};

constexpr std::array kKimiLinearLists = {
    ListRequirement{.key = "attention.head_count_kv",
                    .size = kLayerLimit,
                    .min_size = 1,
                    .per_layer = true,
                    .allow_unstated_extra = true},
};

constexpr std::array kKimiLinearParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    // kda_attn
    Name("kda_attn", "placement", "pre", "k"),
    FromKey("kda_attn", "eps", "attention.layer_norm_rms_epsilon", kReal, Transform::kNone, "k"),
    FromKey("kda_attn", "heads", "attention.head_count", kInt, Transform::kNone, "k"),
    FromKey("kda_attn", "head_dim", "kda.head_dim", kInt, Transform::kNone, "k", true),
    Int("kda_attn", "head_dim", 16, "k"),
    FromKey("kda_attn", "conv", "ssm.conv_kernel", kInt, Transform::kNone, "k"),
    FromTensorDim("kda_attn", "f_rank", "blk.{layer}.ssm_f_a.weight", 0, "k"),
    Int("kda_attn", "f_rank", 128, "k"),
    FromTensorDim("kda_attn", "g_rank", "blk.{layer}.ssm_g_a.weight", 0, "k"),
    Int("kda_attn", "g_rank", 128, "k"),
    // mla_attn
    Name("mla_attn", "placement", "pre", "m"),
    FromKey("mla_attn", "eps", "attention.layer_norm_rms_epsilon", kReal, Transform::kNone, "m"),
    FromKey("mla_attn", "heads", "attention.head_count", kInt, Transform::kNone, "m"),
    Int("mla_attn", "q_lora_rank", 0, "m"),
    FromKey("mla_attn", "kv_lora_rank", "attention.kv_lora_rank", kInt, Transform::kNone, "m"),
    FromTensorDim("mla_attn", "qk_nope_dim", "blk.{layer}.attn_k_b.weight", -1, "m"),
    Int("mla_attn", "qk_nope_dim", 128, "m"),
    FromKey("mla_attn", "qk_rope_dim", "rope.dimension_count", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "v_dim", "attention.value_length_mla", kInt, Transform::kNone, "m", true),
    FromTensorDim("mla_attn", "v_dim", "blk.{layer}.attn_v_b.weight", 1, "m"),
    Int("mla_attn", "v_dim", 128, "m"),
    FromKey("mla_attn", "rope_base", "rope.freq_base", kReal, Transform::kNone, "m", true),
    Real("mla_attn", "rope_base", 10000.0, "m"),
    Flag("mla_attn", "split_kv_b", true, "m"),
    Flag("mla_attn", "nope", true, "m"),
    // dense_ffn
    Name("dense_ffn", "placement", "pre"),
    FromKey("dense_ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("dense_ffn", "activation", "silu"),
    FromKey("dense_ffn", "hidden", "feed_forward_length", kInt),
    // moe_ffn
    Name("moe_ffn", "placement", "pre"),
    FromKey("moe_ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe_ffn", "activation", "silu"),
    FromKey("moe_ffn", "hidden", "expert_feed_forward_length", kInt),
    FromKey("moe_ffn", "experts", "expert_count", kInt),
    FromKey("moe_ffn", "used", "expert_used_count", kInt),
    FromKey("moe_ffn", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe_ffn", "router", "sigmoid_topk"),
    Name("moe_ffn", "router_input", "stream"),
    Flag("moe_ffn", "normalize", true),
    FromKey("moe_ffn", "route_scale", "expert_weights_scale", kReal, Transform::kNone, {}, true),
    Real("moe_ffn", "route_scale", 1.0),
    Flag("moe_ffn", "router_bias", true),
    Flag("moe_ffn", "stacked", false),
    // final_norm
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
};

constexpr Mapping kKimiLinearMapping = {
    .architecture = "kimi-linear",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "km",
    .layer_type_key = "attention.head_count_kv",
    .layer_type_codes = kKimiLinearCodes,
    .slots = kKimiLinearSlots,
    .tensors = kKimiLinearTensors,
    .params = kKimiLinearParams,
    .folds = kKimiLinearFolds,
    .policies = kDensePolicies,
    .containers = kGgufContainers,
    .tensor_aliases = kKimiLinearTensorAliases,
    .auxiliary = kKimiLinearAuxiliary,
    .requirements = kKimiLinearRequirements,
    .lists = kKimiLinearLists,
    .extended_components = true,
};

// ---------------------------------------------------------------- deepseek2

constexpr std::array kDeepSeek2Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.mla"},
    SlotRule{.slot = "dense_ffn",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .count_key = "leading_dense_block_count",
             .count_above = false},
    SlotRule{.slot = "moe_ffn",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .count_key = "leading_dense_block_count",
             .count_above = true},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kDeepSeek2Tensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    // attention
    Plain(names::kAttnNorm.gguf, "attention", "norm"),
    Plain("blk.{layer}.attn_q_a.weight", "attention", "q_a"),
    Plain("blk.{layer}.attn_q_a_norm.weight", "attention", "q_a_norm"),
    Plain("blk.{layer}.attn_q_b.weight", "attention", "q_b"),
    Plain("blk.{layer}.attn_kv_a_mqa.weight", "attention", "kv_a", {}, false),
    Plain("blk.{layer}.attn_kv_a_norm.weight", "attention", "kv_a_norm"),
    Plain("blk.{layer}.attn_k_b.weight", "attention", "k_b"),
    Plain("blk.{layer}.attn_v_b.weight", "attention", "v_b"),
    Plain(names::kAttnOutput.gguf, "attention", "output"),
    // dense_ffn (layer 0)
    Plain(names::kFfnNorm.gguf, "dense_ffn", "norm"),
    Plain(names::kFfnGate.gguf, "dense_ffn", "gate"),
    Plain(names::kFfnUp.gguf, "dense_ffn", "up"),
    Plain(names::kFfnDown.gguf, "dense_ffn", "down"),
    // moe_ffn (layers 1..46)
    Plain(names::kFfnNorm.gguf, "moe_ffn", "norm"),
    Plain(names::kFfnGateInp.gguf, "moe_ffn", "router"),
    Plain("blk.{layer}.exp_probs_b.bias", "moe_ffn", "router_bias", {}, true),
    Experts(names::kFfnGateExps.gguf, "moe_ffn", "gate_experts"),
    Experts(names::kFfnUpExps.gguf, "moe_ffn", "up_experts"),
    Experts(names::kFfnDownExps.gguf, "moe_ffn", "down_experts"),
    Plain("blk.{layer}.ffn_gate_exps.weight_scale_2", "moe_ffn", "gate_scale", {}, true),
    Plain("blk.{layer}.ffn_up_exps.weight_scale_2", "moe_ffn", "up_scale", {}, true),
    Plain("blk.{layer}.ffn_down_exps.weight_scale_2", "moe_ffn", "down_scale", {}, true),
    Plain(names::kFfnGateShexp.gguf, "moe_ffn", "gate", {}, true),
    Plain(names::kFfnUpShexp.gguf, "moe_ffn", "up", {}, true),
    Plain(names::kFfnDownShexp.gguf, "moe_ffn", "down", {}, true),
    // head
    Plain(names::kOutputNorm.gguf, "final_norm", "weight"),
    Plain(names::kOutput.gguf, "output", "weight"),
};

constexpr std::array kDeepSeek2TensorAliases = {
    TensorAlias{"blk.{layer}.attn_kv_a.weight", "blk.{layer}.attn_kv_a_mqa.weight"},
    TensorAlias{"blk.{layer}.ffn_gate_inp.bias", "blk.{layer}.exp_probs_b.bias"},
};

constexpr std::array kDeepSeek2Requirements = {
    ScalarRequirement{.key = "attention.head_count_kv",
                      .reject_equal = 1,
                      .require_equal = true,
                      .optional = true},
    ScalarRequirement{
        .key = "expert_gating_func", .reject_equal = 2, .require_equal = true, .optional = true},
    ScalarRequirement{
        .key = "expert_group_count", .reject_equal = 1, .require_equal = true, .optional = true},
    ScalarRequirement{.key = "expert_group_used_count",
                      .reject_equal = 1,
                      .require_equal = true,
                      .optional = true},
    ScalarRequirement{
        .key = "expert_shared_count", .reject_equal = 1, .require_equal = true, .optional = true},
};

constexpr std::array kDeepSeek2Auxiliary = {
    AuxiliaryNamespace{"general.", "GGUF general model and provenance metadata"},
    AuxiliaryNamespace{"tokenizer.", "GGUF tokenizer and chat template metadata"},
    AuxiliaryNamespace{"quantize.", "GGUF quantization tool metadata"},
    AuxiliaryNamespace{"deepseek2.vocab_size", "matches token_embd.weight rows",
                       "token_embd.weight", 1},
    AuxiliaryNamespace{"deepseek2.attention.key_length",
                       "MLA key cache width kv_lora_rank + qk_rope_dim"},
    AuxiliaryNamespace{"deepseek2.attention.key_length_mla",
                       "MLA query head width qk_nope_dim + qk_rope_dim"},
    AuxiliaryNamespace{"deepseek2.attention.value_length", "MLA value cache width kv_lora_rank"},
};

constexpr std::array kDeepSeek2Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    // attention
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "q_lora_rank", "attention.q_lora_rank", kInt),
    FromKey("attention", "kv_lora_rank", "attention.kv_lora_rank", kInt),
    FromTensorDim("attention", "qk_nope_dim", "blk.{layer}.attn_k_b.weight", -1),
    Int("attention", "qk_nope_dim", 192),
    FromKey("attention", "qk_rope_dim", "rope.dimension_count", kInt),
    FromKey("attention", "v_dim", "attention.value_length_mla", kInt, Transform::kNone, {}, true),
    FromTensorDim("attention", "v_dim", "blk.{layer}.attn_v_b.weight", 1),
    Int("attention", "v_dim", 256),
    FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, {}, true),
    Real("attention", "rope_base", 10000.0),
    Flag("attention", "split_kv_b", true),
    Flag("attention", "nope", false),
    // dense_ffn
    Name("dense_ffn", "placement", "pre"),
    FromKey("dense_ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("dense_ffn", "activation", "silu"),
    FromKey("dense_ffn", "hidden", "feed_forward_length", kInt),
    // moe_ffn
    Name("moe_ffn", "placement", "pre"),
    FromKey("moe_ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe_ffn", "activation", "silu"),
    FromKey("moe_ffn", "hidden", "expert_feed_forward_length", kInt),
    FromKey("moe_ffn", "experts", "expert_count", kInt),
    FromKey("moe_ffn", "used", "expert_used_count", kInt),
    FromKey("moe_ffn", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe_ffn", "router", "sigmoid_topk"),
    Name("moe_ffn", "router_input", "stream"),
    FromKey("moe_ffn", "normalize", "expert_weights_norm", kBool, Transform::kNone, {}, true),
    Flag("moe_ffn", "normalize", true),
    FromKey("moe_ffn", "route_scale", "expert_weights_scale", kReal, Transform::kNone, {}, true),
    Real("moe_ffn", "route_scale", 1.0),
    FromTensor("moe_ffn", "router_bias", "blk.{layer}.exp_probs_b.bias"),
    Flag("moe_ffn", "router_bias", false),
    Flag("moe_ffn", "stacked", false),
    // final_norm
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
};

// A GGUF that keeps the checkpoint's NextN (MTP) block stores it after the
// trunk and counts it in `block_count` (llama.cpp's `nextn_predict_layers`):
// the stage is the layers before it (Mapping::trailing_layers_key).
constexpr Mapping kDeepSeek2Mapping = {
    .architecture = "deepseek2",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .trailing_layers_key = "nextn_predict_layers",
    .layer_types = "m",
    .slots = kDeepSeek2Slots,
    .tensors = kDeepSeek2Tensors,
    .params = kDeepSeek2Params,
    .policies = kDensePolicies,
    .containers = kGgufContainers,
    .tensor_aliases = kDeepSeek2TensorAliases,
    .auxiliary = kDeepSeek2Auxiliary,
    .requirements = kDeepSeek2Requirements,
    .extended_components = true,
};

// ---------------------------------------------------------------- mistral4

constexpr std::array<std::string_view, 1> kMistral4SourceArchitectures = {"mistral3"};
constexpr std::array<std::string_view, 3> kMistral4Containers = {"gguf", "safetensors", "exl3"};

constexpr std::array kMistral4Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.mla"},
    SlotRule{.slot = "moe_ffn", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

// A per-expert output scale: ExLlamaV3's export of Mistral 4 (architecture/
// mistral4.py interm_div = 128) stores each routed expert's up projection
// times 1/128 (Linear weight_scale, applied before quantization: "the expert
// tensors arrive already rescaled", block_sparse_mlp.py) and the compensating
// per-expert factor, 128, under the key `mlp.None` (ExLlamaV3 1.4.0, which
// made the published exports, wrote its per_expert_scale under a None key;
// 1.6.6 neither reads nor writes it and re-derives 128 from interm_div, which
// its std router multiplies into the chosen experts' weights). Linear in the
// expert output, so the component's expert_scale carries it. The EXL3 dialect
// requires it (kMistralTrellisOverrides): the pre-scale is in the trellis either
// way, so an export without the tensor cannot be described and is refused.
constexpr std::string_view kMistralExpertScale = "blk.{layer}.ffn_exp_scale.weight";

constexpr std::array kMistral4Tensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    // attention
    Plain(names::kAttnNorm.gguf, "attention", "norm"),
    Plain("blk.{layer}.attn_q_a.weight", "attention", "q_a"),
    Plain("blk.{layer}.attn_q_a_norm.weight", "attention", "q_a_norm"),
    Plain("blk.{layer}.attn_q_b.weight", "attention", "q_b"),
    Plain("blk.{layer}.attn_kv_a_mqa.weight", "attention", "kv_a"),
    Plain("blk.{layer}.attn_kv_a_norm.weight", "attention", "kv_a_norm"),
    Plain("blk.{layer}.attn_k_b.weight", "attention", "k_b", {}, true),
    Plain("blk.{layer}.attn_v_b.weight", "attention", "v_b", {}, true),
    Plain("blk.{layer}.attn_kv_b.weight", "attention", "kv_b", {}, true),
    Plain(names::kAttnOutput.gguf, "attention", "output"),
    // moe_ffn
    Plain(names::kFfnNorm.gguf, "moe_ffn", "norm"),
    Plain(names::kFfnGateInp.gguf, "moe_ffn", "router"),
    Experts(names::kFfnGateUpExpsFused.gguf, "moe_ffn", "gate_up_experts", {}, true),
    Experts(names::kFfnGateExps.gguf, "moe_ffn", "gate_experts", {}, true),
    Experts(names::kFfnUpExps.gguf, "moe_ffn", "up_experts", {}, true),
    Experts(names::kFfnDownExps.gguf, "moe_ffn", "down_experts"),
    Plain("blk.{layer}.ffn_gate_exps.weight_scale_2", "moe_ffn", "gate_scale", {}, true),
    Plain("blk.{layer}.ffn_up_exps.weight_scale_2", "moe_ffn", "up_scale", {}, true),
    Plain("blk.{layer}.ffn_down_exps.weight_scale_2", "moe_ffn", "down_scale", {}, true),
    Plain(names::kFfnGateShexp.gguf, "moe_ffn", "gate", {}, true),
    Plain(names::kFfnUpShexp.gguf, "moe_ffn", "up", {}, true),
    Plain(names::kFfnDownShexp.gguf, "moe_ffn", "down", {}, true),
    Plain(kMistralExpertScale, "moe_ffn", "expert_scale", {}, true),
    // head
    Plain(names::kOutputNorm.gguf, "final_norm", "weight"),
    Plain(names::kOutput.gguf, "output", "weight"),
};

constexpr std::array kMistral4Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    // attention
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "q_lora_rank", "attention.q_lora_rank", kInt),
    FromKey("attention", "kv_lora_rank", "attention.kv_lora_rank", kInt),
    FromTensorDim("attention", "qk_nope_dim", "blk.{layer}.attn_k_b.weight", -1),
    FromKey("attention", "qk_nope_dim", "attention.qk_nope_length", kInt, Transform::kNone, {},
            true),
    // The widths, the RoPE base and the router's normalization have no
    // canonical default: each container's reference reader supplies its own
    // when the checkpoint is silent (kMistralGgufDefaults, kMistralHfDefaults).
    FromKey("attention", "qk_rope_dim", "rope.dimension_count", kInt, Transform::kNone, {}, true),
    FromKey("attention", "v_dim", "attention.value_length_mla", kInt, Transform::kNone, {}, true),
    FromTensorDim("attention", "v_dim", "blk.{layer}.attn_v_b.weight", 1),
    FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, {}, true),
    // The YaRN keys a checkpoint omits, as both references read them: no
    // factor is no frequency scaling (llama.cpp's freq scale 1; a
    // transformers yarn config must state it: the HF dialect requires
    // rope_type yarn and transformers raises without the factor, a source the
    // published exports never are), the original context falls back to the
    // trained one (llama.cpp llama-model.cpp n_ctx_orig_yarn = n_ctx_train;
    // transformers standardize_rope_params: max_position_embeddings), beta
    // fast/slow 32/1 (llama-hparams.h; _compute_yarn_parameters).
    FromKey("attention", "rope_factor", "rope.scaling.factor", kReal, Transform::kNone, {}, true),
    Real("attention", "rope_factor", 1.0),
    FromKey("attention", "yarn_context", "rope.scaling.original_context_length", kInt,
            Transform::kNone, {}, true),
    FromKey("attention", "yarn_context", "context_length", kInt, Transform::kNone, {}, true),
    FromKey("attention", "beta_fast", "rope.scaling.yarn_beta_fast", kReal, Transform::kNone, {},
            true),
    Real("attention", "beta_fast", 32.0),
    FromKey("attention", "beta_slow", "rope.scaling.yarn_beta_slow", kReal, Transform::kNone, {},
            true),
    Real("attention", "beta_slow", 1.0),
    FromKey("attention", "yarn_log_multiplier", "rope.scaling.mscale", kReal, Transform::kNone, {},
            true),
    // YaRN: the checkpoint's mscale_all_dim (HF) or yarn_log_multiplier (GGUF)
    // sets the RoPE magnitude correction get_mscale(f, mscale) /
    // get_mscale(f, mscale_all_dim) = 1 (transformers _compute_yarn_parameters;
    // absent, both upstreams leave YaRN's own magnitude). Mistral 4's softmax
    // scale is plain 1/sqrt(qk_head_dim): Mistral's transformers contribution
    // (3b5032739b modular_mistral4.py: scaling = qk_head_dim ** -0.5),
    // params.json's yarn apply_scale false, vLLM's Mistral-format path and
    // ExLlamaV3 v1.6.6; transformers' later yarn_apply_mscale (PR #47435) and
    // llama.cpp's deepseek2 graph fold DeepSeek's mscale^2 in instead
    // (docs/experiments/m35-f8-mistral-small-4 section 1b).
    Flag("attention", "plain_softmax", true),
    FromKey("attention", "yarn_log_multiplier", "rope.scaling.yarn_log_multiplier", kReal,
            Transform::kDivideTenth, {}, true),
    FromTensor("attention", "split_kv_b", "blk.0.attn_k_b.weight"),
    Flag("attention", "split_kv_b", false),
    Flag("attention", "nope", false),
    // kv_a's stored output width: an EXL3 export pads it (320) to 384, and the
    // component reads its first kv_lora_rank + qk_rope_dim outputs.
    FromTensorDim("attention", "kv_a_width", "blk.{layer}.attn_kv_a_mqa.weight", 0),
    // The latent (absorbed) cache for both layouts: a merged kv_b (the HF
    // checkpoints' kv_b_proj) is split into its k_b and v_b views.
    Name("attention", "cache", "latent"),
    // Llama 4 query scaling, 1 + beta ln(1 + floor(pos / length)) after RoPE
    // (transformers modeling_mistral4.py get_llama_4_attn_scale: beta is
    // rope_parameters.llama_4_scaling_beta, length its
    // original_max_position_embeddings; llama.cpp's deepseek2 graph reads
    // attention.temperature_scale and temperature_length). Only the checkpoint
    // states beta, so there is no default: a GGUF that does not declare it
    // (the published ones; llama.cpp's Mistral 4 converter drops it) is served
    // only where the scale is 1, below `length` (kMistralGgufOverrides), and a
    // transformers-form or EXL3 config must state it (kMistralHfOverrides; its
    // modeling code cannot run without it).
    FromKey("attention", "attn_temp_scale", "attention.temperature_scale", kReal, Transform::kNone,
            {}, true),
    FromKey("attention", "attn_temp_length", "attention.temperature_length", kInt, Transform::kNone,
            {}, true),
    FromKey("attention", "attn_temp_length", "rope.scaling.original_context_length", kInt,
            Transform::kNone, {}, true),
    // moe_ffn
    Name("moe_ffn", "placement", "pre"),
    FromKey("moe_ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe_ffn", "activation", "silu"),
    FromKey("moe_ffn", "hidden", "expert_feed_forward_length", kInt),
    FromKey("moe_ffn", "experts", "expert_count", kInt),
    FromKey("moe_ffn", "used", "expert_used_count", kInt),
    FromKey("moe_ffn", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe_ffn", "router", "softmax_topk"),
    Name("moe_ffn", "router_input", "stream"),
    FromKey("moe_ffn", "normalize", "expert_weights_norm", kBool, Transform::kNone, {}, true),
    // An absent routed scale is 1 in both references (transformers
    // Mistral4Config routed_scaling_factor 1.0; llama.cpp's build_moe_ffn
    // leaves weights unscaled for expert_weights_scale 0, its default).
    FromKey("moe_ffn", "route_scale", "expert_weights_scale", kReal, Transform::kNone, {}, true),
    Real("moe_ffn", "route_scale", 1.0),
    FromTensor("moe_ffn", "stacked", "blk.0.ffn_gate_up_exps.weight"),
    Flag("moe_ffn", "stacked", false),
    FromTensor("moe_ffn", "expert_scales", "blk.0.ffn_exp_scale.weight"),
    Flag("moe_ffn", "expert_scales", false),
    FromTensor("moe_ffn", "gate_scale", "blk.{layer}.ffn_gate_exps.weight_scale_2"),
    Flag("moe_ffn", "gate_scale", false),
    FromTensor("moe_ffn", "up_scale", "blk.{layer}.ffn_up_exps.weight_scale_2"),
    Flag("moe_ffn", "up_scale", false),
    FromTensor("moe_ffn", "down_scale", "blk.{layer}.ffn_down_exps.weight_scale_2"),
    Flag("moe_ffn", "down_scale", false),
    // final_norm
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
};

constexpr std::array kMistralGgufTensors = {
    TensorAlias{"blk.{layer}.attn_kv_a.weight", "blk.{layer}.attn_kv_a_mqa.weight"},
};

constexpr std::array kMistralGgufRequirements = {
    ScalarRequirement{.key = "attention.head_count_kv",
                      .reject_equal = 1,
                      .require_equal = true,
                      .optional = true},
    ScalarRequirement{
        .key = "expert_group_count", .reject_equal = 1, .require_equal = true, .optional = true},
    ScalarRequirement{.key = "expert_group_used_count",
                      .reject_equal = 1,
                      .require_equal = true,
                      .optional = true},
    ScalarRequirement{
        .key = "expert_shared_count", .reject_equal = 1, .require_equal = true, .optional = true},
    ScalarRequirement{.key = "leading_dense_block_count",
                      .reject_equal = 0,
                      .require_equal = true,
                      .optional = true},
};

constexpr std::array kMistralGgufAuxiliary = {
    AuxiliaryNamespace{"general.", "GGUF general model and provenance metadata"},
    AuxiliaryNamespace{"tokenizer.", "GGUF tokenizer and chat template metadata"},
    AuxiliaryNamespace{"quantize.", "GGUF quantization tool metadata"},
    AuxiliaryNamespace{"mistral4.vocab_size", "matches token_embd.weight rows", "token_embd.weight",
                       1},
    AuxiliaryNamespace{"mistral4.attention.key_length",
                       "MLA key cache width kv_lora_rank + qk_rope_dim"},
    AuxiliaryNamespace{"mistral4.attention.key_length_mla",
                       "MLA query head width qk_nope_dim + qk_rope_dim"},
    AuxiliaryNamespace{"mistral4.attention.value_length", "MLA value cache width kv_lora_rank"},
    AuxiliaryNamespace{"mistral4.feed_forward_length",
                       "unread dense FFN width on all-MoE Mistral 4"},
};

constexpr auto kMistralHfTensors = Aliases(
    names::kTokenEmbd, names::kAttnNorm, names::kOutputNorm, names::kOutput, names::kFfnNorm,
    names::kFfnGateInp, names::kFfnGateShexp, names::kFfnUpShexp, names::kFfnDownShexp,
    names::kFfnGateExps, names::kFfnUpExps, names::kFfnDownExps,
    TensorAlias{"model.layers.{layer}.self_attn.q_a_proj.weight", "blk.{layer}.attn_q_a.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.q_a_layernorm.weight",
                "blk.{layer}.attn_q_a_norm.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.q_b_proj.weight", "blk.{layer}.attn_q_b.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.kv_a_proj_with_mqa.weight",
                "blk.{layer}.attn_kv_a_mqa.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.kv_a_layernorm.weight",
                "blk.{layer}.attn_kv_a_norm.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.kv_b_proj.weight", "blk.{layer}.attn_kv_b.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    // transformers' Mistral4MoE names its shared expert `shared_experts`.
    TensorAlias{"model.layers.{layer}.mlp.shared_experts.gate_proj.weight",
                names::kFfnGateShexp.gguf},
    TensorAlias{"model.layers.{layer}.mlp.shared_experts.up_proj.weight", names::kFfnUpShexp.gguf},
    TensorAlias{"model.layers.{layer}.mlp.shared_experts.down_proj.weight",
                names::kFfnDownShexp.gguf},
    TensorAlias{"model.layers.{layer}.mlp.None", kMistralExpertScale},
    // Mistral consolidated safetensors (params.json + consolidated-*.safetensors,
    // e.g. compressed-tensors NVFP4A16).
    TensorAlias{"tok_embeddings.weight", names::kTokenEmbd.gguf},
    TensorAlias{"norm.weight", names::kOutputNorm.gguf},
    TensorAlias{"layers.{layer}.attention_norm.weight", names::kAttnNorm.gguf},
    TensorAlias{"layers.{layer}.attention.wq_a.weight", "blk.{layer}.attn_q_a.weight"},
    TensorAlias{"layers.{layer}.attention.q_a_norm.weight", "blk.{layer}.attn_q_a_norm.weight"},
    TensorAlias{"layers.{layer}.attention.wq_b.weight", "blk.{layer}.attn_q_b.weight"},
    TensorAlias{"layers.{layer}.attention.wkv_a_with_mqa.weight",
                "blk.{layer}.attn_kv_a_mqa.weight"},
    TensorAlias{"layers.{layer}.attention.kv_a_norm.weight", "blk.{layer}.attn_kv_a_norm.weight"},
    TensorAlias{"layers.{layer}.attention.wkv_b.weight", "blk.{layer}.attn_kv_b.weight"},
    TensorAlias{"layers.{layer}.attention.wo.weight", names::kAttnOutput.gguf},
    TensorAlias{"layers.{layer}.ffn_norm.weight", names::kFfnNorm.gguf},
    TensorAlias{"layers.{layer}.gate.weight", names::kFfnGateInp.gguf},
    TensorAlias{"layers.{layer}.experts.{expert}.w1.weight", names::kFfnGateExps.gguf},
    TensorAlias{"layers.{layer}.experts.{expert}.w3.weight", names::kFfnUpExps.gguf},
    TensorAlias{"layers.{layer}.experts.{expert}.w2.weight", names::kFfnDownExps.gguf},
    TensorAlias{"layers.{layer}.shared_experts.w1.weight", names::kFfnGateShexp.gguf},
    TensorAlias{"layers.{layer}.shared_experts.w3.weight", names::kFfnUpShexp.gguf},
    TensorAlias{"layers.{layer}.shared_experts.w2.weight", names::kFfnDownShexp.gguf});

constexpr std::array kMistralHfKeys = {
    KeyAlias{"num_hidden_layers", "block_count"},
    KeyAlias{"text_config.num_hidden_layers", "block_count"},
    KeyAlias{"hidden_size", "embedding_length"},
    KeyAlias{"text_config.hidden_size", "embedding_length"},
    KeyAlias{"max_position_embeddings", "context_length"},
    KeyAlias{"text_config.max_position_embeddings", "context_length"},
    KeyAlias{"num_attention_heads", "attention.head_count"},
    KeyAlias{"text_config.num_attention_heads", "attention.head_count"},
    KeyAlias{"q_lora_rank", "attention.q_lora_rank"},
    KeyAlias{"text_config.q_lora_rank", "attention.q_lora_rank"},
    KeyAlias{"kv_lora_rank", "attention.kv_lora_rank"},
    KeyAlias{"text_config.kv_lora_rank", "attention.kv_lora_rank"},
    KeyAlias{"v_head_dim", "attention.value_length_mla"},
    KeyAlias{"text_config.v_head_dim", "attention.value_length_mla"},
    KeyAlias{"rms_norm_eps", "attention.layer_norm_rms_epsilon"},
    KeyAlias{"text_config.rms_norm_eps", "attention.layer_norm_rms_epsilon"},
    KeyAlias{"num_local_experts", "expert_count"},
    KeyAlias{"text_config.num_local_experts", "expert_count"},
    KeyAlias{"n_routed_experts", "expert_count"},
    KeyAlias{"text_config.n_routed_experts", "expert_count"},
    KeyAlias{"norm_topk_prob", "expert_weights_norm"},
    KeyAlias{"text_config.norm_topk_prob", "expert_weights_norm"},
    KeyAlias{"routed_scaling_factor", "expert_weights_scale"},
    KeyAlias{"text_config.routed_scaling_factor", "expert_weights_scale"},
    KeyAlias{"num_experts_per_tok", "expert_used_count"},
    KeyAlias{"text_config.num_experts_per_tok", "expert_used_count"},
    KeyAlias{"moe_intermediate_size", "expert_feed_forward_length"},
    KeyAlias{"text_config.moe_intermediate_size", "expert_feed_forward_length"},
    KeyAlias{"rope_theta", "rope.freq_base"},
    KeyAlias{"text_config.rope_theta", "rope.freq_base"},
    KeyAlias{"rope_parameters.rope_theta", "rope.freq_base"},
    KeyAlias{"text_config.rope_parameters.rope_theta", "rope.freq_base"},
    KeyAlias{"rope_parameters.factor", "rope.scaling.factor"},
    KeyAlias{"text_config.rope_parameters.factor", "rope.scaling.factor"},
    KeyAlias{"rope_parameters.original_max_position_embeddings",
             "rope.scaling.original_context_length"},
    KeyAlias{"text_config.rope_parameters.original_max_position_embeddings",
             "rope.scaling.original_context_length"},
    KeyAlias{"rope_parameters.Beta_fast", "rope.scaling.yarn_beta_fast"},
    KeyAlias{"text_config.rope_parameters.Beta_fast", "rope.scaling.yarn_beta_fast"},
    KeyAlias{"rope_parameters.beta_fast", "rope.scaling.yarn_beta_fast"},
    KeyAlias{"text_config.rope_parameters.beta_fast", "rope.scaling.yarn_beta_fast"},
    KeyAlias{"rope_parameters.Beta_slow", "rope.scaling.yarn_beta_slow"},
    KeyAlias{"text_config.rope_parameters.Beta_slow", "rope.scaling.yarn_beta_slow"},
    KeyAlias{"rope_parameters.beta_slow", "rope.scaling.yarn_beta_slow"},
    KeyAlias{"text_config.rope_parameters.beta_slow", "rope.scaling.yarn_beta_slow"},
    KeyAlias{"rope_parameters.mscale", "rope.scaling.mscale"},
    KeyAlias{"text_config.rope_parameters.mscale", "rope.scaling.mscale"},
    KeyAlias{"qk_rope_head_dim", "rope.dimension_count"},
    KeyAlias{"text_config.qk_rope_head_dim", "rope.dimension_count"},
    KeyAlias{"qk_nope_head_dim", "attention.qk_nope_length"},
    KeyAlias{"text_config.qk_nope_head_dim", "attention.qk_nope_length"},
    KeyAlias{"rope_parameters.rope_type", "rope.scaling.type"},
    KeyAlias{"text_config.rope_parameters.rope_type", "rope.scaling.type"},
    KeyAlias{"rope_parameters.llama_4_scaling_beta", "attention.temperature_scale"},
    KeyAlias{"text_config.rope_parameters.llama_4_scaling_beta", "attention.temperature_scale"},
    KeyAlias{"rope_parameters.mscale_all_dim", "rope.scaling.mscale", "rope_parameters.mscale"},
    KeyAlias{"text_config.rope_parameters.mscale_all_dim", "rope.scaling.mscale",
             "text_config.rope_parameters.mscale"},
    // Mistral consolidated params.json keys.
    KeyAlias{"n_layers", "block_count"},
    KeyAlias{"dim", "embedding_length"},
    KeyAlias{"n_heads", "attention.head_count"},
    KeyAlias{"norm_eps", "attention.layer_norm_rms_epsilon"},
    KeyAlias{"moe.num_experts", "expert_count"},
    KeyAlias{"moe.num_experts_per_tok", "expert_used_count"},
    KeyAlias{"moe.expert_hidden_dim", "expert_feed_forward_length"},
    KeyAlias{"moe.routed_scale", "expert_weights_scale"},
    KeyAlias{"moe.first_k_dense_replace", "first_k_dense_replace"},
    KeyAlias{"moe.num_expert_groups", "expert_group_count"},
    KeyAlias{"moe.num_expert_groups_per_tok", "expert_group_used_count"},
    KeyAlias{"moe.num_shared_experts", "expert_shared_count"},
    KeyAlias{"moe.route_every_n", "moe.route_every_n"},
    KeyAlias{"tied_embeddings", "tie_word_embeddings"},
    KeyAlias{"llama_4_scaling.beta", "attention.temperature_scale"},
    KeyAlias{"llama_4_scaling.original_max_position_embeddings", "attention.temperature_length"},
    KeyAlias{"yarn.factor", "rope.scaling.factor"},
    KeyAlias{"yarn.original_max_position_embeddings", "rope.scaling.original_context_length"},
    KeyAlias{"yarn.beta", "rope.scaling.yarn_beta_fast"},
    KeyAlias{"yarn.alpha", "rope.scaling.yarn_beta_slow"},
    KeyAlias{"yarn.apply_scale", "yarn.apply_scale"},
};

// The Pixtral tower and projector (P3b-2, not imported yet).
constexpr std::array<std::string_view, 8> kMistralHfIgnoredPrefixes{
    "vision_tower.",           "multi_modal_projector.",
    "model.vision_tower.",     "model.multi_modal_projector.",
    "vision_encoder.",         "vision_language_adapter.",
    "patch_merger.",           "pre_mm_projector_norm."};

constexpr std::array<std::string_view, 12> kMistralHfIgnoredTensors{
    "layers.{layer}.experts.{expert}.w1.input_global_scale",
    "layers.{layer}.experts.{expert}.w2.input_global_scale",
    "layers.{layer}.experts.{expert}.w3.input_global_scale",
    "layers.{layer}.shared_experts.w1.input_global_scale",
    "layers.{layer}.shared_experts.w2.input_global_scale",
    "layers.{layer}.shared_experts.w3.input_global_scale",
    "model.layers.{layer}.mlp.experts.{expert}.gate_proj.input_global_scale",
    "model.layers.{layer}.mlp.experts.{expert}.up_proj.input_global_scale",
    "model.layers.{layer}.mlp.experts.{expert}.down_proj.input_global_scale",
    "model.layers.{layer}.mlp.shared_experts.gate_proj.input_global_scale",
    "model.layers.{layer}.mlp.shared_experts.up_proj.input_global_scale",
    "model.layers.{layer}.mlp.shared_experts.down_proj.input_global_scale",
};

// The matrices a transformers-form or EXL3 checkpoint may hold as parts (an
// EXL3 export's trellis codes, sign vectors and codebook marker): the
// projections, the experts and the head; norms, the router and kv_b_proj stay
// whole (turboderp's exports keep kv_b_proj F16).
constexpr std::array kMistralMatrixParts{
    TensorPartOverride{"attention", "q_a"},
    TensorPartOverride{"attention", "q_b"},
    TensorPartOverride{"attention", "kv_a"},
    TensorPartOverride{"attention", "output"},
    TensorPartOverride{"moe_ffn", "gate_up_experts"},
    TensorPartOverride{"moe_ffn", "gate_experts"},
    TensorPartOverride{"moe_ffn", "up_experts"},
    TensorPartOverride{"moe_ffn", "down_experts"},
    TensorPartOverride{"moe_ffn", "gate"},
    TensorPartOverride{"moe_ffn", "up"},
    TensorPartOverride{"moe_ffn", "down"},
    TensorPartOverride{"output", "weight"},
};

// The transformers config's statements this mapping implements (or must refuse)
// and its account of the other keys: the Pixtral tower's, the text config's
// training and provenance keys, and widths MLA does not read.
constexpr std::array kMistralHfExtras{
    Require("hidden_act", "silu", true),
    Require("rope.scaling.type", "yarn", true),
    RequireInt("first_k_dense_replace", 0, true),
    RequireInt("n_group", 1, true),
    RequireInt("topk_group", 1, true),
    RequireInt("n_shared_experts", 1, true),
    RequireInt("moe.route_every_n", 1, true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "rope_interleave", .type = kBool, .value = {.flag = true}, .optional = true},
    ParamRule{
        .key = "tie_word_embeddings", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "yarn.apply_scale", .type = kBool, .value = {.flag = false}, .optional = true},
};
constexpr auto kMistralBaseAuxiliary = [] {
  std::array<AuxiliaryNamespace, kSafetensorsAuxiliary.size()> out = kSafetensorsAuxiliary;
  for (auto& rule : out) {
    if (rule.prefix == "vocab_size") {
      rule = AuxiliaryNamespace{"vocab_size", "vocabulary size stated by embedding table"};
    }
  }
  return out;
}();

constexpr auto kMistralHfAuxiliary = Concat(
    kMistralBaseAuxiliary,
    std::array{
        AuxiliaryNamespace{"image_token_index",
                           "vision placeholder token outside this text-only import"},
        AuxiliaryNamespace{"multimodal_projector_bias",
                           "vision projector outside this text-only import"},
        AuxiliaryNamespace{"projector_hidden_act",
                           "vision projector outside this text-only import"},
        AuxiliaryNamespace{"spatial_merge_size",
                           "vision patch merge outside this text-only import"},
        AuxiliaryNamespace{"vision_feature_layer", "vision tower outside this text-only import"},
        AuxiliaryNamespace{"vision_config.", "vision tower outside this text-only import"},
        AuxiliaryNamespace{"tie_word_embeddings",
                           "the composite's flag; the text config's own is required false"},
        AuxiliaryNamespace{"text_config.attention_dropout", "training dropout configuration"},
        AuxiliaryNamespace{"text_config.bos_token_id", "tokenizer bos token id"},
        AuxiliaryNamespace{"text_config.eos_token_id", "tokenizer eos token id"},
        AuxiliaryNamespace{"text_config.pad_token_id", "tokenizer padding token id"},
        AuxiliaryNamespace{"text_config.initializer_range", "weight initializer scale"},
        AuxiliaryNamespace{"text_config.use_cache", "transformers generation cache default"},
        AuxiliaryNamespace{"text_config.mlp_bias",
                           "MLP projection biases: a bias tensor no rule reads is refused"},
        AuxiliaryNamespace{"text_config.vocab_size", "vocabulary size stated by embedding table",
                           "language_model.model.embed_tokens.weight", 1},
        AuxiliaryNamespace{"text_config.head_dim", "unread: MLA's query/key width is qk_head_dim"},
        AuxiliaryNamespace{"text_config.qk_head_dim",
                           "unread: qk_nope_head_dim + qk_rope_head_dim, each read"},
        AuxiliaryNamespace{"text_config.intermediate_size",
                           "unread dense FFN width on all-MoE Mistral 4 (first_k_dense_replace 0)"},
        AuxiliaryNamespace{"text_config.num_key_value_heads",
                           "unread: MLA's latent K/V has no per-head key or value count"},
        AuxiliaryNamespace{"text_config.rope_parameters.type", "legacy spelling of rope_type"},
        AuxiliaryNamespace{"head_dim", "unread: MLA's query/key width is qk_head_dim"},
        AuxiliaryNamespace{"hidden_dim",
                           "unread dense FFN width on all-MoE Mistral 4 (first_k_dense_replace 0)"},
        AuxiliaryNamespace{"n_kv_heads",
                           "unread: MLA's latent K/V has no per-head key or value count"},
        AuxiliaryNamespace{"vision_encoder.", "vision tower outside this text-only import"},
        AuxiliaryNamespace{"moe.expert_parallel", "training/serving parallelism hint"},
        AuxiliaryNamespace{"moe.expert_model_parallel", "training/serving parallelism hint"},
    });

// A GGUF without attention.temperature_scale: the model's arithmetic is known
// only where the Llama 4 query scale is 1, below the YaRN original context
// (transformers' length), so that is the stage's context and a longer request
// is refused instead of computed without the scale. With the key, the GGUF's
// own context_length (the appended rule).
constexpr std::array kMistralGgufOverrides{
    ParamOverride{
        .slot = kStageSlot,
        .param = "context",
        .key = "context_length",
        .rule = When(FromKey(kStageSlot, "context", "rope.scaling.original_context_length", kInt,
                             Transform::kNone, {}, true),
                     "attention.temperature_scale", "")},
};
constexpr std::array kMistralGgufCauses{
    ContextCause{.kind = "attention.mla",
                 .param = "attn_temp_scale",
                 .present = "attn_temp_length",
                 .text = "the GGUF does not state Mistral 4's Llama 4 query scale "
                         "(mistral4.attention.temperature_scale, which llama.cpp's converter "
                         "omits), which applies past the YaRN original context"},
};
constexpr std::array<std::string_view, 2> kMistralHfNullSemantics{
    "text_config.sliding_window",
    "sliding_window",
};

constexpr std::array kMistralGgufParams{
    FromKey(kStageSlot, "context", "context_length", kInt),
    Require("rope.scaling.type", "yarn", true),
};
// llama.cpp's reading of a GGUF that omits a key (the GGUF reference reader):
// rope_freq_base_train 10000 (llama-model.cpp), expert_weights_norm false
// (llama-hparams.h). The MLA widths come from the keys or the split k_b/v_b
// tensors; llama.cpp's own fallback (n_embd_head_k) is no MLA width, so a GGUF
// that states neither is refused.
constexpr std::array kMistralGgufDefaults{
    Real("attention", "rope_base", 10000.0),
    Flag("moe_ffn", "normalize", false),
};
// transformers' Mistral4Config field defaults (5.12.1 configuration_mistral4.py
// lines 81-88), which its modeling code reads when config.json is silent, and
// its RoPE standardization's default_theta 10000 (modeling_rope_utils.py,
// rope_parameters.setdefault("rope_theta", ...)).
constexpr std::array kMistralHfDefaults{
    Real("attention", "rope_base", 10000.0), Int("attention", "qk_nope_dim", 64),
    Int("attention", "qk_rope_dim", 64),     Int("attention", "v_dim", 128),
    Flag("moe_ffn", "normalize", true),
};
// The Llama 4 beta: a config with rope_parameters but no llama_4_scaling_beta
// cannot run in transformers (get_llama_4_attn_scale receives None), so it is
// refused. Mistral4Config.__post_init__ fills a whole default yarn block
// (beta 0.1) only when rope_parameters is absent altogether; such a config is
// refused too (the dialect requires rope_type yarn), the conservative reading.
constexpr std::array kMistralHfOverrides{
    ParamOverride{
        .slot = "attention",
        .param = "attn_temp_scale",
        .key = "attention.temperature_scale",
        .rule = FromKey("attention", "attn_temp_scale", "attention.temperature_scale", kReal)},
};
// Every ExLlamaV3 Mistral 4 export pre-scales the routed up projections
// (kMistralExpertScale): the scale is required, never inferred from presence.
constexpr auto kMistralTrellisOverrides = Concat(
    kMistralHfOverrides, std::array{ParamOverride{.slot = "moe_ffn",
                                                  .param = "expert_scales",
                                                  .rule = Flag("moe_ffn", "expert_scales", true)}});

constexpr SourceDialect Mistral4Dialect(std::string_view architecture, std::string_view container) {
  if (container == "gguf") {
    return SourceDialect{
        .architecture = architecture,
        .container = container,
        .layer_count_key = "block_count",
        .overrides = kMistralGgufOverrides,
        .params = kMistralGgufParams,
        .defaults = kMistralGgufDefaults,
        .tensor_aliases = kMistralGgufTensors,
        .auxiliary = kMistralGgufAuxiliary,
        .requirements = kMistralGgufRequirements,
        .context_causes = kMistralGgufCauses,
    };
  }
  return SourceDialect{
      .architecture = architecture,
      .container = container,
      .key_prefix = architecture == "mistral3" ? std::string_view("text_config")
                                               : std::string_view{},
      .tensor_prefix = architecture == "mistral3" ? std::string_view("language_model.")
                                                  : std::string_view{},
      .source_key_prefix = "text_config.",
      .layer_count_key = "block_count",
      .overrides = container == "exl3" ? std::span<const ParamOverride>(kMistralTrellisOverrides)
                                       : std::span<const ParamOverride>(kMistralHfOverrides),
      .params = kMistralHfExtras,
      .defaults = kMistralHfDefaults,
      .parts = kMistralMatrixParts,
      .tensor_aliases = kMistralHfTensors,
      .key_aliases = kMistralHfKeys,
      .auxiliary = kMistralHfAuxiliary,
      .requirements = kMistralGgufRequirements,
      .ignored_tensors = kMistralHfIgnoredTensors,
      .null_semantics = kMistralHfNullSemantics,
      .ignored_tensor_prefixes = kMistralHfIgnoredPrefixes,
  };
}

constexpr std::array kMistral4Dialects = {
    Mistral4Dialect("mistral4", "gguf"), Mistral4Dialect("mistral4", "safetensors"),
    Mistral4Dialect("mistral4", "exl3"), Mistral4Dialect("mistral3", "safetensors"),
    Mistral4Dialect("mistral3", "exl3"),
};

// Joined prompt chunks up to 4,096 rows (Track 2D): amortizes 128-expert MoE
// and MLA weight reads across concurrent prefills while preserving per-owner
// MLA KV state and 4-slot greedy_ok across EXL3/GGUF/safetensors containers.
constexpr std::array kMistral4Policies = {
    PolicyRule{.text = kDensePolicies[0].text, .prompts_alone = false, .joined_prompt_rows = 4096},
};

constexpr Mapping kMistral4Mapping = {
    .architecture = "mistral4",
    .source_architectures = kMistral4SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "m",
    .slots = kMistral4Slots,
    .tensors = kMistral4Tensors,
    .params = kMistral4Params,
    .policies = kMistral4Policies,
    .containers = kMistral4Containers,
    .extended_components = true,
    .dialects = kMistral4Dialects,
};

}  // namespace

const Mapping& KimiLinearMapping() { return kKimiLinearMapping; }
const Mapping& DeepSeek2Mapping() { return kDeepSeek2Mapping; }
const Mapping& Mistral4Mapping() { return kMistral4Mapping; }

}  // namespace llmp::spec::mappings
