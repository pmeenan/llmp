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
    Flag("kda_attn", "a_log", false, "k"),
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
constexpr std::array<std::string_view, 2> kMistral4Containers = {"gguf", "safetensors"};

constexpr std::array kMistral4Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.mla"},
    SlotRule{.slot = "moe_ffn", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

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
    Plain(names::kFfnGateShexp.gguf, "moe_ffn", "gate", {}, true),
    Plain(names::kFfnUpShexp.gguf, "moe_ffn", "up", {}, true),
    Plain(names::kFfnDownShexp.gguf, "moe_ffn", "down", {}, true),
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
    Int("attention", "qk_nope_dim", 64),
    FromKey("attention", "qk_rope_dim", "rope.dimension_count", kInt, Transform::kNone, {}, true),
    Int("attention", "qk_rope_dim", 64),
    FromKey("attention", "v_dim", "attention.value_length_mla", kInt, Transform::kNone, {}, true),
    FromTensorDim("attention", "v_dim", "blk.{layer}.attn_v_b.weight", 1),
    Int("attention", "v_dim", 128),
    FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, {}, true),
    Real("attention", "rope_base", 10000.0),
    FromKey("attention", "rope_factor", "rope.scaling.factor", kReal, Transform::kNone, {}, true),
    Real("attention", "rope_factor", 1.0),
    FromKey("attention", "yarn_context", "rope.scaling.original_context_length", kInt,
            Transform::kNone, {}, true),
    Int("attention", "yarn_context", 0),
    FromKey("attention", "beta_fast", "rope.scaling.yarn_beta_fast", kReal, Transform::kNone, {},
            true),
    Real("attention", "beta_fast", 32.0),
    FromKey("attention", "beta_slow", "rope.scaling.yarn_beta_slow", kReal, Transform::kNone, {},
            true),
    Real("attention", "beta_slow", 1.0),
    FromKey("attention", "yarn_log_multiplier", "rope.scaling.mscale", kReal, Transform::kNone, {},
            true),
    FromKey("attention", "yarn_log_multiplier", "rope.scaling.yarn_log_multiplier", kReal,
            Transform::kDivideTenth, {}, true),
    Real("attention", "yarn_log_multiplier", 1.0),
    FromTensor("attention", "split_kv_b", "blk.0.attn_k_b.weight"),
    Flag("attention", "split_kv_b", false),
    Flag("attention", "nope", false),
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
    Flag("moe_ffn", "normalize", true),
    FromKey("moe_ffn", "route_scale", "expert_weights_scale", kReal, Transform::kNone, {}, true),
    Real("moe_ffn", "route_scale", 1.0),
    FromTensor("moe_ffn", "stacked", "blk.0.ffn_gate_up_exps.weight"),
    Flag("moe_ffn", "stacked", false),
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
    AuxiliaryNamespace{"mistral4.rope.scaling.type", "YaRN RoPE scaling type"},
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
    TensorAlias{"model.layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf});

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
    KeyAlias{"rope_parameters.mscale_all_dim", "rope.scaling.mscale", "rope_parameters.mscale"},
    KeyAlias{"text_config.rope_parameters.mscale_all_dim", "rope.scaling.mscale",
             "text_config.rope_parameters.mscale"},
};

constexpr SourceDialect Mistral4Dialect(std::string_view architecture, std::string_view container) {
  if (container == "gguf") {
    return SourceDialect{
        .architecture = architecture,
        .container = container,
        .layer_count_key = "block_count",
        .tensor_aliases = kMistralGgufTensors,
        .auxiliary = kMistralGgufAuxiliary,
        .requirements = kMistralGgufRequirements,
    };
  }
  return SourceDialect{
      .architecture = architecture,
      .container = container,
      .tensor_prefix = "language_model.",
      .source_key_prefix = "text_config.",
      .layer_count_key = "block_count",
      .tensor_aliases = kMistralHfTensors,
      .key_aliases = kMistralHfKeys,
      .auxiliary = kSafetensorsAuxiliary,
  };
}

constexpr std::array kMistral4Dialects = {
    Mistral4Dialect("mistral4", "gguf"),
    Mistral4Dialect("mistral4", "safetensors"),
    Mistral4Dialect("mistral3", "safetensors"),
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
    .policies = kDensePolicies,
    .containers = kMistral4Containers,
    .extended_components = true,
    .dialects = kMistral4Dialects,
};

}  // namespace

const Mapping& KimiLinearMapping() { return kKimiLinearMapping; }
const Mapping& DeepSeek2Mapping() { return kDeepSeek2Mapping; }
const Mapping& Mistral4Mapping() { return kMistral4Mapping; }

}  // namespace llmp::spec::mappings
