// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/glm5.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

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

constexpr std::array<std::string_view, 1> kGlm5SourceArchitectures = {"glm5_next_text"};
constexpr std::array<std::string_view, 2> kGlm5Containers = {"safetensors", "exl3"};

constexpr std::array kGlm5LayerCodes = {
    LayerTypeCode{.value = 0, .type = 'k', .label = "linear_attention"},
    LayerTypeCode{.value = 1, .type = 'm', .label = "deepseek_sparse_attention"},
};

constexpr std::array kGlm5Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "streams", .site = Site::kMixing, .kind = "residual.hc"},
    SlotRule{.slot = "attn_mix", .site = Site::kLayer, .kind = "hc.mix"},
    SlotRule{.slot = "kda_attn", .site = Site::kLayer, .kind = "attention.kda", .layer_types = "k"},
    SlotRule{.slot = "mla_attn", .site = Site::kLayer, .kind = "attention.mla", .layer_types = "m"},
    SlotRule{.slot = "attn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "ffn_mix", .site = Site::kLayer, .kind = "hc.mix"},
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
    SlotRule{.slot = "ffn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "output_mix", .site = Site::kFinalNorm, .kind = "hc.mix"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kGlm5Tensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    // mHC attention mix
    Plain("blk.{layer}.hc_attn_fn.weight", "attn_mix", "fn"),
    Plain("blk.{layer}.hc_attn_base.weight", "attn_mix", "base"),
    Plain("blk.{layer}.hc_attn_scale.weight", "attn_mix", "scale"),
    Plain(names::kAttnNorm.gguf, "attn_mix", "post_norm"),
    // KDA checkpoints use either separate projections and convolutions or a fused pair.
    Plain("blk.{layer}.attn_q.weight", "kda_attn", "q", "k", true),
    Plain("blk.{layer}.attn_q_conv.weight", "kda_attn", "q_conv", "k", true),
    Plain("blk.{layer}.attn_k.weight", "kda_attn", "k", "k", true),
    Plain("blk.{layer}.attn_k_conv.weight", "kda_attn", "k_conv", "k", true),
    Plain("blk.{layer}.attn_v.weight", "kda_attn", "v", "k", true),
    Plain("blk.{layer}.attn_v_conv.weight", "kda_attn", "v_conv", "k", true),

    Plain("blk.{layer}.attn_qkv.weight", "kda_attn", "qkv", "k", true),
    Plain("blk.{layer}.ssm_conv1d.weight", "kda_attn", "conv", "k", true),
    Plain("blk.{layer}.ssm_f_a.weight", "kda_attn", "f_a", "k"),
    Plain("blk.{layer}.ssm_f_b.weight", "kda_attn", "f_b", "k"),
    Plain("blk.{layer}.ssm_dt.bias", "kda_attn", "dt_bias", "k"),
    Plain("blk.{layer}.ssm_a", "kda_attn", "a", "k"),
    Plain("blk.{layer}.ssm_beta.weight", "kda_attn", "beta", "k"),
    Plain("blk.{layer}.ssm_g_a.weight", "kda_attn", "g_a", "k"),
    Plain("blk.{layer}.ssm_g_b.weight", "kda_attn", "g_b", "k"),
    Plain("blk.{layer}.ssm_norm.weight", "kda_attn", "norm", "k"),
    Plain(names::kAttnOutput.gguf, "kda_attn", "output", "k"),
    // 'm' attention (DSA / NoPE MLA + kpool indexer)
    Plain("blk.{layer}.attn_q_a.weight", "mla_attn", "q_a", "m"),
    Plain("blk.{layer}.attn_q_a_norm.weight", "mla_attn", "q_a_norm", "m"),
    Plain("blk.{layer}.attn_q_b.weight", "mla_attn", "q_b", "m"),
    Plain("blk.{layer}.attn_kv_a_mqa.weight", "mla_attn", "kv_a", "m"),
    Plain("blk.{layer}.attn_kv_a_norm.weight", "mla_attn", "kv_a_norm", "m"),
    Plain("blk.{layer}.attn_kv_b.weight", "mla_attn", "kv_b", "m"),
    Plain(names::kAttnOutput.gguf, "mla_attn", "output", "m"),
    Plain("blk.{layer}.indexer.wq_b.weight", "mla_attn", "idx_q", "m"),
    Plain("blk.{layer}.indexer.wk.weight", "mla_attn", "idx_k", "m"),
    Plain("blk.{layer}.indexer.k_norm.weight", "mla_attn", "idx_k_norm", "m"),
    Plain("blk.{layer}.indexer.k_norm.bias", "mla_attn", "idx_k_norm_bias", "m"),
    Plain("blk.{layer}.indexer.weights_proj.weight", "mla_attn", "idx_weights", "m"),
    Plain("blk.{layer}.indexer.kpool_gate.weight", "mla_attn", "idx_gate", "m"),
    Plain("blk.{layer}.indexer.kpool_ape.weight", "mla_attn", "idx_ape", "m"),
    // mHC FFN mix
    Plain("blk.{layer}.hc_ffn_fn.weight", "ffn_mix", "fn"),
    Plain("blk.{layer}.hc_ffn_base.weight", "ffn_mix", "base"),
    Plain("blk.{layer}.hc_ffn_scale.weight", "ffn_mix", "scale"),
    Plain(names::kFfnNorm.gguf, "ffn_mix", "post_norm"),
    // dense_ffn (leading dense layers)
    Plain(names::kFfnGate.gguf, "dense_ffn", "gate"),
    Plain(names::kFfnUp.gguf, "dense_ffn", "up"),
    Plain(names::kFfnDown.gguf, "dense_ffn", "down"),
    // moe_ffn (sparse MoE layers)
    Plain(names::kFfnGateInp.gguf, "moe_ffn", "router"),
    Plain("blk.{layer}.exp_probs_b.bias", "moe_ffn", "router_bias"),
    Experts(names::kFfnGateUpExpsFused.gguf, "moe_ffn", "gate_up_experts", {}, true),
    Experts(names::kFfnGateExps.gguf, "moe_ffn", "gate_experts", {}, true),
    Experts(names::kFfnUpExps.gguf, "moe_ffn", "up_experts", {}, true),
    Experts(names::kFfnDownExps.gguf, "moe_ffn", "down_experts"),
    Plain("blk.{layer}.ffn_gate_exps.weight_scale_2", "moe_ffn", "gate_scale", {}, true),
    Plain("blk.{layer}.ffn_up_exps.weight_scale_2", "moe_ffn", "up_scale", {}, true),
    Plain("blk.{layer}.ffn_down_exps.weight_scale_2", "moe_ffn", "down_scale", {}, true),
    Plain(names::kFfnGateShexp.gguf, "moe_ffn", "gate"),
    Plain(names::kFfnUpShexp.gguf, "moe_ffn", "up"),
    Plain(names::kFfnDownShexp.gguf, "moe_ffn", "down"),
    // head (unweighted mean collapse across streams -> final RMSNorm -> lm_head)
    Plain(names::kOutputNorm.gguf, "output_mix", "post_norm"),
    Plain(names::kOutput.gguf, "output", "weight"),
};

constexpr std::array kGlm5Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey(kStreamSlot, "streams", "hyper_connection.count", kInt),
    // mHC
    Name("streams", "mix", "sinkhorn"),
    Name("attn_mix", "mix", "sinkhorn"),
    FromKey("attn_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attn_mix", "hc_eps", "hyper_connection.epsilon", kReal),
    FromKey("attn_mix", "iterations", "hyper_connection.sinkhorn_iterations", kInt),
    Name("attn_combine", "mix", "sinkhorn"),
    Name("ffn_mix", "mix", "sinkhorn"),
    FromKey("ffn_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("ffn_mix", "hc_eps", "hyper_connection.epsilon", kReal),
    FromKey("ffn_mix", "iterations", "hyper_connection.sinkhorn_iterations", kInt),
    Name("ffn_combine", "mix", "sinkhorn"),
    Name("output_mix", "mix", "sinkhorn"),
    FromKey("output_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Flag("output_mix", "inject", false),
    Flag("output_mix", "head_mean", true),
    // kda_attn
    Name("kda_attn", "placement", "none", "k"),
    Name("kda_attn", "output_gate", "sigmoid", "k"),
    FromKey("kda_attn", "eps", "attention.layer_norm_rms_epsilon", kReal, Transform::kNone, "k"),
    Real("kda_attn", "qk_eps", 1e-6, "k"),
    FromKey("kda_attn", "heads", "kda.head_count", kInt, Transform::kNone, "k"),
    FromKey("kda_attn", "head_dim", "kda.head_dim", kInt, Transform::kNone, "k"),
    FromKey("kda_attn", "conv", "ssm.conv_kernel", kInt, Transform::kNone, "k"),
    FromTensorDim("kda_attn", "f_rank", "blk.{layer}.ssm_f_a.weight", 0, "k"),
    Int("kda_attn", "f_rank", 128, "k"),
    FromTensorDim("kda_attn", "g_rank", "blk.{layer}.ssm_g_a.weight", 0, "k"),
    Int("kda_attn", "g_rank", 128, "k"),
    ParamRule{.slot = "kda_attn",
              .param = "a_log",
              .layer_types = "k",
              .type = kBool,
              .value = {.flag = true},
              .unless_fold = "ssm.a_neg_exp"},
    FromTensor("kda_attn", "fused_qkv", "blk.{layer}.attn_qkv.weight", "k"),
    Flag("kda_attn", "fused_qkv", false, "k"),
    FromKey("kda_attn", "gate_lower_bound", "kda.gate_lower_bound", kReal, Transform::kNone, "k"),
    // mla_attn (DSA)
    Name("mla_attn", "placement", "none", "m"),
    FromKey("mla_attn", "eps", "attention.layer_norm_rms_epsilon", kReal, Transform::kNone, "m"),
    FromKey("mla_attn", "heads", "attention.head_count", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "q_lora_rank", "attention.q_lora_rank", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "kv_lora_rank", "attention.kv_lora_rank", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "qk_nope_dim", "attention.qk_nope_length", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "qk_rope_dim", "rope.dimension_count", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "v_dim", "attention.value_length_mla", kInt, Transform::kNone, "m"),
    Flag("mla_attn", "split_kv_b", false, "m"),
    FromKey("mla_attn", "nope", "attention.mla_use_nope", kBool, Transform::kNone, "m"),
    Name("mla_attn", "cache", "latent", "m"),
    Flag("mla_attn", "indexer", true, "m"),
    FromKey("mla_attn", "index_heads", "attention.indexer.head_count", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "index_dim", "attention.indexer.key_length", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "index_topk", "attention.indexer.top_k", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "index_kpool", "attention.indexer.kpool", kInt, Transform::kNone, "m"),
    FromKey("mla_attn", "index_select_tail", "attention.indexer.select_tail", kBool,
            Transform::kNone, "m"),
    // dense_ffn
    Name("dense_ffn", "placement", "bare"),
    FromKey("dense_ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("dense_ffn", "activation", "silu_clamp"),
    FromKey("dense_ffn", "hidden", "feed_forward_length", kInt),
    FromKey("dense_ffn", "limit", "swiglu_limit", kReal),
    // moe_ffn
    Name("moe_ffn", "placement", "none"),
    FromKey("moe_ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe_ffn", "activation", "silu_clamp"),
    FromKey("moe_ffn", "hidden", "expert_feed_forward_length", kInt),
    FromKey("moe_ffn", "experts", "expert_count", kInt),
    FromKey("moe_ffn", "used", "expert_used_count", kInt),
    FromKey("moe_ffn", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe_ffn", "router", "sigmoid_topk"),
    Name("moe_ffn", "router_input", "stream"),
    FromKey("moe_ffn", "normalize", "expert_weights_norm", kBool),
    FromKey("moe_ffn", "route_scale", "expert_weights_scale", kReal),
    Flag("moe_ffn", "router_bias", true),
    Flag("moe_ffn", "router_f32", true),
    FromTensor("moe_ffn", "gate_scale", "blk.{layer}.ffn_gate_exps.weight_scale_2"),
    Flag("moe_ffn", "gate_scale", false),
    FromTensor("moe_ffn", "up_scale", "blk.{layer}.ffn_up_exps.weight_scale_2"),
    Flag("moe_ffn", "up_scale", false),
    FromTensor("moe_ffn", "down_scale", "blk.{layer}.ffn_down_exps.weight_scale_2"),
    Flag("moe_ffn", "down_scale", false),
    FromTensor("moe_ffn", "stacked", names::kFfnGateUpExpsFused.gguf),
    Flag("moe_ffn", "stacked", false),
    FromKey("moe_ffn", "limit", "swiglu_limit", kReal),
    FromKey("moe_ffn", "shared_limit", "swiglu_limit", kReal),
};

constexpr auto kGlm5HfTensors = Aliases(
    names::kTokenEmbd, names::kAttnNorm, names::kOutputNorm, names::kOutput, names::kFfnNorm,
    names::kFfnGate, names::kFfnUp, names::kFfnDown, names::kFfnGateInp, names::kFfnGateExps,
    names::kFfnUpExps, names::kFfnDownExps,
    // mHC
    TensorAlias{"model.layers.{layer}.hc_attn_fn", "blk.{layer}.hc_attn_fn.weight"},
    TensorAlias{"model.layers.{layer}.hc_attn_base", "blk.{layer}.hc_attn_base.weight"},
    TensorAlias{"model.layers.{layer}.hc_attn_scale", "blk.{layer}.hc_attn_scale.weight"},
    TensorAlias{"model.layers.{layer}.hc_ffn_fn", "blk.{layer}.hc_ffn_fn.weight"},
    TensorAlias{"model.layers.{layer}.hc_ffn_base", "blk.{layer}.hc_ffn_base.weight"},
    TensorAlias{"model.layers.{layer}.hc_ffn_scale", "blk.{layer}.hc_ffn_scale.weight"},
    // KDA
    TensorAlias{"model.layers.{layer}.self_attn.q_proj.weight", "blk.{layer}.attn_q.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.q_conv1d.weight", "blk.{layer}.attn_q_conv.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.k_proj.weight", "blk.{layer}.attn_k.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.k_conv1d.weight", "blk.{layer}.attn_k_conv.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.v_proj.weight", "blk.{layer}.attn_v.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.v_conv1d.weight", "blk.{layer}.attn_v_conv.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.qkv_proj.weight", "blk.{layer}.attn_qkv.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.conv1d.weight", "blk.{layer}.ssm_conv1d.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.f_a_proj.weight", "blk.{layer}.ssm_f_a.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.f_b_proj.weight", "blk.{layer}.ssm_f_b.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.dt_bias", "blk.{layer}.ssm_dt.bias"},
    TensorAlias{"model.layers.{layer}.self_attn.A_log", "blk.{layer}.ssm_a"},
    TensorAlias{"model.layers.{layer}.self_attn.b_proj.weight", "blk.{layer}.ssm_beta.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.g_a_proj.weight", "blk.{layer}.ssm_g_a.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.g_b_proj.weight", "blk.{layer}.ssm_g_b.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.o_norm.weight", "blk.{layer}.ssm_norm.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    // DSA / MLA
    TensorAlias{"model.layers.{layer}.self_attn.q_a_proj.weight", "blk.{layer}.attn_q_a.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.q_a_layernorm.weight",
                "blk.{layer}.attn_q_a_norm.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.q_b_proj.weight", "blk.{layer}.attn_q_b.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.kv_a_proj_with_mqa.weight",
                "blk.{layer}.attn_kv_a_mqa.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.kv_a_layernorm.weight",
                "blk.{layer}.attn_kv_a_norm.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.kv_b_proj.weight", "blk.{layer}.attn_kv_b.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.indexer.wq_b.weight",
                "blk.{layer}.indexer.wq_b.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.indexer.wk.weight",
                "blk.{layer}.indexer.wk.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.indexer.k_norm.weight",
                "blk.{layer}.indexer.k_norm.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.indexer.k_norm.bias",
                "blk.{layer}.indexer.k_norm.bias"},
    TensorAlias{"model.layers.{layer}.self_attn.indexer.weights_proj.weight",
                "blk.{layer}.indexer.weights_proj.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.indexer.index_kpool_compress_gate",
                "blk.{layer}.indexer.kpool_gate.weight"},
    TensorAlias{"model.layers.{layer}.self_attn.indexer.index_kpool_compress_ape",
                "blk.{layer}.indexer.kpool_ape.weight"},
    // MoE router bias & shared experts
    TensorAlias{"model.layers.{layer}.mlp.gate.e_score_correction_bias",
                "blk.{layer}.exp_probs_b.bias"},
    TensorAlias{"model.layers.{layer}.mlp.shared_experts.gate_proj.weight",
                names::kFfnGateShexp.gguf},
    TensorAlias{"model.layers.{layer}.mlp.shared_experts.up_proj.weight", names::kFfnUpShexp.gguf},
    TensorAlias{"model.layers.{layer}.mlp.shared_experts.down_proj.weight",
                names::kFfnDownShexp.gguf});

constexpr std::array kGlm5HfKeys = {
    KeyAlias{"text_config.num_hidden_layers", "block_count"},
    KeyAlias{"num_hidden_layers", "block_count"},
    KeyAlias{"text_config.hidden_size", "embedding_length"},
    KeyAlias{"hidden_size", "embedding_length"},
    KeyAlias{"text_config.max_position_embeddings", "context_length"},
    KeyAlias{"max_position_embeddings", "context_length"},
    KeyAlias{"text_config.rms_norm_eps", "attention.layer_norm_rms_epsilon"},
    KeyAlias{"rms_norm_eps", "attention.layer_norm_rms_epsilon"},
    KeyAlias{"text_config.first_k_dense_replace", "leading_dense_block_count"},
    KeyAlias{"first_k_dense_replace", "leading_dense_block_count"},
    KeyAlias{"text_config.intermediate_size", "feed_forward_length"},
    KeyAlias{"intermediate_size", "feed_forward_length"},
    KeyAlias{"text_config.layer_types", "layer_types"},
    // mHC
    KeyAlias{"text_config.hc_mult", "hyper_connection.count"},
    KeyAlias{"hc_mult", "hyper_connection.count"},
    KeyAlias{"text_config.hc_eps", "hyper_connection.epsilon"},
    KeyAlias{"hc_eps", "hyper_connection.epsilon"},
    KeyAlias{"text_config.hc_sinkhorn_iters", "hyper_connection.sinkhorn_iterations"},
    KeyAlias{"hc_sinkhorn_iters", "hyper_connection.sinkhorn_iterations"},
    // KDA
    KeyAlias{"text_config.linear_attn_config.num_heads", "kda.head_count"},
    KeyAlias{"linear_attn_config.num_heads", "kda.head_count"},
    KeyAlias{"text_config.linear_attn_config.head_dim", "kda.head_dim"},
    KeyAlias{"linear_attn_config.head_dim", "kda.head_dim"},
    KeyAlias{"text_config.linear_attn_config.short_conv_kernel_size", "ssm.conv_kernel"},
    KeyAlias{"linear_attn_config.short_conv_kernel_size", "ssm.conv_kernel"},
    KeyAlias{"text_config.linear_attn_config.gate_lower_bound", "kda.gate_lower_bound"},
    KeyAlias{"linear_attn_config.gate_lower_bound", "kda.gate_lower_bound"},
    // DSA / MLA
    KeyAlias{"text_config.num_attention_heads", "attention.head_count"},
    KeyAlias{"num_attention_heads", "attention.head_count"},
    KeyAlias{"text_config.q_lora_rank", "attention.q_lora_rank"},
    KeyAlias{"q_lora_rank", "attention.q_lora_rank"},
    KeyAlias{"text_config.kv_lora_rank", "attention.kv_lora_rank"},
    KeyAlias{"kv_lora_rank", "attention.kv_lora_rank"},
    KeyAlias{"text_config.qk_nope_head_dim", "attention.qk_nope_length"},
    KeyAlias{"qk_nope_head_dim", "attention.qk_nope_length"},
    KeyAlias{"text_config.qk_rope_head_dim", "rope.dimension_count"},
    KeyAlias{"qk_rope_head_dim", "rope.dimension_count"},
    KeyAlias{"text_config.v_head_dim", "attention.value_length_mla"},
    KeyAlias{"v_head_dim", "attention.value_length_mla"},
    KeyAlias{"text_config.mla_use_nope", "attention.mla_use_nope"},
    KeyAlias{"mla_use_nope", "attention.mla_use_nope"},
    KeyAlias{"text_config.index_n_heads", "attention.indexer.head_count"},
    KeyAlias{"index_n_heads", "attention.indexer.head_count"},
    KeyAlias{"text_config.index_head_dim", "attention.indexer.key_length"},
    KeyAlias{"index_head_dim", "attention.indexer.key_length"},
    KeyAlias{"text_config.index_topk", "attention.indexer.top_k"},
    KeyAlias{"index_topk", "attention.indexer.top_k"},
    KeyAlias{"text_config.index_kpool", "attention.indexer.kpool"},
    KeyAlias{"index_kpool", "attention.indexer.kpool"},
    KeyAlias{"text_config.index_kpool_always_select_tail", "attention.indexer.select_tail"},
    KeyAlias{"index_kpool_always_select_tail", "attention.indexer.select_tail"},
    // MoE
    KeyAlias{"text_config.n_routed_experts", "expert_count"},
    KeyAlias{"n_routed_experts", "expert_count"},
    KeyAlias{"text_config.num_experts_per_tok", "expert_used_count"},
    KeyAlias{"num_experts_per_tok", "expert_used_count"},
    KeyAlias{"text_config.moe_intermediate_size", "expert_feed_forward_length"},
    KeyAlias{"moe_intermediate_size", "expert_feed_forward_length"},
    KeyAlias{"text_config.norm_topk_prob", "expert_weights_norm"},
    KeyAlias{"norm_topk_prob", "expert_weights_norm"},
    KeyAlias{"text_config.routed_scaling_factor", "expert_weights_scale"},
    KeyAlias{"routed_scaling_factor", "expert_weights_scale"},
    KeyAlias{"text_config.swiglu_limit", "swiglu_limit"},
    KeyAlias{"swiglu_limit", "swiglu_limit"},
};

constexpr std::array<std::string_view, 1> kGlm5IgnoredPrefixes{"model.visual."};

// Quantized matrices that an EXL3 checkpoint may store as trellis parts
// (.trellis, .suh, .svh, .mul1/.mcg).
constexpr std::array kGlm5MatrixParts{
    TensorPartOverride{"moe_ffn", "gate_up_experts"},
    TensorPartOverride{"kda_attn", "q"},
    TensorPartOverride{"kda_attn", "k"},
    TensorPartOverride{"kda_attn", "v"},
    TensorPartOverride{"kda_attn", "f_a"},
    TensorPartOverride{"kda_attn", "f_b"},
    TensorPartOverride{"kda_attn", "beta"},
    TensorPartOverride{"kda_attn", "g_a"},
    TensorPartOverride{"kda_attn", "g_b"},
    TensorPartOverride{"mla_attn", "kv_b"},
    TensorPartOverride{"mla_attn", "idx_k"},
    TensorPartOverride{"mla_attn", "idx_weights"},

    TensorPartOverride{"kda_attn", "qkv"},
    TensorPartOverride{"kda_attn", "output"},
    TensorPartOverride{"mla_attn", "q_a"},
    TensorPartOverride{"mla_attn", "q_b"},
    TensorPartOverride{"mla_attn", "kv_a"},
    TensorPartOverride{"mla_attn", "output"},
    TensorPartOverride{"mla_attn", "idx_q"},
    TensorPartOverride{"dense_ffn", "gate"},
    TensorPartOverride{"dense_ffn", "up"},
    TensorPartOverride{"dense_ffn", "down"},
    TensorPartOverride{"moe_ffn", "gate_experts"},
    TensorPartOverride{"moe_ffn", "up_experts"},
    TensorPartOverride{"moe_ffn", "down_experts"},
    TensorPartOverride{"moe_ffn", "gate"},
    TensorPartOverride{"moe_ffn", "up"},
    TensorPartOverride{"moe_ffn", "down"},
    TensorPartOverride{"output", "weight"},
};

constexpr std::array<std::string_view, 6> kActivationScales{
    "model.layers.{layer}.mlp.gate_proj.input_scale",
    "model.layers.{layer}.mlp.down_proj.input_scale",
    "model.layers.{layer}.mlp.up_proj.input_scale",
    "model.layers.{layer}.mlp.experts.{expert}.gate_proj.input_scale",
    "model.layers.{layer}.mlp.experts.{expert}.down_proj.input_scale",
    "model.layers.{layer}.mlp.experts.{expert}.up_proj.input_scale",
};
constexpr std::array kGlm5HfExtras{
    Require("hidden_act", "silu", true),
    Require("scoring_func", "sigmoid", true),
    Require("topk_method", "noaux_tc", true),
    Require("moe_router_dtype", "float32", true),
    RequireInt("n_group", 1, true),
    RequireInt("topk_group", 1, true),
    RequireInt("n_shared_experts", 1, true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "tie_word_embeddings", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "mhc", .type = kBool, .value = {.flag = true}, .optional = true},
    ParamRule{
        .key = "index_kpool_compress", .type = kBool, .value = {.flag = true}, .optional = true},
};

constexpr auto kGlm5BaseAuxiliary = [] {
  std::array<AuxiliaryNamespace, kSafetensorsAuxiliary.size() - 2> out{};
  std::size_t next = 0;
  for (auto rule : kSafetensorsAuxiliary) {
    if (rule.prefix == "layer_types" || rule.prefix == "text_config.layer_types") continue;
    if (rule.prefix == "vocab_size") {
      rule = AuxiliaryNamespace{"vocab_size", "vocabulary size stated by embedding table"};
    }
    out[next++] = rule;
  }
  return out;
}();

constexpr auto kGlm5HfAuxiliary = Concat(
    kGlm5BaseAuxiliary,
    std::array{
        AuxiliaryNamespace{"linear_conv_kernel_dim", "duplicate of linear_attn_config"},
        AuxiliaryNamespace{"linear_head_dim", "duplicate of linear_attn_config"},
        AuxiliaryNamespace{"linear_lower_bound", "duplicate of linear_attn_config"},
        AuxiliaryNamespace{"linear_num_heads", "duplicate of linear_attn_config"},
        AuxiliaryNamespace{"base_model_ep_plan.", "transformers export metadata"},
        AuxiliaryNamespace{"base_model_ep_plan", "transformers export metadata"},
        AuxiliaryNamespace{"chunk_size_feed_forward", "transformers export metadata"},
        AuxiliaryNamespace{"id2label.", "transformers export metadata"},
        AuxiliaryNamespace{"label2id.", "transformers export metadata"},
        AuxiliaryNamespace{"is_encoder_decoder", "transformers export metadata"},
        AuxiliaryNamespace{"output_attentions", "transformers export metadata"},
        AuxiliaryNamespace{"output_hidden_states", "transformers export metadata"},
        AuxiliaryNamespace{"problem_type", "transformers export metadata"},
        AuxiliaryNamespace{"return_dict", "transformers export metadata"},
        AuxiliaryNamespace{"_name_or_path", "transformers export metadata"},
        AuxiliaryNamespace{"quantization_config.", "checkpoint quantization metadata"},
        AuxiliaryNamespace{"vision_config.", "vision tower outside this text-only import"},
        AuxiliaryNamespace{"image_token_id", "vision token outside this text-only import"},
        AuxiliaryNamespace{"video_token_id", "video token outside this text-only import"},
        AuxiliaryNamespace{"image_start_token_id", "vision token outside this text-only import"},
        AuxiliaryNamespace{"image_end_token_id", "vision token outside this text-only import"},
        AuxiliaryNamespace{"video_start_token_id", "video token outside this text-only import"},
        AuxiliaryNamespace{"video_end_token_id", "video token outside this text-only import"},
        AuxiliaryNamespace{"tie_word_embeddings",
                           "composite flag; text_config.tie_word_embeddings is required false"},
        AuxiliaryNamespace{"text_config.model_type", "nested text config architecture name"},
        AuxiliaryNamespace{"text_config.dtype", "checkpoint weight storage dtype"},
        AuxiliaryNamespace{"text_config.attention_dropout", "training dropout configuration"},
        AuxiliaryNamespace{"text_config.eos_token_id", "tokenizer eos token ids"},
        AuxiliaryNamespace{"text_config.pad_token_id", "tokenizer padding token id"},
        AuxiliaryNamespace{"text_config.initializer_range", "weight initializer scale"},
        AuxiliaryNamespace{"text_config.use_cache", "transformers generation cache default"},
        AuxiliaryNamespace{"text_config.output_router_logits", "training auxiliary flag"},
        AuxiliaryNamespace{"text_config.router_aux_loss_coef", "training auxiliary loss scale"},
        AuxiliaryNamespace{"text_config.vocab_size", "vocabulary size stated by embedding table",
                           "model.language_model.embed_tokens.weight", 1},
        AuxiliaryNamespace{"text_config.head_dim",
                           "unread: MLA query/key width is qk_nope_head_dim"},
        AuxiliaryNamespace{"text_config.qk_head_dim",
                           "unread: qk_nope_head_dim + qk_rope_head_dim, each read"},
        AuxiliaryNamespace{"text_config.num_key_value_heads",
                           "unread: MLA latent K/V has no per-head key or value count"},
        AuxiliaryNamespace{"text_config.indexer_rope_interleave",
                           "unused when qk_rope_head_dim is 0"},
        AuxiliaryNamespace{"text_config.index_share_for_mtp_iteration",
                           "index sharing during MTP iteration"},
        AuxiliaryNamespace{"text_config.indexer_types", "all DSA layers use full indexer"},
        AuxiliaryNamespace{"text_config.mlp_layer_types",
                           "redundant with first_k_dense_replace leading dense layers"},
        AuxiliaryNamespace{"text_config.linear_attn_config.kda_layers",
                           "redundant with layer_types"},
        AuxiliaryNamespace{"text_config.linear_attn_config.full_attn_layers",
                           "redundant with layer_types"},
    });

constexpr std::array kGlm5Folds = {
    FoldRule{.fold = "ssm.a_neg_exp", .container = "safetensors", .imported = true},
    FoldRule{.fold = "ssm.a_neg_exp", .container = "exl3", .imported = true},
};

constexpr SourceDialect Glm5Dialect(std::string_view architecture, std::string_view container) {
  return SourceDialect{
      .architecture = architecture,
      .container = container,
      .key_prefix =
          architecture == "glm5_next" ? std::string_view("text_config") : std::string_view{},
      .source_key_prefix = "text_config.",
      .layer_count_key = "block_count",
      .params = kGlm5HfExtras,
      .parts = kGlm5MatrixParts,
      .folds = kGlm5Folds,
      .tensor_aliases = kGlm5HfTensors,
      .key_aliases = kGlm5HfKeys,
      .auxiliary = kGlm5HfAuxiliary,
      .ignored_tensors = kActivationScales,
      .ignored_tensor_prefixes = kGlm5IgnoredPrefixes,
  };
}

constexpr std::array kGlm5Dialects = {
    Glm5Dialect("glm5_next", "safetensors"),
    Glm5Dialect("glm5_next", "exl3"),
    Glm5Dialect("glm5_next_text", "safetensors"),
    Glm5Dialect("glm5_next_text", "exl3"),
};

constexpr std::array<PolicyRule, 1> kGlm5Policies = {
    PolicyRule{.text = kDensePolicies[0].text, .prompts_alone = false, .joined_prompt_rows = 4096},
};

constexpr ServingRecipe kGlm5Serving{
    .family = "GLM-5.3",
    .name = "GLM-5.3-Flash",
    .prefill_rows = 4096,
    .default_wave_read_align = 512,
    .default_wave_read_buckets = 3,
    .default_thinking = true,
};

constexpr Mapping kGlm5NextMapping = {
    .architecture = "glm5_next",
    .source_architectures = kGlm5SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .trailing_layers_key = "num_nextn_predict_layers",
    .layer_types = "km",
    .layer_type_key = "layer_types",
    .layer_type_codes = kGlm5LayerCodes,
    .slots = kGlm5Slots,
    .tensors = kGlm5Tensors,
    .params = kGlm5Params,
    .policies = kGlm5Policies,
    .serving = &kGlm5Serving,
    .containers = kGlm5Containers,
    .extended_components = true,
    .dialects = kGlm5Dialects,
};

// NextN uses the same sparse attention and expert projections as the trunk,
// with ordinary pre-norm residuals and one stream after the target's collapse.
template <const auto& Rules, auto Keep>
consteval auto SelectRules() {
  constexpr auto count = [] {
    std::size_t n = 0;
    for (const auto& r : Rules)
      if (Keep(r)) ++n;
    return n;
  }();
  std::array<typename std::remove_cvref_t<decltype(Rules)>::value_type, count> out{};
  std::size_t i = 0;
  for (const auto& r : Rules)
    if (Keep(r)) out[i++] = r;
  return out;
}
constexpr auto kBlockRule = [](const auto& r) {
  return r.slot == "mla_attn" || r.slot == "moe_ffn";
};
constexpr std::array kMtpSlots{
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.mtp"},
    SlotRule{.slot = "mla_attn", .site = Site::kLayer, .kind = "attention.mla"},
    SlotRule{.slot = "moe_ffn", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"}};
constexpr auto kMtpTensors = [] {
  auto rules = SelectRules<kGlm5Tensors, kBlockRule>();
  for (auto& r : rules) {
    for (const auto& part : kGlm5MatrixParts)
      if (part.slot == r.slot && part.role == r.role) r.any_part = true;
  }
  return Concat(rules, std::array{TensorRule{.pattern = names::kTokenEmbd.gguf,
                                             .slot = "embedding",
                                             .role = "table",
                                             .target = true},
                                  Plain("enorm.weight", "embedding", "norm_embd"),
                                  Plain("hnorm.weight", "embedding", "norm_hidden"),
                                  TensorRule{.pattern = "eh_proj.weight",
                                             .slot = "embedding",
                                             .role = "fc",
                                             .any_part = true},
                                  Plain(names::kAttnNorm.gguf, "mla_attn", "norm"),
                                  Plain(names::kFfnNorm.gguf, "moe_ffn", "norm"),
                                  Plain("shared_head.norm.weight", "final_norm", "weight"),
                                  TensorRule{.pattern = names::kOutput.gguf,
                                             .slot = "output",
                                             .role = "weight",
                                             .target = true,
                                             .any_part = true}});
}();
constexpr auto kMtpParams = Concat(
    SelectRules<kGlm5Params,
                [](const auto& r) { return kBlockRule(r) && r.param != "placement"; }>(),
    std::array{FromKey(kStageSlot, "context", "context_length", kInt),
               FromKey(kStreamSlot, "width", "embedding_length", kInt),
               FromKey("embedding", "eps", "attention.layer_norm_rms_epsilon", kReal),
               Name("embedding", "tap", "features"), Flag("embedding", "joined", true),
               Name("mla_attn", "placement", "pre", "m"), Name("moe_ffn", "placement", "pre"),
               FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
               Flag("final_norm", "features", true),
               RequireInt("num_nextn_predict_layers", 1, false)});
constexpr auto kMtpAliases =
    Concat(SelectRules<kGlm5HfTensors,
                       [](const auto& a) {
                         for (const auto& r : kMtpTensors)
                           if (!r.target && a.canonical == r.pattern) return true;
                         return false;
                       }>(),
           std::array{TensorAlias{.source = "model.layers.{layer}.enorm.weight",
                                  .canonical = "enorm.weight",
                                  .stage_layer = true},
                      TensorAlias{.source = "model.layers.{layer}.hnorm.weight",
                                  .canonical = "hnorm.weight",
                                  .stage_layer = true},
                      TensorAlias{.source = "model.layers.{layer}.eh_proj.weight",
                                  .canonical = "eh_proj.weight",
                                  .stage_layer = true},
                      TensorAlias{.source = "model.layers.{layer}.shared_head.norm.weight",
                                  .canonical = "shared_head.norm.weight",
                                  .stage_layer = true}});
constexpr auto kMtpKeys = SelectRules<kGlm5HfKeys, [](const auto& a) {
  if (a.canonical == "block_count") return true;
  for (const auto& r : kMtpParams)
    if (a.canonical == r.key) return true;
  return false;
}>();
constexpr auto kMtpAux = Concat(
    SelectRules<kGlm5HfAuxiliary,
                [](const auto& a) {
                  return a.equals_tensor.empty() &&
                         !a.prefix.starts_with("text_config.linear_attn_config.");
                }>(),
    std::array{AuxiliaryNamespace{"text_config.linear_attn_config.", "KDA only in target"},
               AuxiliaryNamespace{"text_config.vocab_size", "checked by target token embedding"},
               AuxiliaryNamespace{"text_config.hc_mult", "target stream count"},
               AuxiliaryNamespace{"text_config.hc_eps", "target stream mixing"},
               AuxiliaryNamespace{"text_config.hc_sinkhorn_iters", "target stream mixing"},
               AuxiliaryNamespace{"text_config.first_k_dense_replace", "target dense prefix"},
               AuxiliaryNamespace{"text_config.intermediate_size", "target dense width"},
               AuxiliaryNamespace{"text_config.layer_types", "target attention schedule"},
               AuxiliaryNamespace{"text_config.mhc", "target residuals"},
               AuxiliaryNamespace{"text_config.index_kpool_compress", "target indexer profile"},
               AuxiliaryNamespace{"text_config.attention_bias", "target bias configuration"},
               AuxiliaryNamespace{"text_config.tie_word_embeddings", "target head"},
               AuxiliaryNamespace{"text_config.hidden_act", "target activation"},
               AuxiliaryNamespace{"text_config.scoring_func", "target routing"},
               AuxiliaryNamespace{"text_config.topk_method", "target routing"},
               AuxiliaryNamespace{"text_config.moe_router_dtype", "target routing"},
               AuxiliaryNamespace{"text_config.n_group", "target routing"},
               AuxiliaryNamespace{"text_config.topk_group", "target routing"},
               AuxiliaryNamespace{"text_config.n_shared_experts", "target routing"}});
constexpr std::array<std::string_view, 4> kMtpIgnored{"model.visual.",
                                                      "model.language_model.embed_tokens.",
                                                      "model.language_model.norm.", "lm_head."};
constexpr std::array<std::string_view, 1> kMtpSources{"glm5_next"};
constexpr std::array kMtpReads{
    ReadRule{.kind = ReadKind::kTap, .name = "features", .point = TapPoint::kPostFinalNorm}};
constexpr DraftRecipe kMtpDraft{.shape = DraftRecipe::Shape::kMtp,
                                .target_architecture = "glm5_next"};
constexpr Mapping kGlm5MtpMapping{.architecture = "glm5_next_mtp",
                                  .source_architectures = kMtpSources,
                                  .version = 1,
                                  .pipeline = PipelineKind::kLlm,
                                  .key_prefix = "text_config",
                                  .source_key_prefix = "text_config.",
                                  .layer_count_key = "num_nextn_predict_layers",
                                  .source_layers_key = "block_count",
                                  .layer_types = "m",
                                  .slots = kMtpSlots,
                                  .tensors = kMtpTensors,
                                  .params = kMtpParams,
                                  .role = StageRole::kDrafter,
                                  .stage = "mtp",
                                  .reads = kMtpReads,
                                  .policies = kDensePolicies,
                                  .draft = &kMtpDraft,
                                  .containers = kGlm5Containers,
                                  .tensor_aliases = kMtpAliases,
                                  .key_aliases = kMtpKeys,
                                  .auxiliary = kMtpAux,
                                  .extended_components = true,
                                  .ignored_tensor_prefixes = kMtpIgnored};

}  // namespace

const Mapping& Glm5MtpMapping() { return kGlm5MtpMapping; }
const Mapping& Glm5NextMapping() { return kGlm5NextMapping; }

}  // namespace llmp::spec::mappings
