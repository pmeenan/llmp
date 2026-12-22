// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/nemotron_h.h"

#include <algorithm>
#include <array>
#include <string_view>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {
using enum ValueType;

constexpr std::array<std::string_view, 4> kNemotronHSourceArchitectures{
    "nemotron_h_moe", "nemotron_h_text", "nemotron_h_omni", "nemotron_h_puzzle"};
constexpr std::array<std::string_view, 3> kNemotronHContainers{"gguf", "safetensors", "mlx"};

constexpr std::array kNemotronHLayerTypeCodes{
    LayerTypeCode{.value = 0, .type = 'm', .label = "mamba", .symbol = 'M'},
    LayerTypeCode{.value = 1, .type = 'a', .label = "attention", .symbol = '*'},
    LayerTypeCode{.value = 2, .type = 'e', .label = "moe", .symbol = 'E'},
    LayerTypeCode{.value = 3, .type = 'd', .label = "mlp", .symbol = '-'},
};

constexpr std::array kNemotronHSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "mamba", .site = Site::kLayer, .kind = "attention.mamba2", .layer_types = "m"},
    SlotRule{
        .slot = "attention", .site = Site::kLayer, .kind = "attention.dense", .layer_types = "a"},
    SlotRule{.slot = "moe",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .layer_types = "e",
             .gate = "expert_count"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu", .layer_types = "d"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kNemotronHFolds = {
    FoldRule{.fold = "ssm.a_neg_exp", .container = "gguf"},
    FoldRule{.fold = "ssm.a_neg_exp", .container = "safetensors", .imported = true},
    FoldRule{.fold = "ssm.a_neg_exp", .container = "mlx", .imported = true},
};

constexpr std::array kNemotronHTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},

    // mamba (layer_types = "m")
    TensorRule{.pattern = names::kAttnNorm.gguf,
               .slot = "mamba",
               .role = "input_norm",
               .layer_types = "m"},
    TensorRule{.pattern = "blk.{layer}.ssm_in.weight",
               .slot = "mamba",
               .role = "in_proj",
               .layer_types = "m",
               .any_part = true},
    TensorRule{
        .pattern = names::kSsmConv1d.gguf, .slot = "mamba", .role = "conv", .layer_types = "m"},
    TensorRule{.pattern = "blk.{layer}.ssm_conv1d.bias",
               .slot = "mamba",
               .role = "conv_bias",
               .optional = true,
               .layer_types = "m"},
    TensorRule{
        .pattern = names::kSsmDt.gguf, .slot = "mamba", .role = "dt_bias", .layer_types = "m"},
    TensorRule{.pattern = names::kSsmA.gguf, .slot = "mamba", .role = "a", .layer_types = "m"},
    TensorRule{.pattern = "blk.{layer}.ssm_d", .slot = "mamba", .role = "d", .layer_types = "m"},
    TensorRule{
        .pattern = names::kSsmNorm.gguf, .slot = "mamba", .role = "norm", .layer_types = "m"},
    TensorRule{.pattern = names::kSsmOut.gguf,
               .slot = "mamba",
               .role = "output",
               .layer_types = "m",
               .any_part = true},

    // attention (layer_types = "a")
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

    // moe (layer_types = "e")
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "moe", .role = "norm", .layer_types = "e"},
    TensorRule{.pattern = names::kFfnGateInp.gguf,
               .slot = "moe",
               .role = "router",
               .layer_types = "e",
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.exp_probs_b.bias",
               .slot = "moe",
               .role = "router_bias",
               .optional = true,
               .layer_types = "e"},
    TensorRule{.pattern = names::kFfnUpShexp.gguf,
               .slot = "moe",
               .role = "up",
               .optional = true,
               .layer_types = "e",
               .any_part = true},
    TensorRule{.pattern = names::kFfnDownShexp.gguf,
               .slot = "moe",
               .role = "down",
               .optional = true,
               .layer_types = "e",
               .any_part = true},
    TensorRule{.pattern = names::kFfnUpExps.gguf,
               .slot = "moe",
               .role = "up_experts",
               .experts = true,
               .layer_types = "e",
               .any_part = true},
    TensorRule{.pattern = names::kFfnDownExps.gguf,
               .slot = "moe",
               .role = "down_experts",
               .experts = true,
               .layer_types = "e",
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.ffn_latent_in.weight",
               .slot = "moe",
               .role = "latent_in",
               .optional = true,
               .layer_types = "e",
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.ffn_latent_out.weight",
               .slot = "moe",
               .role = "latent_out",
               .optional = true,
               .layer_types = "e",
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.ffn_up_exps.weight_scale_2",
               .slot = "moe",
               .role = "up_scale",
               .optional = true,
               .layer_types = "e"},
    TensorRule{.pattern = "blk.{layer}.ffn_down_exps.weight_scale_2",
               .slot = "moe",
               .role = "down_scale",
               .optional = true,
               .layer_types = "e"},

    // ffn (layer_types = "d")
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "ffn", .role = "norm", .layer_types = "d"},
    TensorRule{.pattern = names::kFfnUp.gguf,
               .slot = "ffn",
               .role = "up",
               .layer_types = "d",
               .any_part = true},
    TensorRule{.pattern = names::kFfnDown.gguf,
               .slot = "ffn",
               .role = "down",
               .layer_types = "d",
               .any_part = true},

    // final norm & output
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

constexpr std::array kNemotronHParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    Int(kStageSlot, "context", 262144),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),

    // mamba
    Name("mamba", "placement", "pre"),
    FromKey("mamba", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("mamba", "heads", "ssm.time_step_rank", kInt),
    FromOrRatio("mamba", "head_dim", "ssm.head_dim", "ssm.inner_size", "ssm.time_step_rank", kInt),
    FromKey("mamba", "state_size", "ssm.state_size", kInt),
    FromKey("mamba", "groups", "ssm.group_count", kInt),
    FromKey("mamba", "conv", "ssm.conv_kernel", kInt),
    FromKey("mamba", "dt_min", "ssm.time_step_limit_min", kReal, Transform::kNone, {}, true),
    FromKey("mamba", "dt_max", "ssm.time_step_limit_max", kReal, Transform::kNone, {}, true),
    ParamRule{.slot = "mamba",
              .param = "a_log",
              .type = kBool,
              .value = {.flag = true},
              .unless_fold = "ssm.a_neg_exp"},
    FromTensor("mamba", "conv_bias", "blk.{layer}.ssm_conv1d.bias"),
    Flag("mamba", "conv_bias", false),

    // attention (NoPE!)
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
    Int("attention", "window", 0),
    Name("attention", "rotation", "none"),
    Int("attention", "rope_dims", 0),
    Real("attention", "rope_base", 10000.0),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", false),
    Flag("attention", "output_gate", false),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),

    // moe
    Name("moe", "placement", "pre"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "relu2"),
    Flag("moe", "ungated", true),
    FromKey("moe", "hidden", "expert_shared_feed_forward_length", kInt, Transform::kNone, {}, true),
    PerLayer("moe", "experts", "block_configs.n_routed_experts", kInt),
    FromTensorDim("moe", "experts", names::kFfnGateInp.gguf, 0),
    FromKey("moe", "experts", "expert_count", kInt),
    PerLayer("moe", "used", "block_configs.num_experts_per_tok", kInt),
    PerLayer("moe", "used", "expert_used_count", kInt),
    PerLayer("moe", "expert_hidden", "block_configs.moe_intermediate_size", kInt),
    PerLayer("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    FromKey("moe", "latent_dim", "expert_latent_length", kInt, Transform::kNone, {}, true),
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
    FromTensor("moe", "up_scale", "blk.{layer}.ffn_up_exps.weight_scale_2"),
    Flag("moe", "up_scale", false),
    FromTensor("moe", "down_scale", "blk.{layer}.ffn_down_exps.weight_scale_2"),
    Flag("moe", "down_scale", false),

    // ffn
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "relu2"),
    Flag("ffn", "ungated", true),
    PerLayer("ffn", "hidden", "feed_forward_length", kInt),

    // final_norm
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),

    // Requirements
    Require("hidden_act", "relu2", true),
    Require("ssm.hidden_act", "silu", true),
    Require("mamba_ssm_dtype", "float32", true),
    Require("scoring_func", "sigmoid", true),
    RequireInt("expert_group_count", 1, true),
    RequireInt("expert_group_used_count", 1, true),
    RequireInt("expert_shared_count", 1, true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "use_qk_norm", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "mlp_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "use_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "ssm.proj_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "ssm.conv_bias", .type = kBool, .value = {.flag = true}, .optional = true},
    ParamRule{
        .key = "is_encoder_decoder", .type = kBool, .value = {.flag = false}, .optional = true},
};

constexpr std::array kNemotronHKeyAliases = {
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    KeyAlias{"layer_norm_epsilon", "attention.layer_norm_rms_epsilon"},
    KeyAlias{"norm_eps", "attention.layer_norm_rms_epsilon"},
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kExperts,
    KeyAlias{"n_routed_experts", "expert_count"},
    keys::kExpertsUsed,
    keys::kExpertWidth,
    KeyAlias{"moe_shared_expert_intermediate_size", "expert_shared_feed_forward_length"},
    keys::kSharedExpertWidth,
    KeyAlias{"moe_latent_size", "expert_latent_length"},
    KeyAlias{"norm_topk_prob", "expert_weights_norm"},
    KeyAlias{"routed_scaling_factor", "expert_weights_scale"},
    KeyAlias{"n_group", "expert_group_count"},
    KeyAlias{"n_shared_experts", "expert_shared_count"},
    KeyAlias{"topk_group", "expert_group_used_count"},
    KeyAlias{"layers_block_type", "layer_types"},
    KeyAlias{"hybrid_override_pattern", "layer_types"},
    keys::kLayerTypes,
    KeyAlias{"conv_kernel", "ssm.conv_kernel"},
    KeyAlias{"time_step_limit.0", "ssm.time_step_limit_min"},
    KeyAlias{"time_step_limit.1", "ssm.time_step_limit_max"},
    KeyAlias{"n_groups", "ssm.group_count"},
    KeyAlias{"mamba_head_dim", "ssm.head_dim"},
    KeyAlias{"mamba_num_heads", "ssm.time_step_rank"},
    KeyAlias{"ssm_state_size", "ssm.state_size"},
    KeyAlias{"mamba_hidden_act", "ssm.hidden_act"},
    KeyAlias{"mamba_ssm_cache_dtype", "mamba_ssm_dtype"},
    KeyAlias{"mamba_proj_bias", "ssm.proj_bias"},
    KeyAlias{"use_conv_bias", "ssm.conv_bias"},
    KeyAlias{"mlp_hidden_act", "hidden_act"},
    keys::kHiddenAct,
    keys::kAttentionBias,
    KeyAlias{"mlp_bias", "mlp_bias"},
    KeyAlias{"use_bias", "use_bias"},
    KeyAlias{"use_qk_norm", "use_qk_norm"},
    KeyAlias{"scoring_func", "scoring_func"},
    KeyAlias{"block_configs.n_routed_experts", "block_configs.n_routed_experts"},
    KeyAlias{"block_configs.num_experts_per_tok", "block_configs.num_experts_per_tok"},
    KeyAlias{"block_configs.moe_intermediate_size", "block_configs.moe_intermediate_size"},
    keys::kEncoderDecoder,
};

constexpr auto kNemotronHTensorAliases = Aliases(
    names::kTokenEmbd, TensorAlias{"backbone.embeddings.weight", names::kTokenEmbd.gguf},
    names::kOutputNorm, TensorAlias{"backbone.norm_f.weight", names::kOutputNorm.gguf},
    names::kOutput, names::kAttnNorm,
    TensorAlias{"backbone.layers.{layer}.norm.weight", names::kAttnNorm.gguf},
    TensorAlias{"backbone.layers.{layer}.mixer.in_proj.weight", "blk.{layer}.ssm_in.weight"},
    names::kSsmConv1d,
    TensorAlias{"backbone.layers.{layer}.mixer.conv1d.weight", names::kSsmConv1d.gguf},
    TensorAlias{"backbone.layers.{layer}.mixer.conv1d.bias", "blk.{layer}.ssm_conv1d.bias"},
    names::kSsmDt, TensorAlias{"backbone.layers.{layer}.mixer.dt_bias", names::kSsmDt.gguf},
    names::kSsmA, TensorAlias{"backbone.layers.{layer}.mixer.A_log", names::kSsmA.gguf},
    TensorAlias{"backbone.layers.{layer}.mixer.D", "blk.{layer}.ssm_d"}, names::kSsmNorm,
    TensorAlias{"backbone.layers.{layer}.mixer.norm.weight", names::kSsmNorm.gguf}, names::kSsmOut,
    TensorAlias{"backbone.layers.{layer}.mixer.out_proj.weight", names::kSsmOut.gguf},
    names::kAttnQ, TensorAlias{"backbone.layers.{layer}.mixer.q_proj.weight", names::kAttnQ.gguf},
    names::kAttnK, TensorAlias{"backbone.layers.{layer}.mixer.k_proj.weight", names::kAttnK.gguf},
    names::kAttnV, TensorAlias{"backbone.layers.{layer}.mixer.v_proj.weight", names::kAttnV.gguf},
    names::kAttnOutput,
    TensorAlias{"backbone.layers.{layer}.mixer.o_proj.weight", names::kAttnOutput.gguf},
    names::kFfnGateInp,
    TensorAlias{"backbone.layers.{layer}.mixer.gate.weight", names::kFfnGateInp.gguf},
    TensorAlias{"backbone.layers.{layer}.mixer.gate.e_score_correction_bias",
                "blk.{layer}.exp_probs_b.bias"},
    names::kFfnUpShexp,
    TensorAlias{"backbone.layers.{layer}.mixer.shared_experts.up_proj.weight",
                names::kFfnUpShexp.gguf},
    names::kFfnDownShexp,
    TensorAlias{"backbone.layers.{layer}.mixer.shared_experts.down_proj.weight",
                names::kFfnDownShexp.gguf},
    names::kFfnUpExps,
    TensorAlias{"backbone.layers.{layer}.mixer.experts.{expert}.up_proj.weight",
                names::kFfnUpExps.gguf},
    TensorAlias{"backbone.layers.{layer}.mixer.switch_mlp.fc1.weight", names::kFfnUpExps.gguf},
    names::kFfnDownExps,
    TensorAlias{"backbone.layers.{layer}.mixer.experts.{expert}.down_proj.weight",
                names::kFfnDownExps.gguf},
    TensorAlias{"backbone.layers.{layer}.mixer.switch_mlp.fc2.weight", names::kFfnDownExps.gguf},
    TensorAlias{"backbone.layers.{layer}.mixer.fc1_latent_proj.weight",
                "blk.{layer}.ffn_latent_in.weight"},
    TensorAlias{"blk.{layer}.ffn_latent_down.weight", "blk.{layer}.ffn_latent_in.weight"},
    TensorAlias{"backbone.layers.{layer}.mixer.latent_in.weight",
                "blk.{layer}.ffn_latent_in.weight"},
    TensorAlias{"model.layers.{layer}.mlp.latent_in.weight", "blk.{layer}.ffn_latent_in.weight"},
    TensorAlias{"backbone.layers.{layer}.mixer.fc2_latent_proj.weight",
                "blk.{layer}.ffn_latent_out.weight"},
    TensorAlias{"blk.{layer}.ffn_latent_up.weight", "blk.{layer}.ffn_latent_out.weight"},
    TensorAlias{"backbone.layers.{layer}.mixer.latent_out.weight",
                "blk.{layer}.ffn_latent_out.weight"},
    TensorAlias{"model.layers.{layer}.mlp.latent_out.weight", "blk.{layer}.ffn_latent_out.weight"},
    names::kFfnUp, TensorAlias{"backbone.layers.{layer}.mixer.up_proj.weight", names::kFfnUp.gguf},
    names::kFfnDown,
    TensorAlias{"backbone.layers.{layer}.mixer.down_proj.weight", names::kFfnDown.gguf});

constexpr std::array kNemotronHRequirements = {
    ScalarRequirement{
        .key = "expert_gating_func", .reject_equal = 2, .require_equal = true, .optional = true},
};

constexpr auto kNemotronHAuxiliary = [] {
  std::array<AuxiliaryNamespace, kNativeAuxiliary.size() + 64> out{};
  std::ranges::copy(kNativeAuxiliary, out.begin());
  std::size_t next = kNativeAuxiliary.size();
  out[next++] = AuxiliaryNamespace{"nemotron_h.attention.layer_norm_epsilon",
                                   "duplicate layernorm epsilon beside rms epsilon"};
  out[next++] =
      AuxiliaryNamespace{"nemotron_h.rope.dimension_count", "rotary dimension for nope attention"};
  out[next++] = AuxiliaryNamespace{"nemotron_h.rope.scaling.finetuned",
                                   "rotary finetuned flag for nope attention"};
  out[next++] = AuxiliaryNamespace{"nemotron_h.vocab_size",
                                   "vocabulary size stated by the token embedding table",
                                   names::kTokenEmbd.gguf, 1};
  out[next++] = AuxiliaryNamespace{"nemotron_h_moe.attention.layer_norm_epsilon",
                                   "duplicate layernorm epsilon beside rms epsilon"};
  out[next++] = AuxiliaryNamespace{"nemotron_h_moe.rope.dimension_count",
                                   "rotary dimension for nope attention"};
  out[next++] = AuxiliaryNamespace{"nemotron_h_moe.rope.scaling.finetuned",
                                   "rotary finetuned flag for nope attention"};
  out[next++] = AuxiliaryNamespace{"nemotron_h_moe.vocab_size",
                                   "vocabulary size stated by the token embedding table",
                                   names::kTokenEmbd.gguf, 1};
  out[next++] = AuxiliaryNamespace{"auto_map.", "transformers custom modeling class provenance"};
  out[next++] = AuxiliaryNamespace{"chunk_size", "chunked linear attention configuration"};
  out[next++] = AuxiliaryNamespace{"expand", "ssm expansion factor"};
  out[next++] = AuxiliaryNamespace{"hidden_dropout", "training dropout"};
  out[next++] = AuxiliaryNamespace{"moe_shared_expert_overlap", "shared expert parallel execution"};
  out[next++] = AuxiliaryNamespace{"mtp_hybrid_override_pattern", "MTP drafter hybrid pattern"};
  out[next++] = AuxiliaryNamespace{"mtp_layers_block_type", "MTP drafter schedule"};
  out[next++] = AuxiliaryNamespace{"mtp_block_configs", "MTP drafter per-block config"};
  out[next++] = AuxiliaryNamespace{"num_logits_to_keep", "generation output option"};
  out[next++] = AuxiliaryNamespace{"num_nextn_predict_layers", "MTP next-n prediction layer count"};
  out[next++] = AuxiliaryNamespace{"pad_token_id", "tokenizer pad token id"};
  out[next++] = AuxiliaryNamespace{"partial_rotary_factor", "rotary factor for nope attention"};
  out[next++] = AuxiliaryNamespace{"rescale_prenorm_residual", "prenorm residual scaling"};
  out[next++] = AuxiliaryNamespace{"residual_in_fp32", "residual accumulation dtype"};
  out[next++] = AuxiliaryNamespace{"rope_theta", "rotary base for nope attention"};
  out[next++] = AuxiliaryNamespace{"time_step_floor", "mamba timestep clamp"};
  out[next++] = AuxiliaryNamespace{"time_step_min", "mamba dt_proj bias initialization bound"};
  out[next++] = AuxiliaryNamespace{"time_step_max", "mamba dt_proj bias initialization bound"};
  out[next++] = AuxiliaryNamespace{"ssm.time_step_min", "mamba dt_proj bias initialization bound"};
  out[next++] = AuxiliaryNamespace{"ssm.time_step_max", "mamba dt_proj bias initialization bound"};
  out[next++] = AuxiliaryNamespace{"time_step_limit", "optional mamba dt clamp range"};
  out[next++] = AuxiliaryNamespace{"ssm.time_step_limit", "optional mamba dt clamp range"};
  out[next++] = AuxiliaryNamespace{"use_mamba_kernels", "execution runtime kernel selection"};
  out[next++] = AuxiliaryNamespace{"_megatron_bridge_hf_prefix", "exporter prefix metadata"};
  out[next++] = AuxiliaryNamespace{"aux_loss_alpha", "training auxiliary loss weight"};
  out[next++] = AuxiliaryNamespace{"blockwise_members", "puzzle per-block field list"};
  out[next++] = AuxiliaryNamespace{"blockwise_members.", "puzzle per-block field list elements"};
  out[next++] =
      AuxiliaryNamespace{"block_configs.block_type", "per-block type matching layers_block_type"};
  out[next++] = AuxiliaryNamespace{"llm_config.model_type", "nested language model type"};
  out[next++] = AuxiliaryNamespace{"num_local_experts", "parent model expert count"};
  out[next++] = AuxiliaryNamespace{"router_aux_loss_coef", "training router aux loss weight"};
  out[next++] = AuxiliaryNamespace{"sound_config", "multimodal audio encoder config"};
  out[next++] = AuxiliaryNamespace{"sound_config.", "multimodal audio encoder config fields"};
  out[next++] = AuxiliaryNamespace{"downsample_ratio", "multimodal vision pixel shuffle ratio"};
  out[next++] = AuxiliaryNamespace{"force_image_size", "multimodal vision input size"};
  out[next++] = AuxiliaryNamespace{"image_tag_type", "multimodal image tag format"};
  out[next++] = AuxiliaryNamespace{"img_context_token", "multimodal image placeholder token"};
  out[next++] = AuxiliaryNamespace{"img_context_token_id", "multimodal image placeholder token id"};
  out[next++] = AuxiliaryNamespace{"norm_mean", "multimodal vision normalization mean"};
  out[next++] = AuxiliaryNamespace{"norm_mean.", "multimodal vision normalization mean elements"};
  out[next++] = AuxiliaryNamespace{"norm_std", "multimodal vision normalization std"};
  out[next++] = AuxiliaryNamespace{"norm_std.", "multimodal vision normalization std elements"};
  out[next++] = AuxiliaryNamespace{"patch_size", "multimodal vision patch size"};
  out[next++] = AuxiliaryNamespace{"processor_class", "multimodal processor class provenance"};
  out[next++] = AuxiliaryNamespace{"projector_hidden_size", "multimodal vision projector width"};
  out[next++] = AuxiliaryNamespace{"ps_version", "multimodal pixel shuffle version"};
  out[next++] = AuxiliaryNamespace{"sound_context_token", "multimodal audio placeholder token"};
  out[next++] =
      AuxiliaryNamespace{"sound_context_token_id", "multimodal audio placeholder token id"};
  out[next++] = AuxiliaryNamespace{"template", "multimodal conversation template name"};
  out[next++] = AuxiliaryNamespace{"use_thumbnail", "multimodal vision thumbnail flag"};
  out[next++] = AuxiliaryNamespace{"video_context_token", "multimodal video placeholder token"};
  out[next++] =
      AuxiliaryNamespace{"video_context_token_id", "multimodal video placeholder token id"};
  out[next++] = AuxiliaryNamespace{"video_pruning_rate", "multimodal video token pruning rate"};
  out[next++] =
      AuxiliaryNamespace{"video_temporal_patch_size", "multimodal video temporal patch size"};
  out[next++] = AuxiliaryNamespace{"vision_final_layernorm", "multimodal vision layernorm flag"};
  out[next++] = AuxiliaryNamespace{"vit_hidden_size", "multimodal vision encoder width"};
  return out;
}();

constexpr std::array<std::string_view, 8> kNemotronHNulls{
    "moe_latent_size", "sliding_window",        "time_step_limit",        "ssm.time_step_limit",
    "sound_config",    "mtp_num_hidden_layers", "sound_context_token_id", "video_context_token_id",
};

constexpr auto kNemotronHSemantic = [] {
  std::array<std::string_view, kHfSemantic.size() + 5> out{};
  std::ranges::copy(kHfSemantic, out.begin());
  out[kHfSemantic.size()] = "mamba_*";
  out[kHfSemantic.size() + 1] = "ssm_*";
  out[kHfSemantic.size() + 2] = "moe_*";
  out[kHfSemantic.size() + 3] = "expert_*";
  out[kHfSemantic.size() + 4] = "switch_mlp*";
  return out;
}();

constexpr std::array<std::string_view, 8> kNemotronHIgnoredPrefixes{
    "mtp.",          "model.mtp.",        "backbone.mtp.", "language_model.mtp.",
    "vision_model.", "vision_projector.", "mlp1.",         "sound_encoder."};

constexpr std::array<std::string_view, 15> kNemotronHIgnoredTensors{
    "lm_head.input_scale",
    "backbone.layers.{layer}.mixer.in_proj.input_scale",
    "backbone.layers.{layer}.mixer.out_proj.input_scale",
    "backbone.layers.{layer}.mixer.q_proj.input_scale",
    "backbone.layers.{layer}.mixer.k_proj.input_scale",
    "backbone.layers.{layer}.mixer.v_proj.input_scale",
    "backbone.layers.{layer}.mixer.o_proj.input_scale",
    "backbone.layers.{layer}.mixer.k_proj.k_scale",
    "backbone.layers.{layer}.mixer.v_proj.v_scale",
    "backbone.layers.{layer}.mixer.fc1_latent_proj.input_scale",
    "backbone.layers.{layer}.mixer.fc2_latent_proj.input_scale",
    "backbone.layers.{layer}.mixer.shared_experts.up_proj.input_scale",
    "backbone.layers.{layer}.mixer.shared_experts.down_proj.input_scale",
    "backbone.layers.{layer}.mixer.experts.{expert}.up_proj.input_scale",
    "backbone.layers.{layer}.mixer.experts.{expert}.down_proj.input_scale",
};

// Joined prompt chunks up to 4,096 rows (F11-NEMOTRON-SPEED): amortizes
// 512-expert MoE and dense weight reads across concurrent prefills while
// preserving per-owner Mamba2/KV state and 4-slot greedy_ok.
constexpr std::array kNemotronHPolicies = {
    PolicyRule{.text = kDensePolicies[0].text, .prompts_alone = false, .joined_prompt_rows = 4096},
};

constexpr SourceDialect NemotronHDialect(std::string_view architecture,
                                         std::string_view container) {
  return SourceDialect{
      .architecture = architecture,
      .container = container,
      .key_prefix = (container == "gguf" && architecture == "nemotron_h_moe")
                        ? std::string_view("nemotron_h_moe")
                        : std::string_view{},
      .source_key_prefix = "llm_config.",
      .layer_count_key = "block_count",
      .folds = kNemotronHFolds,
      .tensor_aliases = kNemotronHTensorAliases,
      .key_aliases = kNemotronHKeyAliases,
      .auxiliary = kNemotronHAuxiliary,
      .requirements = kNemotronHRequirements,
      .semantic = kNemotronHSemantic,
      .ignored_tensors = kNemotronHIgnoredTensors,
      .null_semantics = kNemotronHNulls,
      .ignored_tensor_prefixes = kNemotronHIgnoredPrefixes,
  };
}

constexpr std::array kNemotronHDialects = {
    NemotronHDialect("nemotron_h", "gguf"),
    NemotronHDialect("nemotron_h", "safetensors"),
    NemotronHDialect("nemotron_h", "mlx"),
    NemotronHDialect("nemotron_h_moe", "gguf"),
    NemotronHDialect("nemotron_h_moe", "safetensors"),
    NemotronHDialect("nemotron_h_moe", "mlx"),
    NemotronHDialect("nemotron_h_text", "gguf"),
    NemotronHDialect("nemotron_h_text", "safetensors"),
    NemotronHDialect("nemotron_h_text", "mlx"),
    NemotronHDialect("nemotron_h_omni", "gguf"),
    NemotronHDialect("nemotron_h_omni", "safetensors"),
    NemotronHDialect("nemotron_h_omni", "mlx"),
    NemotronHDialect("nemotron_h_puzzle", "gguf"),
    NemotronHDialect("nemotron_h_puzzle", "safetensors"),
    NemotronHDialect("nemotron_h_puzzle", "mlx"),
};

constexpr Mapping kNemotronHMapping{
    .architecture = "nemotron_h",
    .source_architectures = kNemotronHSourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .context_key = "context_length",
    // 52-layer schedule: MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME
    // (23 mamba, 6 attention, 23 moe).
    .layer_types = "mememaemememaemememaemememaemememaememememaememememe",
    .layer_type_key = "layer_types",
    .layer_type_codes = kNemotronHLayerTypeCodes,
    .slots = kNemotronHSlots,
    .tensors = kNemotronHTensors,
    .params = kNemotronHParams,
    .policies = kNemotronHPolicies,
    .containers = kNemotronHContainers,
    .extended_components = true,
    .dialects = kNemotronHDialects,
};

}  // namespace

const Mapping& NemotronHMapping() { return kNemotronHMapping; }

}  // namespace llmp::spec::mappings
