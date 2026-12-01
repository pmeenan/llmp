// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/qwen35.h"

#include <algorithm>
#include <array>
#include <string_view>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {
using enum ValueType;
constexpr std::array<std::string_view, 4> kQwen35SourceArchitectures{
    "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"};
constexpr std::array<std::string_view, 4> kQwen35Containers{"gguf", "safetensors", "mlx", "exl3"};
constexpr std::array kQwen35LayerTypeCodes{
    LayerTypeCode{.value = 0, .type = 'l', .label = "linear_attention"},
    LayerTypeCode{.value = 1, .type = 'f', .label = "full_attention"},
};
constexpr std::array kQwen35Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "linear", .site = Site::kLayer, .kind = "attention.gdn", .layer_types = "l"},
    SlotRule{
        .slot = "attention", .site = Site::kLayer, .kind = "attention.dense", .layer_types = "f"},
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe", .gate = "expert_count"},
    SlotRule{.slot = "ffn",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .gate = "expert_count",
             .gate_absent = true},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};
constexpr std::array kQwen35Folds = {
    FoldRule{.fold = "norm.plus_one", .container = "gguf"},
    FoldRule{.fold = "ssm.a_neg_exp", .container = "gguf"},
    FoldRule{.fold = "gdn.value_heads_tiled", .container = "gguf"},
    FoldRule{.fold = "norm.plus_one", .container = "safetensors", .imported = true},
    FoldRule{.fold = "ssm.a_neg_exp", .container = "safetensors", .imported = true},
    FoldRule{.fold = "gdn.value_heads_tiled", .container = "safetensors", .imported = true},
    // MLX conversion stores the RMS scale itself; HF stores gamma - 1.
    FoldRule{.fold = "norm.plus_one", .container = "mlx"},
    FoldRule{.fold = "ssm.a_neg_exp", .container = "mlx", .imported = true},
    FoldRule{.fold = "gdn.value_heads_tiled", .container = "mlx", .imported = true},
    FoldRule{.fold = "norm.plus_one", .container = "exl3", .imported = true},
    FoldRule{.fold = "ssm.a_neg_exp", .container = "exl3", .imported = true},
    FoldRule{.fold = "gdn.value_heads_tiled", .container = "exl3", .imported = true},
};
constexpr std::array kQwen35Tensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{.pattern = names::kAttnNorm.gguf,
               .slot = "linear",
               .role = "input_norm",
               .layer_types = "l"},
    TensorRule{.pattern = names::kAttnQkv.gguf,
               .slot = "linear",
               .role = "qkv",
               .layer_types = "l",
               .any_part = true},
    TensorRule{.pattern = names::kAttnGate.gguf,
               .slot = "linear",
               .role = "gate",
               .layer_types = "l",
               .any_part = true},
    TensorRule{.pattern = names::kSsmBeta.gguf,
               .slot = "linear",
               .role = "beta",
               .layer_types = "l",
               .any_part = true},
    TensorRule{.pattern = names::kSsmAlpha.gguf,
               .slot = "linear",
               .role = "alpha",
               .layer_types = "l",
               .any_part = true},
    TensorRule{
        .pattern = names::kSsmDt.gguf, .slot = "linear", .role = "dt_bias", .layer_types = "l"},
    TensorRule{.pattern = names::kSsmA.gguf, .slot = "linear", .role = "a", .layer_types = "l"},
    TensorRule{
        .pattern = names::kSsmConv1d.gguf, .slot = "linear", .role = "conv", .layer_types = "l"},
    TensorRule{
        .pattern = names::kSsmNorm.gguf, .slot = "linear", .role = "norm", .layer_types = "l"},
    TensorRule{.pattern = names::kSsmOut.gguf,
               .slot = "linear",
               .role = "output",
               .layer_types = "l",
               .any_part = true},
    TensorRule{
        .pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm", .layer_types = "f"},
    TensorRule{.pattern = names::kAttnQ.gguf,
               .slot = "attention",
               .role = "q",
               .layer_types = "f",
               .any_part = true},
    TensorRule{.pattern = names::kAttnK.gguf,
               .slot = "attention",
               .role = "k",
               .layer_types = "f",
               .any_part = true},
    TensorRule{.pattern = names::kAttnV.gguf,
               .slot = "attention",
               .role = "v",
               .layer_types = "f",
               .any_part = true},
    TensorRule{.pattern = names::kAttnQNorm.gguf,
               .slot = "attention",
               .role = "q_norm",
               .layer_types = "f"},
    TensorRule{.pattern = names::kAttnKNorm.gguf,
               .slot = "attention",
               .role = "k_norm",
               .layer_types = "f"},
    TensorRule{.pattern = names::kAttnOutput.gguf,
               .slot = "attention",
               .role = "output",
               .layer_types = "f",
               .any_part = true},
    TensorRule{.pattern = names::kFfnNorm.gguf,
               .slot = "moe",
               .role = "norm",
               .fallback = "blk.{layer}.post_attention_norm.weight"},
    TensorRule{
        .pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router", .any_part = true},
    TensorRule{.pattern = names::kFfnGateInpShexp.gguf,
               .slot = "moe",
               .role = "shared_gate",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnGateShexp.gguf,
               .slot = "moe",
               .role = "gate",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnUpShexp.gguf,
               .slot = "moe",
               .role = "up",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnDownShexp.gguf,
               .slot = "moe",
               .role = "down",
               .optional = true,
               .any_part = true},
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
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = "blk.{layer}.ffn_gate_exps.weight_scale_2",
               .slot = "moe",
               .role = "gate_scale",
               .optional = true},
    TensorRule{.pattern = "blk.{layer}.ffn_up_exps.weight_scale_2",
               .slot = "moe",
               .role = "up_scale",
               .optional = true},
    TensorRule{.pattern = "blk.{layer}.ffn_down_exps.weight_scale_2",
               .slot = "moe",
               .role = "down_scale",
               .optional = true},
    TensorRule{.pattern = names::kFfnNorm.gguf,
               .slot = "ffn",
               .role = "norm",
               .fallback = "blk.{layer}.post_attention_norm.weight"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up", .any_part = true},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down", .any_part = true},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};
constexpr std::array kQwen35Params = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    Int(kStageSlot, "context", 262144),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Name("linear", "placement", "pre"),
    Name("linear", "output_gate", "silu"),
    ZeroCenteredNorm("linear"),
    FromKey("linear", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("linear", "k_heads", "ssm.group_count", kInt),
    FromKey("linear", "v_heads", "ssm.time_step_rank", kInt),
    FromKey("linear", "head_dim", "ssm.state_size", kInt),
    FromKey("linear", "conv", "ssm.conv_kernel", kInt),
    ParamRule{.slot = "linear",
              .param = "a_log",
              .type = kBool,
              .value = {.flag = true},
              .unless_fold = "ssm.a_neg_exp"},
    Name("attention", "placement", "pre"),
    ZeroCenteredNorm("attention"),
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
    FromProduct("attention", "rope_dims", "attention.key_length", "rope.partial_rotary_factor",
                kInt),
    FromOrRatio("attention", "rope_dims", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 10000000.0),
    // The interleaved multi-section rotation (M-RoPE; llama.cpp's qwen35
    // IMROPE, transformers' mrope_interleaved): a media prompt's rows are
    // placed by their grids. A text step's rows rotate as NEOX.
    FromKey("attention", "rope_sections", "rope.dimension_sections", kInts, Transform::kNone, {},
            true),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "output_gate", true),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Name("moe", "placement", "pre"),
    ZeroCenteredNorm("moe"),
    FromKey("moe", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("moe", "activation", "silu"),
    FromKey("moe", "hidden", "expert_shared_feed_forward_length", kInt, Transform::kNone, {}, true),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe", "router", "softmax_topk"),
    Name("moe", "router_input", "stream"),
    Flag("moe", "normalize", true),
    FromTensor("moe", "shared_gate", names::kFfnGateInpShexp.gguf),
    Flag("moe", "shared_gate", false),
    FromTensor("moe", "stacked", names::kFfnGateUpExpsFused.gguf),
    Flag("moe", "stacked", false),
    Flag("moe", "projection_scales", false),
    FromTensor("moe", "gate_scale", "blk.{layer}.ffn_gate_exps.weight_scale_2"),
    Flag("moe", "gate_scale", false),
    FromTensor("moe", "up_scale", "blk.{layer}.ffn_up_exps.weight_scale_2"),
    Flag("moe", "up_scale", false),
    FromTensor("moe", "down_scale", "blk.{layer}.ffn_down_exps.weight_scale_2"),
    Flag("moe", "down_scale", false),
    Name("ffn", "placement", "pre"),
    ZeroCenteredNorm("ffn"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    ZeroCenteredNorm("final_norm"),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Require("rope.scaling.type", "default", true),
    Require("hidden_act", "silu", true),
    Require("mamba_ssm_dtype", "float32", true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "is_encoder_decoder", .type = kBool, .value = {.flag = false}, .optional = true},
    Require("output_gate_type", "swish", true),
    ParamRule{.key = "attn_output_gate", .type = kBool, .value = {.flag = true}, .optional = true},
    ParamRule{
        .key = "rope.mrope_interleaved", .type = kBool, .value = {.flag = true}, .optional = true},
};
constexpr std::array kQwen35KeyAliases = {
    keys::kOutputGateType,
    KeyAlias{"attn_output_gate", "attn_output_gate"},
    keys::kLinearValueHeadDim,
    keys::kRopeParametersType,
    keys::kRopeParametersMropeInterleaved,
    keys::kRopeParametersMropeSection,
    keys::kHiddenAct,
    keys::kMambaDtype,
    keys::kAttentionBias,
    keys::kEncoderDecoder,
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    keys::kHeadDim,
    keys::kRopeParametersTheta,
    keys::kRopeTheta,
    keys::kRopeParametersPartial,
    keys::kPartialRotary,
    keys::kLinearConvKernel,
    keys::kLinearKeyHeads,
    keys::kLinearValueHeads,
    keys::kLinearKeyHeadDim,
    keys::kExperts,
    keys::kExpertsUsed,
    keys::kExpertWidth,
    keys::kSharedExpertWidth,
    keys::kLayerTypes,
};
constexpr auto kQwen35TensorAliases = Aliases(
    names::kTokenEmbd, names::kOutputNorm, names::kOutput, names::kAttnNorm, names::kFfnNorm,
    TensorAlias{"blk.{layer}.post_attention_norm.weight", "blk.{layer}.ffn_norm.weight"},
    names::kAttnQkv, names::kAttnGate, names::kSsmBeta, names::kSsmAlpha, names::kSsmDt,
    names::kSsmA, names::kSsmConv1d, names::kSsmNorm, names::kSsmOut, names::kAttnQ, names::kAttnK,
    names::kAttnV, names::kAttnQNorm, names::kAttnKNorm, names::kAttnOutput, names::kFfnGate,
    names::kFfnUp, names::kFfnDown, names::kFfnGateInp, names::kFfnGateInpShexp,
    names::kFfnGateShexp, names::kFfnUpShexp, names::kFfnDownShexp, names::kFfnGateUpExpsFused,
    names::kFfnGateUpExpsFusedWeight, names::kFfnDownExpsFused, names::kFfnDownExpsFusedWeight,
    names::kFfnGateExps, names::kFfnUpExps, names::kFfnDownExps, names::kFfnGateExpsSwitch,
    names::kFfnUpExpsSwitch, names::kFfnDownExpsSwitch);
constexpr std::array<std::string_view, 7> kQwen35IgnoredPrefixes{
    "model.vision_tower.",    "model.visual.", "vision_tower.",      "visual.",
    "multi_modal_projector.", "mtp.",          "language_model.mtp."};
// The per-tensor activation scales (`input_scale`) of a ModelOpt mixed-precision
// export: its FP8 attention and linear-attention projections' (the matrices'
// own encodings are bound and the activations stay in the engine's
// precision), and its NVFP4 MLP and output head's, whose presence declares
// those linears W4A4 (import/expert_relayout.h DeclaredFp4Weights) while the
// W4A4 products quantize activations with a dynamic per-row scale, never
// this static one. Source provenance, not inputs (the dense mappings leave
// theirs out the same way).
constexpr std::array<std::string_view, 21> kQwen35IgnoredTensors{
    "model.language_model.layers.{layer}.linear_attn.in_proj_qkv.input_scale",
    "model.language_model.layers.{layer}.linear_attn.in_proj_z.input_scale",
    "model.language_model.layers.{layer}.linear_attn.out_proj.input_scale",
    "model.language_model.layers.{layer}.self_attn.q_proj.input_scale",
    "model.language_model.layers.{layer}.self_attn.k_proj.input_scale",
    "model.language_model.layers.{layer}.self_attn.v_proj.input_scale",
    "model.language_model.layers.{layer}.self_attn.o_proj.input_scale",
    "model.layers.{layer}.linear_attn.in_proj_qkv.input_scale",
    "model.layers.{layer}.linear_attn.in_proj_z.input_scale",
    "model.layers.{layer}.linear_attn.out_proj.input_scale",
    "model.layers.{layer}.self_attn.q_proj.input_scale",
    "model.layers.{layer}.self_attn.k_proj.input_scale",
    "model.layers.{layer}.self_attn.v_proj.input_scale",
    "model.layers.{layer}.self_attn.o_proj.input_scale",
    "model.language_model.layers.{layer}.mlp.gate_proj.input_scale",
    "model.language_model.layers.{layer}.mlp.up_proj.input_scale",
    "model.language_model.layers.{layer}.mlp.down_proj.input_scale",
    "model.layers.{layer}.mlp.gate_proj.input_scale",
    "model.layers.{layer}.mlp.up_proj.input_scale",
    "model.layers.{layer}.mlp.down_proj.input_scale",
    "lm_head.input_scale",
};
// The Clef GGUF's decision head: `decision.*`, its blocks `dec.blk.*` and
// its question-type embedding `token_types.weight`.
constexpr std::array<std::string_view, 3> kClefIgnoredPrefixes{"decision.", "dec.", "token_types."};
constexpr std::array kQwen35Requirements = {
    ScalarRequirement{
        .key = "ssm.value_head_dim", .equals_key = "ssm.state_size", .optional = true},
};
constexpr auto kQwen35Semantic = [] {
  std::array<std::string_view, kHfSemantic.size() + 4> out{};
  std::ranges::copy(kHfSemantic, out.begin());
  out[kHfSemantic.size()] = "linear_*";
  out[kHfSemantic.size() + 1] = "mamba_*";
  out[kHfSemantic.size() + 2] = "output_gate_type";
  out[kHfSemantic.size() + 3] = "indexer_*";
  return out;
}();
constexpr auto kQwen35Auxiliary = [] {
  std::array<AuxiliaryNamespace, kNativeAuxiliary.size() + 3> out{};
  std::ranges::copy(kNativeAuxiliary, out.begin());
  out[kNativeAuxiliary.size()] = AuxiliaryNamespace{
      "qwen35.ssm.inner_size", "linear value width stated by its output projection",
      "blk.0.ssm_out.weight", 0};
  out[kNativeAuxiliary.size() + 1] =
      AuxiliaryNamespace{"ssm.inner_size", "linear value width stated by its output projection",
                         "blk.0.ssm_out.weight", 0};
  out[kNativeAuxiliary.size() + 2] = AuxiliaryNamespace{
      "prism.hadamard.", "PrismML normalized Sylvester Walsh-Hadamard weight rotation metadata"};
  return out;
}();
constexpr std::array kQwen35Lists = {
    ListRequirement{.key = "rope.dimension_sections",
                    .size = 4,
                    .min_size = 3,
                    .optional = true,
                    .sections_of = "attention.key_length",
                    .sections_multiplier_key = "rope.partial_rotary_factor"},
};
// llama.cpp's GGUF conversion of the Clef decision models (arch `clef`, its
// keys under `clef.`): a Qwen3.5 backbone, which this mapping reads, plus
// the decision head (`decision.*` tensors, `clef.decision.*` keys), a stage
// of its own in a decision composition (the I2 port contract), never part
// of this target stage.
constexpr auto kClefAuxiliary = [] {
  std::array<AuxiliaryNamespace, kQwen35Auxiliary.size() + 3> out{};
  std::ranges::copy(kQwen35Auxiliary, out.begin());
  out[kQwen35Auxiliary.size()] = AuxiliaryNamespace{
      "clef.ssm.inner_size", "linear value width stated by its output projection",
      "blk.0.ssm_out.weight", 0};
  out[kQwen35Auxiliary.size() + 1] =
      AuxiliaryNamespace{"clef.decision.", "the decision head's metadata (its own stage)"};
  // The decision head's LayerNorm epsilon (the backbone's RMS norms read
  // attention.layer_norm_rms_epsilon).
  out[kQwen35Auxiliary.size() + 2] = AuxiliaryNamespace{
      "clef.attention.layer_norm_epsilon", "the decision head's LayerNorm epsilon (its own stage)"};
  return out;
}();
// The generic decoder policy (kDensePolicies) with joined prompt chunks, a
// joined step at most 2,048 rows: GGML's MMQ products lost per-row rate past
// that width on a GB10 (slice J1b, docs/experiments/m35-j1b-qwen35-joined-quality,
// which measured the bound and gated joining on quality against the
// references). Kept at 2,048 with K1's column groups: no wider cap reached
// the registered 0.97 of its wave time (m35-k1-mmq-width, prereg-k1.json).
// Adopted in slice J1c (m35-j1c-qwen35-joined-adopt), with
// Clef-Flash Q4_K_M request 2's joined 0.00207/0.00215 against its 0.00205
// bound an accepted exception (owner, 2026-11-05). Nothing crosses owners:
// answers are bit-equal beside peers of other content at equal lengths.
// The dense and Clef backbone mappings only: the routed-expert GGUF mapping
// and the MTP drafter keep the generic policy (not measured joined).
constexpr std::array kQwen35Policies = {
    PolicyRule{.container = "safetensors",
               .text = kDensePolicies[0].text,
               .prompts_alone = false,
               .joined_prompt_rows = 4096,
               .common_read = true},
    PolicyRule{.container = "mlx",
               .text = kDensePolicies[0].text,
               .prompts_alone = false,
               .joined_prompt_rows = 4096,
               .common_read = true},
    PolicyRule{.text = kDensePolicies[0].text,
               .prompts_alone = false,
               .joined_prompt_rows = 2048,
               .common_read = true},
};

constexpr Mapping kQwen35Mapping{
    .architecture = "qwen35",
    .source_architectures = kQwen35SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .source_key_prefix = "text_config.",
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "lllf",
    .layer_type_key = "layer_types",
    .layer_type_interval_key = "full_attention_interval",
    .layer_type_codes = kQwen35LayerTypeCodes,
    .slots = kQwen35Slots,
    .tensors = kQwen35Tensors,
    .params = kQwen35Params,
    .folds = kQwen35Folds,
    // llama.cpp's GGUF conversion also lists each layer's recurrence
    // (true: linear attention); it must agree with the interval schedule.
    .layer_flags_key = "attention.recurrent_layers",
    .layer_flag_type = 'l',
    // Prompts join, at most 2,048 rows a joined step (kQwen35Policies).
    .policies = kQwen35Policies,
    .containers = kQwen35Containers,
    .tensor_aliases = kQwen35TensorAliases,
    .key_aliases = kQwen35KeyAliases,
    .auxiliary = kQwen35Auxiliary,
    .requirements = kQwen35Requirements,
    .lists = kQwen35Lists,
    .extended_components = true,
    .semantic = kQwen35Semantic,
    .ignored_tensors = kQwen35IgnoredTensors,
    .ignored_tensor_prefixes = kQwen35IgnoredPrefixes,
};

// ------------------------------------------------------------- qwen35-mtp
//
// The dense Qwen3.5/3.6 series' MTP drafter as llama.cpp converts it
// (`convert_hf_to_gguf.py --mtp`: general.architecture qwen35, the trunk's
// metadata, its one NextN block stored after the trunk's layers as
// `blk.<block_count - 1>`), and as llama.cpp's graph_mtp runs it
// (src/models/qwen35.cpp at the pinned d8123504): for the row of token t at
// position p and the target's final norm's output h at p - 1,
//   x = eh_proj([enorm(embed(t)); hnorm(h)]),
// one gated full-attention block (its own K/V cache, the target's dense
// block form: attention.dense with QK norms and the sigmoid output gate,
// then ffn.glu), shared_head_norm, then the head (of the output rows). Its next pass takes its
// own shared_head_norm output as h (llama.cpp's h_nextn of the drafter).
// Its token table and head are the drafter file's own (the converter copies
// the target's into it, in the drafter's encoding), as llama.cpp binds
// them; its `output_norm.weight` copy is not read (shared_head_norm is).
// Drafter tensors llama.cpp would prefer when present (nextn.embed_tokens,
// nextn.shared_head_head) have no rule and are refused, never substituted.
// Selected by naming its component (`--component mtp`) with a qwen35
// target; nothing else takes "qwen35" for it.

constexpr std::array<std::string_view, 1> kQwen35MtpSourceArchitectures{"qwen35"};

constexpr std::array kQwen35MtpSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.mtp"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kQwen35MtpFolds = {FoldRule{.fold = "norm.plus_one", .container = "gguf"}};

constexpr std::array kQwen35MtpTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{.pattern = "nextn.enorm.weight", .slot = "embedding", .role = "norm_embd"},
    TensorRule{.pattern = "nextn.hnorm.weight", .slot = "embedding", .role = "norm_hidden"},
    TensorRule{
        .pattern = "nextn.eh_proj.weight", .slot = "embedding", .role = "fc", .any_part = true},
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
    TensorRule{.pattern = names::kFfnNorm.gguf,
               .slot = "ffn",
               .role = "norm",
               .fallback = "blk.{layer}.post_attention_norm.weight"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up", .any_part = true},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down", .any_part = true},
    TensorRule{.pattern = "nextn.shared_head_norm.weight", .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

// The NextN block's stage-level tensors, stored under its layer, and the
// FFN norm's spelling.
constexpr std::array kQwen35MtpTensorAliases = {
    // llama.cpp's name of the pre-FFN norm (the target's alias too).
    TensorAlias{.source = "blk.{layer}.post_attention_norm.weight",
                .canonical = names::kFfnNorm.gguf},
    TensorAlias{.source = "blk.{layer}.nextn.enorm.weight",
                .canonical = "nextn.enorm.weight",
                .stage_layer = true},
    TensorAlias{.source = "blk.{layer}.nextn.hnorm.weight",
                .canonical = "nextn.hnorm.weight",
                .stage_layer = true},
    TensorAlias{.source = "blk.{layer}.nextn.eh_proj.weight",
                .canonical = "nextn.eh_proj.weight",
                .stage_layer = true},
    TensorAlias{.source = "blk.{layer}.nextn.shared_head_norm.weight",
                .canonical = "nextn.shared_head_norm.weight",
                .stage_layer = true},
};

constexpr std::string_view kMtpEps = "attention.layer_norm_rms_epsilon";

constexpr std::array kQwen35MtpParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "eps", kMtpEps, kReal),
    Name("embedding", "tap", "features"),
    Flag("embedding", "joined", true),
    ZeroCenteredNorm("embedding"),
    // The target's full-attention block (kQwen35Params' "attention" rules).
    Name("attention", "placement", "pre"),
    ZeroCenteredNorm("attention"),
    FromKey("attention", "eps", kMtpEps, kReal),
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
    FromProduct("attention", "rope_dims", "attention.key_length", "rope.partial_rotary_factor",
                kInt),
    FromOrRatio("attention", "rope_dims", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "output_gate", true),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Name("ffn", "placement", "pre"),
    ZeroCenteredNorm("ffn"),
    FromKey("ffn", "eps", kMtpEps, kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    ZeroCenteredNorm("final_norm"),
    FromKey("final_norm", "eps", kMtpEps, kReal),
    // Its output is the drafter's next feature (llama.cpp's h_nextn).
    Flag("final_norm", "features", true),
    // Its head gathers its output rows (the default): a draft pass's
    // catch-up rows end in the one row it proposes from.
    // llama.cpp's graph_mtp runs one NextN block (it asserts n_layer_nextn == 1).
    RequireInt("nextn_predict_layers", 1, false),
};

constexpr std::array kQwen35MtpReads = {
    ReadRule{.kind = ReadKind::kTap, .name = "features", .point = TapPoint::kPostFinalNorm},
};

constexpr auto kQwen35MtpAuxiliary =
    Concat(kGgufAuxiliary,
           std::array{
               AuxiliaryNamespace{"qwen35.ssm.",
                                  "the trunk's linear-attention layers (not the drafter's)"},
               AuxiliaryNamespace{
                   "qwen35.full_attention_interval",
                   "the trunk's layer schedule (the drafter's one block is full attention)"},
               AuxiliaryNamespace{
                   "qwen35.attention.recurrent_layers",
                   "the trunk's per-layer recurrence (the drafter's block is full attention)"},
           });

// Its own state and passes, fed by its target's final norm's output of every
// row: the MTP shape (own state, features in, no injection).
constexpr DraftRecipe kQwen35MtpDraft{.shape = DraftRecipe::Shape::kMtp,
                                      .target_architecture = "qwen35"};

// The target's final norm, which the converter copies; graph_mtp reads
// shared_head_norm instead.
constexpr std::array<std::string_view, 1> kQwen35MtpIgnored{names::kOutputNorm.gguf};

constexpr Mapping kQwen35MtpMapping{
    .architecture = "qwen35-mtp",
    .source_architectures = kQwen35MtpSourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "qwen35",
    .layer_count_key = "nextn_predict_layers",
    .source_layers_key = "block_count",
    .context_key = "context_length",
    .layer_types = "f",
    .slots = kQwen35MtpSlots,
    .tensors = kQwen35MtpTensors,
    .params = kQwen35MtpParams,
    .folds = kQwen35MtpFolds,
    .role = StageRole::kDrafter,
    .stage = "mtp",
    .reads = kQwen35MtpReads,
    .policies = kDensePolicies,
    .draft = &kQwen35MtpDraft,
    .containers = kGgufContainers,
    .tensor_aliases = kQwen35MtpTensorAliases,
    .auxiliary = kQwen35MtpAuxiliary,
    .lists = kQwen35Lists,
    .extended_components = true,
    .ignored_tensors = kQwen35MtpIgnored,
};

// The Clef GGUF's backbone: the same tables under the GGUF's own
// architecture and key namespace.
constexpr std::array<std::string_view, 1> kClefContainers{"gguf"};
constexpr Mapping kClefMapping = [] {
  Mapping m = kQwen35Mapping;
  m.architecture = "clef";
  m.source_architectures = {};
  m.containers = kClefContainers;
  m.auxiliary = kClefAuxiliary;
  m.ignored_tensor_prefixes = kClefIgnoredPrefixes;
  return m;
}();

// llama.cpp's GGUF conversion of the routed-expert series (arch `qwen35moe`,
// its keys under `qwen35moe.`): the same tables. Its file also holds the
// checkpoint's MTP head as one trailing block (`blk.<block_count - 1>` with
// `nextn_predict_layers` of them), which is not the trunk's: the stage's
// layers are the total less those (Mapping::trailing_layers_key).
constexpr std::array<std::string_view, 1> kQwen35MoeContainers{"gguf"};
constexpr auto kQwen35MoeAuxiliary = [] {
  std::array<AuxiliaryNamespace, kQwen35Auxiliary.size() + 1> out{};
  std::ranges::copy(kQwen35Auxiliary, out.begin());
  out[kQwen35Auxiliary.size()] = AuxiliaryNamespace{
      "qwen35moe.ssm.inner_size", "linear value width stated by its output projection",
      "blk.0.ssm_out.weight", 0};
  return out;
}();
constexpr Mapping kQwen35MoeGgufMapping = [] {
  Mapping m = kQwen35Mapping;
  m.architecture = "qwen35moe";
  m.source_architectures = {};
  m.key_prefix = "qwen35moe";
  m.trailing_layers_key = "nextn_predict_layers";
  m.policies = kDensePolicies;  // prompts alone: joined prefill not measured here
  m.containers = kQwen35MoeContainers;
  m.auxiliary = kQwen35MoeAuxiliary;
  return m;
}();

// ---------------------------------------------------------- qwen35moe-mtp
//
// The routed-expert Qwen3.5/Ornith series' MTP drafter in llama.cpp's GGUF
// conversion (`general.architecture = qwen35moe`, `nextn_predict_layers = 1`,
// stored as the trailing block `blk.<block_count - 1>`, e.g., Ornith's
// `blk.40` inside `Ornith-1.5-35B-Q4_K_M.gguf` or a standalone MTP GGUF):
// identical to `qwen35-mtp` except its single NextN block uses `ffn.moe`
// (routed experts + optional gated shared expert) instead of `ffn.glu`, and
// composes onto a `qwen35moe` target.

constexpr std::array<std::string_view, 1> kQwen35MoeMtpSourceArchitectures{"qwen35moe"};

constexpr std::array kQwen35MoeMtpSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.mtp"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kQwen35MoeMtpTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{.pattern = "nextn.enorm.weight", .slot = "embedding", .role = "norm_embd"},
    TensorRule{.pattern = "nextn.hnorm.weight", .slot = "embedding", .role = "norm_hidden"},
    TensorRule{
        .pattern = "nextn.eh_proj.weight", .slot = "embedding", .role = "fc", .any_part = true},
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
    TensorRule{.pattern = names::kFfnNorm.gguf,
               .slot = "moe",
               .role = "norm",
               .fallback = "blk.{layer}.post_attention_norm.weight"},
    TensorRule{
        .pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router", .any_part = true},
    TensorRule{.pattern = names::kFfnGateInpShexp.gguf,
               .slot = "moe",
               .role = "shared_gate",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnGateShexp.gguf,
               .slot = "moe",
               .role = "gate",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnUpShexp.gguf,
               .slot = "moe",
               .role = "up",
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = names::kFfnDownShexp.gguf,
               .slot = "moe",
               .role = "down",
               .optional = true,
               .any_part = true},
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
               .optional = true,
               .any_part = true},
    TensorRule{.pattern = "nextn.shared_head_norm.weight", .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf,
               .any_part = true},
};

constexpr std::array kQwen35MoeMtpParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "eps", kMtpEps, kReal),
    Name("embedding", "tap", "features"),
    Flag("embedding", "joined", true),
    ZeroCenteredNorm("embedding"),
    Name("attention", "placement", "pre"),
    ZeroCenteredNorm("attention"),
    FromKey("attention", "eps", kMtpEps, kReal),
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
    FromProduct("attention", "rope_dims", "attention.key_length", "rope.partial_rotary_factor",
                kInt),
    FromOrRatio("attention", "rope_dims", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "output_gate", true),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Name("moe", "placement", "pre"),
    ZeroCenteredNorm("moe"),
    FromKey("moe", "eps", kMtpEps, kReal),
    Name("moe", "activation", "silu"),
    FromKey("moe", "hidden", "expert_shared_feed_forward_length", kInt, Transform::kNone, {}, true),
    FromKey("moe", "experts", "expert_count", kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe", "router", "softmax_topk"),
    Name("moe", "router_input", "stream"),
    Flag("moe", "normalize", true),
    FromTensor("moe", "shared_gate", names::kFfnGateInpShexp.gguf),
    Flag("moe", "shared_gate", false),
    FromTensor("moe", "stacked", names::kFfnGateUpExpsFused.gguf),
    Flag("moe", "stacked", false),
    Flag("moe", "projection_scales", false),
    Flag("moe", "gate_scale", false),
    Flag("moe", "up_scale", false),
    Flag("moe", "down_scale", false),
    ZeroCenteredNorm("final_norm"),
    FromKey("final_norm", "eps", kMtpEps, kReal),
    Flag("final_norm", "features", true),
    RequireInt("nextn_predict_layers", 1, false),
};

constexpr auto kQwen35MoeMtpAuxiliary =
    Concat(kGgufAuxiliary,
           std::array{
               AuxiliaryNamespace{"qwen35moe.ssm.",
                                  "the trunk's linear-attention layers (not the drafter's)"},
               AuxiliaryNamespace{
                   "qwen35moe.full_attention_interval",
                   "the trunk's layer schedule (the drafter's one block is full attention)"},
               AuxiliaryNamespace{
                   "qwen35moe.attention.recurrent_layers",
                   "the trunk's per-layer recurrence (the drafter's block is full attention)"},
           });

constexpr DraftRecipe kQwen35MoeMtpDraft{.shape = DraftRecipe::Shape::kMtp,
                                         .target_architecture = "qwen35moe"};

constexpr Mapping kQwen35MoeMtpMapping{
    .architecture = "qwen35moe-mtp",
    .source_architectures = kQwen35MoeMtpSourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "qwen35moe",
    .layer_count_key = "nextn_predict_layers",
    .source_layers_key = "block_count",
    .context_key = "context_length",
    .layer_types = "f",
    .slots = kQwen35MoeMtpSlots,
    .tensors = kQwen35MoeMtpTensors,
    .params = kQwen35MoeMtpParams,
    .folds = kQwen35MtpFolds,
    .role = StageRole::kDrafter,
    .stage = "mtp",
    .reads = kQwen35MtpReads,
    .policies = kDensePolicies,
    .draft = &kQwen35MoeMtpDraft,
    .containers = kGgufContainers,
    .tensor_aliases = kQwen35MtpTensorAliases,
    .auxiliary = kQwen35MoeMtpAuxiliary,
    .lists = kQwen35Lists,
    .extended_components = true,
    .ignored_tensors = kQwen35MtpIgnored,
};
}  // namespace

const Mapping& Qwen35MoeGgufMapping() { return kQwen35MoeGgufMapping; }
const Mapping& Qwen35Mapping() { return kQwen35Mapping; }
const Mapping& Qwen35MtpMapping() { return kQwen35MtpMapping; }
const Mapping& Qwen35MoeMtpMapping() { return kQwen35MoeMtpMapping; }
const Mapping& ClefBackboneMapping() { return kClefMapping; }
}  // namespace llmp::spec::mappings
