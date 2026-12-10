// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/embedding_gemma2.h"

#include <array>
#include <string_view>

#include "spec/mapping.h"
#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"
#include "spec/spec.h"

namespace llmp::spec::mappings {
namespace {

using enum ValueType;

constexpr std::string_view kEps = "attention.layer_norm_rms_epsilon";
constexpr std::string_view kFfn = "feed_forward_length";
constexpr std::string_view kPerLayerWidth = "embedding_length_per_layer_input";
constexpr std::string_view kLayerOutputScale = "blk.{layer}.layer_output_scale.weight";
constexpr std::string_view kPerLayerProjection = "per_layer_model_proj.weight";
constexpr std::string_view kPerLayerProjectionNorm = "per_layer_proj_norm.weight";
constexpr std::string_view kPerLayerGate = "blk.{layer}.inp_gate.weight";
constexpr std::string_view kPerLayerOutProjection = "blk.{layer}.proj.weight";
constexpr std::string_view kPerLayerPostNorm = "blk.{layer}.post_norm.weight";

constexpr std::array kSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{
        .slot = "ple_input", .site = Site::kSide, .kind = "side.per_layer", .gate = kPerLayerWidth},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{
        .slot = "ple", .site = Site::kLayer, .kind = "residual.per_layer", .gate = kPerLayerWidth},
    SlotRule{.slot = "output_scale", .site = Site::kLayer, .kind = "scale.learned"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{.pattern = kPerLayerProjection,
               .slot = "ple_input",
               .role = "projection",
               .any_part = true},
    TensorRule{.pattern = kPerLayerProjectionNorm, .slot = "ple_input", .role = "projection_norm"},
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
    TensorRule{.pattern = names::kAttnPostNorm.gguf, .slot = "attention", .role = "post_norm"},
    TensorRule{.pattern = names::kFfnPreNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate", .any_part = true},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up", .any_part = true},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down", .any_part = true},
    TensorRule{.pattern = names::kFfnPostNorm.gguf, .slot = "ffn", .role = "post_norm"},
    TensorRule{.pattern = kPerLayerGate, .slot = "ple", .role = "gate", .any_part = true},
    TensorRule{
        .pattern = kPerLayerOutProjection, .slot = "ple", .role = "projection", .any_part = true},
    TensorRule{.pattern = kPerLayerPostNorm, .slot = "ple", .role = "post_norm"},
    TensorRule{.pattern = kLayerOutputScale, .slot = "output_scale", .role = "weight"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{
        .pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .any_part = true},
};

constexpr std::array kParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    Int(kStageSlot, "context", 262144),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "scale", "embedding_length", kReal, Transform::kSqrt),

    // Projection-only PLE (EmbeddingGemma2TextPLE).
    FromKey("ple_input", "row", kPerLayerWidth, kInt),
    FromKey("ple_input", "layers", "block_count", kInt),
    FromKey("ple_input", "eps", kEps, kReal),
    FromKey("ple_input", "projection_scale", "embedding_length", kReal, Transform::kRsqrt),
    Flag("ple_input", "projection_only", true),
    FromKey("ple", "eps", kEps, kReal),
    Name("ple", "input", "ple_input"),
    FromKey("ple", "row", kPerLayerWidth, kInt),
    FromKey("ple", "layers", "block_count", kInt),
    Name("ple", "activation", "gelu_tanh"),

    // Bidirectional stateless attention (5:1 sliding:full).
    Name("attention", "placement", "sandwich"),
    FromKey("attention", "eps", kEps, kReal),
    PerLayer("attention", "heads", "attention.head_count", kInt),
    PerLayer("attention", "kv_heads", "attention.head_count_kv", kInt, "l"),
    FromKey("attention", "kv_heads", "attention.head_count_kv_global", kInt, Transform::kNone, "g"),
    Int("attention", "kv_heads", 1, "g"),
    // Head dim read directly from each layer's q_norm weight (256 sliding, 512 full).
    FromTensorDim("attention", "key_dim", names::kAttnQNorm.gguf, 0),
    FromKey("attention", "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
    FromKey("attention", "key_dim", "attention.key_length", kInt, Transform::kNone, "g"),
    FromTensorDim("attention", "value_dim", names::kAttnQNorm.gguf, 0),
    FromKey("attention", "value_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
    FromKey("attention", "value_dim", "attention.key_length", kInt, Transform::kNone, "g"),
    Real("attention", "scale", 1.0),
    Real("attention", "softcap", 0.0),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "l"),
    Int("attention", "window", 0, "g"),
    Name("attention", "rotation", "neox"),
    FromTensorDim("attention", "rope_dims", names::kAttnQNorm.gguf, 0),
    FromKey("attention", "rope_dims", "attention.key_length_swa", kInt, Transform::kNone, "l"),
    FromKey("attention", "rope_dims", "attention.key_length", kInt, Transform::kNone, "g"),
    FromKey("attention", "rope_base", "rope.freq_base_swa", kReal, Transform::kNone, "l"),
    Real("attention", "rope_base", 10000.0, "l"),
    FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, "g"),
    Real("attention", "rope_base", 1000000.0, "g"),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "v_norm", true),
    Flag("attention", "stateless", true),
    Flag("attention", "bidirectional", true),
    Flag("attention", "rope_freqs", false),

    // Sandwich GELU-tanh GLU FFN.
    Name("ffn", "placement", "sandwich"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "gelu_tanh"),
    FromTensorDim("ffn", "hidden", names::kFfnGate.gguf, 0),
    PerLayer("ffn", "hidden", kFfn, kInt),

    // Final norm & linear embedding projection head (512 -> 768).
    FromKey("final_norm", "eps", kEps, kReal),

    // Semantic checks on transformers config.
    Require("hidden_activation", "gelu_pytorch_tanh", true),
    Require("rope.full.type", "default", true),
    Require("rope.local.type", "default", true),
    Require("text_model_type", "embedding_gemma2_text", true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
};

constexpr std::array kLayerTypeCodes = {
    LayerTypeCode{.value = 1, .type = 'l', .label = "sliding_attention"},
    LayerTypeCode{.value = 0, .type = 'g', .label = "full_attention"},
};

constexpr std::array kKeyAliases = {
    KeyAlias{"hidden_activation", "hidden_activation"},
    keys::kAttentionBias,
    KeyAlias{"text_config.model_type", "text_model_type"},
    KeyAlias{"rope_parameters.full_attention.rope_type", "rope.full.type"},
    KeyAlias{"rope_parameters.sliding_attention.rope_type", "rope.local.type"},
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    KeyAlias{"head_dim", "attention.key_length_swa"},
    keys::kSlidingWindow,
    KeyAlias{"rope_parameters.sliding_attention.rope_theta", "rope.freq_base_swa"},
    KeyAlias{"rope_parameters.full_attention.rope_theta", "rope.freq_base"},
    KeyAlias{"hidden_size_per_layer_input", "embedding_length_per_layer_input"},
    keys::kLayerTypes,
};

constexpr std::array kTensorAliases = {
    TensorAlias{"embed_tokens.weight", names::kTokenEmbd.gguf},
    TensorAlias{"embedding_projection.weight", names::kOutput.gguf},
    TensorAlias{"norm.weight", names::kOutputNorm.gguf},
    TensorAlias{"ple.per_layer_model_projection.weight", kPerLayerProjection},
    TensorAlias{"ple.per_layer_projection_norm.weight", kPerLayerProjectionNorm},
    TensorAlias{"layers.{layer}.input_layernorm.weight", names::kAttnNorm.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_proj.weight", names::kAttnQ.gguf},
    TensorAlias{"layers.{layer}.self_attn.k_proj.weight", names::kAttnK.gguf},
    TensorAlias{"layers.{layer}.self_attn.v_proj.weight", names::kAttnV.gguf},
    TensorAlias{"layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    TensorAlias{"layers.{layer}.self_attn.q_norm.weight", names::kAttnQNorm.gguf},
    TensorAlias{"layers.{layer}.self_attn.k_norm.weight", names::kAttnKNorm.gguf},
    TensorAlias{"layers.{layer}.post_attention_layernorm.weight", names::kAttnPostNorm.gguf},
    TensorAlias{"layers.{layer}.pre_feedforward_layernorm.weight", names::kFfnPreNorm.gguf},
    TensorAlias{"layers.{layer}.mlp.gate_proj.weight", names::kFfnGate.gguf},
    TensorAlias{"layers.{layer}.mlp.up_proj.weight", names::kFfnUp.gguf},
    TensorAlias{"layers.{layer}.mlp.down_proj.weight", names::kFfnDown.gguf},
    TensorAlias{"layers.{layer}.post_feedforward_layernorm.weight", names::kFfnPostNorm.gguf},
    TensorAlias{"layers.{layer}.ple_block.per_layer_input_gate.weight", kPerLayerGate},
    TensorAlias{"layers.{layer}.ple_block.per_layer_projection.weight", kPerLayerOutProjection},
    TensorAlias{"layers.{layer}.ple_block.post_per_layer_input_norm.weight", kPerLayerPostNorm},
    TensorAlias{"layers.{layer}.layer_scalar", kLayerOutputScale},
};

constexpr std::array<std::string_view, 4> kIgnoredPrefixes{
    "vision_tower.",
    "embed_vision.",
    "audio_tower.",
    "embed_audio.",
};

constexpr std::array kExtraAuxiliary{
    AuxiliaryNamespace{"embedding_dim", "embedding projection width, stated by output.weight"},
    AuxiliaryNamespace{"per_layer_config.", "per-layer head geometry, read from layer tensors"},
    AuxiliaryNamespace{"vision_soft_tokens_per_image", "vision encoder token budget"},
    AuxiliaryNamespace{"eoa_token_index", "audio encoder end token id"},
    AuxiliaryNamespace{"boa_token_id", "audio encoder start token id"},
    AuxiliaryNamespace{"boi_token_id", "vision encoder start token id"},
    AuxiliaryNamespace{"eoi_token_id", "vision encoder end token id"},
    AuxiliaryNamespace{"audio_token_id", "audio placeholder token id"},
    AuxiliaryNamespace{"image_token_id", "image placeholder token id"},
    AuxiliaryNamespace{"video_token_id", "video placeholder token id"},
};
constexpr auto kAuxiliary = Concat(kNativeAuxiliary, kExtraAuxiliary);

constexpr std::array kSemantic{
    std::string_view("rope_*"),      std::string_view("rotary_*"),
    std::string_view("attention_*"), std::string_view("attn_*"),
    std::string_view("hidden_*"),    std::string_view("num_*"),
    std::string_view("rms_norm_*"),  std::string_view("norm_*"),
    std::string_view("head_dim"),    std::string_view("sliding_window"),
};

constexpr std::array kPolicies = {
    PolicyRule{.text = "max_decode_rows 16\nvector_rows 16\n", .prompts_alone = false},
};

constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kSourceAliases{"embedding_gemma2_text"};

constexpr SourceDialect EmbeddingGemma2Dialect(std::string_view architecture) {
  return {.architecture = architecture,
          .container = "safetensors",
          .execution_architecture = "embedding_gemma2",
          .source_architectures = kSourceAliases,
          .source_key_prefix = "text_config.",
          .layer_count_key = "block_count",
          .context_key = "context_length",
          .layer_types = "lllllg",
          .layer_type_key = "layer_types",
          .layer_type_codes = kLayerTypeCodes,
          .explicit_layer_rules = true,
          .complete_params = true,
          .params = kParams,
          .tensors = kTensors,
          .tensor_aliases = kTensorAliases,
          .key_aliases = kKeyAliases,
          .auxiliary = kAuxiliary,
          .semantic = kSemantic,
          .ignored_tensor_prefixes = kIgnoredPrefixes,
          .policies = kPolicies,
          .extended_components = true,
          .explicit_source_semantics = true};
}

constexpr std::array<SourceDialect, 2> kDialects = {
    EmbeddingGemma2Dialect("embedding_gemma2"),
    EmbeddingGemma2Dialect("embedding_gemma2_text"),
};

constexpr ServingRecipe kServing{.family = "Gemma",
                                 .name = "EmbeddingGemma2",
                                 .prefill_rows = 4096,
                                 .drafters = false,
                                 .multirow_verify_qualified = false};

constexpr Mapping kMapping = {
    .architecture = "embedding_gemma2",
    .source_architectures = kSourceAliases,
    .pipeline = PipelineKind::kEmbedding,
    .source_key_prefix = "text_config.",
    .layer_count_key = "block_count",
    .context_key = "context_length",
    .layer_types = "lllllg",
    .layer_type_key = "layer_types",
    .layer_type_codes = kLayerTypeCodes,
    .slots = kSlots,
    .tensors = kTensors,
    .params = kParams,
    .role = StageRole::kTarget,
    .policies = kPolicies,
    .serving = &kServing,
    .containers = kContainers,
    .tensor_aliases = kTensorAliases,
    .key_aliases = kKeyAliases,
    .auxiliary = kAuxiliary,
    .extended_components = true,
    .semantic = kSemantic,
    .ignored_tensor_prefixes = kIgnoredPrefixes,
    .dialects = kDialects,
};

}  // namespace

const Mapping& EmbeddingGemma2Mapping() { return kMapping; }

}  // namespace llmp::spec::mappings
